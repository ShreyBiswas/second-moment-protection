import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from second_moment_protection.moments import (
    SUMMARY_COLUMNS,
    cap_target,
    embedding_second_moment,
    ordinary_rows,
    row_means,
    summary,
    taught_values,
)

ROOT = Path(__file__).resolve().parents[1]
# Row means [4, 2, 0, 2, 4, 8, 100]. Rows 0 and 5 are taught, row 6 is the query, row 2 is unseen.
TABLE = torch.tensor(
    [[4, 4], [1, 3], [0, 0], [2, 2], [8, 0], [10, 6], [100, 100]], dtype=torch.float32
)
TAUGHT = torch.tensor([0, 5])
QUERY = 6
SEEN = torch.tensor([True, True, False, True, True, True, True])
NAN = math.nan


def summarise(v=TABLE, taught=TAUGHT, seen=SEEN, query=QUERY):
    return summary(v, taught_rows=taught, seen=seen, query_row=query)


def assert_values(result, expected):
    assert result.dtype == np.float64 and result.shape == (7,)
    assert np.array_equal(np.isnan(result), np.isnan(expected))
    finite = ~np.isnan(expected)
    np.testing.assert_allclose(result[finite], np.asarray(expected)[finite], rtol=1e-6)


def test_summary_columns():
    assert SUMMARY_COLUMNS == (
        "taught_mean",
        "taught_median",
        "ordinary_mean",
        "ordinary_median",
        "ordinary_p5",
        "ordinary_p95",
        "never_trained_share",
    )


def test_row_means():
    means = row_means(TABLE)
    assert means.dtype == torch.float32
    assert means.tolist() == [4.0, 2.0, 0.0, 2.0, 4.0, 8.0, 100.0]


def test_an_ordinary_row_is_seen_and_neither_taught_nor_the_query():
    seen = SEEN.clone()
    assert ordinary_rows(seen, TAUGHT, QUERY).tolist() == [
        False,
        True,
        False,
        True,
        True,
        False,
        False,
    ]
    assert torch.equal(seen, SEEN)  # the mask passed in is not changed


def test_summary_of_the_hand_made_table():
    result = summarise()
    assert_values(result, [6.0, 6.0, 2.6666667461395264, 2.0, 2.0, 3.799999952316284, 1 / 7])
    assert result[1] == 6.0  # interpolated: (4 + 8) / 2, where Tensor.median() would give 4
    assert result[6] == 1 / 7  # a count over 7 rows; 1 - mean(seen) gives 0.1428571428571429


def test_a_seen_row_whose_moment_is_zero_is_still_ordinary():
    result = summarise(seen=torch.ones(7, dtype=torch.bool))
    assert_values(result, [6.0, 6.0, 2.0, 2.0, 0.30000001192092896, 3.6999998092651367, 0.0])


def test_medians_and_percentiles_interpolate_linearly():
    table = torch.tensor([[1], [2], [3], [4], [50], [9]], dtype=torch.float32)
    arguments = dict(
        taught_rows=torch.tensor([4]), seen=torch.ones(6, dtype=torch.bool), query_row=5
    )
    result = summary(table, **arguments)
    assert_values(result, [50.0, 50.0, 2.5, 2.5, 1.149999976158142, 3.8499999046325684, 0.0])
    assert cap_target(table, **arguments) == 2.5  # Tensor.median() would give 2


def test_with_no_ordinary_rows_the_ordinary_columns_are_nan():
    assert_values(
        summarise(seen=torch.zeros(7, dtype=torch.bool)), [6.0, 6.0, NAN, NAN, NAN, NAN, 1.0]
    )
    only_taught_and_query = torch.tensor([True, False, False, False, False, True, True])
    assert_values(summarise(seen=only_taught_and_query), [6.0, 6.0, NAN, NAN, NAN, NAN, 4 / 7])
    assert math.isnan(
        cap_target(TABLE, taught_rows=TAUGHT, seen=only_taught_and_query, query_row=QUERY)
    )


def test_the_summary_before_any_update():
    result = summarise(v=torch.zeros(7, 2), seen=torch.zeros(7, dtype=torch.bool))
    assert np.array_equal(result, [0.0, 0.0, NAN, NAN, NAN, NAN, 1.0], equal_nan=True)


def test_taught_values_follow_the_order_of_the_taught_rows():
    values = taught_values(TABLE, torch.tensor([5, 0]))
    assert values.dtype == np.float64 and values.tolist() == [8.0, 4.0]


def test_cap_target_is_the_ordinary_median():
    assert (
        cap_target(TABLE, taught_rows=TAUGHT, seen=SEEN, query_row=QUERY) == 2.0 == summarise()[3]
    )


def test_the_inputs_are_not_changed():
    table, taught, seen = TABLE.clone(), TAUGHT.clone(), SEEN.clone()
    summarise(table, taught, seen)
    cap_target(table, taught_rows=taught, seen=seen, query_row=QUERY)
    assert torch.equal(table, TABLE) and torch.equal(taught, TAUGHT) and torch.equal(seen, SEEN)


def test_a_mask_of_the_wrong_kind_is_refused():
    with pytest.raises(TypeError):
        summarise(seen=SEEN.to(torch.uint8))
    with pytest.raises(ValueError):
        summarise(seen=torch.ones(6, dtype=torch.bool))


class TwoTables(torch.nn.Module):
    """A stand-in: the embedding the function reads, and another parameter of the same shape."""

    def __init__(self):
        super().__init__()
        self.other = torch.nn.Parameter(torch.zeros(7, 2))
        self.token_embedding = torch.nn.Embedding(7, 2)


def one_step(module, optimiser):
    module.other.grad = torch.full((7, 2), 3.0)
    module.token_embedding.weight.grad = torch.ones(7, 2)
    optimiser.step()


def test_embedding_second_moment_is_the_live_tensor_of_the_embedding():
    module = TwoTables()
    optimiser = torch.optim.Adam(module.parameters())
    assert (
        embedding_second_moment(module, optimiser) is None
    )  # Adam holds no state before its first step
    one_step(module, optimiser)
    v = embedding_second_moment(module, optimiser)
    assert v is optimiser.state[module.token_embedding.weight]["exp_avg_sq"]
    assert not torch.equal(v, optimiser.state[module.other]["exp_avg_sq"])


def test_sgd_holds_no_second_moment():
    module = TwoTables()
    optimiser = torch.optim.SGD(module.parameters(), lr=0.1, momentum=0.9)
    one_step(module, optimiser)
    assert embedding_second_moment(module, optimiser) is None


def test_moments_imports_nothing_from_the_package():
    code = "import sys, second_moment_protection.moments; print(' '.join(sys.modules))"
    shown = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    package = sorted(
        name for name in shown.stdout.split() if name.startswith("second_moment_protection")
    )
    assert package == ["second_moment_protection", "second_moment_protection.moments"]
