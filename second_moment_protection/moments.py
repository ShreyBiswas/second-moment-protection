"""Adam's second moment on the embedding table, read row by row.

Each row of the embedding table has its own second moment, one value per column. A row is
described by the mean of its values. The rows fall into three kinds: the taught rows, which both
lessons train; the query row; and the ordinary rows, every other row that some batch has trained
so far. Rows that no batch has trained yet are none of these, and are counted as never trained.

`summary` gives the seven numbers a run records after every update, in the order of
`SUMMARY_COLUMNS`. Every median and percentile interpolates linearly between row means.
"""

import numpy as np
import torch
from torch import Tensor

SUMMARY_COLUMNS = (
    "taught_mean",
    "taught_median",
    "ordinary_mean",
    "ordinary_median",
    "ordinary_p5",
    "ordinary_p95",
    "never_trained_share",
)


def embedding_second_moment(model, optimiser) -> Tensor | None:
    """The optimiser's second moment of `model.token_embedding.weight`: the live tensor, not a
    copy, float32 (rows, width). None when the optimiser holds none for it, as SGD never does and
    Adam does not before its first step.

    The tensor is found by the parameter object, never by shape: other parameters can share the
    embedding's shape. `state.get` is used because indexing the optimiser's state would add an
    empty entry for the parameter."""
    return optimiser.state.get(model.token_embedding.weight, {}).get("exp_avg_sq")


def row_means(v: Tensor) -> Tensor:
    """The mean of each row of `v`: (rows,), in `v`'s dtype."""
    return v.mean(dim=1)


def ordinary_rows(seen: Tensor, taught_rows: Tensor, query_row: int) -> Tensor:
    """The definition of an ordinary row: seen, not taught, and not the query row.

    Returns a new bool (rows,) mask; `seen` is not changed. A seen row is ordinary whatever its
    second moment, zero included."""
    mask = seen.clone()
    mask[taught_rows] = False
    mask[query_row] = False
    return mask


def summary(v: Tensor, *, taught_rows: Tensor, seen: Tensor, query_row: int) -> np.ndarray:
    """The seven numbers of `SUMMARY_COLUMNS`, float64 (7,), from the row means of `v`.

    The taught columns are the mean and the median of the taught rows' means. The ordinary columns
    are the mean, the median, the 5th and the 95th percentile of the ordinary rows' means, and are
    NaN when there are no ordinary rows. The never-trained share is the number of rows not seen
    over all rows of `v`, the taught rows and the query row included.

    `seen` is bool (rows,) on `v`'s device: TypeError for another dtype, ValueError for another
    shape. `taught_rows` is int64 on `v`'s device."""
    if seen.dtype != torch.bool:
        raise TypeError(f"seen must be a torch.bool mask, not {seen.dtype}")
    if seen.shape != (v.shape[0],):
        raise ValueError(f"seen must have shape ({v.shape[0]},), not {tuple(seen.shape)}")
    means = row_means(v)
    taught = means[taught_rows]
    ordinary = means[ordinary_rows(seen, taught_rows, query_row)]
    if ordinary.numel() > 0:
        levels = torch.tensor([0.05, 0.5, 0.95], device=v.device, dtype=v.dtype)
        p5, median, p95 = torch.quantile(ordinary, levels)
        ordinary_columns = [ordinary.mean(), median, p5, p95]
    else:
        # torch.quantile refuses an empty input
        ordinary_columns = [v.new_full((), float("nan"))] * 4
    # the six values are read back in one transfer, not one per value
    columns = [taught.mean(), torch.quantile(taught, 0.5), *ordinary_columns]
    values = torch.stack(columns).double().tolist()
    never_trained_share = int((~seen).sum()) / len(seen)
    return np.array([*values, never_trained_share], dtype=np.float64)


def taught_values(v: Tensor, taught_rows: Tensor) -> np.ndarray:
    """The row means of `v` at `taught_rows`, float64, in the order of `taught_rows`."""
    return row_means(v)[taught_rows].double().cpu().numpy()


def cap_target(v: Tensor, *, taught_rows: Tensor, seen: Tensor, query_row: int) -> float:
    """The median of the ordinary rows' means: `summary(...)` at "ordinary_median". NaN when there
    are no ordinary rows."""
    columns = summary(v, taught_rows=taught_rows, seen=seen, query_row=query_row)
    return float(columns[SUMMARY_COLUMNS.index("ordinary_median")])
