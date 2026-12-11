import copy
import math
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from second_moment_protection.changes import (
    COUNTERS,
    MOMENTS,
    _first_update,
    _medians,
    beta2_during,
    cap_second_moment,
    reset_optimiser,
    scale_loss_during,
    switch_to_sgd,
    zero_second_moment,
)
from second_moment_protection.results import load, save
from second_moment_protection.schedule import Lesson
from second_moment_protection.stream import build_stream
from second_moment_protection.task import Task
from second_moment_protection.training import (
    _advance,
    _capture,
    _resume,
    adam,
    continue_training,
    state_before_second_lesson,
)
from tests.small import RUN_ARRAYS, SHORT, TWO_GAPS, VOCABULARY

TARGET = 4.010760790151835e-07  # SHORT, seed 0: the ordinary median recorded at step 30
CAP_NOTE = (
    "change",
    "step",
    "target",
    "rows",
    "lowered",
    "before",
    "after",
    "taught_median_before",
    "ordinary_median_before",
    "taught_median_after",
    "ordinary_median_after",
)
ZERO_NOTE = (
    "change",
    "step",
    "rows",
    "before",
    "taught_median_before",
    "ordinary_median_before",
    "taught_median_after",
    "ordinary_median_after",
)


def spy(steps, kept):
    """A change that keeps, at each of `steps`, copies of what the changes before it left: the
    optimiser's state dict and type, the loss scale, the number of notes and the weights."""

    def change(step, training):
        if step in steps:
            kept[step] = SimpleNamespace(
                optimiser=copy.deepcopy(training.optimiser.state_dict()),
                kind=type(training.optimiser),
                loss_scale=training.loss_scale,
                notes=len(training.notes),
                weights=[parameter.detach().clone() for parameter in training.model.parameters()],
            )

    return change


def new_adam(step, training):
    """A change that puts a new Adam, which holds no state yet, in the optimiser's place."""
    training.optimiser = adam().build(training.model.parameters())


def assert_same_optimiser_state(x, y):
    """Two optimiser state dicts hold equal settings and bit-equal moments and counters."""
    assert x["param_groups"] == y["param_groups"]
    assert list(x["state"]) == list(y["state"])
    for index, entry in x["state"].items():
        assert list(entry) == list(y["state"][index])
        for name, value in entry.items():
            assert torch.equal(value, y["state"][index][name]), (index, name)


@pytest.fixture(scope="module")
def stream():
    return build_stream(SHORT, seed=0, vocabulary=VOCABULARY)


@pytest.fixture(scope="module")
def start(stream, tmp_path_factory):
    """The state at SHORT's second onset, step 30; a copy of its optimiser state taken before any
    change ran; the index of the embedding among the optimiser's parameters; and the ordinary
    rows' median the run recorded at step 30, which the cap takes as its target."""
    state = state_before_second_lesson(stream, root=tmp_path_factory.mktemp("states"))
    embedding = state.parameter_names.index("token_embedding.weight")
    return SimpleNamespace(
        state=state,
        optimiser=copy.deepcopy(state.optimiser),
        embedding=embedding,
        target=float(state.run.second_moment[30][3]),
    )


@pytest.fixture(scope="module")
def untouched(stream, start):
    """The continuation that changes nothing, to step 36."""
    return continue_training(start.state, stream, 36)


@pytest.fixture(scope="module")
def capped(stream, start):
    """The cap on the taught rows, to step 32, and what the spy kept at steps 30 and 31."""
    kept = {}
    run = continue_training(
        start.state,
        stream,
        32,
        changes=[cap_second_moment(stream.task.taught_rows), spy({30, 31}, kept)],
    )
    return run, kept


def second_moment(kept, start):
    """The embedding's second moment in what a spy kept: float32 (513, 128)."""
    return kept.optimiser["state"][start.embedding]["exp_avg_sq"].numpy()


def assert_only_the_embedding_second_moment_differs(kept, start):
    """Every moment and counter but the embedding's second moment, the optimiser's settings and
    the weights are bit-equal to the state's."""
    assert kept.optimiser["param_groups"] == start.optimiser["param_groups"]
    for index, entry in start.optimiser["state"].items():
        for name, value in entry.items():
            if (index, name) != (start.embedding, "exp_avg_sq"):
                assert torch.equal(kept.optimiser["state"][index][name], value), (index, name)
    weights = [start.state.weights[name] for name in start.state.parameter_names]
    assert all(torch.equal(a, b) for a, b in zip(kept.weights, weights, strict=True))


def test_the_kinds_of_reset():
    assert MOMENTS == ("both", "v") and COUNTERS == ("keep", "restart")


def test_the_first_update_is_the_step_the_continuation_started_from():
    training = SimpleNamespace(run=SimpleNamespace(steps=30))
    assert [_first_update(step, training) for step in (29, 30, 31)] == [False, True, False]


def test_the_medians_are_read_as_the_run_records_them():
    model = SimpleNamespace(seed=0, vocabulary=VOCABULARY)
    nothing_seen = SimpleNamespace(model=model, seen=torch.zeros(513, dtype=torch.bool))
    # no ordinary row, no ordinary median
    assert _medians(nothing_seen, torch.ones(513, 128)) == (1.0, None)
    all_seen = SimpleNamespace(model=model, seen=torch.ones(513, dtype=torch.bool))
    # each row's mean is its index
    v = torch.arange(513, dtype=torch.float32)[:, None].repeat(1, 128)
    taught = Task(0, VOCABULARY).taught_rows
    # every row seen, less the taught rows and the query
    ordinary = np.setdiff1d(np.arange(512), taught)
    assert _medians(all_seen, v) == (float(np.median(taught)), float(np.median(ordinary)))


def test_the_cap_notes_what_it_did(capped, start):
    run, _ = capped
    (note,) = run.changes
    assert tuple(note) == CAP_NOTE
    assert (note["change"], note["step"], note["rows"]) == ("cap_second_moment", 30, 256)
    recorded = start.state.run.second_moment[30]
    # the target is the ordinary median the run recorded at the step the cap acts on
    assert note["target"] == note["ordinary_median_before"] == recorded[3] == start.target
    # regression guard; a torch build moves last digits
    assert note["target"] == pytest.approx(TARGET, rel=1e-4)
    assert note["taught_median_before"] == recorded[1]
    assert note["ordinary_median_after"] == start.target  # the ordinary rows are not touched
    assert abs(note["taught_median_after"] / start.target - 1) <= 1e-6
    before, after = np.array(note["before"]), np.array(note["after"])
    assert np.array_equal(before, start.state.run.taught_second_moment[2])
    lowered = before > start.target
    # every taught row above the target is lowered: 243 of 256 on the build TARGET came from
    assert note["lowered"] == lowered.sum() and 0 < note["lowered"] < 256
    assert np.abs(after[lowered] / start.target - 1).max() <= 1e-6
    assert np.array_equal(after[~lowered], before[~lowered])
    assert all(type(value) is float for value in [note["target"], *note["before"], *note["after"]])


def test_the_cap_scales_whole_taught_rows_above_the_target_and_nothing_else(capped, start, stream):
    run, kept = capped
    before, after = (
        start.optimiser["state"][start.embedding]["exp_avg_sq"].numpy(),
        second_moment(kept[30], start),
    )
    taught = stream.task.taught_rows
    above = taught[before[taught].mean(axis=1) > start.target]
    assert np.array_equal(np.flatnonzero((after != before).any(axis=1)), above)
    assert len(above) == run.changes[0]["lowered"]  # 243 on the build TARGET came from
    # one factor for all 128 columns of a row: the row keeps its shape
    ratio = after[above] / before[above]
    assert np.allclose(ratio, ratio.mean(axis=1, keepdims=True), rtol=1e-6, atol=0)
    assert_only_the_embedding_second_moment_differs(kept[30], start)
    assert {entry["step"].item() for entry in kept[30].optimiser["state"].values()} == {30.0}
    # the state itself is left as it was
    assert_same_optimiser_state(start.state.optimiser, start.optimiser)


def test_the_cap_shows_in_the_records_from_the_next_step(capped, start, untouched):
    run, _ = capped
    # the record of step 30 is taken before the changes of step 30 are called
    assert np.array_equal(run.second_moment[30], start.state.run.second_moment[30])
    # the ordinary rows trained as before
    assert run.second_moment[31][3] == untouched.second_moment[31][3]
    # regression guard: the taught mean and median after the first update from the capped state,
    # exact on the torch build this was computed with
    assert run.second_moment[31][:2].tolist() == pytest.approx(
        [1.1545105280674761e-06, 4.006750771168299e-07], rel=1e-4
    )


def test_the_cap_target_is_the_ordinary_median_whatever_rows_are_given(stream, start):
    (note,) = continue_training(
        start.state, stream, 31, changes=[cap_second_moment(stream.task.taught_rows[:10])]
    ).changes
    assert (
        note["target"] == start.target
        and note["rows"] == 10
        and len(note["before"]) == len(note["after"]) == 10
    )
    assert note["lowered"] == sum(value > start.target for value in note["before"])


def test_the_notes_load_back_equal(capped, tmp_path):
    run, _ = capped
    save(
        "remove_the_excess",
        root=tmp_path,
        vocabulary=VOCABULARY,
        seed=0,
        gap=10,
        condition="cap",
        run=run,
    )
    assert (
        load(
            "remove_the_excess",
            root=tmp_path,
            vocabulary=VOCABULARY,
            seed=0,
            gap=10,
            condition="cap",
        )["run"].changes
        == run.changes
    )


def test_the_zero_sets_the_given_rows_to_zero_and_nothing_else(stream, start):
    taught = stream.task.taught_rows
    rows = taught.copy()
    change = zero_second_moment(rows)
    rows[:] = 0  # the change keeps its own copy of the rows it was given
    kept = {}
    run = continue_training(start.state, stream, 32, changes=[change, spy({30, 31}, kept)])
    (note,) = run.changes
    assert tuple(note) == ZERO_NOTE
    recorded = start.state.run.second_moment[30]
    assert (note["change"], note["step"], note["rows"]) == ("zero_second_moment", 30, 256)
    assert np.array_equal(note["before"], start.state.run.taught_second_moment[2])
    assert (note["taught_median_before"], note["ordinary_median_before"]) == (
        recorded[1],
        recorded[3],
    )
    assert (note["taught_median_after"], note["ordinary_median_after"]) == (0.0, recorded[3])
    before, at_30, at_31 = (
        start.optimiser["state"][start.embedding]["exp_avg_sq"].numpy(),
        second_moment(kept[30], start),
        second_moment(kept[31], start),
    )
    assert not at_30[taught].any()  # all 32,768 entries of the taught rows
    others = np.setdiff1d(np.arange(513), taught)
    assert np.array_equal(at_30[others], before[others])
    assert_only_the_embedding_second_moment_differs(kept[30], start)
    # a taught row that batch 30 does not train keeps a second moment of exactly 0
    in_batch = np.isin(taught, stream.batch(30)[0])
    assert in_batch.sum() == 128  # half the taught tokens are in each batch of a lesson
    assert not at_31[taught[~in_batch]].any() and (at_31[taught[in_batch]].mean(axis=1) > 0).all()
    assert_same_optimiser_state(start.state.optimiser, start.optimiser)


@pytest.mark.parametrize(("moments", "counters"), [(m, c) for m in MOMENTS for c in COUNTERS])
def test_a_reset_zeroes_the_moments_it_names_and_keeps_the_seen_mask(
    stream, start, untouched, moments, counters
):
    kept = {}
    run = continue_training(
        start.state,
        stream,
        32,
        changes=[reset_optimiser(moments, counters=counters), spy({30, 31}, kept)],
    )
    recorded = start.state.run.second_moment[30]
    assert run.changes == (
        {
            "change": "reset_optimiser",
            "step": 30,
            "moments": moments,
            "counters": counters,
            "tensors": 38,
            "counter_before": [30.0],
            "taught_median_before": recorded[1],
            "ordinary_median_before": recorded[3],
            "taught_median_after": 0.0,
            "ordinary_median_after": 0.0,
        },
    )
    assert list(run.changes[0])[:2] == ["change", "step"]
    at_30, at_31 = kept[30].optimiser, kept[31].optimiser
    assert at_30["param_groups"] == start.optimiser["param_groups"]
    for index, entry in start.optimiser["state"].items():
        assert not at_30["state"][index]["exp_avg_sq"].any()
        if moments == "both":
            assert not at_30["state"][index]["exp_avg"].any()
        else:
            assert torch.equal(at_30["state"][index]["exp_avg"], entry["exp_avg"])
        counter = at_30["state"][index]["step"]
        assert counter.dtype == torch.float32 and counter.item() == (
            30.0 if counters == "keep" else 0.0
        )
        assert at_31["state"][index]["step"].item() == (31.0 if counters == "keep" else 1.0)
    weights = [start.state.weights[name] for name in start.state.parameter_names]
    assert all(torch.equal(a, b) for a, b in zip(kept[30].weights, weights, strict=True))
    # which rows are ordinary is carried by the run, so the never-trained share is unchanged
    assert np.array_equal(run.second_moment[:, 6], untouched.second_moment[:33, 6])
    assert run.second_moment[31][3] == 0.0 and untouched.second_moment[31][3] > 0
    assert_same_optimiser_state(start.state.optimiser, start.optimiser)


def test_both_moments_with_counters_restarted_is_a_new_adam(stream, start):
    def new_adam_at_30(step, training):
        if step == 30:
            new_adam(step, training)

    reset = continue_training(
        start.state, stream, 32, changes=[reset_optimiser("both", counters="restart")]
    )
    fresh = continue_training(start.state, stream, 32, changes=[new_adam_at_30])
    for name in RUN_ARRAYS:
        assert np.array_equal(getattr(reset, name), getattr(fresh, name), equal_nan=True), name


def test_the_switch_to_sgd_puts_an_empty_sgd_in_adams_place(stream, start):
    kept = {}
    run = continue_training(
        start.state, stream, 32, changes=[switch_to_sgd(0.03), spy({30, 31}, kept)]
    )
    assert run.changes == (
        {
            "change": "switch_to_sgd",
            "step": 30,
            "optimiser": {"name": "sgd", "learning_rate": 0.03, "momentum": 0.9},
        },
    )
    assert kept[30].kind is kept[31].kind is torch.optim.SGD
    assert kept[30].optimiser["state"] == {}  # its momentum starts empty
    (group,) = kept[31].optimiser["param_groups"]
    assert (
        group["lr"],
        group["momentum"],
        group["dampening"],
        group["nesterov"],
        group["weight_decay"],
    ) == (0.03, 0.9, 0, False, 0)
    weights = [start.state.weights[name] for name in start.state.parameter_names]
    assert all(torch.equal(a, b) for a, b in zip(kept[30].weights, weights, strict=True))
    assert run.optimiser == adam().settings()  # the run keeps the optimiser it started with
    assert np.isfinite(run.second_moment[30]).all() and np.isnan(run.second_moment[31:]).all()
    assert (run.steps, run.diverged_at) == (32, None)


@pytest.fixture(scope="module")
def later(tmp_path_factory):
    """The stream of TWO_GAPS[1] and its state at the second onset, step 40."""
    stream = build_stream(TWO_GAPS[1], seed=0, vocabulary=VOCABULARY)
    return stream, state_before_second_lesson(stream, root=tmp_path_factory.mktemp("later"))


ONCE = {
    "cap": lambda taught: cap_second_moment(taught),
    "zero": lambda taught: zero_second_moment(taught),
    "reset": lambda taught: reset_optimiser("v", counters="restart"),
    "switch": lambda taught: switch_to_sgd(0.03),
}


@pytest.mark.parametrize("kind", ONCE)
def test_one_change_acts_once_in_every_continuation_it_is_given_to(stream, start, later, kind):
    change = ONCE[kind](stream.task.taught_rows)
    counted = []

    def count_notes(step, training):
        counted.append((step, len(training.notes)))

    first = continue_training(start.state, stream, 32, changes=[change, count_notes])
    later_stream, later_state = later
    second = continue_training(later_state, later_stream, 42, changes=[change, count_notes])
    again = continue_training(start.state, stream, 32, changes=[change, count_notes])
    # it acts at the step each continuation starts from, whichever that is
    assert [note["step"] for note in first.changes] == [30] and [
        note["step"] for note in second.changes
    ] == [40]
    assert again.changes == first.changes and np.array_equal(again.loss, first.loss)
    assert counted == [(30, 1), (31, 1), (40, 1), (41, 1), (30, 1), (31, 1)]


@pytest.mark.parametrize(
    ("make", "error", "message"),
    [
        (
            lambda: cap_second_moment(np.array([True, False])),
            TypeError,
            "cap_second_moment: rows must be integers, not bool",
        ),
        (
            lambda: zero_second_moment([1.0, 2.0]),
            TypeError,
            "zero_second_moment: rows must be integers, not float64",
        ),
        (
            lambda: cap_second_moment(np.array([], dtype=np.int64)),
            ValueError,
            "cap_second_moment: rows must be a non-empty 1-D array",
        ),
        (
            lambda: zero_second_moment([[1, 2]]),
            ValueError,
            "zero_second_moment: rows must be a non-empty 1-D array",
        ),
        (
            lambda: cap_second_moment(np.int64(5)),
            ValueError,
            "cap_second_moment: rows must be a non-empty 1-D array",
        ),
        (lambda: cap_second_moment([3, 3]), ValueError, "cap_second_moment: rows must not repeat"),
        (
            lambda: zero_second_moment([-1, 2]),
            ValueError,
            "zero_second_moment: rows must be at least 0",
        ),
        (
            lambda: reset_optimiser("m"),
            ValueError,
            "reset_optimiser: moments must be one of ('both', 'v'), not 'm'",
        ),
        (
            lambda: reset_optimiser("both", counters="reset"),
            ValueError,
            "reset_optimiser: counters must be one of ('keep', 'restart'), not 'reset'",
        ),
        (lambda: switch_to_sgd(0.0), ValueError, "switch_to_sgd: "),
        (lambda: switch_to_sgd(math.nan), ValueError, "switch_to_sgd: "),
    ],
)
def test_refusals_when_a_change_is_made(make, error, message):
    with pytest.raises(error, match="^" + re.escape(message)):
        make()


def test_rows_of_any_integer_type_are_accepted(stream):
    for rows in (
        stream.task.taught_rows,
        [1, 2],
        np.array([1, 2], dtype=np.int32),
        np.array([1, 2], dtype=np.uint16),
    ):
        assert callable(cap_second_moment(rows)) and callable(zero_second_moment(rows))


FIRST_UPDATE_REFUSALS = {
    "cap after a switch to sgd": (
        lambda taught: [switch_to_sgd(0.01), cap_second_moment(taught)],
        ValueError,
        "cap_second_moment: the optimiser holds no second moment for the embedding",
    ),
    "zero after a switch to sgd": (
        lambda taught: [switch_to_sgd(0.01), zero_second_moment(taught)],
        ValueError,
        "zero_second_moment: the optimiser holds no second moment for the embedding",
    ),
    "cap of a row outside the table": (
        lambda taught: [cap_second_moment([513])],
        ValueError,
        "cap_second_moment: row 513 is outside a table of 513 rows",
    ),
    "zero of a row outside the table": (
        lambda taught: [zero_second_moment([0, 600])],
        ValueError,
        "zero_second_moment: row 600 is outside a table of 513 rows",
    ),
    "cap after a reset of v": (
        lambda taught: [reset_optimiser("v"), cap_second_moment(taught)],
        ValueError,
        "cap_second_moment: the target 0.0 is not a finite number above 0",
    ),
    "reset after a switch to sgd": (
        lambda taught: [switch_to_sgd(0.01), reset_optimiser()],
        TypeError,
        "reset_optimiser: the optimiser is not Adam",
    ),
    "reset of an adam with no state": (
        lambda taught: [new_adam, reset_optimiser()],
        ValueError,
        "reset_optimiser: Adam holds no state for a parameter",
    ),
}


@pytest.mark.parametrize("case", FIRST_UPDATE_REFUSALS)
def test_refusals_at_the_first_update(stream, start, case):
    make, error, message = FIRST_UPDATE_REFUSALS[case]
    steps = []

    def count(step, training):
        steps.append(step)

    with pytest.raises(error, match="^" + re.escape(message)):
        continue_training(start.state, stream, 32, changes=[count, *make(stream.task.taught_rows)])
    assert steps == [30]  # refused before the first update was made
    assert_same_optimiser_state(start.state.optimiser, start.optimiser)


SECOND = SHORT.second_lesson  # batches 30 to 33: the update from step 34 is the first after it


def betas(kept):
    return kept.optimiser["param_groups"][0]["betas"]


def test_beta2_during_sets_beta2_for_the_lessons_batches_and_puts_it_back(stream, start):
    kept = {}
    run = continue_training(
        start.state, stream, 36, changes=[beta2_during(SECOND, 0.99), spy(set(range(30, 36)), kept)]
    )
    assert [betas(kept[step]) for step in range(30, 36)] == [(0.9, 0.99)] * 4 + [(0.9, 0.999)] * 2
    assert run.changes == (
        {
            "change": "beta2_during",
            "step": 30,
            "onset": 30,
            "exit": 34,
            "beta2": 0.99,
            "earlier": 0.999,
        },
        {
            "change": "beta2_during",
            "step": 34,
            "onset": 30,
            "exit": 34,
            "beta2": 0.99,
            "restored": 0.999,
        },
    )
    assert [list(note)[:2] for note in run.changes] == [["change", "step"]] * 2
    # the moments and the step counters carry on
    assert [kept[step].optimiser["state"][0]["step"].item() for step in (30, 31, 35)] == [
        30.0,
        31.0,
        35.0,
    ]
    # a row with no gradient in a batch decays by the beta2 in force, exactly as float32 computes it
    for step, beta2, other, count in ((30, 0.99, 0.999, 384), (34, 0.999, 0.99, 396)):
        now, after = second_moment(kept[step], start), second_moment(kept[step + 1], start)
        rows = np.setdiff1d(np.flatnonzero(now.mean(axis=1) > 0), stream.batch(step)[0])
        assert len(rows) == count  # rows trained before this step and absent from its batch
        assert np.array_equal(after[rows], now[rows] * np.float32(beta2))
        assert not np.array_equal(after[rows], now[rows] * np.float32(other))
    assert start.state.optimiser["param_groups"][0]["betas"] == (0.9, 0.999)


def test_beta2_during_acts_at_its_lessons_onset_and_exit_whatever_the_first_update(stream, start):
    kept = {}
    run = continue_training(
        start.state,
        stream,
        34,
        changes=[beta2_during(Lesson(31, 33), 0.99), spy(set(range(30, 34)), kept)],
    )
    assert [betas(kept[step]) for step in range(30, 34)] == [
        (0.9, 0.999),
        (0.9, 0.99),
        (0.9, 0.99),
        (0.9, 0.999),
    ]
    assert [note["step"] for note in run.changes] == [31, 33]


def test_nothing_is_put_back_when_a_continuation_stops_inside_the_lesson(stream, start):
    change, kept = beta2_during(SECOND, 0.9), {}
    inside = continue_training(start.state, stream, 32, changes=[change, spy({31}, kept)])
    assert [note["step"] for note in inside.changes] == [30] and betas(kept[31]) == (0.9, 0.9)
    assert start.state.optimiser["param_groups"][0]["betas"] == (0.9, 0.999)
    # the same change, given to a continuation that passes the exit, sets and restores again
    whole = continue_training(start.state, stream, 35, changes=[change])
    assert [
        (note["step"], note.get("earlier"), note.get("restored")) for note in whole.changes
    ] == [(30, 0.999, None), (34, None, 0.999)]


def test_a_training_that_ends_at_the_exit_ends_with_its_own_beta2_and_loss_scale(stream, start):
    changes = [scale_loss_during(SECOND, 0.1), beta2_during(SECOND, 0.99)]
    training = _resume(start.state, stream)
    run = _advance(training, stream, SECOND.exit, changes)
    assert training.optimiser.param_groups[0]["betas"] == (0.9, 0.999)
    assert training.loss_scale == 1.0
    restored = {"change": "beta2_during", "step": 34, "onset": 30, "exit": 34, "beta2": 0.99}
    assert run.changes[-1] == {**restored, "restored": 0.999}
    # a state taken at the exit trains on as the continuation that went past it did
    on = continue_training(_capture(training), stream, 37)
    past = continue_training(start.state, stream, 37, changes)
    assert np.array_equal(on.loss, past.loss) and on.changes == past.changes


def test_no_restore_is_noted_when_the_exit_finds_an_optimiser_without_betas(stream, start):
    # beta2 is set on Adam at the onset, and then a switch to SGD in the same list replaces Adam:
    # before the lesson's last update there are no betas to put the earlier beta2 back into
    kept = {}
    message = (
        "beta2_during: the optimiser has no betas at step 33, before the lesson's last update, to"
        " put the earlier beta2 back into"
    )
    with pytest.raises(TypeError, match="^" + re.escape(message)):
        continue_training(
            start.state,
            stream,
            35,
            changes=[beta2_during(SECOND, 0.99), switch_to_sgd(0.01), spy({32}, kept)],
        )
    assert kept[32].kind is torch.optim.SGD  # the lesson trained with SGD up to there
    assert start.state.optimiser["param_groups"][0]["betas"] == (0.9, 0.999)


@pytest.fixture(scope="module")
def scaled(stream, start):
    """The second lesson's loss scaled by 0.1, to step 36, and what the spy kept at 30 to 35."""
    kept = {}
    run = continue_training(
        start.state,
        stream,
        36,
        changes=[scale_loss_during(SECOND, 0.1), spy(set(range(30, 36)), kept)],
    )
    return run, kept


def test_scale_loss_during_scales_the_loss_of_the_lessons_batches_only(scaled, untouched):
    run, kept = scaled
    assert [kept[step].loss_scale for step in range(30, 36)] == [0.1] * 4 + [1.0] * 2
    assert run.changes == (
        {"change": "scale_loss_during", "step": 30, "onset": 30, "exit": 34, "factor": 0.1},
    )
    assert run.loss[30] == untouched.loss[30]  # the recorded loss is not scaled
    assert (run.loss[31:34] > untouched.loss[31:34]).all()  # the weaker lesson is learnt less
    assert run.writes[1].mean() < untouched.writes[1].mean()


def test_two_scales_on_one_lesson_multiply(stream, start, scaled):
    one, _ = scaled
    two = continue_training(
        start.state,
        stream,
        36,
        changes=[scale_loss_during(SECOND, 0.5), scale_loss_during(SECOND, 0.2)],
    )
    assert 0.5 * 0.2 == 0.1  # exact in binary, so both runs train with the same scale
    for name in RUN_ARRAYS:
        assert np.array_equal(getattr(two, name), getattr(one, name), equal_nan=True), name
    assert [note["factor"] for note in two.changes] == [0.5, 0.2]


def test_a_weaker_lesson_and_the_cap_in_one_list_both_apply_in_order(stream, start, capped):
    kept = {}
    run = continue_training(
        start.state,
        stream,
        32,
        changes=[
            scale_loss_during(SECOND, 0.1),
            cap_second_moment(stream.task.taught_rows),
            spy({30, 31}, kept),
        ],
    )
    assert [(note["change"], note["step"]) for note in run.changes] == [
        ("scale_loss_during", 30),
        ("cap_second_moment", 30),
    ]
    assert kept[30].loss_scale == kept[31].loss_scale == 0.1
    _, alone = capped  # the cap alone, from the same state
    assert np.array_equal(second_moment(kept[30], start), second_moment(alone[30], start))


def test_four_notes_of_three_changes_load_back_equal(stream, start, tmp_path):
    changes = [
        scale_loss_during(SECOND, 0.1),
        cap_second_moment(stream.task.taught_rows),
        beta2_during(SECOND, 0.9),
    ]
    run = continue_training(start.state, stream, 35, changes=changes)
    assert [(note["change"], note["step"]) for note in run.changes] == [
        ("scale_loss_during", 30),
        ("cap_second_moment", 30),
        ("beta2_during", 30),
        ("beta2_during", 34),
    ]
    save(
        "weaker_second_lesson",
        root=tmp_path,
        vocabulary=VOCABULARY,
        seed=0,
        gap=10,
        loss_scale=0.1,
        condition="beta2 0.9",
        run=run,
    )
    back = load(
        "weaker_second_lesson",
        root=tmp_path,
        vocabulary=VOCABULARY,
        seed=0,
        gap=10,
        loss_scale=0.1,
        condition="beta2 0.9",
    )["run"]
    assert back.changes == run.changes


@pytest.mark.parametrize(
    ("make", "error", "message"),
    [
        (
            lambda: beta2_during((30, 34), 0.99),
            TypeError,
            "beta2_during: lesson must be a Lesson, not tuple",
        ),
        # a lesson of no batches: its onset would set beta2, and no update of the lesson would
        # put the earlier value back
        (
            lambda: beta2_during(Lesson(30, 30), 0.99),
            ValueError,
            "beta2_during: the lesson's exit 30 is not after its onset 30, so it has no batches",
        ),
        (
            lambda: beta2_during(Lesson(30, 29), 0.99),
            ValueError,
            "beta2_during: the lesson's exit 29 is not after its onset 30, so it has no batches",
        ),
        (
            lambda: beta2_during(SECOND, 1.0),
            ValueError,
            "beta2_during: beta2 must be at least 0 and below 1, not 1.0",
        ),
        (
            lambda: beta2_during(SECOND, math.nan),
            ValueError,
            "beta2_during: beta2 must be at least 0 and below 1, not nan",
        ),
        (
            lambda: scale_loss_during((30, 34), 0.5),
            TypeError,
            "scale_loss_during: lesson must be a Lesson, not tuple",
        ),
        (
            lambda: scale_loss_during(SECOND, True),
            TypeError,
            "scale_loss_during: factor must be a number, not True",
        ),
        (
            lambda: scale_loss_during(SECOND, 0.0),
            ValueError,
            "scale_loss_during: factor must be finite and above 0, not 0.0",
        ),
        (
            lambda: scale_loss_during(SECOND, -0.5),
            ValueError,
            "scale_loss_during: factor must be finite and above 0, not -0.5",
        ),
        (
            lambda: scale_loss_during(SECOND, math.inf),
            ValueError,
            "scale_loss_during: factor must be finite and above 0, not inf",
        ),
        (
            lambda: scale_loss_during(SECOND, math.nan),
            ValueError,
            "scale_loss_during: factor must be finite and above 0, not nan",
        ),
    ],
)
def test_refusals_when_a_span_change_is_made(make, error, message):
    with pytest.raises(error, match="^" + re.escape(message)):
        make()


SPAN_REFUSALS = {
    "beta2 for a lesson already begun": (
        lambda: [beta2_during(SHORT.first_lesson, 0.99)],
        ValueError,
        "beta2_during: the lesson's onset 20 is before step 30, where the continuation starts",
    ),
    "a scale for a lesson already begun": (
        lambda: [scale_loss_during(SHORT.first_lesson, 0.5)],
        ValueError,
        "scale_loss_during: the lesson's onset 20 is before step 30, where the continuation starts",
    ),
    "beta2 after a switch to sgd": (
        lambda: [switch_to_sgd(0.01), beta2_during(SECOND, 0.99)],
        TypeError,
        "beta2_during: the optimiser has no betas",
    ),
    "two beta2 on one lesson": (
        lambda: [beta2_during(SECOND, 0.99), beta2_during(SECOND, 0.9)],
        ValueError,
        "beta2_during: another beta2_during has already set beta2 at step 30",
    ),
}


@pytest.mark.parametrize("case", SPAN_REFUSALS)
def test_span_refusals_at_the_first_update(stream, start, case):
    make, error, message = SPAN_REFUSALS[case]
    with pytest.raises(error, match="^" + re.escape(message)):
        continue_training(start.state, stream, 32, changes=make())
    assert_same_optimiser_state(start.state.optimiser, start.optimiser)
