"""Changes made to a continuation while it trains.

A change is a function called as `change(step, training)` before every update of a continuation,
with the step and the live `Training`, in the order of the list `continue_training` is given. A
change may edit the optimiser in place, put another optimiser in its place, or set the loss scale
of the coming update. It appends to `training.notes` a dict saying what it did, whose first two
entries are "change", the name of the function that made it, and "step"; the notes become the
run's `changes`, so a saved run says what was done to it.

`cap_second_moment`, `zero_second_moment`, `reset_optimiser` and `switch_to_sgd` act once, before
the first update of a continuation: at the step for which `_first_update` is true. Every change
can be given to any number of continuations. These four keep no flag of their own and no
reference to the training, so each acts once in every continuation it is given to.

`beta2_during` and `scale_loss_during` act on the steps of a lesson, not once. `beta2_during`
sets Adam's beta2 at the lesson's onset and puts the earlier value back right after the lesson's
last update, through a hook it gives the optimiser before that update, so exactly the lesson's
batches train with the new value and a training that ends at the exit holds the earlier value.
It alone holds something between calls, the betas it replaced, and it takes them afresh at every
onset, so it too can be given to any number of continuations. `scale_loss_during` scales the loss
of every batch of the lesson, and the recorded loss stays unscaled. Both refuse a lesson that
began before the continuation starts, since they could not act on all of it. Changes in a list
act in order, so a weaker lesson can be combined with the cap.

The record of a step is taken before that step's changes are called, so a change first shows in
the record of the next step, after an update has been made with it. For that reason the cap, the
zero and the reset note the medians of the taught and the ordinary rows' second moments just
before and just after they act, as the run would record them (`_medians`).

A change indexes a tensor only with a tensor made on that tensor's device, and edits rows by
indexed assignment.
"""

import math
from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor

from .moments import SUMMARY_COLUMNS, cap_target, embedding_second_moment, row_means, summary
from .schedule import Lesson
from .task import Task, query_row
from .training import Change, Training, adam, sgd

MOMENTS = ("both", "v")  # what reset_optimiser zeroes: both of Adam's moments, or the second alone
COUNTERS = ("keep", "restart")  # what reset_optimiser does to Adam's step counters


def _first_update(step: int, training: Training) -> bool:
    """Whether the update from `step` is the first of the continuation. While the changes of a
    continuation are called, `training.run` holds the records it started from, so its `steps` is
    the step it started from."""
    return step == training.run.steps


def _row_kinds(training: Training, v: Tensor) -> dict:
    """What tells the kinds of row apart, as the run records them, in the keywords of
    `moments.summary` and `moments.cap_target`: the task's taught rows as a tensor on `v`'s
    device, the run's seen mask and the query row."""
    model = training.model
    task = Task(model.seed, model.vocabulary)
    return {
        "taught_rows": torch.tensor(task.taught_rows, device=v.device),
        "seen": training.seen,
        "query_row": query_row(model.vocabulary),
    }


def _medians(training: Training, v: Tensor) -> tuple[float | None, float | None]:
    """The taught rows' median and the ordinary rows' median of the embedding's second moment `v`,
    as the run records them: `moments.summary` at "taught_median" and "ordinary_median", with the
    task's taught rows whatever rows a change is given. A median that is NaN, as the ordinary
    median is when no row is ordinary, is given as None. At the first update of a continuation,
    before any change has acted, the two equal the run's last record of them."""
    columns = summary(v, **_row_kinds(training, v))
    taught = float(columns[SUMMARY_COLUMNS.index("taught_median")])
    ordinary = float(columns[SUMMARY_COLUMNS.index("ordinary_median")])
    return (None if math.isnan(taught) else taught), (None if math.isnan(ordinary) else ordinary)


def _median_entries(before: tuple, after: tuple) -> dict:
    """The four medians of a note, from `_medians` just before and just after a change acted."""
    return {
        "taught_median_before": before[0],
        "ordinary_median_before": before[1],
        "taught_median_after": after[0],
        "ordinary_median_after": after[1],
    }


def _rows(rows, name: str) -> np.ndarray:
    """`rows` as a new int64 array, checked for the change `name` when it is made: 1-D, not empty,
    distinct integers at least 0. TypeError for bools or anything that is not an integer (numpy
    does not count bool as an integer type); ValueError otherwise."""
    array = np.asarray(rows)
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"{name}: rows must be integers, not {array.dtype}")
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name}: rows must be a non-empty 1-D array, not of shape {array.shape}")
    if (array < 0).any():
        raise ValueError(f"{name}: rows must be at least 0")
    if len(np.unique(array)) != len(array):
        raise ValueError(f"{name}: rows must not repeat")
    return array.astype(np.int64)


def _second_moment_to_edit(training: Training, rows: np.ndarray, name: str) -> Tensor:
    """The embedding's live second moment, for the change `name` that edits `rows` of it.
    ValueError if the optimiser holds none, or if a row is outside the embedding table."""
    v = embedding_second_moment(training.model, training.optimiser)
    if v is None:
        raise ValueError(f"{name}: the optimiser holds no second moment for the embedding")
    if rows.max() >= v.shape[0]:
        raise ValueError(f"{name}: row {rows.max()} is outside a table of {v.shape[0]} rows")
    return v


def cap_second_moment(rows) -> Change:
    """A change that lowers the embedding's second moment, in each of `rows` whose mean is above
    the ordinary rows' median, to that median.

    It acts once, before the first update of a continuation. The target is `moments.cap_target`
    of the live second moment, with the task's taught rows, the run's seen mask and the query
    row: the ordinary rows' median the run recorded at that step, whatever `rows` are. Every
    column of each of `rows` whose mean is above the target is multiplied by the target over that
    mean, in float32, so the row keeps its shape and its mean lands on the target. The rows at or
    below the target, every other row, the first moment, the step counters, the state of every
    other parameter, the weights and the optimiser's settings are left as they were.

    Note: {"change": "cap_second_moment", "step", "target", "rows": how many were given,
    "lowered": how many were lowered, "before" and "after": the means of `rows`, in their order,
    just before and just after, and the four medians "taught_median_before",
    "ordinary_median_before", "taught_median_after" and "ordinary_median_after"}. The target
    equals "ordinary_median_before".

    `rows` are checked and copied when the change is made: 1-D, not empty, distinct integers at
    least 0 (TypeError for bools or non-integers; ValueError otherwise). Refused at the first
    update, with ValueError: an optimiser that holds no second moment for the embedding, as after
    a switch to SGD; a row outside the embedding table; a target that is not a finite number
    above 0, as after a reset earlier in the same list."""
    name = "cap_second_moment"
    rows = _rows(rows, name)

    def change(step: int, training: Training) -> None:
        if not _first_update(step, training):
            return
        v = _second_moment_to_edit(training, rows, name)
        target = float(cap_target(v, **_row_kinds(training, v)))
        if not (math.isfinite(target) and target > 0):
            raise ValueError(f"{name}: the target {target} is not a finite number above 0")
        medians_before = _medians(training, v)
        index = torch.tensor(rows, device=v.device)
        before = row_means(v)[index]
        lowered = index[before > target]
        # one factor per row for all its columns, in float32
        v[lowered] = v[lowered] * (target / row_means(v)[lowered])[:, None]
        after = row_means(v)[index]
        training.notes.append(
            {
                "change": name,
                "step": step,
                "target": target,
                "rows": len(rows),
                "lowered": int(lowered.numel()),
                "before": before.double().tolist(),
                "after": after.double().tolist(),
                **_median_entries(medians_before, _medians(training, v)),
            }
        )

    return change


def zero_second_moment(rows) -> Change:
    """A change that sets every column of the embedding's second moment in each of `rows` to 0.

    It acts once, before the first update of a continuation. Every other row, the first moment,
    the step counters, the state of every other parameter, the weights and the optimiser's
    settings are left as they were. With the first moment kept, the next update moves each of
    `rows` by lr * m_hat / (sqrt(v_hat) + epsilon) with v_hat from that batch's gradient alone:
    about lr * m_hat / epsilon, 1e5 times m_hat at adam()'s settings, for a row with no gradient
    in that batch.

    Note: {"change": "zero_second_moment", "step", "rows": how many were given, "before": the
    means of `rows`, in their order, just before, and the four medians "taught_median_before",
    "ordinary_median_before", "taught_median_after" and "ordinary_median_after"}, with the
    taught and the ordinary rows those of the task, whatever `rows` are.

    `rows` are checked and copied when the change is made: 1-D, not empty, distinct integers at
    least 0 (TypeError for bools or non-integers; ValueError otherwise). Refused at the first
    update, with ValueError: an optimiser that holds no second moment for the embedding, as after
    a switch to SGD; a row outside the embedding table."""
    name = "zero_second_moment"
    rows = _rows(rows, name)

    def change(step: int, training: Training) -> None:
        if not _first_update(step, training):
            return
        v = _second_moment_to_edit(training, rows, name)
        medians_before = _medians(training, v)
        index = torch.tensor(rows, device=v.device)
        before = row_means(v)[index]
        v[index] = 0.0
        training.notes.append(
            {
                "change": name,
                "step": step,
                "rows": len(rows),
                "before": before.double().tolist(),
                **_median_entries(medians_before, _medians(training, v)),
            }
        )

    return change


def reset_optimiser(moments: str = "both", counters: str = "keep") -> Change:
    """A change that zeroes Adam's moments of every parameter in place: the first and the second
    moment for `moments="both"`, the second alone for "v". With `counters="restart"` it also sets
    every step counter to 0 in place, which stays a float32 tensor; with "keep" the counters carry
    on. ("both", "restart") leaves the optimiser as a new Adam would be.

    It acts once, before the first update of a continuation. The weights, the optimiser's settings
    and the run's seen mask are left as they were, so the rows that are ordinary stay so. With
    `moments="v"` the first moment is kept, and the next update moves each row by
    lr * m_hat / (sqrt(v_hat) + epsilon) with v_hat from that batch's gradient alone: about
    lr * m_hat / epsilon, 1e5 times m_hat at adam()'s settings, for a row with no gradient in that
    batch.

    Note: {"change": "reset_optimiser", "step", "moments", "counters", "tensors": the number of
    parameters whose state was reset, "counter_before": the distinct step counts before, sorted,
    and the four medians of the embedding's second moment "taught_median_before",
    "ordinary_median_before", "taught_median_after" and "ordinary_median_after"}. Both medians
    after are 0.0.

    Refused when the change is made, with ValueError: `moments` not in MOMENTS or `counters` not
    in COUNTERS. Refused at the first update, before anything is edited: an optimiser that is not
    Adam (TypeError), or an Adam that holds no state for a parameter (ValueError), as before its
    first step."""
    name = "reset_optimiser"
    if moments not in MOMENTS:
        raise ValueError(f"{name}: moments must be one of {MOMENTS}, not {moments!r}")
    if counters not in COUNTERS:
        raise ValueError(f"{name}: counters must be one of {COUNTERS}, not {counters!r}")

    def change(step: int, training: Training) -> None:
        if not _first_update(step, training):
            return
        optimiser = training.optimiser
        if not isinstance(optimiser, torch.optim.Adam):
            raise TypeError(f"{name}: the optimiser is not Adam")
        parameters = [
            parameter for group in optimiser.param_groups for parameter in group["params"]
        ]
        # state.get, because indexing the state would add an empty entry for the parameter
        states = [optimiser.state.get(parameter) for parameter in parameters]
        if not all(states):
            raise ValueError(f"{name}: Adam holds no state for a parameter")
        v = embedding_second_moment(training.model, optimiser)
        medians_before = _medians(training, v)
        counter_before = sorted({float(state["step"]) for state in states})
        for state in states:
            state["exp_avg_sq"].zero_()
            if moments == "both":
                state["exp_avg"].zero_()
            if counters == "restart":
                state["step"].zero_()
        training.notes.append(
            {
                "change": name,
                "step": step,
                "moments": moments,
                "counters": counters,
                "tensors": len(states),
                "counter_before": counter_before,
                **_median_entries(medians_before, _medians(training, v)),
            }
        )

    return change


def switch_to_sgd(learning_rate: float) -> Change:
    """A change that puts SGD with momentum 0.9 and `learning_rate` in the optimiser's place, over
    all of the model's parameters. Its momentum starts empty and Adam's moments are dropped.

    It acts once, before the first update of a continuation. The weights and the run's seen mask
    are left as they were, and the run's `optimiser` stays the settings of the one it started
    with.

    Note: {"change": "switch_to_sgd", "step", "optimiser": the SGD's settings(), {"name": "sgd",
    "learning_rate", "momentum"}}.

    Refused when the change is made, with ValueError: a learning rate `training.sgd` refuses."""
    name = "switch_to_sgd"
    try:
        settings = sgd(learning_rate)
    except ValueError as error:
        raise ValueError(f"{name}: {error}") from error

    def change(step: int, training: Training) -> None:
        if not _first_update(step, training):
            return
        training.optimiser = settings.build(training.model.parameters())
        training.notes.append({"change": name, "step": step, "optimiser": settings.settings()})

    return change


def _check_lesson(lesson, name: str) -> None:
    """TypeError, when the change `name` is made, unless `lesson` is a Lesson."""
    if not isinstance(lesson, Lesson):
        raise TypeError(f"{name}: lesson must be a Lesson, not {type(lesson).__name__}")


def _check_lesson_not_begun(step: int, training: Training, lesson: Lesson, name: str) -> None:
    """ValueError, at the first update of a continuation, if `lesson`'s onset is before that
    step: the change `name` could not act on the whole lesson. The usual case is the first lesson
    given by mistake."""
    if _first_update(step, training) and lesson.onset < step:
        raise ValueError(
            f"{name}: the lesson's onset {lesson.onset} is before step {step},"
            " where the continuation starts"
        )


def beta2_during(lesson: Lesson, value: float) -> Change:
    """A change that trains the batches of `lesson` with Adam's beta2 set to `value`.

    At the lesson's onset it keeps the betas of every parameter group of the live optimiser and
    sets each group's to its beta1 and `value`. Before the lesson's last update it gives the
    optimiser a hook that puts the kept betas back right after that update. So exactly the
    lesson's batches train with the new value, and a training that ends at the lesson's exit ends
    with the earlier betas. The optimiser is edited, not rebuilt, so the moments and the step
    counters carry on. If the continuation stops before the lesson's last update, nothing is put
    back. The kept betas are all it holds between calls, and it keeps them afresh at every onset,
    so one change can be given to any number of continuations.

    Notes: at the onset {"change": "beta2_during", "step", "onset", "exit", "beta2": `value`,
    "earlier": the beta2 it replaced}; at the exit, made right after the lesson's last update,
    {"change": "beta2_during", "step": the exit, "onset", "exit", "beta2": `value`, "restored":
    the beta2 it put back}. "earlier" and "restored" are the first parameter group's.

    Refused when the change is made: a `lesson` that is not a Lesson (TypeError); a lesson whose
    exit is not after its onset (ValueError), which has no batches and no last update after which
    the earlier betas would be put back; a `value` `training.adam` refuses (ValueError). Refused
    at the first update of a continuation, with ValueError: a lesson whose onset is before that
    step. Refused at the onset: an optimiser with no betas, as after a switch to SGD (TypeError);
    another beta2_during that has already set beta2 at this step (ValueError), since two on one
    lesson would put the wrong value back. Refused before the lesson's last update, so that no
    restore is noted that did not happen: an optimiser with no betas, as when a switch to SGD
    later in the same list replaced the Adam it set (TypeError)."""
    name = "beta2_during"
    _check_lesson(lesson, name)
    if lesson.exit <= lesson.onset:
        raise ValueError(
            f"{name}: the lesson's exit {lesson.exit} is not after its onset {lesson.onset},"
            " so it has no batches"
        )
    try:
        value = adam(value).beta2
    except ValueError as error:
        raise ValueError(f"{name}: {error}") from error
    kept = None  # the betas of every group, from the lesson's onset to its last update

    def change(step: int, training: Training) -> None:
        nonlocal kept
        _check_lesson_not_begun(step, training, lesson, name)
        span = {"change": name, "step": step, "onset": lesson.onset, "exit": lesson.exit}
        groups = training.optimiser.param_groups
        if step == lesson.onset:
            if not all("betas" in group for group in groups):
                raise TypeError(f"{name}: the optimiser has no betas")
            if any(
                note.get("change") == name and note.get("step") == step and "earlier" in note
                for note in training.notes
            ):
                raise ValueError(
                    f"{name}: another beta2_during has already set beta2 at step {step};"
                    " two on one lesson would put the wrong value back"
                )
            kept = [group["betas"] for group in groups]
            for group in groups:
                group["betas"] = (group["betas"][0], value)
            training.notes.append({**span, "beta2": value, "earlier": float(kept[0][1])})
        if step == lesson.exit - 1 and kept is not None:
            if not all("betas" in group for group in groups):
                raise TypeError(
                    f"{name}: the optimiser has no betas at step {step}, before the lesson's last"
                    " update, to put the earlier beta2 back into"
                )
            note = {**span, "step": lesson.exit, "beta2": value, "restored": float(kept[0][1])}
            training.optimiser.register_step_post_hook(_put_back(kept, training.notes, note))
            kept = None

    return change


def _put_back(betas: list, notes: list, note: dict) -> Callable:
    """A hook for an optimiser's step, as `register_step_post_hook` takes it, that puts `betas`
    back into the optimiser's parameter groups, in order, and appends `note` to `notes`, right
    after the first step it follows; after later steps it does nothing. It holds no reference to
    the training or the optimiser, so it keeps neither alive."""
    pending = True

    def hook(optimiser, args, kwargs) -> None:
        nonlocal pending
        if pending:
            for group, kept in zip(optimiser.param_groups, betas, strict=True):
                group["betas"] = kept
            notes.append(note)
            pending = False

    return hook


def scale_loss_during(lesson: Lesson, factor: float) -> Change:
    """A change that multiplies the loss of every batch of `lesson` by `factor` for its update.

    At every step in the lesson it multiplies `training.loss_scale` by `factor`. The scale is set
    back to 1.0 before every update, so one such change alone sets it and two in one list
    multiply. The loss the run records stays unscaled.

    Note, once, at the onset: {"change": "scale_loss_during", "step", "onset", "exit",
    "factor"}.

    Refused when the change is made: a `lesson` that is not a Lesson (TypeError); a `factor` that
    is a bool (TypeError), or that is not finite and above 0 (ValueError). Refused at the first
    update of a continuation, with ValueError: a lesson whose onset is before that step."""
    name = "scale_loss_during"
    _check_lesson(lesson, name)
    if isinstance(factor, bool):
        raise TypeError(f"{name}: factor must be a number, not {factor!r}")
    factor = float(factor)
    if not (math.isfinite(factor) and factor > 0):
        raise ValueError(f"{name}: factor must be finite and above 0, not {factor}")

    def change(step: int, training: Training) -> None:
        _check_lesson_not_begun(step, training, lesson, name)
        if step not in lesson:
            return
        training.loss_scale *= factor
        if step == lesson.onset:
            training.notes.append(
                {
                    "change": name,
                    "step": step,
                    "onset": lesson.onset,
                    "exit": lesson.exit,
                    "factor": factor,
                }
            )

    return change
