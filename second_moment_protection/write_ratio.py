"""The write ratio: how far the second lesson moves a taught row, over how far the first moved it.

A lesson's write to a row is the sum, over the updates that train the lesson's batches, of how far
each update moves the row. The write ratio is the second lesson's write over the first's. A ratio
above 1 means the second lesson moved a taught row more than the first did.

`simulate` gives the ratio for a schedule and Adam's beta2 without training a model. It follows
one coordinate of one taught row through Adam, with each lesson's gradient on every second batch,
as the lessons are built: each rewarded taught token is in every second batch. It can give the
second lesson another beta2 or a scaled gradient, as `changes.beta2_during` and
`changes.scale_loss_during` do, and it gives no value for a condition that edits the second moment
or replaces Adam. `_written` gives the two sums it divides. `simulated` reads from a run's own
notes whether the simulation applies to it, and gives its simulated ratio.

`measured` reads the same ratio from a run: the median over the taught rows of each row's own
ratio, from the writes the run records. The two are different numbers, one of a single coordinate
under a fixed gradient and the other of every taught row of a trained model, and each is compared
only with a threshold fitted to its own kind (`statistics.write_ratio_threshold`).
"""

import math

import numpy as np

from .schedule import Schedule
from .training import adam

# The size of the row's gradient on a batch that trains it. The ratio depends on it only through
# epsilon: by less than 1e-5, relative, over the sweep's cells.
GRADIENT = 1.0


def _written(
    schedule: Schedule,
    beta2: float,
    second_beta2: float | None = None,
    second_scale: float = 1.0,
) -> tuple[float, float]:
    """The summed step sizes of the first lesson and of the second, as Python floats, for one
    coordinate of one taught row trained by Adam from step 0 to the second lesson's exit.

    Adam's learning rate, beta1 and epsilon are `adam()`'s. Its beta2 is `beta2`, except on the
    second lesson's batches when `second_beta2` is given, which then enters both the second moment
    and its bias correction. The update from step k trains batch k with Adam's counter at k + 1.
    The gradient is `GRADIENT` on batches onset, onset + 2, ... of the first lesson,
    `-second_scale * GRADIENT` on the same batches of the second lesson, and 0 on every other
    batch. A lesson's step size is the sum of lr * |m_hat| / (sqrt(v_hat) + epsilon) over every
    update that trains one of its batches, whether that batch has a gradient or not. An update
    between the lessons moves the moments and counts in neither.

    TypeError unless `schedule` is a Schedule. ValueError for a `beta2` or `second_beta2` that
    `adam` refuses, and for a `second_scale` that is not finite and above 0."""
    if not isinstance(schedule, Schedule):
        raise TypeError(f"schedule must be a Schedule, not {schedule!r}")
    settings = adam(beta2)
    beta2_during_second = settings.beta2 if second_beta2 is None else adam(second_beta2).beta2
    second_scale = float(second_scale)
    if not (math.isfinite(second_scale) and second_scale > 0):
        raise ValueError(f"second_scale must be finite and above 0, not {second_scale}")
    learning_rate, beta1, epsilon = settings.learning_rate, settings.beta1, settings.epsilon
    first, second = schedule.first_lesson, schedule.second_lesson
    written = [0.0, 0.0]
    m = v = 0.0
    for step in range(second.exit):
        lesson, g, b2 = None, 0.0, settings.beta2
        if step in first:
            lesson = 0
            if (step - first.onset) % 2 == 0:
                g = GRADIENT
        elif step in second:
            lesson, b2 = 1, beta2_during_second
            if (step - second.onset) % 2 == 0:
                g = -second_scale * GRADIENT
        counter = step + 1
        m = beta1 * m + (1 - beta1) * g
        v = b2 * v + (1 - b2) * g * g
        size = (
            learning_rate
            / (1 - beta1**counter)
            * abs(m)
            / (math.sqrt(v) / math.sqrt(1 - b2**counter) + epsilon)
        )
        if lesson is not None:
            written[lesson] += size
    return written[0], written[1]


def simulate(
    schedule: Schedule,
    beta2: float,
    second_beta2: float | None = None,
    second_scale: float = 1.0,
) -> float:
    """The simulated write ratio: the second lesson's summed step size over the first's, for one
    coordinate of one taught row under Adam, as `_written` computes them, as a Python float.

    `second_beta2`, when it is given, is Adam's beta2 on the second lesson's batches, and
    `second_scale` scales the second lesson's gradient. TypeError unless `schedule` is a Schedule.
    ValueError for a `beta2` or `second_beta2` that `adam` refuses, and for a `second_scale` that
    is not finite and above 0."""
    first, second = _written(schedule, beta2, second_beta2, second_scale)
    return second / first


# the changes whose notes the simulation can follow: a lowered beta2 and a scaled loss
SPAN_CHANGES = ("beta2_during", "scale_loss_during")


def simulated(run) -> float:
    """The simulated write ratio of `run`, read from the run alone: `simulate` of its schedule and
    the beta2 it started with, with the second lesson's beta2 and gradient scale as its notes
    record them. NaN where the simulation does not apply: a run that started with an optimiser
    other than Adam, or that records a change other than a lowered beta2 or a scaled loss on the
    schedule's second lesson, or two values of beta2 on that lesson. Two scales multiply.

    `run` is read through `optimiser`, `schedule` and `changes`; a note is read by the layout
    `changes.beta2_during` and `changes.scale_loss_during` give it."""
    if run.optimiser["name"] != "adam":
        return math.nan
    schedule = Schedule(**run.schedule)
    second = schedule.second_lesson
    second_beta2, second_scale = None, 1.0
    for note in run.changes:
        if note["change"] not in SPAN_CHANGES:
            return math.nan
        if (note["onset"], note["exit"]) != (second.onset, second.exit):
            return math.nan
        if note["change"] == "scale_loss_during":
            second_scale *= note["factor"]
        elif second_beta2 in (None, note["beta2"]):
            second_beta2 = note["beta2"]  # the onset's note and the exit's carry the same value
        else:
            return math.nan  # two values of beta2 on one lesson
    return simulate(
        schedule, run.optimiser["beta2"], second_beta2=second_beta2, second_scale=second_scale
    )


def measured(run) -> float:
    """The write ratio of a run: the median over the taught rows of each row's second-lesson write
    over its first-lesson write, as a Python float.

    `run` is read through its attribute `writes` alone: (2, rows), [lesson, taught row]. A row the
    first lesson did not move, whose first-lesson write is 0, is left out. NaN if any write is NaN,
    as it is for a lesson the run did not finish, or if no row moved in the first lesson.

    ValueError unless `writes` is 2-D with 2 rows."""
    writes = np.asarray(run.writes, dtype=np.float64)
    if writes.ndim != 2 or writes.shape[0] != 2:
        raise ValueError(
            f"writes must be 2-D with a row for each lesson, not of shape {writes.shape}"
        )
    if np.isnan(writes).any():
        return math.nan
    kept = writes[0] > 0
    if not kept.any():
        return math.nan
    return float(np.median(writes[1, kept] / writes[0, kept]))
