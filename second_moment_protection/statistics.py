"""What a run's answers say about the two lessons, and a value summarised over seeds.

Each probe row holds a vocabulary-1 token and a vocabulary-2 token of two different classes. The
first lesson teaches the class of the vocabulary-1 token, the second lesson the class of the
vocabulary-2 token. An answer is decisive if it names one of those two classes. The first lesson's
preference is the share of decisive answers that name the first lesson's class: 1 when every
decisive answer follows the first lesson, 0 when every one follows the second.

The second lesson is said to hold when the preference is below a cutoff. `second_lesson_held` is the
only place a cutoff is applied.

Across runs, every outcome is the preference at the readout. The paired difference is, seed by
seed, a changed run's outcome minus that of the untouched run of the same seed, summarised over
seeds. The crossing gap is the gap at which the outcome's mean over seeds falls through one half,
interpolated in the logarithm of the gap. The threshold on the write ratio, the second lesson's
summed step size over the first's, is the ratio above which the second lesson is predicted to
hold, chosen to best separate the cells in which it held from those in which it did not.
`threshold_predictions` counts how a threshold does on cells it was not fitted on, and in how many
of them the second lesson held. A run shows the ordinary task when its holdout accuracy at the
readout is at least `TASK_LEVEL`; the preference of a run that does not says nothing about the
lessons. `origin` says what makes two runs the same run, so that a script that reads the runs of
several scripts can count each once.

The excess is the taught rows' median minus the ordinary rows' median of the per-step summary. Its
decay is fitted as a rate per step over a window in which the taught rows are not in a lesson:
between the lessons, or from the second exit to the readout. A rate below 0 means the excess
rose, and a time constant, the rate's inverse, is given only for a rate above 0. At a small
vocabulary ordinary examples still train the taught rows there, so the excess decays more slowly
than `beta2` sets. The multiple, their ratio, is not fitted, because the ordinary level moves.

This module reads a run by its attributes. From the package it imports only `Schedule`, to find the
steps of a run's schedule, and `SUMMARY_COLUMNS`, to find the columns of its second-moment summary.
"""

import math
import operator
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from .moments import SUMMARY_COLUMNS
from .schedule import Schedule

HELD_CUTOFF = 0.5
# the holdout accuracy at the readout from which a run shows the ordinary task; chance is 0.125
TASK_LEVEL = 0.5
# the columns of a run's per-step summary that the excess and the multiple are read from
TAUGHT_MEDIAN = SUMMARY_COLUMNS.index("taught_median")
ORDINARY_MEDIAN = SUMMARY_COLUMNS.index("ordinary_median")
# the windows `decay_time_constant` fits over: after the first lesson, or after the second
WINDOWS = ("first lesson", "second lesson")


class Preference(NamedTuple):
    """The first lesson's preference over a set of answers.

    `value` is the number of answers that name the first lesson's class over the number of
    decisive answers, NaN if none is decisive. `decisive_share` is the number of decisive answers
    over the number of all answers, 0.0 if none is decisive. The share of all answers that name the
    first lesson's class is `value * decisive_share`."""

    value: float
    decisive_share: float


class OverSeeds(NamedTuple):
    """A value over seeds. A seed whose value is NaN is left out of `mean`, `low` and `high`, and
    counted: `counted` of the `seeds` values were kept."""

    mean: float  # NaN if every value is NaN, and so are `low` and `high`
    low: float
    high: float
    counted: int  # how many values were not NaN
    seeds: int  # how many values were given

    def spread(self, form: str = ".3f") -> str:
        """The mean, then the lowest and the highest in brackets, each in the format `form`:
        "0.500 [0.250, 0.750]", or "-0.375 [-0.500, -0.250]" with "+.3f"."""
        return f"{self.mean:{form}} [{self.low:{form}}, {self.high:{form}}]"


def first_lesson_preference(answers, first_lesson_class, second_lesson_class) -> Preference:
    """The first lesson's preference over `answers`, the class the model names for each probe row.

    The three arguments are 1-D integer arrays of one length, of any integer dtype: row i of
    `first_lesson_class` and of `second_lesson_class` holds the two classes the lessons teach for
    row i, which must differ. Every row counts once; the probe set shows each pair in both orders,
    so each pair counts twice.

    TypeError for an array of bools or of anything but integers. ValueError for arrays that are not
    1-D, differ in length or are empty, or for a row whose two classes are equal."""
    arrays = {
        "answers": np.asarray(answers),
        "first_lesson_class": np.asarray(first_lesson_class),
        "second_lesson_class": np.asarray(second_lesson_class),
    }
    for name, array in arrays.items():
        # numpy does not count bool as an integer dtype
        if not np.issubdtype(array.dtype, np.integer):
            raise TypeError(f"{name} must be an array of integers, not of {array.dtype}")
    for name, array in arrays.items():
        if array.ndim != 1:
            raise ValueError(f"{name} must be 1-D, not of shape {array.shape}")
    answers, first, second = arrays.values()
    if not len(answers) == len(first) == len(second):
        raise ValueError(
            f"the arrays differ in length: {len(answers)} answers, "
            f"{len(first)} first-lesson classes, {len(second)} second-lesson classes"
        )
    if len(answers) == 0:
        raise ValueError("there are no answers")
    if np.any(first == second):
        row = int(np.flatnonzero(first == second)[0])
        raise ValueError(f"row {row} has the same class {first[row]} for both lessons")
    names_first = int(np.count_nonzero(answers == first))
    decisive = names_first + int(np.count_nonzero(answers == second))
    value = names_first / decisive if decisive > 0 else math.nan
    return Preference(value, decisive / len(answers))


def preference_at(run, step: int) -> Preference:
    """The first lesson's preference in `run` after `step` updates.

    `run` is read through `evaluation_steps`, `answers`, `first_lesson_class`,
    `second_lesson_class` and `diverged_at`. If the run diverged at or before `step`, it ended
    there and both values are NaN, even when that step was evaluated. Otherwise, if `step` was
    evaluated, the preference of that evaluation's answers. Otherwise ValueError: callers pass a
    step of the schedule, and no other evaluation stands in for it.

    TypeError for a step that is a bool or not an integer; numpy integers are accepted."""
    row = _evaluation(run, step)
    if row is None:
        return Preference(math.nan, math.nan)
    answers = np.asarray(run.answers)[row]
    return first_lesson_preference(answers, run.first_lesson_class, run.second_lesson_class)


def holdout_accuracy_at(run, step: int) -> float:
    """The holdout accuracy in `run` after `step` updates, by the rules of `preference_at`: NaN if
    the run diverged at or before `step`, even when that step was evaluated; otherwise the
    accuracy of that step's evaluation; ValueError if the step was not evaluated.

    `run` is read through `evaluation_steps`, `holdout_accuracy` and `diverged_at`. TypeError for
    a step that is a bool or not an integer; numpy integers are accepted."""
    row = _evaluation(run, step)
    if row is None:
        return math.nan
    return float(np.asarray(run.holdout_accuracy)[row])


def _evaluation(run, step) -> int | None:
    """The index, in `run.evaluation_steps`, of the evaluation after `step` updates, or None if the
    run diverged at or before `step`. The divergence is tested first, so an evaluation kept at the
    divergence is missing too. ValueError if the run had not diverged by `step` and `step` was not
    evaluated. TypeError for a step that is a bool or not an integer; numpy integers are
    accepted."""
    if isinstance(step, bool):
        raise TypeError(f"step must be an integer, not {step!r}")
    try:
        step = operator.index(step)
    except TypeError as error:
        raise TypeError(f"step must be an integer, not {step!r}") from error
    if run.diverged_at is not None and step >= run.diverged_at:
        return None
    rows = np.flatnonzero(np.asarray(run.evaluation_steps) == step)
    if rows.size == 0:
        raise ValueError(f"step {step} was not evaluated in this run")
    return int(rows[0])


def second_lesson_held(preference: float, cutoff: float = HELD_CUTOFF) -> bool:
    """Whether the second lesson holds: the first lesson's preference is below `cutoff`. A
    preference equal to the cutoff is not held.

    ValueError for a cutoff not strictly between 0 and 1, or a preference that is NaN or outside
    [0, 1]."""
    # each comparison is False for NaN, so NaN is refused too
    if not 0.0 < cutoff < 1.0:
        raise ValueError(f"cutoff must be strictly between 0 and 1, not {cutoff}")
    if not 0.0 <= preference <= 1.0:
        raise ValueError(f"preference must be in [0, 1], not {preference}")
    return bool(preference < cutoff)


def held_in_seeds(preferences: Sequence[float], cutoff: float = HELD_CUTOFF) -> str:
    """In how many seeds the second lesson held, as the tables print it, from one preference at
    the readout per seed: "in 2 of 3 seeds". A seed whose preference is NaN, because its run
    diverged or no answer was decisive, has no readout and is counted apart: "in 1 of 2 seeds; 1
    without a readout", or "none of the 2 seeds has a readout", and for one seed "the seed has no
    readout"."""
    kept = [preference for preference in preferences if not math.isnan(preference)]
    missing = len(preferences) - len(kept)
    if not kept and missing == 1:
        return "the seed has no readout"
    if not kept:
        return f"none of the {missing} seeds has a readout"
    held = sum(second_lesson_held(preference, cutoff) for preference in kept)
    text = f"in {held} of {len(kept)} seeds"
    if missing:
        text += f"; {missing} without a readout"
    return text


def shows_the_task(accuracy: float, level: float = TASK_LEVEL) -> bool:
    """Whether a run whose holdout accuracy at the readout is `accuracy` shows the ordinary task:
    the accuracy is at or above `level`. A run that does not show the task says nothing about the
    lessons, whatever its preference. NaN, the accuracy of a run that diverged before the readout,
    does not show it. This is the only place the level is applied."""
    # a comparison with NaN is False
    return bool(accuracy >= level)


def over_seeds(values: Sequence[float]) -> OverSeeds:
    """The mean, lowest and highest of `values`, one value per seed, leaving out and counting the
    values that are NaN. ValueError if `values` is empty or not 1-D."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"values must be a non-empty 1-D sequence, not of shape {values.shape}")
    kept = values[~np.isnan(values)]
    if kept.size == 0:
        return OverSeeds(math.nan, math.nan, math.nan, 0, len(values))
    return OverSeeds(
        float(np.mean(kept)), float(kept.min()), float(kept.max()), len(kept), len(values)
    )


def origin(run) -> dict:
    """What a run was made from: {"seed", "vocabulary", "schedule", "optimiser"}, the last two as
    the run records them, the optimiser being the one it started with. Two runs with equal
    origins are the same run, whichever script saved them, up to the first step at which a change
    acts in either. The dicts are compared, so the order of their names plays no part.

    `run` is read through `seed`, `vocabulary`, `schedule` and `optimiser`."""
    return {
        "seed": run.seed,
        "vocabulary": run.vocabulary,
        "schedule": dict(run.schedule),
        "optimiser": dict(run.optimiser),
    }


def _outcome(run) -> float:
    """The first lesson's preference in `run` at its schedule's readout; NaN if the run diverged
    at or before the readout."""
    return preference_at(run, Schedule(**run.schedule).readout).value


def _by_seed(runs: Sequence, where: str) -> dict:
    """`runs` by their seed. ValueError, naming the seed and `where`, for a seed given twice."""
    by_seed = {}
    for run in runs:
        if run.seed in by_seed:
            raise ValueError(f"seed {run.seed} is given twice among {where}")
        by_seed[run.seed] = run
    return by_seed


def paired_difference(changed: Sequence, untouched: Sequence) -> OverSeeds:
    """Seed by seed, the changed run's preference at the readout minus the untouched run's,
    summarised by `over_seeds` in increasing seed order.

    The runs are paired by their seed, in whatever order they are given. A seed whose changed or
    untouched run has no preference at the readout, as when the run diverged before it, gives NaN,
    which is counted and not averaged.

    ValueError if a seed appears twice on one side, if the two sides hold different seeds or no
    runs, or if the two runs of a seed differ in vocabulary, in schedule or in the settings of the
    optimiser they started with."""
    changed_by_seed = _by_seed(changed, "the changed runs")
    untouched_by_seed = _by_seed(untouched, "the untouched runs")
    if changed_by_seed.keys() != untouched_by_seed.keys():
        raise ValueError(
            f"the changed runs are of seeds {sorted(changed_by_seed)} and the untouched runs of "
            f"seeds {sorted(untouched_by_seed)}; both sides must hold the same seeds"
        )
    if not changed_by_seed:
        raise ValueError("there are no runs to pair")
    differences = []
    for seed in sorted(changed_by_seed):
        one, other = changed_by_seed[seed], untouched_by_seed[seed]
        for name in ("vocabulary", "schedule", "optimiser"):
            if getattr(one, name) != getattr(other, name):
                raise ValueError(
                    f"the two runs of seed {seed} differ in {name}: {getattr(one, name)} changed, "
                    f"{getattr(other, name)} untouched"
                )
        differences.append(_outcome(one) - _outcome(other))
    return over_seeds(differences)


class Crossing(NamedTuple):
    """Where a mean over seeds falls through a level as the gap grows, and the two gaps run that
    bracket it."""

    # where the mean falls through the level, interpolated in ln(gap); None when not bracketed
    gap: float | None
    # the gap just below the crossing, whose mean is at or above the level. With no crossing: the
    # largest gap whose mean is at or above the level, None if there is none
    below: int | None
    # the gap just above the crossing, whose mean is below the level. With no crossing: the
    # smallest gap whose mean is below the level, None if there is none
    above: int | None


def crossing(gaps: Sequence[int], means: Sequence[float], level: float = HELD_CUTOFF) -> Crossing:
    """The first place, going up in gap, where the mean falls from at or above `level` to below
    it: between neighbouring gaps g1 and g2 with means m1 >= level > m2, the crossing is
    interpolated linearly in ln(gap), at exp(ln g1 + (m1 - level) / (m1 - m2) * (ln g2 - ln g1)).
    A mean equal to the level is at or above it, as in `second_lesson_held`. A gap whose mean is
    NaN is left out. Without such a pair the crossing's gap is None, and `below` and `above` are as
    `Crossing` describes. `falls_through` says how many such pairs there are.

    ValueError for sequences of different lengths, or for a gap that is a bool, not an integer, not
    above 0 or given twice; numpy integers are accepted. Every gap is checked, those whose mean is
    NaN too."""
    points = _points(gaps, means)
    for (g1, m1), (g2, m2) in zip(points, points[1:]):
        if m1 >= level > m2:
            fraction = (m1 - level) / (m1 - m2)
            return Crossing(
                math.exp(math.log(g1) + fraction * (math.log(g2) - math.log(g1))), g1, g2
            )
    at_or_above = [gap for gap, mean in points if mean >= level]
    below_level = [gap for gap, mean in points if mean < level]
    return Crossing(None, max(at_or_above, default=None), min(below_level, default=None))


def falls_through(gaps: Sequence[int], means: Sequence[float], level: float = HELD_CUTOFF) -> int:
    """How many times, going up in gap, the mean falls from at or above `level` to below it,
    between neighbouring gaps whose means are not NaN. `crossing` interpolates the first of these;
    more than one means the mean is not monotone in the gap there. Refuses what `crossing`
    refuses."""
    points = _points(gaps, means)
    return sum(m1 >= level > m2 for (_, m1), (_, m2) in zip(points, points[1:]))


def _points(gaps: Sequence[int], means: Sequence[float]) -> list[tuple[int, float]]:
    """(gap, mean) pairs sorted by gap, leaving out those whose mean is NaN, with the gaps
    checked as `crossing` documents."""
    if len(gaps) != len(means):
        raise ValueError(f"gaps and means must be of one length, not {len(gaps)} and {len(means)}")
    checked = []
    for gap in gaps:
        if isinstance(gap, bool):
            raise ValueError(f"a gap must be an integer, not {gap!r}")
        try:
            gap = operator.index(gap)
        except TypeError as error:
            raise ValueError(f"a gap must be an integer, not {gap!r}") from error
        if gap <= 0:
            raise ValueError(f"a gap must be above 0, not {gap}")
        if gap in checked:
            raise ValueError(f"gap {gap} is given twice")
        checked.append(gap)
    means = [float(mean) for mean in means]
    return sorted((gap, mean) for gap, mean in zip(checked, means) if not math.isnan(mean))


def crossing_gap(runs: Sequence) -> Crossing:
    """`crossing` of the preference at the readout, averaged over seeds at each gap: where the
    second lesson starts to hold, on average, as the gap grows. A gap's mean is `over_seeds(...)
    .mean` of its runs' preferences at the readout, so a run without one, as when it diverged, is
    left out of its gap's mean, and a gap whose runs all lack one is left out of the crossing.

    ValueError for no runs, for a seed given twice at one gap, or for runs that differ in
    vocabulary, in the settings of the optimiser they started with, or in any setting of the
    schedule but the gap."""
    return crossing(*_seed_means_by_gap(runs))


def falls_through_gap(runs: Sequence) -> int:
    """`falls_through` of the preference at the readout, averaged over seeds at each gap as
    `crossing_gap` averages it. Refuses what `crossing_gap` refuses."""
    return falls_through(*_seed_means_by_gap(runs))


def _seed_means_by_gap(runs: Sequence) -> tuple[list[int], list[float]]:
    """The gaps of `runs`, increasing, and at each the mean over seeds of the preference at the
    readout, with the checks `crossing_gap` documents."""
    runs = list(runs)
    if not runs:
        raise ValueError("there are no runs")

    def shared(run) -> dict:
        """What the runs must have in common, by the name a message gives it."""
        schedule = {name: value for name, value in run.schedule.items() if name != "gap"}
        return {
            "vocabulary": run.vocabulary,
            "optimiser": run.optimiser,
            "schedule, the gap aside": schedule,
        }

    expected = shared(runs[0])
    for run in runs[1:]:
        for name, value in shared(run).items():
            if value != expected[name]:
                raise ValueError(f"the runs differ in {name}: {expected[name]} and {value}")
    by_gap = {}
    for run in runs:
        by_gap.setdefault(Schedule(**run.schedule).gap, []).append(run)
    gaps = sorted(by_gap)
    means = []
    for gap in gaps:
        by_seed = _by_seed(by_gap[gap], f"the runs at gap {gap}")
        means.append(over_seeds([_outcome(by_seed[seed]) for seed in sorted(by_seed)]).mean)
    return gaps, means


class Threshold(NamedTuple):
    """The threshold on the write ratio that best separates the cells in which the second lesson
    held from those in which it did not, and how many cells it puts on the wrong side."""

    value: float  # NaN when the outcomes are all one way or fewer than two ratios differ
    errors: int  # cells on the wrong side of `value`; 0 when `value` is NaN
    cells: int  # cells counted
    left_out: int  # cells whose ratio or preference is NaN


def predicts_held(ratio: float, threshold: float) -> bool:
    """Whether the second lesson is predicted to hold: the write ratio is above the threshold. A
    ratio equal to the threshold is not. This is the only place the prediction is made.

    ValueError if the ratio or the threshold is NaN."""
    if math.isnan(ratio) or math.isnan(threshold):
        raise ValueError(f"the ratio {ratio} and the threshold {threshold} must not be NaN")
    return bool(ratio > threshold)


def write_ratio_threshold(
    ratios: Sequence[float], preferences: Sequence[float], cutoff: float = HELD_CUTOFF
) -> Threshold:
    """The threshold on the write ratio that best separates the outcomes of cells.

    Cell i has the write ratio `ratios[i]` and the preference `preferences[i]`. Its outcome is
    `second_lesson_held(preferences[i], cutoff)`, and a threshold's prediction for it is
    `predicts_held(ratios[i], threshold)`; an error is a cell whose prediction differs from its
    outcome. The candidates are the midpoints of neighbouring distinct ratios. The one with the
    fewest errors wins; among equals, the one whose two neighbouring ratios are furthest apart;
    then the lowest. A cell whose ratio or preference is NaN is left out and counted in
    `left_out`. When every outcome is the same, no cell is counted or fewer than two distinct
    ratios remain, the value is NaN and the errors 0.

    ValueError for sequences that are not 1-D or that differ in length."""
    ratios = np.asarray(ratios, dtype=np.float64)
    preferences = np.asarray(preferences, dtype=np.float64)
    if ratios.ndim != 1 or preferences.ndim != 1 or len(ratios) != len(preferences):
        raise ValueError(
            "ratios and preferences must be 1-D and of one length, not of shapes "
            f"{ratios.shape} and {preferences.shape}"
        )
    missing = np.isnan(ratios) | np.isnan(preferences)
    cells, left_out = int(np.count_nonzero(~missing)), int(np.count_nonzero(missing))
    kept = ratios[~missing].tolist()
    outcomes = [second_lesson_held(preference, cutoff) for preference in preferences[~missing]]
    distinct = np.unique(ratios[~missing]).tolist()
    if len(set(outcomes)) < 2 or len(distinct) < 2:
        return Threshold(math.nan, 0, cells, left_out)
    candidates = []
    for low, high in zip(distinct, distinct[1:]):
        candidate = (low + high) / 2
        errors = sum(predicts_held(r, candidate) != held for r, held in zip(kept, outcomes))
        candidates.append((errors, -(high - low), candidate))
    errors, _, value = min(candidates)
    return Threshold(value, errors, cells, left_out)


class Predictions(NamedTuple):
    """How a threshold on the write ratio does on cells or runs it was not fitted on. `held`
    says how the outcomes split: a threshold that is right on cells all of one outcome has shown
    nothing about the other."""

    tested: int  # cells with a ratio and a preference
    right: int  # of those, the cells on the side of the threshold that their outcome is on
    held: int  # of those, the cells in which the second lesson held


def threshold_predictions(
    ratios: Sequence[float],
    preferences: Sequence[float],
    threshold: float,
    cutoff: float = HELD_CUTOFF,
) -> Predictions:
    """How many of the cells `threshold` predicts. Cell i has the write ratio `ratios[i]` and the
    preference `preferences[i]`; it is predicted right when `predicts_held(ratios[i], threshold)`
    equals `second_lesson_held(preferences[i], cutoff)`. A cell whose ratio or preference is NaN
    is not tested.

    ValueError for sequences that are not 1-D or that differ in length, and for a threshold that
    is NaN."""
    ratios = np.asarray(ratios, dtype=np.float64)
    preferences = np.asarray(preferences, dtype=np.float64)
    if ratios.ndim != 1 or preferences.ndim != 1 or len(ratios) != len(preferences):
        raise ValueError(
            "ratios and preferences must be 1-D and of one length, not of shapes "
            f"{ratios.shape} and {preferences.shape}"
        )
    if math.isnan(threshold):
        raise ValueError("a threshold that is NaN predicts nothing")
    kept = ~(np.isnan(ratios) | np.isnan(preferences))
    outcomes = [second_lesson_held(preference, cutoff) for preference in preferences[kept]]
    right = sum(
        predicts_held(ratio, threshold) == held for ratio, held in zip(ratios[kept], outcomes)
    )
    return Predictions(len(outcomes), right, sum(outcomes))


def _medians(run) -> tuple[np.ndarray, np.ndarray]:
    """The taught rows' median and the ordinary rows' median after each update of `run`: new
    float64 arrays with one entry per row of `run.second_moment`, NaN from `run.diverged_at` on."""
    second_moment = np.asarray(run.second_moment, dtype=np.float64)
    taught = second_moment[:, TAUGHT_MEDIAN].copy()
    ordinary = second_moment[:, ORDINARY_MEDIAN].copy()
    if run.diverged_at is not None:
        taught[run.diverged_at :] = math.nan
        ordinary[run.diverged_at :] = math.nan
    return taught, ordinary


def excess(run) -> np.ndarray:
    """The excess after each update of `run`: the taught rows' median minus the ordinary rows'
    median, float64 (run.steps + 1,), a new array. It can be negative. NaN where either median is
    NaN, as at step 0 and wherever the optimiser holds no second moment, and at every step from
    `run.diverged_at` on.

    `run` is read through `second_moment` and `diverged_at`."""
    taught, ordinary = _medians(run)
    return taught - ordinary


def taught_multiple(run) -> np.ndarray:
    """The taught rows' median over the ordinary rows' median after each update of `run`, float64
    (run.steps + 1,), a new array. inf where the ordinary median is 0 and the taught median above
    0; NaN where both are 0, where either is NaN and at every step from `run.diverged_at` on. It
    divides only where the ordinary median is above 0, so no numpy warning is raised.

    `run` is read through `second_moment` and `diverged_at`."""
    taught, ordinary = _medians(run)
    multiple = np.full(taught.shape, math.nan)
    # a comparison with NaN is False and raises no warning
    np.divide(taught, ordinary, out=multiple, where=ordinary > 0)
    multiple[(ordinary == 0) & (taught > 0)] = math.inf
    return multiple


def excess_after_change(run) -> float:
    """The excess just after the last change made to the second moment, which the per-step summary
    does not show: the summary of the step at which a change acts is recorded before it acts, and
    the next one after another update.

    `run.changes` is read from the last note back. The first note that holds both
    "taught_median_after" and "ordinary_median_after", as the notes of the cap, the zero and the
    resets do, decides: its taught value minus its ordinary value, or NaN if either is None. NaN
    if no note holds them."""
    for note in reversed(run.changes):
        if "taught_median_after" in note and "ordinary_median_after" in note:
            taught, ordinary = note["taught_median_after"], note["ordinary_median_after"]
            if taught is None or ordinary is None:
                return math.nan
            return float(taught - ordinary)
    return math.nan


class Decay(NamedTuple):
    """How the excess changed over a window in which the taught rows are not in a lesson."""

    # minus the slope of ln(excess) per step: above 0 when the excess fell, below 0 when it rose;
    # NaN when it is missing
    rate: float
    steps: int  # the window's length: the steps from its first step to its last


def decay(run, after: str = "first lesson") -> Decay:
    """The rate at which the excess decays over a window in which the taught rows are not in a
    lesson, and the window's length. After "first lesson" the window runs from the first lesson's
    exit to the second lesson's onset; after "second lesson", from the second lesson's exit to the
    readout. Both ends are included, and the steps come from `Schedule(**run.schedule)`.

    The rate is minus the slope of the least-squares line through ln(excess) against the step,
    per step. Rates average sensibly over runs, where their inverses, time constants, do not. The
    rate is below 0 if the excess rose. It is NaN, the value for missing, if the window holds
    fewer than two steps (lessons back to back, or a readout delay of 0), if the run does not
    reach the window's last step (that step is above `run.steps`, or the run diverged at or before
    it), or if any excess in the window is NaN or not above 0. The length is given in every case.

    `run` is read through `schedule`, `steps`, `second_moment` and `diverged_at`. ValueError for an
    `after` not in `WINDOWS`."""
    if after not in WINDOWS:
        raise ValueError(f"after must be one of {WINDOWS}, not {after!r}")
    schedule = Schedule(**run.schedule)
    if after == "first lesson":
        first, last = schedule.first_lesson.exit, schedule.second_lesson.onset
    else:
        first, last = schedule.second_lesson.exit, schedule.readout
    missing = Decay(math.nan, last - first)
    if first == last:
        return missing
    if last > run.steps or (run.diverged_at is not None and run.diverged_at <= last):
        return missing
    values = excess(run)[first : last + 1]
    # a comparison with NaN is False, so a missing excess is caught here, before the logarithm
    if not np.all(values > 0):
        return missing
    steps = np.arange(first, last + 1, dtype=np.float64)
    slope = np.polyfit(steps, np.log(values), 1)[0]
    # adding 0.0 turns a rate of -0.0, from a slope of exactly 0, into 0.0
    return Decay(float(-slope) + 0.0, last - first)


def decay_time_constant(run, after: str = "first lesson") -> float:
    """The time constant, in updates, of the excess over the window `decay` fits: 1 over its rate
    when the rate is above 0. NaN when the rate is 0, below 0 (the excess rose) or missing: a
    time constant is given only for an excess that decayed.

    `run` is read through `schedule`, `steps`, `second_moment` and `diverged_at`. ValueError for an
    `after` not in `WINDOWS`."""
    rate = decay(run, after).rate
    return 1 / rate if rate > 0 else math.nan


def beta2_time_constant(beta2: float) -> float:
    """-1 / ln(beta2): the time constant, in updates, at which a row's second moment decays when
    its gradient is zero. ValueError unless 0 < beta2 < 1; NaN is refused."""
    beta2 = float(beta2)
    # each comparison is False for NaN, so NaN is refused too
    if not 0.0 < beta2 < 1.0:
        raise ValueError(f"beta2 must be strictly between 0 and 1, not {beta2}")
    return -1 / math.log(beta2)
