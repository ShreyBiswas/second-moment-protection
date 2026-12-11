import dataclasses
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from second_moment_protection.moments import SUMMARY_COLUMNS
from second_moment_protection.schedule import Schedule
from second_moment_protection.statistics import (
    HELD_CUTOFF,
    ORDINARY_MEDIAN,
    TASK_LEVEL,
    TAUGHT_MEDIAN,
    WINDOWS,
    Crossing,
    Decay,
    OverSeeds,
    Predictions,
    Preference,
    Threshold,
    beta2_time_constant,
    crossing,
    crossing_gap,
    decay,
    decay_time_constant,
    excess,
    excess_after_change,
    falls_through,
    falls_through_gap,
    first_lesson_preference,
    held_in_seeds,
    holdout_accuracy_at,
    origin,
    over_seeds,
    paired_difference,
    predicts_held,
    preference_at,
    second_lesson_held,
    shows_the_task,
    taught_multiple,
    threshold_predictions,
    write_ratio_threshold,
)
from second_moment_protection.training import adam, sgd
from tests.small import SHORT, TINY, VOCABULARY, synthetic_run

ROOT = Path(__file__).resolve().parents[1]
FIRST = np.array([0, 1, 2, 3, 4, 5, 6, 7])  # the first lesson's class of each probe row
SECOND = np.array([1, 2, 3, 4, 5, 6, 7, 0])  # the second lesson's class
MIXED = np.array([0, 2, 2, 0, 4, 6, 3, 7])  # 4 name the first class, 2 the second, 2 neither
NEITHER = (FIRST + 2) % 8  # every answer names a third class


def third_class(first, second):
    """For each row, a class that is neither lesson's."""
    return np.where((first + 1) % 8 != second, (first + 1) % 8, (first + 2) % 8)


def test_the_preference_counts_decisive_answers_only():
    preference = first_lesson_preference(MIXED, FIRST, SECOND)
    assert preference == Preference(0.6666666666666666, 0.75)
    assert type(preference.value) is float and type(preference.decisive_share) is float
    assert first_lesson_preference(FIRST.copy(), FIRST, SECOND) == (1.0, 1.0)
    assert first_lesson_preference(SECOND.copy(), FIRST, SECOND) == (0.0, 1.0)


def test_any_integer_dtype_gives_the_same_preference():
    for dtype in (np.int8, np.uint8, np.int16, np.int32, np.int64):
        assert first_lesson_preference(MIXED.astype(dtype), FIRST.astype(dtype), SECOND) == (
            0.6666666666666666,
            0.75,
        )
    assert first_lesson_preference(MIXED.tolist(), FIRST.tolist(), SECOND.tolist()) == (
        0.6666666666666666,
        0.75,
    )


def test_no_decisive_answer_gives_nan_and_a_share_of_zero():
    preference = first_lesson_preference(NEITHER, FIRST, SECOND)
    assert math.isnan(preference.value) and preference.decisive_share == 0.0


def test_every_probe_row_counts_once():
    rows = np.arange(2240)
    first = rows % 8
    second = (first + 1 + rows % 7) % 8
    answers = np.concatenate([first[:1500], second[1500:1800], third_class(first, second)[1800:]])
    assert first_lesson_preference(answers, first, second) == (
        0.8333333333333334,
        0.8035714285714286,
    )


def not_a_conflict():
    second = SECOND.copy()
    second[3] = FIRST[3]
    return second


@pytest.mark.parametrize(
    ("answers", "first", "second", "error"),
    [
        pytest.param(MIXED.astype(float), FIRST, SECOND, TypeError, id="float-answers"),
        pytest.param(FIRST > 3, FIRST, SECOND, TypeError, id="bool-answers"),
        pytest.param(MIXED, FIRST.astype(float), SECOND, TypeError, id="float-classes"),
        pytest.param(MIXED[:7], FIRST, SECOND, ValueError, id="lengths-differ"),
        pytest.param(
            np.zeros(0, np.int64),
            np.zeros(0, np.int64),
            np.zeros(0, np.int64),
            ValueError,
            id="empty",
        ),
        pytest.param(MIXED, FIRST, not_a_conflict(), ValueError, id="a-row-that-is-not-a-conflict"),
        pytest.param(
            MIXED.reshape(2, 4),
            FIRST.reshape(2, 4),
            SECOND.reshape(2, 4),
            ValueError,
            id="two-dimensional",
        ),
    ],
)
def test_first_lesson_preference_refusals(answers, first, second, error):
    with pytest.raises(error):
        first_lesson_preference(answers, first, second)


def stand_in_run(steps, rows, diverged_at=None):
    """A run as statistics reads it: evaluation steps, answers, probe classes, divergence."""
    return SimpleNamespace(
        evaluation_steps=np.array(steps, dtype=np.int64),
        answers=np.array(rows, dtype=np.int8),
        first_lesson_class=FIRST,
        second_lesson_class=SECOND,
        diverged_at=diverged_at,
    )


RUN = stand_in_run([0, 100, 200], [MIXED, FIRST, SECOND])


def test_preference_at_an_evaluated_step():
    assert preference_at(RUN, 0) == (0.6666666666666666, 0.75)
    assert preference_at(RUN, 100) == (1.0, 1.0)
    assert preference_at(RUN, np.int64(200)) == (0.0, 1.0)


@pytest.mark.parametrize("step", [50, 150, 300, -100])
def test_a_step_that_was_not_evaluated_is_refused(step):
    with pytest.raises(ValueError, match=f"step {step} was not evaluated"):
        preference_at(RUN, step)


def test_after_a_divergence_the_preference_is_missing():
    run = stand_in_run([0, 100], [MIXED, FIRST], diverged_at=150)
    assert preference_at(run, 100) == (1.0, 1.0)
    for step in (150, 200, 12_500):
        value, share = preference_at(run, step)
        assert math.isnan(value) and math.isnan(share)
    # before the divergence and not evaluated: a mistake, not a missing value
    for step in (50, 149):
        with pytest.raises(ValueError):
            preference_at(run, step)


def test_a_divergence_at_an_evaluated_step_leaves_that_step_missing():
    run = stand_in_run([0, 100], [MIXED, FIRST], diverged_at=100)
    assert preference_at(run, 0) == (0.6666666666666666, 0.75)
    # the divergence is tested before the evaluated steps: no value at or after it is reported
    value, share = preference_at(run, 100)
    assert math.isnan(value) and math.isnan(share)


@pytest.mark.parametrize("step", [100.0, True, "100"])
def test_preference_at_refuses_a_step_that_is_not_an_integer(step):
    with pytest.raises(TypeError):
        preference_at(RUN, step)


def test_second_lesson_held():
    assert HELD_CUTOFF == 0.5
    assert [second_lesson_held(p) for p in (0.0, 0.49, 0.5, 0.51, 1.0)] == [
        True,
        True,
        False,
        False,
        False,
    ]
    assert second_lesson_held(0.29, cutoff=0.3) is True
    assert second_lesson_held(0.3, cutoff=0.3) is False
    assert second_lesson_held(np.float64(0.25)) is True  # a Python bool, whatever the input type


@pytest.mark.parametrize(
    ("preference", "cutoff"),
    [(math.nan, 0.5), (-0.1, 0.5), (1.2, 0.5), (0.4, 1.0), (0.4, 0.0), (0.4, math.nan)],
)
def test_second_lesson_held_refusals(preference, cutoff):
    with pytest.raises(ValueError):
        second_lesson_held(preference, cutoff)


def test_in_how_many_seeds_the_second_lesson_held():
    assert held_in_seeds([0.25, 0.75, 0.4]) == "in 2 of 3 seeds"
    # a preference of one half is not held, and a seed without a readout is counted apart
    assert held_in_seeds([0.25, math.nan, 0.5]) == "in 1 of 2 seeds; 1 without a readout"
    assert held_in_seeds([math.nan, math.nan]) == "none of the 2 seeds has a readout"
    assert held_in_seeds([math.nan]) == "the seed has no readout"


def test_over_seeds():
    # the mean is 0.25; the median (0.125) and the middle of the range (0.5) differ from it
    result = over_seeds([0.25, 0.0, 1.0, 0.125, 0.0, 0.125])
    assert result == OverSeeds(0.25, 0.0, 1.0, 6, 6)
    assert type(result.mean) is float and type(result.counted) is int and type(result.seeds) is int
    assert over_seeds(np.array([0.5])) == (0.5, 0.5, 0.5, 1, 1)


def test_a_value_over_seeds_is_printed_as_its_mean_then_its_lowest_and_highest():
    values = over_seeds([0.25, 0.75, math.nan, 0.5])
    assert values.spread() == "0.500 [0.250, 0.750]"
    assert values.spread("+.3f") == "+0.500 [+0.250, +0.750]"
    assert over_seeds([-0.5, -0.25]).spread("+.3f") == "-0.375 [-0.500, -0.250]"
    assert over_seeds([1234.5, 0.001]).spread(".3g") == "617 [0.001, 1.23e+03]"
    assert over_seeds([math.nan]).spread() == "nan [nan, nan]"
    assert f"{values.spread():22}|" == "0.500 [0.250, 0.750]  |"  # a str, padded like one


def test_the_origin_of_a_run_is_what_it_was_made_from():
    run = synthetic_run(SHORT, seed=3)
    assert origin(run) == {
        "seed": 3,
        "vocabulary": VOCABULARY,
        "schedule": SHORT.settings(),
        "optimiser": adam().settings(),
    }
    # the same settings in another order, as a saved run gives them back, are the same origin
    reordered = dataclasses.replace(
        run,
        schedule=dict(sorted(run.schedule.items())),
        optimiser=dict(reversed(run.optimiser.items())),
    )
    assert list(reordered.schedule) != list(run.schedule)
    assert list(reordered.optimiser) != list(run.optimiser)
    assert origin(reordered) == origin(run) and origin(reordered) in [origin(run)]
    # what the run recorded since plays no part, and each of the four values does
    changed = synthetic_run(SHORT, {SHORT.readout: 0}, seed=3, steps=44, changes=[{"step": 30}])
    assert origin(changed) == origin(run)
    others = (
        synthetic_run(SHORT, seed=4),
        synthetic_run(SHORT, seed=3, vocabulary=4096),
        synthetic_run(dataclasses.replace(SHORT, gap=20), seed=3),
        synthetic_run(SHORT, seed=3, optimiser=adam(0.99)),
        synthetic_run(SHORT, seed=3, optimiser=sgd(0.03)),
    )
    assert all(origin(other) != origin(run) for other in others)
    origin(run)["schedule"]["gap"] = 0  # a copy: the run keeps its own
    assert run.schedule == SHORT.settings()


def test_over_seeds_leaves_out_and_counts_missing_values():
    result = over_seeds([0.2, math.nan, 0.4])
    assert result.mean == pytest.approx(0.3, abs=1e-12)
    assert (result.low, result.high, result.counted, result.seeds) == (0.2, 0.4, 2, 3)
    nothing = over_seeds([math.nan, math.nan])
    assert all(math.isnan(value) for value in nothing[:3]) and nothing[3:] == (0, 2)


@pytest.mark.parametrize("values", [[], np.zeros((2, 3)), np.array(0.5)])
def test_over_seeds_refusals(values):
    with pytest.raises(ValueError):
        over_seeds(values)


def test_statistics_imports_the_schedule_and_the_summary_columns_only():
    code = "\n".join(
        [
            "import sys",
            "import second_moment_protection.statistics",
            "names = sorted(m for m in sys.modules if m.startswith('second_moment_protection'))",
            "print(names, 'torch' in sys.modules)",
        ]
    )
    finished = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    names = [
        "second_moment_protection",
        "second_moment_protection.moments",
        "second_moment_protection.schedule",
        "second_moment_protection.statistics",
    ]
    assert finished.stdout.strip() == f"{names} True"


def test_a_synthetic_run_has_the_shape_of_a_run_and_the_preferences_asked_for():
    run = synthetic_run(SHORT, {40: 560, 44: 0})
    assert (run.seed, run.vocabulary, run.steps, run.diverged_at, run.changes) == (
        0,
        VOCABULARY,
        60,
        None,
        (),
    )
    assert run.schedule == SHORT.settings() and run.optimiser == adam().settings()
    assert (
        tuple(run.evaluation_steps) == SHORT.evaluations and run.evaluation_steps.dtype == np.int64
    )
    assert run.answers.shape == (7, 2240) and run.answers.dtype == np.int8
    assert [preference_at(run, step) for step in (34, 40, 44)] == [
        (0.5, 1.0),
        (0.25, 1.0),
        (0.0, 1.0),
    ]
    assert run.loss.shape == (60,) and not run.loss.any()
    assert run.second_moment.shape == (61, 7) and np.isnan(run.second_moment).all()
    assert run.writes.shape == (2, 256) and run.taught_second_moment.shape == (4, 256)
    assert run.holdout_accuracy.shape == (7,)


def test_a_synthetic_run_that_stops_or_diverges():
    stopped = synthetic_run(SHORT, steps=44, optimiser=sgd(0.1), seed=3)
    assert (stopped.steps, stopped.seed, stopped.optimiser["name"]) == (44, 3, "sgd")
    assert tuple(stopped.evaluation_steps) == (0, 20, 24, 34, 40, 44)
    diverged = synthetic_run(SHORT, diverged_at=40)
    assert (diverged.steps, tuple(diverged.evaluation_steps)) == (40, (0, 20, 24, 34))
    assert math.isnan(preference_at(diverged, 40).value)
    with pytest.raises(ValueError):
        synthetic_run(SHORT, second_moment=np.zeros((60, 7)))


ACCURACY = np.array([0.125, 0.25, 0.375, 0.5, 0.625])  # at steps 0, 20, 24, 34 and 40


def test_holdout_accuracy_at_an_evaluated_step():
    run = dataclasses.replace(synthetic_run(SHORT, steps=40), holdout_accuracy=ACCURACY)
    assert [holdout_accuracy_at(run, step) for step in (0, 20, 24, 34, 40)] == ACCURACY.tolist()
    assert holdout_accuracy_at(run, np.int64(34)) == 0.5
    assert type(holdout_accuracy_at(run, 34)) is float


def test_holdout_accuracy_at_follows_the_rules_of_preference_at():
    # diverged at 44 with the evaluation at 44 kept, as when the loss of batch 44 was not finite
    run = dataclasses.replace(
        synthetic_run(SHORT, steps=44), diverged_at=44, holdout_accuracy=np.append(ACCURACY, 0.75)
    )
    assert holdout_accuracy_at(run, 40) == 0.625
    for step in (44, 60):
        assert math.isnan(holdout_accuracy_at(run, step))
    for step in (30, 41):
        with pytest.raises(ValueError, match=f"step {step} was not evaluated"):
            holdout_accuracy_at(run, step)
    for step in (40.0, True, "40"):
        with pytest.raises(TypeError):
            holdout_accuracy_at(run, step)


def readout_runs(first_lesson_answers_by_seed, schedule=SHORT, **settings):
    """One synthetic run per seed, with k answers naming the first lesson's class at the readout."""
    return [
        synthetic_run(schedule, {schedule.readout: k}, seed=seed, **settings)
        for seed, k in first_lesson_answers_by_seed.items()
    ]


def test_the_paired_difference_pairs_runs_by_seed():
    changed = readout_runs({0: 0, 1: 560})  # preferences 0.0 and 0.25
    untouched = readout_runs({1: 1680, 0: 2240})  # 0.75 and 1.0, given in the other order
    assert paired_difference(changed, untouched) == OverSeeds(-0.75, -1.0, -0.5, 2, 2)
    assert paired_difference(untouched, changed) == OverSeeds(0.75, 0.5, 1.0, 2, 2)


def test_a_seed_without_a_readout_is_counted_not_averaged():
    changed = [readout_runs({0: 0})[0], synthetic_run(SHORT, seed=1, diverged_at=40)]
    untouched = readout_runs({0: 2240, 1: 1680})
    assert paired_difference(changed, untouched) == OverSeeds(-1.0, -1.0, -1.0, 1, 2)


@pytest.mark.parametrize(
    ("changed", "untouched"),
    [
        pytest.param(readout_runs({0: 0}), readout_runs({0: 0, 1: 0}), id="seeds-differ"),
        pytest.param(readout_runs({0: 0}) * 2, readout_runs({0: 0}), id="a-seed-twice"),
        pytest.param([], [], id="no-runs"),
        pytest.param(
            readout_runs({0: 0}, dataclasses.replace(SHORT, end=80)),
            readout_runs({0: 0}),
            id="schedules-differ",
        ),
        pytest.param(
            readout_runs({0: 0}, vocabulary=512), readout_runs({0: 0}), id="vocabularies-differ"
        ),
        pytest.param(
            readout_runs({0: 0}, optimiser=adam(0.99)), readout_runs({0: 0}), id="optimisers-differ"
        ),
    ],
)
def test_paired_difference_refusals(changed, untouched):
    with pytest.raises(ValueError):
        paired_difference(changed, untouched)


def test_the_crossing_is_interpolated_in_the_logarithm_of_the_gap():
    found = crossing((100, 400), (0.75, 0.25))
    assert found.gap == pytest.approx(200.0, rel=1e-12)  # sqrt(100 * 400); 250 in the gap itself
    assert (found.below, found.above) == (100, 400) and type(found.gap) is float
    # 839.857 if interpolated in the gap itself
    assert crossing((700, 1000), (0.5533076454198411, 0.4389602148936109)).gap == pytest.approx(
        826.6312274133921, rel=1e-12
    )
    assert crossing((400, 100), (0.25, 0.75)) == found  # taken in increasing gap, as given or not


def test_a_mean_equal_to_the_level_is_at_or_above_it():
    found = crossing((100, 200, 400), (0.6, 0.5, 0.4))
    assert found.gap == pytest.approx(200.0, rel=1e-12) and (found.below, found.above) == (200, 400)


def test_the_first_crossing_counts_and_a_missing_mean_is_left_out():
    found = crossing((100, 200, 400, 800), (0.6, 0.4, 0.6, 0.3))
    assert found.gap == pytest.approx(math.sqrt(20_000), rel=1e-12) and (
        found.below,
        found.above,
    ) == (100, 200)
    found = crossing((100, 200, 400), (0.75, math.nan, 0.25))
    assert found.gap == pytest.approx(200.0, rel=1e-12) and (found.below, found.above) == (100, 400)


@pytest.mark.parametrize(
    ("gaps", "means", "expected"),
    [
        pytest.param((160, 200), (0.458, 0.076), Crossing(None, None, 160), id="every-mean-below"),
        pytest.param(
            (300, 3000), (0.9, 0.6), Crossing(None, 3000, None), id="every-mean-at-or-above"
        ),
        pytest.param(
            (100, 200), (0.3, 0.7), Crossing(None, 200, 100), id="rising-through-the-level"
        ),
        pytest.param((100, 200), (math.nan, math.nan), Crossing(None, None, None), id="no-mean"),
    ],
)
def test_a_crossing_that_is_not_bracketed(gaps, means, expected):
    assert crossing(gaps, means) == expected


@pytest.mark.parametrize(
    ("gaps", "means"),
    [
        pytest.param((100, 100), (0.75, 0.25), id="a-gap-twice"),
        pytest.param((0, 100), (0.75, 0.25), id="a-gap-of-zero"),
        pytest.param((-100, 100), (0.75, 0.25), id="a-negative-gap"),
        pytest.param((100.5, 200), (0.75, 0.25), id="a-gap-that-is-not-an-integer"),
        pytest.param((100, 200), (0.75,), id="lengths-differ"),
    ],
)
def test_crossing_refusals(gaps, means):
    with pytest.raises(ValueError):
        crossing(gaps, means)
    with pytest.raises(ValueError):
        falls_through(gaps, means)


@pytest.mark.parametrize(
    ("gaps", "means", "falls"),
    [
        pytest.param((100, 400), (0.75, 0.25), 1, id="once"),
        pytest.param((100, 200, 400, 800), (0.6, 0.4, 0.6, 0.3), 2, id="twice"),
        pytest.param((800, 400, 200, 100), (0.3, 0.6, 0.4, 0.6), 2, id="in-any-order"),
        # a mean equal to the level is at or above it
        pytest.param((100, 200, 400), (0.6, 0.5, 0.4), 1, id="through-the-level-itself"),
        pytest.param((100, 200, 400), (0.75, math.nan, 0.25), 1, id="a-missing-mean-left-out"),
        pytest.param((100, 200), (0.3, 0.7), 0, id="rising"),
        pytest.param((160, 200), (0.458, 0.076), 0, id="every-mean-below"),
        pytest.param((100, 200), (math.nan, math.nan), 0, id="no-mean"),
    ],
)
def test_how_many_times_the_mean_falls_through_the_level(gaps, means, falls):
    assert falls_through(gaps, means) == falls


# two gaps, both read at an evaluated readout: 44 and 74
SHORT_GAP, LONG_GAP = dataclasses.replace(SHORT, end=80), dataclasses.replace(SHORT, gap=40, end=80)


def test_the_crossing_gap_of_runs_is_that_of_their_seed_means():
    # means 0.875 at gap 10 and 0.125 at gap 40: the crossing is at sqrt(10 * 40)
    runs = readout_runs({0: 2240, 1: 1680}, SHORT_GAP) + readout_runs({0: 0, 1: 560}, LONG_GAP)
    found = crossing_gap(runs)
    assert found.gap == pytest.approx(20.0, rel=1e-12) and (found.below, found.above) == (10, 40)
    # a seed without a readout is left out of its gap's mean, as if it were not given
    runs[0] = synthetic_run(SHORT_GAP, seed=0, diverged_at=40)
    assert crossing_gap(runs).gap == pytest.approx(10 * 4**0.4, rel=1e-12)
    assert crossing_gap(runs[1:]) == crossing_gap(runs)


@pytest.mark.parametrize(
    "runs",
    [
        pytest.param([], id="no-runs"),
        pytest.param(readout_runs({0: 0}, SHORT_GAP) * 2, id="a-seed-twice-at-one-gap"),
        pytest.param(
            readout_runs({0: 0}, SHORT_GAP)
            + readout_runs({0: 0}, dataclasses.replace(LONG_GAP, end=100)),
            id="ends-differ",
        ),
        pytest.param(
            readout_runs({0: 0}, SHORT_GAP) + readout_runs({0: 0}, LONG_GAP, vocabulary=512),
            id="vocabularies-differ",
        ),
        pytest.param(
            readout_runs({0: 0}, SHORT_GAP) + readout_runs({0: 0}, LONG_GAP, optimiser=adam(0.99)),
            id="optimisers-differ",
        ),
    ],
)
def test_crossing_gap_refusals(runs):
    with pytest.raises(ValueError):
        crossing_gap(runs)
    with pytest.raises(ValueError):
        falls_through_gap(runs)


def test_the_falls_of_runs_are_those_of_their_seed_means():
    # four gaps of one schedule, read at the readouts 44, 74, 114 and 134
    schedules = [dataclasses.replace(SHORT, gap=gap, end=140) for gap in (10, 40, 80, 100)]
    # means 0.875 at gap 10, 0.125 at 40 and 0.75 at 80: one fall, then a rise
    runs = (
        readout_runs({0: 2240, 1: 1680}, schedules[0])
        + readout_runs({0: 0, 1: 560}, schedules[1])
        + readout_runs({0: 1680}, schedules[2])
    )
    assert falls_through_gap(runs) == 1
    # and with 0 at gap 100, a second fall
    assert falls_through_gap(runs + readout_runs({0: 0}, schedules[3])) == 2


def test_predicts_held():
    assert [predicts_held(ratio, 0.625) for ratio in (0.5, 0.625, 0.75)] == [False, False, True]
    assert predicts_held(np.float64(0.75), np.float64(0.625)) is True
    for ratio, threshold in ((math.nan, 0.625), (0.75, math.nan)):
        with pytest.raises(ValueError):
            predicts_held(ratio, threshold)


def errors_of(threshold, ratios, preferences):
    """The cells on the wrong side of `threshold`, counted with the two definitions."""
    return sum(
        predicts_held(r, threshold) != second_lesson_held(p) for r, p in zip(ratios, preferences)
    )


@pytest.mark.parametrize(
    ("ratios", "preferences", "expected"),
    [
        pytest.param(
            (0.25, 0.5, 0.75, 1.0), (0.9, 0.7, 0.3, 0.1), Threshold(0.625, 0, 4, 0), id="separable"
        ),
        # 0.375 and 1.0 each put one cell on the wrong side; 1.0 lies between ratios 0.5 apart
        pytest.param(
            (0.25, 0.5, 0.75, 1.25),
            (0.9, 0.1, 0.9, 0.1),
            Threshold(1.0, 1, 4, 0),
            id="the-widest-interval",
        ),
        # 0.375 and 0.875 each one error, both between ratios 0.25 apart: the lower
        pytest.param(
            (0.25, 0.5, 0.75, 1.0, 1.25),
            (0.9, 0.1, 0.9, 0.1, 0.1),
            Threshold(0.375, 1, 5, 0),
            id="the-lowest",
        ),
        # a preference of 0.5 is not held
        pytest.param(
            (0.25, 0.5, 0.75), (0.9, 0.5, 0.1), Threshold(0.625, 0, 3, 0), id="at-the-cutoff"
        ),
        pytest.param(
            (0.75, 0.25, 1.0, 0.5),
            (0.3, 0.9, 0.1, 0.7),
            Threshold(0.625, 0, 4, 0),
            id="in-any-order",
        ),
    ],
)
def test_the_threshold_that_best_separates_outcomes(ratios, preferences, expected):
    found = write_ratio_threshold(ratios, preferences)
    assert found == expected
    assert type(found.value) is float and type(found.errors) is int
    assert errors_of(found.value, ratios, preferences) == found.errors


def test_cells_with_a_missing_value_are_left_out_and_counted():
    found = write_ratio_threshold(
        (0.25, 0.5, 0.6, 0.75, 1.0, math.nan), (0.9, 0.7, math.nan, 0.3, 0.1, 0.2)
    )
    assert found == Threshold(0.625, 0, 4, 2)


@pytest.mark.parametrize(
    ("ratios", "preferences", "cells"),
    [
        pytest.param((0.25, 0.5, 0.75), (0.1, 0.2, 0.3), 3, id="every-second-lesson-held"),
        pytest.param((0.25, 0.5, 0.75), (0.9, 0.8, 0.5), 3, id="no-second-lesson-held"),
        pytest.param((0.5, 0.5), (0.9, 0.1), 2, id="one-ratio"),
        pytest.param((math.nan, math.nan), (0.9, 0.1), 0, id="no-cell"),
    ],
)
def test_no_threshold_when_nothing_separates(ratios, preferences, cells):
    found = write_ratio_threshold(ratios, preferences)
    assert math.isnan(found.value) and found[1:] == (0, cells, len(ratios) - cells)


@pytest.mark.parametrize(
    ("ratios", "preferences"),
    [
        pytest.param((0.25, 0.5), (0.9,), id="lengths-differ"),
        pytest.param(np.ones((2, 2)), np.ones((2, 2)), id="two-dimensional"),
    ],
)
def test_write_ratio_threshold_refusals(ratios, preferences):
    with pytest.raises(ValueError):
        write_ratio_threshold(ratios, preferences)


def test_a_threshold_is_tested_on_how_many_it_predicts_and_how_many_held():
    # above 0.625 the second lesson is predicted to hold: the cells at 0.75 and 1.0 held, the one
    # at 0.5 did not, the one at 0.25 held against the prediction, and two cells miss a value
    found = threshold_predictions(
        (0.25, 0.5, 0.75, 1.0, math.nan, 0.875), (0.3, 0.7, 0.1, 0.2, 0.1, math.nan), 0.625
    )
    assert found == Predictions(tested=4, right=3, held=3)
    assert all(type(count) is int for count in found)
    # a preference of one half is not held, and a ratio equal to the threshold predicts no hold
    assert threshold_predictions((0.625, 0.75), (0.5, 0.5), 0.625) == Predictions(2, 1, 0)


def test_a_score_on_outcomes_all_one_way_says_so_beside_it():
    # every cell is on the right side, and in none did the second lesson hold
    assert threshold_predictions((0.25, 0.5), (0.9, 0.8), 0.625) == Predictions(2, 2, 0)
    assert threshold_predictions((), (), 0.625) == Predictions(0, 0, 0)
    assert threshold_predictions((math.nan,), (0.1,), 0.625) == Predictions(0, 0, 0)


@pytest.mark.parametrize(
    ("ratios", "preferences", "threshold"),
    [
        pytest.param((0.25, 0.5), (0.9,), 0.625, id="lengths-differ"),
        pytest.param(np.ones((2, 2)), np.ones((2, 2)), 0.625, id="two-dimensional"),
        pytest.param((0.25,), (0.9,), math.nan, id="no-threshold"),
    ],
)
def test_threshold_predictions_refusals(ratios, preferences, threshold):
    with pytest.raises(ValueError):
        threshold_predictions(ratios, preferences, threshold)


def test_a_run_shows_the_task_from_a_holdout_accuracy_of_one_half():
    assert TASK_LEVEL == 0.5  # chance is 0.125, and a run that learned the task is near 1
    assert [shows_the_task(accuracy) for accuracy in (0.125, 0.4995, 0.5, 1.0)] == [
        False,
        False,
        True,
        True,
    ]
    # a run that diverged before the readout has no accuracy there, and shows nothing
    assert shows_the_task(math.nan) is False and shows_the_task(np.float64(0.75)) is True


def with_medians(schedule, taught, ordinary, **settings):
    """A synthetic run of `schedule` whose summary holds the taught and ordinary medians given, one
    per step from 0, and NaN in the other five columns."""
    second_moment = np.full((len(taught), len(SUMMARY_COLUMNS)), math.nan)
    second_moment[:, SUMMARY_COLUMNS.index("taught_median")] = taught
    second_moment[:, SUMMARY_COLUMNS.index("ordinary_median")] = ordinary
    return synthetic_run(schedule, steps=len(taught) - 1, second_moment=second_moment, **settings)


def test_the_columns_read():
    assert (TAUGHT_MEDIAN, ORDINARY_MEDIAN) == (1, 3)
    assert WINDOWS == ("first lesson", "second lesson")


def test_the_excess_and_the_multiple_are_read_from_the_two_medians():
    second_moment = np.random.default_rng(0).uniform(0.5, 2.0, size=(61, 7))
    run = synthetic_run(SHORT, second_moment=second_moment)
    assert np.array_equal(excess(run), second_moment[:, 1] - second_moment[:, 3])
    assert np.array_equal(taught_multiple(run), second_moment[:, 1] / second_moment[:, 3])
    assert excess(run).dtype == np.float64 and excess(run).shape == (61,)


@pytest.mark.filterwarnings("error")
def test_the_multiple_where_the_ordinary_median_is_zero_or_missing():
    run = with_medians(
        TINY,
        [2.0, 3.0, 0.0, 0.0, math.nan, 1.0, 1.0, 1.0, 1.0],
        [1.0, 0.0, 0.0, 2.0, 1.0, math.nan, 4.0, 4.0, 4.0],
    )
    multiple = taught_multiple(run)
    assert multiple[[0, 1, 3, 6]].tolist() == [2.0, math.inf, 0.0, 0.25]
    assert np.isnan(multiple[[2, 4, 5]]).all()  # 0 over 0, and a median missing
    # the excess can be negative
    assert excess(run)[3] == -2.0 and np.isnan(excess(run)[[4, 5]]).all()


# SHORT's two windows: the excess halves every update from the first exit (24) to the second onset
# (30), and every two updates from the second exit (34) to the readout (44)
STEPS = np.arange(61)
TAUGHT_MEDIANS = np.where(
    (STEPS >= 24) & (STEPS <= 30),
    1 + 64 * 2.0 ** -(STEPS - 24),
    np.where((STEPS >= 34) & (STEPS <= 44), 1 + 1024 * 0.5 ** ((STEPS - 34) / 2), 1.0),
)


def test_the_excess_in_both_windows():
    run = with_medians(SHORT, TAUGHT_MEDIANS, 1.0)
    assert [excess(run)[step] for step in (24, 30, 34, 44)] == [64.0, 1.0, 1024.0, 32.0]
    assert taught_multiple(run)[30] == 2.0
    assert decay_time_constant(run) == pytest.approx(1 / math.log(2), rel=1e-12)
    assert decay_time_constant(run, after="first lesson") == decay_time_constant(run)
    assert decay_time_constant(run, after="second lesson") == pytest.approx(
        2 / math.log(2), rel=1e-12
    )
    assert type(decay_time_constant(run)) is float


def test_the_decay_is_fitted_as_a_rate_beside_the_window_s_length():
    run = with_medians(SHORT, TAUGHT_MEDIANS, 1.0)
    # the excess halves every update over the 6 steps from 24 to 30, and every two updates over
    # the 10 steps from 34 to 44
    between, after = decay(run), decay(run, after="second lesson")
    assert between.rate == pytest.approx(math.log(2), rel=1e-12) and between.steps == 6
    assert after.rate == pytest.approx(math.log(2) / 2, rel=1e-12) and after.steps == 10
    assert decay(run, after="first lesson") == between
    assert type(between.rate) is float and type(between.steps) is int
    # the time constant is the inverse of the rate
    assert decay_time_constant(run) == 1 / between.rate


def test_steps_outside_the_window_do_not_enter():
    taught = TAUGHT_MEDIANS.copy()
    taught[[23, 31, 33, 45]] = [5.0, 0.0, math.nan, -3.0]  # just outside both windows
    run = with_medians(SHORT, taught, 1.0)
    assert decay_time_constant(run) == pytest.approx(1 / math.log(2), rel=1e-12)
    assert decay_time_constant(run, after="second lesson") == pytest.approx(
        2 / math.log(2), rel=1e-12
    )


# lessons of one step at 1 and 5, readout 6: the window between them is steps 2 to 5
HALVING = Schedule(1, 4, 1, readout_delay=0, end=6)
# an excess of 8, 4, 2, 1 over 0.5 in the window
HALVING_TAUGHT = [0.5, 0.5, 8.5, 4.5, 2.5, 1.5, 0.5]


def test_an_excess_that_halves_every_update():
    assert decay_time_constant(with_medians(HALVING, HALVING_TAUGHT, 0.5)) == pytest.approx(
        1 / math.log(2), rel=1e-12
    )
    assert decay(with_medians(HALVING, HALVING_TAUGHT, 0.5)).steps == 3


def test_the_time_constant_of_a_flat_or_growing_excess():
    # a time constant is given only for a rate above 0; the rate itself is given either way
    flat = with_medians(HALVING, [0.5, 0.5, 1.5, 1.5, 1.5, 1.5, 0.5], 0.5)
    assert math.isnan(decay_time_constant(flat))
    assert decay(flat) == Decay(0.0, 3) and math.copysign(1.0, decay(flat).rate) == 1.0
    growing = with_medians(HALVING, [0.5, 0.5, 1.5, 2.5, 4.5, 8.5, 0.5], 0.5)
    assert math.isnan(decay_time_constant(growing))
    assert decay(growing).rate == pytest.approx(-math.log(2), rel=1e-12)


def test_the_rate_beta2_sets():
    schedule = Schedule(100, 3000, 156, readout_delay=100, end=3500)
    run = with_medians(schedule, 1e-8 + 3e-6 * 0.999 ** np.arange(3501), 1e-8)
    for after in WINDOWS:
        assert decay_time_constant(run, after=after) == pytest.approx(
            beta2_time_constant(0.999), rel=1e-9
        )
        assert decay(run, after=after).rate == pytest.approx(-math.log(0.999), rel=1e-9)


@pytest.mark.parametrize(
    "run",
    [
        pytest.param(
            with_medians(HALVING, [0.5, 0.5, 0.5, 4.5, 2.5, 1.5, 0.5], 0.5),
            id="an-excess-of-zero-at-the-first-step",
        ),
        pytest.param(
            with_medians(HALVING, [0.5, 0.5, 8.5, 4.5, math.nan, 1.5, 0.5], 0.5),
            id="a-missing-excess-inside",
        ),
        pytest.param(
            with_medians(HALVING, [0.5, 0.5, 8.5, 4.5, 2.5, 0.25, 0.5], 0.5),
            id="a-negative-excess-at-the-last-step",
        ),
        pytest.param(
            with_medians(HALVING, HALVING_TAUGHT[:5], 0.5), id="stopped-before-the-window-ends"
        ),
        pytest.param(
            with_medians(HALVING, HALVING_TAUGHT[:6], 0.5, diverged_at=5),
            id="diverged-at-the-window-end",
        ),
        pytest.param(synthetic_run(HALVING, optimiser=sgd(0.1)), id="sgd"),
        pytest.param(with_medians(TINY, [1.0] * 9, 0.5), id="lessons-back-to-back"),
    ],
)
@pytest.mark.filterwarnings("error")
def test_a_window_without_a_time_constant(run):
    assert math.isnan(decay_time_constant(run))
    assert math.isnan(decay(run).rate)


def test_a_window_s_length_is_given_without_a_rate():
    # the run stops before the window's last step, which the schedule still places
    assert decay(with_medians(HALVING, HALVING_TAUGHT[:5], 0.5)).steps == 3
    assert decay(with_medians(TINY, [1.0] * 9, 0.5)).steps == 0  # lessons back to back


def test_a_window_of_one_step_after_the_second_lesson():
    # HALVING's readout delay is 0: the window after the second lesson is step 6 alone
    assert math.isnan(
        decay_time_constant(with_medians(HALVING, HALVING_TAUGHT, 0.5), after="second lesson")
    )
    window = decay(with_medians(HALVING, HALVING_TAUGHT, 0.5), after="second lesson")
    assert math.isnan(window.rate) and window.steps == 0


def test_a_run_that_stops_at_the_window_end_reaches_it():
    assert decay_time_constant(with_medians(HALVING, HALVING_TAUGHT[:6], 0.5)) == pytest.approx(
        1 / math.log(2), rel=1e-12
    )


def test_steps_from_a_divergence_on_are_missing():
    run = with_medians(HALVING, HALVING_TAUGHT[:6], 0.5, diverged_at=5)
    assert excess(run)[4] == 2.0 and math.isnan(excess(run)[5])
    assert math.isnan(taught_multiple(run)[5])


@pytest.mark.filterwarnings("error")
def test_under_sgd_there_is_no_excess():
    run = synthetic_run(SHORT, optimiser=sgd(0.1))
    assert np.isnan(excess(run)).all() and np.isnan(taught_multiple(run)).all()
    assert math.isnan(decay_time_constant(run)) and math.isnan(
        decay_time_constant(run, after="second lesson")
    )


def test_decay_time_constant_refuses_another_window():
    with pytest.raises(ValueError):
        decay_time_constant(with_medians(HALVING, HALVING_TAUGHT, 0.5), after="gap")
    with pytest.raises(ValueError):
        decay(with_medians(HALVING, HALVING_TAUGHT, 0.5), after="gap")


def test_beta2_time_constant():
    expected = [99.49916247342207, 999.4999166249727, 9999.499991667351]  # -1 / ln(beta2)
    assert [beta2_time_constant(b) for b in (0.99, 0.999, 0.9999)] == pytest.approx(
        expected, rel=1e-12
    )
    for beta2 in (0.0, 1.0, -0.5, math.nan):
        with pytest.raises(ValueError):
            beta2_time_constant(beta2)


def note(change, taught_after, ordinary_after):
    return {
        "change": change,
        "step": 30,
        "taught_median_after": taught_after,
        "ordinary_median_after": ordinary_after,
    }


SPAN = {
    "change": "beta2_during",
    "step": 30,
    "onset": 30,
    "exit": 34,
    "beta2": 0.9,
    "earlier": 0.999,
}


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        pytest.param([note("cap_second_moment", 0.75, 0.25)], 0.5, id="a-cap"),
        pytest.param(
            [note("zero_second_moment", 0.0, 0.5), note("cap_second_moment", 0.75, 0.25), SPAN],
            0.5,
            id="the-last-note-that-holds-them",
        ),
        pytest.param(
            [note("cap_second_moment", 0.75, 0.25), note("zero_second_moment", 0.0, 0.5)],
            -0.5,
            id="in-order",
        ),
    ],
)
def test_the_excess_after_a_change_is_read_from_its_note(changes, expected):
    assert excess_after_change(synthetic_run(SHORT, changes=changes)) == expected


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param([], id="no-change"),
        pytest.param([SPAN], id="a-change-that-notes-no-medians"),
        pytest.param([note("reset_optimiser", 0.0, None)], id="no-ordinary-rows"),
        pytest.param(
            [note("cap_second_moment", 0.75, 0.25), note("reset_optimiser", None, 0.0)],
            id="the-last-holds-none",
        ),
    ],
)
def test_no_excess_after_a_change(changes):
    assert math.isnan(excess_after_change(synthetic_run(SHORT, changes=changes)))
