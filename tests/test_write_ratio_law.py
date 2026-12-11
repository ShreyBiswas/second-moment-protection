import dataclasses
import math

import numpy as np
import pytest

import style
from second_moment_protection.results import RESULTS_VARIABLE, load, save, saved_keys
from second_moment_protection.statistics import Threshold, write_ratio_threshold
from second_moment_protection.training import adam, sgd
from second_moment_protection.write_ratio import simulate, simulated
from tests.small import SHORT, TWO_GAPS, VOCABULARY, experiment, synthetic_run

NAME = "write_ratio_law"
OTHERS = ("gap_decides", "remove_the_excess", "weaker_second_lesson", "without_adam")
FAR = dataclasses.replace(SHORT, gap=40, end=80)  # second lesson 60 to 64, readout 74
LATE = dataclasses.replace(SHORT, first_onset=24)  # a later first lesson, as gap_decides.py has
SPAN = {"onset": 30, "exit": 34}  # SHORT's second lesson
BETA2_09 = [
    {"change": "beta2_during", "step": 30, **SPAN, "beta2": 0.9, "earlier": 0.999},
    {"change": "beta2_during", "step": 34, **SPAN, "beta2": 0.9, "restored": 0.999},
]
SCALE_01 = {"change": "scale_loss_during", "step": 30, **SPAN, "factor": 0.1}
CAP = {
    "change": "cap_second_moment",
    "step": 30,
    "taught_median_after": 0.75,
    "ordinary_median_after": 0.25,
}
SWITCH = {
    "change": "switch_to_sgd",
    "step": 30,
    "optimiser": {"name": "sgd", "learning_rate": 0.03, "momentum": 0.9},
}
NONE_SHOWN = {"first_lesson": 0.0, "second_lesson": 0.0, "either": 0.0}
# the sweep: beta2 0.999 at gaps 10, 20 and 40, two seeds each, as (preference, measured ratio)
SWEEP = {
    SHORT: ((0.75, 0.5), (0.875, 0.25)),
    TWO_GAPS[1]: ((0.25, 1.5), (0.625, 0.75)),
    FAR: ((0.125, 2.0), (0.25, 1.25)),
}
NOTHING_TO_TEST = (
    "  against the thresholds: no simulated threshold to test; no measured threshold to test"
)
LEFT_OUT = "; runs left out: "
FITTED = " the same as beta2_sweep's up to the readout"
TESTED_ABOVE = " the same as a run tested above"
NO_TASK = " not showing the task at the readout (a holdout accuracy below 0.5, or none)"
ALL_ONE_WAY = "are all one way, or fewer than two of their ratios differ; 0 left out"


def made(schedule, preference, ratio, **settings):
    """A run made without training, with this preference at the readout and every taught row's
    second-lesson write `ratio` times its first-lesson write."""
    writes = np.stack([np.ones(256), np.full(256, ratio)])
    return synthetic_run(
        schedule, {schedule.readout: round(preference * 2240)}, writes=writes, **settings
    )


def save_sweep_cell(seed, schedule, preference, ratio):
    key = {
        "vocabulary": VOCABULARY,
        "seed": seed,
        "beta2": 0.999,
        "gap": schedule.gap,
        "lesson_steps": 4,
    }
    save(
        "beta2_sweep",
        **key,
        run=made(schedule, preference, ratio, seed=seed),
        probe_pairs_shown=NONE_SHOWN,
    )


def save_sweep():
    for schedule, runs in SWEEP.items():
        for seed, (preference, ratio) in enumerate(runs):
            save_sweep_cell(seed, schedule, preference, ratio)


def save_others():
    """Runs of the other four scripts, of seed 0, made without training. gap_decides.py's runs at
    first onset 20 and the untouched continuation are the sweep's runs of seed 0 up to the readout:
    they have its seed, schedule and optimiser, and no changes."""
    for schedule, preference, ratio in (
        (SHORT, 0.75, 0.5),
        (TWO_GAPS[1], 0.25, 1.5),
        (LATE, 0.875, 0.25),
    ):
        save(
            "gap_decides",
            vocabulary=VOCABULARY,
            seed=0,
            first_onset=schedule.first_onset,
            gap=schedule.gap,
            run=made(schedule, preference, ratio),
        )
    remove = {
        "untouched": (0.75, 0.5, ()),
        "beta2 0.9": (0.25, 0.5, BETA2_09),
        "cap": (0.25, 2.0, (CAP,)),
    }
    for condition, (preference, ratio, changes) in remove.items():
        save(
            "remove_the_excess",
            vocabulary=VOCABULARY,
            seed=0,
            gap=10,
            condition=condition,
            run=made(SHORT, preference, ratio, changes=changes),
        )
    weaker = made(SHORT, 0.25, 2.0, changes=(SCALE_01, *BETA2_09))
    save(
        "weaker_second_lesson",
        vocabulary=VOCABULARY,
        seed=0,
        gap=10,
        loss_scale=0.1,
        condition="beta2 0.9",
        run=weaker,
    )
    from_the_start = made(SHORT, 0.75, 0.5, optimiser=sgd(0.03))
    save(
        "without_adam",
        vocabulary=VOCABULARY,
        seed=0,
        gap=10,
        condition="sgd from the start",
        learning_rate=0.03,
        run=from_the_start,
    )
    # a run from the start that diverged at step 5, as SGD at a high rate can
    diverged = synthetic_run(SHORT, diverged_at=5, optimiser=sgd(30.0))
    save(
        "without_adam",
        vocabulary=VOCABULARY,
        seed=0,
        gap=10,
        condition="sgd from the start",
        learning_rate=30.0,
        run=diverged,
    )
    switched = made(SHORT, 0.75, 1.5, changes=(SWITCH,))
    save(
        "without_adam",
        vocabulary=VOCABULARY,
        seed=0,
        gap=10,
        condition="switch to sgd at the second onset",
        learning_rate=0.03,
        run=switched,
    )


def table(name):
    saved = load(NAME, vocabulary=VOCABULARY, table=name)
    return {key: value for key, value in saved.items() if key not in ("key", "provenance")}


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))
    return tmp_path


def test_the_constants_at_the_top():
    script = experiment(NAME)
    assert (script.NAME, script.SWEEP, script.SEEDS) == (NAME, "beta2_sweep", (0, 1, 2, 3, 4, 5))
    assert script.OTHERS == OTHERS


@pytest.mark.parametrize(
    ("run", "expected"),
    [
        pytest.param(synthetic_run(SHORT), 0.3563327542430966, id="no-change"),
        pytest.param(
            synthetic_run(SHORT, optimiser=adam(0.99)),
            simulate(SHORT, 0.99),
            id="the-beta2-it-started-with",
        ),
        pytest.param(synthetic_run(SHORT, changes=BETA2_09), 0.30256234865826, id="beta2-lowered"),
        pytest.param(
            synthetic_run(SHORT, changes=BETA2_09[:1]),
            0.30256234865826,
            id="stopped-inside-the-lesson",
        ),
        pytest.param(
            synthetic_run(SHORT, changes=[SCALE_01]), 0.39236024924235074, id="a-weaker-lesson"
        ),
        pytest.param(
            synthetic_run(
                SHORT, changes=[{**SCALE_01, "factor": 0.5}, {**SCALE_01, "factor": 0.2}]
            ),
            0.39236024924235074,
            id="two-scales-multiply",
        ),
        pytest.param(
            synthetic_run(SHORT, changes=[SCALE_01, *BETA2_09]), 1.8217734357522353, id="both"
        ),
        pytest.param(synthetic_run(SHORT, changes=[CAP]), math.nan, id="a-cap"),
        pytest.param(
            synthetic_run(SHORT, changes=[SCALE_01, CAP]), math.nan, id="a-weaker-lesson-and-a-cap"
        ),
        pytest.param(synthetic_run(SHORT, changes=[SWITCH]), math.nan, id="a-switch-to-sgd"),
        pytest.param(
            synthetic_run(SHORT, changes=[{**note, "onset": 20, "exit": 24} for note in BETA2_09]),
            math.nan,
            id="beta2-lowered-in-the-first-lesson",
        ),
        pytest.param(synthetic_run(SHORT, optimiser=sgd(0.03)), math.nan, id="sgd-from-the-start"),
        pytest.param(
            synthetic_run(SHORT, changes=[BETA2_09[0], {**BETA2_09[1], "beta2": 0.99}]),
            math.nan,
            id="two-values-of-beta2-on-one-lesson",
        ),
    ],
)
def test_the_simulated_ratio_is_read_from_the_run_alone(run, expected):
    # the values on SHORT at beta2 0.999 were computed in advance with a gradient of 1.0
    assert simulated(run) == pytest.approx(expected, rel=1e-12, nan_ok=True)


def test_the_thresholds_are_fitted_on_the_sweep_alone(results, capsys):
    save_sweep()
    save_others()
    experiment(NAME).main(vocabulary=VOCABULARY, seeds=(0, 1))
    simulated = [simulate(schedule, 0.999) for schedule in SWEEP]
    # 0.8125, 0.4375, 0.1875
    means = [np.mean([preference for preference, _ in runs]) for runs in SWEEP.values()]
    expected = write_ratio_threshold(simulated, means)
    assert expected == Threshold((simulated[0] + simulated[1]) / 2, 0, 3, 0)
    assert table("thresholds")["simulated"].tolist() == list(expected)
    # fitted run by run: the cell means of the measured ratio would put it at 0.75 instead
    assert table("thresholds")["measured"].tolist() == [1.0, 0.0, 6.0, 0.0]
    lines = capsys.readouterr().out.splitlines()
    fitted = f"the simulated threshold is {expected.value:.3f}, fitted on 3 cells of beta2_sweep: "
    assert fitted + "0 on the wrong side, 0 left out" in lines
    fitted = "the measured threshold is 1.000, fitted on 6 runs of beta2_sweep: "
    assert fitted + "0 on the wrong side, 0 left out" in lines


def test_each_source_s_table(results, capsys):
    save_sweep()
    save_others()
    experiment(NAME).main(vocabulary=VOCABULARY, seeds=(0, 1))
    assert {key["table"] for key in saved_keys(NAME)} == {"thresholds", "beta2_sweep", *OTHERS}
    sweep = table("beta2_sweep")
    assert set(sweep) == {
        "seed",
        "beta2",
        "gap",
        "lesson_steps",
        "preference",
        "decisive_share",
        "holdout_accuracy",
        "measured",
        "simulated",
    }
    assert (
        sweep["gap"].tolist() == [10, 10, 20, 20, 40, 40] and sweep["seed"].tolist() == [0, 1] * 3
    )
    assert sweep["preference"].tolist() == [0.75, 0.875, 0.25, 0.625, 0.125, 0.25]
    assert sweep["decisive_share"].tolist() == [1.0] * 6
    assert sweep["holdout_accuracy"].tolist() == [1.0] * 6
    assert sweep["measured"].tolist() == [0.5, 0.25, 1.5, 0.75, 2.0, 1.25]
    assert sweep["simulated"].tolist() == [
        simulate(schedule, 0.999) for schedule in SWEEP for _ in range(2)
    ]
    remove = table("remove_the_excess")
    assert (
        remove["condition"].tolist() == ["beta2 0.9", "cap", "untouched"]
        and remove["condition"].dtype.kind == "U"
    )
    assert remove["simulated"][0] == simulate(SHORT, 0.999, second_beta2=0.9) and math.isnan(
        remove["simulated"][1]
    )
    assert remove["simulated"][2] == simulate(SHORT, 0.999) and remove["measured"].tolist() == [
        0.5,
        2.0,
        0.5,
    ]
    weaker = table("weaker_second_lesson")
    assert weaker["loss_scale"].tolist() == [0.1] and weaker["loss_scale"].dtype == np.float64
    assert weaker["simulated"].tolist() == [
        simulate(SHORT, 0.999, second_beta2=0.9, second_scale=0.1)
    ]
    assert table("gap_decides")["first_onset"].tolist() == [20, 20, 24]
    without = table("without_adam")
    assert (
        without["learning_rate"].tolist() == [0.03, 30.0, 0.03]
        and np.isnan(without["simulated"]).all()
    )
    # the run that diverged at step 5 is saved with no preference, no measured ratio and no
    # holdout accuracy at the readout
    assert math.isnan(without["preference"][1]) and math.isnan(without["measured"][1])
    assert math.isnan(without["holdout_accuracy"][1])
    assert (without["preference"][0], without["measured"][0]) == (0.75, 0.5)


def test_the_other_scripts_test_the_thresholds(results, capsys):
    save_sweep()
    save_others()
    experiment(NAME).main(vocabulary=VOCABULARY, seeds=(0, 1))
    lines = capsys.readouterr().out.splitlines()
    counts = {
        "gap_decides": (3, 3),
        "remove_the_excess": (3, 3),
        "weaker_second_lesson": (1, 1),
        "without_adam": (3, 3),
    }
    tested = {
        source: lines[lines.index(f"{source}: {runs} runs") + cells + 1]
        for source, (runs, cells) in counts.items()
    }
    against = "  against the thresholds: the simulated threshold predicts "
    measured = "; the measured threshold predicts "
    # gap_decides: the two runs at first onset 20 are the sweep's and test nothing; the run at first
    # onset 24, not held, is below both thresholds
    assert tested["gap_decides"] == (
        against
        + "1 of 1 cells (the second lesson held in 0 of them)"
        + measured
        + "1 of 1 runs (the second lesson held in 0 of them)"
        + LEFT_OUT
        + "2"
        + FITTED
    )
    # remove_the_excess: the untouched run is the sweep's; beta2 0.9 held with low ratios of both
    # kinds; the cap is measured only
    assert tested["remove_the_excess"] == (
        against
        + "0 of 1 cells (the second lesson held in 1 of them)"
        + measured
        + "1 of 2 runs (the second lesson held in 2 of them)"
        + LEFT_OUT
        + "1"
        + FITTED
    )
    assert tested["weaker_second_lesson"] == (
        against
        + "1 of 1 cells (the second lesson held in 1 of them)"
        + measured
        + "1 of 1 runs (the second lesson held in 1 of them)"
    )
    # without_adam: SGD from the start and a switch to SGD have a measured ratio only, and the run
    # that diverged shows no task at the readout
    assert tested["without_adam"] == (
        "  against the thresholds: no cell has a simulated ratio"
        + measured
        + "1 of 2 runs (the second lesson held in 0 of them)"
        + LEFT_OUT
        + "1"
        + NO_TASK
    )
    cap = "  condition cap, gap 10; seeds 0: preference 0.250 [0.250, 0.250], "
    assert cap + "measured ratio 2.000 [2.000, 2.000], simulated does not apply" in lines
    diverged = "  condition sgd from the start, gap 10, learning rate 30.0; seeds 0: "
    assert (
        diverged
        + "preference nan [nan, nan], measured ratio nan [nan, nan], simulated does not apply"
        in lines
    )


def test_the_counts_of_the_test_are_saved_with_the_thresholds(results, capsys):
    save_sweep()
    save_others()
    experiment(NAME).main(vocabulary=VOCABULARY, seeds=(0, 1))
    thresholds = table("thresholds")
    # per source: [tested, right, held] for each kind, and the runs left out as the same as the
    # sweep's, as the same as a run tested above, and as not showing the task
    counts = {
        "gap_decides": ([1, 1, 0], [1, 1, 0], [2, 0, 0]),
        "remove_the_excess": ([1, 0, 1], [2, 1, 2], [1, 0, 0]),
        "weaker_second_lesson": ([1, 1, 1], [1, 1, 1], [0, 0, 0]),
        "without_adam": ([0, 0, 0], [2, 1, 0], [0, 0, 1]),
    }
    for source, (by_simulated, by_measured, left_out) in counts.items():
        assert thresholds[f"{source}_simulated"].tolist() == by_simulated, source
        assert thresholds[f"{source}_measured"].tolist() == by_measured, source
        assert thresholds[f"{source}_left_out"].tolist() == left_out, source
        assert thresholds[f"{source}_left_out"].dtype == np.int64


def test_the_thresholds_record_the_sweep_s_table_they_were_fitted_on(results, capsys):
    save_sweep()
    script = experiment(NAME)
    script.main(vocabulary=VOCABULARY, seeds=(0, 1))
    first = table("thresholds")["fitted_on"]
    # the digest of the table as saved, which figures/style.py computes the same way to check
    # that the thresholds it draws were fitted on the table it draws
    assert first.tolist() == [
        style.table_digest(load(NAME, vocabulary=VOCABULARY, table="beta2_sweep"))
    ]
    script.main(vocabulary=VOCABULARY, seeds=(0,))  # another table: seed 0's rows alone
    second = table("thresholds")["fitted_on"]
    assert second.tolist() == [
        style.table_digest(load(NAME, vocabulary=VOCABULARY, table="beta2_sweep"))
    ]
    assert second.tolist() != first.tolist()


def test_a_run_that_two_sources_hold_is_tested_once(results, capsys):
    save_sweep()
    # seed 1's run at first onset 24 is not one of the sweep's, and remove_the_excess.py holds the
    # same run, untouched, up to the readout
    run = made(LATE, 0.875, 0.25, seed=1)
    save("gap_decides", vocabulary=VOCABULARY, seed=1, first_onset=24, gap=10, run=run)
    save("remove_the_excess", vocabulary=VOCABULARY, seed=1, gap=10, condition="untouched", run=run)
    experiment(NAME).main(vocabulary=VOCABULARY, seeds=(0, 1))
    lines = capsys.readouterr().out.splitlines()
    tested = [line for line in lines if line.startswith("  against the thresholds: ")]
    assert tested == [
        "  against the thresholds: the simulated threshold predicts 1 of 1 cells (the second"
        " lesson held in 0 of them); the measured threshold predicts 1 of 1 runs (the second"
        " lesson held in 0 of them)",
        "  against the thresholds: no cell with a simulated ratio is left to test; no run with"
        " a measured ratio is left to test" + LEFT_OUT + "1" + TESTED_ABOVE,
    ]
    thresholds = table("thresholds")
    assert thresholds["gap_decides_measured"].tolist() == [1, 1, 0]
    assert thresholds["remove_the_excess_measured"].tolist() == [0, 0, 0]
    assert thresholds["remove_the_excess_left_out"].tolist() == [0, 1, 0]


NOT_LEFT = (
    "no cell with a simulated ratio is left to test; no run with a measured ratio is left to test"
)


@pytest.mark.parametrize(
    ("lacks", "first", "later", "left_out"),
    [
        # no answer at the readout is decisive, so the run has no preference: neither threshold
        # tests it, and the later source tests nothing either
        pytest.param("preference", NOT_LEFT, NOT_LEFT, [0, 0, 0], id="tested-by-neither"),
        # the run has no measured ratio, and the simulated threshold alone tests it
        pytest.param(
            "measured ratio",
            "the simulated threshold predicts 1 of 1 cells (the second lesson held in 0 of them);"
            " no run has a measured ratio",
            "no cell with a simulated ratio is left to test; no run has a measured ratio"
            + LEFT_OUT
            + "1"
            + TESTED_ABOVE,
            [0, 1, 0],
            id="tested-by-one",
        ),
    ],
)
def test_a_run_is_the_same_as_a_run_tested_above_only_once_a_threshold_tested_it(
    results, capsys, lacks, first, later, left_out
):
    save_sweep()
    # seed 1's run at first onset 24 is not one of the sweep's, and remove_the_excess.py holds the
    # same run, untouched, up to the readout
    run = made(LATE, 0.875, math.nan if lacks == "measured ratio" else 0.25, seed=1)
    if lacks == "preference":
        answers = run.answers.copy()
        answers[run.evaluation_steps.tolist().index(LATE.readout)] = 2  # neither lesson's class
        run = dataclasses.replace(run, answers=answers)
    save("gap_decides", vocabulary=VOCABULARY, seed=1, first_onset=24, gap=10, run=run)
    save("remove_the_excess", vocabulary=VOCABULARY, seed=1, gap=10, condition="untouched", run=run)
    experiment(NAME).main(vocabulary=VOCABULARY, seeds=(0, 1))
    lines = capsys.readouterr().out.splitlines()
    tested = [line for line in lines if line.startswith("  against the thresholds: ")]
    assert tested == ["  against the thresholds: " + first, "  against the thresholds: " + later]
    assert table("thresholds")["remove_the_excess_left_out"].tolist() == left_out


def test_a_model_at_chance_says_nothing_about_the_lessons(results, capsys):
    save_sweep()
    # a run from the start that never learned the task: its holdout accuracy is chance, and its
    # preference of one half would count as a right prediction below the measured threshold
    at_chance = made(SHORT, 0.5, 0.25, optimiser=sgd(0.08))
    at_chance = dataclasses.replace(
        at_chance, holdout_accuracy=np.full_like(at_chance.holdout_accuracy, 0.125)
    )
    save(
        "without_adam",
        vocabulary=VOCABULARY,
        seed=0,
        gap=10,
        condition="sgd from the start",
        learning_rate=0.08,
        run=at_chance,
    )
    experiment(NAME).main(vocabulary=VOCABULARY, seeds=(0,))
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1] == (
        "  against the thresholds: no cell has a simulated ratio; no run with a measured ratio is"
        " left to test" + LEFT_OUT + "1" + NO_TASK
    )
    assert table("without_adam")["holdout_accuracy"].tolist() == [0.125]
    thresholds = table("thresholds")
    assert thresholds["without_adam_measured"].tolist() == [0, 0, 0]
    assert thresholds["without_adam_left_out"].tolist() == [0, 0, 1]


def test_without_the_sweep_there_is_no_threshold(results, capsys):
    save_others()
    experiment(NAME).main(vocabulary=VOCABULARY, seeds=(0,))
    lines = capsys.readouterr().out.splitlines()
    assert lines[1:3] == [
        "beta2_sweep: no runs saved at vocabulary 256",
        "no threshold: beta2_sweep has no runs saved at vocabulary 256",
    ]
    thresholds = table("thresholds")
    assert np.isnan(thresholds["simulated"]).all() and np.isnan(thresholds["measured"]).all()
    assert "fitted_on" not in thresholds  # there is no table of the sweep to have fitted them on
    # the other sources are still read
    assert table("gap_decides")["measured"].tolist() == [0.5, 1.5, 0.25]
    assert lines.count(NOTHING_TO_TEST) == 4


def test_a_sweep_whose_outcomes_are_all_one_way_gives_no_threshold(results, capsys):
    for schedule in (SHORT, TWO_GAPS[1]):  # one seed, and the second lesson held at both gaps
        save_sweep_cell(0, schedule, 0.25, 1.5)
    save(
        "gap_decides",
        vocabulary=VOCABULARY,
        seed=0,
        first_onset=24,
        gap=10,
        run=made(LATE, 0.75, 0.5),
    )
    experiment(NAME).main(vocabulary=VOCABULARY, seeds=(0,))
    lines = capsys.readouterr().out.splitlines()
    assert (
        "no simulated threshold: the outcomes of the 2 cells of beta2_sweep " + ALL_ONE_WAY in lines
    )
    assert (
        "no measured threshold: the outcomes of the 2 runs of beta2_sweep " + ALL_ONE_WAY in lines
    )
    simulated = table("thresholds")["simulated"]
    assert math.isnan(simulated[0]) and simulated[1:].tolist() == [0.0, 2.0, 0.0]
    assert NOTHING_TO_TEST in lines


def test_a_second_call_keeps_the_table_of_a_source_without_runs_of_its_seeds(results, capsys):
    save_sweep()
    save_others()
    script = experiment(NAME)
    script.main(vocabulary=VOCABULARY, seeds=(0, 1))
    script.main(vocabulary=VOCABULARY, seeds=(1,))  # the other scripts' runs are all of seed 0
    kept = " for these seeds; the table an earlier call saved is kept"
    lines = [line for line in capsys.readouterr().out.splitlines() if line.endswith(kept)]
    assert lines == [f"{source}: no runs saved at vocabulary 256" + kept for source in OTHERS]
    assert table("beta2_sweep")["seed"].tolist() == [1, 1, 1]  # replaced by the second call's
    assert table("gap_decides")["seed"].tolist() == [0, 0, 0]  # kept from the first call


def test_the_thresholds_are_kept_with_the_sweep_s_table_they_were_fitted_on(results, capsys):
    save_sweep()  # the sweep's runs are of seeds 0 and 1
    save_others()
    save(
        "gap_decides",
        vocabulary=VOCABULARY,
        seed=2,
        first_onset=24,
        gap=10,
        run=made(LATE, 0.875, 0.25, seed=2),
    )
    script = experiment(NAME)
    script.main(vocabulary=VOCABULARY, seeds=(0, 1))
    fitted = {kind: values.tolist() for kind, values in table("thresholds").items()}
    assert fitted["measured"] == [1.0, 0.0, 6.0, 0.0]
    capsys.readouterr()
    script.main(vocabulary=VOCABULARY, seeds=(2,))  # the sweep has no run of seed 2
    lines = capsys.readouterr().out.splitlines()
    kept = "beta2_sweep has no runs saved at vocabulary 256 for these seeds; the "
    assert lines[1:3] == [
        "beta2_sweep: no runs saved at vocabulary 256 for these seeds; "
        + "the table an earlier call saved is kept",
        "no threshold: " + kept + "thresholds an earlier call saved are kept",
    ]
    assert {kind: values.tolist() for kind, values in table("thresholds").items()} == fitted
    assert table("beta2_sweep")["seed"].tolist() == [0, 1] * 3
    # this call fitted no threshold, so gap_decides.py's run of seed 2 is read and tests nothing
    assert table("gap_decides")["seed"].tolist() == [2]
    assert lines.count(NOTHING_TO_TEST) == 1


def test_nothing_saved_is_said_and_nothing_is_raised(results, capsys):
    experiment(NAME).main(vocabulary=VOCABULARY, seeds=(0,))
    lines = capsys.readouterr().out.splitlines()
    sweep = [
        "beta2_sweep: no runs saved at vocabulary 256",
        "no threshold: beta2_sweep has no runs saved at vocabulary 256",
    ]
    assert lines[1:] == sweep + [f"{source}: no runs saved at vocabulary 256" for source in OTHERS]
    assert saved_keys(NAME) == [{"table": "thresholds", "vocabulary": VOCABULARY}]


@pytest.mark.parametrize(
    ("vocabulary", "seeds", "message"),
    [(100, (0,), "multiple of 8 and at least 256, got 100"), (VOCABULARY, (6,), r"got \(6,\)")],
)
def test_wrong_arguments_are_refused(results, vocabulary, seeds, message):
    with pytest.raises(ValueError, match=message):
        experiment(NAME).main(vocabulary=vocabulary, seeds=seeds)
    assert list(results.iterdir()) == []
