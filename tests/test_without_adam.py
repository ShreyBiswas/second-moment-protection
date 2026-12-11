import contextlib
import inspect
import io
import math
import re
import shutil

import numpy as np
import pytest

from second_moment_protection.results import RESULTS_VARIABLE, load, result_folder, save, saved_keys
from second_moment_protection.statistics import holdout_accuracy_at, over_seeds, preference_at
from second_moment_protection.task import FULL_VOCABULARY
from second_moment_protection.training import STATES_VARIABLE, adam, sgd
from tests.small import SHORT, VOCABULARY, experiment, synthetic_run

NAME = "without_adam"
FROM_THE_START, SWITCH = "sgd from the start", "switch to sgd at the second onset"
FROM_THE_START_RATES = (30.0, 0.03)  # on SHORT the first diverges and the second does not
SWITCH_RATES = (100.0, 0.03)  # on SHORT the first diverges and the second does not
NUMBER = re.compile(r"nan|\d\.\d{3}")  # the numbers of a table row, in order
NO_ADAM_ROW = "   10   Adam  not saved by remove_the_excess.py for every seed"


def key(condition, rate, seed=0):
    return {
        "vocabulary": VOCABULARY,
        "seed": seed,
        "gap": SHORT.gap,
        "condition": condition,
        "learning_rate": rate,
    }


def refuse(*args, **kwargs):
    raise AssertionError("nothing should be trained, and no state made or loaded")


@pytest.fixture(scope="module")
def first(tmp_path_factory):
    """Two runs from the start and two switches of seed 0 on SHORT, at 256 tokens: the results
    folder, the states folder and the lines printed."""
    results, states = tmp_path_factory.mktemp("results"), tmp_path_factory.mktemp("states")
    printed = io.StringIO()
    with pytest.MonkeyPatch.context() as patch, contextlib.redirect_stdout(printed):
        patch.setenv(RESULTS_VARIABLE, str(results))
        patch.setenv(STATES_VARIABLE, str(states))
        experiment(NAME).main(
            vocabulary=VOCABULARY,
            seeds=(0,),
            schedules=(SHORT,),
            from_the_start_rates=FROM_THE_START_RATES,
            switch_rates=SWITCH_RATES,
        )
    return results, states, printed.getvalue().splitlines()


@pytest.fixture
def copied(first, tmp_path, monkeypatch):
    """A copy of the first call's results and states, which the environment now names."""
    results, states, _ = first
    shutil.copytree(results, tmp_path / "results")
    shutil.copytree(states, tmp_path / "states")
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path / "results"))
    monkeypatch.setenv(STATES_VARIABLE, str(tmp_path / "states"))
    return tmp_path / "results", tmp_path / "states"


def loaded(results, condition, rate):
    return load(NAME, root=results, **key(condition, rate))["run"]


def trained_line(condition, rate, run):
    """The start of the line printed when `run` is saved: its key, then where it ended."""
    reached = (
        f"trained to step {run.steps:,}"
        if run.diverged_at is None
        else f"diverged at step {run.diverged_at:,}"
    )
    key = f"vocabulary 256, seed 0, gap 10, condition {condition}, learning rate {rate}"
    return f"{key}: {reached} and saved in "


def three_times(values):
    """The numbers a row prints for one seed: each value as the mean, the lowest and the highest."""
    return [f"{value:.3f}" for value in values for _ in range(3)]


def test_the_constants_at_the_top():
    script = experiment(NAME)
    assert script.NAME == NAME and script.SEEDS == (0, 1, 2, 3, 4, 5)
    assert script.FROM_THE_START_SEEDS == (0, 1, 2)
    assert script.FROM_THE_START_RATES == (0.5, 0.2, 0.08, 0.03)
    assert script.SWITCH_RATES == (0.1, 0.03, 0.01)
    assert (script.FROM_THE_START, script.SWITCH, script.ADAM) == (FROM_THE_START, SWITCH, adam())
    assert [(s.first_onset, s.gap, s.readout) for s in script.SCHEDULES] == [
        (1500, 300, 3756),
        (1500, 3000, 6456),
    ]
    defaults = {name: p.default for name, p in inspect.signature(script.main).parameters.items()}
    assert defaults == {
        "vocabulary": FULL_VOCABULARY,
        "seeds": script.SEEDS,
        "schedules": script.SCHEDULES,
        "from_the_start_rates": script.FROM_THE_START_RATES,
        "switch_rates": script.SWITCH_RATES,
    }


def test_the_first_call_trains_and_saves_every_run_and_continuation(first):
    results, states, printed = first
    assert len(printed) == 2 + 2 + 11
    # each line says where its run ended: at the readout, or at the step it diverged at
    for rate, line in zip(FROM_THE_START_RATES, printed[:2]):
        assert line.startswith(
            trained_line(FROM_THE_START, rate, loaded(results, FROM_THE_START, rate))
        )
    for rate, line in zip(SWITCH_RATES, printed[2:4]):
        assert line.startswith(trained_line(SWITCH, rate, loaded(results, SWITCH, rate)))
    # the first switch's minutes include making the state; the runs from the start make none
    assert printed[2].endswith(", including making the state at step 30")
    assert not any("including" in line for line in printed[:2] + printed[3:4])
    keys = saved_keys(NAME, root=results)
    assert len(keys) == 4 and all(type(each["learning_rate"]) is float for each in keys)
    assert len([state for state in states.iterdir() if not state.name.startswith(".")]) == 1


def test_the_runs_from_the_start_are_sgd_runs_to_the_readout(first):
    results, _, _ = first
    for rate in FROM_THE_START_RATES:
        run = loaded(results, FROM_THE_START, rate)
        assert run.optimiser == sgd(rate).settings() and run.changes == ()
        assert np.isnan(run.second_moment).all()  # SGD holds no second moment
        assert run.steps == (SHORT.readout if run.diverged_at is None else run.diverged_at)
    calm = loaded(results, FROM_THE_START, 0.03)
    assert (calm.diverged_at, calm.evaluation_steps[-1]) == (None, SHORT.readout)
    # rate 30.0 diverges before the readout (at step 5 on the build the rates were chosen with);
    # the first batch is trained from the initial weights, whose loss is finite
    assert 0 < loaded(results, FROM_THE_START, 30.0).diverged_at < SHORT.readout


def test_a_switch_starts_from_adam_and_notes_the_sgd_it_puts_in_its_place(first):
    results, _, _ = first
    for rate in SWITCH_RATES:
        run = loaded(results, SWITCH, rate)
        assert run.optimiser == adam().settings()  # the optimiser the run started with
        sgd_settings = {"name": "sgd", "learning_rate": rate, "momentum": 0.9}
        assert run.changes == ({"change": "switch_to_sgd", "step": 30, "optimiser": sgd_settings},)
        assert np.isfinite(run.second_moment[1:31]).all() and np.isnan(run.second_moment[31:]).all()
    calm = loaded(results, SWITCH, 0.03)
    assert (calm.steps, calm.diverged_at, calm.evaluation_steps[-1]) == (44, None, 44)
    # rate 100.0 diverges after the switch and well before the readout (at step 34 on the build
    # the rates were chosen with); the batch of the second onset is trained from Adam's weights
    assert SHORT.second_lesson.onset < loaded(results, SWITCH, 100.0).diverged_at < SHORT.readout


def test_every_value_at_or_after_a_divergence_is_missing(first):
    results, _, _ = first
    for run in (loaded(results, FROM_THE_START, 30.0), loaded(results, SWITCH, 100.0)):
        assert run.diverged_at is not None and run.steps == run.diverged_at < SHORT.readout
        for step in SHORT.evaluations:
            if step >= run.diverged_at:
                assert math.isnan(preference_at(run, step).value)
                assert math.isnan(holdout_accuracy_at(run, step))
            elif step in run.evaluation_steps:
                assert 0.0 <= holdout_accuracy_at(run, step) <= 1.0


def numbers_of(run):
    """The numbers a row prints for one seed, in the column order both tables share: the holdout
    accuracy at the readout, the preference after each lesson and at the readout, and the
    decisive share at the readout."""
    steps = (SHORT.first_lesson.exit, SHORT.second_lesson.exit, SHORT.readout)
    values = [holdout_accuracy_at(run, SHORT.readout)] + [
        preference_at(run, step).value for step in steps
    ]
    return [*three_times(values), f"{preference_at(run, SHORT.readout).decisive_share:.3f}"]


def test_the_tables_are_computed_from_the_saved_runs(first):
    results, _, printed = first
    assert printed[4].startswith("Vocabulary 256: the mean over seeds")
    # a model near chance names one class or few, and its preference says nothing
    assert "near 0.125 the preference says nothing" in printed[5]
    assert printed[6] == "SGD from the start, seeds 0:"
    # the two tables have one column order
    assert printed[7] == printed[11]
    assert printed[7].split()[:7] == ["gap", "rate", "holdout", "at", "the", "readout", "after"]
    for rate, row in zip(FROM_THE_START_RATES, printed[8:10]):
        run = loaded(results, FROM_THE_START, rate)
        assert row.startswith(f"{SHORT.gap:5d}  {rate:>5}  ")
        assert NUMBER.findall(row[14:]) == numbers_of(run)
        assert row.endswith(
            "in none" if run.diverged_at is None else f"in 1 of 1, at {run.diverged_at}"
        )
    assert printed[10] == "Adam, then SGD from the second onset, seeds 0:"
    for rate, row in zip(SWITCH_RATES, printed[12:14]):
        run = loaded(results, SWITCH, rate)
        assert row.startswith(f"{SHORT.gap:5d}  {rate:>5}  ")
        assert NUMBER.findall(row[14:]) == numbers_of(run)
        assert row.endswith(
            "in none" if run.diverged_at is None else f"in 1 of 1, at {run.diverged_at}"
        )
    assert printed[14] == NO_ADAM_ROW


def test_the_adam_row_reads_remove_the_excess_untouched_continuations(first, copied, capsys):
    _, _, printed = first
    with contextlib.redirect_stdout(io.StringIO()):
        experiment("remove_the_excess").main(
            vocabulary=VOCABULARY, seeds=(0,), schedules=(SHORT,), conditions=("untouched",)
        )
    states = [state for state in copied[1].iterdir() if not state.name.startswith(".")]
    assert len(states) == 1  # the two scripts share the state
    experiment(NAME).print_headline(VOCABULARY, (0,), (SHORT,), FROM_THE_START_RATES, SWITCH_RATES)
    lines = capsys.readouterr().out.splitlines()
    assert lines[:-1] == printed[4:-1]
    untouched_key = {
        "vocabulary": VOCABULARY,
        "seed": 0,
        "gap": SHORT.gap,
        "condition": "untouched",
    }
    untouched = load("remove_the_excess", root=copied[0], **untouched_key)["run"]
    assert lines[-1].startswith("   10   Adam  ") and lines[-1].endswith("in none")
    assert NUMBER.findall(lines[-1][14:]) == numbers_of(untouched)


def test_seeds_that_are_not_run_from_the_start_are_named(first, copied, capsys):
    results, _, _ = first
    for rate in SWITCH_RATES:  # seed 3's switches, made without training
        save(
            NAME,
            root=copied[0],
            **key(SWITCH, rate, seed=3),
            run=synthetic_run(SHORT, {34: 560, 44: 1680}, seed=3),
        )
    experiment(NAME).print_headline(
        VOCABULARY, (0, 3), (SHORT,), FROM_THE_START_RATES, SWITCH_RATES
    )
    lines = capsys.readouterr().out.splitlines()
    assert lines[2] == "Only seeds 0, 1, 2 are run from the start; the switches alone use seeds 3."
    assert lines[3] == "SGD from the start, seeds 0:"
    assert "Adam, then SGD from the second onset, seeds 0, 3:" in lines
    row = next(line for line in lines if line.startswith("   10  100.0  "))
    diverged = loaded(results, SWITCH, 100.0)
    # seed 3's readout preference is 1680 / 2240; seed 0 diverged and is left out of the mean
    readout = over_seeds([preference_at(diverged, SHORT.readout).value, 0.75])
    assert readout.counted == 1
    assert NUMBER.findall(row[14:])[9:12] == [f"{value:.3f}" for value in readout[:3]]
    assert row.endswith(f"in 1 of 2, at {diverged.diverged_at}")


def test_a_second_call_trains_nothing_and_loads_no_state(first, monkeypatch, capsys):
    results, states, printed = first
    monkeypatch.setenv(RESULTS_VARIABLE, str(results))
    monkeypatch.setenv(STATES_VARIABLE, str(states))
    script = experiment(NAME)
    for name in ("train", "state_before_second_lesson", "continue_training"):
        monkeypatch.setattr(script, name, refuse)
    script.main(
        vocabulary=VOCABULARY,
        seeds=(0,),
        schedules=(SHORT,),
        from_the_start_rates=FROM_THE_START_RATES,
        switch_rates=SWITCH_RATES,
    )
    assert capsys.readouterr().out.splitlines() == printed[4:]


def test_deleted_switches_are_trained_again_from_one_state(first, copied, monkeypatch, capsys):
    results, _, printed = first
    for rate in SWITCH_RATES:
        shutil.rmtree(result_folder(NAME, root=copied[0], **key(SWITCH, rate)))
    script = experiment(NAME)
    made, real = [], script.state_before_second_lesson

    def state_before_second_lesson(stream, optimiser):
        made.append(stream.schedule.gap)
        return real(stream, optimiser)

    monkeypatch.setattr(script, "state_before_second_lesson", state_before_second_lesson)
    monkeypatch.setattr(script, "train", refuse)  # the runs from the start are saved
    script.main(
        vocabulary=VOCABULARY,
        seeds=(0,),
        schedules=(SHORT,),
        from_the_start_rates=FROM_THE_START_RATES,
        switch_rates=SWITCH_RATES,
    )
    lines = capsys.readouterr().out.splitlines()
    # the state is asked for once, by the first of the two, and serves both
    assert made == [10]
    for line, rate in zip(lines[:2], SWITCH_RATES):
        assert line.startswith(trained_line(SWITCH, rate, loaded(results, SWITCH, rate)))
        assert "including" not in line  # the state is loaded, not made
    assert lines[2:] == printed[4:]


@pytest.mark.parametrize(
    ("vocabulary", "seeds", "from_the_start_rates", "switch_rates", "message"),
    [
        (100, (0,), (0.03,), (0.03,), "multiple of 8 and at least 256, got 100"),
        (
            VOCABULARY,
            (6,),
            (0.03,),
            (0.03,),
            r"distinct values from \(0, 1, 2, 3, 4, 5\), got \(6,\)",
        ),
        (
            VOCABULARY,
            (0,),
            (0.03, 0.03),
            (0.03,),
            "learning rates must be one or more distinct values",
        ),
        (VOCABULARY, (0,), (0.03,), (), "learning rates must be one or more distinct values"),
        (VOCABULARY, (0,), (1,), (0.03,), "each learning rate must be a float above 0"),
        (VOCABULARY, (0,), (0.03,), (0.0,), "each learning rate must be a float above 0"),
    ],
)
def test_wrong_arguments_are_refused_before_anything_is_trained(
    tmp_path, monkeypatch, vocabulary, seeds, from_the_start_rates, switch_rates, message
):
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path / "results"))
    monkeypatch.setenv(STATES_VARIABLE, str(tmp_path / "states"))
    script = experiment(NAME)
    monkeypatch.setattr(script, "train", refuse)
    with pytest.raises(ValueError, match=message):
        script.main(
            vocabulary=vocabulary,
            seeds=seeds,
            schedules=(SHORT,),
            from_the_start_rates=from_the_start_rates,
            switch_rates=switch_rates,
        )
    assert list(tmp_path.iterdir()) == []
