import contextlib
import dataclasses
import inspect
import io
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from second_moment_protection.results import RESULTS_VARIABLE, load, result_folder, save, saved_keys
from second_moment_protection.statistics import (
    holdout_accuracy_at,
    paired_difference,
    preference_at,
    second_lesson_held,
)
from second_moment_protection.task import FULL_VOCABULARY
from second_moment_protection.training import STATES_VARIABLE, adam
from second_moment_protection.write_ratio import simulate
from tests.small import SHORT, TWO_GAPS, VOCABULARY, experiment, synthetic_run

ROOT = Path(__file__).resolve().parents[1]
NAME = "remove_the_excess"
CONDITIONS = (
    "untouched",
    "cap",
    "zero",
    "beta2 0.99",
    "beta2 0.9",
    "reset both, counters kept",
    "reset v, counters kept",
    "reset v, counters restarted",
)
NUMBER = re.compile(r"[+-]?(?:nan|\d\.\d{3})")  # a table row's numbers, in order, with their signs
EQUAL = (
    "untouched continuation, seed 0, gap 10: "
    + "the per-step loss equals gap_decides.py's at all 44 steps"
)
GAP_DECIDES_KEY = {"vocabulary": VOCABULARY, "seed": 0, "first_onset": 20, "gap": 10}


TRAINED = "vocabulary 256, seed 0, gap 10, condition {}: trained to step 44 and saved in "
# the end of the line of the first continuation of a seed and gap, which makes its state
MADE = ", including making the state at step {}"


def key(condition, schedule=SHORT):
    return {"vocabulary": VOCABULARY, "seed": 0, "gap": schedule.gap, "condition": condition}


def refuse(*args, **kwargs):
    raise AssertionError("nothing should be trained, and no state made or loaded")


def states_in(folder):
    return [state for state in folder.iterdir() if not state.name.startswith(".")]


@pytest.fixture(scope="module")
def first(tmp_path_factory):
    """gap_decides.py's run of seed 0 on SHORT, then the eight continuations of this script:
    the results folder, the states folder and the lines this script printed."""
    results, states = tmp_path_factory.mktemp("results"), tmp_path_factory.mktemp("states")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(RESULTS_VARIABLE, str(results))
        patch.setenv(STATES_VARIABLE, str(states))
        with contextlib.redirect_stdout(io.StringIO()):
            experiment("gap_decides").main(vocabulary=VOCABULARY, seeds=(0,), schedules=(SHORT,))
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            experiment(NAME).main(vocabulary=VOCABULARY, seeds=(0,), schedules=(SHORT,))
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


def loaded(results, condition):
    return load(NAME, root=results, **key(condition))["run"]


def test_the_constants_at_the_top():
    script = experiment(NAME)
    assert script.NAME == NAME and script.SEEDS == (0, 1, 2, 3, 4, 5)
    assert (script.FIRST_ONSET, script.GAPS) == (1500, (300, 3000))
    assert [(s.first_onset, s.gap) for s in script.SCHEDULES] == [(1500, 300), (1500, 3000)]
    assert [s.second_lesson.onset for s in script.SCHEDULES] == [1800, 4500]
    assert [s.readout for s in script.SCHEDULES] == [3756, 6456]
    # it stops at an evaluated step
    assert all(s.readout in s.evaluations for s in script.SCHEDULES)
    assert script.CONDITIONS == CONDITIONS and script.OPTIMISER == adam()
    defaults = {name: p.default for name, p in inspect.signature(script.main).parameters.items()}
    assert defaults == {
        "vocabulary": FULL_VOCABULARY,
        "seeds": script.SEEDS,
        "schedules": script.SCHEDULES,
        "conditions": CONDITIONS,
    }


def test_the_first_call_makes_one_state_and_eight_continuations(first):
    results, states, printed = first
    assert len(printed) == 8 + 1 + 3 + 8
    for condition, line in zip(CONDITIONS, printed[:8]):
        assert line.startswith(TRAINED.format(condition))
    # the first continuation's minutes include making the state; the others' do not
    assert printed[0].endswith(MADE.format(30))
    assert not any("including" in line for line in printed[1:8])
    keys = saved_keys(NAME, root=results)
    assert len(keys) == 8 and all(key(condition) in keys for condition in CONDITIONS)
    assert len(states_in(states)) == 1


def test_every_continuation_starts_from_the_state_and_stops_at_the_readout(first):
    results, _, _ = first
    untouched = loaded(results, "untouched")
    for condition in CONDITIONS:
        run = loaded(results, condition)
        assert run.schedule == SHORT.settings() and run.optimiser == adam().settings()
        assert (run.seed, run.vocabulary, run.steps, run.diverged_at) == (0, VOCABULARY, 44, None)
        assert tuple(run.evaluation_steps) == (0, 20, 24, 34, 40, 44)
        assert run.evaluation_steps[-1] == run.steps  # the last step is an evaluated one
        # the records up to the second onset are the state's, whatever the condition
        assert np.array_equal(run.loss[:31], untouched.loss[:31])
        assert np.array_equal(run.second_moment[:31], untouched.second_moment[:31], equal_nan=True)
        assert not np.isnan(run.writes).any()  # both lessons were trained in full
        if condition != "untouched":
            assert run.loss[31] != untouched.loss[31]  # the condition changed the update at step 30


SPAN = {"change": "beta2_during", "onset": 30, "exit": 34}
RESET = {"change": "reset_optimiser", "step": 30, "tensors": 38, "counter_before": [30.0]}


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        ("untouched", []),
        ("cap", [{"change": "cap_second_moment", "step": 30, "rows": 256}]),
        ("zero", [{"change": "zero_second_moment", "step": 30, "rows": 256}]),
        (
            "beta2 0.99",
            [
                {**SPAN, "step": 30, "beta2": 0.99, "earlier": 0.999},
                {**SPAN, "step": 34, "beta2": 0.99, "restored": 0.999},
            ],
        ),
        (
            "beta2 0.9",
            [
                {**SPAN, "step": 30, "beta2": 0.9, "earlier": 0.999},
                {**SPAN, "step": 34, "beta2": 0.9, "restored": 0.999},
            ],
        ),
        ("reset both, counters kept", [{**RESET, "moments": "both", "counters": "keep"}]),
        ("reset v, counters kept", [{**RESET, "moments": "v", "counters": "keep"}]),
        ("reset v, counters restarted", [{**RESET, "moments": "v", "counters": "restart"}]),
    ],
)
def test_each_condition_records_exactly_what_its_changes_did(first, condition, expected):
    results, _, _ = first
    run = loaded(results, condition)
    assert len(run.changes) == len(expected)
    for note, items in zip(run.changes, expected):
        assert {name: note[name] for name in items} == items
    if condition.startswith("beta2"):
        assert list(run.changes) == expected  # nothing else is noted
    if condition == "cap":
        (note,) = run.changes
        # the target is the ordinary rows' median the run recorded at the second onset
        assert note["target"] == note["ordinary_median_before"] == run.second_moment[30, 3]
        assert note["taught_median_before"] == run.second_moment[30, 1]
        assert 0 < note["lowered"] <= 256 and len(note["before"]) == len(note["after"]) == 256
    if condition.startswith("reset"):
        (note,) = run.changes
        assert note["taught_median_after"] == note["ordinary_median_after"] == 0.0


def test_the_untouched_continuation_is_gap_decides_run_up_to_the_readout(first):
    results, _, printed = first
    run = loaded(results, "untouched")
    whole = load("gap_decides", root=results, **GAP_DECIDES_KEY)["run"]
    assert np.array_equal(run.loss, whole.loss[:44])
    assert np.array_equal(run.second_moment, whole.second_moment[:45], equal_nan=True)
    assert np.array_equal(run.answers, whole.answers[:6])  # the evaluations at steps 0 to 44
    assert np.array_equal(run.writes, whole.writes)
    assert np.array_equal(run.taught_second_moment, whole.taught_second_moment)
    assert printed[8] == EQUAL


def test_the_table_is_computed_from_the_saved_runs(first):
    results, _, printed = first
    assert "vocabulary 256, seeds 0:" in printed[9]
    assert printed[11].split()[:2] == ["gap", "condition"] and printed[11].endswith(
        "second lesson held"
    )
    untouched = [loaded(results, "untouched")]
    for condition, row in zip(CONDITIONS, printed[12:]):
        runs = [loaded(results, condition)]
        assert row.startswith(f"{SHORT.gap:5d}  {condition:28}  ")
        holdout = holdout_accuracy_at(runs[0], SHORT.second_lesson.exit)
        after_second = preference_at(runs[0], SHORT.second_lesson.exit).value
        readout = preference_at(runs[0], SHORT.readout)
        difference = paired_difference(runs, untouched).mean
        # one seed: the mean, the lowest and the highest are the same number
        expected = (
            [f"{holdout:.3f}"] * 3
            + [f"{after_second:.3f}"] * 3
            + [f"{readout.value:.3f}"] * 3
            + [f"{difference:+.3f}"] * 3
        )
        assert NUMBER.findall(row[36:]) == [*expected, f"{readout.decisive_share:.3f}"]
        assert row.endswith(f"in {int(second_lesson_held(readout.value))} of 1 seeds")
    assert NUMBER.findall(printed[12][36:])[9:12] == ["+0.000"] * 3  # untouched less untouched


def test_the_table_pairs_each_seed_with_the_untouched_run_of_its_own_gap(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))
    # runs made without training, as (seed, answers of 2,240 naming the first lesson's class after
    # the second lesson, the same at the readout)
    made = {
        (SHORT, "untouched"): [(0, 1120, 2240), (1, 1120, 1680)],
        (SHORT, "cap"): [(0, 560, 0), (1, 1120, 560)],
        (TWO_GAPS[1], "untouched"): [(0, 1120, 1120), (1, 1120, 1120)],
        (TWO_GAPS[1], "cap"): [(1, 1120, 280)],
    }
    for (schedule, condition), runs in made.items():
        for seed, after_second, readout in runs:
            run = synthetic_run(
                schedule,
                {schedule.second_lesson.exit: after_second, schedule.readout: readout},
                seed=seed,
            )
            save(NAME, **{**key(condition, schedule), "seed": seed}, run=run)
    # the cap's seed 0 at gap 20 diverged at step 40, before its second lesson ended
    save(NAME, **key("cap", TWO_GAPS[1]), run=synthetic_run(TWO_GAPS[1], diverged_at=40))
    experiment(NAME).print_headline(VOCABULARY, (0, 1), TWO_GAPS, ("untouched", "cap"))
    rows = capsys.readouterr().out.splitlines()[3:]
    assert [row.split()[:2] for row in rows] == [
        ["10", "untouched"],
        ["10", "cap"],
        ["20", "untouched"],
        ["20", "cap"],
    ]
    # the holdout accuracy and the preference after the second lesson, the preference at the
    # readout and less untouched, each as mean [lowest, highest], then the decisive share: seed 0
    # is 0.000 less 1.000, seed 1 is 0.250 less 0.750
    assert NUMBER.findall(rows[1][36:]) == [
        *["1.000"] * 3,
        "0.375",
        "0.250",
        "0.500",
        "0.125",
        "0.000",
        "0.250",
        "-0.750",
        "-1.000",
        "-0.500",
        "1.000",
    ]
    assert rows[1].endswith("in 2 of 2 seeds")
    # seed 0 has no value and is counted; seed 1 is 0.125 less gap 20's untouched 0.500, where
    # gap 10's untouched run would give -0.625
    # seed 0's holdout accuracy is missing too
    assert NUMBER.findall(rows[3][36:]) == ["1.000"] * 3 + ["0.500"] * 3 + ["0.125"] * 3 + [
        "-0.375"
    ] * 3 + ["1.000"]
    assert rows[3].endswith("in 1 of 1 seeds; 1 without a readout")


def test_a_second_call_trains_nothing_and_loads_no_state(first, monkeypatch, capsys):
    results, states, printed = first
    monkeypatch.setenv(RESULTS_VARIABLE, str(results))
    monkeypatch.setenv(STATES_VARIABLE, str(states))
    script = experiment(NAME)
    monkeypatch.setattr(script, "state_before_second_lesson", refuse)
    monkeypatch.setattr(script, "continue_training", refuse)
    script.main(vocabulary=VOCABULARY, seeds=(0,), schedules=(SHORT,))
    assert capsys.readouterr().out.splitlines() == printed[8:]


def counting(script, monkeypatch):
    """Patches the script's continue_training to note each call's start, end and changes."""
    trained, real = [], script.continue_training

    def continue_training(state, stream, until, changes=()):
        trained.append((state.step, until, len(changes)))
        return real(state, stream, until, changes)

    monkeypatch.setattr(script, "continue_training", continue_training)
    return trained


def counting_states(script, monkeypatch):
    """Patches the script's state_before_second_lesson to note the gap of each state asked for."""
    made, real = [], script.state_before_second_lesson

    def state_before_second_lesson(stream, optimiser):
        made.append(stream.schedule.gap)
        return real(stream, optimiser)

    monkeypatch.setattr(script, "state_before_second_lesson", state_before_second_lesson)
    return made


def test_deleted_continuations_are_trained_again_from_one_state_and_nothing_else(
    first, copied, monkeypatch, capsys
):
    results, _, printed = first
    for condition in ("zero", "beta2 0.9"):
        shutil.rmtree(result_folder(NAME, root=copied[0], **key(condition)))
    script = experiment(NAME)
    made, trained = counting_states(script, monkeypatch), counting(script, monkeypatch)
    script.main(vocabulary=VOCABULARY, seeds=(0,), schedules=(SHORT,))
    lines = capsys.readouterr().out.splitlines()
    # the state is asked for once, by the first of the two, and serves both
    assert made == [10] and trained == [(30, 44, 1), (30, 44, 1)]
    assert lines[0].startswith(TRAINED.format("zero"))
    assert lines[1].startswith(TRAINED.format("beta2 0.9"))
    # the state is saved, and loading it is not said to be making it
    assert not any("including" in line for line in lines[:2])
    assert lines[2:] == printed[8:]
    for condition in ("zero", "beta2 0.9"):
        again, before = loaded(copied[0], condition), loaded(results, condition)
        assert np.array_equal(again.loss, before.loss) and again.changes == before.changes
    assert len(states_in(copied[1])) == 1


def test_a_continuation_saved_meanwhile_is_not_trained_again(first, copied, monkeypatch, capsys):
    results, _, printed = first
    for condition in ("cap", "zero"):
        shutil.rmtree(result_folder(NAME, root=copied[0], **key(condition)))
    script = experiment(NAME)
    real_state = script.state_before_second_lesson

    def another_process_saves_zero(stream, optimiser):
        # while this call makes its state, another process saves the zero continuation
        zero = result_folder(NAME, root=results, **key("zero"))
        shutil.copytree(zero, result_folder(NAME, root=copied[0], **key("zero")))
        return real_state(stream, optimiser)

    monkeypatch.setattr(script, "state_before_second_lesson", another_process_saves_zero)
    trained = counting(script, monkeypatch)
    script.main(vocabulary=VOCABULARY, seeds=(0,), schedules=(SHORT,))
    lines = capsys.readouterr().out.splitlines()
    # the zero continuation is looked for when its turn comes, and is saved by then
    assert lines[0].startswith(TRAINED.format("cap"))
    assert lines[1:] == printed[8:] and trained == [(30, 44, 1)]


def test_a_second_gap_gets_a_state_of_its_own(first, copied, monkeypatch, capsys):
    script = experiment(NAME)
    made = counting_states(script, monkeypatch)
    script.main(vocabulary=VOCABULARY, seeds=(0,), schedules=TWO_GAPS, conditions=("untouched",))
    lines = capsys.readouterr().out.splitlines()
    assert made == [20]  # gap 10's continuation is saved, and its state is not loaded
    assert lines[0].startswith(
        "vocabulary 256, seed 0, gap 20, condition untouched: trained to step 54 and saved in "
    )
    assert lines[0].endswith(MADE.format(40))
    assert lines[1] == EQUAL
    assert (
        lines[2]
        == "untouched continuation, seed 0, gap 20: no saved run of gap_decides.py to compare with"
    )
    assert len(states_in(copied[1])) == 2
    run = load(NAME, root=copied[0], **key("untouched", TWO_GAPS[1]))["run"]
    assert (run.steps, run.evaluation_steps[-1], run.schedule) == (54, 54, TWO_GAPS[1].settings())


def test_the_comparison_names_the_first_step_whose_loss_differs(first, copied, capsys):
    whole = load("gap_decides", root=copied[0], **GAP_DECIDES_KEY)["run"]
    loss = whole.loss.copy()
    loss[37] += 1.0
    save(
        "gap_decides",
        root=copied[0],
        replace=True,
        **GAP_DECIDES_KEY,
        run=dataclasses.replace(whole, loss=loss),
    )
    script = experiment(NAME)
    script.compare_with_gap_decides(VOCABULARY, (0,), (SHORT,))
    where = "untouched continuation, seed 0, gap 10: "
    assert capsys.readouterr().out.splitlines() == [
        where + "the per-step loss differs from gap_decides.py's at step 37"
    ]
    # a run of gap_decides.py that diverged at step 40: its loss is the same as far as it goes
    ended = dataclasses.replace(whole, steps=40, diverged_at=40, loss=whole.loss[:40])
    save("gap_decides", root=copied[0], replace=True, **GAP_DECIDES_KEY, run=ended)
    script.compare_with_gap_decides(VOCABULARY, (0,), (SHORT,))
    assert capsys.readouterr().out.splitlines() == [
        where + "gap_decides.py's run ended earlier, at step 40"
    ]


def test_a_saved_run_of_another_schedule_stops_the_script_before_it_is_trained(
    first, copied, monkeypatch, capsys
):
    results, _, _ = first
    longer = dataclasses.replace(SHORT, end=80)  # its continuations have the same key as SHORT's
    cap = dataclasses.replace(loaded(results, "cap"), schedule=longer.settings())
    save(NAME, root=copied[0], replace=True, **key("cap"), run=cap)
    script = experiment(NAME)
    monkeypatch.setattr(script, "state_before_second_lesson", refuse)
    monkeypatch.setattr(script, "continue_training", refuse)
    folder = re.escape(str(result_folder(NAME, root=copied[0], **key("cap"))))
    with pytest.raises(ValueError, match=folder):
        script.main(vocabulary=VOCABULARY, seeds=(0,), schedules=(SHORT,))
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("vocabulary", "seeds", "conditions", "message"),
    [
        (100, (0,), CONDITIONS, "multiple of 8 and at least 256, got 100"),
        (VOCABULARY, (6,), CONDITIONS, r"distinct values from \(0, 1, 2, 3, 4, 5\), got \(6,\)"),
        (VOCABULARY, (0, 0), CONDITIONS, r"got \(0, 0\)"),
        (VOCABULARY, (), CONDITIONS, r"got \(\)"),
        (VOCABULARY, (0,), ("cap", "zero"), "must include the untouched one"),
        (VOCABULARY, (0,), ("untouched", "untouched"), "conditions must be distinct values from"),
        (VOCABULARY, (0,), ("untouched", "cap 0.5"), "conditions must be distinct values from"),
    ],
)
def test_wrong_arguments_are_refused_before_anything_is_trained(
    tmp_path, monkeypatch, vocabulary, seeds, conditions, message
):
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path / "results"))
    monkeypatch.setenv(STATES_VARIABLE, str(tmp_path / "states"))
    script = experiment(NAME)
    monkeypatch.setattr(script, "state_before_second_lesson", refuse)
    with pytest.raises(ValueError, match=message):
        script.main(vocabulary=vocabulary, seeds=seeds, schedules=(SHORT,), conditions=conditions)
    assert list(tmp_path.iterdir()) == []


def test_the_command_line_refuses_a_vocabulary_the_task_cannot_hold(tmp_path):
    environment = {
        **os.environ,
        "PYTHONPATH": str(ROOT),
        RESULTS_VARIABLE: str(tmp_path),
        STATES_VARIABLE: str(tmp_path),
    }
    command = [
        sys.executable,
        str(ROOT / "experiments" / f"{NAME}.py"),
        "--vocabulary",
        "100",
        "--seeds",
        "0",
    ]
    finished = subprocess.run(
        command, cwd=ROOT, env=environment, capture_output=True, text=True, timeout=120
    )
    assert finished.returncode == 2 and "multiple of 8 and at least 256, got 100" in finished.stderr
    assert finished.stdout == "" and list(tmp_path.iterdir()) == []


def test_the_reading_scripts_read_what_each_continuation_noted(first, copied, capsys):
    # the notes of real continuations, read back by the two scripts that train nothing
    experiment("excess_and_decay").main(vocabulary=VOCABULARY, seeds=(0,))
    experiment("write_ratio_law").main(vocabulary=VOCABULARY, seeds=(0,))
    decay = load("excess_and_decay", root=copied[0], vocabulary=VOCABULARY, table=NAME)
    after_change = dict(zip(decay["condition"].tolist(), decay["excess_after_change"].tolist()))
    for condition in CONDITIONS:
        # the cap, the zero and the three resets note the medians just after they act
        noted = condition in ("cap", "zero") or condition.startswith("reset")
        assert math.isfinite(after_change[condition]) == noted, condition
    law = load("write_ratio_law", root=copied[0], vocabulary=VOCABULARY, table=NAME)
    simulated = dict(zip(law["condition"].tolist(), law["simulated"].tolist()))
    # the simulation applies where nothing but beta2 changed, and takes that beta2 from the notes
    applies = {"untouched": None, "beta2 0.99": 0.99, "beta2 0.9": 0.9}
    for condition in CONDITIONS:
        if condition in applies:
            assert simulated[condition] == simulate(
                SHORT, 0.999, second_beta2=applies[condition]
            ), condition
        else:
            assert math.isnan(simulated[condition]), condition
