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

from second_moment_protection import results
from second_moment_protection.results import RESULTS_VARIABLE, load, result_folder, save, saved_keys
from second_moment_protection.statistics import over_seeds, preference_at, second_lesson_held
from second_moment_protection.task import FULL_VOCABULARY
from second_moment_protection.training import adam
from tests.small import SHORT, TWO_GAPS, VOCABULARY, experiment

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments" / "gap_decides.py"
NUMBER = re.compile(r"nan|\d\.\d{3}")  # the numbers of a table row, in order
NO_READOUT = "without a readout"


TRAINED_10 = "vocabulary 256, seed 0, first onset 20, gap 10: trained to step 60 and saved in "
TRAINED_20 = "vocabulary 256, seed 0, first onset 20, gap 20: trained to step 60 and saved in "


def key(seed, schedule):
    return {
        "vocabulary": VOCABULARY,
        "seed": seed,
        "first_onset": schedule.first_onset,
        "gap": schedule.gap,
    }


def refuse_to_train(*args, **kwargs):
    raise AssertionError("nothing should be trained")


@pytest.fixture(scope="module")
def first(tmp_path_factory):
    """One call of main at 256 tokens, seed 0 and the two tiny schedules: its folder, its lines."""
    root = tmp_path_factory.mktemp("results")
    printed = io.StringIO()
    with pytest.MonkeyPatch.context() as patch, contextlib.redirect_stdout(printed):
        patch.setenv(RESULTS_VARIABLE, str(root))
        experiment("gap_decides").main(vocabulary=VOCABULARY, seeds=(0,), schedules=TWO_GAPS)
    return root, printed.getvalue().splitlines()


def table(printed):
    """The last five lines: three lines of headings, then one row per tiny schedule."""
    return printed[-5:]


def test_the_constants_at_the_top():
    script = experiment("gap_decides")
    assert script.SEEDS == (0, 1, 2, 3, 4, 5)
    assert (script.FIRST_ONSETS, script.GAPS) == ((1500, 6000), (300, 3000))
    assert [(s.first_onset, s.gap) for s in script.SCHEDULES] == [
        (1500, 300),
        (1500, 3000),
        (6000, 300),
        (6000, 3000),
    ]
    assert [s.readout for s in script.SCHEDULES] == [3756, 6456, 8256, 10956]
    assert [len(s.evaluations) for s in script.SCHEDULES] == [129, 129, 129, 129]
    assert all(s.lesson_steps == 156 and s.end == 12_500 for s in script.SCHEDULES)
    defaults = {name: p.default for name, p in inspect.signature(script.main).parameters.items()}
    assert defaults == {
        "vocabulary": FULL_VOCABULARY,
        "seeds": script.SEEDS,
        "schedules": script.SCHEDULES,
    }
    assert script.OPTIMISER == adam()
    # the script trains and loads its runs with the library's functions, not with its own
    assert script.run_once is results.run_once and script.load_run is results.load_run


def test_the_tiny_schedules():
    assert [s.readout for s in TWO_GAPS] == [44, 54]
    assert [s.evaluations for s in TWO_GAPS] == [
        (0, 20, 24, 34, 40, 44, 60),
        (0, 20, 24, 40, 44, 54, 60),
    ]


def test_the_first_call_trains_and_saves_every_run(first):
    root, printed = first
    assert len(printed) == 2 + 5
    # one line per run trained, which names its key
    assert printed[0].startswith(TRAINED_10) and printed[1].startswith(TRAINED_20)
    assert saved_keys("gap_decides", root=root) == [key(0, TWO_GAPS[0]), key(0, TWO_GAPS[1])]
    headings = table(printed)[:3]
    assert "vocabulary 256, seeds 0:" in headings[0]
    assert headings[2].split()[:3] == ["first", "onset", "gap"] and headings[2].endswith(
        "second lesson held"
    )


def test_each_saved_run_is_a_whole_run_of_its_schedule(first):
    root, _ = first
    for schedule in TWO_GAPS:
        run = load("gap_decides", root=root, **key(0, schedule))["run"]
        assert run.schedule == schedule.settings() and run.optimiser == adam().settings()
        assert (run.seed, run.vocabulary, run.steps, run.diverged_at) == (0, VOCABULARY, 60, None)
        assert tuple(run.evaluation_steps) == schedule.evaluations
        assert run.answers.shape == (7, 2240) and run.answers.dtype == np.int8
        assert run.loss.shape == (60,) and run.second_moment.shape == (61, 7)
        assert not np.isnan(run.writes).any()  # both lessons were trained in full


def test_the_two_runs_are_one_run_until_the_earlier_second_lesson(first):
    root, _ = first
    a, b = (load("gap_decides", root=root, **key(0, schedule))["run"] for schedule in TWO_GAPS)
    assert np.array_equal(a.loss[:30], b.loss[:30]) and a.loss[30] != b.loss[30]
    assert np.array_equal(a.second_moment[:31], b.second_moment[:31], equal_nan=True)
    assert np.array_equal(a.answers[:3], b.answers[:3])  # evaluations at steps 0, 20 and 24


def test_the_table_is_computed_from_the_saved_runs(first):
    root, printed = first
    for schedule, row in zip(TWO_GAPS, table(printed)[3:]):
        run = load("gap_decides", root=root, **key(0, schedule))["run"]
        assert row.split()[:2] == [str(schedule.first_onset), str(schedule.gap)]
        steps = (schedule.first_lesson.exit, schedule.second_lesson.exit, schedule.readout)
        after_first, after_second, readout = (preference_at(run, step) for step in steps)
        expected = [after_first.value] * 3 + [after_second.value] * 3 + [readout.value] * 3
        # one seed: the mean, the lowest and the highest are the same number
        assert NUMBER.findall(row) == [
            f"{value:.3f}" for value in [*expected, readout.decisive_share]
        ]
        if math.isnan(readout.value):
            assert row.endswith(f"in 0 of 0 seeds; 1 {NO_READOUT}")
        else:
            assert row.endswith(f"in {int(second_lesson_held(readout.value))} of 1 seeds")


def test_a_second_call_trains_nothing_and_prints_the_same_table(first, monkeypatch, capsys):
    root, printed = first
    monkeypatch.setenv(RESULTS_VARIABLE, str(root))
    script = experiment("gap_decides")
    monkeypatch.setattr(script, "train", refuse_to_train)
    script.main(vocabulary=VOCABULARY, seeds=(0,), schedules=TWO_GAPS)
    assert capsys.readouterr().out.splitlines() == table(printed)


def test_a_deleted_result_is_trained_again_and_nothing_else(first, tmp_path, monkeypatch, capsys):
    root, printed = first
    shutil.copytree(root, tmp_path, dirs_exist_ok=True)
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))
    shutil.rmtree(result_folder("gap_decides", **key(0, TWO_GAPS[1])))
    script = experiment("gap_decides")
    trained, real_train = [], script.train

    def counting_train(model, stream, *args, **kwargs):
        trained.append((stream.task.seed, stream.schedule))
        return real_train(model, stream, *args, **kwargs)

    monkeypatch.setattr(script, "train", counting_train)
    script.main(vocabulary=VOCABULARY, seeds=(0,), schedules=TWO_GAPS)
    lines = capsys.readouterr().out.splitlines()
    assert trained == [(0, TWO_GAPS[1])]
    assert lines[0].startswith(TRAINED_20) and lines[1:] == table(printed)
    again = load("gap_decides", **key(0, TWO_GAPS[1]))["run"]
    before = load("gap_decides", root=root, **key(0, TWO_GAPS[1]))["run"]
    assert np.array_equal(again.loss, before.loss) and np.array_equal(again.answers, before.answers)


def test_a_saved_run_of_another_schedule_is_refused(first, monkeypatch, capsys):
    root, _ = first
    monkeypatch.setenv(RESULTS_VARIABLE, str(root))
    longer = dataclasses.replace(SHORT, end=80)  # SHORT's key
    script = experiment("gap_decides")
    monkeypatch.setattr(script, "train", refuse_to_train)
    folder = re.escape(str(result_folder("gap_decides", **key(0, SHORT))))
    with pytest.raises(ValueError, match=folder):
        script.main(vocabulary=VOCABULARY, seeds=(0,), schedules=(TWO_GAPS[1], longer))
    with pytest.raises(ValueError, match=folder):
        script.print_headline(VOCABULARY, (0,), (longer,))
    assert capsys.readouterr().out == ""
    assert load("gap_decides", **key(0, SHORT))["run"].schedule == SHORT.settings()
    assert len(saved_keys("gap_decides")) == 2


def test_a_saved_run_of_another_schedule_is_refused_when_its_turn_comes(
    first, tmp_path, monkeypatch, capsys
):
    root, _ = first
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))  # where nothing is saved yet
    longer = dataclasses.replace(TWO_GAPS[1], end=80)  # the key of TWO_GAPS[1]
    run = load("gap_decides", root=root, **key(0, TWO_GAPS[1]))["run"]
    folder = save(
        "gap_decides",
        **key(0, TWO_GAPS[1]),
        run=dataclasses.replace(run, schedule=longer.settings()),
    )
    script = experiment("gap_decides")
    trained = []

    def train_without_training(model, stream, *args, **kwargs):
        trained.append(stream.schedule)
        return load("gap_decides", root=root, **key(0, stream.schedule))["run"]

    monkeypatch.setattr(script, "train", train_without_training)
    with pytest.raises(ValueError, match=re.escape(str(folder))):
        script.main(vocabulary=VOCABULARY, seeds=(0,), schedules=TWO_GAPS)
    # the run of gap 10 stands before it in the loop, and is trained and saved before the refusal
    lines = capsys.readouterr().out.splitlines()
    assert trained == [TWO_GAPS[0]]
    assert len(lines) == 1 and lines[0].startswith(TRAINED_10)
    assert saved_keys("gap_decides") == [key(0, TWO_GAPS[0]), key(0, TWO_GAPS[1])]
    assert load("gap_decides", **key(0, TWO_GAPS[1]))["run"].schedule == longer.settings()


def test_a_seed_without_a_readout_is_counted_and_named(first, tmp_path, monkeypatch, capsys):
    root, _ = first
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))
    run = load("gap_decides", root=root, **key(0, SHORT))["run"]
    # seed 1: the same run, as it would be had its loss stopped being finite at step 30
    early = run.evaluation_steps < 30
    lost = np.full((1, 256), np.nan)
    diverged = dataclasses.replace(
        run,
        seed=1,
        steps=30,
        diverged_at=30,
        loss=run.loss[:30],
        second_moment=run.second_moment[:31],
        evaluation_steps=run.evaluation_steps[early],
        answers=run.answers[early],
        holdout_accuracy=run.holdout_accuracy[early],
        writes=np.concatenate([run.writes[:1], lost]),
        taught_second_moment=np.concatenate([run.taught_second_moment[:3], lost]),
    )
    # seed 2: the same run, with every answer naming a class that is neither lesson's
    first_class, second_class = run.first_lesson_class, run.second_lesson_class
    third = np.where(
        (first_class + 1) % 8 != second_class, (first_class + 1) % 8, (first_class + 2) % 8
    )
    undecided = dataclasses.replace(
        run, seed=2, answers=np.tile(third.astype(np.int8), (len(run.evaluation_steps), 1))
    )
    # seed 3: the same run, with every answer naming the second lesson's class
    second = dataclasses.replace(
        run, seed=3, answers=np.tile(second_class.astype(np.int8), (len(run.evaluation_steps), 1))
    )
    runs = (run, diverged, undecided, second)
    for seed, each in enumerate(runs):
        save("gap_decides", **key(seed, SHORT), run=each)
    experiment("gap_decides").print_headline(VOCABULARY, (0, 1, 2, 3), (SHORT,))
    row = capsys.readouterr().out.splitlines()[-1]
    readouts = [preference_at(each, SHORT.readout) for each in runs]
    assert math.isnan(readouts[1].decisive_share) and readouts[2].decisive_share == 0.0
    counted = [p.value for p in readouts if not math.isnan(p.value)]
    held = sum(second_lesson_held(value) for value in counted)
    assert row.endswith(
        f"in {held} of {len(counted)} seeds; {len(runs) - len(counted)} {NO_READOUT}"
    )
    numbers = NUMBER.findall(row)
    steps = (SHORT.first_lesson.exit, SHORT.second_lesson.exit, SHORT.readout)
    for column, step in enumerate(steps):
        values = over_seeds([preference_at(each, step).value for each in runs])
        assert values.low < values.high  # two different values in the cell
        # the mean, the lowest and the highest, in that order
        assert numbers[3 * column : 3 * column + 3] == [f"{value:.3f}" for value in values[:3]]
    decisive = over_seeds([p.decisive_share for p in readouts])  # the diverged seed is left out
    assert numbers[9] == f"{decisive.mean:.3f}" and decisive.counted == 3


@pytest.mark.parametrize(
    ("vocabulary", "seeds", "message"),
    [
        (100, (0,), "multiple of 8 and at least 256, got 100"),
        (260, (0,), "multiple of 8 and at least 256, got 260"),
        (248, (0,), "multiple of 8 and at least 256, got 248"),
        (VOCABULARY, (6,), r"distinct values from \(0, 1, 2, 3, 4, 5\), got \(6,\)"),
        (VOCABULARY, (0, 0), r"distinct values from \(0, 1, 2, 3, 4, 5\), got \(0, 0\)"),
        (VOCABULARY, (), r"distinct values from \(0, 1, 2, 3, 4, 5\), got \(\)"),
    ],
)
def test_wrong_arguments_are_refused_before_anything_is_trained(
    tmp_path, monkeypatch, vocabulary, seeds, message
):
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))
    script = experiment("gap_decides")
    monkeypatch.setattr(script, "train", refuse_to_train)
    with pytest.raises(ValueError, match=message):
        script.main(vocabulary=vocabulary, seeds=seeds, schedules=TWO_GAPS)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--seeds", "6"], "choose from 0, 1, 2, 3, 4, 5"),
        (
            ["--vocabulary", "100", "--seeds", "0"],
            "vocabulary must be a multiple of 8 and at least 256, got 100",
        ),
    ],
)
def test_the_command_line_refuses_wrong_values(tmp_path, arguments, message):
    environment = {**os.environ, "PYTHONPATH": str(ROOT), RESULTS_VARIABLE: str(tmp_path)}
    finished = subprocess.run(
        [sys.executable, str(SCRIPT), *arguments],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert finished.returncode == 2 and message in finished.stderr
    assert finished.stdout == "" and list(tmp_path.iterdir()) == []


def test_the_script_is_loaded_from_its_file_as_a_new_module():
    a, b = experiment("gap_decides"), experiment("gap_decides")
    assert a is not b and Path(a.__file__) == SCRIPT
    with pytest.raises(FileNotFoundError):
        experiment("no_such_script")


def test_a_run_saved_meanwhile_is_not_trained_again(first, tmp_path, monkeypatch, capsys):
    root, printed = first
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))  # where nothing is saved yet
    script = experiment("gap_decides")
    trained = []

    def train_while_another_process_saves_the_next_run(model, stream, *args, **kwargs):
        trained.append(stream.schedule)
        shutil.copytree(
            result_folder("gap_decides", root=root, **key(0, TWO_GAPS[1])),
            result_folder("gap_decides", **key(0, TWO_GAPS[1])),
        )
        # the run this call would train, without the training
        return load("gap_decides", root=root, **key(0, stream.schedule))["run"]

    monkeypatch.setattr(script, "train", train_while_another_process_saves_the_next_run)
    script.main(vocabulary=VOCABULARY, seeds=(0,), schedules=TWO_GAPS)
    lines = capsys.readouterr().out.splitlines()
    # the run of gap 20 is looked for when its turn comes, and is saved by then
    assert trained == [TWO_GAPS[0]]
    assert lines[0].startswith(TRAINED_10) and lines[1:] == table(printed)


def test_a_run_saved_while_it_is_trained_is_kept(first, tmp_path, monkeypatch, capsys):
    root, printed = first
    shutil.copytree(root, tmp_path, dirs_exist_ok=True)
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))
    folder = result_folder("gap_decides", **key(0, TWO_GAPS[1]))
    shutil.rmtree(folder)
    script = experiment("gap_decides")
    saved_by_the_other = load("gap_decides", root=root, **key(0, TWO_GAPS[1]))["run"]

    def train_while_another_process_saves_the_same_run(model, stream, *args, **kwargs):
        shutil.copytree(result_folder("gap_decides", root=root, **key(0, TWO_GAPS[1])), folder)
        # this process's run, told apart from the other's by its loss
        return dataclasses.replace(saved_by_the_other, loss=saved_by_the_other.loss + 1.0)

    monkeypatch.setattr(script, "train", train_while_another_process_saves_the_same_run)
    script.main(vocabulary=VOCABULARY, seeds=(0,), schedules=TWO_GAPS)
    kept = "saved by another process meanwhile, and that result is kept"
    assert capsys.readouterr().out.splitlines() == [
        f"vocabulary 256, seed 0, first onset 20, gap 20: {kept}",
        *table(printed),
    ]
    again = load("gap_decides", **key(0, TWO_GAPS[1]))["run"]
    assert np.array_equal(again.loss, saved_by_the_other.loss)


def test_a_saved_run_of_another_optimiser_is_refused(first, tmp_path, monkeypatch, capsys):
    root, _ = first
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))
    run = load("gap_decides", root=root, **key(0, SHORT))["run"]
    save(
        "gap_decides",
        **key(0, SHORT),
        run=dataclasses.replace(run, optimiser=adam(0.99).settings()),
    )
    script = experiment("gap_decides")
    monkeypatch.setattr(script, "train", refuse_to_train)
    folder = re.escape(str(result_folder("gap_decides", **key(0, SHORT))))
    with pytest.raises(ValueError, match=folder):
        script.main(vocabulary=VOCABULARY, seeds=(0,), schedules=TWO_GAPS)
    with pytest.raises(ValueError, match="'beta2': 0.99,"):
        script.print_headline(VOCABULARY, (0,), (SHORT,))
    assert capsys.readouterr().out == ""
    assert saved_keys("gap_decides") == [key(0, SHORT)]
