import contextlib
import inspect
import io
import re
import shutil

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
from tests.small import SHORT, VOCABULARY, experiment, synthetic_run

NAME = "weaker_second_lesson"
CONDITIONS = ("untouched", "cap", "beta2 0.99", "beta2 0.9")
NUMBER = re.compile(r"[+-]?(?:nan|\d\.\d{3})")  # a table row's numbers, in order, with their signs
SCALE = {"change": "scale_loss_during", "step": 30, "onset": 30, "exit": 34, "factor": 0.1}


def key(condition):
    return {
        "vocabulary": VOCABULARY,
        "seed": 0,
        "gap": SHORT.gap,
        "loss_scale": 0.1,
        "condition": condition,
    }


def refuse(*args, **kwargs):
    raise AssertionError("nothing should be trained, and no state made or loaded")


@pytest.fixture(scope="module")
def first(tmp_path_factory):
    """The four conditions at loss scale 0.1, seed 0 and SHORT, at 256 tokens: the results
    folder, the states folder and the lines printed."""
    results, states = tmp_path_factory.mktemp("results"), tmp_path_factory.mktemp("states")
    printed = io.StringIO()
    with pytest.MonkeyPatch.context() as patch, contextlib.redirect_stdout(printed):
        patch.setenv(RESULTS_VARIABLE, str(results))
        patch.setenv(STATES_VARIABLE, str(states))
        experiment(NAME).main(
            vocabulary=VOCABULARY, seeds=(0,), schedules=(SHORT,), loss_scales=(0.1,)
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


def loaded(results, condition):
    return load(NAME, root=results, **key(condition))["run"]


def test_the_constants_at_the_top():
    script = experiment(NAME)
    assert script.NAME == NAME and script.SEEDS == (0, 1, 2, 3, 4, 5)
    assert script.LOSS_SCALES == (0.3, 0.1, 0.03) and all(
        type(scale) is float for scale in script.LOSS_SCALES
    )
    assert script.CONDITIONS == CONDITIONS and script.OPTIMISER == adam()
    assert [(s.first_onset, s.gap, s.readout) for s in script.SCHEDULES] == [
        (1500, 300, 3756),
        (1500, 3000, 6456),
    ]
    defaults = {name: p.default for name, p in inspect.signature(script.main).parameters.items()}
    assert defaults == {
        "vocabulary": FULL_VOCABULARY,
        "seeds": script.SEEDS,
        "schedules": script.SCHEDULES,
        "loss_scales": script.LOSS_SCALES,
    }


def test_the_first_call_makes_one_state_and_four_continuations(first):
    results, states, printed = first
    assert len(printed) == 4 + 3 + 4
    for condition, line in zip(CONDITIONS, printed[:4]):
        assert line.startswith(
            f"vocabulary 256, seed 0, gap 10, loss scale 0.1, condition {condition}: "
            "trained to step 44 and saved in "
        )
    # the first continuation's minutes include making the state; the others' do not
    assert printed[0].endswith(", including making the state at step 30")
    assert not any("including" in line for line in printed[1:4])
    keys = saved_keys(NAME, root=results)
    assert len(keys) == 4 and all(key(condition) in keys for condition in CONDITIONS)
    assert all(type(each["loss_scale"]) is float for each in keys)
    assert len([state for state in states.iterdir() if not state.name.startswith(".")]) == 1


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        ("untouched", ["scale_loss_during"]),
        ("cap", ["scale_loss_during", "cap_second_moment"]),
        ("beta2 0.99", ["scale_loss_during", "beta2_during", "beta2_during"]),
        ("beta2 0.9", ["scale_loss_during", "beta2_during", "beta2_during"]),
    ],
)
def test_every_condition_trains_the_weaker_lesson_first(first, condition, expected):
    results, _, _ = first
    run = loaded(results, condition)
    assert [note["change"] for note in run.changes] == expected
    assert run.changes[0] == SCALE  # the weaker lesson, noted once at the onset
    if condition.startswith("beta2"):
        beta2 = float(condition.split()[1])
        assert [(note["step"], note["beta2"]) for note in run.changes[1:]] == [
            (30, beta2),
            (34, beta2),
        ]
    assert (run.steps, run.evaluation_steps[-1], run.diverged_at) == (
        SHORT.readout,
        SHORT.readout,
        None,
    )
    assert run.schedule == SHORT.settings() and run.optimiser == adam().settings()


def test_every_condition_starts_from_the_same_state(first):
    results, _, _ = first
    untouched = loaded(results, "untouched")
    for condition in CONDITIONS[1:]:
        run = loaded(results, condition)
        assert (
            np.array_equal(run.loss[:31], untouched.loss[:31])
            and run.loss[31] != untouched.loss[31]
        )
        assert np.array_equal(run.second_moment[:31], untouched.second_moment[:31], equal_nan=True)


def test_the_table_is_computed_from_the_saved_runs(first):
    results, _, printed = first
    assert "vocabulary 256, seeds 0:" in printed[4] and printed[6].endswith("second lesson held")
    untouched = [loaded(results, "untouched")]
    for condition, row in zip(CONDITIONS, printed[7:]):
        runs = [loaded(results, condition)]
        assert row.startswith(f"{SHORT.gap:5d}  {0.1:10}  {condition:10}  ")
        holdout = holdout_accuracy_at(runs[0], SHORT.second_lesson.exit)
        after_second = preference_at(runs[0], SHORT.second_lesson.exit).value
        readout = preference_at(runs[0], SHORT.readout)
        # the difference from the untouched condition at the same loss scale
        difference = paired_difference(runs, untouched).mean
        expected = (
            [f"{holdout:.3f}"] * 3
            + [f"{after_second:.3f}"] * 3
            + [f"{readout.value:.3f}"] * 3
            + [f"{difference:+.3f}"] * 3
        )
        assert NUMBER.findall(row[31:]) == [*expected, f"{readout.decisive_share:.3f}"]
        assert row.endswith(f"in {int(second_lesson_held(readout.value))} of 1 seeds")


def test_the_table_pairs_each_seed_with_the_untouched_run_of_its_own_loss_scale(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))

    def at_readout(seed, answers):
        """A run made without training, with this many of 2,240 answers naming the first lesson's
        class at the readout, and half of them at every other evaluation."""
        return synthetic_run(SHORT, {SHORT.readout: answers}, seed=seed)

    runs = {
        (0.3, "untouched"): [at_readout(0, 1680), at_readout(1, 1680)],
        (0.3, "cap"): [at_readout(0, 560), at_readout(1, 1120)],
        (0.1, "untouched"): [at_readout(0, 2240), at_readout(1, 2240)],
        # seed 0 diverged at step 30, before its second lesson ended
        (0.1, "cap"): [synthetic_run(SHORT, diverged_at=30), at_readout(1, 280)],
    }
    for scale in (0.3, 0.1):
        for condition in CONDITIONS:
            for run in runs.get((scale, condition), [at_readout(0, 1120), at_readout(1, 1120)]):
                save(NAME, **{**key(condition), "seed": run.seed, "loss_scale": scale}, run=run)
    experiment(NAME).print_headline(VOCABULARY, (0, 1), (SHORT,), (0.3, 0.1))
    rows = capsys.readouterr().out.splitlines()[3:]
    assert len(rows) == 8 and rows[1].startswith(f"{SHORT.gap:5d}  {0.3:10}  {'cap':10}  ")
    # the holdout accuracy and the preference after the second lesson, the preference at the
    # readout and less untouched, each as mean [lowest, highest], then the decisive share: seed 0
    # is 0.250 less 0.750, seed 1 is 0.500 less 0.750
    assert NUMBER.findall(rows[1][31:]) == ["1.000"] * 3 + ["0.500"] * 3 + [
        "0.375",
        "0.250",
        "0.500",
        "-0.375",
        "-0.500",
        "-0.250",
        "1.000",
    ]
    assert rows[1].endswith("in 1 of 2 seeds")
    # seed 0 has no value and is counted; seed 1 is 0.125 less the untouched 1.000 of its own loss
    # scale, where loss scale 0.3's untouched run would give -0.625
    assert rows[5].startswith(f"{SHORT.gap:5d}  {0.1:10}  {'cap':10}  ")
    assert NUMBER.findall(rows[5][31:]) == ["1.000"] * 3 + ["0.500"] * 3 + ["0.125"] * 3 + [
        "-0.875"
    ] * 3 + ["1.000"]
    assert rows[5].endswith("in 1 of 1 seeds; 1 without a readout")


def test_a_second_call_trains_nothing_and_loads_no_state(first, monkeypatch, capsys):
    results, states, printed = first
    monkeypatch.setenv(RESULTS_VARIABLE, str(results))
    monkeypatch.setenv(STATES_VARIABLE, str(states))
    script = experiment(NAME)
    monkeypatch.setattr(script, "state_before_second_lesson", refuse)
    monkeypatch.setattr(script, "continue_training", refuse)
    script.main(vocabulary=VOCABULARY, seeds=(0,), schedules=(SHORT,), loss_scales=(0.1,))
    assert capsys.readouterr().out.splitlines() == printed[4:]


def test_deleted_continuations_are_trained_again_from_one_state(first, copied, monkeypatch, capsys):
    _, _, printed = first
    for condition in ("cap", "beta2 0.9"):
        shutil.rmtree(result_folder(NAME, root=copied[0], **key(condition)))
    script = experiment(NAME)
    made, real = [], script.state_before_second_lesson

    def state_before_second_lesson(stream, optimiser):
        made.append(stream.schedule.gap)
        return real(stream, optimiser)

    monkeypatch.setattr(script, "state_before_second_lesson", state_before_second_lesson)
    script.main(vocabulary=VOCABULARY, seeds=(0,), schedules=(SHORT,), loss_scales=(0.1,))
    lines = capsys.readouterr().out.splitlines()
    # the state is asked for once, by the first of the two, and serves both
    assert made == [10]
    assert [line.split(": ")[0] for line in lines[:2]] == [
        "vocabulary 256, seed 0, gap 10, loss scale 0.1, condition cap",
        "vocabulary 256, seed 0, gap 10, loss scale 0.1, condition beta2 0.9",
    ]
    assert lines[2:] == printed[4:]


@pytest.mark.parametrize(
    ("vocabulary", "seeds", "loss_scales", "message"),
    [
        (100, (0,), (0.1,), "multiple of 8 and at least 256, got 100"),
        (VOCABULARY, (6,), (0.1,), r"distinct values from \(0, 1, 2, 3, 4, 5\), got \(6,\)"),
        (VOCABULARY, (0,), (), "loss scales must be one or more distinct values"),
        (VOCABULARY, (0,), (0.1, 0.1), "loss scales must be one or more distinct values"),
        (VOCABULARY, (0,), (1.0,), "a float above 0 and below 1"),
        (VOCABULARY, (0,), (0.0,), "a float above 0 and below 1"),
        (VOCABULARY, (0,), (1,), "a float above 0 and below 1"),
    ],
)
def test_wrong_arguments_are_refused_before_anything_is_trained(
    tmp_path, monkeypatch, vocabulary, seeds, loss_scales, message
):
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path / "results"))
    monkeypatch.setenv(STATES_VARIABLE, str(tmp_path / "states"))
    script = experiment(NAME)
    monkeypatch.setattr(script, "state_before_second_lesson", refuse)
    with pytest.raises(ValueError, match=message):
        script.main(vocabulary=vocabulary, seeds=seeds, schedules=(SHORT,), loss_scales=loss_scales)
    assert list(tmp_path.iterdir()) == []
