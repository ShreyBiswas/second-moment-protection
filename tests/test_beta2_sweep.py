import contextlib
import dataclasses
import inspect
import io
import re

import pytest

from second_moment_protection.results import RESULTS_VARIABLE, load, save
from second_moment_protection.schedule import Schedule
from second_moment_protection.statistics import crossing_gap, preference_at, second_lesson_held
from second_moment_protection.task import FULL_VOCABULARY, Task
from second_moment_protection.training import adam
from tests.small import SHORT, TWO_GAPS, VOCABULARY, experiment, synthetic_run

NAME = "beta2_sweep"
LONG = dataclasses.replace(TWO_GAPS[1], lesson_steps=8)  # lessons 20 to 28 and 40 to 48, readout 58
CELLS = ((0.99, SHORT), (0.99, TWO_GAPS[1]), (0.999, LONG))
NUMBER = re.compile(r"nan|\d\.\d{3}")  # the numbers of a table row, in order
NONE_SHOWN = {"first_lesson": 0.0, "second_lesson": 0.0, "either": 0.0}


def key(beta2, schedule):
    return {
        "vocabulary": VOCABULARY,
        "seed": 0,
        "beta2": beta2,
        "gap": schedule.gap,
        "lesson_steps": schedule.lesson_steps,
    }


def refuse(*args, **kwargs):
    raise AssertionError("nothing should be trained")


@pytest.fixture(scope="module")
def first(tmp_path_factory):
    """The three tiny cells of seed 0 at 256 tokens: the results folder and the lines printed."""
    results = tmp_path_factory.mktemp("results")
    printed = io.StringIO()
    with pytest.MonkeyPatch.context() as patch, contextlib.redirect_stdout(printed):
        patch.setenv(RESULTS_VARIABLE, str(results))
        experiment(NAME).main(vocabulary=VOCABULARY, seeds=(0,), cells=CELLS)
    return results, printed.getvalue().splitlines()


def test_the_constants_at_the_top():
    script = experiment(NAME)
    assert script.NAME == NAME and script.SEEDS == (0, 1, 2) and script.FIRST_ONSET == 1500
    assert script.GAPS == {
        0.99: (160, 200, 250, 300, 3000),
        0.999: (300, 450, 700, 1000, 1500, 2200, 3000),
        0.9999: (300, 700, 1500, 3000),
    }
    assert script.LONG_LESSON == 624 and script.LONG_LESSON_GAPS == {
        0.999: (3000,),
        0.9999: (3000,),
    }
    standard = [(b, 1500, g, 156) for b, gaps in script.GAPS.items() for g in gaps]
    cells = [(beta2, s.first_onset, s.gap, s.lesson_steps) for beta2, s in script.CELLS]
    assert cells == standard + [(0.999, 1500, 3000, 624), (0.9999, 1500, 3000, 624)]
    readouts = [s.readout for _, s in script.CELLS]
    # the readout is 1,800 steps after each second exit
    assert readouts == [
        3616,
        3656,
        3706,
        3756,
        6456,
        3756,
        3906,
        4156,
        4456,
        4956,
        5656,
        6456,
        3756,
        4156,
        4956,
        6456,
        6924,
        6924,
    ]
    assert sum(readouts) == 87_704 and all(s.readout in s.evaluations for _, s in script.CELLS)
    # the two smallest gaps leave 4 and 44 updates between the lessons
    assert [s.second_lesson.onset - s.first_lesson.exit for _, s in script.CELLS[:2]] == [4, 44]
    defaults = {name: p.default for name, p in inspect.signature(script.main).parameters.items()}
    assert defaults == {"vocabulary": FULL_VOCABULARY, "seeds": script.SEEDS, "cells": script.CELLS}


def test_the_share_of_probe_pairs_a_cell_shows():
    probe_pairs_shown = experiment(NAME).probe_pairs_shown
    # computed in advance with numpy 2.5.2: 968, 961 and 1,092 of the 1,120 pairs of seed 0
    shares = {"first_lesson": 968 / 1120, "second_lesson": 961 / 1120, "either": 1092 / 1120}
    assert probe_pairs_shown(Task(0, VOCABULARY), Schedule(1500, 3000, 624)) == shares
    assert probe_pairs_shown(Task(0, VOCABULARY), Schedule(1500, 300)) == NONE_SHOWN


def test_the_first_call_trains_and_saves_every_cell(first):
    results, printed = first
    assert len(printed) == 3 + 3 + 3 + 1
    for (beta2, schedule), line in zip(CELLS, printed[:3]):
        assert line.startswith(
            f"vocabulary 256, seed 0, beta2 {beta2}, gap {schedule.gap}, lesson steps"
            f" {schedule.lesson_steps}: trained to step {schedule.readout} and saved in "
        )
        saved = load(NAME, root=results, **key(beta2, schedule))
        run = saved["run"]
        assert run.schedule == schedule.settings() and run.optimiser == adam(beta2).settings()
        assert (run.steps, run.evaluation_steps[-1], run.diverged_at) == (
            schedule.readout,
            schedule.readout,
            None,
        )
        assert run.changes == () and saved["probe_pairs_shown"] == NONE_SHOWN


def test_the_table_is_computed_from_the_saved_runs(first):
    results, printed = first
    assert "vocabulary 256, seeds 0:" in printed[3] and printed[5].endswith("second lesson held")
    for (beta2, schedule), row in zip(CELLS, printed[6:9]):
        run = load(NAME, root=results, **key(beta2, schedule))["run"]
        assert row.startswith(f"{beta2:6}  {schedule.gap:5d}  {schedule.lesson_steps:6d}  ")
        after_second = preference_at(run, schedule.second_lesson.exit).value
        readout = preference_at(run, schedule.readout)
        expected = [f"{after_second:.3f}"] * 3 + [f"{readout.value:.3f}"] * 3
        assert NUMBER.findall(row[23:]) == [*expected, f"{readout.decisive_share:.3f}", "0.000"]
        assert row.endswith(f"in {int(second_lesson_held(readout.value))} of 1 seeds")


def test_the_crossing_of_a_beta2_run_at_two_gaps(first):
    results, printed = first
    runs = [load(NAME, root=results, **key(0.99, schedule))["run"] for schedule in TWO_GAPS]
    found = crossing_gap(runs)
    # with two gaps the means fall through one half once at most; where they do not, the line
    # says on which side of the gaps run the crossing is, or that the means rise
    if found.gap is not None:
        where = f"is at gap {found.gap:,.0f}"
    elif found.above is None:
        where = f"{UNBRACKETED}: it is above the largest gap run, {found.below}"
    elif found.below is None:
        where = f"{UNBRACKETED}: it is below the smallest gap run, {found.above}"
    else:
        where = f"{UNBRACKETED}: {RISES}"
    # beta2 0.999 has one cell, with long lessons, and no line
    assert printed[9:] == [f"beta2 0.99: the crossing of one half {where}"]


def test_a_second_call_trains_nothing_and_prints_the_same_table(first, monkeypatch, capsys):
    results, printed = first
    monkeypatch.setenv(RESULTS_VARIABLE, str(results))
    script = experiment(NAME)
    monkeypatch.setattr(script, "train", refuse)
    script.main(vocabulary=VOCABULARY, seeds=(0,), cells=CELLS)
    assert capsys.readouterr().out.splitlines() == printed[3:]


FALLS = [(0.999, SHORT, 0.75), (0.999, TWO_GAPS[1], 0.25)]  # one half is crossed at sqrt(10 * 20)
AT_14 = "beta2 0.999: the crossing of one half is at gap 14"
UNBRACKETED = "is not bracketed by the gaps run"
NOT_BRACKETED = f"beta2 0.999: the crossing of one half {UNBRACKETED}"
RISES = "the mean rises through one half as the gap grows, and does not fall through it"
# two more gaps of SHORT, with readouts at 74 and 114
FORTY, EIGHTY = (dataclasses.replace(SHORT, gap=gap, end=120) for gap in (40, 80))


@pytest.mark.parametrize(
    ("cells", "line"),
    [
        pytest.param(FALLS, AT_14, id="falls-through-one-half"),
        pytest.param([*FALLS, (0.999, LONG, 0.875)], AT_14, id="long-lessons-left-out"),
        pytest.param(
            [(0.999, SHORT, 0.625), (0.999, TWO_GAPS[1], 0.5)],
            NOT_BRACKETED + ": it is above the largest gap run, 20",
            id="never-below",
        ),
        pytest.param(
            [(0.999, SHORT, 0.25), (0.999, TWO_GAPS[1], 0.125)],
            NOT_BRACKETED + ": it is below the smallest gap run, 10",
            id="always-below",
        ),
        pytest.param(
            [(0.999, SHORT, 0.25), (0.999, TWO_GAPS[1], 0.75)],
            NOT_BRACKETED + ": " + RISES,
            id="rises",
        ),
        pytest.param(
            [
                (0.999, dataclasses.replace(SHORT, end=120), 0.75),
                (0.999, dataclasses.replace(TWO_GAPS[1], end=120), 0.25),
                (0.999, FORTY, 0.75),
                (0.999, EIGHTY, 0.25),
            ],
            AT_14 + ", the first of 2 places where the mean falls through one half",
            id="falls-twice",
        ),
    ],
)
def test_the_crossing_line(tmp_path, monkeypatch, capsys, cells, line):
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))
    for beta2, schedule, value in cells:  # runs made without training, with this readout preference
        run = synthetic_run(
            schedule, {schedule.readout: round(value * 2240)}, optimiser=adam(beta2)
        )
        save(NAME, **key(beta2, schedule), run=run, probe_pairs_shown=NONE_SHOWN)
    experiment(NAME).print_headline(
        VOCABULARY, (0,), [(beta2, schedule) for beta2, schedule, _ in cells]
    )
    assert capsys.readouterr().out.splitlines()[-1] == line


def test_the_shown_column_is_the_mean_share_that_either_lesson_shows(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))
    # runs made without training; the three shares of each differ, and so do the cells and seeds
    shares = {
        (SHORT, 0): {"first_lesson": 0.125, "second_lesson": 0.25, "either": 0.375},
        (SHORT, 1): {"first_lesson": 0.25, "second_lesson": 0.5, "either": 0.625},
        (LONG, 0): {"first_lesson": 0.25, "second_lesson": 0.5, "either": 0.75},
        (LONG, 1): {"first_lesson": 0.5, "second_lesson": 0.875, "either": 1.0},
    }
    for (schedule, seed), shown in shares.items():
        run = synthetic_run(schedule, seed=seed)
        save(NAME, **{**key(0.999, schedule), "seed": seed}, run=run, probe_pairs_shown=shown)
    experiment(NAME).print_headline(VOCABULARY, (0, 1), [(0.999, SHORT), (0.999, LONG)])
    rows = capsys.readouterr().out.splitlines()[3:5]
    # the last number of a row: the mean over its two seeds of the share either lesson shows
    assert [NUMBER.findall(row)[-1] for row in rows] == ["0.500", "0.875"]


def test_no_crossing_is_read_where_every_lesson_is_longer_than_the_standard_one(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))
    # lessons of 160 batches, four more than the standard 156, at two gaps: the preference falls
    # through one half between them, and the probe set's pairs are not kept out of such lessons
    cells = [
        (dataclasses.replace(SHORT, gap=200, lesson_steps=160, end=600), 0.75),
        (dataclasses.replace(SHORT, gap=300, lesson_steps=160, end=600), 0.25),
    ]
    for schedule, value in cells:
        run = synthetic_run(schedule, {schedule.readout: round(value * 2240)})
        save(NAME, **key(0.999, schedule), run=run, probe_pairs_shown=NONE_SHOWN)
    experiment(NAME).print_headline(VOCABULARY, (0,), [(0.999, schedule) for schedule, _ in cells])
    assert capsys.readouterr().out.splitlines()[5:] == [
        "beta2 0.999: the crossing of one half is not read, because lessons of 160 batches show"
        " pairs of the probe set"
    ]


@pytest.mark.parametrize(
    ("vocabulary", "seeds", "message"),
    [
        (100, (0,), "multiple of 8 and at least 256, got 100"),
        (VOCABULARY, (3,), r"distinct values from \(0, 1, 2\), got \(3,\)"),
        (VOCABULARY, (0, 0), r"got \(0, 0\)"),
    ],
)
def test_wrong_arguments_are_refused_before_anything_is_trained(
    tmp_path, monkeypatch, vocabulary, seeds, message
):
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))
    script = experiment(NAME)
    monkeypatch.setattr(script, "train", refuse)
    with pytest.raises(ValueError, match=message):
        script.main(vocabulary=vocabulary, seeds=seeds, cells=CELLS)
    assert list(tmp_path.iterdir()) == []
