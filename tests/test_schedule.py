import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from second_moment_protection import __version__
from second_moment_protection.schedule import (
    END,
    EVALUATION_EVERY,
    LESSON_STEPS,
    READOUT_DELAY,
    Lesson,
    Schedule,
)

ROOT = Path(__file__).resolve().parents[1]

# (first onset, first exit, second onset, second exit, readout, end) of the four cells
CELLS = {
    (1500, 300): (1500, 1656, 1800, 1956, 3756, 12500),
    (1500, 3000): (1500, 1656, 4500, 4656, 6456, 12500),
    (6000, 300): (6000, 6156, 6300, 6456, 8256, 12500),
    (6000, 3000): (6000, 6156, 9000, 9156, 10956, 12500),
}
# the evaluations of each cell that are not multiples of 100: both exits and the readout
OFF_THE_HUNDREDS = {
    (1500, 300): [1656, 1956, 3756],
    (1500, 3000): [1656, 4656, 6456],
    (6000, 300): [6156, 6456, 8256],
    (6000, 3000): [6156, 9156, 10956],
}
# (second onset, second exit, readout) at first onset 1500, for the cells of a later sweep
SWEEP = {
    160: (1660, 1816, 3616),
    200: (1700, 1856, 3656),
    250: (1750, 1906, 3706),
    450: (1950, 2106, 3906),
    700: (2200, 2356, 4156),
    1000: (2500, 2656, 4456),
    1500: (3000, 3156, 4956),
    2200: (3700, 3856, 5656),
}


def steps(schedule):
    first, second = schedule.first_lesson, schedule.second_lesson
    return (first.onset, first.exit, second.onset, second.exit, schedule.readout, schedule.end)


def loaded(module):
    """The modules a fresh interpreter holds after importing `module` from this folder."""
    code = f"import sys, {module}; print(' '.join(sys.modules))"
    shown = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return set(shown.stdout.split())


def test_the_package_version_and_a_schedule_without_numpy_or_torch():
    assert __version__ == "0.1.0"
    assert not {"numpy", "torch"} & loaded("second_moment_protection.schedule")


def test_the_defaults():
    assert (LESSON_STEPS, READOUT_DELAY, END, EVALUATION_EVERY) == (156, 1800, 12500, 100)
    schedule = Schedule(1500, 300)
    assert (
        schedule.lesson_steps,
        schedule.readout_delay,
        schedule.end,
        schedule.evaluation_every,
    ) == (156, 1800, 12500, 100)


@pytest.mark.parametrize("cell", list(CELLS))
def test_every_step_of_the_four_cells(cell):
    schedule = Schedule(*cell)
    assert steps(schedule) == CELLS[cell]
    assert schedule.first_lesson.steps == schedule.second_lesson.steps == 156
    assert schedule.second_lesson.onset - schedule.first_lesson.onset == schedule.gap == cell[1]


@pytest.mark.parametrize("cell", list(CELLS))
def test_the_evaluations_of_the_four_cells(cell):
    evaluations = Schedule(*cell).evaluations
    assert type(evaluations) is tuple and len(evaluations) == 129
    assert list(evaluations) == sorted(set(evaluations))
    assert evaluations[:5] == (0, 100, 200, 300, 400) and evaluations[-3:] == (12300, 12400, 12500)
    assert [step for step in evaluations if step % 100] == OFF_THE_HUNDREDS[cell]


def test_an_exit_on_a_multiple_of_100_is_evaluated_once():
    schedule = Schedule(1500, 300, lesson_steps=100)
    assert (schedule.first_lesson.exit, schedule.second_lesson.exit, schedule.readout) == (
        1600,
        1900,
        3700,
    )
    assert schedule.evaluations == tuple(range(0, 12501, 100))


def test_lesson_membership():
    schedule = Schedule(1500, 300)
    assert [step in schedule.first_lesson for step in (1499, 1500, 1655, 1656)] == [
        False,
        True,
        True,
        False,
    ]
    assert [step in schedule.second_lesson for step in (1799, 1800, 1955, 1956)] == [
        False,
        True,
        True,
        False,
    ]
    assert np.int64(1500) in schedule.first_lesson
    assert schedule.first_lesson == Lesson(1500, 1656) and Lesson(1500, 1656).steps == 156


def test_long_lessons():
    assert steps(Schedule(1500, 3000, lesson_steps=624)) == (1500, 2124, 4500, 5124, 6924, 12500)


@pytest.mark.parametrize("gap", list(SWEEP))
def test_the_cells_of_a_later_sweep(gap):
    schedule = Schedule(1500, gap)
    assert (schedule.second_lesson.onset, schedule.second_lesson.exit, schedule.readout) == SWEEP[
        gap
    ]


def test_a_short_schedule():
    schedule = Schedule(20, 10, 4, readout_delay=10, end=60, evaluation_every=20)
    assert steps(schedule) == (20, 24, 30, 34, 44, 60)
    assert schedule.evaluations == (0, 20, 24, 34, 40, 44, 60)
    uneven = Schedule(20, 10, 4, readout_delay=10, end=65, evaluation_every=20)
    assert uneven.evaluations == (0, 20, 24, 34, 40, 44, 60, 65)


def test_the_last_three_settings_are_keyword_only():
    with pytest.raises(TypeError):
        Schedule(20, 10, 4, 10)


def test_settings_are_python_ints_that_rebuild_the_schedule():
    schedule = Schedule(np.int64(1500), np.int32(300), np.int16(156), readout_delay=np.int64(1800))
    settings = schedule.settings()
    assert settings == {
        "first_onset": 1500,
        "gap": 300,
        "lesson_steps": 156,
        "readout_delay": 1800,
        "end": 12500,
        "evaluation_every": 100,
    }
    assert list(settings) == [
        "first_onset",
        "gap",
        "lesson_steps",
        "readout_delay",
        "end",
        "evaluation_every",
    ]
    assert all(type(value) is int for value in settings.values())
    assert json.loads(json.dumps(settings)) == settings
    assert Schedule(**settings) == schedule == Schedule(1500, 300)
    assert hash(schedule) == hash(Schedule(1500, 300))
    assert Schedule(1500, 300) != Schedule(1500, 3000)


def test_a_schedule_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        Schedule(1500, 300).gap = 3000


@pytest.mark.parametrize(
    "cell, readout",
    [
        ((1500, 156), 3612),
        ((0, 156), 2112),
        ((10244, 300), 12500),
        ((7544, 3000), 12500),
        ((10388, 156), 12500),
    ],
)
def test_schedules_at_the_boundaries_are_accepted(cell, readout):
    assert Schedule(*cell).readout == readout


def test_a_gap_of_one_lesson_puts_the_lessons_back_to_back():
    schedule = Schedule(1500, 156)
    assert schedule.second_lesson == Lesson(1656, 1812)
    assert schedule.first_lesson.exit == schedule.second_lesson.onset


@pytest.mark.parametrize(
    "arguments, settings",
    [
        ((1500, 155), {}),
        ((1500, 623), {"lesson_steps": 624}),
        ((20, 3, 4), {"readout_delay": 10, "end": 60}),
    ],
)
def test_a_gap_shorter_than_a_lesson_is_refused(arguments, settings):
    with pytest.raises(ValueError, match="shorter than a lesson"):
        Schedule(*arguments, **settings)


@pytest.mark.parametrize(
    "arguments, settings",
    [
        ((10245, 300), {}),
        ((7545, 3000), {}),
        ((10389, 156), {}),
        ((20, 10, 4), {"readout_delay": 10, "end": 43}),
    ],
)
def test_a_readout_after_the_end_is_refused(arguments, settings):
    with pytest.raises(ValueError, match="after the end"):
        Schedule(*arguments, **settings)


@pytest.mark.parametrize(
    "arguments, settings",
    [
        ((-1, 300), {}),
        ((1500, 300), {"lesson_steps": 0}),
        ((1500, 300), {"readout_delay": -1}),
        ((1500, 300), {"evaluation_every": 0}),
    ],
)
def test_values_out_of_range_are_refused(arguments, settings):
    with pytest.raises(ValueError):
        Schedule(*arguments, **settings)


@pytest.mark.parametrize(
    "arguments, settings",
    [
        ((1500, 300.0), {}),
        ((True, 300), {}),
        ((1500, np.float64(300)), {}),
        ((1500, np.True_), {}),
        ((1500, "300"), {}),
        ((1500, None), {}),
        ((1500, 300), {"lesson_steps": False}),
        ((1500, 300), {"end": 12500.0}),
    ],
)
def test_values_that_are_not_integers_are_refused(arguments, settings):
    with pytest.raises(TypeError):
        Schedule(*arguments, **settings)
