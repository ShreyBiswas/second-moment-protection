"""Settings, a check and a loader shared by the tests, and a run made without training for the
tests of what reads runs."""

import dataclasses
import importlib.util
from pathlib import Path

import numpy as np
import torch

from second_moment_protection.model import Classifier
from second_moment_protection.moments import SUMMARY_COLUMNS
from second_moment_protection.schedule import Schedule
from second_moment_protection.training import MARKS, Run, adam

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"

VOCABULARY = 256
SHORT = Schedule(20, 10, 4, readout_delay=10, end=60, evaluation_every=20)
# first lesson 20 to 24, second lesson 30 to 34, readout 44, evaluations (0, 20, 24, 34, 40, 44, 60)
TINY = Schedule(2, 2, 2, readout_delay=2, end=8, evaluation_every=8)
# first lesson 2 to 4, second lesson 4 to 6, readout 8, evaluations (0, 4, 6, 8)
TWO_GAPS = (SHORT, dataclasses.replace(SHORT, gap=20))
# one first lesson, two gaps: second lessons at 30 and at 40, readouts at 44 and at 54

RUN_VALUES = (
    "seed",
    "vocabulary",
    "schedule",
    "optimiser",
    "steps",
    "diverged_at",
    "parameter_names",
    "changes",
)
RUN_ARRAYS = (
    "loss",
    "second_moment",
    "evaluation_steps",
    "answers",
    "holdout_accuracy",
    "first_lesson_class",
    "second_lesson_class",
    "writes",
    "taught_second_moment",
    "parameter_second_moment",
)
# the model's 38 parameter tensors, in named_parameters() order; a model built on the meta device
# draws nothing
with torch.device("meta"):
    PARAMETER_NAMES = tuple(name for name, _ in Classifier(0, VOCABULARY).named_parameters())


def assert_same_run(x, y):
    """Two runs hold the same records: equal values, and arrays equal in dtype, shape and bits."""
    for name in RUN_VALUES:
        assert getattr(x, name) == getattr(y, name), name
    for name in RUN_ARRAYS:
        a, b = getattr(x, name), getattr(y, name)
        assert a.dtype == b.dtype and a.shape == b.shape, name
        assert np.array_equal(a, b, equal_nan=True), name


def experiment(name: str):
    """The script `experiments/<name>.py`, loaded from its file as a new module at every call, so
    that a test may patch its names without touching another test's copy. FileNotFoundError when
    there is no such file."""
    spec = importlib.util.spec_from_file_location(name, EXPERIMENTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic_run(
    schedule,
    first_lesson_answers=None,
    *,
    seed=0,
    vocabulary=VOCABULARY,
    optimiser=None,
    steps=None,
    diverged_at=None,
    second_moment=None,
    writes=None,
    taught_second_moment=None,
    changes=(),
    parameter_second_moment=None,
) -> Run:
    """A Run made without training, for the tests of what reads runs.

    Every probe row's first-lesson class is 0 and its second-lesson class 1. At each evaluation
    the first k of the 2,240 answers are 0 and the rest 1, with k = first_lesson_answers.get(step,
    1120), so the preference there is k / 2240 with a decisive share of 1.0. The run ends at
    `steps`, by default `diverged_at` when that is given and else the schedule's end. Its
    evaluations are the schedule's up to there, less `diverged_at`. The loss is 0 and the holdout
    accuracy 1 everywhere. The second moment, the writes, the taught values and the parameters'
    mean second moments are NaN unless given; a given array must have a run's shape, else
    ValueError. The parameters are the model's, PARAMETER_NAMES."""
    if steps is None:
        steps = schedule.end if diverged_at is None else diverged_at
    first_lesson_answers = {} if first_lesson_answers is None else first_lesson_answers
    evaluation_steps = [
        step for step in schedule.evaluations if step <= steps and step != diverged_at
    ]
    answers = np.ones((len(evaluation_steps), 2240), dtype=np.int8)  # 2,240 probe rows
    for row, step in enumerate(evaluation_steps):
        answers[row, : first_lesson_answers.get(step, 1120)] = 0

    def given(array, shape):
        if array is None:
            return np.full(shape, np.nan)
        array = np.array(array, dtype=np.float64)
        if array.shape != shape:
            raise ValueError(f"an array of shape {shape} was expected, not {array.shape}")
        return array

    return Run(
        seed=seed,
        vocabulary=vocabulary,
        schedule=schedule.settings(),
        optimiser=(adam() if optimiser is None else optimiser).settings(),
        steps=steps,
        diverged_at=diverged_at,
        loss=np.zeros(steps),
        second_moment=given(second_moment, (steps + 1, len(SUMMARY_COLUMNS))),
        evaluation_steps=np.array(evaluation_steps, dtype=np.int64),
        answers=answers,
        holdout_accuracy=np.ones(len(evaluation_steps)),
        first_lesson_class=np.zeros(2240, dtype=np.int64),
        second_lesson_class=np.ones(2240, dtype=np.int64),
        writes=given(writes, (2, 256)),
        taught_second_moment=given(taught_second_moment, (len(MARKS), 256)),
        parameter_second_moment=given(parameter_second_moment, (len(MARKS), len(PARAMETER_NAMES))),
        parameter_names=PARAMETER_NAMES,
        changes=tuple(changes),
    )
