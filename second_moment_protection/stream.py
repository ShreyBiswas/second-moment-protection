"""The stream: every example a run trains on, in the order of its updates.

A stream is the ordinary examples of a seed, with the first lesson written over the batches from
its onset to its exit and the second lesson over its own. The ordinary examples under a lesson are
not trained in that stream, and nothing is moved elsewhere, so two streams of one seed hold the same
ordinary example at every step outside their lessons, whatever their schedules.

Batch k is rows [64 k, 64 k + 64) of the stream and is trained by the update from step k to step
k + 1. This is the only module that turns a step into rows of the stream.
"""

from dataclasses import dataclass

import numpy as np

from .schedule import Schedule, _integer
from .task import BATCH_SIZE, Task


@dataclass(frozen=True, eq=False)
class Stream:
    """The examples of one run, built whole in memory.

    `tokens` is int64 (64 * schedule.end, 3) and `labels` is int64 (64 * schedule.end,), both
    read-only. Training takes every batch through `batch`.
    """

    task: Task
    schedule: Schedule
    tokens: np.ndarray
    labels: np.ndarray

    def batch(self, step: int) -> tuple[np.ndarray, np.ndarray]:
        """The batch trained by the update from `step` to `step + 1`: tokens int64 (64, 3) and
        labels int64 (64,), as writable copies, so that torch can take them without a warning."""
        step = _integer(step, "step")
        if not 0 <= step < self.schedule.end:
            raise ValueError(f"step must be in [0, {self.schedule.end}), not {step}")
        start = BATCH_SIZE * step
        rows = slice(start, start + BATCH_SIZE)
        return self.tokens[rows].copy(), self.labels[rows].copy()

    def seen_before(self, step: int) -> np.ndarray:
        """What has been seen after `step` updates: a new bool array (task.rows,), True for every
        token id in batches 0 to step - 1. The query row is seen from step 1."""
        step = _integer(step, "step")
        if not 0 <= step <= self.schedule.end:
            raise ValueError(f"step must be in [0, {self.schedule.end}], not {step}")
        seen = np.zeros(self.task.rows, dtype=bool)
        seen[self.tokens[: BATCH_SIZE * step]] = True
        return seen


def build_stream(schedule: Schedule, seed: int, vocabulary: int) -> Stream:
    """The stream of `schedule` for the task of `seed` at `vocabulary` tokens per vocabulary: the
    task's first 64 * schedule.end ordinary examples, with lesson 1 written over the rows of the
    first lesson's batches and lesson 2 over those of the second."""
    if not isinstance(schedule, Schedule):
        raise TypeError(f"schedule must be a Schedule, not {type(schedule).__name__}")
    task = Task(seed, vocabulary)
    ordinary = task.ordinary_examples(BATCH_SIZE * schedule.end)
    tokens, labels = ordinary.tokens.copy(), ordinary.labels.copy()
    for which, lesson in ((1, schedule.first_lesson), (2, schedule.second_lesson)):
        examples = task.lesson(which, lesson.steps)
        rows = slice(BATCH_SIZE * lesson.onset, BATCH_SIZE * lesson.exit)
        tokens[rows] = examples.tokens
        labels[rows] = examples.labels
    tokens.setflags(write=False)
    labels.setflags(write=False)
    return Stream(task, schedule, tokens, labels)
