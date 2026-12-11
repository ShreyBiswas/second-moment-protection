import dataclasses
import hashlib
import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from second_moment_protection.schedule import Schedule
from second_moment_protection.stream import Stream, build_stream
from second_moment_protection.task import FULL_VOCABULARY, Task
from tests.small import SHORT

ROOT = Path(__file__).resolve().parents[1]
V = 1024  # tokens per vocabulary in these tests: 2,049 rows
CELLS = [(1500, 300), (1500, 3000), (6000, 300), (6000, 3000)]


def loaded(module):
    """The modules a fresh interpreter holds after importing `module` from this folder."""
    code = f"import sys, {module}; print(' '.join(sys.modules))"
    shown = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return set(shown.stdout.split())


def in_lessons(schedule):
    """bool (end,): the steps whose batch belongs to a lesson."""
    return np.array(
        [
            step in schedule.first_lesson or step in schedule.second_lesson
            for step in range(schedule.end)
        ]
    )


def equal_batches(first, second):
    """bool (end,): the steps at which two streams hold the same batch."""
    tokens = (first.tokens == second.tokens).reshape(-1, 64, 3).all(axis=(1, 2))
    return tokens & (first.labels == second.labels).reshape(-1, 64).all(axis=1)


@pytest.fixture(scope="module")
def streams():
    return {cell: build_stream(Schedule(*cell), 0, V) for cell in CELLS}


def test_the_module_does_not_load_torch():
    assert "torch" not in loaded("second_moment_protection.stream")


def test_a_stream_holds_the_whole_schedule(streams):
    stream = streams[1500, 300]
    assert (
        isinstance(stream, Stream)
        and stream.task == Task(0, V)
        and stream.schedule == Schedule(1500, 300)
    )
    assert stream.tokens.shape == (800_000, 3) and stream.tokens.dtype == np.int64
    assert stream.labels.shape == (800_000,) and stream.labels.dtype == np.int64
    assert not stream.tokens.flags.writeable and not stream.labels.flags.writeable
    with pytest.raises(dataclasses.FrozenInstanceError):
        stream.tokens = None


def test_a_batch_is_a_writable_copy_of_its_64_rows(streams):
    stream = streams[1500, 300]
    tokens, labels = stream.batch(np.int64(7))
    assert tokens.shape == (64, 3) and tokens.dtype == np.int64 and tokens.flags.c_contiguous
    assert labels.shape == (64,) and labels.dtype == np.int64
    assert np.array_equal(tokens, stream.tokens[448:512]) and np.array_equal(
        labels, stream.labels[448:512]
    )
    tokens[:] = 0
    labels[:] = 0
    assert (
        np.array_equal(stream.batch(7)[0], stream.tokens[448:512]) and stream.tokens[448:512].any()
    )


@pytest.mark.parametrize(
    "step, error", [(-1, ValueError), (12_500, ValueError), (1.0, TypeError), (True, TypeError)]
)
def test_batch_refuses_a_step_outside_the_stream(streams, step, error):
    with pytest.raises(error):
        streams[1500, 300].batch(step)


@pytest.mark.parametrize("cell", CELLS)
def test_lessons_are_written_over_the_ordinary_examples(streams, cell):
    stream = streams[cell]
    task, schedule = stream.task, stream.schedule
    for which, lesson in ((1, schedule.first_lesson), (2, schedule.second_lesson)):
        examples = task.lesson(which, lesson.steps)
        rows = slice(64 * lesson.onset, 64 * lesson.exit)
        assert np.array_equal(stream.tokens[rows], examples.tokens) and np.array_equal(
            stream.labels[rows], examples.labels
        )
    ordinary = task.ordinary_examples(800_000)
    outside = np.repeat(~in_lessons(schedule), 64)
    assert np.array_equal(stream.tokens[outside], ordinary.tokens[outside])
    assert np.array_equal(stream.labels[outside], ordinary.labels[outside])


@pytest.mark.parametrize("a, b", list(itertools.combinations(CELLS, 2)))
def test_two_streams_of_one_seed_agree_outside_their_lessons(streams, a, b):
    first, second = streams[a], streams[b]
    outside = ~(in_lessons(first.schedule) | in_lessons(second.schedule))
    same = equal_batches(first, second)
    assert outside.sum() == (12_032 if a[0] == b[0] else 11_876)
    assert same[outside].all()
    assert np.flatnonzero(~same)[0] == {
        ((1500, 300), (1500, 3000)): 1800,
        ((6000, 300), (6000, 3000)): 6300,
    }.get((a, b), 1500)


def test_a_stream_with_long_lessons(streams):
    long, standard = build_stream(Schedule(1500, 3000, lesson_steps=624), 0, V), streams[1500, 3000]
    assert np.array_equal(long.tokens[64 * 1500 : 64 * 2124], long.task.lesson(1, 624).tokens)
    assert np.array_equal(long.tokens[64 * 4500 : 64 * 5124], long.task.lesson(2, 624).tokens)
    same = equal_batches(long, standard)
    assert same[~(in_lessons(long.schedule) | in_lessons(standard.schedule))].all()
    assert (
        same[1500:1656].all() and same[4500:4656].all()
    )  # a long lesson starts with the standard one
    assert not same[1656:2124].any() and not same[4656:5124].any()


def test_the_stream_of_seed_0():
    # computed in advance with numpy 2.5.2, for this exact draw
    stream = build_stream(Schedule(1500, 300), 0, V)
    digest = hashlib.sha256(stream.tokens.tobytes() + stream.labels.tobytes()).hexdigest()
    assert digest == "e2f5950cf527e7c54b4efdd35df6291d1148d3c9228dc4d272d37074277f628d"
    tokens, labels = stream.batch(0)
    assert tokens[:3].tolist() == [
        [452, 1525, 2048],
        [1207, 252, 2048],
        [1887, 830, 2048],
    ] and labels[:3].tolist() == [3, 1, 6]
    tokens, labels = stream.batch(1500)
    assert tokens[:3].tolist() == [
        [1723, 11, 2048],
        [1477, 250, 2048],
        [322, 1669, 2048],
    ] and labels[:3].tolist() == [0, 1, 2]


def test_a_short_stream():
    stream = build_stream(SHORT, np.int64(0), np.int64(256))
    task = stream.task
    assert task == Task(0, 256) and stream.tokens.shape == (3840, 3)
    assert np.array_equal(stream.tokens[1280:1536], task.lesson(1, 4).tokens)
    assert np.array_equal(stream.tokens[1920:2176], task.lesson(2, 4).tokens)
    outside = np.repeat(~in_lessons(SHORT), 64)
    assert np.array_equal(stream.tokens[outside], task.ordinary_examples(3840).tokens[outside])


def test_seen_before_at_seed_0(streams):
    # computed in advance with numpy 2.5.2
    # 2,042 of 2,049 rows are seen by step 100 at this vocabulary
    stream = streams[1500, 300]
    assert [int(stream.seen_before(step).sum()) for step in (0, 1, 10, 100, 1500)] == [
        0,
        126,
        948,
        2042,
        2049,
    ]
    assert (
        not stream.seen_before(0)[2048] and stream.seen_before(1)[2048]
    )  # the query row from step 1


def test_seen_before_is_every_token_of_the_batches_before_the_step(streams):
    stream = streams[1500, 300]
    for step in (0, 1, 10, 1800, 12_500):
        seen = stream.seen_before(step)
        assert seen.shape == (2049,) and seen.dtype == np.bool_
        assert np.array_equal(seen, np.isin(np.arange(2049), stream.tokens[: 64 * step]))
    assert stream.seen_before(5) is not stream.seen_before(5)


def test_a_mask_updated_from_each_trained_batch_equals_seen_before(streams):
    stream = streams[1500, 300]
    seen = np.zeros(2049, dtype=bool)
    for step in range(2000):
        seen[stream.batch(step)[0]] = True
    assert np.array_equal(seen, stream.seen_before(2000))


@pytest.mark.parametrize("step, error", [(-1, ValueError), (12_501, ValueError), (1.0, TypeError)])
def test_seen_before_refuses_a_step_outside_the_stream(streams, step, error):
    with pytest.raises(error):
        streams[1500, 300].seen_before(step)


def test_seen_before_at_full_size():
    # computed in advance with numpy 2.5.2
    # shares of vocabulary-1 ids seen by the second onset and by the end
    stream = build_stream(Schedule(1500, 300), 1, FULL_VOCABULARY)
    assert round(float(stream.seen_before(1800)[:FULL_VOCABULARY].mean()), 4) == 0.1819
    assert round(float(stream.seen_before(12_500)[:FULL_VOCABULARY].mean()), 4) == 0.7745


def test_build_stream_refuses_what_task_refuses():
    with pytest.raises(ValueError, match="multiple of 8 and at least 256"):
        build_stream(SHORT, 0, 100)
    with pytest.raises(ValueError):
        build_stream(SHORT, -1, 256)
    with pytest.raises(TypeError):
        build_stream((20, 10), 0, 256)
