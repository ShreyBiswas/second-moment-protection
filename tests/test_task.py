import dataclasses
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from second_moment_protection.schedule import LESSON_STEPS
from second_moment_protection.task import (
    BATCH_SIZE,
    CLASSES,
    FULL_VOCABULARY,
    HOLDOUT_SIZE,
    PROBE_PAIRS_PER_CLASS_PAIR,
    SEQUENCE_LENGTH,
    TAUGHT_PER_CLASS,
    Examples,
    ProbeSet,
    Task,
    generator,
    query_row,
    row_count,
    seed_value,
)

ROOT = Path(__file__).resolve().parents[1]
V = 1024  # tokens per vocabulary in these tests: 128 per class, 2,049 rows

# spawn word of each purpose: the first 8 bytes of sha256(purpose), big-endian
PURPOSE_WORDS = {
    "taught tokens": 4576900517356834785,
    "ordinary examples": 18334605001934572245,
    "first lesson": 7324002889172402507,
    "second lesson": 338806906222021385,
    "probe set": 8816470696615729176,
    "holdout": 15094291943839136626,
}
FULL_CLASSES = {
    0: 0,
    65_535: 0,
    65_536: 1,
    131_071: 1,
    131_072: 2,
    524_287: 7,
    524_288: 0,
    589_823: 0,
    589_824: 1,
    1_048_575: 7,
}
SMALL_CLASSES = {0: 0, 127: 0, 128: 1, 1023: 7, 1024: 0, 1151: 0, 1152: 1, 2047: 7}


def first_draws(seed, purpose="x"):
    return generator(seed, purpose).random(4)


def split(tokens, vocabulary):
    """The vocabulary-1 token and the vocabulary-2 token of each row, whichever comes first."""
    first_is_1 = tokens[:, 0] < vocabulary
    return np.where(first_is_1, tokens[:, 0], tokens[:, 1]), np.where(
        first_is_1, tokens[:, 1], tokens[:, 0]
    )


def loaded(module):
    """The modules a fresh interpreter holds after importing `module` from this folder."""
    code = f"import sys, {module}; print(' '.join(sys.modules))"
    shown = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return set(shown.stdout.split())


def check_layout(examples, task, count):
    """Shapes, dtypes, read-only arrays, the query last, and one token from each vocabulary."""
    tokens, labels = examples.tokens, examples.labels
    assert isinstance(examples, Examples) and len(examples) == count
    assert tokens.shape == (count, 3) and tokens.dtype == np.int64 and tokens.flags.c_contiguous
    assert labels.shape == (count,) and labels.dtype == np.int64
    assert not tokens.flags.writeable and not labels.flags.writeable
    assert (tokens[:, 2] == task.query).all()
    vocabulary_1, vocabulary_2 = split(tokens, task.vocabulary)
    assert (vocabulary_1 < task.vocabulary).all()
    assert ((vocabulary_2 >= task.vocabulary) & (vocabulary_2 < task.query)).all()


@pytest.fixture(scope="module")
def ordinary():
    return Task(0, V).ordinary_examples(800_000)


def test_the_module_does_not_load_torch():
    assert "torch" not in loaded("second_moment_protection.task")


def test_the_constants():
    assert (CLASSES, TAUGHT_PER_CLASS, BATCH_SIZE, SEQUENCE_LENGTH) == (8, 16, 64, 3)
    assert (HOLDOUT_SIZE, PROBE_PAIRS_PER_CLASS_PAIR, FULL_VOCABULARY) == (2048, 20, 524_288)


def test_an_int_seed_and_a_one_part_tuple_give_the_same_draws():
    assert np.array_equal(first_draws(0), first_draws((0,)))
    assert np.array_equal(first_draws(np.int64(3)), first_draws(3))
    generator(2**32 - 1, "x")


def test_different_seeds_or_purposes_give_different_draws():
    assert not np.array_equal(first_draws(2), first_draws((2, 0)))
    assert not np.array_equal(first_draws((1, 2)), first_draws((1, 2, 0)))
    assert not np.array_equal(first_draws(0, "a"), first_draws(0, "b"))


@pytest.mark.parametrize(
    "seed", [(), True, np.True_, (1, True), 1.5, -1, 2**32, (0, 2**32), [1, 2], None]
)
def test_bad_seeds_are_refused(seed):
    with pytest.raises(ValueError):
        generator(seed, "x")


@pytest.mark.parametrize("purpose", list(PURPOSE_WORDS))
def test_a_purpose_becomes_a_spawn_word(purpose):
    sequence = generator(7, purpose).bit_generator.seed_seq
    assert tuple(sequence.entropy) == (1, 7) and sequence.spawn_key == (PURPOSE_WORDS[purpose],)


def test_seed_value():
    assert seed_value(0) == 0 and seed_value(2**32 - 1) == 2**32 - 1
    assert type(seed_value(np.int64(5))) is int and seed_value(np.int64(5)) == 5


@pytest.mark.parametrize("seed", [(0,), (), True, np.True_, 1.5, -1, 2**32, [1], None, "0"])
def test_seed_value_refuses_anything_but_one_integer(seed):
    with pytest.raises(ValueError):
        seed_value(seed)


def test_rows_and_the_query_row():
    assert (row_count(V), query_row(V)) == (2049, 2048)
    assert (row_count(FULL_VOCABULARY), query_row(FULL_VOCABULARY)) == (1_048_577, 1_048_576)
    assert type(row_count(np.int64(256))) is int and row_count(np.int64(256)) == 513
    assert (Task(0, V).rows, Task(0, V).query) == (2049, 2048)


@pytest.mark.parametrize("build", [lambda vocabulary: Task(0, vocabulary), row_count, query_row])
@pytest.mark.parametrize("vocabulary", [100, 248, 1020, 0, -8])
def test_a_vocabulary_must_be_a_multiple_of_8_and_at_least_256(build, vocabulary):
    with pytest.raises(ValueError, match=f"multiple of 8 and at least 256, got {vocabulary}"):
        build(vocabulary)


@pytest.mark.parametrize("vocabulary", [True, 1024.0, np.float64(1024), "1024", None])
def test_a_vocabulary_that_is_not_an_integer_is_refused(vocabulary):
    with pytest.raises(TypeError):
        Task(0, vocabulary)


@pytest.mark.parametrize("seed", [True, -1, 2**32, (0, 1), (0,), 1.0, None])
def test_a_task_refuses_a_bad_seed(seed):
    with pytest.raises(ValueError):
        Task(seed, V)


def test_a_task_is_known_by_its_seed_and_vocabulary():
    task = Task(np.int64(0), np.int64(V))
    assert type(task.seed) is int and type(task.vocabulary) is int
    assert task.taught is task.taught
    assert task == Task(0, V) and hash(task) == hash(Task(0, V))
    assert task != Task(1, V) and task != Task(0, 2048)
    with pytest.raises(dataclasses.FrozenInstanceError):
        task.seed = 1


@pytest.mark.parametrize(
    "vocabulary, classes", [(FULL_VOCABULARY, FULL_CLASSES), (V, SMALL_CLASSES)]
)
def test_the_class_of_a_token(vocabulary, classes):
    found = Task(0, vocabulary).token_class(list(classes))
    assert found.dtype == np.int64 and found.tolist() == list(classes.values())


def test_token_class_keeps_the_shape():
    found = Task(0, V).token_class(np.array([[0, 1152], [2047, 128]], dtype=np.int32))
    assert found.dtype == np.int64 and found.tolist() == [[0, 1], [7, 1]]


@pytest.mark.parametrize("vocabulary", [V, FULL_VOCABULARY])
def test_token_class_refuses_the_query_and_ids_outside_the_table(vocabulary):
    task = Task(0, vocabulary)
    for token in (task.query, -1, task.query + 1):
        with pytest.raises(ValueError):
            task.token_class([token])


@pytest.mark.parametrize("tokens", [np.array([0.0, 1.0]), np.array([True, False])])
def test_token_class_refuses_arrays_that_are_not_integers(tokens):
    with pytest.raises(TypeError):
        Task(0, V).token_class(tokens)


@pytest.mark.parametrize("vocabulary", [256, V, 8192, FULL_VOCABULARY])
def test_the_taught_tokens(vocabulary):
    task = Task(0, vocabulary)
    taught, rows = task.taught, task.taught_rows
    assert taught.shape == (2, 8, 16) and taught.dtype == np.int64 and not taught.flags.writeable
    assert (taught[0] < vocabulary).all() and (
        (taught[1] >= vocabulary) & (taught[1] < 2 * vocabulary)
    ).all()
    assert (task.token_class(taught) == np.arange(8)[None, :, None]).all()
    assert (np.diff(taught, axis=2) > 0).all()
    assert rows.shape == (256,) and rows.dtype == np.int64 and not rows.flags.writeable
    assert np.array_equal(rows, np.unique(taught)) and np.array_equal(rows, taught.ravel())
    assert not np.array_equal(taught, Task(1, vocabulary).taught)


@pytest.mark.parametrize("vocabulary", [256, V])
def test_taught_tokens_come_from_the_whole_of_each_class_block(vocabulary):
    block = vocabulary // 8
    position = Task(0, vocabulary).taught % vocabulary % block
    assert (position >= block // 2).any() and position.max() < block


def test_the_taught_tokens_of_seed_0():
    # computed in advance with numpy 2.5.2, for this exact draw
    assert Task(0, V).taught[0, 0].tolist() == [
        0,
        11,
        18,
        23,
        28,
        29,
        32,
        49,
        50,
        63,
        69,
        74,
        86,
        110,
        111,
        112,
    ]
    assert Task(0, V).taught_rows[-4:].tolist() == [2029, 2034, 2039, 2047]
    assert Task(0, FULL_VOCABULARY).taught_rows[:4].tolist() == [511, 5922, 10265, 12481]


def test_ordinary_examples(ordinary):
    task = Task(0, V)
    check_layout(ordinary, task, 800_000)
    vocabulary_1, vocabulary_2 = split(ordinary.tokens, V)
    assert (task.token_class(vocabulary_1) == ordinary.labels).all()
    assert (task.token_class(vocabulary_2) == ordinary.labels).all()
    assert abs((ordinary.tokens[:, 0] < V).mean() - 0.5) < 0.005
    assert np.abs(np.bincount(ordinary.labels, minlength=8) / 800_000 - 1 / 8).max() < 0.002
    assert (
        np.unique(ordinary.tokens[:, :2]).size == 2 * V
    )  # every id of both vocabularies, taught ones included


def test_ordinary_examples_are_prefix_stable(ordinary):
    short = Task(0, V).ordinary_examples(1000)
    assert np.array_equal(short.tokens, ordinary.tokens[:1000])
    assert np.array_equal(short.labels, ordinary.labels[:1000])


def test_the_ordinary_examples_of_seed_0(ordinary):
    # computed in advance with numpy 2.5.2; they do not depend on the taught tokens
    assert ordinary.tokens[:3].tolist() == [[452, 1525, 2048], [1207, 252, 2048], [1887, 830, 2048]]
    assert ordinary.labels[:3].tolist() == [3, 1, 6]


def test_the_count_of_ordinary_examples():
    task = Task(0, V)
    empty = task.ordinary_examples(0)
    assert empty.tokens.shape == (0, 3) and empty.labels.shape == (0,)
    assert len(task.ordinary_examples(np.int64(5))) == 5
    with pytest.raises(ValueError):
        task.ordinary_examples(-1)
    for count in (1.5, True, "5"):
        with pytest.raises(TypeError):
            task.ordinary_examples(count)


def test_the_holdout(ordinary):
    task = Task(0, V)
    holdout = task.holdout()
    check_layout(holdout, task, 2048)
    vocabulary_1, vocabulary_2 = split(holdout.tokens, V)
    assert (task.token_class(vocabulary_1) == holdout.labels).all()
    assert (task.token_class(vocabulary_2) == holdout.labels).all()
    assert np.array_equal(holdout.tokens, task.holdout().tokens)
    assert not np.array_equal(holdout.tokens, ordinary.tokens[:2048])
    # computed in advance with numpy 2.5.2, for this exact draw
    assert holdout.tokens[:2].tolist() == [[1524, 476, 2048], [160, 1183, 2048]]
    assert holdout.labels[:2].tolist() == [3, 1]


# [vocabulary-1 index, vocabulary-2 index]: True where both taught tokens are of one class
SAME_CLASS = np.kron(np.eye(8, dtype=bool), np.ones((16, 16), dtype=bool))
OFF_DIAGONAL = ~np.eye(8, dtype=bool)


def pairs_of(tokens, vocabulary):
    """The set of (vocabulary-1 token, vocabulary-2 token) pairs in the rows."""
    return set(zip(*(column.tolist() for column in split(tokens, vocabulary))))


def used_pairs(task, which, batches=LESSON_STEPS):
    """bool (128, 128): the pairs a lesson holds, by index into taught[0] and into taught[1]."""
    vocabulary_1, vocabulary_2 = split(task.lesson(which, batches).tokens, task.vocabulary)
    used = np.zeros((128, 128), dtype=bool)
    used[
        np.searchsorted(task.taught[0].ravel(), vocabulary_1),
        np.searchsorted(task.taught[1].ravel(), vocabulary_2),
    ] = True
    return used


def unused_per_class_pair(task):
    """int (56,): for each ordered pair of classes, the pairs in neither standard lesson."""
    neither = ~(used_pairs(task, 1) | used_pairs(task, 2)) & ~SAME_CLASS
    return neither.reshape(8, 16, 8, 16).sum(axis=(1, 3))[OFF_DIAGONAL]


@pytest.fixture(scope="module")
def lessons():
    return {
        (vocabulary, which): Task(0, vocabulary).lesson(which, LESSON_STEPS)
        for vocabulary in (V, FULL_VOCABULARY)
        for which in (1, 2)
    }


@pytest.fixture(scope="module")
def probe_set():
    return Task(0, V).probe_set


@pytest.mark.parametrize("vocabulary", [V, FULL_VOCABULARY])
@pytest.mark.parametrize("which", [1, 2])
def test_a_standard_lesson_rewards_one_vocabulary_on_the_taught_tokens(lessons, vocabulary, which):
    task, lesson = Task(0, vocabulary), lessons[vocabulary, which]
    check_layout(lesson, task, 9984)
    vocabulary_1, vocabulary_2 = split(lesson.tokens, vocabulary)
    rewarded, opposing = (
        (vocabulary_1, vocabulary_2) if which == 1 else (vocabulary_2, vocabulary_1)
    )
    assert (task.token_class(rewarded) == lesson.labels).all()
    assert (task.token_class(opposing) != lesson.labels).all()
    assert np.array_equal(np.unique(lesson.tokens[:, :2]), task.taught_rows)
    assert 0.45 < (lesson.tokens[:, 0] < vocabulary).mean() < 0.55


@pytest.mark.parametrize("which", [1, 2])
def test_a_standard_lesson_is_balanced_over_classes_and_rewarded_tokens(lessons, which):
    task, lesson = Task(0, V), lessons[V, which]
    assert lesson.labels[:16].tolist() == list(range(8)) * 2
    batches_of_labels = lesson.labels.reshape(156, 64)
    assert all((np.bincount(batch, minlength=8) == 8).all() for batch in batches_of_labels)
    vocabulary_1, vocabulary_2 = split(lesson.tokens, V)
    rewarded, opposing = (
        (vocabulary_1, vocabulary_2) if which == 1 else (vocabulary_2, vocabulary_1)
    )
    batches = rewarded.reshape(156, 64)
    assert all(len(np.unique(batch)) == 64 for batch in batches)
    for token in task.taught[which - 1].ravel():
        holding = np.flatnonzero((batches == token).any(axis=1))
        assert (
            len(holding) == 78 and len(set((holding % 2).tolist())) == 1
        )  # once in every second batch
    for tokens_of_class in task.taught[2 - which]:
        counts = np.array([(opposing == token).sum() for token in tokens_of_class])
        assert counts.max() - counts.min() <= 1  # opposing tokens taken in turn within their class
    pairs = np.bincount(lesson.labels * 8 + task.token_class(opposing), minlength=64).reshape(8, 8)
    # 9,984 rows over 56 ordered class pairs: about 178 each
    assert (
        (np.diag(pairs) == 0).all()
        and pairs[OFF_DIAGONAL].min() > 120
        and pairs[OFF_DIAGONAL].max() < 240
    )


@pytest.mark.parametrize("which", [1, 2])
def test_lessons_are_prefix_stable(which):
    task = Task(0, V)
    standard, short, long = (task.lesson(which, batches) for batches in (LESSON_STEPS, 4, 624))
    assert len(short) == 256 and len(long) == 39_936
    assert np.array_equal(short.tokens, standard.tokens[:256]) and np.array_equal(
        short.labels, standard.labels[:256]
    )
    assert np.array_equal(long.tokens[:9984], standard.tokens) and np.array_equal(
        long.labels[:9984], standard.labels
    )


def test_short_lessons():
    task = Task(0, V)
    one = task.lesson(1, 1)
    assert (
        len(one) == 64 and len(np.unique(split(one.tokens, V)[0])) == 64
    )  # 64 of the 128 rewarded tokens
    rewarded = split(task.lesson(1, 3).tokens, V)[0]
    counts = np.bincount(np.searchsorted(task.taught_rows, rewarded), minlength=128)
    assert counts.min() == 1 and counts.max() == 2


@pytest.mark.parametrize("which", [1, 2])
def test_a_lesson_has_the_same_structure_at_every_vocabulary(lessons, which):
    small, full = lessons[V, which], lessons[FULL_VOCABULARY, which]
    assert np.array_equal(small.labels, full.labels)
    small_index = np.searchsorted(Task(0, V).taught_rows, small.tokens[:, :2])
    full_index = np.searchsorted(Task(0, FULL_VOCABULARY).taught_rows, full.tokens[:, :2])
    assert np.array_equal(small_index, full_index)


def test_the_first_lesson_of_seed_0(lessons):
    # computed in advance with numpy 2.5.2, for this exact draw
    lesson = lessons[V, 1]
    assert lesson.tokens[:3].tolist() == [[1723, 11, 2048], [1477, 250, 2048], [322, 1669, 2048]]
    assert lesson.labels[:3].tolist() == [0, 1, 2]


def test_pairs_of_taught_tokens_in_the_standard_lessons_of_seed_0():
    # computed in advance with numpy 2.5.2
    # 896 distinct pairs per lesson would mean opposing classes in lockstep
    task = Task(0, V)
    first, second = used_pairs(task, 1), used_pairs(task, 2)
    assert not (first & SAME_CLASS).any() and not (second & SAME_CLASS).any()
    assert (first.sum(), second.sum(), (first & second).sum(), (first | second).sum()) == (
        7221,
        7176,
        3579,
        10818,
    )
    unused = unused_per_class_pair(task)
    assert (unused.sum(), unused.min()) == (3518, 48)


@pytest.mark.parametrize(
    "which, batches, error",
    [
        (0, 156, ValueError),
        (3, 156, ValueError),
        (True, 156, TypeError),
        (1.0, 156, TypeError),
        (1, 0, ValueError),
        (1, -1, ValueError),
        (1, 1.5, TypeError),
        (1, True, TypeError),
    ],
)
def test_lesson_refusals(which, batches, error):
    with pytest.raises(error):
        Task(0, V).lesson(which, batches)


def test_a_lesson_accepts_numpy_integers():
    task = Task(0, V)
    assert np.array_equal(task.lesson(np.int64(2), np.int64(4)).tokens, task.lesson(2, 4).tokens)


def test_the_probe_set_layout(probe_set):
    task = Task(0, V)
    tokens = probe_set.tokens
    assert isinstance(probe_set, ProbeSet) and task.probe_set is task.probe_set
    assert tokens.shape == (2240, 3) and tokens.dtype == np.int64 and not tokens.flags.writeable
    for classes in (probe_set.first_lesson_class, probe_set.second_lesson_class):
        assert (
            classes.shape == (2240,) and classes.dtype == np.int64 and not classes.flags.writeable
        )
    assert (tokens[:, 2] == task.query).all()
    assert np.isin(tokens[:, :2], task.taught_rows).all()
    # rows 2i and 2i + 1 are pair i, with the vocabulary-1 token first and then second
    assert (tokens[0::2, 0] < V).all() and (tokens[0::2, 1] >= V).all()
    assert np.array_equal(tokens[1::2, :2], tokens[0::2][:, [1, 0]])
    assert len(pairs_of(tokens, V)) == 1120


def test_the_probe_classes_are_the_answers_of_the_two_lessons(probe_set):
    task = Task(0, V)
    vocabulary_1, vocabulary_2 = split(probe_set.tokens, V)
    assert np.array_equal(probe_set.first_lesson_class, task.token_class(vocabulary_1))
    assert np.array_equal(probe_set.second_lesson_class, task.token_class(vocabulary_2))
    counts = np.bincount(
        probe_set.first_lesson_class * 8 + probe_set.second_lesson_class, minlength=64
    ).reshape(8, 8)
    assert np.array_equal(
        counts, 40 * OFF_DIAGONAL
    )  # 20 pairs per ordered class pair, in both orders


def test_no_probe_pair_is_in_either_standard_lesson(probe_set):
    task, probes = Task(0, V), pairs_of(probe_set.tokens, V)
    for which in (1, 2):
        assert not probes & pairs_of(task.lesson(which, LESSON_STEPS).tokens, V)


@pytest.mark.parametrize("which, contained", [(1, 968), (2, 961)])
def test_a_long_lesson_holds_most_probe_pairs(probe_set, which, contained):
    # computed in advance with numpy 2.5.2
    # a 624-batch lesson repeats each rewarded token 234 more times
    found = len(pairs_of(probe_set.tokens, V) & pairs_of(Task(0, V).lesson(which, 624).tokens, V))
    assert 0.8 < found / 1120 < 0.95 and found == contained


def test_the_probe_set_of_seed_0(probe_set):
    # computed in advance with numpy 2.5.2, for this exact draw
    assert probe_set.tokens[:2].tolist() == [[0, 1172, 2048], [1172, 0, 2048]]
    assert probe_set.first_lesson_class[:2].tolist() == [0, 0]
    assert probe_set.second_lesson_class[:2].tolist() == [1, 1]


def test_the_probe_set_has_the_same_structure_at_every_vocabulary(probe_set):
    full = Task(0, FULL_VOCABULARY)
    full_index = np.searchsorted(full.taught_rows, full.probe_set.tokens[:, :2])
    assert np.array_equal(
        full_index, np.searchsorted(Task(0, V).taught_rows, probe_set.tokens[:, :2])
    )
    assert np.array_equal(full.probe_set.first_lesson_class, probe_set.first_lesson_class)


@pytest.mark.parametrize("seed", range(6))
def test_every_ordered_class_pair_keeps_enough_unused_pairs(seed):
    task = Task(seed, 256)
    assert unused_per_class_pair(task).min() >= PROBE_PAIRS_PER_CLASS_PAIR
    assert len(task.probe_set.tokens) == 2240


def test_the_probe_set_refuses_when_too_few_pairs_are_unused(monkeypatch):
    monkeypatch.setattr("second_moment_protection.task.LESSON_STEPS", 2000)
    with pytest.raises(ValueError, match="fewer than 20 unused pairs"):
        Task(0, 256).probe_set


@pytest.mark.parametrize("which", [1, 2])
def test_the_pairs_a_lesson_shows(which):
    task = Task(0, V)
    for batches in (1, 4, LESSON_STEPS, 624):
        shown = task._pairs_shown(which, batches)
        assert shown.shape == (128, 128) and shown.dtype == np.bool_
        assert np.array_equal(shown, used_pairs(task, which, batches))
    assert not (task._pairs_shown(which, LESSON_STEPS) & SAME_CLASS).any()  # two classes in a pair


def test_a_standard_lesson_shows_no_probe_pair():
    task = Task(0, V)
    for which in (1, 2):
        for batches in (1, 4, LESSON_STEPS):
            shown = task.probe_pairs_shown(which, batches)
            assert shown.shape == (1120,) and shown.dtype == np.bool_ and not shown.any()


@pytest.mark.parametrize(
    ("seed", "first", "second", "either"),
    [(0, 968, 961, 1092), (1, 995, 988, 1105), (2, 993, 946, 1102)],
)
@pytest.mark.parametrize("vocabulary", [V, FULL_VOCABULARY])
def test_the_probe_pairs_long_lessons_show(seed, first, second, either, vocabulary):
    # computed in advance with numpy 2.5.2: the probe pairs that a lesson of 624 batches shows,
    # the same at every vocabulary, since a lesson picks taught tokens by their rank
    task = Task(seed, vocabulary)
    shown_1, shown_2 = task.probe_pairs_shown(1, 624), task.probe_pairs_shown(2, 624)
    assert (shown_1.sum(), shown_2.sum(), (shown_1 | shown_2).sum()) == (first, second, either)


def test_the_probe_pairs_shown_are_those_found_in_the_lesson():
    task = Task(0, V)
    pairs = task.probe_set.tokens[0::2, :2]  # pair i, its vocabulary-1 token first
    for which, batches in ((1, 157), (2, 157), (1, 160), (2, 312)):
        in_lesson = pairs_of(task.lesson(which, batches).tokens, V)
        expected = np.array([(int(a), int(b)) in in_lesson for a, b in pairs])
        assert np.array_equal(task.probe_pairs_shown(which, batches), expected)
    # computed in advance with numpy 2.5.2: one batch more than a standard lesson shows 2 and 7
    assert (task.probe_pairs_shown(1, 157).sum(), task.probe_pairs_shown(2, 157).sum()) == (2, 7)


@pytest.mark.parametrize(
    "which, batches, error",
    [
        (0, 156, ValueError),
        (3, 156, ValueError),
        (True, 156, TypeError),
        (1, 0, ValueError),
        (1, 1.5, TypeError),
    ],
)
def test_probe_pairs_shown_refuses_what_a_lesson_refuses(which, batches, error):
    with pytest.raises(error):
        Task(0, V).probe_pairs_shown(which, batches)
