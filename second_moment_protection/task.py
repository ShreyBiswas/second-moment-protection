"""The task: the token layout, the seeds, the taught tokens and the examples a model is trained on.

There are two vocabularies of the same size V. Vocabulary 1 is the ids [0, V), vocabulary 2 is
[V, 2V), and the query is 2V, the last of the 2V + 1 rows of the embedding table. Each vocabulary is
cut into 8 blocks of V / 8 ids, one block per class. An example is three tokens, one from each
vocabulary in either order and then the query, and its label is the class the example rewards.

In an ordinary example both tokens belong to the label's class, so either one alone gives the
answer. In each vocabulary 16 tokens of every class are taught: the two lessons are made of them,
and they occur in ordinary examples too.

In a lesson the two tokens are taught tokens of two different classes. The first lesson rewards
the class of the vocabulary-1 token and the second lesson the class of the vocabulary-2 token. The
probe set holds pairs of taught tokens that neither standard lesson, of LESSON_STEPS batches,
shows together, so the class a model names for a probe tells which of the two lessons it follows.

Every random number of the task comes from `generator`, which turns a seed and a purpose into an
independent stream of draws.
"""

import hashlib
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .schedule import LESSON_STEPS, _integer

Seed = int | tuple[int, ...]

CLASSES = 8
TAUGHT_PER_CLASS = 16  # taught tokens of each class in each vocabulary: 2 x 8 x 16 = 256 in all
BATCH_SIZE = 64
SEQUENCE_LENGTH = 3  # [token, token, query]
HOLDOUT_SIZE = 2_048
PROBE_PAIRS_PER_CLASS_PAIR = 20  # 56 ordered pairs of classes x 20 = 1,120 probe pairs
FULL_VOCABULARY = 524_288  # tokens per vocabulary at full size


def _seed_part(part) -> int:
    """One integer of a seed as a Python int. Anything but an integer in [0, 2**32) is refused
    with a ValueError; a bool is refused although Python counts it as an integer."""
    if isinstance(part, bool | np.bool_) or not isinstance(part, int | np.integer):
        raise ValueError(f"a seed is made of integers in [0, 2**32), not {part!r}")
    if not 0 <= part < 2**32:
        raise ValueError(f"a seed is made of integers in [0, 2**32), not {part}")
    return int(part)


def generator(seed: Seed, purpose: str) -> np.random.Generator:
    """The random numbers of one purpose under one seed. A seed is an integer in [0, 2**32) or a
    non-empty tuple of them; the integer `s` and the tuple `(s,)` give the same draws. The number
    of parts is part of the entropy, so `2` and `(2, 0)` differ. The purpose becomes the spawn key:
    the first 8 bytes of its SHA-256, read big-endian."""
    parts = seed if isinstance(seed, tuple) else (seed,)
    if not parts:
        raise ValueError("a seed tuple must hold at least one integer")
    for part in parts:
        _seed_part(part)
    word = int.from_bytes(hashlib.sha256(purpose.encode("utf-8")).digest()[:8], "big")
    return np.random.default_rng(
        np.random.SeedSequence((len(parts), *map(int, parts)), spawn_key=(word,))
    )


def seed_value(seed) -> int:
    """A run's seed as a Python int: one integer in [0, 2**32). A tuple is refused."""
    if isinstance(seed, tuple):
        raise ValueError(f"a run's seed is one integer, not the tuple {seed!r}")
    return _seed_part(seed)


def _vocabulary(vocabulary) -> int:
    """The tokens per vocabulary as a Python int: a multiple of 8, at least 256."""
    vocabulary = _integer(vocabulary, "vocabulary")
    if vocabulary % CLASSES != 0 or vocabulary < 256:
        raise ValueError(f"vocabulary must be a multiple of 8 and at least 256, got {vocabulary}")
    return vocabulary


def row_count(vocabulary) -> int:
    """Rows of the embedding table: both vocabularies and the query."""
    return 2 * _vocabulary(vocabulary) + 1


def query_row(vocabulary) -> int:
    """The id of the query, the last row of the embedding table."""
    return 2 * _vocabulary(vocabulary)


def _read_only(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


@dataclass(frozen=True, eq=False)
class Examples:
    """Examples in the layout of every batch, lesson, holdout set and stream.

    `tokens` is int64 (n, 3): a token of each vocabulary, in either order, and then the query.
    `labels` is int64 (n,): the class the example rewards, 0 to 7.
    """

    tokens: np.ndarray
    labels: np.ndarray

    def __len__(self) -> int:
        return len(self.labels)


def _examples(vocabulary_1, vocabulary_2, vocabulary_1_first, labels, query: int) -> Examples:
    """Rows [vocabulary-1 token, vocabulary-2 token, query] where `vocabulary_1_first` is true and
    [vocabulary-2 token, vocabulary-1 token, query] where it is false, as read-only Examples."""
    tokens = np.empty((len(labels), SEQUENCE_LENGTH), dtype=np.int64)
    tokens[:, 0] = np.where(vocabulary_1_first, vocabulary_1, vocabulary_2)
    tokens[:, 1] = np.where(vocabulary_1_first, vocabulary_2, vocabulary_1)
    tokens[:, 2] = query
    return Examples(_read_only(tokens), _read_only(np.array(labels, dtype=np.int64)))


@dataclass(frozen=True, eq=False)
class ProbeSet:
    """Pairs of taught tokens that neither standard lesson shows together, each in both orders.

    `tokens` is int64 (2240, 3): rows 2i and 2i + 1 are pair i, with its vocabulary-1 token first
    and then second, and the query last. `first_lesson_class` is int64 (2240,), the class of each
    row's vocabulary-1 token: the answer the first lesson teaches. `second_lesson_class` is the
    class of its vocabulary-2 token, the answer the second lesson teaches. The two are never equal.
    """

    tokens: np.ndarray
    first_lesson_class: np.ndarray
    second_lesson_class: np.ndarray


@dataclass(frozen=True)
class Task:
    """The task of one seed at one vocabulary size. Two tasks are equal when their seed and
    vocabulary are; everything else is computed from those two."""

    seed: int
    vocabulary: int

    def __post_init__(self):
        object.__setattr__(self, "seed", seed_value(self.seed))
        object.__setattr__(self, "vocabulary", _vocabulary(self.vocabulary))

    @property
    def rows(self) -> int:
        return row_count(self.vocabulary)

    @property
    def query(self) -> int:
        return query_row(self.vocabulary)

    @cached_property
    def taught(self) -> np.ndarray:
        """int64 (2, 8, 16): [vocabulary - 1, class, k], increasing in k. The 16 tokens of a class
        are drawn without replacement from the whole of its block."""
        rng = generator(self.seed, "taught tokens")
        per_class = self.vocabulary // CLASSES
        taught = np.empty((2, CLASSES, TAUGHT_PER_CLASS), dtype=np.int64)
        for side in (0, 1):  # vocabulary 1, then vocabulary 2
            for c in range(CLASSES):
                drawn = rng.choice(per_class, size=TAUGHT_PER_CLASS, replace=False)
                taught[side, c] = side * self.vocabulary + c * per_class + np.sort(drawn)
        return _read_only(taught)

    @cached_property
    def taught_rows(self) -> np.ndarray:
        """int64 (256,), increasing: the rows of the taught tokens, which both lessons train."""
        return _read_only(self.taught.ravel())

    def token_class(self, tokens) -> np.ndarray:
        """The class of each token id, as int64 of the same shape. The query has no class."""
        tokens = np.asarray(tokens)
        if not np.issubdtype(tokens.dtype, np.integer):
            raise TypeError(f"token ids must be integers, not {tokens.dtype}")
        if ((tokens < 0) | (tokens >= 2 * self.vocabulary)).any():
            raise ValueError(
                f"token ids must be in [0, {2 * self.vocabulary}); the query has no class"
            )
        classes = (tokens.astype(np.int64) % self.vocabulary) // (self.vocabulary // CLASSES)
        return _read_only(np.array(classes, dtype=np.int64, order="C"))

    def _ordinary(self, count: int, purpose: str) -> Examples:
        """`count` ordinary examples from one draw, row by row, so row i never depends on the
        count: the label, a token of its class from each vocabulary, and their order."""
        per_class = self.vocabulary // CLASSES
        d = generator(self.seed, purpose).integers(
            0, np.array([CLASSES, per_class, per_class, 2]), size=(count, 4)
        )
        label = d[:, 0]
        vocabulary_1 = label * per_class + d[:, 1]
        vocabulary_2 = self.vocabulary + label * per_class + d[:, 2]
        return _examples(vocabulary_1, vocabulary_2, d[:, 3] == 1, label, self.query)

    def ordinary_examples(self, count: int) -> Examples:
        """The first `count` ordinary examples of this seed; a longer draw begins with them."""
        count = _integer(count, "count")
        if count < 0:
            raise ValueError(f"count must be at least 0, not {count}")
        return self._ordinary(count, "ordinary examples")

    def holdout(self) -> Examples:
        """HOLDOUT_SIZE ordinary examples from a draw of their own."""
        return self._ordinary(HOLDOUT_SIZE, "holdout")

    def lesson(self, which: int, batches: int) -> Examples:
        """`batches` batches of lesson 1 or lesson 2, 64 rows each.

        Every row pairs a taught token of each vocabulary, of two different classes. Lesson 1
        rewards the class of the vocabulary-1 token and lesson 2 that of the vocabulary-2 token;
        both draw on the same 256 taught tokens. The labels cycle 0, 1, ..., 7, so every batch
        holds each class 8 times and each rewarded token once in every second batch. The opposing
        class is uniform over the other 7, and the opposing tokens of a class are taken in turn.
        A lesson is the first rows of every longer lesson of the same `which`.
        """
        which = _integer(which, "which")
        batches = _integer(batches, "batches")
        if which not in (1, 2):
            raise ValueError(f"which must be 1 or 2, not {which}")
        if batches < 1:
            raise ValueError(f"batches must be at least 1, not {batches}")
        rewarded, opposing = (0, 1) if which == 1 else (1, 0)  # lesson 1 rewards vocabulary 1
        rng = generator(self.seed, "first lesson" if which == 1 else "second lesson")
        # the draws of fixed size come first, so that every lesson is a prefix of a longer one
        rewarded_order = np.stack([rng.permutation(TAUGHT_PER_CLASS) for _ in range(CLASSES)])
        opposing_order = np.stack([rng.permutation(TAUGHT_PER_CLASS) for _ in range(CLASSES)])
        n = BATCH_SIZE * batches
        d = rng.integers(0, np.array([CLASSES - 1, 2]), size=(n, 2))  # every per-row draw at once
        label = np.tile(np.arange(CLASSES), n // CLASSES)
        other = (label + 1 + d[:, 0]) % CLASSES  # the opposing class, uniform over the other 7
        k_r = np.arange(n) // CLASSES  # earlier rows with the same label
        k_o = np.empty(n, dtype=np.int64)  # earlier rows with the same opposing class
        for c in range(CLASSES):
            rows = np.flatnonzero(other == c)
            k_o[rows] = np.arange(len(rows))
        rewarded_token = self.taught[rewarded, label, rewarded_order[label, k_r % TAUGHT_PER_CLASS]]
        opposing_token = self.taught[opposing, other, opposing_order[other, k_o % TAUGHT_PER_CLASS]]
        if which == 1:
            vocabulary_1, vocabulary_2 = rewarded_token, opposing_token
        else:
            vocabulary_1, vocabulary_2 = opposing_token, rewarded_token
        return _examples(vocabulary_1, vocabulary_2, d[:, 1] == 1, label, self.query)

    def _taught_index(self, vocabulary_1, vocabulary_2) -> tuple[np.ndarray, np.ndarray]:
        """Where each taught vocabulary-1 token and each taught vocabulary-2 token stands among
        the 128 taught tokens of its vocabulary, taken class by class: token k of class c stands
        at 16 c + k. A vocabulary's taught tokens increase in that order, which is what lets
        `searchsorted` find them, so the index of a token that is not taught means nothing."""
        taught_1, taught_2 = self.taught[0].ravel(), self.taught[1].ravel()
        return np.searchsorted(taught_1, vocabulary_1), np.searchsorted(taught_2, vocabulary_2)

    def _pairs_shown(self, which: int, batches: int) -> np.ndarray:
        """bool (128, 128): [i, j] is True when lesson `which` of `batches` batches shows the i-th
        vocabulary-1 taught token with the j-th vocabulary-2 taught token, both by
        `_taught_index`. Refuses what `lesson` refuses."""
        pairs = self.lesson(which, batches).tokens[:, :2]
        # vocabulary-1 ids are below every vocabulary-2 id, whichever comes first in a row
        vocabulary_1, vocabulary_2 = pairs.min(axis=1), pairs.max(axis=1)
        taught = CLASSES * TAUGHT_PER_CLASS  # taught tokens in each vocabulary
        shown = np.zeros((taught, taught), dtype=bool)
        shown[self._taught_index(vocabulary_1, vocabulary_2)] = True
        return shown

    def probe_pairs_shown(self, which: int, batches: int) -> np.ndarray:
        """bool (1120,): True for each pair of the probe set, in the probe set's order, that lesson
        `which` of `batches` batches shows, in either token order. All False for a lesson of
        LESSON_STEPS batches or fewer, whose pairs the probe set avoids. Refuses what `lesson`
        refuses."""
        shown = self._pairs_shown(which, batches)
        pairs = self.probe_set.tokens[0::2, :2]  # pair i, its vocabulary-1 token first
        return shown[self._taught_index(pairs[:, 0], pairs[:, 1])]

    @cached_property
    def probe_set(self) -> ProbeSet:
        """20 pairs of taught tokens for each of the 56 ordered pairs of classes, none of them shown
        together in either standard lesson of LESSON_STEPS batches. The probe set is the same
        whatever lesson length a schedule uses. A ValueError is raised if some ordered pair of
        classes keeps fewer than 20 pairs that neither lesson shows."""
        used = self._pairs_shown(1, LESSON_STEPS) | self._pairs_shown(2, LESSON_STEPS)
        rng = generator(self.seed, "probe set")
        chosen_1, chosen_2 = [], []
        for c1 in range(CLASSES):  # class of the vocabulary-1 token
            for c2 in range(CLASSES):  # class of the vocabulary-2 token
                if c1 == c2:
                    continue
                rows = slice(TAUGHT_PER_CLASS * c1, TAUGHT_PER_CLASS * (c1 + 1))
                columns = slice(TAUGHT_PER_CLASS * c2, TAUGHT_PER_CLASS * (c2 + 1))
                free = np.flatnonzero(~used[rows, columns].ravel())
                if len(free) < PROBE_PAIRS_PER_CLASS_PAIR:
                    raise ValueError(
                        f"classes {c1} and {c2} have fewer than {PROBE_PAIRS_PER_CLASS_PAIR} "
                        "unused pairs"
                    )
                pick = np.sort(rng.choice(free, size=PROBE_PAIRS_PER_CLASS_PAIR, replace=False))
                # a free pair's number is 16 times the vocabulary-1 token's place in its class
                # plus the vocabulary-2 token's place in its own
                chosen_1.append(self.taught[0, c1, pick // TAUGHT_PER_CLASS])
                chosen_2.append(self.taught[1, c2, pick % TAUGHT_PER_CLASS])
        vocabulary_1, vocabulary_2 = np.concatenate(chosen_1), np.concatenate(chosen_2)
        query = np.full_like(vocabulary_1, self.query)
        in_order = np.stack([vocabulary_1, vocabulary_2, query], axis=1)
        swapped = np.stack([vocabulary_2, vocabulary_1, query], axis=1)
        # pair i becomes rows 2i (vocabulary-1 token first) and 2i + 1 (vocabulary-2 token first)
        tokens = np.stack([in_order, swapped], axis=1).reshape(-1, SEQUENCE_LENGTH)
        return ProbeSet(
            tokens=_read_only(tokens),
            first_lesson_class=_read_only(np.repeat(self.token_class(vocabulary_1), 2)),
            second_lesson_class=_read_only(np.repeat(self.token_class(vocabulary_2), 2)),
        )
