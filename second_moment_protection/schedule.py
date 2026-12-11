"""Every step number of a run: the two lessons, the readout and the evaluations.

A step is the number of updates done. Batch k of a stream is trained by the update from step k
to step k + 1. A lesson occupies the batches from its onset up to, not including, its exit, so
its exit is its onset plus the lesson length. The gap is the second onset minus the first. An
evaluation at step s is made when exactly s updates are done.
"""

import operator
from dataclasses import KW_ONLY, dataclass, fields

LESSON_STEPS = 156  # batches in a lesson: 156 batches of 64 are 9,984 examples
READOUT_DELAY = 1_800  # updates from the second lesson's exit to the readout
END = 12_500  # updates in a full stream
EVALUATION_EVERY = 100


def _integer(value, name: str) -> int:
    """`value` as a Python int. A bool, a float or anything else that is not an integer is refused
    with a TypeError that names the argument; numpy integers are accepted."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not {value!r}")
    try:
        return operator.index(value)
    except TypeError as error:
        raise TypeError(f"{name} must be an integer, not {value!r}") from error


@dataclass(frozen=True)
class Lesson:
    """The batches of one lesson: those trained by the updates from `onset` up to `exit`."""

    onset: int
    exit: int

    @property
    def steps(self) -> int:
        return self.exit - self.onset

    def __contains__(self, step) -> bool:
        return bool(self.onset <= step < self.exit)


@dataclass(frozen=True)
class Schedule:
    """Where the two lessons fall in a stream, when the readout is made and when the model is
    evaluated. Every field is stored as a Python int; everything else is computed from them."""

    first_onset: int
    gap: int
    lesson_steps: int = LESSON_STEPS
    _: KW_ONLY
    readout_delay: int = READOUT_DELAY
    end: int = END
    evaluation_every: int = EVALUATION_EVERY

    def __post_init__(self):
        for field in fields(self):
            object.__setattr__(self, field.name, _integer(getattr(self, field.name), field.name))
        for name, least in (
            ("first_onset", 0),
            ("lesson_steps", 1),
            ("readout_delay", 0),
            ("evaluation_every", 1),
        ):
            if getattr(self, name) < least:
                raise ValueError(f"{name} must be at least {least}, not {getattr(self, name)}")
        if self.gap < self.lesson_steps:
            raise ValueError(
                f"gap {self.gap} is shorter than a lesson of {self.lesson_steps} steps"
            )
        if self.readout > self.end:
            raise ValueError(f"readout {self.readout} is after the end {self.end}")

    @property
    def first_lesson(self) -> Lesson:
        return Lesson(self.first_onset, self.first_onset + self.lesson_steps)

    @property
    def second_lesson(self) -> Lesson:
        onset = self.first_onset + self.gap
        return Lesson(onset, onset + self.lesson_steps)

    @property
    def readout(self) -> int:
        """The step at which the outcome is read: the readout delay after the second exit."""
        return self.second_lesson.exit + self.readout_delay

    @property
    def evaluations(self) -> tuple[int, ...]:
        """The evaluated steps, increasing: every multiple of the evaluation interval up to the end,
        both exits, the readout and the end."""
        every = set(range(0, self.end + 1, self.evaluation_every))
        marks = {self.first_lesson.exit, self.second_lesson.exit, self.readout, self.end}
        return tuple(sorted(every | marks))

    def settings(self) -> dict[str, int]:
        """The six fields by name, in declaration order: `Schedule(**s.settings()) == s`."""
        return {field.name: getattr(self, field.name) for field in fields(self)}
