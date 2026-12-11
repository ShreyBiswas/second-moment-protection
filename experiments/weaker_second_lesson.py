"""Does the cap still let the second lesson hold when the second lesson is weaker?

Each continuation starts from the complete state of a run just before its second lesson and
trains on the same stream up to the readout. The first lesson starts at step 1,500 and the
second 300 or 3,000 steps later. In every condition the loss of each of the second lesson's
batches is multiplied by a loss scale of 0.3, 0.1 or 0.03, which makes the lesson weaker; the
loss is recorded unscaled. The untouched condition changes nothing else. The cap also lowers the
second moment of every taught row above the ordinary rows' median to that median, once, before
the first update. The two beta2 conditions also lower Adam's beta2 for the second lesson's
batches and put it back once the lesson's last batch has trained. Each saved run records in its
changes what was done to it.

The readout is the first-lesson preference 1,800 steps after the second lesson ends, on pairs of
taught tokens that neither lesson showed. Near 1, the model has gone back to the first lesson.
Near 0, the second lesson held. Each condition is also read as its difference from the untouched
condition of the same seed, gap and loss scale.

Full size, 144 continuations, on a GPU:
    python experiments/weaker_second_lesson.py
A quick run on a CPU, 24 continuations:
    python experiments/weaker_second_lesson.py --vocabulary 4096 --seeds 0
"""

import functools
from collections.abc import Sequence

from second_moment_protection.arguments import check_arguments, from_command_line
from second_moment_protection.changes import beta2_during, cap_second_moment, scale_loss_during
from second_moment_protection.model import resolve_device
from second_moment_protection.results import load_run, run_once
from second_moment_protection.schedule import Schedule
from second_moment_protection.statistics import (
    held_in_seeds,
    holdout_accuracy_at,
    over_seeds,
    paired_difference,
    preference_at,
)
from second_moment_protection.stream import Stream, build_stream
from second_moment_protection.task import FULL_VOCABULARY
from second_moment_protection.training import (
    Change,
    adam,
    continue_training,
    state_before_second_lesson,
    state_saved,
)

NAME = "weaker_second_lesson"  # results are saved under results/weaker_second_lesson/
SEEDS = (0, 1, 2, 3, 4, 5)  # six; (0, 1, 2) would run half as many continuations
FIRST_ONSET = 1500
GAPS = (300, 3000)  # the second onset minus the first
SCHEDULES = tuple(Schedule(FIRST_ONSET, gap) for gap in GAPS)
LOSS_SCALES = (0.3, 0.1, 0.03)  # the second lesson's loss is multiplied by one of these
OPTIMISER = adam()  # the optimiser of the run each continuation starts from
CONDITIONS = ("untouched", "cap", "beta2 0.99", "beta2 0.9")


def changes_by_condition(stream: Stream, loss_scale: float) -> dict[str, list[Change]]:
    """The changes of each condition at one loss scale, for the taught rows and the second lesson
    of `stream`. The weaker lesson comes first in every list."""
    taught, second = stream.task.taught_rows, stream.schedule.second_lesson
    return {
        "untouched": [scale_loss_during(second, loss_scale)],
        "cap": [scale_loss_during(second, loss_scale), cap_second_moment(taught)],
        "beta2 0.99": [scale_loss_during(second, loss_scale), beta2_during(second, 0.99)],
        "beta2 0.9": [scale_loss_during(second, loss_scale), beta2_during(second, 0.9)],
    }


def main(
    vocabulary: int = FULL_VOCABULARY,
    seeds: Sequence[int] = SEEDS,
    schedules: Sequence[Schedule] = SCHEDULES,
    loss_scales: Sequence[float] = LOSS_SCALES,
) -> None:
    check_arguments(vocabulary, seeds, SEEDS)
    # a loss scale is part of a result's key, in which an int and a float of the same value are
    # two different keys
    if not loss_scales or len(set(loss_scales)) != len(loss_scales):
        raise ValueError(f"loss scales must be one or more distinct values, got {loss_scales}")
    if not all(isinstance(scale, float) and 0 < scale < 1 for scale in loss_scales):
        raise ValueError(f"each loss scale must be a float above 0 and below 1, got {loss_scales}")

    for seed in seeds:
        for schedule in schedules:
            stream = build_stream(schedule, seed=seed, vocabulary=vocabulary)
            # start() makes or loads the state just before the second lesson when it is first
            # called, by the first continuation not yet saved, and returns that same state after
            start = functools.cache(lambda: state_before_second_lesson(stream, OPTIMISER))
            for scale in loss_scales:
                changes = changes_by_condition(stream, scale)
                for condition in CONDITIONS:
                    # the first continuation trained for this seed and gap makes the state when
                    # none is saved, and its line says that its minutes include it
                    making = None
                    if not start.cache_info().currsize and not state_saved(stream, OPTIMISER):
                        making = f"making the state at step {schedule.second_lesson.onset:,}"
                    # trained, on a GPU when torch can see one, and saved, unless a continuation
                    # is already saved under this key; a saved one made with another schedule or
                    # optimiser is refused
                    run_once(
                        NAME,
                        lambda: continue_training(
                            start(), stream, until=schedule.readout, changes=changes[condition]
                        ),
                        schedule=schedule,
                        optimiser=OPTIMISER,
                        includes=making,
                        **result_key(vocabulary, seed, schedule, scale, condition),
                    )

    print_headline(vocabulary, seeds, schedules, loss_scales)


def print_headline(
    vocabulary: int,
    seeds: Sequence[int],
    schedules: Sequence[Schedule],
    loss_scales: Sequence[float],
) -> None:
    # Every continuation is loaded, and its schedule and optimiser confirmed, before anything is
    # printed.
    loaded = {
        (schedule, scale, condition): [
            load_run(
                NAME,
                schedule=schedule,
                optimiser=OPTIMISER,
                **result_key(vocabulary, seed, schedule, scale, condition),
            )
            for seed in seeds
        ]
        for schedule in schedules
        for scale in loss_scales
        for condition in CONDITIONS
    }
    print(
        f"First-lesson preference at vocabulary {vocabulary:,}, seeds"
        f" {', '.join(str(seed) for seed in seeds)}: the mean over seeds [lowest, highest]."
    )
    print(
        "1: the model gives the first lesson's answer; 0: the second lesson's. Less untouched:"
        " the readout minus that of the untouched condition at the same loss scale, seed by seed."
        " Holdout: the accuracy on ordinary examples, chance 0.125."
    )
    print(
        f"{'gap':>5}  {'loss scale':>10}  {'condition':10}  {'holdout after second lesson':27}"
        f"  {'after second lesson':20}  {'at the readout':20}  {'less untouched':23}"
        f"  {'decisive':>8}  second lesson held"
    )
    for schedule in schedules:
        for scale in loss_scales:
            for condition in CONDITIONS:
                runs = loaded[schedule, scale, condition]
                holdout = over_seeds(
                    [holdout_accuracy_at(run, schedule.second_lesson.exit) for run in runs]
                )
                after_second = over_seeds(
                    [preference_at(run, schedule.second_lesson.exit).value for run in runs]
                )
                readouts = [preference_at(run, schedule.readout) for run in runs]
                readout = over_seeds([preference.value for preference in readouts])
                difference = paired_difference(runs, loaded[schedule, scale, "untouched"])
                decisive = over_seeds([preference.decisive_share for preference in readouts])
                outcome = held_in_seeds([preference.value for preference in readouts])
                print(
                    f"{schedule.gap:5d}  {scale:10}  {condition:10}  {holdout.spread():27}"
                    f"  {after_second.spread():20}  {readout.spread():20}"
                    f"  {difference.spread('+.3f'):23}  {decisive.mean:8.3f}  {outcome}"
                )


def result_key(
    vocabulary: int, seed: int, schedule: Schedule, loss_scale: float, condition: str
) -> dict:
    """The values a result of this script is found by."""
    return dict(
        vocabulary=vocabulary,
        seed=seed,
        gap=schedule.gap,
        loss_scale=loss_scale,
        condition=condition,
    )


if __name__ == "__main__":
    vocabulary, seeds = from_command_line(__doc__, SEEDS)
    print(f"continuations not yet saved are trained on {resolve_device().type}", flush=True)
    main(vocabulary, seeds)
