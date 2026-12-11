"""Does removing the taught rows' excess second moment let the second lesson hold?

Each continuation starts from the complete state of a run just before its second lesson and
trains on the same stream up to the readout. The first lesson starts at step 1,500 and the
second 300 or 3,000 steps later. The untouched continuation changes nothing. The cap lowers the
second moment of every taught row above the ordinary rows' median to that median, and the zero
sets it to 0, once, before the first update. The two beta2 conditions lower Adam's beta2 for the
second lesson's batches and put it back once the lesson's last batch has trained. The three
resets zero Adam's moments on every parameter before the first update: both moments with the
step counters kept, the second moment with the counters kept, and the second moment with the
counters restarted. Each saved run records in its changes what was done to it. The zero and the
two resets of the second moment alone keep the first moment, so at the next update a row with no
gradient in that batch moves by about Adam's learning rate times its bias-corrected first moment
over epsilon, 1e5 times that moment, which can throw a taught row far from where either lesson
put it.

The cap and the zero act on the taught rows of the embedding only. The first lesson can also
raise the second moment of the network's other parameters. A run records the mean second moment
of every parameter tensor at the onsets and exits of both lessons, which shows how much;
excess_and_decay.py prints what the first lesson left there by the second onset.

The readout is the first-lesson preference 1,800 steps after the second lesson ends, on pairs of
taught tokens that neither lesson showed. Near 1, the model has gone back to the first lesson.
Near 0, the second lesson held. Each condition is also read as its difference from the untouched
continuation of the same seed and gap.

Full size, 96 continuations, on a GPU:
    python experiments/remove_the_excess.py
A quick run on a CPU, 16 continuations:
    python experiments/remove_the_excess.py --vocabulary 4096 --seeds 0
"""

import functools
from collections.abc import Sequence

import numpy as np

from second_moment_protection.arguments import check_arguments, from_command_line
from second_moment_protection.changes import (
    beta2_during,
    cap_second_moment,
    reset_optimiser,
    zero_second_moment,
)
from second_moment_protection.model import resolve_device
from second_moment_protection.results import load_run, run_once, saved_run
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

NAME = "remove_the_excess"  # results are saved under results/remove_the_excess/
SEEDS = (0, 1, 2, 3, 4, 5)
FIRST_ONSET = 1500
GAPS = (300, 3000)  # the second onset minus the first
SCHEDULES = tuple(Schedule(FIRST_ONSET, gap) for gap in GAPS)
OPTIMISER = adam()  # the optimiser of the run each continuation starts from
CONDITIONS = (
    "untouched",
    "cap",
    "zero",
    "beta2 0.99",
    "beta2 0.9",
    "reset both, counters kept",
    "reset v, counters kept",
    "reset v, counters restarted",
)


def changes_by_condition(stream: Stream) -> dict[str, list[Change]]:
    """The changes of each condition, for the taught rows and the second lesson of `stream`."""
    taught, second = stream.task.taught_rows, stream.schedule.second_lesson
    return {
        "untouched": [],
        "cap": [cap_second_moment(taught)],
        "zero": [zero_second_moment(taught)],
        "beta2 0.99": [beta2_during(second, 0.99)],
        "beta2 0.9": [beta2_during(second, 0.9)],
        "reset both, counters kept": [reset_optimiser("both", counters="keep")],
        "reset v, counters kept": [reset_optimiser("v", counters="keep")],
        "reset v, counters restarted": [reset_optimiser("v", counters="restart")],
    }


def main(
    vocabulary: int = FULL_VOCABULARY,
    seeds: Sequence[int] = SEEDS,
    schedules: Sequence[Schedule] = SCHEDULES,
    conditions: Sequence[str] = CONDITIONS,
) -> None:
    check_arguments(vocabulary, seeds, SEEDS)
    if len(set(conditions)) != len(conditions) or not set(conditions) <= set(CONDITIONS):
        raise ValueError(f"conditions must be distinct values from {CONDITIONS}")
    if "untouched" not in conditions:
        raise ValueError("the conditions must include the untouched one")

    for seed in seeds:
        for schedule in schedules:
            stream = build_stream(schedule, seed=seed, vocabulary=vocabulary)
            # start() makes or loads the state just before the second lesson when it is first
            # called, by the first continuation not yet saved, and returns that same state after
            start = functools.cache(lambda: state_before_second_lesson(stream, OPTIMISER))
            changes = changes_by_condition(stream)
            for condition in conditions:
                # the first continuation trained for this seed and gap makes the state when none
                # is saved, and its line says that its minutes include it
                making = None
                if not start.cache_info().currsize and not state_saved(stream, OPTIMISER):
                    making = f"making the state at step {schedule.second_lesson.onset:,}"
                # trained, on a GPU when torch can see one, and saved, unless a continuation is
                # already saved under this key; a saved one made with another schedule or
                # optimiser is refused
                run_once(
                    NAME,
                    lambda: continue_training(
                        start(), stream, until=schedule.readout, changes=changes[condition]
                    ),
                    schedule=schedule,
                    optimiser=OPTIMISER,
                    includes=making,
                    **result_key(vocabulary, seed, schedule, condition),
                )

    compare_with_gap_decides(vocabulary, seeds, schedules)
    print_headline(vocabulary, seeds, schedules, conditions)


def compare_with_gap_decides(
    vocabulary: int, seeds: Sequence[int], schedules: Sequence[Schedule]
) -> None:
    """Prints whether each untouched continuation's per-step loss equals that of gap_decides.py's
    run of the same seed and schedule, where that run is saved. The two are equal when the
    continuation reproduces the uninterrupted run, on the same kind of machine and torch build."""
    for seed in seeds:
        for schedule in schedules:
            where = f"untouched continuation, seed {seed}, gap {schedule.gap}"
            other = saved_run(
                "gap_decides",
                schedule=schedule,
                optimiser=OPTIMISER,
                vocabulary=vocabulary,
                seed=seed,
                first_onset=schedule.first_onset,
                gap=schedule.gap,
            )
            if other is None:
                print(f"{where}: no saved run of gap_decides.py to compare with")
                continue
            key = result_key(vocabulary, seed, schedule, "untouched")
            loss = load_run(NAME, schedule=schedule, optimiser=OPTIMISER, **key).loss
            common = min(len(loss), len(other.loss))
            differ = np.flatnonzero(loss[:common] != other.loss[:common])
            if differ.size > 0:
                print(
                    f"{where}: the per-step loss differs from gap_decides.py's at step {differ[0]}"
                )
            elif len(loss) > len(other.loss):
                print(f"{where}: gap_decides.py's run ended earlier, at step {len(other.loss)}")
            else:
                print(f"{where}: the per-step loss equals gap_decides.py's at all {common:,} steps")


def print_headline(
    vocabulary: int,
    seeds: Sequence[int],
    schedules: Sequence[Schedule],
    conditions: Sequence[str],
) -> None:
    # Every continuation is loaded, and its schedule and optimiser confirmed, before anything is
    # printed.
    loaded = {
        (schedule, condition): [
            load_run(
                NAME,
                schedule=schedule,
                optimiser=OPTIMISER,
                **result_key(vocabulary, seed, schedule, condition),
            )
            for seed in seeds
        ]
        for schedule in schedules
        for condition in conditions
    }
    print(
        f"First-lesson preference at vocabulary {vocabulary:,}, seeds"
        f" {', '.join(str(seed) for seed in seeds)}: the mean over seeds [lowest, highest]."
    )
    print(
        "1: the model gives the first lesson's answer; 0: the second lesson's. Less untouched:"
        " the readout minus the untouched continuation's, seed by seed. Holdout: the accuracy on"
        " ordinary examples, chance 0.125."
    )
    print(
        f"{'gap':>5}  {'condition':28}  {'holdout after second lesson':27}"
        f"  {'after second lesson':20}  {'at the readout':20}  {'less untouched':23}"
        f"  {'decisive':>8}  second lesson held"
    )
    for schedule in schedules:
        for condition in conditions:
            runs = loaded[schedule, condition]
            holdout = over_seeds(
                [holdout_accuracy_at(run, schedule.second_lesson.exit) for run in runs]
            )
            after_second = over_seeds(
                [preference_at(run, schedule.second_lesson.exit).value for run in runs]
            )
            readouts = [preference_at(run, schedule.readout) for run in runs]
            readout = over_seeds([preference.value for preference in readouts])
            difference = paired_difference(runs, loaded[schedule, "untouched"])
            decisive = over_seeds([preference.decisive_share for preference in readouts])
            outcome = held_in_seeds([preference.value for preference in readouts])
            print(
                f"{schedule.gap:5d}  {condition:28}  {holdout.spread():27}"
                f"  {after_second.spread():20}  {readout.spread():20}"
                f"  {difference.spread('+.3f'):23}  {decisive.mean:8.3f}  {outcome}"
            )


def result_key(vocabulary: int, seed: int, schedule: Schedule, condition: str) -> dict:
    """The values a result of this script is found by."""
    return dict(vocabulary=vocabulary, seed=seed, gap=schedule.gap, condition=condition)


if __name__ == "__main__":
    vocabulary, seeds = from_command_line(__doc__, SEEDS)
    print(f"continuations not yet saved are trained on {resolve_device().type}", flush=True)
    main(vocabulary, seeds)
