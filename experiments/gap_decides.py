"""Does the gap between two opposing lessons decide which one holds?

Each run trains a new model on its own stream, from the first step to the end. An ordinary
example pairs a token from each vocabulary, and either token gives the answer. A lesson shows
conflicting pairs of the 256 taught tokens. The first lesson rewards the class of the
vocabulary-1 token. The second lesson starts GAP steps after the first one did and rewards the
class of the vocabulary-2 token, on the same taught tokens. The question is asked with an early
and with a late first lesson.

The readout is the first-lesson preference 1,800 steps after the second lesson ends, on pairs of
taught tokens that neither lesson showed. Near 1, the model has gone back to the first lesson.
Near 0, the second lesson held.

Full size, 24 runs, on a GPU:
    python experiments/gap_decides.py
A quick run on a CPU, 4 runs:
    python experiments/gap_decides.py --vocabulary 4096 --seeds 0
"""

from collections.abc import Sequence

from second_moment_protection.arguments import check_arguments, from_command_line
from second_moment_protection.model import new_model, resolve_device
from second_moment_protection.results import load_run, run_once
from second_moment_protection.schedule import Schedule
from second_moment_protection.statistics import held_in_seeds, over_seeds, preference_at
from second_moment_protection.stream import build_stream
from second_moment_protection.task import FULL_VOCABULARY
from second_moment_protection.training import adam, train

NAME = "gap_decides"  # results are saved under results/gap_decides/
SEEDS = (0, 1, 2, 3, 4, 5)
FIRST_ONSETS = (1500, 6000)  # an early and a late first lesson
GAPS = (300, 3000)  # the second onset minus the first
SCHEDULES = tuple(Schedule(first_onset, gap) for first_onset in FIRST_ONSETS for gap in GAPS)
OPTIMISER = adam()  # the optimiser every run trains with


def main(
    vocabulary: int = FULL_VOCABULARY,
    seeds: Sequence[int] = SEEDS,
    schedules: Sequence[Schedule] = SCHEDULES,
) -> None:
    check_arguments(vocabulary, seeds, SEEDS)
    for seed in seeds:
        for schedule in schedules:
            stream = build_stream(schedule, seed=seed, vocabulary=vocabulary)
            # trained, on a GPU when torch can see one, and saved, unless a run is already saved
            # under this key; a saved run made with another schedule or optimiser is refused
            run_once(
                NAME,
                lambda: train(new_model(seed, vocabulary), stream, OPTIMISER),
                schedule=schedule,
                optimiser=OPTIMISER,
                **result_key(vocabulary, seed, schedule),
            )
    print_headline(vocabulary, seeds, schedules)


def print_headline(vocabulary: int, seeds: Sequence[int], schedules: Sequence[Schedule]) -> None:
    # Every run is loaded, and its schedule and optimiser confirmed, before anything is printed.
    loaded = {
        schedule: [
            load_run(
                NAME,
                schedule=schedule,
                optimiser=OPTIMISER,
                **result_key(vocabulary, seed, schedule),
            )
            for seed in seeds
        ]
        for schedule in schedules
    }
    print(
        f"First-lesson preference at vocabulary {vocabulary:,}, seeds"
        f" {', '.join(str(seed) for seed in seeds)}: the mean over seeds [lowest, highest]."
    )
    print(
        "1: the model gives the first lesson's answer; 0: the second lesson's."
        " Decisive: the share of answers that name either, at the readout."
    )
    print(
        f"{'first onset':>11} {'gap':>6}  {'after first lesson':20}  {'after second lesson':20}"
        f"  {'at the readout':20}  {'decisive':>8}  second lesson held"
    )
    for schedule, runs in loaded.items():
        after_first = over_seeds(
            [preference_at(run, schedule.first_lesson.exit).value for run in runs]
        )
        after_second = over_seeds(
            [preference_at(run, schedule.second_lesson.exit).value for run in runs]
        )
        readouts = [preference_at(run, schedule.readout) for run in runs]
        readout = over_seeds([preference.value for preference in readouts])
        decisive = over_seeds([preference.decisive_share for preference in readouts])
        outcome = held_in_seeds([preference.value for preference in readouts])
        print(
            f"{schedule.first_onset:11d} {schedule.gap:6d}  {after_first.spread():20}"
            f"  {after_second.spread():20}  {readout.spread():20}  {decisive.mean:8.3f}  {outcome}"
        )


def result_key(vocabulary: int, seed: int, schedule: Schedule) -> dict:
    """The values a result of this script is found by."""
    return dict(
        vocabulary=vocabulary, seed=seed, first_onset=schedule.first_onset, gap=schedule.gap
    )


if __name__ == "__main__":
    vocabulary, seeds = from_command_line(__doc__, SEEDS)
    print(f"runs not yet saved are trained on {resolve_device().type}", flush=True)
    main(vocabulary, seeds)
