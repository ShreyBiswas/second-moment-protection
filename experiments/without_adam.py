"""Does the gap between two opposing lessons decide which one holds without Adam's second moment?

The second moment is taken away in two ways. A run from the start trains a new model with SGD
(momentum 0.9) from the first step to the readout, at one of four learning rates. A switch starts
from the complete state of an Adam run just before its second lesson, puts SGD (momentum 0.9,
starting empty) in Adam's place before the first update, at one of three learning rates, and
trains on the same stream up to the readout. The first lesson starts at step 1,500 and the
second 300 or 3,000 steps later. The runs from the start use seeds 0, 1 and 2; the switches use
all six.

The holdout accuracy on ordinary examples says whether a run learned the task at all; chance is
1 in 8, and a run near it says nothing about the lessons, whatever its preference. The
first-lesson preference after each lesson and at the readout, 1,800 steps after the second lesson
ends, says which lesson holds: near 1, the first; near 0, the second. The decisive share is the
share of answers at the readout that name either lesson's class. A run can diverge: its loss or
an evaluation stops being finite, and it ends there. It is saved like any other run, every value
at or after that step is missing and left out of the means, and the table says in how many runs
of each row, and at which steps, that happened.

Full size, 24 runs and 36 continuations, on a GPU:
    python experiments/without_adam.py
A quick run on a CPU, 8 runs and 6 continuations:
    python experiments/without_adam.py --vocabulary 4096 --seeds 0
"""

import functools
from collections.abc import Sequence

from second_moment_protection.arguments import check_arguments, from_command_line
from second_moment_protection.changes import switch_to_sgd
from second_moment_protection.model import new_model, resolve_device
from second_moment_protection.results import load_run, run_once, saved_run
from second_moment_protection.schedule import Schedule
from second_moment_protection.statistics import (
    OverSeeds,
    holdout_accuracy_at,
    over_seeds,
    preference_at,
)
from second_moment_protection.stream import build_stream
from second_moment_protection.task import FULL_VOCABULARY
from second_moment_protection.training import (
    Run,
    adam,
    continue_training,
    sgd,
    state_before_second_lesson,
    state_saved,
    train,
)

NAME = "without_adam"  # results are saved under results/without_adam/
SEEDS = (0, 1, 2, 3, 4, 5)  # the switches use all six
FROM_THE_START_SEEDS = (0, 1, 2)  # the runs from the start use those of the seeds asked for
FIRST_ONSET = 1500
GAPS = (300, 3000)  # the second onset minus the first
SCHEDULES = tuple(Schedule(FIRST_ONSET, gap) for gap in GAPS)
FROM_THE_START_RATES = (0.5, 0.2, 0.08, 0.03)  # SGD's learning rates from the first step
SWITCH_RATES = (0.1, 0.03, 0.01)  # SGD's learning rates from the second onset
ADAM = adam()  # the optimiser of the runs the switches start from
FROM_THE_START = "sgd from the start"
SWITCH = "switch to sgd at the second onset"


def main(
    vocabulary: int = FULL_VOCABULARY,
    seeds: Sequence[int] = SEEDS,
    schedules: Sequence[Schedule] = SCHEDULES,
    from_the_start_rates: Sequence[float] = FROM_THE_START_RATES,
    switch_rates: Sequence[float] = SWITCH_RATES,
) -> None:
    check_arguments(vocabulary, seeds, SEEDS)
    # a learning rate is part of a result's key, in which an int and a float of the same value
    # are two different keys
    for rates in (from_the_start_rates, switch_rates):
        if not rates or len(set(rates)) != len(rates):
            raise ValueError(f"learning rates must be one or more distinct values, got {rates}")
        if not all(isinstance(rate, float) and rate > 0 for rate in rates):
            raise ValueError(f"each learning rate must be a float above 0, got {rates}")

    # SGD from the first step to the readout; a run that diverges is saved like any other
    early = [seed for seed in seeds if seed in FROM_THE_START_SEEDS]
    for seed in early:
        for schedule in schedules:
            stream = build_stream(schedule, seed=seed, vocabulary=vocabulary)
            for rate in from_the_start_rates:
                # trained, on a GPU when torch can see one, and saved, unless a run is already
                # saved under this key; a saved run made with another schedule or optimiser is
                # refused
                run_once(
                    NAME,
                    lambda: train(
                        new_model(seed, vocabulary), stream, sgd(rate), until=schedule.readout
                    ),
                    schedule=schedule,
                    optimiser=sgd(rate),
                    **result_key(vocabulary, seed, schedule, FROM_THE_START, rate),
                )

    # Adam up to the second onset, then SGD in its place up to the readout
    for seed in seeds:
        for schedule in schedules:
            stream = build_stream(schedule, seed=seed, vocabulary=vocabulary)
            # start() makes or loads the state just before the second lesson when it is first
            # called, by the first switch not yet saved, and returns that same state after
            start = functools.cache(lambda: state_before_second_lesson(stream, ADAM))
            for rate in switch_rates:
                # the first switch trained for this seed and gap makes the state when none is
                # saved, and its line says that its minutes include it
                making = None
                if not start.cache_info().currsize and not state_saved(stream, ADAM):
                    making = f"making the state at step {schedule.second_lesson.onset:,}"
                # trained and saved unless it is already saved, like the runs above; a switched
                # run records the optimiser it started with, Adam, and the switch as a change
                run_once(
                    NAME,
                    lambda: continue_training(
                        start(), stream, until=schedule.readout, changes=[switch_to_sgd(rate)]
                    ),
                    schedule=schedule,
                    optimiser=ADAM,
                    includes=making,
                    **result_key(vocabulary, seed, schedule, SWITCH, rate),
                )

    print_headline(vocabulary, seeds, schedules, from_the_start_rates, switch_rates)


def print_headline(
    vocabulary: int,
    seeds: Sequence[int],
    schedules: Sequence[Schedule],
    from_the_start_rates: Sequence[float],
    switch_rates: Sequence[float],
) -> None:
    early = [seed for seed in seeds if seed in FROM_THE_START_SEEDS]
    # Every run is loaded, and its schedule and optimiser confirmed, before anything is printed.
    from_the_start = {
        (schedule, rate): [
            load_run(
                NAME,
                schedule=schedule,
                optimiser=sgd(rate),
                **result_key(vocabulary, seed, schedule, FROM_THE_START, rate),
            )
            for seed in early
        ]
        for schedule in schedules
        for rate in from_the_start_rates
    }
    switched = {
        (schedule, rate): [
            load_run(
                NAME,
                schedule=schedule,
                optimiser=ADAM,
                **result_key(vocabulary, seed, schedule, SWITCH, rate),
            )
            for seed in seeds
        ]
        for schedule in schedules
        for rate in switch_rates
    }
    # the same states continued with Adam, as remove_the_excess.py saves them
    with_adam = {
        schedule: [
            saved_run(
                "remove_the_excess",
                schedule=schedule,
                optimiser=ADAM,
                vocabulary=vocabulary,
                seed=seed,
                gap=schedule.gap,
                condition="untouched",
            )
            for seed in seeds
        ]
        for schedule in schedules
    }
    print(
        f"Vocabulary {vocabulary:,}: the mean over seeds [lowest, highest]; a missing value is"
        " left out."
    )
    print(
        "Holdout: the accuracy on ordinary examples at the readout, chance 0.125; near 0.125 the"
        " preference says nothing, since the model has not learned the task. Preference: 1, the"
        " model gives the first lesson's answer; 0, the second lesson's. Decisive: the share of"
        " answers that name either, at the readout."
    )
    if len(early) < len(seeds):
        print(
            f"Only seeds {', '.join(str(seed) for seed in FROM_THE_START_SEEDS)} are run from the"
            " start; the switches alone use seeds"
            f" {', '.join(str(seed) for seed in seeds if seed not in early)}."
        )
    # the two tables share one column order
    header = (
        f"{'gap':>5}  {'rate':>5}  {'holdout at the readout':22}  {'after first lesson':20}"
        f"  {'after second lesson':20}  {'at the readout':20}  {'decisive':>8}  diverged"
    )
    if early:
        print(f"SGD from the start, seeds {', '.join(str(seed) for seed in early)}:")
        print(header)
        for (schedule, rate), runs in from_the_start.items():
            print(row(schedule, rate, runs))
    print(f"Adam, then SGD from the second onset, seeds {', '.join(str(seed) for seed in seeds)}:")
    print(header)
    for schedule in schedules:
        rows = {rate: switched[schedule, rate] for rate in switch_rates}
        if all(run is not None for run in with_adam[schedule]):
            rows["Adam"] = with_adam[schedule]
        for rate, runs in rows.items():
            print(row(schedule, rate, runs))
        if "Adam" not in rows:
            print(
                f"{schedule.gap:5d}  {'Adam':>5}  not saved by remove_the_excess.py for every seed"
            )


def row(schedule: Schedule, rate: float | str, runs: Sequence[Run]) -> str:
    """One row of either table: the holdout accuracy at the readout, the preference after each
    lesson and at the readout, the decisive share at the readout, and the divergences."""
    decisive = over_seeds([preference_at(run, schedule.readout).decisive_share for run in runs])
    return (
        f"{schedule.gap:5d}  {rate:>5}  {holdout(runs, schedule.readout).spread():22}"
        f"  {preference(runs, schedule.first_lesson.exit).spread():20}"
        f"  {preference(runs, schedule.second_lesson.exit).spread():20}"
        f"  {preference(runs, schedule.readout).spread():20}  {decisive.mean:8.3f}"
        f"  {divergences(runs)}"
    )


def preference(runs: Sequence[Run], step: int) -> OverSeeds:
    """The first-lesson preference after `step` updates, over the runs of the seeds."""
    return over_seeds([preference_at(run, step).value for run in runs])


def holdout(runs: Sequence[Run], step: int) -> OverSeeds:
    """The holdout accuracy after `step` updates, over the runs of the seeds."""
    return over_seeds([holdout_accuracy_at(run, step) for run in runs])


def divergences(runs: Sequence[Run]) -> str:
    """In how many of the runs the loss or an evaluation stopped being finite, and at which
    steps."""
    steps = [run.diverged_at for run in runs if run.diverged_at is not None]
    if not steps:
        return "in none"
    return f"in {len(steps)} of {len(runs)}, at {', '.join(f'{step:,}' for step in steps)}"


def result_key(
    vocabulary: int, seed: int, schedule: Schedule, condition: str, learning_rate: float
) -> dict:
    """The values a result of this script is found by."""
    return dict(
        vocabulary=vocabulary,
        seed=seed,
        gap=schedule.gap,
        condition=condition,
        learning_rate=learning_rate,
    )


if __name__ == "__main__":
    vocabulary, seeds = from_command_line(__doc__, SEEDS)
    print(f"runs and switches not yet saved are trained on {resolve_device().type}", flush=True)
    main(vocabulary, seeds)
