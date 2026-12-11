"""How does Adam's beta2 move the gap at which the second lesson holds?

Each run trains a new model with Adam, its beta2 set for the whole run, from the first step to
the readout. The first lesson starts at step 1,500 and the second lesson starts a gap later, on
the same taught tokens. beta2 0.99 is run at gaps of 160 to 3,000 steps, 0.999 at 300 to 3,000
and 0.9999 at 300 to 3,000. Two more cells, at gap 3,000 for 0.999 and 0.9999, have lessons
four times as long. A long lesson begins with the standard lesson, and goes on to show most of
the probe set's pairs; each run saves the share of the probe set's pairs that each of its
lessons shows, and the table prints the share that either shows.

The readout is the first-lesson preference 1,800 steps after the second lesson ends, on pairs of
taught tokens that neither standard lesson showed. Near 1, the model has gone back to the first
lesson. Near 0, the second lesson held. For each beta2 the last lines give the gap at which the
mean over seeds falls through one half, interpolated in the logarithm of the gap between the
gaps run with standard lessons, and how many places there are where it falls through one half
when there is more than one. Where the gaps run do not bracket it, the line says on which side
of them it lies, or that the mean rises through one half instead.

Full size, 54 runs, on a GPU:
    python experiments/beta2_sweep.py
A quick run on a CPU, 18 runs:
    python experiments/beta2_sweep.py --vocabulary 4096 --seeds 0
"""

from collections.abc import Sequence

from second_moment_protection.arguments import check_arguments, from_command_line
from second_moment_protection.model import new_model, resolve_device
from second_moment_protection.results import load, load_run, run_once
from second_moment_protection.schedule import LESSON_STEPS, Schedule
from second_moment_protection.statistics import (
    Crossing,
    crossing_gap,
    falls_through_gap,
    held_in_seeds,
    over_seeds,
    preference_at,
)
from second_moment_protection.stream import build_stream
from second_moment_protection.task import FULL_VOCABULARY, Task
from second_moment_protection.training import adam, train

NAME = "beta2_sweep"  # results are saved under results/beta2_sweep/
SEEDS = (0, 1, 2)
FIRST_ONSET = 1500
GAPS = {  # beta2, then the gaps run at it with standard lessons; the second onset minus the first
    0.99: (160, 200, 250, 300, 3000),
    0.999: (300, 450, 700, 1000, 1500, 2200, 3000),
    0.9999: (300, 700, 1500, 3000),
}
LONG_LESSON = 4 * LESSON_STEPS  # batches: four standard lessons
LONG_LESSON_GAPS = {0.999: (3000,), 0.9999: (3000,)}
CELLS = tuple(
    (beta2, Schedule(FIRST_ONSET, gap)) for beta2, gaps in GAPS.items() for gap in gaps
) + tuple(
    (beta2, Schedule(FIRST_ONSET, gap, LONG_LESSON))
    for beta2, gaps in LONG_LESSON_GAPS.items()
    for gap in gaps
)


def main(
    vocabulary: int = FULL_VOCABULARY,
    seeds: Sequence[int] = SEEDS,
    cells: Sequence[tuple[float, Schedule]] = CELLS,
) -> None:
    check_arguments(vocabulary, seeds, SEEDS)
    for seed in seeds:
        for beta2, schedule in cells:
            stream = build_stream(schedule, seed=seed, vocabulary=vocabulary)
            # trained, on a GPU when torch can see one, and saved, unless a run is already saved
            # under this key; a saved run made with another schedule or beta2 is refused
            run_once(
                NAME,
                lambda: train(
                    new_model(seed, vocabulary), stream, adam(beta2), until=schedule.readout
                ),
                schedule=schedule,
                optimiser=adam(beta2),
                **result_key(vocabulary, seed, beta2, schedule),
                # saved beside the run when it is trained; a dict is a result, not part of the key
                probe_pairs_shown=probe_pairs_shown(stream.task, schedule),
            )
    print_headline(vocabulary, seeds, cells)


def probe_pairs_shown(task: Task, schedule: Schedule) -> dict:
    """The share of the probe set's 1,120 pairs that each lesson of the schedule shows, and that
    either shows. 0.0 for lessons of the standard length or shorter, which the probe set avoids."""
    first = task.probe_pairs_shown(1, schedule.lesson_steps)
    second = task.probe_pairs_shown(2, schedule.lesson_steps)
    return {
        "first_lesson": float(first.mean()),
        "second_lesson": float(second.mean()),
        "either": float((first | second).mean()),
    }


def print_headline(
    vocabulary: int, seeds: Sequence[int], cells: Sequence[tuple[float, Schedule]]
) -> None:
    # Every run is loaded, and its schedule and beta2 confirmed, before anything is printed.
    loaded = {
        (beta2, schedule): [
            load_run(
                NAME,
                schedule=schedule,
                optimiser=adam(beta2),
                **result_key(vocabulary, seed, beta2, schedule),
            )
            for seed in seeds
        ]
        for beta2, schedule in cells
    }
    print(
        f"First-lesson preference at vocabulary {vocabulary:,}, seeds"
        f" {', '.join(str(seed) for seed in seeds)}: the mean over seeds [lowest, highest]."
    )
    print(
        "1: the model gives the first lesson's answer; 0: the second lesson's. Shown: the share"
        " of the probe set's pairs that either lesson shows."
    )
    print(
        f"{'beta2':>6}  {'gap':>5}  {'lesson':>6}  {'after second lesson':20}"
        f"  {'at the readout':20}  {'decisive':>8}  {'shown':>5}  second lesson held"
    )
    for (beta2, schedule), runs in loaded.items():
        after_second = over_seeds(
            [preference_at(run, schedule.second_lesson.exit).value for run in runs]
        )
        readouts = [preference_at(run, schedule.readout) for run in runs]
        readout = over_seeds([preference.value for preference in readouts])
        decisive = over_seeds([preference.decisive_share for preference in readouts])
        shown = over_seeds(
            [
                load(NAME, **result_key(vocabulary, seed, beta2, schedule))["probe_pairs_shown"][
                    "either"
                ]
                for seed in seeds
            ]
        )
        outcome = held_in_seeds([preference.value for preference in readouts])
        print(
            f"{beta2:6}  {schedule.gap:5d}  {schedule.lesson_steps:6d}"
            f"  {after_second.spread():20}  {readout.spread():20}  {decisive.mean:8.3f}"
            f"  {shown.mean:5.3f}  {outcome}"
        )
    # The crossing is read over the cells with the shortest lessons of the call, and only when
    # those are no longer than the standard lesson: the readout is then on pairs that neither
    # lesson showed.
    shortest = min(schedule.lesson_steps for _, schedule in cells)
    for beta2 in dict.fromkeys(beta2 for beta2, _ in cells):
        runs = [
            run
            for (b, schedule), cell in loaded.items()
            if b == beta2 and schedule.lesson_steps == shortest
            for run in cell
        ]
        if len({run.schedule["gap"] for run in runs}) < 2:
            continue
        if shortest > LESSON_STEPS:
            print(
                f"beta2 {beta2}: the crossing of one half is not read, because lessons of"
                f" {shortest} batches show pairs of the probe set"
            )
            continue
        print(
            f"beta2 {beta2}: the crossing of one half"
            f" {where(crossing_gap(runs), falls_through_gap(runs))}"
        )


def where(found: Crossing, falls: int) -> str:
    """Where the crossing of one half is, as its line says it: at the gap interpolated, and
    which of the places the mean falls through one half that is, when there are several; or, when
    it is not bracketed, on which side of the gaps run it lies, or that the mean rises."""
    if found.gap is not None:
        text = f"is at gap {found.gap:,.0f}"
        if falls > 1:
            text += f", the first of {falls} places where the mean falls through one half"
        return text
    text = "is not bracketed by the gaps run: "
    if found.below is None and found.above is None:
        return text + "no gap run has a mean at the readout"
    if found.above is None:
        return text + f"it is above the largest gap run, {found.below:,}"
    if found.below is None:
        return text + f"it is below the smallest gap run, {found.above:,}"
    return text + "the mean rises through one half as the gap grows, and does not fall through it"


def result_key(vocabulary: int, seed: int, beta2: float, schedule: Schedule) -> dict:
    """The values a result of this script is found by."""
    return dict(
        vocabulary=vocabulary,
        seed=seed,
        beta2=beta2,
        gap=schedule.gap,
        lesson_steps=schedule.lesson_steps,
    )


if __name__ == "__main__":
    vocabulary, seeds = from_command_line(__doc__, SEEDS)
    print(f"runs not yet saved are trained on {resolve_device().type}", flush=True)
    main(vocabulary, seeds)
