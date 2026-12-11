"""The readout of every seed when the second lesson is weaker, untouched, with the cap and with
beta2 lowered during the lesson, as one table.

It reads the continuations that experiments/weaker_second_lesson.py saved. A row gives the gap,
the loss scale the second lesson's loss was multiplied by, the condition, the first-lesson
preference at the readout of each seed, their mean, and the paired difference from the untouched
condition of the same seed, gap and loss scale (the mean, then the lowest and the highest in
brackets, or the value alone where one seed has one). A seed whose run has no readout is written
"none" and left out of the means.

    python figures/weaker_second_lesson_table.py [--vocabulary V] [--seeds S [S ...]]
        [--results FOLDER] [--out FOLDER]
"""

from itertools import batched
from pathlib import Path

from second_moment_protection.results import cell_of, label
from second_moment_protection.schedule import Schedule
from second_moment_protection.statistics import over_seeds, paired_difference, preference_at
from second_moment_protection.task import FULL_VOCABULARY
from second_moment_protection.training import adam
from style import (
    Needed,
    command_line,
    load_runs,
    number,
    spread,
    spread_heading,
    write_table,
)

NAME = "weaker_second_lesson"  # the file it writes
SEEDS = (0, 1, 2, 3, 4, 5)
FIRST_ONSET = 1500
GAPS = (300, 3000)
LOSS_SCALES = (0.3, 0.1, 0.03)
CONDITIONS = ("untouched", "cap", "beta2 0.99", "beta2 0.9")
OPTIMISER = adam()  # the optimiser of the run each continuation starts from


def needed(vocabulary: int, seeds) -> list[Needed]:
    """Every continuation the table reads: by gap, loss scale and condition, then seed."""
    return [
        Needed(
            "weaker_second_lesson",
            dict(
                vocabulary=vocabulary,
                seed=seed,
                gap=gap,
                loss_scale=loss_scale,
                condition=condition,
            ),
            Schedule(FIRST_ONSET, gap),
            OPTIMISER,
        )
        for gap in GAPS
        for loss_scale in LOSS_SCALES
        for condition in CONDITIONS
        for seed in seeds
    ]


def header(seeds) -> tuple[str, ...]:
    return (
        "gap",
        "loss scale",
        "condition",
        *(f"seed {seed}" for seed in seeds),
        "mean",
        spread_heading("less untouched", seeds),
    )


def rows(
    vocabulary: int = FULL_VOCABULARY, seeds=SEEDS, root: Path | None = None
) -> list[tuple[str, ...]]:
    """One row per gap, loss scale and condition, in those orders."""
    cells = [
        (gap, scale, condition) for gap in GAPS for scale in LOSS_SCALES for condition in CONDITIONS
    ]
    loaded = load_runs(needed(vocabulary, seeds), root)
    runs = dict(zip(cells, batched(loaded, len(seeds)), strict=True))
    table = []
    for gap, loss_scale, condition in cells:
        readout = Schedule(FIRST_ONSET, gap).readout
        values = [preference_at(run, readout).value for run in runs[gap, loss_scale, condition]]
        readouts = over_seeds(values)
        if readouts.counted < readouts.seeds:
            cell = cell_of(dict(gap=gap, loss_scale=loss_scale, condition=condition))
            print(
                f"{label(cell)}: {readouts.seeds - readouts.counted} of {readouts.seeds} seeds"
                " have no readout"
            )
        difference = ""
        if condition != "untouched":
            untouched = runs[gap, loss_scale, "untouched"]
            difference = spread(
                paired_difference(runs[gap, loss_scale, condition], untouched), 3, signed=True
            )
        table.append(
            (
                f"{gap:,}",
                f"{loss_scale}",
                condition,
                *(number(value, 3) for value in values),
                number(readouts.mean, 3),
                difference,
            )
        )
    return table


def main(arguments=None) -> list[Path]:
    given = command_line(__doc__, SEEDS, arguments)
    table = rows(given.vocabulary, given.seeds, given.results)
    return list(write_table(header(given.seeds), table, given.out, NAME, given.vocabulary))


if __name__ == "__main__":
    main()
