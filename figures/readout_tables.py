"""The readout of every seed under each condition of the main causal test, as two tables: the
changes to the second moment and to beta2, and the three resets of the optimiser.

It reads the continuations that experiments/remove_the_excess.py saved. A row gives the gap, the
condition, the first-lesson preference at the readout of each seed, their mean, the paired
difference from the untouched continuation of the same seed and gap (the mean, then the lowest
and the highest in brackets, or the value alone where one seed has one), and the mean decisive
share: the share of the answers at the readout that name either lesson's class. A seed whose run
has no readout is written "none" and left out of the means. readouts_by_condition holds the
untouched continuation, the cap, the zero, and beta2 lowered to 0.99 or 0.9 during the second
lesson; readouts_after_resets holds the untouched continuation and the three resets of the
optimiser. Both are written from one set of runs.

    python figures/readout_tables.py [--vocabulary V] [--seeds S [S ...]]
        [--results FOLDER] [--out FOLDER]
"""

from collections.abc import Sequence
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

SEEDS = (0, 1, 2, 3, 4, 5)
FIRST_ONSET = 1500
GAPS = (300, 3000)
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
CHANGES = ("untouched", "cap", "zero", "beta2 0.99", "beta2 0.9")
RESETS = (
    "untouched",
    "reset both, counters kept",
    "reset v, counters kept",
    "reset v, counters restarted",
)
TABLES = {"readouts_by_condition": CHANGES, "readouts_after_resets": RESETS}  # file: its rows
OPTIMISER = adam()  # the optimiser of the run each continuation starts from


def needed(vocabulary: int, seeds, conditions: Sequence[str] = CONDITIONS) -> list[Needed]:
    """Every continuation the tables read: by gap, then condition, then seed."""
    return [
        Needed(
            "remove_the_excess",
            dict(vocabulary=vocabulary, seed=seed, gap=gap, condition=condition),
            Schedule(FIRST_ONSET, gap),
            OPTIMISER,
        )
        for gap in GAPS
        for condition in conditions
        for seed in seeds
    ]


def header(seeds) -> tuple[str, ...]:
    return (
        "gap",
        "condition",
        *(f"seed {seed}" for seed in seeds),
        "mean",
        spread_heading("less untouched", seeds),
        "decisive",
    )


def rows(
    vocabulary: int = FULL_VOCABULARY,
    seeds=SEEDS,
    root: Path | None = None,
    conditions: Sequence[str] = CONDITIONS,
) -> list[tuple[str, ...]]:
    """One row per gap and, within it, per condition in the order given."""
    if "untouched" not in conditions:
        raise ValueError("the conditions must include the untouched one")
    cells = [(gap, condition) for gap in GAPS for condition in conditions]
    loaded = load_runs(needed(vocabulary, seeds, conditions), root)
    runs = dict(zip(cells, batched(loaded, len(seeds)), strict=True))
    table = []
    for gap, condition in cells:
        readout = Schedule(FIRST_ONSET, gap).readout
        preferences = [preference_at(run, readout) for run in runs[gap, condition]]
        readouts = over_seeds([preference.value for preference in preferences])
        if readouts.counted < readouts.seeds:
            print(
                f"{label(cell_of(dict(gap=gap, condition=condition)))}:"
                f" {readouts.seeds - readouts.counted} of {readouts.seeds} seeds have no readout"
            )
        difference = ""
        if condition != "untouched":
            changed = paired_difference(runs[gap, condition], runs[gap, "untouched"])
            difference = spread(changed, 3, signed=True)
        decisive = over_seeds([preference.decisive_share for preference in preferences])
        table.append(
            (
                f"{gap:,}",
                condition,
                *(number(preference.value, 3) for preference in preferences),
                number(readouts.mean, 3),
                difference,
                number(decisive.mean, 3),
            )
        )
    return table


def main(arguments=None) -> list[Path]:
    given = command_line(__doc__, SEEDS, arguments)
    every = rows(given.vocabulary, given.seeds, given.results)  # the eight conditions, once
    paths = []
    for name, conditions in TABLES.items():
        kept = [row for row in every if row[1] in conditions]
        paths += write_table(header(given.seeds), kept, given.out, name, given.vocabulary)
    return paths


if __name__ == "__main__":
    main()
