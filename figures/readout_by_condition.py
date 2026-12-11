"""The first lesson's preference at the readout under each condition of the main causal test,
after a short and after a long gap: each seed as an open circle, and the mean over seeds as a
short upright line drawn under them. It reads the continuations that
experiments/remove_the_excess.py saves.

    python figures/readout_by_condition.py [--vocabulary V] [--seeds S [S ...]]
        [--results FOLDER] [--out FOLDER]
"""

from pathlib import Path

from second_moment_protection.results import cell_of, label
from second_moment_protection.schedule import Schedule
from second_moment_protection.statistics import OverSeeds, over_seeds, preference_at
from second_moment_protection.task import FULL_VOCABULARY
from second_moment_protection.training import adam
from style import (
    FAINT,
    INK,
    LINE_WIDTH,
    MARKER_SIZE,
    SEED_MARKER_SIZE,
    THIN_WIDTH,
    Figure,
    Line2D,
    Needed,
    command_line,
    figure,
    held_line,
    load_runs,
    note,
    plain_axes,
    preference_axis,
    write_figure,
)

NAME = "readout_by_condition"  # the file it writes
SEEDS = (0, 1, 2, 3, 4, 5)  # the seeds of remove_the_excess.py; the default
FIRST_ONSET = 1500
GAPS = (300, 3000)  # one panel each, left to right: the second onset minus the first
CONDITIONS = (  # one row each, the first at the top: remove_the_excess.py's, in its order
    "untouched",
    "cap",
    "zero",
    "beta2 0.99",
    "beta2 0.9",
    "reset both, counters kept",
    "reset v, counters kept",
    "reset v, counters restarted",
)
OPTIMISER = adam()  # the optimiser of the run each continuation starts from
WIDTH, HEIGHT = 3.6, 2.4  # inches: 1,080 by 720 pixels
LEGEND_CORNER = (0.02, 0.06)  # the legend's lower left corner, as shares of the figure
SEED = dict(  # one seed: an open circle, drawn over the mean
    marker="o",
    markersize=SEED_MARKER_SIZE,
    markerfacecolor="none",
    markeredgecolor=INK,
    markeredgewidth=THIN_WIDTH,
    alpha=FAINT,
    zorder=3,
)
MEAN = dict(  # the mean over seeds: a short upright line, which hides no seed beside it
    marker="|",
    markersize=2 * MARKER_SIZE,
    markeredgewidth=LINE_WIDTH,
    color=INK,
    zorder=2,
)


def needed(vocabulary: int, seeds) -> list[Needed]:
    """Every continuation the script reads, in the order it draws them: by gap, then by
    condition, then by seed."""
    return [
        Needed(
            "remove_the_excess",
            dict(vocabulary=vocabulary, seed=seed, gap=gap, condition=condition),
            Schedule(FIRST_ONSET, gap),
            OPTIMISER,
        )
        for gap in GAPS
        for condition in CONDITIONS
        for seed in seeds
    ]


def draw(vocabulary: int = FULL_VOCABULARY, seeds=SEEDS, root: Path | None = None) -> Figure:
    """The figure, built from the runs saved under root."""
    wanted = needed(vocabulary, seeds)
    pairs = list(zip(wanted, load_runs(wanted, root), strict=True))
    fig = figure(WIDTH, HEIGHT)
    grid = fig.add_gridspec(1, len(GAPS), left=0.35, right=0.985, bottom=0.29, top=0.9, wspace=0.12)
    first = None
    for column, gap in enumerate(GAPS):
        schedule = Schedule(FIRST_ONSET, gap)
        axes = fig.add_subplot(grid[0, column], sharey=first)
        first = first or axes
        held_line(axes, "x")
        for row, condition in enumerate(CONDITIONS):
            cell = [
                (each, run)
                for each, run in pairs
                if (each.key["gap"], each.key["condition"]) == (gap, condition)
            ]
            readout = each_seed_and_mean(axes, row, schedule, [run for _, run in cell])
            if readout.counted < readout.seeds:
                missing = readout.seeds - readout.counted
                print(
                    f"{label(cell_of(cell[0][0].key))}: {missing} of {readout.seeds} seeds"
                    " have no readout"
                )
        axes.set_title(f"gap {gap:,}")
        preference_axis(axes, "x")
        axes.set_yticks(range(len(CONDITIONS)), CONDITIONS)
        axes.set_ylim(len(CONDITIONS) - 0.5, -0.5)  # the first condition at the top
        plain_axes(axes)
        axes.label_outer()
    handles = [Line2D([], [], linestyle="none", label="mean over seeds", **MEAN)]
    if len(seeds) > 1:  # one seed's point lies on the mean, and has no key of its own
        handles.insert(0, Line2D([], [], linestyle="none", label="one seed", **SEED))
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=LEGEND_CORNER,
        borderaxespad=0,
        ncols=len(handles),
        handlelength=1.0,
    )
    note(fig, vocabulary, seeds)
    return fig


def each_seed_and_mean(axes, row: int, schedule: Schedule, runs) -> OverSeeds:
    """Draw on the row each run's preference at the readout and their mean over seeds; return
    that mean."""
    readouts = [preference_at(run, schedule.readout).value for run in runs]
    axes.plot(readouts, [row] * len(readouts), linestyle="none", **SEED)
    readout = over_seeds(readouts)
    axes.plot([readout.mean], [row], linestyle="none", **MEAN)
    return readout


def main(arguments=None) -> Path:
    given = command_line(__doc__, SEEDS, arguments)
    fig = draw(given.vocabulary, given.seeds, given.results)
    return write_figure(fig, given.out, NAME, given.vocabulary)


if __name__ == "__main__":
    main()
