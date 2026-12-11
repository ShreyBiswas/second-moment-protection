"""First-lesson preference at the readout against the simulated write ratio, for every cell of the
beta2 sweep, with the threshold fitted on them.

It draws the tables that experiments/write_ratio_law.py saved: its table of the runs of
experiments/beta2_sweep.py, which holds each run's preference at the readout and its cell's
simulated write ratio (the second lesson's summed step size on a taught row over the first's, in
the one-row simulation of Adam), and the thresholds it fitted on them. It stops when the
thresholds saved were not fitted on the table saved. For each cell: each seed's preference as a
faint point and the mean over seeds as a larger one, both open for the two cells whose lessons
are four times as long. The dashed line is the simulated threshold, above which the second
lesson is predicted to hold. The measured ratio and its threshold are printed by
write_ratio_law.py and are not drawn.

    python figures/readout_by_write_ratio.py [--vocabulary V] [--seeds S [S ...]]
        [--results FOLDER] [--out FOLDER]
"""

import math
from itertools import batched
from pathlib import Path

from second_moment_protection.results import cell_of, label
from second_moment_protection.schedule import LESSON_STEPS, Schedule
from second_moment_protection.statistics import over_seeds
from second_moment_protection.task import FULL_VOCABULARY
from second_moment_protection.training import adam
from style import (
    BETA2,
    FAINT,
    INK,
    MARKER_SIZE,
    SEED_MARKER_SIZE,
    THIN_WIDTH,
    Figure,
    Line2D,
    Needed,
    command_line,
    figure,
    held_line,
    load_fitted,
    load_table,
    note,
    number,
    plain_axes,
    preference_axis,
    write_figure,
)

NAME = "readout_by_write_ratio"  # the file it writes
SEEDS = (0, 1, 2)
FIRST_ONSET = 1500
GAPS = {  # beta2, then the gaps run at it with standard lessons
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
WIDTH, HEIGHT = 2.7, 2.2  # inches
AXES = (0.17, 0.43, 0.79, 0.54)  # left, bottom, width, height, as shares of the figure
LEGEND_TOP = 0.26  # the top of the legend, under the axes, as a share of the figure
# the left of the legend, as a share of the figure: left of the axes, so that its two columns fit
LEGEND_LEFT = 0.03


def needed(vocabulary: int, seeds) -> list[Needed]:
    """Every run the tables must hold a row of: by cell as CELLS orders them, then by seed."""
    return [
        Needed(
            "beta2_sweep",
            dict(
                vocabulary=vocabulary,
                seed=seed,
                beta2=beta2,
                gap=schedule.gap,
                lesson_steps=schedule.lesson_steps,
            ),
            schedule,
            adam(beta2),
        )
        for beta2, schedule in CELLS
        for seed in seeds
    ]


def draw(vocabulary: int = FULL_VOCABULARY, seeds=SEEDS, root: Path | None = None) -> Figure:
    """The figure, built from the tables saved under root."""
    wanted = needed(vocabulary, seeds)
    table = load_table("write_ratio_law", "beta2_sweep", wanted, root)
    thresholds = load_fitted(
        "write_ratio_law", "beta2_sweep", wanted, root, vocabulary=vocabulary, table="thresholds"
    )
    fig = figure(WIDTH, HEIGHT)
    axes = fig.add_axes(AXES)
    plain_axes(axes)
    axes.set_xlabel("simulated write ratio")
    preference_axis(axes)
    held_line(axes)
    rows = batched(range(len(wanted)), len(seeds))  # the table's rows of each cell, in order
    for (beta2, schedule), cell in zip(CELLS, rows, strict=True):
        colour, marker = BETA2[beta2]
        ratios = [table["simulated"][row] for row in cell]  # the cell's, the same for each seed
        preferences = [table["preference"][row] for row in cell]
        mean = over_seeds(preferences)
        if mean.counted < mean.seeds:
            where = label(cell_of(wanted[cell[0]].key))
            print(f"{where}: {mean.seeds - mean.counted} of {mean.seeds} seeds have no readout")
        # the seeds and the mean of a cell whose lessons are four times as long are open
        face = colour if schedule.lesson_steps == LESSON_STEPS else "none"
        axes.plot(
            ratios,
            preferences,
            linestyle="none",
            marker=marker,
            markersize=SEED_MARKER_SIZE,
            color=colour,
            markerfacecolor=face,
            alpha=FAINT,
        )
        axes.plot(
            ratios[:1],
            [mean.mean],
            linestyle="none",
            marker=marker,
            markersize=MARKER_SIZE,
            color=colour,
            markerfacecolor=face,
        )
    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=marker,
            markersize=MARKER_SIZE,
            color=colour,
            label=f"beta2 {beta2}",
        )
        for beta2, (colour, marker) in BETA2.items()
    ]
    handles.append(
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=MARKER_SIZE,
            color=INK,
            markerfacecolor="none",
            label="open: lessons four times as long",
        )
    )
    threshold = thresholds["simulated"][0]
    if math.isnan(threshold):
        handles.append(Line2D([], [], linestyle="none", label="no threshold fitted"))
    else:
        handles.append(
            axes.axvline(
                threshold,
                color=INK,
                linestyle="--",
                linewidth=THIN_WIDTH,
                label=f"threshold {number(threshold, 3)}",
            )
        )
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(LEGEND_LEFT, LEGEND_TOP),
        borderaxespad=0,
        ncols=2,
        handlelength=1.6,
        columnspacing=1.0,
    )
    note(fig, vocabulary, seeds)
    return fig


def main(arguments=None) -> Path:
    given = command_line(__doc__, SEEDS, arguments)
    fig = draw(given.vocabulary, given.seeds, given.results)
    return write_figure(fig, given.out, NAME, given.vocabulary)


if __name__ == "__main__":
    main()
