"""How fast the taught rows' excess second moment decays, against the time beta2 sets for it: one
point per run of the beta2 sweep and per window in which the taught rows are not in a lesson.

It draws the table that experiments/excess_and_decay.py saved of the runs of
experiments/beta2_sweep.py. A run's measured decay time is the inverse of the rate at which the
excess fell, fitted over the window between the two lessons (filled points) and over the one
from the second lesson's exit to the readout (open points). The time beta2 sets is
-1 / ln(beta2), in which a row's second moment decays by a factor of e when its gradient is zero.
A window has no decay time, and no point, when the excess did not fall over it (its rate is 0 or
below), and when statistics.decay gives it no rate: the window holds fewer than two steps, the
run does not reach the window's last step (it ended or diverged before it), or an excess in the
window is missing or not above 0. The legend counts the runs that have a point. The filled and
the open points of one beta2 are set a little apart sideways, so that neither covers the other;
the light line is where the two times are equal.

    python figures/decay_of_the_excess.py [--vocabulary V] [--seeds S [S ...]]
        [--results FOLDER] [--out FOLDER]
"""

from pathlib import Path

import numpy as np

from second_moment_protection.schedule import LESSON_STEPS, Schedule
from second_moment_protection.statistics import over_seeds
from second_moment_protection.task import FULL_VOCABULARY
from second_moment_protection.training import adam
from style import (
    BETA2,
    FAINT,
    INK,
    MARKER_SIZE,
    RULE,
    SEED_MARKER_SIZE,
    THIN_WIDTH,
    Figure,
    Line2D,
    Needed,
    command_line,
    figure,
    load_table,
    note,
    plain_axes,
    sideways,
    write_figure,
)

NAME = "decay_of_the_excess"  # the file it writes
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
# the table's columns of the two windows, filled and open, as the legend names them
WINDOWS = {"time_constant": "between the lessons", "time_constant_after": "after the second lesson"}
WIDTH, HEIGHT = 2.7, 2.4  # inches
AXES = (0.19, 0.33, 0.77, 0.64)  # left, bottom, width, height, as shares of the figure
LEGEND_TOP = 0.17  # the top of the legend, under the axes, as a share of the figure
MARGIN = 1.5  # the limits lie this factor beyond the smallest and the largest time drawn
# points: on the image the filled points sit this far left of the time beta2 sets and the open
# ones this far right, so that the two windows' points of one beta2 do not cover each other
APART = 1.5


def needed(vocabulary: int, seeds) -> list[Needed]:
    """Every run the table must hold a row of: by cell as CELLS orders them, then by seed."""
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
    """The figure, built from the table saved under root."""
    table = load_table("excess_and_decay", "beta2_sweep", needed(vocabulary, seeds), root)
    fig = figure(WIDTH, HEIGHT)
    axes = fig.add_axes(AXES)
    plain_axes(axes)
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlabel("decay time beta2 sets (updates)")
    axes.set_ylabel("decay time measured (updates)")
    expected = table["expected_time_constant"]
    handles = []
    for column, window in WINDOWS.items():
        filled = column == "time_constant"
        for beta2, (colour, marker) in BETA2.items():
            # the rows of this beta2 that have a time in this window; NaN has no point
            rows = (table["beta2"] == beta2) & ~np.isnan(table[column])
            axes.plot(
                expected[rows],
                table[column][rows],
                linestyle="none",
                marker=marker,
                markersize=SEED_MARKER_SIZE,
                color=colour,
                markerfacecolor=colour if filled else "none",
                alpha=FAINT,
                transform=sideways(axes, -APART if filled else APART),
            )
        found = over_seeds(table[column])
        handles.append(
            Line2D(
                [],
                [],
                linestyle="none",
                marker="o",
                markersize=MARKER_SIZE,
                color=INK,
                markerfacecolor=INK if filled else "none",
                label=f"{window} ({found.counted} of {found.seeds} runs)",
            )
        )
    drawn = np.concatenate([expected, *(table[column] for column in WINDOWS)])
    low, high = np.nanmin(drawn) / MARGIN, np.nanmax(drawn) * MARGIN
    axes.plot([low, high], [low, high], color=RULE, linewidth=THIN_WIDTH, zorder=0.5)
    axes.set_xlim(low, high)
    axes.set_ylim(low, high)
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(AXES[0], LEGEND_TOP),
        borderaxespad=0,
        handlelength=1.0,
    )
    note(fig, vocabulary, seeds)
    return fig


def main(arguments=None) -> Path:
    given = command_line(__doc__, SEEDS, arguments)
    fig = draw(given.vocabulary, given.seeds, given.results)
    return write_figure(fig, given.out, NAME, given.vocabulary)


if __name__ == "__main__":
    main()
