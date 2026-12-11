"""The second moment of the taught rows against that of the ordinary rows when the second lesson
starts, after a short and after a long gap: each seed's 256 taught rows beside the ordinary rows'
5th to 95th percentile and median, and over each gap the taught rows' median over the ordinary
rows' median, the mean over seeds, then the lowest and the highest in brackets. It reads the runs
that experiments/gap_decides.py saves.

    python figures/second_moment_at_second_onset.py [--vocabulary V] [--seeds S [S ...]]
        [--results FOLDER] [--out FOLDER]
"""

from pathlib import Path

import numpy as np

from second_moment_protection.moments import SUMMARY_COLUMNS
from second_moment_protection.results import cell_of, label
from second_moment_protection.schedule import Schedule
from second_moment_protection.statistics import over_seeds, taught_multiple
from second_moment_protection.task import FULL_VOCABULARY
from second_moment_protection.training import MARKS, adam
from style import (
    BAND_ALPHA,
    GREY,
    RUST,
    SMALL_SIZE,
    Figure,
    Line2D,
    Needed,
    Patch,
    command_line,
    figure,
    load_runs,
    note,
    plain_axes,
    spread,
    write_figure,
)

NAME = "second_moment_at_second_onset"  # the file it writes
SEEDS = (0, 1, 2, 3, 4, 5)  # the seeds of gap_decides.py; the default
FIRST_ONSET = 1500  # the early first lesson
GAPS = (300, 3000)  # one group each, left to right; in a group, one column per seed
OPTIMISER = adam()  # the optimiser every run trains with
WIDTH, HEIGHT = 2.7, 2.2  # inches: 810 by 660 pixels
COLUMN = (
    0.8  # a seed's column, in seeds: the taught rows in its left half, the ordinary in its right
)
GROUP = 1.0  # the room between two groups, in seeds
DATA_SHARE = 0.7  # of the log axis's height, the share the values take; the labels are above
MEDIAN_WIDTH = 1.0  # points: the ordinary rows' median
ROW = dict(  # one taught row: an open point
    marker="o",
    markersize=1.2,
    markerfacecolor="none",
    markeredgecolor=RUST,
    markeredgewidth=0.3,
)


def needed(vocabulary: int, seeds) -> list[Needed]:
    """Every run the script reads, in the order it draws them: by gap, then by seed."""
    return [
        Needed(
            "gap_decides",
            dict(vocabulary=vocabulary, seed=seed, first_onset=FIRST_ONSET, gap=gap),
            Schedule(FIRST_ONSET, gap),
            OPTIMISER,
        )
        for gap in GAPS
        for seed in seeds
    ]


def draw(vocabulary: int = FULL_VOCABULARY, seeds=SEEDS, root: Path | None = None) -> Figure:
    """The figure, built from the runs saved under root."""
    wanted = needed(vocabulary, seeds)
    pairs = list(zip(wanted, load_runs(wanted, root), strict=True))
    # every run is read at its second onset, which a run that diverged before it never recorded
    short = [
        f"  {each.script}: {label(each.key.items())}: diverged at step {run.diverged_at},"
        f" before its second onset at step {each.schedule.second_lesson.onset}"
        for each, run in pairs
        if len(run.second_moment) < each.schedule.second_lesson.onset + 1
    ]
    if short:
        heading = "this figure cannot be drawn from a run that diverged before its second onset:"
        raise SystemExit("\n".join([heading, *short]))
    fig = figure(WIDTH, HEIGHT)
    axes = fig.add_axes((0.2, 0.39, 0.78, 0.59))
    axes.set_yscale("log")
    centres, drawn = [], []
    for group, gap in enumerate(GAPS):
        schedule = Schedule(FIRST_ONSET, gap)
        cell = [(each, run) for each, run in pairs if each.schedule == schedule]
        runs = [run for _, run in cell]
        start = group * (len(seeds) + GROUP)  # the middle of the group's first column
        for column, run in enumerate(runs):
            drawn += strip(axes, start + column, run, schedule.second_lesson.onset)
        centres.append(start + (len(seeds) - 1) / 2)
        onset = schedule.second_lesson.onset
        multiple = over_seeds([taught_multiple(run)[onset] for run in runs])
        if multiple.counted < multiple.seeds:
            missing = multiple.seeds - multiple.counted
            print(
                f"{label(cell_of(cell[0][0].key))}: {missing} of {multiple.seeds} seeds have no"
                " taught median over ordinary median"
            )
        axes.text(
            centres[-1],
            0.98,
            f"taught median over\nordinary median\n{spread(multiple, 0)}",
            transform=axes.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=SMALL_SIZE,
        )
    drawn = np.array(drawn)
    drawn = drawn[np.isfinite(drawn) & (drawn > 0)]
    bottom = drawn.min() / 2
    axes.set_ylim(bottom, bottom * (drawn.max() / bottom) ** (1 / DATA_SHARE))
    axes.set_xlim(-1, centres[-1] + len(seeds) / 2 + 0.5)
    axes.set_xticks(centres, [f"gap {gap:,}" for gap in GAPS])
    axes.set_ylabel("second moment, row mean")
    plain_axes(axes)
    handles = [
        Line2D([], [], linestyle="none", label="taught rows", **ROW),
        Patch(
            color=GREY,
            alpha=BAND_ALPHA,
            linewidth=0,
            label="ordinary rows, 5th to 95th percentile",
        ),
        Line2D([], [], color=GREY, linewidth=MEDIAN_WIDTH, label="ordinary rows, median"),
    ]
    if len(seeds) > 1:  # what the numbers over each gap are; one seed's is written alone
        handles.append(Line2D([], [], linestyle="none", label="mean over seeds [lowest, highest]"))
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.12, 0.06),
        handlelength=1.2,
        labelspacing=0.35,
    )
    note(fig, vocabulary, seeds)
    return fig


def strip(axes, x: float, run, onset: int) -> list[float]:
    """Draw one seed's column, centred on x, at the step onset; return the values drawn."""
    record = run.second_moment[onset]
    low, high, median = (
        record[SUMMARY_COLUMNS.index(name)]
        for name in ("ordinary_p5", "ordinary_p95", "ordinary_median")
    )
    axes.bar(
        x + COLUMN / 4,
        high - low,
        width=COLUMN / 2,
        bottom=low,
        color=GREY,
        alpha=BAND_ALPHA,
        linewidth=0,
    )
    axes.hlines(median, x, x + COLUMN / 2, color=GREY, linewidth=MEDIAN_WIDTH)
    taught = run.taught_second_moment[MARKS.index("second_onset")]
    # evenly across the left half of the column, in the order of the rows: no random offset
    across = np.linspace(x - COLUMN / 2, x, len(taught), endpoint=False)
    axes.plot(across, taught, linestyle="none", **ROW)
    return [low, high, median, *taught]


def main(arguments=None) -> Path:
    given = command_line(__doc__, SEEDS, arguments)
    fig = draw(given.vocabulary, given.seeds, given.results)
    return write_figure(fig, given.out, NAME, given.vocabulary)


if __name__ == "__main__":
    main()
