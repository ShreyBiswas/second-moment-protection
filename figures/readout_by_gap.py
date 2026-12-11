"""First-lesson preference at the readout against the gap between the two lessons, one curve per
beta2, with the gap at which each mean over seeds falls through one half.

It reads the runs that experiments/beta2_sweep.py saved with lessons of the standard length;
the two cells with longer lessons are not drawn. For each beta2: each seed's preference at the
readout as a faint point, the band from the lowest to the highest seed, and the mean over seeds
as a line. Where the mean falls through one half between two gaps run, a point marks the gap,
interpolated in the logarithm of the gap, and the legend gives it. A dotted line marks the time
-1 / ln(beta2), the time in which a row's second moment decays by a factor of e, where it lies
among the gaps drawn. The legend says what the band is and names each dotted line.

    python figures/readout_by_gap.py [--vocabulary V] [--seeds S [S ...]]
        [--results FOLDER] [--out FOLDER]
"""

from itertools import batched
from pathlib import Path

from second_moment_protection.results import cell_of, label
from second_moment_protection.schedule import Schedule
from second_moment_protection.statistics import (
    HELD_CUTOFF,
    beta2_time_constant,
    crossing_gap,
    over_seeds,
    preference_at,
)
from second_moment_protection.task import FULL_VOCABULARY
from second_moment_protection.training import adam
from style import (
    BAND_ALPHA,
    BETA2,
    FAINT,
    INK,
    LINE_WIDTH,
    MARKER_SIZE,
    SEED_MARKER_SIZE,
    THIN_WIDTH,
    Figure,
    Needed,
    Patch,
    command_line,
    figure,
    held_line,
    load_runs,
    note,
    plain_axes,
    preference_axis,
    write_figure,
)

NAME = "readout_by_gap"  # the file it writes
SEEDS = (0, 1, 2)
FIRST_ONSET = 1500
GAPS = {  # beta2, then the gaps run at it with standard lessons
    0.99: (160, 200, 250, 300, 3000),
    0.999: (300, 450, 700, 1000, 1500, 2200, 3000),
    0.9999: (300, 700, 1500, 3000),
}
CELLS = tuple((beta2, Schedule(FIRST_ONSET, gap)) for beta2, gaps in GAPS.items() for gap in gaps)
WIDTH, HEIGHT = 2.7, 2.2  # inches
TICKS = (200, 500, 1000, 2000)  # the gaps labelled on the x axis
AXES = (0.17, 0.5, 0.79, 0.47)  # left, bottom, width, height, as shares of the figure
LEGEND_TOP = 0.33  # the top of the legend, under the axes, as a share of the figure


def needed(vocabulary: int, seeds) -> list[Needed]:
    """Every run the figure reads: by beta2 and gap as GAPS orders them, then by seed."""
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
    """The figure, built from the runs saved under root."""
    loaded = load_runs(needed(vocabulary, seeds), root)
    runs = dict(zip(CELLS, batched(loaded, len(seeds)), strict=True))
    fig = figure(WIDTH, HEIGHT)
    axes = fig.add_axes(AXES)
    plain_axes(axes)
    axes.set_xscale("log")
    axes.set_xticks(TICKS, [f"{tick:,}" for tick in TICKS])
    axes.set_xticks([], minor=True)
    axes.set_xlabel("gap between the lessons (updates)")
    preference_axis(axes)
    held_line(axes)
    every_gap = [schedule.gap for _, schedule in CELLS]
    dotted = []  # the lines at the decay time a beta2 sets, where it lies among the gaps
    for beta2, gaps in GAPS.items():
        colour, marker = BETA2[beta2]
        schedules = [schedule for b, schedule in CELLS if b == beta2]
        readouts = []
        for schedule in schedules:
            values = [preference_at(run, schedule.readout).value for run in runs[beta2, schedule]]
            readouts.append(over_seeds(values))
            if readouts[-1].counted < readouts[-1].seeds:
                cell = cell_of(
                    dict(beta2=beta2, gap=schedule.gap, lesson_steps=schedule.lesson_steps)
                )
                left_out = readouts[-1].seeds - readouts[-1].counted
                print(f"{label(cell)}: {left_out} of {readouts[-1].seeds} seeds have no readout")
            axes.plot(
                [schedule.gap] * len(values),
                values,
                linestyle="none",
                marker=marker,
                markersize=SEED_MARKER_SIZE,
                color=colour,
                alpha=FAINT,
            )
        axes.fill_between(
            gaps,
            [readout.low for readout in readouts],
            [readout.high for readout in readouts],
            color=colour,
            alpha=BAND_ALPHA,
            linewidth=0,
        )
        crossing = crossing_gap([run for schedule in schedules for run in runs[beta2, schedule]])
        if crossing.gap is None:
            name = f"beta2 {beta2}: one half not bracketed"
        else:
            name = f"beta2 {beta2}: one half at gap {crossing.gap:,.0f}"
        axes.plot(
            gaps,
            [readout.mean for readout in readouts],
            marker=marker,
            markersize=MARKER_SIZE,
            color=colour,
            linewidth=LINE_WIDTH,
            label=name,
        )
        time_constant = beta2_time_constant(beta2)
        if min(every_gap) <= time_constant <= max(every_gap):
            dotted.append(
                axes.axvline(
                    time_constant,
                    color=colour,
                    linestyle=":",
                    linewidth=THIN_WIDTH,
                    label=f"dotted: the decay time beta2 {beta2} sets",
                )
            )
        if crossing.gap is not None:
            axes.plot(
                [crossing.gap],
                [HELD_CUTOFF],
                linestyle="none",
                marker=marker,
                markersize=MARKER_SIZE,
                color=colour,
                markeredgecolor=INK,
                markeredgewidth=THIN_WIDTH,
            )
    means = [line for line in axes.get_lines() if line.get_label().startswith("beta2")]
    band = []  # with one seed the band has no width, and the legend leaves it out
    if len(seeds) > 1:
        band.append(
            Patch(color=INK, alpha=BAND_ALPHA, linewidth=0, label="band: lowest to highest seed")
        )
    fig.legend(
        handles=[*means, *band, *dotted],
        loc="upper left",
        bbox_to_anchor=(AXES[0], LEGEND_TOP),
        borderaxespad=0,
        handlelength=1.6,
        labelspacing=0.35,
    )
    note(fig, vocabulary, seeds)
    return fig


def main(arguments=None) -> Path:
    given = command_line(__doc__, SEEDS, arguments)
    fig = draw(given.vocabulary, given.seeds, given.results)
    return write_figure(fig, given.out, NAME, given.vocabulary)


if __name__ == "__main__":
    main()
