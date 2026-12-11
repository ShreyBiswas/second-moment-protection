"""The first lesson's preference over training, after an early and a late first lesson, each
followed by the second lesson after a short and after a long gap: each seed's curve and the mean
over seeds, with both lessons shaded. It reads the runs that experiments/gap_decides.py saves.

    python figures/preference_over_training.py [--vocabulary V] [--seeds S [S ...]]
        [--results FOLDER] [--out FOLDER]
"""

from pathlib import Path

from second_moment_protection.results import cell_of, label
from second_moment_protection.schedule import Schedule
from second_moment_protection.statistics import OverSeeds, over_seeds, preference_at
from second_moment_protection.task import FULL_VOCABULARY
from second_moment_protection.training import adam
from style import (
    BLUE,
    FAINT,
    INK,
    LINE_WIDTH,
    RUST,
    SEED_WIDTH,
    SPAN_ALPHA,
    Figure,
    Line2D,
    Needed,
    Patch,
    command_line,
    figure,
    held_line,
    load_runs,
    note,
    plain_axes,
    preference_axis,
    shade_lessons,
    write_figure,
)

NAME = "preference_over_training"  # the file it writes
SEEDS = (0, 1, 2, 3, 4, 5)  # the seeds of gap_decides.py; the default
FIRST_ONSETS = (1500, 6000)  # the panels across: an early and a late first lesson
GAPS = (300, 3000)  # the panels down: the second onset minus the first
OPTIMISER = adam()  # the optimiser every run trains with
WIDTH, HEIGHT = 3.9, 3.0  # inches: 1,170 by 900 pixels


def needed(vocabulary: int, seeds) -> list[Needed]:
    """Every run the script reads, in the order it draws them: by gap, then by first onset, then
    by seed."""
    return [
        Needed(
            "gap_decides",
            dict(vocabulary=vocabulary, seed=seed, first_onset=first_onset, gap=gap),
            Schedule(first_onset, gap),
            OPTIMISER,
        )
        for gap in GAPS
        for first_onset in FIRST_ONSETS
        for seed in seeds
    ]


def draw(vocabulary: int = FULL_VOCABULARY, seeds=SEEDS, root: Path | None = None) -> Figure:
    """The figure, built from the runs saved under root."""
    wanted = needed(vocabulary, seeds)
    pairs = list(zip(wanted, load_runs(wanted, root), strict=True))
    fig = figure(WIDTH, HEIGHT)
    grid = fig.add_gridspec(
        len(GAPS),
        len(FIRST_ONSETS),
        left=0.115,
        right=0.985,
        bottom=0.235,
        top=0.94,
        wspace=0.08,
        hspace=0.32,
    )
    first = None
    for row, gap in enumerate(GAPS):
        for column, first_onset in enumerate(FIRST_ONSETS):
            axes = fig.add_subplot(grid[row, column], sharex=first, sharey=first)
            first = first or axes
            schedule = Schedule(first_onset, gap)
            cell = [(each, run) for each, run in pairs if each.schedule == schedule]
            readout = panel(axes, schedule, [run for _, run in cell])
            if readout.counted < readout.seeds:
                missing = readout.seeds - readout.counted
                print(
                    f"{label(cell_of(cell[0][0].key))}: {missing} of {readout.seeds} seeds"
                    " have no readout"
                )
            axes.set_title(f"first onset {first_onset:,}, gap {gap:,}")
            if row == len(GAPS) - 1:
                axes.set_xlabel("step")
            axes.label_outer()
    handles = [
        Patch(color=RUST, alpha=SPAN_ALPHA, linewidth=0, label="first lesson"),
        Patch(color=BLUE, alpha=SPAN_ALPHA, linewidth=0, label="second lesson"),
    ]
    if len(seeds) > 1:  # one seed's curve lies under the mean, and has no key of its own
        handles.append(
            Line2D([], [], color=INK, linewidth=SEED_WIDTH, alpha=FAINT, label="one seed")
        )
    handles.append(Line2D([], [], color=INK, linewidth=LINE_WIDTH, label="mean over seeds"))
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.55, 0.055),
        ncols=len(handles),
        handlelength=1.6,
        columnspacing=1.2,
    )
    note(fig, vocabulary, seeds)
    return fig


def panel(axes, schedule: Schedule, runs) -> OverSeeds:
    """Draw one cell's runs on axes, and return the preference at the readout over seeds."""
    steps = schedule.evaluations
    shade_lessons(axes, schedule)
    held_line(axes)
    curves = [[preference_at(run, step).value for step in steps] for run in runs]
    for curve in curves:
        axes.plot(steps, curve, color=INK, linewidth=SEED_WIDTH, alpha=FAINT)
    means = [over_seeds(values).mean for values in zip(*curves, strict=True)]
    axes.plot(steps, means, color=INK, linewidth=LINE_WIDTH)
    axes.set_xlim(0, schedule.end)
    axes.locator_params(axis="x", nbins=3)
    axes.xaxis.set_major_formatter("{x:,.0f}")
    preference_axis(axes)
    plain_axes(axes)
    return over_seeds([preference_at(run, schedule.readout).value for run in runs])


def main(arguments=None) -> Path:
    given = command_line(__doc__, SEEDS, arguments)
    fig = draw(given.vocabulary, given.seeds, given.results)
    return write_figure(fig, given.out, NAME, given.vocabulary)


if __name__ == "__main__":
    main()
