"""The second moment at every step of one short-gap episode: the taught rows' median, untouched
and with the cap at the second onset, against the ordinary rows' 5th to 95th percentile and
median, with both lessons shaded. It reads two continuations of the first seed given, which
experiments/remove_the_excess.py saves.

    python figures/second_moment_over_one_episode.py [--vocabulary V] [--seeds S [S ...]]
        [--results FOLDER] [--out FOLDER]
"""

import math
from pathlib import Path

import numpy as np

from second_moment_protection.moments import SUMMARY_COLUMNS
from second_moment_protection.schedule import Schedule
from second_moment_protection.statistics import preference_at
from second_moment_protection.task import FULL_VOCABULARY
from second_moment_protection.training import adam
from style import (
    BAND_ALPHA,
    GREY,
    INK,
    LINE_WIDTH,
    MARKER_SIZE,
    RUST,
    THIN_WIDTH,
    Figure,
    Needed,
    command_line,
    figure,
    load_runs,
    note,
    number,
    plain_axes,
    shade_lessons,
    write_figure,
)

NAME = "second_moment_over_one_episode"  # the file it writes
SEEDS = (0, 1, 2, 3, 4, 5)  # the seeds of remove_the_excess.py; the first one given is drawn
FIRST_ONSET = 1500
GAP = 300  # the short gap
CONDITIONS = ("untouched", "cap")
OPTIMISER = adam()  # the optimiser of the run each continuation starts from
WIDTH, HEIGHT = 4.5, 2.4  # inches: 1,350 by 720 pixels


def needed(vocabulary: int, seeds) -> list[Needed]:
    """The two continuations the script reads, both of the first seed given: untouched, then
    capped."""
    return [
        Needed(
            "remove_the_excess",
            dict(vocabulary=vocabulary, seed=seeds[0], gap=GAP, condition=condition),
            Schedule(FIRST_ONSET, GAP),
            OPTIMISER,
        )
        for condition in CONDITIONS
    ]


def draw(vocabulary: int = FULL_VOCABULARY, seeds=SEEDS, root: Path | None = None) -> Figure:
    """The figure, built from the runs saved under root."""
    untouched, capped = load_runs(needed(vocabulary, seeds), root)
    schedule = Schedule(FIRST_ONSET, GAP)
    onset = schedule.second_lesson.onset
    fig = figure(WIDTH, HEIGHT)
    axes = fig.add_axes((0.125, 0.44, 0.855, 0.53))
    axes.set_yscale("log")
    shade_lessons(axes, schedule)
    # row s of a record is the record after s updates; a run that diverged has fewer rows, so each
    # run's traces take their steps from its own record
    steps = np.arange(len(untouched.second_moment))
    record = untouched.second_moment
    axes.fill_between(
        steps,
        record[:, SUMMARY_COLUMNS.index("ordinary_p5")],
        record[:, SUMMARY_COLUMNS.index("ordinary_p95")],
        color=GREY,
        alpha=BAND_ALPHA,
        linewidth=0,
        label="ordinary rows, 5th to 95th percentile",
    )
    axes.plot(
        steps,
        record[:, SUMMARY_COLUMNS.index("ordinary_median")],
        color=GREY,
        linewidth=THIN_WIDTH,
        label="ordinary rows, median",
    )
    axes.plot(
        steps,
        above_zero(record[:, SUMMARY_COLUMNS.index("taught_median")]),
        color=RUST,
        linewidth=LINE_WIDTH,
        label=f"taught rows, untouched ({readout_text(untouched, schedule)})",
    )
    # the record of the onset is taken before the cap acts, so the capped trace falls at the
    # next step; the dot is the level the cap left, from the cap's own note
    axes.plot(
        np.arange(onset, len(capped.second_moment)),
        above_zero(capped.second_moment[onset:, SUMMARY_COLUMNS.index("taught_median")]),
        color=INK,
        linewidth=LINE_WIDTH,
        label=f"taught rows, capped at the second onset ({readout_text(capped, schedule)})",
    )
    (cap,) = [change for change in capped.changes if change["change"] == "cap_second_moment"]
    axes.plot(
        [onset],
        [cap["taught_median_after"]],
        linestyle="none",
        marker="o",
        markersize=MARKER_SIZE,
        color=INK,
    )
    axes.set_xlim(0, schedule.readout)
    axes.xaxis.set_major_formatter("{x:,.0f}")
    axes.set_xlabel("step")
    axes.set_ylabel("second moment, row mean")
    plain_axes(axes)
    fig.legend(loc="lower left", bbox_to_anchor=(0.09, 0.04))
    note(fig, vocabulary, seeds[:1])
    return fig


def above_zero(values: np.ndarray) -> np.ndarray:
    """values with NaN in place of every value that is not above 0, which a log axis cannot show,
    as a new array: the run's own is left as it is."""
    return np.where(values > 0, values, np.nan)


def readout_text(run, schedule: Schedule) -> str:
    """ "readout 0.750", the first lesson's preference at the readout of run, or "no readout" for
    a run that diverged before it."""
    value = preference_at(run, schedule.readout).value
    return "no readout" if math.isnan(value) else f"readout {number(value, 3)}"


def main(arguments=None) -> Path:
    given = command_line(__doc__, SEEDS, arguments)
    fig = draw(given.vocabulary, given.seeds, given.results)
    return write_figure(fig, given.out, NAME, given.vocabulary)


if __name__ == "__main__":
    main()
