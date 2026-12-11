"""How much excess second moment do the taught rows carry, and does it decay at the rate beta2 sets?

This script trains nothing. It reads the runs that gap_decides.py, remove_the_excess.py and
beta2_sweep.py saved, through the summary of Adam's second moment that a run records after every
update. The excess is the taught rows' median row mean of the embedding's second moment minus the
ordinary rows' median. It is read at each lesson's exit, at the second lesson's onset, when the
second lesson arrives, and at the readout. The taught rows' median over the ordinary rows' median
is printed beside the excess at the second onset, with three significant figures; at beta2 0.99
and a long gap both medians have decayed to almost nothing, and the multiple is a ratio of two
numbers near zero.

The decay is fitted as a rate per step, minus the slope of the logarithm of the excess, over a
window in which the taught rows are not in a lesson: from the first lesson's exit to the second
lesson's onset, and from the second lesson's exit to the readout. Each fit is printed with the
window's length, as the time constant of the mean rate over the seeds, its inverse, when that
rate is above 0, and otherwise with the words that the excess rose. Rates are averaged, not time
constants: a mean of inverses is ruled by the rate nearest zero and changes sign with it. A row's
second moment that receives no gradient decays with the time constant -1 / ln(beta2), 999.5 steps
at beta2 0.999. At a small vocabulary ordinary examples still train the taught rows inside the
windows, so the excess decays more slowly there, and in a short window it can rise. A window in
which the excess is not above 0, as can happen at beta2 0.99, has no rate.

A continuation's summary at the second onset is recorded before its changes act, so it shows the
same excess under every condition of remove_the_excess.py. The excess just after the cap, the
zero or a reset is read from what the change noted.

The first lesson can also raise the second moment of other parameters, which the cap and the zero
do not touch. A run records the mean second moment of every parameter tensor at the onsets and
exits of both lessons, which shows how much. For each cell one line gives, over the tensors other
than the embedding, each tensor's mean second moment at the second onset over the same at the
first onset, averaged over the seeds: the median over the tensors, and the largest with its name.

The last lines give, for each beta2, the mean rate between the lessons, its time constant when the
mean is above 0, and in how many runs the excess rose, or that no run read has a rate between the
lessons. Runs of one seed, schedule and starting optimiser are the same run up to the second
onset, whichever script saved them, so each counts once in that mean.

Each source's table is saved under results/excess_and_decay/, in place of the one saved before. A
source with no runs for the seeds given keeps the table an earlier call saved, and its line says
so. Run it once the runs it reads are saved:
    python experiments/excess_and_decay.py
    python experiments/excess_and_decay.py --vocabulary 4096 --seeds 0
"""

import math
from collections.abc import Sequence

import numpy as np

from second_moment_protection.arguments import check_arguments, from_command_line
from second_moment_protection.results import cell_of, label, save_table, saved_runs
from second_moment_protection.schedule import Schedule
from second_moment_protection.statistics import (
    beta2_time_constant,
    decay,
    decay_time_constant,
    excess,
    excess_after_change,
    origin,
    over_seeds,
    taught_multiple,
)
from second_moment_protection.task import FULL_VOCABULARY
from second_moment_protection.training import MARKS

NAME = "excess_and_decay"  # tables are saved under results/excess_and_decay/
SOURCES = ("gap_decides", "remove_the_excess", "beta2_sweep")  # the scripts whose runs are read
SEEDS = (0, 1, 2, 3, 4, 5)
STEPS = ("first_exit", "second_onset", "second_exit", "readout")  # where the excess is read
EMBEDDING = "token_embedding.weight"  # the parameter whose taught rows hold the excess
# the rows of a run's record of every parameter at the two onsets
FIRST_ONSET, SECOND_ONSET = MARKS.index("first_onset"), MARKS.index("second_onset")


def main(vocabulary: int = FULL_VOCABULARY, seeds: Sequence[int] = SEEDS) -> None:
    check_arguments(vocabulary, seeds, SEEDS)
    print(
        f"The taught rows' excess second moment at vocabulary {vocabulary:,}, seeds"
        f" {', '.join(str(seed) for seed in seeds)}: the mean over seeds [lowest, highest], and"
        " how many seeds have no value."
    )
    # beta2: the rate between the lessons of each different run read. Runs of one origin are the
    # same run up to the second onset, and the first of them read is the one counted.
    rates, counted = {}, []
    for source in SOURCES:
        rows, cells, growths = [], {}, {}
        for key, run in saved_runs(source, seeds=seeds, vocabulary=vocabulary):
            row = row_of(key, run)
            rows.append(row)
            cells.setdefault(cell_of(key), []).append(row)
            growths.setdefault(cell_of(key), []).append(growth(run))
            # a run that started with SGD has no beta2
            if not math.isnan(row["beta2"]) and origin(run) not in counted:
                counted.append(origin(run))
                rates.setdefault(row["beta2"], []).append(row["rate"])
        # saves the table and says how many runs it holds, or that none are saved and an
        # earlier table is kept
        print(save_table(NAME, source, rows, vocabulary=vocabulary))
        for cell, runs in cells.items():
            print(f"  {label(cell)}; seeds {', '.join(str(row['seed']) for row in runs)}")
            line = (
                f"    excess at the second onset {spread_of(runs, 'excess_second_onset', '.3g')};"
                f" taught over ordinary there {spread_of(runs, 'multiple_second_onset', '.3g')}"
            )
            if any(not math.isnan(row["excess_after_change"]) for row in runs):
                line += f"; just after the change {spread_of(runs, 'excess_after_change', '.3g')}"
            print(line)
            print(
                f"    between the lessons, {fit_of(runs, '')};"
                f" expected {runs[0]['expected_time_constant']:.4g}"
            )
            print(f"    after the second lesson, {fit_of(runs, '_after')}")
            print(
                "    mean second moment of the other parameters, second onset over first onset:"
                f" {other_parameters(growths[cell])}"
            )
    for beta2, different in sorted(rates.items()):
        found = over_seeds(different)
        expected = f"expected {beta2_time_constant(beta2):.4g}"
        if found.counted == 0:
            print(
                f"beta2 {beta2}: no run read has a rate between the lessons, so the time constant"
                f" is not defined; {expected}"
            )
            continue
        rose = sum(rate < 0 for rate in different)
        if found.mean > 0:
            inverse = f"a time constant of {1 / found.mean:.4g}"
        else:
            inverse = "so the time constant is not defined"
        print(
            f"beta2 {beta2}: the mean rate between the lessons over the {found.counted} of"
            f" {found.seeds} different runs read that have one is {found.mean:.3g} per step,"
            f" {inverse}; the excess rose in {rose} of them; {expected}"
        )


def row_of(key: dict, run) -> dict:
    """The values of one run that its source's table holds: its key values but the vocabulary,
    then what is read from its records."""
    schedule = Schedule(**run.schedule)
    first, second = schedule.first_lesson, schedule.second_lesson
    steps = dict(zip(STEPS, (first.exit, second.onset, second.exit, schedule.readout)))
    excesses, multiples = excess(run), taught_multiple(run)
    between, after = decay(run), decay(run, after="second lesson")
    beta2 = float(run.optimiser.get("beta2", math.nan))  # the beta2 the run started with
    return {
        **{name: value for name, value in key.items() if name != "vocabulary"},
        "beta2": beta2,
        **steps,
        **{f"excess_{name}": at(excesses, step) for name, step in steps.items()},
        "multiple_second_onset": at(multiples, steps["second_onset"]),
        "excess_after_change": excess_after_change(run),
        "rate": between.rate,
        "rate_after": after.rate,
        "window": between.steps,
        "window_after": after.steps,
        # NaN where the rate is not above 0
        "time_constant": decay_time_constant(run),
        "time_constant_after": decay_time_constant(run, after="second lesson"),
        "expected_time_constant": math.nan if math.isnan(beta2) else beta2_time_constant(beta2),
    }


def growth(run) -> dict[str, float]:
    """For each parameter tensor of `run` but the embedding, by name, its mean second moment at
    the second onset over the same at the first onset: what the first lesson left there. NaN where
    either is missing or the first is not above 0."""
    record = np.asarray(run.parameter_second_moment, dtype=np.float64)
    first, second = record[FIRST_ONSET], record[SECOND_ONSET]
    ratios = np.full(first.shape, math.nan)
    # a comparison with NaN is False, so nothing is divided by NaN or 0 and no warning is raised
    np.divide(second, first, out=ratios, where=first > 0)
    return {
        name: float(ratio)
        for name, ratio in zip(run.parameter_names, ratios, strict=True)
        if name != EMBEDDING
    }


def other_parameters(growths: list[dict[str, float]]) -> str:
    """The median and the largest, over the parameter tensors, of the ratios `growth` gives for
    the runs of a cell, each tensor's ratio the mean over the runs that have one, with the name of
    the largest; "not recorded" when no tensor has one."""
    means = {name: over_seeds([each[name] for each in growths]).mean for name in growths[0]}
    kept = {name: mean for name, mean in means.items() if not math.isnan(mean)}
    if not kept:
        return "not recorded"
    largest = max(kept, key=kept.get)
    median = float(np.median(list(kept.values())))
    return f"median {median:.3g}, largest {kept[largest]:.3g} ({largest})"


def at(values: np.ndarray, step: int) -> float:
    """values[step], or NaN past the end of the run."""
    return float(values[step]) if step < len(values) else math.nan


def fit_of(rows: list[dict], window: str) -> str:
    """The fit of one window over the runs of a cell, `window` being "" for the window between
    the lessons and "_after" for the one after the second lesson: the window's length; the time
    constant of the mean rate over the seeds when that rate is above 0, or what the excess did
    instead; the rate, as the mean over seeds [lowest, highest]; and how many seeds rose, when
    not all did, and how many have no rate."""
    values = [row[f"rate{window}"] for row in rows]
    rates = over_seeds(values)
    length = rows[0][f"window{window}"]
    text = f"over {length:,} {'step' if length == 1 else 'steps'}: "
    if rates.counted == 0:
        text += "no rate"
    else:
        if rates.mean > 0:
            text += f"time constant {1 / rates.mean:.4g}"
        elif rates.mean < 0:
            text += "the excess rose over the window"
        else:
            text += "the excess was flat over the window"
        text += f", rate {rates.spread('.3g')}"
    notes = []
    rose = sum(rate < 0 for rate in values)
    if 0 < rose < rates.counted:
        notes.append(f"{rose} of {rates.counted} rose")
    if rates.counted < rates.seeds:
        notes.append(f"{rates.seeds - rates.counted} without")
    if notes:
        text += f" ({', '.join(notes)})"
    return text


def spread_of(rows: list[dict], name: str, form: str) -> str:
    """The mean over seeds of one value, then the lowest and the highest, and how many seeds have
    no value."""
    values = over_seeds([row[name] for row in rows])
    text = values.spread(form)
    if values.counted < values.seeds:
        text += f" ({values.seeds - values.counted} without)"
    return text


if __name__ == "__main__":
    vocabulary, seeds = from_command_line(__doc__, SEEDS)
    main(vocabulary, seeds)
