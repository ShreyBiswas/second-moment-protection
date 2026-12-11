"""Does the ratio of the two lessons' write sizes predict which lesson holds?

The write ratio is how far the second lesson moves a taught row over how far the first lesson
moved it, simulated and measured. The simulated ratio follows one coordinate of one taught row
under Adam's full update, with each lesson's gradient on every second batch of the lesson and the
second lesson's opposite in sign. It applies to a run that started with Adam and whose only
changes lowered beta2 or scaled the loss during the second lesson. The measured ratio is read
from the run: for each taught row, the summed size of its weight change over the second lesson
over that over the first, and the median over the rows. The two are different numbers, and each
is compared only with a threshold fitted to its own kind.

This script trains nothing. It reads the runs the other scripts saved. The thresholds are fitted
on beta2_sweep.py's runs alone: the simulated one on its cells, each cell's simulated ratio
against its mean preference over seeds, and the measured one on its runs, one by one. The second
lesson is predicted to hold where the ratio is above the threshold, and it held where the
preference at the readout is below one half. The runs of gap_decides.py, remove_the_excess.py,
weaker_second_lesson.py and without_adam.py then test the two thresholds, source by source in
that order. What was done to a continuation is read from the changes its run records.

Three kinds of run are left out of the test and counted. A run with no changes that has the
seed, schedule and starting optimiser of one of the sweep's runs is that run up to the readout,
so it tests nothing: gap_decides.py's runs at first onset 1,500 and remove_the_excess.py's
untouched continuations, for the seeds the sweep has. A run with no changes that is the same as
one a source above has already tested is tested once: remove_the_excess.py's untouched
continuations are gap_decides.py's runs at first onset 1,500 up to the readout. A run whose
holdout accuracy at the readout is below the level statistics.TASK_LEVEL names does not show the
ordinary task, and its preference says nothing about the lessons. A test says how many cells or
runs each threshold predicts and in how many of them the second lesson held, since a threshold
that is right on outcomes all one way has shown nothing about the other.

Each source's table, with the holdout accuracy at the readout of every run, is saved under
results/write_ratio_law/, and so are the thresholds with the counts of their test and the digest
of the sweep's table they were fitted on, each in place of the one saved before; the table is
saved first, so a call that stops between the two leaves thresholds whose digest is not that of
the table saved. A source with no runs for the seeds given keeps the table an earlier
call saved, and its line says so; when that source is beta2_sweep.py, the thresholds fitted on
that table are kept with it, with the counts of their test, and the call has no threshold to
test. Run it once the runs it reads are saved:
    python experiments/write_ratio_law.py
    python experiments/write_ratio_law.py --vocabulary 4096 --seeds 0
"""

import hashlib
import json
import math
from collections.abc import Sequence

import numpy as np

from second_moment_protection.arguments import check_arguments, from_command_line
from second_moment_protection.results import (
    cell_of,
    label,
    load,
    save,
    save_table,
    saved,
    saved_runs,
)
from second_moment_protection.schedule import Schedule
from second_moment_protection.statistics import (
    TASK_LEVEL,
    Threshold,
    holdout_accuracy_at,
    origin,
    over_seeds,
    preference_at,
    shows_the_task,
    threshold_predictions,
    write_ratio_threshold,
)
from second_moment_protection.task import FULL_VOCABULARY
from second_moment_protection.write_ratio import measured, simulated

NAME = "write_ratio_law"  # tables are saved under results/write_ratio_law/
SWEEP = "beta2_sweep"  # the thresholds are fitted on its runs
# the thresholds are tested on the runs of these, in this order
OTHERS = ("gap_decides", "remove_the_excess", "weaker_second_lesson", "without_adam")
SEEDS = (0, 1, 2, 3, 4, 5)
# the two kinds of threshold, and what each is tested on
KINDS = {"simulated": "cell", "measured": "run"}
# why a run is left out of the test, in the order the reasons are tried
LEFT_OUT = {
    "fitted": f"the same as {SWEEP}'s up to the readout",
    "tested above": "the same as a run tested above",
    "no task": (
        f"not showing the task at the readout (a holdout accuracy below {TASK_LEVEL}, or none)"
    ),
}


def main(vocabulary: int = FULL_VOCABULARY, seeds: Sequence[int] = SEEDS) -> None:
    check_arguments(vocabulary, seeds, SEEDS)
    print(
        f"The write ratio at vocabulary {vocabulary:,}, seeds"
        f" {', '.join(str(seed) for seed in seeds)}: the second lesson's write over the first's."
        " Preference and measured ratio: the mean over seeds [lowest, highest]."
    )
    sweep = read(SWEEP, vocabulary, seeds)
    keep = False  # whether the thresholds an earlier call saved are kept
    fitted_on = None  # the digest of the sweep's table the thresholds are fitted on
    if sweep:
        fitted_on = digest(load(NAME, vocabulary=vocabulary, table=SWEEP))
        # the sweep's own runs, on which no other script's run can test the thresholds
        fitted = [row["origin"] for runs in sweep.values() for row in runs if row["origin"]]
        thresholds = {
            "simulated": write_ratio_threshold(
                [runs[0]["simulated"] for runs in sweep.values()],
                [over_seeds([row["preference"] for row in runs]).mean for runs in sweep.values()],
            ),
            "measured": write_ratio_threshold(
                [row["measured"] for runs in sweep.values() for row in runs],
                [row["preference"] for runs in sweep.values() for row in runs],
            ),
        }
        for kind, threshold in thresholds.items():
            if math.isnan(threshold.value):
                print(
                    f"no {kind} threshold: the outcomes of the {threshold.cells} {KINDS[kind]}s"
                    f" of {SWEEP} are all one way, or fewer than two of their ratios differ;"
                    f" {threshold.left_out} left out"
                )
            else:
                print(
                    f"the {kind} threshold is {threshold.value:.3f}, fitted on {threshold.cells}"
                    f" {KINDS[kind]}s of {SWEEP}: {threshold.errors} on the wrong side,"
                    f" {threshold.left_out} left out"
                )
    else:
        fitted, thresholds = [], {"simulated": None, "measured": None}
        line = f"no threshold: {SWEEP} has no runs saved at vocabulary {vocabulary:,}"
        # the sweep's table of an earlier call is kept, and so are the thresholds fitted on it
        keep = saved(NAME, vocabulary=vocabulary, table=SWEEP)
        if keep:
            line += " for these seeds; the thresholds an earlier call saved are kept"
        print(line)
    # the origins of the runs with no changes tested so far, each of which a later source leaves
    # out
    tested = []
    counts = {}
    for source in OTHERS:
        cells = read(source, vocabulary, seeds)
        text, counts[source] = against_thresholds(cells, thresholds, fitted, tested)
        if cells:
            print(f"  against the thresholds: {text}")
    if not keep:
        save_thresholds(vocabulary, thresholds, counts, fitted_on)


def digest(table: dict) -> str:
    """What tells one saved table from another: the sha256, in hex, of the table's columns, each
    as the list of its values, written as JSON with the columns sorted by name. The entries "key"
    and "provenance" that `load` adds play no part. figures/style.py's table_digest is the same,
    so that a figure can check that the thresholds it draws were fitted on the table it draws."""
    columns = {
        name: values.tolist() for name, values in table.items() if name not in ("key", "provenance")
    }
    return hashlib.sha256(json.dumps(columns, sort_keys=True).encode("utf-8")).hexdigest()


def read(source: str, vocabulary: int, seeds: Sequence[int]) -> dict[tuple, list[dict]]:
    """The rows of `source`'s saved runs at `vocabulary` whose seed is among `seeds`, grouped by
    cell; the source's table saved and printed. Each row also holds `origin`, which is not saved:
    the origin of a run with no changes, which is the same run, up to its readout, as any other
    such run of that origin, whichever script saved it; None for a run with changes. Empty, after
    one line, when no run is saved."""
    cells = {}
    for key, run in saved_runs(source, seeds=seeds, vocabulary=vocabulary):
        readout = Schedule(**run.schedule).readout
        preference = preference_at(run, readout)
        cells.setdefault(cell_of(key), []).append(
            {
                **{name: value for name, value in key.items() if name != "vocabulary"},
                "preference": preference.value,
                "decisive_share": preference.decisive_share,
                "holdout_accuracy": holdout_accuracy_at(run, readout),
                "measured": measured(run),
                "simulated": simulated(run),
                "origin": None if run.changes else origin(run),
            }
        )
    rows = [
        {name: value for name, value in row.items() if name != "origin"}
        for runs in cells.values()
        for row in runs
    ]
    # saves the table and says how many runs it holds, or that none are saved and an earlier
    # table is kept
    print(save_table(NAME, source, rows, vocabulary=vocabulary))
    for cell, runs in cells.items():
        ratio = runs[0]["simulated"]
        print(
            f"  {label(cell)}; seeds {', '.join(str(row['seed']) for row in runs)}:"
            f" preference {over_seeds([row['preference'] for row in runs]).spread()},"
            f" measured ratio {over_seeds([row['measured'] for row in runs]).spread()},"
            f" simulated {'does not apply' if math.isnan(ratio) else f'{ratio:.3f}'}"
        )
    return cells


def against_thresholds(
    cells: dict[tuple, list[dict]],
    thresholds: dict[str, Threshold | None],
    fitted: list[dict],
    tested: list[dict],
) -> tuple[str, dict]:
    """How the two thresholds do on one source's runs: the text of its line, and the counts,
    {"simulated": Predictions or None, "measured": Predictions or None, "left_out": {reason:
    runs}}, with a kind None when its threshold is missing or NaN.

    A run is left out for the first of the reasons of LEFT_OUT that holds: its origin is among
    `fitted`, the origins of the sweep's runs; its origin is among `tested`; it does not show the
    task at the readout. Every other run is kept for the test, and the origin of each that has
    one is added to `tested` when a threshold tests the run (`tested_by_a_threshold`). The
    simulated threshold is tested on each cell's simulated ratio and the mean preference of the
    cell's runs that are kept; the measured one on each kept run's measured ratio and
    preference. A ratio or a preference that is NaN is not tested. With no threshold to test,
    nothing is left out or tested."""
    left_out = dict.fromkeys(LEFT_OUT, 0)
    counts = {kind: None for kind in KINDS} | {"left_out": left_out}
    # the value of each threshold there is to test
    usable = {
        kind: threshold.value
        for kind, threshold in thresholds.items()
        if threshold is not None and not math.isnan(threshold.value)
    }
    if not usable:
        return "; ".join(f"no {kind} threshold to test" for kind in KINDS), counts
    kept = {}
    for cell, runs in cells.items():
        for row in runs:
            if row["origin"] is not None and row["origin"] in fitted:
                left_out["fitted"] += 1
            elif row["origin"] is not None and row["origin"] in tested:
                left_out["tested above"] += 1
            elif not shows_the_task(row["holdout_accuracy"]):
                left_out["no task"] += 1
            else:
                kept.setdefault(cell, []).append(row)
                if row["origin"] is not None and tested_by_a_threshold(row, kept[cell][0], usable):
                    tested.append(row["origin"])
    parts = []
    for kind, unit in KINDS.items():
        if kind not in usable:
            parts.append(f"no {kind} threshold to test")
            continue
        if kind == "simulated":
            pairs = [
                (runs[0]["simulated"], over_seeds([row["preference"] for row in runs]).mean)
                for runs in kept.values()
            ]
            # every cell of the source, left out or not, to say whether any has a ratio
            ratios = [runs[0][kind] for runs in cells.values()]
        else:
            pairs = [(row["measured"], row["preference"]) for runs in kept.values() for row in runs]
            ratios = [row[kind] for runs in cells.values() for row in runs]
        found = threshold_predictions(
            [ratio for ratio, _ in pairs], [value for _, value in pairs], usable[kind]
        )
        counts[kind] = found
        if found.tested:
            parts.append(
                f"the {kind} threshold predicts {found.right} of {found.tested} {unit}s"
                f" (the second lesson held in {found.held} of them)"
            )
        elif all(math.isnan(ratio) for ratio in ratios):
            parts.append(f"no {unit} has a {kind} ratio")
        else:
            parts.append(f"no {unit} with a {kind} ratio is left to test")
    reasons = [
        f"{left_out[reason]} {text}" for reason, text in LEFT_OUT.items() if left_out[reason]
    ]
    if reasons:
        parts.append("runs left out: " + ", ".join(reasons))
    return "; ".join(parts), counts


def tested_by_a_threshold(row: dict, first: dict, usable: dict[str, float]) -> bool:
    """Whether a threshold of `usable` tests the run of `row`, one kept for the test: the run has a
    preference and, for one of those thresholds, a ratio. The simulated threshold is tested on the
    simulated ratio of `first`, the first run kept in the cell, and the measured one on the run's
    own measured ratio."""
    ratios = {"simulated": first["simulated"], "measured": row["measured"]}
    return not math.isnan(row["preference"]) and any(
        not math.isnan(ratios[kind]) for kind in usable
    )


def save_thresholds(
    vocabulary: int,
    thresholds: dict[str, Threshold | None],
    counts: dict[str, dict],
    fitted_on: str | None,
) -> None:
    """Saves the two thresholds in place of those saved before, each as float64 [value, errors,
    cells, left out], all NaN when there is none; and for each source of OTHERS the counts of
    their test: "<source>_simulated" and "<source>_measured", float64 [tested, right, held], all
    NaN where that threshold was not tested, and "<source>_left_out", int64, the runs left out for
    each reason of LEFT_OUT, in its order. When the thresholds were fitted on the sweep's table,
    "fitted_on" holds `fitted_on`, the digest of that table, as an array of one str."""
    arrays = {
        kind: np.full(4, np.nan) if threshold is None else np.array(threshold, dtype=np.float64)
        for kind, threshold in thresholds.items()
    }
    if fitted_on is not None:
        arrays["fitted_on"] = np.array([fitted_on])
    for source, found in counts.items():
        for kind in KINDS:
            arrays[f"{source}_{kind}"] = (
                np.full(3, np.nan) if found[kind] is None else np.array(found[kind], np.float64)
            )
        arrays[f"{source}_left_out"] = np.array(list(found["left_out"].values()), dtype=np.int64)
    save(NAME, vocabulary=vocabulary, table="thresholds", replace=True, **arrays)


if __name__ == "__main__":
    vocabulary, seeds = from_command_line(__doc__, SEEDS)
    main(vocabulary, seeds)
