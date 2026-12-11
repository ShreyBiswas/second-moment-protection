import math
import shlex
import shutil

import numpy as np
import pytest
from matplotlib.colors import same_color

import decay_of_the_excess
import readout_by_gap
import readout_by_write_ratio
from second_moment_protection.results import RESULTS_VARIABLE, load, save, save_table
from second_moment_protection.schedule import LESSON_STEPS
from second_moment_protection.task import FULL_VOCABULARY
from style import (
    BAND_ALPHA,
    BETA2,
    FAINT,
    INK,
    MARKER_SIZE,
    RULE,
    SEED_MARKER_SIZE,
    table_digest,
)
from tests.drawing import assert_clear_of_the_axes, crossings, png_size, saved_run
from tests.small import experiment, synthetic_run

pytestmark = pytest.mark.filterwarnings("error")

VOCABULARY = 256
SEEDS = (0, 2)
ANSWERS = 2240  # probe rows: k answers naming the first lesson's class give a preference k / 2240
# Hand-made readouts of the two seeds at each gap run with standard lessons, every one different.
# The mean of beta2 0.99 stays below one half; that of 0.999 falls through it between 1,500 and
# 2,200, and that of 0.9999 between 700 and 1,500.
READOUTS = {
    0.99: {
        160: (0.450, 0.400),
        200: (0.375, 0.300),
        250: (0.275, 0.200),
        300: (0.175, 0.125),
        3000: (0.075, 0.025),
    },
    0.999: {
        300: (0.975, 0.925),
        450: (0.950, 0.875),
        700: (0.850, 0.775),
        1000: (0.825, 0.725),
        1500: (0.675, 0.625),
        2200: (0.475, 0.425),
        3000: (0.225, 0.150),
    },
    0.9999: {300: (1.000, 0.900), 700: (0.800, 0.700), 1500: (0.550, 0.350), 3000: (0.250, 0.100)},
}
# the cells with lessons four times as long, saved too, which the curves against the gap leave out
LONG = {0.999: (0.600, 0.575), 0.9999: (0.325, 0.050)}
# where each mean falls through one half, interpolated in ln(gap) between the gaps that bracket it
CROSSINGS = {
    0.999: math.exp(math.log(1500) + (0.65 - 0.5) / (0.65 - 0.45) * math.log(2200 / 1500)),
    0.9999: math.exp(math.log(700) + (0.75 - 0.5) / (0.75 - 0.45) * math.log(1500 / 700)),
}
LEGEND = [
    "beta2 0.99: one half not bracketed",
    "beta2 0.999: one half at gap 1,999",
    "beta2 0.9999: one half at gap 1,321",
]
EXPECTED = {0.99: 100.0, 0.999: 1000.0, 0.9999: 10000.0}  # hand-made, not -1 / ln(beta2)
# rows of the hand-made tables, counted in the order the scripts ask for them, whose value is NaN
NO_TIME = {24, 25, 26}  # time_constant: beta2 0.9999, gap 300, both seeds, and gap 700, seed 0
NO_TIME_AFTER = {27}  # time_constant_after: beta2 0.9999, gap 700, seed 2
NO_PREFERENCE = 29  # preference: beta2 0.9999, gap 1,500, seed 2
THRESHOLDS = {"simulated": np.array([0.6, 1, 18, 0]), "measured": np.array([0.9, 2, 36, 0])}


def time_constant(row, beta2):
    return math.nan if row in NO_TIME else EXPECTED[beta2] + 10 * row


def time_constant_after(row, beta2):
    return math.nan if row in NO_TIME_AFTER else 2 * EXPECTED[beta2] - 10 * row


def preference(row):
    return math.nan if row == NO_PREFERENCE else 0.9 - 0.025 * row


def simulated(cell):
    return 0.4 + 0.05 * cell


def save_thresholds(root, thresholds, vocabulary=VOCABULARY):
    """Save thresholds as write_ratio_law.py does, with the digest of its table of the sweep
    saved in root, the table they are fitted on."""
    sweep = load("write_ratio_law", root=root, vocabulary=vocabulary, table="beta2_sweep")
    save(
        "write_ratio_law",
        root=root,
        vocabulary=vocabulary,
        table="thresholds",
        replace=True,
        fitted_on=np.array([table_digest(sweep)]),
        **thresholds,
    )


@pytest.fixture(scope="module")
def sweep(tmp_path_factory):
    """The runs of the sweep at seeds 0 and 2, saved once for the module: the 16 cells with
    standard lessons holding READOUTS, and the two with long lessons holding LONG. Every other
    evaluation reads one half, which no readout does."""
    root = tmp_path_factory.mktemp("results")
    for needed in decay_of_the_excess.needed(VOCABULARY, SEEDS):
        key = needed.key
        if key["lesson_steps"] == LESSON_STEPS:
            value = READOUTS[key["beta2"]][key["gap"]][SEEDS.index(key["seed"])]
        else:
            value = LONG[key["beta2"]][SEEDS.index(key["seed"])]
        saved_run(root, needed, {needed.schedule.readout: round(value * ANSWERS)})
    return root


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    """The tables of the sweep's 36 runs at seeds 0 and 2 that the two reading scripts save,
    by hand, each saved with its rows in reverse, and the thresholds."""
    root = tmp_path_factory.mktemp("results")
    decay, ratios = [], []
    for row, needed in enumerate(decay_of_the_excess.needed(VOCABULARY, SEEDS)):
        key = {name: value for name, value in needed.key.items() if name != "vocabulary"}
        beta2, cell = key["beta2"], row // 2
        times = (time_constant(row, beta2), time_constant_after(row, beta2))
        # a time constant is NaN where the rate is below 0: the excess rose
        rates = [-0.001 if math.isnan(time) else 1 / time for time in times]
        decay.append(
            key
            | {
                "expected_time_constant": EXPECTED[beta2],
                "time_constant": times[0],
                "time_constant_after": times[1],
                "rate": rates[0],
                "rate_after": rates[1],
            }
        )
        ratios.append(
            key
            | {
                "preference": preference(row),
                "simulated": simulated(cell),
                "measured": 2.0 + row / 10,
            }
        )
    save_table("excess_and_decay", "beta2_sweep", decay[::-1], vocabulary=VOCABULARY, root=root)
    save_table("write_ratio_law", "beta2_sweep", ratios[::-1], vocabulary=VOCABULARY, root=root)
    save_thresholds(root, THRESHOLDS)
    return root


def arguments(results, out, *seeds):
    return [
        "--vocabulary",
        "256",
        "--seeds",
        *map(str, seeds),
        "--results",
        str(results),
        "--out",
        str(out),
    ]


def lines_in(axes, colour, alpha=None):
    return [
        line
        for line in axes.get_lines()
        if same_color(line.get_color(), colour) and line.get_alpha() == alpha
    ]


def test_the_figures_read_the_sweep_under_its_keys():
    sweep = experiment("beta2_sweep")
    for script in (readout_by_gap, readout_by_write_ratio, decay_of_the_excess):
        assert (script.SEEDS, script.FIRST_ONSET, script.GAPS) == (
            sweep.SEEDS,
            sweep.FIRST_ONSET,
            sweep.GAPS,
        )
    for script in (readout_by_write_ratio, decay_of_the_excess):
        assert (script.LONG_LESSON_GAPS, script.CELLS) == (sweep.LONG_LESSON_GAPS, sweep.CELLS)
    # the curves against the gap draw the cells with standard lessons only
    standard = tuple(
        (beta2, schedule)
        for beta2, schedule in sweep.CELLS
        if schedule.lesson_steps == LESSON_STEPS
    )
    assert readout_by_gap.CELLS == standard and len(standard) == 16
    for script, cells in (
        (readout_by_gap, standard),
        (readout_by_write_ratio, sweep.CELLS),
        (decay_of_the_excess, sweep.CELLS),
    ):
        wanted = script.needed(VOCABULARY, SEEDS)
        assert [entry.key for entry in wanted] == [
            sweep.result_key(VOCABULARY, seed, beta2, schedule)
            for beta2, schedule in cells
            for seed in SEEDS
        ]
        assert [entry.schedule for entry in wanted] == [
            schedule for _, schedule in cells for _ in SEEDS
        ]
        assert [entry.optimiser.settings()["beta2"] for entry in wanted] == [
            beta2 for beta2, _ in cells for _ in SEEDS
        ]
        assert {entry.script for entry in wanted} == {"beta2_sweep"}


def test_the_readout_against_the_gap_one_curve_per_beta2(sweep):
    fig = readout_by_gap.draw(VOCABULARY, SEEDS, sweep)
    (axes,) = fig.axes
    assert axes.get_xscale() == "log" and axes.get_xlabel() == "gap between the lessons (updates)"
    assert axes.get_ylabel() == "first-lesson preference" and axes.get_ylim() == (-0.03, 1.03)
    (held,) = [line for line in axes.get_lines() if line.get_linestyle() == "--"]
    assert list(held.get_ydata()) == [0.5, 0.5]
    assert len(axes.collections) == 3
    for (beta2, readouts), band in zip(READOUTS.items(), axes.collections, strict=True):
        colour, marker = BETA2[beta2]
        gaps = list(readouts)
        # each seed's readout, as a faint point at its gap; the long lessons are not among them
        points = np.concatenate([line.get_xydata() for line in lines_in(axes, colour, FAINT)])
        assert points.tolist() == [
            [gap, value] for gap, values in readouts.items() for value in values
        ]
        assert all(
            line.get_marker() == marker and line.get_markersize() == SEED_MARKER_SIZE
            for line in lines_in(axes, colour, FAINT)
        )
        # the band from the lowest seed to the highest
        assert same_color(band.get_facecolor()[0][:3], colour) and band.get_alpha() == BAND_ALPHA
        corners = {tuple(vertex) for vertex in band.get_paths()[0].vertices}
        assert corners == {(gap, value) for gap, values in readouts.items() for value in values}
        # the mean over seeds, a line with markers, named in the legend
        (mean,) = [
            line for line in axes.get_lines() if line.get_label().startswith(f"beta2 {beta2}:")
        ]
        assert list(mean.get_xdata()) == gaps
        assert list(mean.get_ydata()) == pytest.approx(
            [sum(values) / 2 for values in readouts.values()]
        )
        assert same_color(mean.get_color(), colour) and (
            mean.get_marker(),
            mean.get_markersize(),
        ) == (marker, MARKER_SIZE)
        # where the mean falls through one half: a point edged in INK, at the crossing's gap
        found = [
            line for line in lines_in(axes, colour) if same_color(line.get_markeredgecolor(), INK)
        ]
        if beta2 in CROSSINGS:
            (crossing,) = found
            assert crossing.get_xydata()[0].tolist() == pytest.approx([CROSSINGS[beta2], 0.5])
        else:
            assert found == []
    # the time -1 / ln(beta2) is drawn only where it lies among the gaps: 999.5 for 0.999
    (dotted,) = [line for line in axes.get_lines() if line.get_linestyle() == ":"]
    assert list(dotted.get_xdata()) == pytest.approx([999.4999166249727] * 2)
    assert same_color(dotted.get_color(), BETA2[0.999][0])
    # after the three curves, the legend says what a band is, then names the dotted line
    assert [text.get_text() for text in fig.legends[0].get_texts()] == [
        *LEGEND,
        "band: lowest to highest seed",
        "dotted: the decay time beta2 0.999 sets",
    ]
    band, dotted = fig.legends[0].legend_handles[3:]
    assert same_color(band.get_facecolor()[:3], INK) and band.get_alpha() == BAND_ALPHA
    assert dotted.get_linestyle() == ":"
    assert [text.get_text() for text in fig.texts] == ["256 tokens per vocabulary, seeds 0, 2"]
    assert crossings(fig) == []
    assert_clear_of_the_axes(fig)


def test_a_seed_without_a_readout_is_left_out_of_the_mean_and_named(sweep, tmp_path, capsys):
    shutil.copytree(sweep, tmp_path / "results")
    (needed,) = [
        entry
        for entry in readout_by_gap.needed(VOCABULARY, SEEDS)
        if (entry.key["beta2"], entry.key["gap"], entry.key["seed"]) == (0.999, 450, 2)
    ]
    # this run diverged before its second lesson
    diverged = synthetic_run(
        needed.schedule,
        seed=2,
        vocabulary=VOCABULARY,
        optimiser=needed.optimiser,
        diverged_at=1700,
        steps=1700,
    )
    save("beta2_sweep", root=tmp_path / "results", replace=True, run=diverged, **needed.key)
    out = tmp_path / "drawn"
    path = readout_by_gap.main(arguments(tmp_path / "results", out, 0, 2))
    assert path == out / "readout_by_gap_vocabulary_256.png"
    assert capsys.readouterr().out.splitlines() == [
        "beta2 0.999, gap 450, lesson steps 156: 1 of 2 seeds have no readout",
        str(path),
    ]
    assert png_size(path) == (810, 660)  # 2.7 by 2.2 inches at 300 dots per inch
    fig = readout_by_gap.draw(VOCABULARY, SEEDS, tmp_path / "results")
    (axes,) = fig.axes
    # at gap 450 the mean, and the band from the lowest to the highest seed, are seed 0's alone
    (mean,) = [line for line in axes.get_lines() if line.get_label().startswith("beta2 0.999:")]
    at = list(READOUTS[0.999]).index(450)
    assert mean.get_ydata()[at] == READOUTS[0.999][450][0] == 0.950
    band = axes.collections[list(READOUTS).index(0.999)]
    assert {y for x, y in band.get_paths()[0].vertices if x == 450} == {0.950}
    # the other gaps keep the mean of both seeds, so the crossing between 1,500 and 2,200 stays
    others = [sum(values) / 2 for gap, values in READOUTS[0.999].items() if gap != 450]
    assert np.delete(mean.get_ydata(), at).tolist() == pytest.approx(others)
    (crossing,) = [
        line
        for line in lines_in(axes, BETA2[0.999][0])
        if same_color(line.get_markeredgecolor(), INK)
    ]
    assert crossing.get_xydata()[0].tolist() == pytest.approx([CROSSINGS[0.999], 0.5])


def test_without_the_sweep_the_curves_name_every_run_they_need(tmp_path):
    out = tmp_path / "drawn"
    with pytest.raises(SystemExit) as stopped:
        readout_by_gap.main(arguments(tmp_path, out, 1))
    lines = str(stopped.value).splitlines()
    assert lines[0] == f"this script needs 16 runs that are not saved in {tmp_path}:"
    assert (
        lines[1] == "  beta2_sweep: vocabulary 256, seed 1, beta2 0.99, gap 160, lesson steps 156"
    )
    assert (
        lines[16]
        == "  beta2_sweep: vocabulary 256, seed 1, beta2 0.9999, gap 3000, lesson steps 156"
    )
    assert lines[17:] == [
        "Run first:",
        f"  {RESULTS_VARIABLE}={shlex.quote(str(tmp_path))} python experiments/beta2_sweep.py"
        " --vocabulary 256 --seeds 1",
    ]
    assert not out.exists()


def test_the_readout_against_the_simulated_write_ratio_with_the_threshold(tables, tmp_path, capsys):
    out = tmp_path / "drawn"
    path = readout_by_write_ratio.main(arguments(tables, out, 0, 2))
    assert capsys.readouterr().out.splitlines() == [
        "beta2 0.9999, gap 1500, lesson steps 156: 1 of 2 seeds have no readout",
        str(path),
    ]
    assert path == out / "readout_by_write_ratio_vocabulary_256.png"
    assert png_size(path) == (810, 660)  # 2.7 by 2.2 inches at 300 dots per inch
    fig = readout_by_write_ratio.draw(VOCABULARY, SEEDS, tables)
    capsys.readouterr()
    (axes,) = fig.axes
    assert (
        axes.get_xlabel() == "simulated write ratio"
        and axes.get_ylabel() == "first-lesson preference"
    )
    # per cell, in the order of CELLS: each seed's preference, faint, at the cell's simulated ratio,
    # and the mean over seeds, open where the lessons are four times as long
    seeds = [line for line in axes.get_lines() if line.get_alpha() == FAINT]
    means = [
        line
        for line in axes.get_lines()
        if line.get_alpha() is None and line.get_markersize() == MARKER_SIZE
    ]
    assert len(seeds) == len(means) == 18
    for cell, (beta2, schedule) in enumerate(readout_by_write_ratio.CELLS):
        colour, marker = BETA2[beta2]
        values = [preference(2 * cell), preference(2 * cell + 1)]
        np.testing.assert_array_equal(
            seeds[cell].get_xydata(), [[simulated(cell), value] for value in values]
        )
        assert same_color(seeds[cell].get_color(), colour) and seeds[cell].get_marker() == marker
        assert seeds[cell].get_markersize() == SEED_MARKER_SIZE
        kept = [value for value in values if not math.isnan(value)]
        assert means[cell].get_xydata()[0].tolist() == pytest.approx(
            [simulated(cell), sum(kept) / len(kept)]
        )
        assert same_color(means[cell].get_color(), colour) and means[cell].get_marker() == marker
        # the seeds and the mean of a cell with lessons four times as long are open, the others
        # filled
        long = schedule.lesson_steps != LESSON_STEPS
        assert (means[cell].get_markerfacecolor() == "none") == long
        assert (seeds[cell].get_markerfacecolor() == "none") == long
    (threshold,) = [
        line
        for line in axes.get_lines()
        if same_color(line.get_color(), INK) and line.get_linestyle() == "--"
    ]
    assert list(threshold.get_xdata()) == [0.6, 0.6]  # the simulated threshold, not the measured
    assert [text.get_text() for text in fig.legends[0].get_texts()] == [
        "beta2 0.99",
        "beta2 0.999",
        "beta2 0.9999",
        "open: lessons four times as long",
        "threshold 0.600",
    ]
    assert crossings(fig) == []
    assert_clear_of_the_axes(fig)


def test_with_no_threshold_fitted_the_legend_says_so_and_no_line_is_drawn(tables, tmp_path):
    shutil.copytree(tables, tmp_path, dirs_exist_ok=True)
    save_thresholds(tmp_path, {kind: np.full(4, np.nan) for kind in THRESHOLDS})
    (axes,) = readout_by_write_ratio.draw(VOCABULARY, SEEDS, tmp_path).axes
    assert [
        line
        for line in axes.get_lines()
        if same_color(line.get_color(), INK) and line.get_linestyle() == "--"
    ] == []
    assert [text.get_text() for text in axes.figure.legends[0].get_texts()][
        -1
    ] == "no threshold fitted"


def test_a_table_saved_with_other_seeds_is_not_drawn(tables, tmp_path):
    out = tmp_path / "drawn"
    with pytest.raises(SystemExit) as stopped:
        readout_by_write_ratio.main(arguments(tables, out, 0))
    lines = str(stopped.value).splitlines()
    assert lines[0].startswith(
        f"this script needs one row for each of 18 runs of beta2_sweep in the table that"
        f" experiments/write_ratio_law.py saved in {tables}, and that table holds 36 rows of"
        " seeds 0, 2"
    )
    python = f"  {RESULTS_VARIABLE}={shlex.quote(str(tables))} python"
    assert lines[1:] == [
        "Draw with --seeds 0 2, or run first:",
        f"{python} experiments/beta2_sweep.py --vocabulary 256 --seeds 0",
        f"{python} experiments/write_ratio_law.py --vocabulary 256 --seeds 0",
    ]
    assert not out.exists()


def test_thresholds_fitted_on_another_table_are_not_drawn(tables, tmp_path):
    """The sweep's table saved again, every preference now 0.9, and the thresholds fitted on the
    first one kept: as when write_ratio_law.py stopped after saving the table and before saving
    the thresholds."""
    root = tmp_path / "results"
    shutil.copytree(tables, root)
    saved = load("write_ratio_law", root=root, vocabulary=VOCABULARY, table="beta2_sweep")
    names = [name for name in saved if name not in ("key", "provenance")]
    columns = zip(*(saved[name].tolist() for name in names), strict=True)
    rows = [dict(zip(names, values, strict=True)) | {"preference": 0.9} for values in columns]
    save_table("write_ratio_law", "beta2_sweep", rows, vocabulary=VOCABULARY, root=root)
    out = tmp_path / "drawn"
    with pytest.raises(SystemExit) as stopped:
        readout_by_write_ratio.main(arguments(root, out, 0, 2))
    assert str(stopped.value).splitlines() == [
        "this script needs the result that experiments/write_ratio_law.py saves under vocabulary"
        " 256, table thresholds, fitted on the table it saves of the runs of beta2_sweep, and the"
        f" one saved in {root} was not fitted on the table saved there",
        "Run first:",
        f"  {RESULTS_VARIABLE}={shlex.quote(str(root))} python experiments/write_ratio_law.py"
        " --vocabulary 256 --seeds 0 2",
    ]
    assert not out.exists()


def test_each_decay_time_against_the_time_beta2_sets(tables, tmp_path, capsys):
    out = tmp_path / "drawn"
    path = decay_of_the_excess.main(arguments(tables, out, 0, 2))
    assert capsys.readouterr().out == f"{path}\n"
    assert path == out / "decay_of_the_excess_vocabulary_256.png"
    assert png_size(path) == (810, 720)  # 2.7 by 2.4 inches at 300 dots per inch
    fig = decay_of_the_excess.draw(VOCABULARY, SEEDS, tables)
    (axes,) = fig.axes
    assert (axes.get_xscale(), axes.get_yscale()) == ("log", "log")
    assert axes.get_xlabel() == "decay time beta2 sets (updates)"
    assert axes.get_ylabel() == "decay time measured (updates)"
    # the beta2 of each row of the tables
    cells = [beta2 for beta2, _ in decay_of_the_excess.CELLS for _ in SEEDS]
    for beta2, (colour, marker) in BETA2.items():
        filled, empty = lines_in(axes, colour, FAINT)
        # one point per row of this beta2 that has a time, at the column expected_time_constant
        between = [
            [EXPECTED[beta2], time_constant(row, beta2)]
            for row, b in enumerate(cells)
            if b == beta2 and row not in NO_TIME
        ]
        after = [
            [EXPECTED[beta2], time_constant_after(row, beta2)]
            for row, b in enumerate(cells)
            if b == beta2 and row not in NO_TIME_AFTER
        ]
        assert filled.get_xydata().tolist() == between and empty.get_xydata().tolist() == after
        # on the image the filled points sit left of the time beta2 sets and the open ones right,
        # far enough apart that the two windows' points of one row do not cover each other; the
        # values stay the saved ones
        apart = decay_of_the_excess.APART
        assert 2 * apart >= SEED_MARKER_SIZE
        for line, side in ((filled, -1), (empty, 1)):
            values = line.get_xydata()
            shifted = line.get_transform().transform(values) - axes.transData.transform(values)
            np.testing.assert_allclose(shifted, [[side * apart / 72 * fig.dpi, 0]] * len(values))
        assert (
            same_color(filled.get_markerfacecolor(), colour)
            and empty.get_markerfacecolor() == "none"
        )
        assert filled.get_marker() == empty.get_marker() == marker
    assert [text.get_text() for text in fig.legends[0].get_texts()] == [
        "between the lessons (33 of 36 runs)",
        "after the second lesson (35 of 36 runs)",
    ]
    # equal limits on both axes, beyond the smallest and the largest time; the identity line
    # the smallest time drawn is the expected time of beta2 0.99; the largest is row 24's after
    limits = (100.0 / decay_of_the_excess.MARGIN, 19760.0 * decay_of_the_excess.MARGIN)
    assert axes.get_xlim() == pytest.approx(limits) and axes.get_ylim() == axes.get_xlim()
    (identity,) = lines_in(axes, RULE)
    assert identity.get_xydata().ravel().tolist() == pytest.approx(
        [limits[0]] * 2 + [limits[1]] * 2
    )
    assert crossings(fig) == []
    assert_clear_of_the_axes(fig)


def test_without_the_table_the_decay_names_the_scripts_to_run(sweep, tmp_path):
    shutil.copytree(sweep, tmp_path / "results")
    out = tmp_path / "drawn"
    with pytest.raises(SystemExit) as stopped:
        decay_of_the_excess.main(arguments(tmp_path / "results", out, 0, 2))
    folder = tmp_path / "results"
    # the sweep's runs are saved, so the one command is the reading script's
    assert str(stopped.value).splitlines() == [
        f"this script needs the table that experiments/excess_and_decay.py saves of the runs of"
        f" beta2_sweep, and none is saved at vocabulary 256 in {folder}",
        "Run first:",
        f"  {RESULTS_VARIABLE}={shlex.quote(str(folder))} python experiments/excess_and_decay.py"
        " --vocabulary 256 --seeds 0 2",
    ]
    assert not out.exists()


def test_at_full_size_the_legends_and_the_note_stay_clear(tmp_path, capsys):
    """The three images at the sweep's default seeds, 0, 1 and 2, at 524,288 tokens: its runs with
    standard lessons, and the two tables of its 54 runs, saved after them."""
    seeds = readout_by_gap.SEEDS
    rows = []
    for row, needed in enumerate(decay_of_the_excess.needed(FULL_VOCABULARY, seeds)):
        key = {name: value for name, value in needed.key.items() if name != "vocabulary"}
        beta2, standard = key["beta2"], needed.schedule.lesson_steps == LESSON_STEPS
        # seed 2 reads as seed 1 does
        value = (READOUTS[beta2][key["gap"]] if standard else LONG[beta2])[min(key["seed"], 1)]
        if standard:
            saved_run(tmp_path, needed, {needed.schedule.readout: round(value * ANSWERS)})
        times = {
            "expected_time_constant": EXPECTED[beta2],
            "time_constant": 1.5 * EXPECTED[beta2],
            "time_constant_after": 2 * EXPECTED[beta2],
        }
        rows.append(key | times | {"preference": value, "simulated": simulated(row // len(seeds))})
    save_table("excess_and_decay", "beta2_sweep", rows, vocabulary=FULL_VOCABULARY, root=tmp_path)
    save_table("write_ratio_law", "beta2_sweep", rows, vocabulary=FULL_VOCABULARY, root=tmp_path)
    save_thresholds(tmp_path, THRESHOLDS, FULL_VOCABULARY)
    for script in (readout_by_gap, readout_by_write_ratio, decay_of_the_excess):
        fig = script.draw(FULL_VOCABULARY, seeds, tmp_path)
        assert [text.get_text() for text in fig.texts] == [
            "524,288 tokens per vocabulary, seeds 0, 1, 2"
        ]
        assert crossings(fig) == [], script.NAME
        assert_clear_of_the_axes(fig)
    assert capsys.readouterr().out == ""  # every seed has its readout
