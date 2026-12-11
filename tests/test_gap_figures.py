import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from matplotlib.colors import to_hex

import preference_over_training
import second_moment_at_second_onset
from second_moment_protection.results import RESULTS_VARIABLE
from second_moment_protection.schedule import Schedule
from second_moment_protection.statistics import over_seeds, preference_at
from second_moment_protection.task import FULL_VOCABULARY
from style import BAND_ALPHA, BLUE, FAINT, GREY, INK, RUST, SPAN_ALPHA
from tests.drawing import assert_clear_of_the_axes, crossings, png_size, saved_run
from tests.small import experiment

pytestmark = pytest.mark.filterwarnings("error")

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1)
CELLS = ((1500, 300), (6000, 300), (1500, 3000), (6000, 3000))  # (first onset, gap), as drawn
# the first-lesson answers of 2,240 at each readout: 0.9 and 0.6, 0.7 and 0.4, 0.1 and 0.05, 0.2;
# seed 1 of the last cell diverges at step 9,500, before its readout
READOUT = {
    (1500, 300): (2016, 1344),
    (6000, 300): (1568, 896),
    (1500, 3000): (224, 112),
    (6000, 3000): (448, None),
}
MEAN_AT_READOUT = {(1500, 300): 0.75, (6000, 300): 0.55, (1500, 3000): 0.075, (6000, 3000): 0.2}
# the per-step summary at the second onset, in SUMMARY_COLUMNS order, at first onset 1,500: the
# taught rows' median over the ordinary rows' median is 200 and 300 at gap 300, 40 and 60 at 3,000
ONSET = {
    (300, 0): (3e-5, 2e-5, 4e-7, 1e-7, 1e-9, 1e-6, 0.5),
    (300, 1): (4e-5, 3e-5, 5e-7, 1e-7, 2e-9, 2e-6, 0.5),
    (3000, 0): (5e-6, 4e-6, 6e-7, 1e-7, 3e-9, 3e-6, 0.25),
    (3000, 1): (7e-6, 6e-6, 7e-7, 1e-7, 4e-9, 4e-6, 0.25),
}
# the 256 taught rows' row means at the second onset, rising row by row from 1, 2, 0.1 or 0.2
# millionths
TAUGHT = {
    (gap, seed): base * (1 + np.arange(256) / 32)
    for (gap, seed), base in zip(ONSET, (1e-6, 2e-6, 1e-7, 2e-7))
}


def answers(cell, seed, schedule):
    """A different share of first-lesson answers at every evaluation of every cell and seed, and
    the share of READOUT at the readout."""
    shares = {
        step: (37 * index + 101 * seed + 211 * cell) % 2241
        for index, step in enumerate(schedule.evaluations)
    }
    shares[schedule.readout] = READOUT[CELLS[cell]][seed]
    return shares


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    """Eight hand-made runs of gap_decides.py at 256 tokens, seeds 0 and 1, saved in a folder:
    the folder and the runs by (first onset, gap, seed)."""
    root = tmp_path_factory.mktemp("results")
    runs = {}
    for each in preference_over_training.needed(256, SEEDS):
        first_onset, gap, seed = each.key["first_onset"], each.key["gap"], each.key["seed"]
        cell, schedule = CELLS.index((first_onset, gap)), each.schedule
        given = {}
        if first_onset == 1500:
            second_moment = np.full((schedule.end + 1, 7), np.nan)
            second_moment[schedule.second_lesson.onset] = ONSET[gap, seed]
            taught = np.full((4, 256), np.nan)
            taught[2] = TAUGHT[gap, seed]  # the mark of the second onset
            given = dict(second_moment=second_moment, taught_second_moment=taught)
        if READOUT[first_onset, gap][seed] is None:
            given["diverged_at"] = 9500
        runs[first_onset, gap, seed] = saved_run(root, each, answers(cell, seed, schedule), **given)
    return root, runs


def test_the_cells_and_seeds_are_those_of_gap_decides():
    gap_decides = experiment("gap_decides")
    assert (
        preference_over_training.SEEDS == second_moment_at_second_onset.SEEDS == gap_decides.SEEDS
    )
    assert preference_over_training.FIRST_ONSETS == gap_decides.FIRST_ONSETS
    assert preference_over_training.GAPS == second_moment_at_second_onset.GAPS == gap_decides.GAPS
    assert second_moment_at_second_onset.FIRST_ONSET == gap_decides.FIRST_ONSETS[0]  # the early one
    for script in (preference_over_training, second_moment_at_second_onset):
        assert script.OPTIMISER.settings() == gap_decides.OPTIMISER.settings()
        for each in script.needed(4096, (3, 0)):
            assert each.script == gap_decides.NAME and each.schedule in gap_decides.SCHEDULES
            assert each.key == gap_decides.result_key(4096, each.key["seed"], each.schedule)
    assert {each.schedule for each in preference_over_training.needed(4096, (0,))} == set(
        gap_decides.SCHEDULES
    )


def test_four_panels_each_with_its_lessons_each_seed_and_the_mean(saved, capsys):
    root, runs = saved
    fig = preference_over_training.draw(256, SEEDS, root)
    # seed 1 of the last cell diverged before its readout, and the mean there is seed 0's alone
    assert capsys.readouterr().out == "first onset 6000, gap 3000: 1 of 2 seeds have no readout\n"
    assert [axes.get_title() for axes in fig.axes] == [
        "first onset 1,500, gap 300",
        "first onset 6,000, gap 300",
        "first onset 1,500, gap 3,000",
        "first onset 6,000, gap 3,000",
    ]
    for axes, (first_onset, gap) in zip(fig.axes, CELLS, strict=True):
        schedule = Schedule(first_onset, gap)
        steps = list(schedule.evaluations)
        first, second = axes.patches
        assert (first.get_x(), first.get_width()) == (first_onset, 156)
        assert (second.get_x(), second.get_width()) == (schedule.second_lesson.onset, 156)
        assert [to_hex(span.get_facecolor()) for span in (first, second)] == [RUST, BLUE]
        assert first.get_alpha() == second.get_alpha() == SPAN_ALPHA
        held, *each_seed, mean = axes.get_lines()
        assert list(held.get_ydata()) == [0.5, 0.5]
        curves = []
        for line, seed in zip(each_seed, SEEDS, strict=True):
            curve = [preference_at(runs[first_onset, gap, seed], step).value for step in steps]
            assert list(line.get_xdata()) == steps
            np.testing.assert_array_equal(line.get_ydata(), curve)
            assert (to_hex(line.get_color()), line.get_linewidth(), line.get_alpha()) == (
                INK,
                0.6,
                FAINT,
            )
            curves.append(curve)
        assert list(mean.get_xdata()) == steps
        np.testing.assert_array_equal(
            mean.get_ydata(), [over_seeds(values).mean for values in zip(*curves)]
        )
        assert (to_hex(mean.get_color()), mean.get_linewidth(), mean.get_alpha()) == (
            INK,
            1.4,
            None,
        )
        at_readout = steps.index(schedule.readout)
        assert mean.get_ydata()[at_readout] == pytest.approx(
            MEAN_AT_READOUT[first_onset, gap], abs=1e-12
        )
        assert axes.get_xlim() == (0.0, 12_500.0) and axes.get_ylim() == (-0.03, 1.03)
    # seed 0's readout in the first panel, 2,016 of 2,240: the curve is read at the readout
    assert (
        fig.axes[0].get_lines()[1].get_ydata()[list(Schedule(1500, 300).evaluations).index(3756)]
        == 0.9
    )
    # seed 1 of the last panel is missing from its divergence on
    diverged = fig.axes[3].get_lines()[2].get_ydata()
    at = list(Schedule(6000, 3000).evaluations).index(9500)
    assert not np.isnan(diverged[at - 1]) and np.isnan(diverged[at:]).all()
    first = fig.axes[0]
    assert all(first.get_shared_x_axes().joined(first, axes) for axes in fig.axes)
    assert all(first.get_shared_y_axes().joined(first, axes) for axes in fig.axes)
    assert [axes.get_xlabel() for axes in fig.axes] == ["", "", "step", "step"]
    assert [axes.get_ylabel() for axes in fig.axes] == [
        "first-lesson preference",
        "",
        "first-lesson preference",
        "",
    ]


def test_one_legend_under_the_panels_and_the_note(saved):
    root, _ = saved
    fig = preference_over_training.draw(256, SEEDS, root)
    (legend,) = fig.legends
    assert [text.get_text() for text in legend.get_texts()] == [
        "first lesson",
        "second lesson",
        "one seed",
        "mean over seeds",
    ]
    lessons = legend.legend_handles[:2]
    assert [to_hex(patch.get_facecolor()) for patch in lessons] == [RUST, BLUE]
    assert [line.get_linewidth() for line in legend.legend_handles[2:]] == [0.6, 1.4]
    assert [text.get_text() for text in fig.texts] == ["256 tokens per vocabulary, seeds 0, 1"]
    assert crossings(fig) == []
    assert_clear_of_the_axes(fig)
    renderer = fig.canvas.get_renderer()
    titles = [axes.title.get_window_extent(renderer) for axes in fig.axes]
    clear = 0.1 * fig.dpi  # a tenth of an inch, in pixels
    for title in titles:
        assert title.x0 - fig.bbox.x0 >= clear and fig.bbox.x1 - title.x1 >= clear
    for left, right in (titles[:2], titles[2:]):  # the two titles of a row
        assert right.x0 - left.x1 >= clear


def test_main_writes_the_image_at_its_printed_width(saved, tmp_path, capsys):
    root, _ = saved
    path = preference_over_training.main(
        ["--vocabulary", "256", "--seeds", "0", "1", "--results", str(root), "--out", str(tmp_path)]
    )
    assert path == tmp_path / "preference_over_training_vocabulary_256.png"
    # the seed left out of a mean, then the path of the file written
    assert (
        capsys.readouterr().out
        == f"first onset 6000, gap 3000: 1 of 2 seeds have no readout\n{path}\n"
    )
    assert png_size(path) == (1170, 900)  # 3.9 by 3.0 inches at 300 dots per inch


def test_run_as_a_program_from_another_folder_with_no_display(saved, tmp_path):
    root, _ = saved
    hidden = {"DISPLAY", "WAYLAND_DISPLAY", "MPLBACKEND"}
    # the library found as an installed package would be; figures/ is found as the script's own
    # folder. The variable names a folder that does not exist: --results wins over it
    environment = {name: value for name, value in os.environ.items() if name not in hidden}
    environment |= {"PYTHONPATH": str(ROOT), RESULTS_VARIABLE: str(tmp_path / "elsewhere")}
    script = ROOT / "figures" / "preference_over_training.py"
    arguments = [
        "--vocabulary",
        "256",
        "--seeds",
        "0",
        "1",
        "--results",
        str(root),
        "--out",
        "drawn",
    ]
    finished = subprocess.run(
        [sys.executable, "-W", "error", str(script), *arguments],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert (finished.returncode, finished.stderr) == (0, "")
    assert (
        finished.stdout == "first onset 6000, gap 3000: 1 of 2 seeds have no readout\n"
        "drawn/preference_over_training_vocabulary_256.png\n"
    )
    assert png_size(tmp_path / "drawn" / "preference_over_training_vocabulary_256.png") == (
        1170,
        900,
    )


@pytest.mark.parametrize(
    ("script", "cells"),
    [
        (preference_over_training, [(1500, 300), (6000, 300), (1500, 3000), (6000, 3000)]),
        (second_moment_at_second_onset, [(1500, 300), (1500, 3000)]),
    ],
)
def test_with_nothing_saved_it_stops_names_every_run_and_says_what_to_run(tmp_path, script, cells):
    out = tmp_path / "drawn"
    with pytest.raises(SystemExit) as stopped:
        script.main(
            [
                "--vocabulary",
                "256",
                "--seeds",
                "1",
                "0",
                "--results",
                str(tmp_path),
                "--out",
                str(out),
            ]
        )
    # every run by its key, in the order the script draws them; the seeds of the command increasing
    named = [
        f"  gap_decides: vocabulary 256, seed {seed}, first onset {first_onset}, gap {gap}"
        for first_onset, gap in cells
        for seed in (1, 0)
    ]
    assert stopped.value.code.splitlines() == [
        f"this script needs {len(named)} runs that are not saved in {tmp_path}:",
        *named,
        "Run first:",
        f"  {RESULTS_VARIABLE}={shlex.quote(str(tmp_path))} python experiments/gap_decides.py"
        " --vocabulary 256 --seeds 0 1",
    ]
    assert not out.exists()


def test_one_column_per_seed_in_one_group_per_gap(saved):
    root, runs = saved
    fig = second_moment_at_second_onset.draw(256, SEEDS, root)
    (axes,) = fig.axes
    assert axes.get_yscale() == "log" and axes.get_ylabel() == "second moment, row mean"
    assert [label.get_text() for label in axes.get_xticklabels()] == ["gap 300", "gap 3,000"]
    columns = [(300, 0), (300, 1), (3000, 0), (3000, 1)]  # (gap, seed), left to right
    bars, medians, strips = axes.patches, axes.collections, axes.get_lines()
    assert len(bars) == len(medians) == len(strips) == 4
    half = second_moment_at_second_onset.COLUMN / 2
    for bar, median, strip, column in zip(bars, medians, strips, columns, strict=True):
        _, _, _, ordinary_median, p5, p95, _ = ONSET[column]
        # the ordinary rows: the 5th to the 95th percentile, and the median, in the right half
        assert bar.get_y() == p5 and bar.get_y() + bar.get_height() == pytest.approx(p95, rel=1e-12)
        assert bar.get_width() == pytest.approx(half) and bar.get_alpha() == BAND_ALPHA
        assert to_hex(bar.get_facecolor()) == GREY
        (segment,) = median.get_segments()
        assert segment[:, 1].tolist() == [ordinary_median, ordinary_median]
        assert segment[:, 0].tolist() == pytest.approx([bar.get_x(), bar.get_x() + half])
        # the taught rows, in the order of the rows, evenly across the left half
        np.testing.assert_array_equal(strip.get_ydata(), TAUGHT[column])
        across = strip.get_xdata()
        assert np.allclose(np.diff(across), half / 256) and across[0] == pytest.approx(
            bar.get_x() - half
        )
        assert across[-1] < bar.get_x()
        assert (
            strip.get_marker(),
            strip.get_markerfacecolor(),
            to_hex(strip.get_markeredgecolor()),
        ) == ("o", "none", RUST)
    # a seed's column after the one before it, and each gap's label under the middle of its group
    middles = [bar.get_x() for bar in bars]
    assert middles == sorted(middles)
    assert list(axes.get_xticks()) == pytest.approx(
        [(middles[0] + middles[1]) / 2, (middles[2] + middles[3]) / 2]
    )
    assert [text.get_text() for text in axes.texts] == [
        "taught median over\nordinary median\n250 [200, 300]",
        "taught median over\nordinary median\n50 [40, 60]",
    ]
    assert [text.get_position()[0] for text in axes.texts] == list(axes.get_xticks())


def test_the_seeds_in_the_order_given(saved):
    root, _ = saved
    fig = second_moment_at_second_onset.draw(256, (1, 0), root)
    strips = fig.axes[0].get_lines()
    np.testing.assert_array_equal(strips[0].get_ydata(), TAUGHT[300, 1])
    np.testing.assert_array_equal(strips[3].get_ydata(), TAUGHT[3000, 0])
    assert [text.get_text() for text in fig.texts] == ["256 tokens per vocabulary, seeds 1, 0"]


def test_the_labels_cover_no_value_and_the_legend_names_each_mark(saved):
    root, _ = saved
    fig = second_moment_at_second_onset.draw(256, SEEDS, root)
    assert crossings(fig) == []
    assert_clear_of_the_axes(fig)
    (axes,) = fig.axes
    renderer = fig.canvas.get_renderer()
    for text in axes.texts:
        box = text.get_window_extent(renderer)
        for strip in axes.get_lines():
            points = axes.transData.transform(
                np.column_stack([strip.get_xdata(), strip.get_ydata()])
            )
            assert not any(box.contains(x, y) for x, y in points)
        assert not any(box.overlaps(bar.get_window_extent(renderer)) for bar in axes.patches)
    (legend,) = fig.legends
    # and what the numbers over each gap are, with more than one seed
    assert [text.get_text() for text in legend.get_texts()] == [
        "taught rows",
        "ordinary rows, 5th to 95th percentile",
        "ordinary rows, median",
        "mean over seeds [lowest, highest]",
    ]


def test_with_one_seed_a_value_is_written_alone_and_no_key_names_what_cannot_be_seen(saved):
    root, _ = saved
    fig = preference_over_training.draw(256, (0,), root)
    # the one seed's curve lies under the mean, so the legend has no key for it
    assert [text.get_text() for text in fig.legends[0].get_texts()] == [
        "first lesson",
        "second lesson",
        "mean over seeds",
    ]
    assert_clear_of_the_axes(fig)
    fig = second_moment_at_second_onset.draw(256, (0,), root)
    # seed 0's multiples, 200 and 40, with no brackets of two equal numbers and no key for them
    assert [text.get_text() for text in fig.axes[0].texts] == [
        "taught median over\nordinary median\n200",
        "taught median over\nordinary median\n40",
    ]
    assert [text.get_text() for text in fig.legends[0].get_texts()] == [
        "taught rows",
        "ordinary rows, 5th to 95th percentile",
        "ordinary rows, median",
    ]
    assert crossings(fig) == []
    assert_clear_of_the_axes(fig)


def test_second_moment_at_second_onset_main(saved, tmp_path, capsys):
    root, _ = saved
    path = second_moment_at_second_onset.main(
        ["--vocabulary", "256", "--seeds", "0", "1", "--results", str(root), "--out", str(tmp_path)]
    )
    assert path == tmp_path / "second_moment_at_second_onset_vocabulary_256.png"
    assert capsys.readouterr().out == f"{path}\n"
    assert png_size(path) == (810, 660)  # 2.7 by 2.2 inches at 300 dots per inch


def test_a_seed_without_a_multiple_is_left_out_of_the_mean_and_named(tmp_path, capsys):
    """Seed 1's run at gap 300 diverges at its second onset, step 1,800: its record reaches the
    onset, and its multiple there is NaN. The other three runs are those of `saved`."""
    root, out = tmp_path / "results", tmp_path / "drawn"
    for each in second_moment_at_second_onset.needed(256, SEEDS):
        gap, seed, schedule = each.key["gap"], each.key["seed"], each.schedule
        onset = schedule.second_lesson.onset
        given = {"diverged_at": onset} if (gap, seed) == (300, 1) else {}
        second_moment = np.full((onset + 1 if given else schedule.end + 1, 7), np.nan)
        second_moment[onset] = ONSET[gap, seed]
        taught = np.full((4, 256), np.nan)
        taught[2] = TAUGHT[gap, seed]  # the mark of the second onset
        saved_run(root, each, second_moment=second_moment, taught_second_moment=taught, **given)
    path = second_moment_at_second_onset.main(
        ["--vocabulary", "256", "--seeds", "0", "1", "--results", str(root), "--out", str(out)]
    )
    # the line the other figure scripts print for a mean that left a seed out, then the path
    assert capsys.readouterr().out.splitlines() == [
        "first onset 1500, gap 300: 1 of 2 seeds have no taught median over ordinary median",
        str(path),
    ]
    # seed 0's multiple alone at gap 300
    fig = second_moment_at_second_onset.draw(256, SEEDS, root)
    assert [text.get_text() for text in fig.axes[0].texts] == [
        "taught median over\nordinary median\n200",
        "taught median over\nordinary median\n50 [40, 60]",
    ]


def test_a_run_that_diverged_before_its_second_onset_stops_it_and_nothing_is_written(tmp_path):
    """Seed 1's run at gap 3,000 diverges at step 4,000, before its second onset at step 4,500,
    so its record ends there; the other three reach the end of their stream."""
    root, out = tmp_path / "results", tmp_path / "drawn"
    for each in second_moment_at_second_onset.needed(256, SEEDS):
        given = {"diverged_at": 4000} if (each.key["gap"], each.key["seed"]) == (3000, 1) else {}
        saved_run(root, each, **given)
    with pytest.raises(SystemExit) as stopped:
        second_moment_at_second_onset.main(
            ["--vocabulary", "256", "--seeds", "0", "1", "--results", str(root), "--out", str(out)]
        )
    assert stopped.value.code == (
        "this figure cannot be drawn from a run that diverged before its second onset:\n"
        "  gap_decides: vocabulary 256, seed 1, first onset 1500, gap 3000: diverged at step 4000,"
        " before its second onset at step 4500"
    )
    assert not out.exists()


# At full size: six seeds, and at the second onset the taught rows' median 1,100 to 1,300 times the
# ordinary rows' at gap 300 and 1,050 to 1,250 times at gap 3,000, seed by seed
MULTIPLES = {300: (1100, 1150, 1200, 1200, 1250, 1300), 3000: (1050, 1100, 1150, 1150, 1200, 1250)}


@pytest.fixture(scope="module")
def full_size(tmp_path_factory):
    """The 24 runs of gap_decides.py that the two scripts read by default, hand-made and saved
    under the full vocabulary: the folder."""
    root = tmp_path_factory.mktemp("full_size")
    for each in preference_over_training.needed(FULL_VOCABULARY, preference_over_training.SEEDS):
        schedule, multiple = each.schedule, MULTIPLES[each.key["gap"]][each.key["seed"]]
        second_moment = np.full((schedule.end + 1, 7), np.nan)
        # in SUMMARY_COLUMNS order, the ordinary rows' median 1e-8
        second_moment[schedule.second_lesson.onset] = (
            multiple * 1e-8,
            multiple * 1e-8,
            2e-8,
            1e-8,
            1e-10,
            1e-6,
            0.5,
        )
        taught = np.full((4, 256), np.nan)
        taught[2] = multiple * 1e-8 * (0.5 + np.arange(256) / 256)  # the mark of the second onset
        saved_run(root, each, second_moment=second_moment, taught_second_moment=taught)
    return root


def test_at_full_size_the_panels_titles_legend_and_note_stay_clear(full_size, capsys):
    fig = preference_over_training.draw(FULL_VOCABULARY, preference_over_training.SEEDS, full_size)
    assert capsys.readouterr().out == ""  # every seed has its readout
    # in each panel the line at one half, six seeds and the mean
    assert [len(axes.get_lines()) for axes in fig.axes] == [8, 8, 8, 8]
    assert [text.get_text() for text in fig.texts] == [
        "524,288 tokens per vocabulary, seeds 0, 1, 2, 3, 4, 5"
    ]
    assert crossings(fig) == []
    assert_clear_of_the_axes(fig)


def test_at_full_size_the_labels_of_the_multiples_cross_nothing(full_size):
    fig = second_moment_at_second_onset.draw(
        FULL_VOCABULARY, second_moment_at_second_onset.SEEDS, full_size
    )
    (axes,) = fig.axes
    assert len(axes.patches) == 12  # a column for each of six seeds at each gap
    # the mean, the lowest and the highest multiple of each gap, whole numbers with commas
    assert [text.get_text() for text in axes.texts] == [
        "taught median over\nordinary median\n1,200 [1,100, 1,300]",
        "taught median over\nordinary median\n1,150 [1,050, 1,250]",
    ]
    assert crossings(fig) == []
    assert_clear_of_the_axes(fig)
    renderer = fig.canvas.get_renderer()
    for text in axes.texts:
        box = text.get_window_extent(renderer)
        for strip in axes.get_lines():
            points = axes.transData.transform(
                np.column_stack([strip.get_xdata(), strip.get_ydata()])
            )
            assert not any(box.contains(x, y) for x, y in points)
