import shlex

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex

import readout_by_condition
import second_moment_over_one_episode
from second_moment_protection.moments import SUMMARY_COLUMNS
from second_moment_protection.results import RESULTS_VARIABLE
from second_moment_protection.schedule import Schedule
from second_moment_protection.task import FULL_VOCABULARY
from style import BAND_ALPHA, BLUE, FAINT, GREY, INK, RUST
from tests.drawing import assert_clear_of_the_axes, crossings, png_size, saved_run
from tests.small import experiment

pytestmark = pytest.mark.filterwarnings("error")

SEEDS = (0, 1)
GAPS = (300, 3000)
CONDITIONS = readout_by_condition.CONDITIONS
# seed 1's continuation at gap 3,000 with beta2 0.9 diverges at step 5,000, before its readout
DIVERGED = (3000, "beta2 0.9", 1)
SHORT = Schedule(1500, 300)


def answers_at_readout(gap, condition, seed):
    """The first-lesson answers of 2,240 at the readout: a different share for every gap,
    condition and seed, (c + 1) / 20 + g / 2 + s / 40 for the condition's index c, the gap's g
    and the seed s: from 0.05 (untouched, gap 300, seed 0) to 0.925 (the last condition, gap
    3,000, seed 1)."""
    return 112 * (CONDITIONS.index(condition) + 1) + 1120 * GAPS.index(gap) + 56 * seed


def readout(gap, condition, seed):
    return answers_at_readout(gap, condition, seed) / 2240


def episode(seed, capped):
    """A per-step summary of the short-gap episode, different for each seed: the ordinary rows'
    5th percentile, median and 95th percentile rise from 1, 10 and 1,000 ten-billionths; the
    taught rows' median is 1e-11 up to the first onset and 1e-5 from there, or, capped, 1e-8 from
    the update after the second onset. Each value is times seed + 1."""
    steps = np.arange(SHORT.readout + 1)
    record = np.full((len(steps), len(SUMMARY_COLUMNS)), np.nan)
    scale = (1 + seed) * (1 + steps / 1000)
    for name, level in (("ordinary_p5", 1e-10), ("ordinary_median", 1e-9), ("ordinary_p95", 1e-7)):
        record[1:, SUMMARY_COLUMNS.index(name)] = level * scale[1:]
    taught = np.where(steps < 1500, 1e-11, 1e-5) * (1 + seed)
    if capped:
        taught[SHORT.second_lesson.onset + 1 :] = 1e-8 * (1 + seed)
    taught[0] = 0.0  # no update yet: the taught columns are 0 and the ordinary ones NaN
    record[:, SUMMARY_COLUMNS.index("taught_median")] = taught
    return record


def assert_drawn_above_zero(drawn, values):
    """drawn is values with NaN wherever values is 0 or below, which a log axis cannot show."""
    hidden = values <= 0
    assert np.isnan(drawn[hidden]).all()
    np.testing.assert_array_equal(drawn[~hidden], values[~hidden])


def cap_note(seed):
    """What the cap did, as its note records it; the lists of the rows' means are left out."""
    return {
        "change": "cap_second_moment",
        "step": 1800,
        "target": 3e-9 * (1 + seed),
        "rows": 256,
        "lowered": 256,
        "taught_median_before": 1e-5 * (1 + seed),
        "ordinary_median_before": 3e-9 * (1 + seed),
        "taught_median_after": 2e-9 * (1 + seed),
        "ordinary_median_after": 3e-9 * (1 + seed),
    }


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    """32 hand-made continuations of remove_the_excess.py at 256 tokens, seeds 0 and 1, saved in
    a folder: the folder and the runs by (gap, condition, seed)."""
    root = tmp_path_factory.mktemp("results")
    runs = {}
    for each in readout_by_condition.needed(256, SEEDS):
        gap, condition, seed = each.key["gap"], each.key["condition"], each.key["seed"]
        given = {}
        if (gap, condition) in ((300, "untouched"), (300, "cap")):
            given["second_moment"] = episode(seed, capped=condition == "cap")
        if (gap, condition) == (300, "cap"):
            given["changes"] = (cap_note(seed),)
        if (gap, condition, seed) == DIVERGED:
            given["diverged_at"] = 5000
        answers = {each.schedule.readout: answers_at_readout(gap, condition, seed)}
        runs[gap, condition, seed] = saved_run(root, each, answers, **given)
    return root, runs


def test_the_cells_and_seeds_are_those_of_remove_the_excess():
    remove_the_excess = experiment("remove_the_excess")
    for script in (readout_by_condition, second_moment_over_one_episode):
        assert (
            script.SEEDS == remove_the_excess.SEEDS
            and script.FIRST_ONSET == remove_the_excess.FIRST_ONSET
        )
        assert script.OPTIMISER.settings() == remove_the_excess.OPTIMISER.settings()
        for each in script.needed(4096, (3, 0)):
            assert (
                each.script == remove_the_excess.NAME
                and each.schedule in remove_the_excess.SCHEDULES
            )
            assert each.key == remove_the_excess.result_key(
                4096, each.key["seed"], each.schedule, each.key["condition"]
            )
    assert readout_by_condition.GAPS == remove_the_excess.GAPS
    assert readout_by_condition.CONDITIONS == remove_the_excess.CONDITIONS  # all eight, in order
    assert second_moment_over_one_episode.GAP == min(remove_the_excess.GAPS)  # the short gap
    assert second_moment_over_one_episode.CONDITIONS == remove_the_excess.CONDITIONS[:2]


def test_one_row_per_condition_each_seed_and_the_mean_in_both_gaps(saved, capsys):
    root, _ = saved
    fig = readout_by_condition.draw(256, SEEDS, root)
    assert (
        capsys.readouterr().out == "condition beta2 0.9, gap 3000: 1 of 2 seeds have no readout\n"
    )
    left, right = fig.axes
    assert [left.get_title(), right.get_title()] == ["gap 300", "gap 3,000"]
    assert left.get_shared_y_axes().joined(left, right)
    assert [label.get_text() for label in left.get_yticklabels()] == list(CONDITIONS)
    assert right.yaxis.get_tick_params()["labelleft"] is False  # named once, on the left
    assert left.get_ylim() == (7.5, -0.5)  # the first condition at the top
    for axes, gap in zip(fig.axes, GAPS, strict=True):
        assert axes.get_xlim() == (-0.03, 1.03) and axes.get_xlabel() == "first-lesson preference"
        held, *rows = axes.get_lines()
        assert list(held.get_xdata()) == [0.5, 0.5]
        assert len(rows) == 2 * len(CONDITIONS)
        for row, condition in enumerate(CONDITIONS):
            each_seed, mean = rows[2 * row], rows[2 * row + 1]
            values = [readout(gap, condition, seed) for seed in SEEDS]
            if (gap, condition) == DIVERGED[:2]:
                values[1] = np.nan
            np.testing.assert_array_equal(each_seed.get_xdata(), values)
            assert list(each_seed.get_ydata()) == [row, row]
            assert list(mean.get_xdata()) == pytest.approx([np.nanmean(values)], abs=1e-12)
            assert list(mean.get_ydata()) == [row]
            assert (
                each_seed.get_marker(),
                each_seed.get_markerfacecolor(),
                each_seed.get_alpha(),
            ) == ("o", "none", FAINT)
            assert (to_hex(each_seed.get_markeredgecolor()), each_seed.get_markersize()) == (
                INK,
                2.5,
            )
            # the mean, a short upright line in INK, with the seeds drawn over it so that it
            # hides none of them
            assert (
                mean.get_marker(),
                to_hex(mean.get_markeredgecolor()),
                mean.get_markersize(),
                mean.get_markeredgewidth(),
            ) == ("|", INK, 8.0, 1.4)
            assert each_seed.get_zorder() > mean.get_zorder()
    # pinned: the cap at gap 300, 224 and 280 of 2,240; and the mean that left seed 1 out
    assert list(left.get_lines()[3].get_xdata()) == [0.1, 0.125]
    mean_of_one = right.get_lines()[10]
    assert list(mean_of_one.get_xdata()) == [readout(3000, "beta2 0.9", 0)] == [0.75]


def test_readout_by_condition_labels_and_main(saved, tmp_path, capsys):
    root, _ = saved
    fig = readout_by_condition.draw(256, SEEDS, root)
    assert [text.get_text() for text in fig.texts] == ["256 tokens per vocabulary, seeds 0, 1"]
    # a key for a seed's point and one for the mean, each with the mark drawn
    (legend,) = fig.legends
    assert [text.get_text() for text in legend.get_texts()] == ["one seed", "mean over seeds"]
    seed, mean = legend.legend_handles
    assert (seed.get_marker(), seed.get_markerfacecolor(), mean.get_marker()) == ("o", "none", "|")
    assert crossings(fig) == []
    assert_clear_of_the_axes(fig)
    # with one seed, its point lies on the mean, and only the mean has a key
    capsys.readouterr()
    fig = readout_by_condition.draw(256, (0,), root)
    assert [text.get_text() for text in fig.legends[0].get_texts()] == ["mean over seeds"]
    assert crossings(fig) == []
    assert_clear_of_the_axes(fig)
    capsys.readouterr()
    path = readout_by_condition.main(
        ["--vocabulary", "256", "--seeds", "0", "1", "--results", str(root), "--out", str(tmp_path)]
    )
    assert path == tmp_path / "readout_by_condition_vocabulary_256.png"
    assert (
        capsys.readouterr().out
        == f"condition beta2 0.9, gap 3000: 1 of 2 seeds have no readout\n{path}\n"
    )
    assert png_size(path) == (1080, 720)  # 3.6 by 2.4 inches at 300 dots per inch


def test_the_episode_untouched_and_capped_against_the_ordinary_rows(saved):
    root, runs = saved
    fig = second_moment_over_one_episode.draw(256, SEEDS, root)
    (axes,) = fig.axes
    assert axes.get_yscale() == "log" and axes.get_ylabel() == "second moment, row mean"
    assert axes.get_xlabel() == "step" and axes.get_xlim() == (0.0, 3756.0)
    first, second = axes.patches  # the two lessons
    assert [(first.get_x(), first.get_width()), (second.get_x(), second.get_width())] == [
        (1500, 156),
        (1800, 156),
    ]
    assert [to_hex(first.get_facecolor()), to_hex(second.get_facecolor())] == [RUST, BLUE]
    untouched, capped = runs[300, "untouched", 0], runs[300, "cap", 0]
    column = {
        name: untouched.second_moment[:, SUMMARY_COLUMNS.index(name)] for name in SUMMARY_COLUMNS
    }
    steps = np.arange(3757)
    (band,) = axes.collections
    corners = {tuple(point) for point in band.get_paths()[0].vertices}
    # every step after the first, at the 5th and the 95th percentile; step 0 has no ordinary row
    assert {(float(s), column["ordinary_p5"][s]) for s in steps[1:]} <= corners
    assert {(float(s), column["ordinary_p95"][s]) for s in steps[1:]} <= corners
    assert all(x > 0 for x, _ in corners)
    assert to_hex(band.get_facecolor()[0]) == GREY and band.get_alpha() == BAND_ALPHA
    median, taught, after_cap, dot = axes.get_lines()
    np.testing.assert_array_equal(median.get_xdata(), steps)
    np.testing.assert_array_equal(median.get_ydata(), column["ordinary_median"])
    assert (to_hex(median.get_color()), median.get_linewidth()) == (GREY, 0.5)
    np.testing.assert_array_equal(taught.get_xdata(), steps)
    # the taught median of step 0 is 0, which the log axis cannot show
    assert column["taught_median"][0] == 0
    assert_drawn_above_zero(taught.get_ydata(), column["taught_median"])
    assert (to_hex(taught.get_color()), taught.get_linewidth()) == (RUST, 1.4)
    # the capped trace from the second onset, whose record is taken before the cap acts
    np.testing.assert_array_equal(after_cap.get_xdata(), steps[1800:])
    np.testing.assert_array_equal(after_cap.get_ydata(), capped.second_moment[1800:, 1])
    assert list(after_cap.get_ydata()[:2]) == [1e-5, 1e-8]
    assert (to_hex(after_cap.get_color()), after_cap.get_linewidth()) == (INK, 1.4)
    # the level the cap left, from its note
    assert (list(dot.get_xdata()), list(dot.get_ydata())) == ([1800], [2e-9])
    assert (dot.get_marker(), to_hex(dot.get_color()), dot.get_markersize()) == ("o", INK, 4.0)
    (legend,) = fig.legends
    assert [text.get_text() for text in legend.get_texts()] == [
        "ordinary rows, 5th to 95th percentile",
        "ordinary rows, median",
        "taught rows, untouched (readout 0.050)",
        "taught rows, capped at the second onset (readout 0.100)",
    ]
    assert [text.get_text() for text in fig.texts] == ["256 tokens per vocabulary, seed 0"]
    assert crossings(fig) == []
    assert_clear_of_the_axes(fig)
    # the y label at least 0.05 inch inside the image's left edge
    renderer = FigureCanvasAgg(fig).get_renderer()
    fig.draw_without_rendering()
    label = axes.yaxis.label.get_window_extent(renderer)
    assert label.x0 - fig.bbox.x0 >= 0.05 * fig.dpi


def test_the_episode_is_of_the_first_seed_given(saved):
    root, runs = saved
    fig = second_moment_over_one_episode.draw(256, (1, 0), root)
    _, taught, after_cap, dot = fig.axes[0].get_lines()
    assert_drawn_above_zero(taught.get_ydata(), runs[300, "untouched", 1].second_moment[:, 1])
    assert list(after_cap.get_ydata()[:2]) == [2e-5, 2e-8] and list(dot.get_ydata()) == [4e-9]
    assert [text.get_text() for text in fig.legends[0].get_texts()][2:] == [
        "taught rows, untouched (readout 0.075)",
        "taught rows, capped at the second onset (readout 0.125)",
    ]
    assert [text.get_text() for text in fig.texts] == ["256 tokens per vocabulary, seed 1"]


def test_a_capped_continuation_that_diverged_is_drawn_to_its_last_recorded_step(saved, tmp_path):
    """Seed 0's capped continuation diverges at step 2,500, after the cap and before its readout,
    so its record ends there; the untouched one reaches its readout."""
    untouched_needed, capped_needed = second_moment_over_one_episode.needed(256, (0,))
    saved_run(
        tmp_path,
        untouched_needed,
        {SHORT.readout: answers_at_readout(300, "untouched", 0)},
        second_moment=episode(0, capped=False),
    )
    capped = saved_run(
        tmp_path,
        capped_needed,
        {SHORT.readout: answers_at_readout(300, "cap", 0)},
        diverged_at=2500,
        second_moment=episode(0, capped=True)[:2501],
        changes=(cap_note(0),),
    )
    assert len(capped.second_moment) == 2501  # steps 0 to 2,500, against 0 to 3,756 untouched
    fig = second_moment_over_one_episode.draw(256, (0,), tmp_path)
    (axes,) = fig.axes
    median, taught, after_cap, dot = axes.get_lines()
    # the capped trace from the second onset to the last step it recorded, x beside y
    shown = after_cap.get_xdata(), after_cap.get_ydata()
    assert len(shown[0]) == len(shown[1]) == 2500 - 1800 + 1
    assert (shown[0][0], shown[0][-1]) == (1800, 2500)
    np.testing.assert_array_equal(shown[0], np.arange(1800, 2501))
    taught_median = SUMMARY_COLUMNS.index("taught_median")
    np.testing.assert_array_equal(shown[1], capped.second_moment[1800:, taught_median])
    assert (list(dot.get_xdata()), list(dot.get_ydata())) == ([1800], [2e-9])
    # the untouched traces as they are drawn when both continuations reach their readout
    whole = second_moment_over_one_episode.draw(256, SEEDS, saved[0]).axes[0]
    (band,), (whole_band,) = axes.collections, whole.collections
    np.testing.assert_array_equal(band.get_paths()[0].vertices, whole_band.get_paths()[0].vertices)
    for line, whole_line in zip((median, taught), whole.get_lines()[:2], strict=True):
        np.testing.assert_array_equal(line.get_xdata(), np.arange(3757))
        np.testing.assert_array_equal(line.get_xdata(), whole_line.get_xdata())
        np.testing.assert_array_equal(line.get_ydata(), whole_line.get_ydata())
    # the capped continuation has no readout, and its line says so in place of a number
    assert [text.get_text() for text in fig.legends[0].get_texts()][2:] == [
        "taught rows, untouched (readout 0.050)",
        "taught rows, capped at the second onset (no readout)",
    ]
    assert crossings(fig) == []
    assert_clear_of_the_axes(fig)


def test_second_moment_over_one_episode_main(saved, tmp_path, capsys):
    root, _ = saved
    path = second_moment_over_one_episode.main(
        ["--vocabulary", "256", "--seeds", "0", "1", "--results", str(root), "--out", str(tmp_path)]
    )
    assert path == tmp_path / "second_moment_over_one_episode_vocabulary_256.png"
    assert capsys.readouterr().out == f"{path}\n"
    assert png_size(path) == (1350, 720)  # 4.5 by 2.4 inches at 300 dots per inch


def test_readout_by_condition_with_nothing_saved(tmp_path):
    out = tmp_path / "drawn"
    with pytest.raises(SystemExit) as stopped:
        readout_by_condition.main(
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
    named = [
        f"  remove_the_excess: vocabulary 256, seed {seed}, gap {gap}, condition {condition}"
        for gap in GAPS
        for condition in CONDITIONS
        for seed in (1, 0)
    ]
    assert stopped.value.code.splitlines() == [
        f"this script needs 32 runs that are not saved in {tmp_path}:",
        *named,
        "Run first:",
        f"  {RESULTS_VARIABLE}={shlex.quote(str(tmp_path))} python experiments/remove_the_excess.py"
        " --vocabulary 256 --seeds 0 1",
    ]
    assert not out.exists()


def test_second_moment_over_one_episode_with_nothing_saved(tmp_path):
    out = tmp_path / "drawn"
    with pytest.raises(SystemExit) as stopped:
        second_moment_over_one_episode.main(
            [
                "--vocabulary",
                "256",
                "--seeds",
                "3",
                "1",
                "--results",
                str(tmp_path),
                "--out",
                str(out),
            ]
        )
    # the first seed given, alone
    assert stopped.value.code == (
        f"this script needs 2 runs that are not saved in {tmp_path}:\n"
        "  remove_the_excess: vocabulary 256, seed 3, gap 300, condition untouched\n"
        "  remove_the_excess: vocabulary 256, seed 3, gap 300, condition cap\n"
        "Run first:\n"
        f"  {RESULTS_VARIABLE}={shlex.quote(str(tmp_path))} python experiments/remove_the_excess.py"
        " --vocabulary 256 --seeds 3"
    )
    assert not out.exists()


def test_at_full_size_the_rows_the_legend_and_the_note_stay_clear(tmp_path, capsys):
    """Both images at the six default seeds, at 524,288 tokens, from 96 hand-made continuations."""
    for each in readout_by_condition.needed(FULL_VOCABULARY, readout_by_condition.SEEDS):
        gap, condition, seed = each.key["gap"], each.key["condition"], each.key["seed"]
        given = {}
        if (gap, condition) in ((300, "untouched"), (300, "cap")):
            given["second_moment"] = episode(seed, capped=condition == "cap")
        if (gap, condition) == (300, "cap"):
            given["changes"] = (cap_note(seed),)
        # the answers of seed 0 or 1, so that every share stays within the 2,240 answers
        saved_run(
            tmp_path,
            each,
            {each.schedule.readout: answers_at_readout(gap, condition, seed % 2)},
            **given,
        )
    for script, seeds in (
        (readout_by_condition, "seeds 0, 1, 2, 3, 4, 5"),
        (second_moment_over_one_episode, "seed 0"),
    ):
        fig = script.draw(FULL_VOCABULARY, script.SEEDS, tmp_path)
        assert [text.get_text() for text in fig.texts] == [
            f"524,288 tokens per vocabulary, {seeds}"
        ]
        assert crossings(fig) == [], script.NAME
        assert_clear_of_the_axes(fig)
    assert capsys.readouterr().out == ""  # every seed has its readout
