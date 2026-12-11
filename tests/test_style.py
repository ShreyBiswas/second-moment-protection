import json
import math
import os
import shlex
import struct
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from matplotlib import colors, font_manager

import style
from second_moment_protection.results import (
    RESULTS_VARIABLE,
    load,
    load_run,
    result_folder,
    save,
    save_table,
)
from second_moment_protection.schedule import Schedule
from second_moment_protection.statistics import HELD_CUTOFF, OverSeeds, preference_at
from second_moment_protection.task import FULL_VOCABULARY
from second_moment_protection.training import adam, sgd
from tests.drawing import assert_clear_of_the_axes, crossings, png_size, saved_run
from tests.small import SHORT, TWO_GAPS

pytestmark = pytest.mark.filterwarnings("error")

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
MESSAGE = 'the figure scripts need matplotlib; install it with: pip install -e ".[figures]"'
# With matplotlib made unimportable: imports every module of the library, then runs every file of
# figures/ as the main program, one after another, and prints how each stopped; then runs
# style.py once more without catching anything, so that the interpreter ends as a program would.
WITHOUT_MATPLOTLIB = """
import importlib, runpy, sys
from pathlib import Path
sys.modules["matplotlib"] = None  # every import of matplotlib now raises ImportError
library = sorted(Path("second_moment_protection").glob("*.py"))
for path in library:
    importlib.import_module(f"second_moment_protection.{path.stem}".removesuffix(".__init__"))
print("library imported:", len(library), "modules")
for path in sorted(Path("figures").glob("*.py")):
    try:
        runpy.run_path(str(path), run_name="__main__")
    except SystemExit as stopped:
        print(path.name, "stopped:", stopped.code)
    except BaseException as error:
        print(path.name, "failed:", type(error).__name__, error)
    else:
        print(path.name, "ran to its end")
runpy.run_path("figures/style.py", run_name="__main__")
"""
# With matplotlib there: imports every module of the library, then style and every figure script,
# then draws and saves a figure, and prints after each whether matplotlib and its pyplot are loaded
WITH_MATPLOTLIB = """
import importlib, io, sys
from pathlib import Path
def loaded():
    return ("matplotlib" in sys.modules, "matplotlib.pyplot" in sys.modules)
for path in sorted(Path("second_moment_protection").glob("*.py")):
    importlib.import_module(f"second_moment_protection.{path.stem}".removesuffix(".__init__"))
print("library", *loaded())
for path in sorted(Path("figures").glob("*.py")):
    importlib.import_module(path.stem)
print("figures", *loaded())
import style
fig = style.figure(1.0, 1.0)
style.held_line(fig.add_subplot())
fig.savefig(io.BytesIO(), format="png")
print("drawn", *loaded())
"""


def run_python(program):
    """Run a program in a fresh interpreter, from the folder, with figures/ on its path."""
    return subprocess.run(
        [sys.executable, "-W", "error", "-c", program],
        cwd=ROOT,
        env=os.environ | {"PYTHONPATH": os.pathsep.join([str(ROOT), str(FIGURES)])},
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_without_matplotlib_the_library_imports_and_every_file_of_figures_names_the_extra():
    finished = run_python(WITHOUT_MATPLOTLIB)
    library = sorted(path.stem for path in (ROOT / "second_moment_protection").glob("*.py"))
    assert {"statistics", "training"} <= set(library)  # two of those that load torch
    names = sorted(path.name for path in FIGURES.glob("*.py"))
    assert "style.py" in names
    assert finished.stdout.splitlines() == [
        f"library imported: {len(library)} modules",
        *(f"{name} stopped: {MESSAGE}" for name in names),
    ]
    # how a program ends that is stopped this way: status 1 and the message alone, no traceback
    assert (finished.returncode, finished.stderr) == (1, MESSAGE + "\n")


def test_the_library_imports_no_matplotlib_and_nothing_imports_pyplot():
    finished = run_python(WITH_MATPLOTLIB)
    assert finished.returncode == 0, finished.stderr
    assert finished.stdout.splitlines() == [
        "library False False",
        "figures True False",
        "drawn True False",
    ]


def test_the_house_style_as_exact_values():
    assert (style.RUST, style.BLUE, style.GOLD, style.GREY) == (
        "#a6512f",
        "#3a78b0",
        "#b0901f",
        "#8a8474",
    )
    assert (style.INK, style.MUTED, style.RULE, style.WHITE) == (
        "#2b2823",
        "#6b665c",
        "#d8d3c8",
        "#ffffff",
    )
    # every beta2 has its own colour and its own marker
    assert style.BETA2 == {
        0.99: ("#b0901f", "o"),
        0.999: ("#a6512f", "s"),
        0.9999: ("#3a78b0", "^"),
    }
    assert (style.DPI, style.TEXT_SIZE, style.SMALL_SIZE) == (300, 7.0, 6.0)
    assert (style.LINE_WIDTH, style.SEED_WIDTH, style.THIN_WIDTH) == (1.4, 0.6, 0.5)
    assert (style.MARKER_SIZE, style.SEED_MARKER_SIZE) == (4.0, 2.5)
    assert (style.FAINT, style.SPAN_ALPHA, style.BAND_ALPHA) == (0.35, 0.15, 0.30)
    assert style.FONT == "DejaVu Sans"
    assert style.RC == {
        "font.family": ["DejaVu Sans"],
        "font.size": 7.0,
        "mathtext.fontset": "dejavusans",
        "text.color": "#2b2823",
        "axes.edgecolor": "#d8d3c8",
        "axes.labelcolor": "#2b2823",
        "axes.labelsize": 7.0,
        "axes.titlesize": 7.0,
        "axes.linewidth": 0.5,
        "xtick.color": "#6b665c",
        "ytick.color": "#6b665c",
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "legend.fontsize": 6.0,
        "legend.frameon": False,
        "lines.linewidth": 1.4,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "savefig.facecolor": "#ffffff",
    }


def test_a_figure_is_drawn_at_its_size_in_the_house_style():
    matplotlib.rcParams["font.size"] = 12.0  # as if something else in the process had changed it
    fig = style.figure(2.7, 2.2)
    assert tuple(fig.get_size_inches()) == (2.7, 2.2) and fig.dpi == 300
    assert isinstance(fig, style.Figure)
    for key, value in style.RC.items():
        assert matplotlib.rcParams[key] == value, key
    assert matplotlib.rcParams["font.family"] == ["DejaVu Sans"]
    assert matplotlib.rcParams["font.size"] == 7.0
    found = font_manager.findfont(
        font_manager.FontProperties(family=style.FONT), fallback_to_default=False
    )
    assert Path(found).name == "DejaVuSans.ttf"  # shipped with matplotlib: no fallback
    assert colors.to_hex(fig.get_facecolor()) == "#ffffff"


def test_a_log_axes_with_zeros_and_nan_a_band_and_the_symbols_draw_without_a_warning(tmp_path):
    fig = style.figure(2.7, 2.1)
    axes = fig.add_subplot()
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.plot([0.0, 1.0, 10.0, 100.0], [0.0, 1e-9, np.nan, 1e-5])
    axes.fill_between([1.0, 10.0, 100.0], [1e-10, 1e-9, np.nan], [1e-6, 1e-5, 1e-4], alpha=0.3)
    axes.annotate("β₂ 0.999 − τ", xy=(10.0, 1e-7), xytext=(20.0, 1e-6))
    axes.set_title("decay time β₂ sets: −1 / ln β₂")
    path = tmp_path / "symbols.png"
    fig.savefig(path)  # the module turns any warning into an error
    # the width and height a PNG's header states: 2.7 by 2.1 inches at 300 dots per inch
    assert struct.unpack(">II", path.read_bytes()[16:24]) == (810, 630)


def test_plain_axes():
    axes = style.figure(2.7, 2.2).add_subplot()
    style.plain_axes(axes)
    assert not axes.spines["top"].get_visible() and not axes.spines["right"].get_visible()
    assert axes.spines["left"].get_visible() and axes.spines["bottom"].get_visible()


def test_preference_axis():
    fig = style.figure(2.7, 2.2)
    upright, across = fig.add_subplot(121), fig.add_subplot(122)
    style.preference_axis(upright)
    assert upright.get_ylim() == (-0.03, 1.03)
    assert list(upright.get_yticks()) == [0.0, 0.5, 1.0]
    assert [label.get_text() for label in upright.get_yticklabels()] == ["0", "0.5", "1"]
    assert upright.get_ylabel() == "first-lesson preference" and upright.get_xlabel() == ""
    assert upright.get_xlim() == (0.0, 1.0)  # the other axis is left as it was
    style.preference_axis(across, "x")
    assert across.get_xlim() == (-0.03, 1.03)
    assert list(across.get_xticks()) == [0.0, 0.5, 1.0]
    assert across.get_xlabel() == "first-lesson preference" and across.get_ylabel() == ""
    with pytest.raises(ValueError, match='which must be "x" or "y"'):
        style.preference_axis(upright, "z")


def test_held_line_is_the_library_s_cutoff_below_the_data():
    fig = style.figure(2.7, 2.2)
    axes = fig.add_subplot()
    line = style.held_line(axes)
    assert isinstance(line, style.Line2D) and axes.get_lines() == [line]
    assert HELD_CUTOFF == 0.5
    assert list(line.get_ydata()) == [HELD_CUTOFF, HELD_CUTOFF]  # across the whole width
    assert list(line.get_xdata()) == [0, 1]
    assert colors.to_hex(line.get_color()) == style.RULE
    assert (line.get_linewidth(), line.get_linestyle(), line.get_zorder()) == (0.5, "--", 1)
    data = axes.plot([0, 1], [0.2, 0.8])[0]
    assert line.get_zorder() < data.get_zorder()
    upright = style.held_line(fig.add_subplot(), "x")
    assert list(upright.get_xdata()) == [HELD_CUTOFF, HELD_CUTOFF]
    assert list(upright.get_ydata()) == [0, 1]
    with pytest.raises(ValueError, match='which must be "x" or "y"'):
        style.held_line(axes, "z")


@pytest.mark.parametrize(
    ("schedule", "first", "second"),
    [
        (Schedule(1500, 300), (1500, 156), (1800, 156)),
        (Schedule(6000, 3000), (6000, 156), (9000, 156)),
        (Schedule(1500, 3000, 624), (1500, 624), (4500, 624)),
    ],
)
def test_shade_lessons_spans_each_lesson_of_the_schedule(schedule, first, second):
    axes = style.figure(3.9, 3.0).add_subplot()
    spans = style.shade_lessons(axes, schedule)
    assert len(spans) == 2 and list(axes.patches) == list(spans)
    # (onset, number of steps) of each span, from its left edge and its width in data
    assert [(span.get_x(), span.get_width()) for span in spans] == [first, second]
    assert [colors.to_hex(span.get_facecolor()) for span in spans] == [style.RUST, style.BLUE]
    for span in spans:
        assert (span.get_alpha(), span.get_linewidth(), span.get_zorder()) == (0.15, 0.0, 0)


@pytest.mark.parametrize(
    ("seeds", "text"),
    [
        ([0], "seed 0"),
        ((3,), "seed 3"),
        ((0, 1, 2), "seeds 0, 1, 2"),
        ([3, 0], "seeds 3, 0"),  # in the order given
        (range(6), "seeds 0, 1, 2, 3, 4, 5"),
        ([], None),  # no seed: refused
        (range(0), None),
    ],
)
def test_seeds_text(seeds, text):
    if text is None:
        with pytest.raises(ValueError, match="^seeds must hold at least one seed$"):
            style.seeds_text(seeds)
    else:
        assert style.seeds_text(seeds) == text


@pytest.mark.parametrize(
    ("vocabulary", "seeds", "text"),
    [
        (4096, [0], "4,096 tokens per vocabulary, seed 0"),
        (524_288, range(6), "524,288 tokens per vocabulary, seeds 0, 1, 2, 3, 4, 5"),
    ],
)
def test_note_says_what_the_figure_was_drawn_from(vocabulary, seeds, text):
    fig = style.figure(4.5, 2.4)
    style.note(fig, vocabulary, seeds)
    (written,) = fig.texts
    assert written.get_text() == text and written.get_position() == (0.995, 0.012)
    assert (written.get_ha(), written.get_va(), written.get_fontsize()) == ("right", "bottom", 6.0)
    assert colors.to_hex(written.get_color()) == style.MUTED


# ── the common shape ──────────────────────────────────────────────────────────────────────────


def gap_decides(seed, schedule=SHORT, vocabulary=256):
    """A run of gap_decides.py, as a figure script asks for it."""
    key = dict(vocabulary=vocabulary, seed=seed, first_onset=schedule.first_onset, gap=schedule.gap)
    return style.Needed("gap_decides", key, schedule, adam())


def remove_the_excess(seed, condition, schedule=SHORT, vocabulary=256):
    """A continuation of remove_the_excess.py, as a figure script asks for it."""
    key = dict(vocabulary=vocabulary, seed=seed, gap=schedule.gap, condition=condition)
    return style.Needed("remove_the_excess", key, schedule, adam())


def sweep(seed, beta2, gap, vocabulary=256):
    """A run of beta2_sweep.py with standard lessons, as a figure script asks for it."""
    key = dict(vocabulary=vocabulary, seed=seed, beta2=beta2, gap=gap, lesson_steps=156)
    return style.Needed("beta2_sweep", key, Schedule(1500, gap), adam(beta2))


def test_the_command_line(capsys):
    given = style.command_line("doc", (0, 1, 2), [])
    assert (given.vocabulary, given.seeds) == (FULL_VOCABULARY, [0, 1, 2])
    assert given.results is None and given.out == style.OUT == FIGURES / "out"
    arguments = [
        "--vocabulary",
        "4096",
        "--seeds",
        "2",
        "0",
        "--results",
        "saved",
        "--out",
        "drawn",
    ]
    given = style.command_line("doc", (0, 1, 2), arguments)
    assert (given.vocabulary, given.seeds, given.results, given.out) == (
        4096,
        [2, 0],
        Path("saved"),
        Path("drawn"),
    )
    description = "The first line.\n\n    python figures/x.py [--vocabulary V] [--out FOLDER]\n"
    with pytest.raises(SystemExit) as ended:
        style.command_line(description, (0, 1, 2), ["-h"])
    shown = capsys.readouterr().out
    assert ended.value.code == 0
    assert (
        "\n\nThe first line.\n\n    python figures/x.py [--vocabulary V] [--out FOLDER]\n" in shown
    )
    for option in ("--vocabulary V", "--seeds S [S ...]", "--results FOLDER", "--out FOLDER"):
        assert option in shown


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--vocabulary", "100"], "vocabulary must be a multiple of 8 and at least 256, got 100"),
        (["--seeds", "7"], "choose from 0, 1, 2"),
        (["--seeds", "1", "1"], "distinct values from (0, 1, 2), got (1, 1)"),
        (["--outt", "drawn"], "unrecognized arguments: --outt"),
    ],
)
def test_the_command_line_refuses_with_the_usage_message(capsys, arguments, message):
    with pytest.raises(SystemExit) as ended:
        style.command_line("doc", (0, 1, 2), arguments)
    printed = capsys.readouterr()
    assert ended.value.code == 2 and printed.out == ""
    assert printed.err.startswith("usage: ") and message in printed.err


def test_figures_out_is_ignored_by_git():
    assert "figures/out/" in (ROOT / ".gitignore").read_text().splitlines()


def test_saved_run_saves_a_hand_made_run_under_the_key_a_script_asks_for(tmp_path):
    whole = saved_run(tmp_path, gap_decides(0, Schedule(1500, 300)), {1656: 2240})
    assert whole.steps == 12_500  # a run of gap_decides goes to the end of the stream
    continued = saved_run(tmp_path, remove_the_excess(1, "cap", Schedule(1500, 300)))
    assert continued.steps == 3756  # a continuation stops at the readout
    diverged = saved_run(tmp_path, remove_the_excess(0, "zero", SHORT), diverged_at=30)
    assert (diverged.steps, diverged.diverged_at) == (30, 30)
    shorter = saved_run(tmp_path, gap_decides(1, SHORT), steps=40)
    assert shorter.steps == 40
    loaded = load_run(
        "gap_decides",
        schedule=Schedule(1500, 300),
        optimiser=adam(),
        root=tmp_path,
        vocabulary=256,
        seed=0,
        first_onset=1500,
        gap=300,
    )
    assert loaded.steps == 12_500 and loaded.seed == 0 and loaded.vocabulary == 256
    assert np.array_equal(loaded.answers, whole.answers)
    key = dict(vocabulary=256, seed=1, gap=300, condition="cap")
    assert (
        load_run(
            "remove_the_excess",
            schedule=Schedule(1500, 300),
            optimiser=adam(),
            root=tmp_path,
            **key,
        ).steps
        == 3756
    )


def test_load_runs_in_the_order_asked_for_from_the_root_given(tmp_path, monkeypatch):
    wanted = [gap_decides(1), remove_the_excess(0, "cap"), gap_decides(0)]
    for index, needed in enumerate(wanted):
        saved_run(tmp_path, needed, {SHORT.readout: 224 * (index + 1)})
    runs = style.load_runs(wanted, tmp_path)
    # 224, 448 and 672 of the 2,240 answers name the first lesson's class at the readout
    readouts = [preference_at(run, SHORT.readout).value for run in runs]
    assert readouts == [0.1, 0.2, 0.3] and [run.seed for run in runs] == [1, 0, 0]
    # root None reads the folder the environment names
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))
    assert [run.seed for run in style.load_runs(wanted[1:])] == [0, 0]


def test_load_runs_names_every_run_that_is_not_saved_and_what_to_run(tmp_path, monkeypatch):
    saved_run(tmp_path, gap_decides(0))
    wanted = [
        gap_decides(0),
        gap_decides(2),
        remove_the_excess(1, "reset v, counters kept"),
        gap_decides(0, TWO_GAPS[1]),
        remove_the_excess(0, "cap"),
        gap_decides(1),
    ]
    with pytest.raises(SystemExit) as stopped:
        style.load_runs(wanted, tmp_path)
    # given the folder, as --results gives it, each command sets the variable to it, so that the
    # experiment saves where the script reads; the seeds of a script increasing, each once
    variable = f"{RESULTS_VARIABLE}={shlex.quote(str(tmp_path))}"
    assert stopped.value.code == (
        f"this script needs 5 runs that are not saved in {tmp_path}:\n"
        "  gap_decides: vocabulary 256, seed 2, first onset 20, gap 10\n"
        "  remove_the_excess: vocabulary 256, seed 1, gap 10, condition reset v, counters kept\n"
        "  gap_decides: vocabulary 256, seed 0, first onset 20, gap 20\n"
        "  remove_the_excess: vocabulary 256, seed 0, gap 10, condition cap\n"
        "  gap_decides: vocabulary 256, seed 1, first onset 20, gap 10\n"
        "Run first:\n"
        f"  {variable} python experiments/gap_decides.py --vocabulary 256 --seeds 0 1 2\n"
        f"  {variable} python experiments/remove_the_excess.py --vocabulary 256 --seeds 0 1"
    )
    # the folder the environment names, which the commands need not set again
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))
    with pytest.raises(SystemExit) as stopped:
        style.load_runs(wanted[:2])
    assert stopped.value.code == (
        f"this script needs 1 run that is not saved in {tmp_path}:\n"
        "  gap_decides: vocabulary 256, seed 2, first onset 20, gap 10\n"
        "Run first:\n"
        "  python experiments/gap_decides.py --vocabulary 256 --seeds 2"
    )


def test_a_results_folder_that_does_not_exist_is_named_as_one(tmp_path):
    missing = tmp_path / "not made"  # with a space, which the command quotes
    with pytest.raises(SystemExit) as stopped:
        style.load_runs([gap_decides(0, vocabulary=4096), gap_decides(1, vocabulary=4096)], missing)
    assert stopped.value.code == (
        f"this script needs 2 runs, and the results folder {missing} does not exist:\n"
        "  gap_decides: vocabulary 4096, seed 0, first onset 20, gap 10\n"
        "  gap_decides: vocabulary 4096, seed 1, first onset 20, gap 10\n"
        "Run first:\n"
        f"  {RESULTS_VARIABLE}='{missing}' python experiments/gap_decides.py"
        " --vocabulary 4096 --seeds 0 1"
    )
    with pytest.raises(SystemExit) as stopped:
        style.load_runs([gap_decides(0)], missing)
    assert stopped.value.code.startswith(
        f"this script needs 1 run, and the results folder {missing} does not exist:\n"
    )
    assert not missing.exists()


def test_load_runs_refuses_a_run_saved_with_another_optimiser_and_names_its_folder(tmp_path):
    saved_run(tmp_path, gap_decides(0))
    other = gap_decides(1)._replace(optimiser=sgd(0.1))
    saved_run(tmp_path, other)
    with pytest.raises(SystemExit) as stopped:
        style.load_runs([gap_decides(0), gap_decides(1)], tmp_path)
    message = stopped.value.code
    assert isinstance(message, str) and str(tmp_path / "gap_decides") in message
    assert "Delete that folder to train the run again." in message


SWEEP = [sweep(seed, beta2, gap) for beta2, gap in ((0.99, 160), (0.999, 300)) for seed in (0, 1)]


def save_sweep_table(root, seeds, script="write_ratio_law"):
    """A hand-made table of beta2_sweep.py's runs, its rows not in the order a figure asks."""
    rows = [
        {"seed": seed, "gap": gap, "lesson_steps": 156, "beta2": beta2, "preference": value}
        for seed in reversed(seeds)
        for beta2, gap, value in ((0.999, 300, 0.25 + seed), (0.99, 160, 0.5 + seed))
    ]
    save_table(script, "beta2_sweep", rows, vocabulary=256, root=root)


def test_load_table_puts_its_rows_in_the_order_asked_for(tmp_path):
    save_sweep_table(tmp_path, (0, 1))
    table = style.load_table("write_ratio_law", "beta2_sweep", SWEEP, tmp_path)
    assert sorted(table) == ["beta2", "gap", "lesson_steps", "preference", "seed"]
    assert table["seed"].tolist() == [0, 1, 0, 1]
    assert table["beta2"].tolist() == [0.99, 0.99, 0.999, 0.999]
    assert table["gap"].tolist() == [160, 160, 300, 300]
    assert table["preference"].tolist() == [0.5, 1.5, 0.25, 1.25]


def test_load_table_says_what_to_run_when_no_table_is_saved(tmp_path):
    variable = f"{RESULTS_VARIABLE}={shlex.quote(str(tmp_path))}"
    with pytest.raises(SystemExit) as stopped:
        style.load_table("excess_and_decay", "beta2_sweep", SWEEP, tmp_path)
    assert stopped.value.code == (
        "this script needs the table that experiments/excess_and_decay.py saves of the runs of"
        f" beta2_sweep, and none is saved at vocabulary 256 in {tmp_path}\n"
        "Run first:\n"
        f"  {variable} python experiments/beta2_sweep.py --vocabulary 256 --seeds 0 1\n"
        f"  {variable} python experiments/excess_and_decay.py --vocabulary 256 --seeds 0 1"
    )
    # with the runs saved, the reading script alone
    for needed in SWEEP:
        saved_run(tmp_path, needed)
    with pytest.raises(SystemExit) as stopped:
        style.load_table("excess_and_decay", "beta2_sweep", SWEEP, tmp_path)
    assert stopped.value.code.splitlines()[1:] == [
        "Run first:",
        f"  {variable} python experiments/excess_and_decay.py --vocabulary 256 --seeds 0 1",
    ]


def test_load_table_refuses_a_table_of_other_seeds(tmp_path):
    for needed in SWEEP:
        saved_run(tmp_path, needed)
    variable = f"{RESULTS_VARIABLE}={shlex.quote(str(tmp_path))}"
    save_sweep_table(tmp_path, (0,))  # fewer seeds than asked for
    with pytest.raises(SystemExit) as stopped:
        style.load_table("write_ratio_law", "beta2_sweep", SWEEP, tmp_path)
    assert stopped.value.code == (
        "this script needs one row for each of 4 runs of beta2_sweep in the table that"
        f" experiments/write_ratio_law.py saved in {tmp_path}, and that table holds 2 rows of"
        " seed 0 where seeds 0, 1 are needed\n"
        "Run first:\n"
        f"  {variable} python experiments/write_ratio_law.py --vocabulary 256 --seeds 0 1"
    )
    save_sweep_table(tmp_path, (0, 1, 2))  # every row asked for, and more
    with pytest.raises(SystemExit) as stopped:
        style.load_table("write_ratio_law", "beta2_sweep", SWEEP, tmp_path)
    assert stopped.value.code.splitlines()[0].endswith(
        "that table holds 6 rows of seeds 0, 1, 2 where seeds 0, 1 are needed"
    )
    assert stopped.value.code.splitlines()[1:] == [
        "Draw with --seeds 0 1 2, or run first:",
        f"  {variable} python experiments/write_ratio_law.py --vocabulary 256 --seeds 0 1",
    ]
    # one seed needed: "is needed", as a person drawing the quick runs with --seeds 0 reads it
    with pytest.raises(SystemExit) as stopped:
        style.load_table(
            "write_ratio_law",
            "beta2_sweep",
            [each for each in SWEEP if each.key["seed"] == 0],
            tmp_path,
        )
    assert stopped.value.code == (
        "this script needs one row for each of 2 runs of beta2_sweep in the table that"
        f" experiments/write_ratio_law.py saved in {tmp_path}, and that table holds 6 rows of"
        " seeds 0, 1, 2 where seed 0 is needed\n"
        "Draw with --seeds 0 1 2, or run first:\n"
        f"  {variable} python experiments/write_ratio_law.py --vocabulary 256 --seeds 0"
    )


def test_load_table_refuses_a_table_older_than_a_run_it_needs(tmp_path):
    for needed in SWEEP:
        saved_run(tmp_path, needed)
    save_sweep_table(tmp_path, (0, 1))  # after the runs, as the reading script saves it
    loaded = style.load_table("write_ratio_law", "beta2_sweep", SWEEP, tmp_path)
    assert loaded["seed"].tolist() == [0, 1, 0, 1]  # no run is newer than the table
    # the third run saved again after the table, as when the sweep is trained again and the
    # reading script is not: its time of saving moved past any time a test runs at
    path = result_folder("beta2_sweep", root=tmp_path, **SWEEP[2].key) / "result.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"saved": "2100-01-01T00:00:00Z"}))
    folder = result_folder("write_ratio_law", root=tmp_path, vocabulary=256, table="beta2_sweep")
    made = json.loads((folder / "result.json").read_text())["saved"]
    with pytest.raises(SystemExit) as stopped:
        style.load_table("write_ratio_law", "beta2_sweep", SWEEP, tmp_path)
    assert stopped.value.code == (
        "this script needs the table that experiments/write_ratio_law.py saves of the runs of"
        f" beta2_sweep, and the one saved in {tmp_path} at {made} is older than 1 of the 4 runs"
        " it needs\n"
        "Run first:\n"
        f"  {RESULTS_VARIABLE}={shlex.quote(str(tmp_path))} python experiments/write_ratio_law.py"
        " --vocabulary 256 --seeds 0 1"
    )


def test_load_saved(tmp_path):
    thresholds = np.array([0.625, 1.0, 18.0, 0.0])
    save("write_ratio_law", root=tmp_path, vocabulary=256, table="thresholds", simulated=thresholds)
    loaded = style.load_saved("write_ratio_law", tmp_path, vocabulary=256, table="thresholds")
    assert loaded["simulated"].tolist() == [0.625, 1.0, 18.0, 0.0]
    with pytest.raises(SystemExit) as stopped:
        style.load_saved("write_ratio_law", tmp_path, vocabulary=4096, table="thresholds")
    assert stopped.value.code == (
        "this script needs the result that experiments/write_ratio_law.py saves under vocabulary"
        f" 4096, table thresholds, and none is saved in {tmp_path}\n"
        "Run first:\n"
        f"  {RESULTS_VARIABLE}={shlex.quote(str(tmp_path))} python experiments/write_ratio_law.py"
        " --vocabulary 4096"
    )


def sweep_table(root):
    return load("write_ratio_law", root=root, vocabulary=256, table="beta2_sweep")


def test_table_digest_tells_tables_apart_by_their_values_alone(tmp_path):
    save_sweep_table(tmp_path, (0, 1))
    first = style.table_digest(sweep_table(tmp_path))
    assert len(first) == 64 and int(first, 16) >= 0  # a sha256, in hex
    path = result_folder("write_ratio_law", root=tmp_path, vocabulary=256, table="beta2_sweep")
    record = json.loads((path / "result.json").read_text())
    # the same rows saved at another time: the same table
    record["saved"] = "2100-01-01T00:00:00Z"
    (path / "result.json").write_text(json.dumps(record))
    assert style.table_digest(sweep_table(tmp_path)) == first
    # other rows, or one value changed: another table
    save_sweep_table(tmp_path, (0, 1, 2))
    assert style.table_digest(sweep_table(tmp_path)) != first
    rows = [
        {"seed": seed, "gap": gap, "lesson_steps": 156, "beta2": beta2, "preference": value}
        for seed in (1, 0)
        for beta2, gap, value in ((0.999, 300, 0.25 + seed), (0.99, 160, 0.5 + seed))
    ]
    rows[0]["preference"] = 0.75
    save_table("write_ratio_law", "beta2_sweep", rows, vocabulary=256, root=tmp_path)
    assert style.table_digest(sweep_table(tmp_path)) != first


THRESHOLDS = np.array([0.625, 1.0, 18.0, 0.0])


def test_load_fitted_refuses_a_result_not_fitted_on_the_table_saved(tmp_path):
    save_sweep_table(tmp_path, (0, 1))
    fitted_on = np.array([style.table_digest(sweep_table(tmp_path))])
    key = dict(vocabulary=256, table="thresholds")
    save("write_ratio_law", root=tmp_path, simulated=THRESHOLDS, fitted_on=fitted_on, **key)
    loaded = style.load_fitted("write_ratio_law", "beta2_sweep", SWEEP, tmp_path, **key)
    assert loaded["simulated"].tolist() == [0.625, 1.0, 18.0, 0.0]
    refusal = (
        "this script needs the result that experiments/write_ratio_law.py saves under vocabulary"
        " 256, table thresholds, fitted on the table it saves of the runs of beta2_sweep, and the"
        f" one saved in {tmp_path} was not fitted on the table saved there\n"
        "Run first:\n"
        f"  {RESULTS_VARIABLE}={shlex.quote(str(tmp_path))} python experiments/write_ratio_law.py"
        " --vocabulary 256 --seeds 0 1"
    )
    # the table saved again and the thresholds not, as when the reading script stopped between
    # the two
    save_sweep_table(tmp_path, (0, 1, 2))
    with pytest.raises(SystemExit) as stopped:
        style.load_fitted("write_ratio_law", "beta2_sweep", SWEEP, tmp_path, **key)
    assert stopped.value.code == refusal
    # a result that records no table it was fitted on
    save("write_ratio_law", root=tmp_path, replace=True, simulated=THRESHOLDS, **key)
    with pytest.raises(SystemExit) as stopped:
        style.load_fitted("write_ratio_law", "beta2_sweep", SWEEP, tmp_path, **key)
    assert stopped.value.code == refusal
    # no result: what load_saved says
    with pytest.raises(SystemExit) as stopped:
        style.load_fitted("write_ratio_law", "beta2_sweep", SWEEP, tmp_path / "empty", **key)
    assert stopped.value.code.startswith(
        "this script needs the result that experiments/write_ratio_law.py saves under vocabulary"
        f" 256, table thresholds, and none is saved in {tmp_path / 'empty'}\n"
    )


@pytest.mark.parametrize(
    ("vocabulary", "name", "written"),
    [
        (524_288, "readout_by_gap", "readout_by_gap"),
        (4096, "readout_by_gap", "readout_by_gap_vocabulary_4096"),
        (256, "readouts_after_resets", "readouts_after_resets_vocabulary_256"),
    ],
)
def test_file_name(vocabulary, name, written):
    assert style.file_name(name, vocabulary) == written


def test_write_figure(tmp_path, capsys, monkeypatch):
    out = tmp_path / "made" / "here"
    path = style.write_figure(style.figure(2.7, 2.2), out, "panel", FULL_VOCABULARY)
    assert path == out / "panel.png" and capsys.readouterr().out == f"{path}\n"
    assert png_size(path) == (810, 660)  # 2.7 by 2.2 inches at 300 dots per inch
    style.write_figure(style.figure(3.9, 3.0), out, "panel", FULL_VOCABULARY)  # replaced
    assert png_size(path) == (1170, 900) and capsys.readouterr().out == f"{path}\n"
    quick = style.write_figure(style.figure(4.5, 2.4), out, "panel", 4096)
    assert quick == out / "panel_vocabulary_4096.png" and png_size(quick) == (1350, 720)
    assert png_size(path) == (1170, 900)  # a quick drawing never replaces a full-size one
    capsys.readouterr()
    monkeypatch.chdir(tmp_path)
    relative = style.write_figure(style.figure(3.6, 2.4), Path("drawn"), "panel", 256)
    assert relative == Path("drawn/panel_vocabulary_256.png")
    assert capsys.readouterr().out == "drawn/panel_vocabulary_256.png\n"
    assert png_size(tmp_path / relative) == (1080, 720)


@pytest.mark.parametrize(
    ("value", "digits", "signed", "written"),
    [
        (-0.7, 3, True, "−0.700"),
        (0.25, 3, True, "+0.250"),
        (0.0, 3, True, "+0.000"),
        (0.9, 3, False, "0.900"),
        (-0.125, 2, False, "−0.12"),
        (1234.4, 0, False, "1,234"),  # a comma between thousands
        (-12345.678, 1, True, "−12,345.7"),
        (math.nan, 3, False, "none"),
        (math.nan, 3, True, "none"),
    ],
)
def test_number(value, digits, signed, written):
    assert style.number(value, digits, signed=signed) == written


def test_number_writes_three_decimals_by_default():
    assert style.number(0.75) == "0.750"


def test_spread_heading_says_what_the_brackets_hold_where_there_are_any():
    assert style.spread_heading("less untouched", (0, 3)) == (
        "less untouched, mean [lowest, highest]"
    )
    # one seed: spread writes the value alone, so there are no brackets to explain
    assert style.spread_heading("less untouched", (3,)) == "less untouched"


def test_spread():
    assert style.spread(OverSeeds(-0.7, -0.8, -0.6, 2, 2), signed=True) == "−0.700 [−0.800, −0.600]"
    assert style.spread(OverSeeds(0.75, 0.6, 0.9, 2, 2)) == "0.750 [0.600, 0.900]"
    assert style.spread(OverSeeds(1200.0, 1100.0, 1300.0, 6, 6), 0) == "1,200 [1,100, 1,300]"
    # two seeds that agree keep their brackets; a value of one seed is written alone, with no
    # brackets of two equal numbers
    assert style.spread(OverSeeds(0.5, 0.5, 0.5, 2, 2), 2) == "0.50 [0.50, 0.50]"
    assert style.spread(OverSeeds(0.5, 0.5, 0.5, 1, 2), 2) == "0.50"
    assert style.spread(OverSeeds(-0.25, -0.25, -0.25, 1, 1), signed=True) == "−0.250"
    assert style.spread(OverSeeds(math.nan, math.nan, math.nan, 0, 2)) == "none"


HEADER = ("gap", "condition", "seed 0", "mean", "less untouched")
ROWS = [
    ("300", "untouched", "0.900", "0.750", ""),
    ("3,000", "reset v, counters kept", "0.100", "0.050", "−0.700 [−0.800, −0.600]"),
]


def test_write_table(tmp_path, capsys):
    paths = style.write_table(HEADER, ROWS, tmp_path / "tables", "readouts", 256)
    folder = tmp_path / "tables"
    assert paths == (folder / "readouts_vocabulary_256.md", folder / "readouts_vocabulary_256.tex")
    assert capsys.readouterr().out == f"{paths[0]}\n{paths[1]}\n"
    assert paths[0].read_text() == (
        "| gap | condition | seed 0 | mean | less untouched |\n"
        "|---|---|---|---|---|\n"
        "| 300 | untouched | 0.900 | 0.750 |  |\n"
        "| 3,000 | reset v, counters kept | 0.100 | 0.050 | −0.700 [−0.800, −0.600] |\n"
    )
    assert paths[1].read_text() == (
        "\\begin{tabular}{lllll}\n"
        "\\toprule\n"
        "gap & condition & seed 0 & mean & less untouched \\\\\n"
        "\\midrule\n"
        "300 & untouched & 0.900 & 0.750 &  \\\\\n"
        "3,000 & reset v, counters kept & 0.100 & 0.050 & $-$0.700 [$-$0.800, $-$0.600] \\\\\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
    )
    assert style.LATEX == {"−": "$-$", "_": "\\_", "%": "\\%", "&": "\\&", "#": "\\#"}
    style.write_table(("a",), [("100% & #1_b",)], tmp_path, "escaped", FULL_VOCABULARY)
    assert (tmp_path / "escaped.tex").read_text().splitlines()[4] == "100\\% \\& \\#1\\_b \\\\"
    assert (tmp_path / "escaped.md").read_text().splitlines()[2] == "| 100% & #1_b |"


@pytest.mark.parametrize(
    "rows",
    [
        [("300", "cap")],  # fewer cells than the header
        [("300", "cap", "0.1", "0.1", "", "")],  # more
        [("300", "cap|zero", "0.1", "0.1", "")],  # breaks the Markdown table
        [("300", "cap\nzero", "0.1", "0.1", "")],
        *([("300", f"cap{character}", "0.1", "0.1", "")] for character in "\\${}~^"),
        [("300", "cap", "0.1", "0.1", "≤ 0.2")],  # outside ASCII, and not one LATEX maps
        [("[0.1, 0.2]", "cap", "0.1", "0.1", "")],  # read by LaTeX as an argument of the \\
    ],
)
def test_write_table_refusals_write_nothing(tmp_path, rows):
    with pytest.raises(ValueError):
        style.write_table(HEADER, [ROWS[0], *rows], tmp_path / "tables", "refused", 256)
    assert not (tmp_path / "tables").exists()


def test_png_size(tmp_path):
    path = tmp_path / "small.png"
    style.figure(2.7, 2.2).savefig(path, dpi=10)  # 2.7 by 2.2 inches at 10 dots per inch
    assert png_size(path) == (27, 22)
    (tmp_path / "text.png").write_text("not an image")
    with pytest.raises(AssertionError):
        png_size(tmp_path / "text.png")


def labelled():
    """A figure 2.7 by 2.2 inches with one axes in its middle, and the axes."""
    fig = style.figure(2.7, 2.2)
    return fig, fig.add_axes((0.25, 0.25, 0.5, 0.5))


def test_crossings_of_labels_placed_in_a_figure():
    fig, axes = labelled()
    axes.text(0.5, 0.5, "inside", transform=axes.transAxes, ha="center", va="center")
    axes.text(0.5, 1.2, "above the axes", transform=axes.transAxes, ha="center")
    axes.annotate("pointing", xy=(0.2, 0.2), xytext=(0.1, 0.1), textcoords="axes fraction")
    axes.text(0.5, 0.9, "", transform=axes.transAxes)  # empty: not a label
    hidden = axes.text(0.5, 0.5, "hidden", transform=axes.transAxes)
    hidden.set_visible(False)
    fig.text(0.02, 0.02, "in a corner")
    assert crossings(fig) == []
    axes.text(0.5, 0.5, "on top", transform=axes.transAxes, ha="center", va="center")
    axes.text(0.98, 0.3, "half out", transform=axes.transAxes)
    fig.text(0.99, 0.5, "past the edge")
    assert crossings(fig) == [
        "'inside' overlaps 'on top'",
        "'half out' crosses the edge of its axes",
        "'past the edge' passes the edge of the figure",
    ]


def test_assert_clear_of_the_axes():
    fig, _ = labelled()
    style.note(fig, 256, [0])  # at the bottom right
    # a legend under the axes at the left: clear of the axes and their tick labels, and of the note
    legend = fig.legend(
        handles=[style.Line2D([], [], label="one seed")],
        loc="lower left",
        bbox_to_anchor=(0.02, 0.02),
    )
    assert_clear_of_the_axes(fig)
    legend.set_bbox_to_anchor((0.3, 0.5))  # over the axes
    with pytest.raises(AssertionError):
        assert_clear_of_the_axes(fig)
    legend.set_bbox_to_anchor((0.6, 0.0))  # under the axes, over the note
    with pytest.raises(AssertionError):
        assert_clear_of_the_axes(fig)
    # clear of the axes and of the note, but passing the figure's left edge, then its top
    legend.set_bbox_to_anchor((-0.05, 0.02))
    with pytest.raises(AssertionError, match="passes the edge of the figure"):
        assert_clear_of_the_axes(fig)
    legend.set_loc("upper right")
    legend.set_bbox_to_anchor((0.98, 1.05))
    with pytest.raises(AssertionError, match="passes the edge of the figure"):
        assert_clear_of_the_axes(fig)
