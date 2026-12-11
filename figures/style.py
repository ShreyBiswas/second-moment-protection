"""What the figure scripts share: the house style as exact values, the command line, how saved
runs and tables are found, and how a figure or a table is written."""

import argparse
import hashlib
import json
import math
import shlex
from pathlib import Path
from typing import NamedTuple

from second_moment_protection import results
from second_moment_protection.arguments import check_arguments, parser
from second_moment_protection.schedule import Schedule
from second_moment_protection.statistics import HELD_CUTOFF, OverSeeds
from second_moment_protection.task import FULL_VOCABULARY

# The figure scripts take Figure, Line2D and Patch from here and import nothing from matplotlib
# themselves, so that without matplotlib each of them stops here, with the extra to install.
try:
    import matplotlib
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch as Patch
    from matplotlib.transforms import ScaledTranslation
except ImportError:
    raise SystemExit(
        'the figure scripts need matplotlib; install it with: pip install -e ".[figures]"'
    ) from None

RUST = "#a6512f"  # the first lesson's span; the taught rows; beta2 0.999
BLUE = "#3a78b0"  # the second lesson's span; beta2 0.9999
GOLD = "#b0901f"  # beta2 0.99
GREY = "#8a8474"  # the ordinary rows: their band and their median
INK = "#2b2823"  # text; a seed's curve or point; a mean over seeds; a capped trace
MUTED = "#6b665c"  # tick labels; the line that says what was drawn
RULE = "#d8d3c8"  # spines; the line at one half; an identity line
WHITE = "#ffffff"  # every background
# A beta2 is never told by colour alone: it also has a marker.
BETA2 = {0.99: (GOLD, "o"), 0.999: (RUST, "s"), 0.9999: (BLUE, "^")}  # colour and marker

DPI = 300
TEXT_SIZE = 7.0  # points: axis labels, panel titles
SMALL_SIZE = 6.0  # points: tick labels, legends, annotations, the line that says what was drawn
LINE_WIDTH = 1.4  # points: a mean over seeds, a trace
SEED_WIDTH = 0.6  # points: one seed's curve
THIN_WIDTH = 0.5  # points: a spine, a tick, the line at one half
MARKER_SIZE = 4.0  # points: a mean over seeds
SEED_MARKER_SIZE = 2.5  # points: one seed
FAINT = 0.35  # the alpha of one seed's curve or point
SPAN_ALPHA = 0.15  # a lesson's span
BAND_ALPHA = 0.30  # a band from a lowest to a highest value, or between two percentiles
FONT = "DejaVu Sans"

RC = {
    "font.family": [FONT],
    "font.size": TEXT_SIZE,
    "mathtext.fontset": "dejavusans",
    "text.color": INK,
    "axes.edgecolor": RULE,
    "axes.labelcolor": INK,
    "axes.labelsize": TEXT_SIZE,
    "axes.titlesize": TEXT_SIZE,
    "axes.linewidth": THIN_WIDTH,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": SMALL_SIZE,
    "ytick.labelsize": SMALL_SIZE,
    "xtick.major.width": THIN_WIDTH,
    "ytick.major.width": THIN_WIDTH,
    "xtick.minor.width": THIN_WIDTH,
    "ytick.minor.width": THIN_WIDTH,
    "legend.fontsize": SMALL_SIZE,
    "legend.frameon": False,
    "lines.linewidth": LINE_WIDTH,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
    "savefig.facecolor": WHITE,
}


def figure(width: float, height: float) -> Figure:
    """A new figure width by height inches, in the house style.

    Sets matplotlib's rcParams to RC, for the process, then returns
    Figure(figsize=(width, height), dpi=DPI). Every figure script starts here."""
    matplotlib.rcParams.update(RC)
    return Figure(figsize=(width, height), dpi=DPI)


def plain_axes(axes) -> None:
    """Dress axes: no top and no right spine."""
    axes.spines[["top", "right"]].set_visible(False)


def preference_axis(axes, which: str = "y") -> None:
    """Make one axis of axes the first-lesson preference: limits (-0.03, 1.03), ticks at 0, 0.5
    and 1, the label "first-lesson preference". which is "y" or "x"; ValueError otherwise."""
    if which == "y":
        set_limits, axis, set_label = axes.set_ylim, axes.yaxis, axes.set_ylabel
    elif which == "x":
        set_limits, axis, set_label = axes.set_xlim, axes.xaxis, axes.set_xlabel
    else:
        raise _not_an_axis(which)
    set_limits(-0.03, 1.03)
    # the labels written out: the default formatter would write "0.0" and "1.0"
    axis.set_ticks([0, 0.5, 1], ["0", "0.5", "1"])
    set_label("first-lesson preference")


def held_line(axes, which: str = "y") -> Line2D:
    """The line at statistics.HELD_CUTOFF, across the axis the preference is on: horizontal for
    "y", vertical for "x". RULE, THIN_WIDTH, dashed, drawn below the data. The only place the line
    at one half is drawn; the value is the library's."""
    if which == "y":
        draw = axes.axhline
    elif which == "x":
        draw = axes.axvline
    else:
        raise _not_an_axis(which)
    # zorder 1: below a data line, whose zorder is 2
    return draw(HELD_CUTOFF, color=RULE, linewidth=THIN_WIDTH, linestyle="--", zorder=1)


def _not_an_axis(which) -> ValueError:
    """The refusal of preference_axis and held_line when which is neither "x" nor "y"."""
    return ValueError(f'which must be "x" or "y", not {which!r}')


def shade_lessons(axes, schedule: Schedule) -> tuple:
    """Shade the two lessons of schedule on a step axis and return the two spans: axvspan from
    first_lesson.onset to first_lesson.exit in RUST and from second_lesson.onset to
    second_lesson.exit in BLUE, both at SPAN_ALPHA with no edge."""
    return tuple(
        axes.axvspan(
            lesson.onset, lesson.exit, color=colour, alpha=SPAN_ALPHA, linewidth=0, zorder=0
        )
        for lesson, colour in ((schedule.first_lesson, RUST), (schedule.second_lesson, BLUE))
    )


def sideways(axes, points: float):
    """The data transform of axes, moved `points` to the right on the image, or to the left when
    negative: for marks of equal value that must not cover each other. The values a line holds
    stay the ones it was given."""
    return axes.transData + ScaledTranslation(points / 72, 0, axes.figure.dpi_scale_trans)


def seeds_text(seeds) -> str:
    """ "seed 0" for one seed, "seeds 0, 1, 2" for more, in the order given; ValueError for
    none."""
    seeds = list(seeds)
    if not seeds:
        raise ValueError("seeds must hold at least one seed")
    if len(seeds) == 1:
        return f"seed {seeds[0]}"
    return "seeds " + ", ".join(str(seed) for seed in seeds)


def note(fig: Figure, vocabulary: int, seeds) -> None:
    """Write on the figure what it was drawn from, so a drawing of a quick run cannot pass for a
    full-size one: f"{vocabulary:,} tokens per vocabulary, {seeds_text(seeds)}", with
    fig.text(0.995, 0.012, ..., ha="right", va="bottom", fontsize=SMALL_SIZE, color=MUTED).
    Every image carries it once; a script leaves it room below its axes."""
    fig.text(
        0.995,
        0.012,
        f"{vocabulary:,} tokens per vocabulary, {seeds_text(seeds)}",
        ha="right",
        va="bottom",
        fontsize=SMALL_SIZE,
        color=MUTED,
    )


OUT = Path(__file__).resolve().parent / "out"  # where a script writes unless --out says otherwise


def command_line(description: str, seeds, arguments=None) -> argparse.Namespace:
    """The four options of every figure script: .vocabulary (int), .seeds (list of int),
    .results (Path or None) and .out (Path).

    The parser is arguments.parser(description, seeds), with two options more. --results FOLDER:
    the results folder; None when not given, which the library reads as the folder
    RESULTS_VARIABLE names or its default. --out FOLDER: where to write; OUT when not given.
    arguments=None reads sys.argv[1:]. A vocabulary or seeds that arguments.check_arguments
    refuses end the script with the usage message and exit status 2."""
    made = parser(description, seeds)
    made.add_argument(
        "--results",
        type=Path,
        default=None,
        metavar="FOLDER",
        help=f"the results folder (default: {results.RESULTS_VARIABLE} if set, else results/)",
    )
    made.add_argument(
        "--out",
        type=Path,
        default=OUT,
        metavar="FOLDER",
        help="the folder to write into, made if missing (default: figures/out/)",
    )
    given = made.parse_args(arguments)
    try:
        check_arguments(given.vocabulary, given.seeds, seeds)
    except ValueError as error:
        made.error(str(error))
    return given


class Needed(NamedTuple):
    """One saved run that a script needs."""

    script: str  # the experiment script that saves it: "gap_decides"
    key: dict  # the key it is saved under, its vocabulary and seed included
    schedule: Schedule  # what the run must have been made with
    optimiser: object  # the optimiser it started with: adam(), adam(0.99)


def load_runs(needed, root: Path | None = None) -> list:
    """The saved run of each entry of needed, in order, each read with
    results.load_run(script, schedule=, optimiser=, root=root, **key).

    Stops the program with one SystemExit, before anything is loaded, when runs are not saved
    (results.saved), naming all of them, the folder looked in and what to run:
        this script needs <n> runs that are not saved in <results_root(root)>:
      ("this script needs 1 run that is not saved in <folder>:" for one; "this script needs <n>
      runs, and the results folder <folder> does not exist:" when the folder is not there)
          <script>: <results.label(key.items())>
          ...
        Run first:
          python experiments/<script>.py --vocabulary <V> --seeds <s> <s> ...
          ...
      (one command for each experiment script, in the order its first missing run is met, with
      the vocabulary of its missing runs and their seeds, increasing, each once; with root given,
      each command begins with RESULTS_VARIABLE=<shlex.quote(str(root))> and a space, so that the
      experiment saves where the script reads)
    Stops with SystemExit(str(error)) when load_run refuses a run saved with another schedule or
    optimiser; that message names the run's folder."""
    needed = list(needed)
    missing = [each for each in needed if not results.saved(each.script, root=root, **each.key)]
    if missing:
        folder = results.results_root(root)
        runs = _count(len(missing), "run")
        if not folder.exists():
            heading = f"this script needs {runs}, and the results folder {folder} does not exist:"
        elif len(missing) == 1:
            heading = f"this script needs {runs} that is not saved in {folder}:"
        else:
            heading = f"this script needs {runs} that are not saved in {folder}:"
        # a missing run is named as, for example,
        #   gap_decides: vocabulary 4096, seed 0, first onset 1500, gap 300
        named = [f"  {each.script}: {results.label(each.key.items())}" for each in missing]
        commands = _commands([(each.script, each.key) for each in missing], root)
        raise SystemExit("\n".join([heading, *named, "Run first:", *commands]))
    try:
        return [
            results.load_run(
                each.script,
                schedule=each.schedule,
                optimiser=each.optimiser,
                root=root,
                **each.key,
            )
            for each in needed
        ]
    except ValueError as error:
        raise SystemExit(str(error)) from None


def load_table(script: str, source: str, needed, root: Path | None = None) -> dict:
    """The table that the reading script `script` saved of the runs of `source`, as
    {column: array}, checked to hold exactly one row for each run of needed and with its rows put
    in the order of needed.

    The table is results.load(script, root=root, vocabulary=<the vocabulary of needed>,
    table=source). A row is the row of a needed run when its key columns (every key value of the
    run but the vocabulary) equal the run's. Stops the program with SystemExit:
    when no table is saved:
        this script needs the table that experiments/<script>.py saves of the runs of <source>,
        and none is saved at vocabulary <V> in <folder>
    when the table's rows are not those needed:
        this script needs one row for each of <n> runs of <source> in the table that
        experiments/<script>.py saved in <folder>, and that table holds <r> rows of
        <seeds_text(its seeds)> where <seeds_text(the seeds needed)> are needed
      ("is needed" for one seed needed; followed, when the table holds every row needed and
       more, by the line
        Draw with --seeds <its seeds>, or run first:
       in place of "Run first:")
    when a needed run that is saved was saved after the table, as when the sweep was trained
    again and the reading script was not run again (provenance["saved"] of each, UTC to the
    second, compared as text):
        this script needs the table that experiments/<script>.py saves of the runs of <source>,
        and the one saved in <folder> at <the table's time> is older than <k> of the <n> runs
        it needs
    Each message ends with what to run, in the words of load_runs:
        Run first:
          python experiments/<source>.py --vocabulary <V> --seeds ...
          python experiments/<script>.py --vocabulary <V> --seeds <the seeds needed>
      (the first only when a needed run of the source is not saved)"""
    needed = list(needed)
    vocabulary = needed[0].key["vocabulary"]
    seeds = sorted({each.key["seed"] for each in needed})
    folder = results.results_root(root)
    asked = f"the table that experiments/{script}.py saves of the runs of {source}"

    def stop(first_line: str, run_first: str = "Run first:") -> SystemExit:
        """The SystemExit that names what is wrong with the table, then what to run."""
        missing = [
            (source, each.key)
            for each in needed
            if not results.saved(source, root=root, **each.key)
        ]
        commands = [*_commands(missing, root), _command(script, vocabulary, seeds, root)]
        return SystemExit("\n".join([first_line, run_first, *commands]))

    if not results.saved(script, root=root, vocabulary=vocabulary, table=source):
        raise stop(
            f"this script needs {asked}, and none is saved at vocabulary {vocabulary} in {folder}"
        )
    table = results.load(script, root=root, vocabulary=vocabulary, table=source)
    names = [name for name in needed[0].key if name != "vocabulary"]
    rows = {}  # a row's key columns, through tolist(), then the indices of the rows that hold them
    for index, key in enumerate(zip(*(table[name].tolist() for name in names), strict=True)):
        rows.setdefault(key, []).append(index)
    found = [rows.get(tuple(each.key[name] for name in names), []) for each in needed]
    held = len(table["seed"])
    if held != len(needed) or any(len(each) != 1 for each in found):
        its_seeds = sorted(set(table["seed"].tolist()))
        needs = "is needed" if len(seeds) == 1 else "are needed"
        first_line = (
            f"this script needs one row for each of {_count(len(needed), 'run')} of {source} in"
            f" the table that experiments/{script}.py saved in {folder}, and that table holds"
            f" {_count(held, 'row')} of {seeds_text(its_seeds)} where {seeds_text(seeds)} {needs}"
        )
        if all(len(each) == 1 for each in found):
            raise stop(first_line, f"Draw with --seeds {_words(its_seeds)}, or run first:")
        raise stop(first_line)
    made = table["provenance"]["saved"]
    later = [
        each
        for each in needed
        if results.saved(source, root=root, **each.key)
        and results.load(source, root=root, **each.key)["provenance"]["saved"] > made
    ]
    if later:
        raise stop(
            f"this script needs {asked}, and the one saved in {folder} at {made} is older than"
            f" {len(later)} of the {len(needed)} runs it needs"
        )
    order = [each[0] for each in found]
    return {
        name: values[order] for name, values in table.items() if name not in ("key", "provenance")
    }


def load_saved(script: str, root: Path | None = None, **key) -> dict:
    """results.load(script, root=root, **key), for a result saved beside a table, such as the
    thresholds; stops with the first message of load_table, naming the result's key in place of
    the table, when it is not saved."""
    if not results.saved(script, root=root, **key):
        raise SystemExit(
            "\n".join(
                [
                    f"this script needs the result that experiments/{script}.py saves under"
                    f" {results.label(key.items())}, and none is saved in"
                    f" {results.results_root(root)}",
                    "Run first:",
                    _command(script, key["vocabulary"], None, root),
                ]
            )
        )
    return results.load(script, root=root, **key)


def table_digest(table: dict) -> str:
    """What tells one saved table from another: the sha256, in hex, of the table's columns, each
    as the list of its values, written as JSON with the columns sorted by name. The entries "key"
    and "provenance" that results.load adds play no part, so a table saved again with the same
    rows has the same digest. experiments/write_ratio_law.py computes it the same way and saves it
    with the thresholds as "fitted_on"."""
    columns = {
        name: values.tolist() for name, values in table.items() if name not in ("key", "provenance")
    }
    return hashlib.sha256(json.dumps(columns, sort_keys=True).encode("utf-8")).hexdigest()


def load_fitted(script: str, source: str, needed, root: Path | None = None, **key) -> dict:
    """load_saved(script, root, **key), for a result that the reading script `script` fitted on
    its table of the runs of `source`, such as the thresholds, checked to have been fitted on the
    table saved now: the result's entry "fitted_on" must hold table_digest of the table saved
    under (key["vocabulary"], table=source).

    Stops as load_saved does when the result is not saved. Stops with SystemExit when it records
    another table or none, as when the reading script saved a new table and stopped before it
    saved the result:
        this script needs the result that experiments/<script>.py saves under <key>, fitted on
        the table it saves of the runs of <source>, and the one saved in <folder> was not fitted
        on the table saved there
        Run first:
          python experiments/<script>.py --vocabulary <V> --seeds <the seeds of needed>"""
    fitted = load_saved(script, root, **key)
    vocabulary = key["vocabulary"]
    table = (
        results.load(script, root=root, vocabulary=vocabulary, table=source)
        if results.saved(script, root=root, vocabulary=vocabulary, table=source)
        else None
    )
    recorded = fitted["fitted_on"].tolist() if "fitted_on" in fitted else None
    if table is None or recorded != [table_digest(table)]:
        seeds = sorted({each.key["seed"] for each in needed})
        raise SystemExit(
            "\n".join(
                [
                    f"this script needs the result that experiments/{script}.py saves under"
                    f" {results.label(key.items())}, fitted on the table it saves of the runs of"
                    f" {source}, and the one saved in {results.results_root(root)} was not fitted"
                    " on the table saved there",
                    "Run first:",
                    _command(script, vocabulary, seeds, root),
                ]
            )
        )
    return fitted


def _count(count: int, thing: str) -> str:
    """ "1 run" for one, "2 runs" for more."""
    return f"{count} {thing}" if count == 1 else f"{count} {thing}s"


def _words(values) -> str:
    """Values as a command line takes them: "0 1 2"."""
    return " ".join(str(value) for value in values)


def _command(script: str, vocabulary: int, seeds, root: Path | None) -> str:
    """The line that runs experiments/<script>.py at vocabulary, with --seeds when seeds is not
    None, after RESULTS_VARIABLE set to root when root is given, so that the experiment saves
    where the figure script reads."""
    words = f"python experiments/{script}.py --vocabulary {vocabulary}"
    if seeds is not None:
        words += f" --seeds {_words(seeds)}"
    if root is not None:
        words = f"{results.RESULTS_VARIABLE}={shlex.quote(str(root))} {words}"
    return f"  {words}"


def _commands(missing, root: Path | None) -> list[str]:
    """The lines that make the missing runs, given as (script, key) pairs: one for each script
    and vocabulary, in the order the first of its runs is met, with their seeds increasing,
    each once."""
    seeds = {}
    for script, key in missing:
        seeds.setdefault((script, key["vocabulary"]), set()).add(key["seed"])
    return [
        _command(script, vocabulary, sorted(each), root)
        for (script, vocabulary), each in seeds.items()
    ]


def file_name(name: str, vocabulary: int) -> str:
    """name at the full vocabulary; f"{name}_vocabulary_{vocabulary}" at any other, so that a
    drawing of a quick run never replaces a full-size one."""
    return name if vocabulary == FULL_VOCABULARY else f"{name}_vocabulary_{vocabulary}"


def write_figure(fig: Figure, out: Path, name: str, vocabulary: int) -> Path:
    """Save fig as <out>/<file_name(name, vocabulary)>.png at DPI, print the path, return it.
    out is made if it is not there; a file of that name is replaced. Never bbox_inches."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{file_name(name, vocabulary)}.png"
    # no bbox_inches: it would crop the image and change its size in pixels
    fig.savefig(path, dpi=DPI)
    print(path)
    return path


def number(value: float, digits: int = 3, *, signed: bool = False) -> str:
    """value with digits decimals and a comma between thousands, with "−" (U+2212) for a minus;
    signed puts "+" before a value that is not negative; "none" for NaN, the readout of a run that
    has none."""
    # number(-0.7, 3, signed=True) -> "−0.700"; number(0.25, 3, signed=True) -> "+0.250";
    # number(1234.4, 0) -> "1,234"
    if math.isnan(value):
        return "none"
    written = f"{value:+,.{digits}f}" if signed else f"{value:,.{digits}f}"
    return written.replace("-", "−")


def spread(values: OverSeeds, digits: int = 3, *, signed: bool = False) -> str:
    """The mean, then the lowest and the highest in brackets, each as number writes it:
    "−0.700 [−0.800, −0.600]". The value alone when one seed has a value, so that no bracket holds
    two equal numbers: "−0.700". "none" when no seed has a value."""
    if values.counted == 0:
        return "none"
    if values.counted == 1:
        return number(values.mean, digits, signed=signed)
    mean, low, high = (
        number(each, digits, signed=signed) for each in (values.mean, values.low, values.high)
    )
    return f"{mean} [{low}, {high}]"


def spread_heading(name: str, seeds) -> str:
    """The heading of a column that spread writes, which says what its brackets hold:
    f"{name}, mean [lowest, highest]" for more than one seed, and name alone for one, whose value
    is written without brackets."""
    return f"{name}, mean [lowest, highest]" if len(list(seeds)) > 1 else name


# How a character of a cell is written in a LaTeX table (a test pins it).
LATEX = {"−": "$-$", "_": "\\_", "%": "\\%", "&": "\\&", "#": "\\#"}
# What no cell may hold: "|" and a newline break the Markdown table, and LaTeX reads the others as
# its own
_UNWRITTEN = "|\n\\${}~^"


def write_table(header, rows, out: Path, name: str, vocabulary: int) -> tuple[Path, Path]:
    r"""Write one table twice, as <out>/<file_name(name, vocabulary)>.md and .tex; print and return
    the two paths.

    header is a sequence of str and rows a sequence of sequences of str, one cell per column. The
    Markdown file is a pipe table: the header, a line of ---, one line per row. The LaTeX file is
    a tabular and nothing else, no caption and no table environment:
        \begin{tabular}{<one l per column>}
        \toprule
        <header cells joined by " & "> \\
        \midrule
        <one line per row> \\
        \bottomrule
        \end{tabular}
    In the LaTeX file each cell is escaped by LATEX. Refused (ValueError), before any file is
    written: a row whose length is not the header's; a cell holding "|", a newline, one of
    \ $ { } ~ ^, or a character outside ASCII that LATEX does not map; and a row whose first cell
    begins with "[", which LaTeX would read as an argument of the line break before it."""
    header = tuple(header)
    rows = [tuple(row) for row in rows]
    # the header is checked as a row: LaTeX would read its "[" as an argument of \toprule
    for index, row in enumerate([header, *rows]):
        where = "the header" if index == 0 else f"row {index}"
        if len(row) != len(header):
            raise ValueError(f"{where} has {len(row)} cells, and the header {len(header)}")
        if row[0].startswith("["):
            raise ValueError(
                f"{where} begins with {row[0]!r}, which LaTeX would read as an argument of the"
                " command before it"
            )
        for cell in row:
            for character in cell:
                if character in _UNWRITTEN or not (character.isascii() or character in LATEX):
                    raise ValueError(
                        f"{where} holds {cell!r}, whose {character!r} a table cannot hold"
                    )
    out.mkdir(parents=True, exist_ok=True)
    markdown = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * len(header)) + "|",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]
    latex = [
        "\\begin{tabular}{" + "l" * len(header) + "}",
        "\\toprule",
        _latex_line(header),
        "\\midrule",
        *(_latex_line(row) for row in rows),
        "\\bottomrule",
        "\\end{tabular}",
    ]
    written = file_name(name, vocabulary)
    paths = (out / f"{written}.md", out / f"{written}.tex")
    for path, lines in zip(paths, (markdown, latex), strict=True):
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")  # the Markdown holds "−"
        print(path)
    return paths


def _latex_line(cells) -> str:
    """One line of a tabular: the cells escaped character by character through LATEX, joined by
    " & ", then the line break."""
    escaped = ("".join(LATEX.get(character, character) for character in cell) for cell in cells)
    return " & ".join(escaped) + " \\\\"
