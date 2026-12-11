import dataclasses
import shlex
import shutil

import pytest

import readout_tables
import weaker_second_lesson_table
from second_moment_protection.results import RESULTS_VARIABLE, result_folder, save
from tests.drawing import saved_run
from tests.small import experiment, synthetic_run

pytestmark = pytest.mark.filterwarnings("error")

VOCABULARY = 256
SEEDS = (0, 3)
ANSWERS = 2240  # probe rows: k answers naming the first lesson's class give a preference k / 2240
# Hand-made readouts of the two seeds, every one different. Within a cell the two sum to a
# multiple of 0.05, so every mean and paired difference has three exact decimals.
READOUTS = {
    (300, "untouched"): (0.900, 0.700),
    (300, "cap"): (0.100, 0.000),
    (300, "zero"): (0.450, 0.650),
    (300, "beta2 0.99"): (0.975, 0.725),
    (300, "beta2 0.9"): (0.850, 0.800),
    (300, "reset both, counters kept"): (0.400, 0.150),
    (300, "reset v, counters kept"): (0.550, 0.250),
    (300, "reset v, counters restarted"): (0.275, 0.125),
    (3000, "untouched"): (0.200, 0.300),
    (3000, "cap"): (0.025, 0.075),
    (3000, "zero"): (0.600, 0.950),
    (3000, "beta2 0.99"): (0.325, 0.375),
    (3000, "beta2 0.9"): (0.750, 0.350),
    (3000, "reset both, counters kept"): (0.175, 0.225),
    (3000, "reset v, counters kept"): (0.425, 0.475),
    (3000, "reset v, counters restarted"): (0.825, 0.775),
}
# Two runs in which some answers at the readout name neither lesson's class: (gap, condition,
# seed) -> (answers naming the first lesson's class, answers naming neither). 0 of 1,792 decisive
# answers is 0.0 with a decisive share of 0.8; 1,008 of 1,680 is 0.6 with a share of 0.75.
UNDECIDED = {(300, "cap", 3): (0, 448), (3000, "zero", 0): (1008, 560)}
# the column of paired differences says what its brackets hold
DIFFERENCE = "less untouched, mean [lowest, highest]"
HEADER = ("gap", "condition", "seed 0", "seed 3", "mean", DIFFERENCE, "decisive")
ROWS = [
    ("300", "untouched", "0.900", "0.700", "0.800", "", "1.000"),
    ("300", "cap", "0.100", "0.000", "0.050", "−0.750 [−0.800, −0.700]", "0.900"),
    ("300", "zero", "0.450", "0.650", "0.550", "−0.250 [−0.450, −0.050]", "1.000"),
    ("300", "beta2 0.99", "0.975", "0.725", "0.850", "+0.050 [+0.025, +0.075]", "1.000"),
    ("300", "beta2 0.9", "0.850", "0.800", "0.825", "+0.025 [−0.050, +0.100]", "1.000"),
    (
        "300",
        "reset both, counters kept",
        "0.400",
        "0.150",
        "0.275",
        "−0.525 [−0.550, −0.500]",
        "1.000",
    ),
    (
        "300",
        "reset v, counters kept",
        "0.550",
        "0.250",
        "0.400",
        "−0.400 [−0.450, −0.350]",
        "1.000",
    ),
    (
        "300",
        "reset v, counters restarted",
        "0.275",
        "0.125",
        "0.200",
        "−0.600 [−0.625, −0.575]",
        "1.000",
    ),
    ("3,000", "untouched", "0.200", "0.300", "0.250", "", "1.000"),
    ("3,000", "cap", "0.025", "0.075", "0.050", "−0.200 [−0.225, −0.175]", "1.000"),
    ("3,000", "zero", "0.600", "0.950", "0.775", "+0.525 [+0.400, +0.650]", "0.875"),
    ("3,000", "beta2 0.99", "0.325", "0.375", "0.350", "+0.100 [+0.075, +0.125]", "1.000"),
    ("3,000", "beta2 0.9", "0.750", "0.350", "0.550", "+0.300 [+0.050, +0.550]", "1.000"),
    (
        "3,000",
        "reset both, counters kept",
        "0.175",
        "0.225",
        "0.200",
        "−0.050 [−0.075, −0.025]",
        "1.000",
    ),
    (
        "3,000",
        "reset v, counters kept",
        "0.425",
        "0.475",
        "0.450",
        "+0.200 [+0.175, +0.225]",
        "1.000",
    ),
    (
        "3,000",
        "reset v, counters restarted",
        "0.825",
        "0.775",
        "0.800",
        "+0.550 [+0.475, +0.625]",
        "1.000",
    ),
]
# The weaker second lesson: within each seed every cell differs, and so do the two seeds of a cell.
WEAKER = {
    (300, 0.3, "untouched"): (0.950, 0.850),
    (300, 0.3, "cap"): (0.050, 0.150),
    (300, 0.3, "beta2 0.99"): (0.925, 0.775),
    (300, 0.3, "beta2 0.9"): (0.700, 0.800),
    (300, 0.1, "untouched"): (0.975, 0.875),
    (300, 0.1, "cap"): (0.075, 0.125),
    (300, 0.1, "beta2 0.99"): (0.900, 0.750),
    (300, 0.1, "beta2 0.9"): (0.675, 0.825),
    (300, 0.03, "untouched"): (1.000, 0.950),
    (300, 0.03, "cap"): (0.000, 0.100),
    (300, 0.03, "beta2 0.99"): (0.875, 0.925),
    (300, 0.03, "beta2 0.9"): (0.650, 0.600),
    (3000, 0.3, "untouched"): (0.250, 0.350),
    (3000, 0.3, "cap"): (0.025, 0.175),
    (3000, 0.3, "beta2 0.99"): (0.425, 0.375),
    (3000, 0.3, "beta2 0.9"): (0.550, 0.400),
    (3000, 0.1, "untouched"): (0.225, 0.325),
    (3000, 0.1, "cap"): (0.125, 0.075),
    (3000, 0.1, "beta2 0.99"): (0.475, 0.525),
    (3000, 0.1, "beta2 0.9"): (0.575, 0.425),
    (3000, 0.03, "untouched"): (0.300, 0.200),
    (3000, 0.03, "cap"): (0.150, 0.050),
    (3000, 0.03, "beta2 0.99"): (0.400, 0.450),
    (3000, 0.03, "beta2 0.9"): (0.625, 0.725),
}
WEAKER_HEADER = ("gap", "loss scale", "condition", "seed 0", "seed 3", "mean", DIFFERENCE)
WEAKER_ROWS = [
    ("300", "0.3", "untouched", "0.950", "0.850", "0.900", ""),
    ("300", "0.3", "cap", "0.050", "0.150", "0.100", "−0.800 [−0.900, −0.700]"),
    ("300", "0.3", "beta2 0.99", "0.925", "0.775", "0.850", "−0.050 [−0.075, −0.025]"),
    ("300", "0.3", "beta2 0.9", "0.700", "0.800", "0.750", "−0.150 [−0.250, −0.050]"),
    ("300", "0.1", "untouched", "0.975", "0.875", "0.925", ""),
    ("300", "0.1", "cap", "0.075", "0.125", "0.100", "−0.825 [−0.900, −0.750]"),
    ("300", "0.1", "beta2 0.99", "0.900", "0.750", "0.825", "−0.100 [−0.125, −0.075]"),
    ("300", "0.1", "beta2 0.9", "0.675", "0.825", "0.750", "−0.175 [−0.300, −0.050]"),
    ("300", "0.03", "untouched", "1.000", "0.950", "0.975", ""),
    ("300", "0.03", "cap", "0.000", "0.100", "0.050", "−0.925 [−1.000, −0.850]"),
    ("300", "0.03", "beta2 0.99", "0.875", "0.925", "0.900", "−0.075 [−0.125, −0.025]"),
    ("300", "0.03", "beta2 0.9", "0.650", "0.600", "0.625", "−0.350 [−0.350, −0.350]"),
    ("3,000", "0.3", "untouched", "0.250", "0.350", "0.300", ""),
    ("3,000", "0.3", "cap", "0.025", "0.175", "0.100", "−0.200 [−0.225, −0.175]"),
    ("3,000", "0.3", "beta2 0.99", "0.425", "0.375", "0.400", "+0.100 [+0.025, +0.175]"),
    ("3,000", "0.3", "beta2 0.9", "0.550", "0.400", "0.475", "+0.175 [+0.050, +0.300]"),
    ("3,000", "0.1", "untouched", "0.225", "0.325", "0.275", ""),
    ("3,000", "0.1", "cap", "0.125", "0.075", "0.100", "−0.175 [−0.250, −0.100]"),
    ("3,000", "0.1", "beta2 0.99", "0.475", "0.525", "0.500", "+0.225 [+0.200, +0.250]"),
    ("3,000", "0.1", "beta2 0.9", "0.575", "0.425", "0.500", "+0.225 [+0.100, +0.350]"),
    ("3,000", "0.03", "untouched", "0.300", "0.200", "0.250", ""),
    ("3,000", "0.03", "cap", "0.150", "0.050", "0.100", "−0.150 [−0.150, −0.150]"),
    ("3,000", "0.03", "beta2 0.99", "0.400", "0.450", "0.425", "+0.175 [+0.100, +0.250]"),
    ("3,000", "0.03", "beta2 0.9", "0.625", "0.725", "0.675", "+0.425 [+0.325, +0.525]"),
]


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    """The 32 continuations of READOUTS, saved once for the module. The readout of each holds its
    value; every other evaluation, the second exit's included, reads one half, which no readout
    does. A test that changes a run works on a copy."""
    root = tmp_path_factory.mktemp("results")
    for needed in readout_tables.needed(VOCABULARY, SEEDS):
        gap, condition, seed = needed.key["gap"], needed.key["condition"], needed.key["seed"]
        readout = needed.schedule.readout
        if (gap, condition, seed) in UNDECIDED:
            first, neither = UNDECIDED[gap, condition, seed]
            run = synthetic_run(
                needed.schedule, {readout: first}, seed=seed, vocabulary=VOCABULARY, steps=readout
            )
            answers = run.answers.copy()
            # the last answers at the readout name class 2, neither lesson's
            answers[list(run.evaluation_steps).index(readout), ANSWERS - neither :] = 2
            save(
                "remove_the_excess",
                root=root,
                run=dataclasses.replace(run, answers=answers),
                **needed.key,
            )
        else:
            value = READOUTS[gap, condition][SEEDS.index(seed)]
            saved_run(root, needed, {readout: round(value * ANSWERS)})
    return root


@pytest.fixture(scope="module")
def weaker(tmp_path_factory):
    """The 48 continuations of WEAKER, saved once for the module."""
    root = tmp_path_factory.mktemp("results")
    for needed in weaker_second_lesson_table.needed(VOCABULARY, SEEDS):
        key = needed.key
        value = WEAKER[key["gap"], key["loss_scale"], key["condition"]][SEEDS.index(key["seed"])]
        saved_run(root, needed, {needed.schedule.readout: round(value * ANSWERS)})
    return root


def cells(line, separator):
    """The cells of one line of a Markdown table (separator "|") or of a LaTeX one (" & ")."""
    if separator == "|":
        return tuple(cell.strip() for cell in line.strip().strip("|").split("|"))
    return tuple(line.removesuffix(r" \\").split(" & "))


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


def test_the_tables_read_the_experiments_runs_under_their_keys():
    remove = experiment("remove_the_excess")
    tables = readout_tables
    assert (tables.SEEDS, tables.GAPS, tables.FIRST_ONSET) == (
        remove.SEEDS,
        remove.GAPS,
        remove.FIRST_ONSET,
    )
    assert tables.CONDITIONS == remove.CONDITIONS
    assert tables.OPTIMISER.settings() == remove.OPTIMISER.settings()
    # each table holds the untouched rows, and between them every condition once, in order
    assert tables.CHANGES[0] == tables.RESETS[0] == "untouched"
    assert tables.CHANGES + tables.RESETS[1:] == remove.CONDITIONS
    wanted = tables.needed(VOCABULARY, SEEDS)
    assert [entry.key for entry in wanted] == [
        remove.result_key(VOCABULARY, seed, schedule, condition)
        for schedule in remove.SCHEDULES
        for condition in remove.CONDITIONS
        for seed in SEEDS
    ]
    assert [entry.schedule for entry in wanted] == [
        schedule for schedule in remove.SCHEDULES for _ in range(16)
    ]
    assert {entry.script for entry in wanted} == {"remove_the_excess"}
    assert all(entry.optimiser.settings() == remove.OPTIMISER.settings() for entry in wanted)
    weaker = experiment("weaker_second_lesson")
    table = weaker_second_lesson_table
    assert (table.SEEDS, table.GAPS, table.FIRST_ONSET) == (
        weaker.SEEDS,
        weaker.GAPS,
        weaker.FIRST_ONSET,
    )
    assert (table.LOSS_SCALES, table.CONDITIONS) == (weaker.LOSS_SCALES, weaker.CONDITIONS)
    assert table.OPTIMISER.settings() == weaker.OPTIMISER.settings()
    wanted = table.needed(VOCABULARY, SEEDS)
    assert [entry.key for entry in wanted] == [
        weaker.result_key(VOCABULARY, seed, schedule, scale, condition)
        for schedule in weaker.SCHEDULES
        for scale in weaker.LOSS_SCALES
        for condition in weaker.CONDITIONS
        for seed in SEEDS
    ]
    assert [entry.schedule for entry in wanted] == [
        schedule for schedule in weaker.SCHEDULES for _ in range(24)
    ]
    assert {entry.script for entry in wanted} == {"weaker_second_lesson"}
    assert all(entry.optimiser.settings() == weaker.OPTIMISER.settings() for entry in wanted)


def test_a_row_holds_each_seed_the_mean_the_paired_difference_and_the_decisive_share(saved):
    assert readout_tables.header(SEEDS) == HEADER
    assert readout_tables.rows(VOCABULARY, SEEDS, saved) == ROWS
    # the conditions in the order given, the untouched one among them
    resets = readout_tables.rows(VOCABULARY, SEEDS, saved, readout_tables.RESETS)
    assert resets == [row for row in ROWS if row[1] in readout_tables.RESETS]
    with pytest.raises(ValueError, match="untouched"):
        readout_tables.rows(VOCABULARY, SEEDS, saved, ("cap", "zero"))


def test_main_writes_both_tables_from_one_set_of_runs(saved, tmp_path, capsys):
    out = tmp_path / "tables"
    paths = readout_tables.main(arguments(saved, out, 0, 3))
    names = ["readouts_by_condition", "readouts_after_resets"]
    assert paths == [
        out / f"{name}_vocabulary_256{suffix}" for name in names for suffix in (".md", ".tex")
    ]
    assert capsys.readouterr().out == "".join(f"{path}\n" for path in paths)
    for name, conditions in zip(
        names, (readout_tables.CHANGES, readout_tables.RESETS), strict=True
    ):
        wanted = [row for row in ROWS if row[1] in conditions]
        markdown = (out / f"{name}_vocabulary_256.md").read_text().splitlines()
        assert cells(markdown[0], "|") == HEADER
        assert markdown[1] == "|---|---|---|---|---|---|---|"
        assert [cells(line, "|") for line in markdown[2:]] == wanted
        latex = (out / f"{name}_vocabulary_256.tex").read_text().splitlines()
        assert latex[:2] == [r"\begin{tabular}{lllllll}", r"\toprule"]
        assert cells(latex[2], " & ") == HEADER and latex[3] == r"\midrule"
        assert latex[-2:] == [r"\bottomrule", r"\end{tabular}"]
        assert len(latex) == len(wanted) + 6
    latex = (out / "readouts_by_condition_vocabulary_256.tex").read_text().splitlines()
    # the cap at gap 300: the same cells as the Markdown file's, the minus written for LaTeX
    assert cells(latex[5], " & ") == (
        "300",
        "cap",
        "0.100",
        "0.000",
        "0.050",
        "$-$0.750 [$-$0.800, $-$0.700]",
        "0.900",
    )


def test_a_seed_without_a_readout_is_written_none_left_out_of_the_means_and_named(
    saved, tmp_path, capsys
):
    shutil.copytree(saved, tmp_path, dirs_exist_ok=True)
    zero = readout_tables.needed(VOCABULARY, SEEDS)[5]
    assert (zero.key["gap"], zero.key["condition"], zero.key["seed"]) == (300, "zero", 3)
    # this continuation diverged after its second lesson, before the readout
    diverged = synthetic_run(
        zero.schedule, seed=3, vocabulary=VOCABULARY, diverged_at=2000, steps=2000
    )
    save("remove_the_excess", root=tmp_path, replace=True, run=diverged, **zero.key)
    out = tmp_path / "tables"
    paths = readout_tables.main(arguments(tmp_path, out, 0, 3))
    printed = capsys.readouterr().out.splitlines()
    assert printed == ["condition zero, gap 300: 1 of 2 seeds have no readout", *map(str, paths)]
    markdown = (out / "readouts_by_condition_vocabulary_256.md").read_text().splitlines()
    assert cells(markdown[4], "|") == (
        "300",
        "zero",
        "0.450",
        "none",
        "0.450",
        "−0.450",  # of seed 0 alone: no brackets of two equal numbers
        "1.000",
    )


def test_with_one_seed_each_value_is_written_alone(saved, weaker, tmp_path):
    out = tmp_path / "tables"
    readout_tables.main(arguments(saved, out, 3))
    markdown = (out / "readouts_by_condition_vocabulary_256.md").read_text().splitlines()
    # no brackets, so the heading of the paired difference says nothing of them
    assert cells(markdown[0], "|") == (
        "gap",
        "condition",
        "seed 3",
        "mean",
        "less untouched",
        "decisive",
    )
    # the cap at gap 300: none of 1,792 decisive answers, less the untouched continuation's 0.700
    assert cells(markdown[3], "|") == ("300", "cap", "0.000", "0.000", "−0.700", "0.800")
    latex = (out / "readouts_by_condition_vocabulary_256.tex").read_text().splitlines()
    assert cells(latex[5], " & ") == ("300", "cap", "0.000", "0.000", "$-$0.700", "0.800")
    weaker_second_lesson_table.main(arguments(weaker, out, 3))
    markdown = (out / "weaker_second_lesson_vocabulary_256.md").read_text().splitlines()
    assert cells(markdown[0], "|") == (
        "gap",
        "loss scale",
        "condition",
        "seed 3",
        "mean",
        "less untouched",
    )
    # the cap at gap 300 and loss scale 0.3: 0.150, less the untouched continuation's 0.850
    assert cells(markdown[3], "|") == ("300", "0.3", "cap", "0.150", "0.150", "−0.700")


def test_missing_continuations_stop_the_tables_before_anything_is_written(saved, tmp_path):
    shutil.copytree(saved, tmp_path, dirs_exist_ok=True)
    for gap, condition, seed in ((3000, "cap", 3), (300, "reset v, counters kept", 0)):
        shutil.rmtree(
            result_folder(
                "remove_the_excess",
                root=tmp_path,
                vocabulary=VOCABULARY,
                seed=seed,
                gap=gap,
                condition=condition,
            )
        )
    out = tmp_path / "tables"
    with pytest.raises(SystemExit) as stopped:
        readout_tables.main(arguments(tmp_path, out, 0, 3))
    assert str(stopped.value).splitlines() == [
        f"this script needs 2 runs that are not saved in {tmp_path}:",
        "  remove_the_excess: vocabulary 256, seed 0, gap 300, condition reset v, counters kept",
        "  remove_the_excess: vocabulary 256, seed 3, gap 3000, condition cap",
        "Run first:",
        f"  {RESULTS_VARIABLE}={shlex.quote(str(tmp_path))} python experiments/remove_the_excess.py"
        " --vocabulary 256 --seeds 0 3",
    ]
    assert not out.exists()


def test_a_weaker_lesson_is_read_against_the_untouched_one_of_its_gap_and_loss_scale(
    weaker, tmp_path, capsys
):
    assert weaker_second_lesson_table.header(SEEDS) == WEAKER_HEADER
    out = tmp_path / "tables"
    paths = weaker_second_lesson_table.main(arguments(weaker, out, 0, 3))
    assert paths == [
        out / "weaker_second_lesson_vocabulary_256.md",
        out / "weaker_second_lesson_vocabulary_256.tex",
    ]
    assert capsys.readouterr().out == f"{paths[0]}\n{paths[1]}\n"
    markdown = paths[0].read_text().splitlines()
    assert cells(markdown[0], "|") == WEAKER_HEADER
    assert [cells(line, "|") for line in markdown[2:]] == WEAKER_ROWS
    latex = paths[1].read_text().splitlines()
    assert cells(latex[2], " & ") == WEAKER_HEADER
    assert len(latex) == len(WEAKER_ROWS) + 6
    # gap 3,000, loss scale 0.03, the cap
    assert cells(latex[25], " & ") == (
        "3,000",
        "0.03",
        "cap",
        "0.150",
        "0.050",
        "0.100",
        "$-$0.150 [$-$0.150, $-$0.150]",
    )


def test_without_the_weaker_lessons_runs_the_table_names_every_one(tmp_path):
    missing, out = tmp_path / "none", tmp_path / "tables"
    with pytest.raises(SystemExit) as stopped:
        weaker_second_lesson_table.main(arguments(missing, out, 1))
    lines = str(stopped.value).splitlines()
    assert (
        lines[0] == f"this script needs 24 runs, and the results folder {missing} does not exist:"
    )
    assert (
        lines[1] == "  weaker_second_lesson: vocabulary 256, seed 1, gap 300, loss scale 0.3,"
        " condition untouched"
    )
    assert (
        lines[24] == "  weaker_second_lesson: vocabulary 256, seed 1, gap 3000, loss scale 0.03,"
        " condition beta2 0.9"
    )
    assert lines[25:] == [
        "Run first:",
        f"  {RESULTS_VARIABLE}={shlex.quote(str(missing))} python"
        " experiments/weaker_second_lesson.py --vocabulary 256 --seeds 1",
    ]
    assert not out.exists()
