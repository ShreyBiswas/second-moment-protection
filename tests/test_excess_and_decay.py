import dataclasses
import math

import numpy as np
import pytest

from second_moment_protection.moments import SUMMARY_COLUMNS
from second_moment_protection.results import RESULTS_VARIABLE, load, save, saved_keys
from second_moment_protection.statistics import beta2_time_constant
from second_moment_protection.training import adam
from tests.small import PARAMETER_NAMES, SHORT, VOCABULARY, experiment, synthetic_run

NAME = "excess_and_decay"
# SHORT's two windows, over an ordinary median of 1: the excess halves every update from the first
# exit (24) to the second onset (30), and every two updates from the second exit (34) to the readout
STEPS = np.arange(61)
TAUGHT_MEDIANS = np.where(
    (STEPS >= 24) & (STEPS <= 30),
    1 + 64 * 2.0 ** -(STEPS - 24),
    np.where((STEPS >= 34) & (STEPS <= 44), 1 + 1024 * 0.5 ** ((STEPS - 34) / 2), 1.0),
)
ONE, TWO = f"{1 / math.log(2):.4g}", f"{2 / math.log(2):.4g}"  # the two time constants, as printed
RATE_ONE, RATE_TWO = f"{math.log(2):.3g}", f"{math.log(2) / 2:.3g}"  # their rates, as printed
# the same, but for an excess that doubles every two updates between the lessons
RISING = np.where((STEPS >= 24) & (STEPS <= 30), 1 + 2.0 ** ((STEPS - 24) / 2), TAUGHT_MEDIANS)
# the line on the other parameters, up to its values
OTHERS = "    mean second moment of the other parameters, second onset over first onset: "
CAP = {
    "change": "cap_second_moment",
    "step": 30,
    "taught_median_after": 0.75,
    "ordinary_median_after": 0.25,
}
STEP_COLUMNS = {"first_exit", "second_onset", "second_exit", "readout", "window", "window_after"}
VALUE_COLUMNS = {
    "beta2",
    "excess_first_exit",
    "excess_second_onset",
    "excess_second_exit",
    "excess_readout",
    "multiple_second_onset",
    "excess_after_change",
    "rate",
    "rate_after",
    "time_constant",
    "time_constant_after",
    "expected_time_constant",
}


def halving(steps=60, taught=TAUGHT_MEDIANS, **settings):
    """A run of SHORT, made without training, whose excess halves in both windows, or takes the
    taught medians given."""
    second_moment = np.full((steps + 1, len(SUMMARY_COLUMNS)), math.nan)
    second_moment[:, SUMMARY_COLUMNS.index("taught_median")] = taught[: steps + 1]
    second_moment[:, SUMMARY_COLUMNS.index("ordinary_median")] = 1.0
    return synthetic_run(SHORT, steps=steps, second_moment=second_moment, **settings)


@pytest.fixture
def saved_runs(tmp_path, monkeypatch):
    """gap_decides.py's runs of seeds 0 and 1, the second diverged at step 40, and
    remove_the_excess.py's untouched and capped continuations of seed 0. beta2_sweep.py has none."""
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))
    for seed, run in ((0, halving()), (1, halving(40, seed=1, diverged_at=40))):
        save("gap_decides", vocabulary=VOCABULARY, seed=seed, first_onset=20, gap=10, run=run)
    for condition, changes in (("untouched", ()), ("cap", (CAP,))):
        save(
            "remove_the_excess",
            vocabulary=VOCABULARY,
            seed=0,
            gap=10,
            condition=condition,
            run=halving(44, changes=changes),
        )
    return tmp_path


def table(source):
    saved = load(NAME, vocabulary=VOCABULARY, table=source)
    return {name: value for name, value in saved.items() if name not in ("key", "provenance")}


def test_the_constants_at_the_top():
    script = experiment(NAME)
    assert script.NAME == NAME and script.SEEDS == (0, 1, 2, 3, 4, 5)
    assert script.SOURCES == ("gap_decides", "remove_the_excess", "beta2_sweep")


def test_each_source_with_runs_saves_one_table_with_a_column_per_value(saved_runs, capsys):
    experiment(NAME).main(vocabulary=VOCABULARY, seeds=(0, 1))
    tables = [
        {"table": "gap_decides", "vocabulary": VOCABULARY},
        {"table": "remove_the_excess", "vocabulary": VOCABULARY},
    ]
    assert saved_keys(NAME) == tables
    columns = table("gap_decides")
    assert set(columns) == {"seed", "first_onset", "gap"} | STEP_COLUMNS | VALUE_COLUMNS
    assert all(column.shape == (2,) for column in columns.values())
    for name in {"seed", "first_onset", "gap"} | STEP_COLUMNS:
        assert columns[name].dtype == np.int64, name
    for name in VALUE_COLUMNS:
        assert columns[name].dtype == np.float64, name
    assert columns["seed"].tolist() == [0, 1] and columns["beta2"].tolist() == [0.999, 0.999]
    assert [
        columns[name].tolist() for name in ("first_exit", "second_onset", "second_exit", "readout")
    ] == [[24, 24], [30, 30], [34, 34], [44, 44]]
    assert columns["excess_first_exit"].tolist() == [64.0, 64.0]
    assert columns["excess_second_onset"].tolist() == [1.0, 1.0]
    assert columns["excess_second_exit"].tolist() == [1024.0, 1024.0]
    # seed 1 diverged at 40
    assert columns["excess_readout"][0] == 32.0 and math.isnan(columns["excess_readout"][1])
    assert columns["multiple_second_onset"].tolist() == [2.0, 2.0]
    assert columns["rate"] == pytest.approx([math.log(2)] * 2, rel=1e-12)
    assert columns["rate_after"][0] == pytest.approx(math.log(2) / 2, rel=1e-12)
    assert math.isnan(columns["rate_after"][1])  # seed 1 does not reach the readout
    assert columns["window"].tolist() == [6, 6] and columns["window_after"].tolist() == [10, 10]
    assert columns["time_constant"] == pytest.approx([1 / math.log(2)] * 2, rel=1e-12)
    assert columns["time_constant_after"][0] == pytest.approx(2 / math.log(2), rel=1e-12)
    assert math.isnan(columns["time_constant_after"][1])
    assert np.isnan(columns["excess_after_change"]).all()
    assert columns["expected_time_constant"].tolist() == [beta2_time_constant(0.999)] * 2


def test_the_excess_a_change_left_is_read_from_its_note(saved_runs, capsys):
    experiment(NAME).main(vocabulary=VOCABULARY, seeds=(0, 1))
    columns = table("remove_the_excess")
    assert set(columns) == {"seed", "gap", "condition"} | STEP_COLUMNS | VALUE_COLUMNS
    assert columns["condition"].dtype.kind == "U" and columns["condition"].tolist() == [
        "cap",
        "untouched",
    ]
    assert columns["excess_after_change"][0] == 0.5 and math.isnan(
        columns["excess_after_change"][1]
    )
    # the record of the second onset is taken before a change acts: the same under both conditions
    assert columns["excess_second_onset"].tolist() == [1.0, 1.0]


def test_what_it_prints(saved_runs, capsys):
    experiment(NAME).main(vocabulary=VOCABULARY, seeds=(0, 1))
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith(
        "The taught rows' excess second moment at vocabulary 256, seeds 0, 1:"
    )
    # the multiple with three significant figures, as it is printed at any size
    excess = "    excess at the second onset 1 [1, 1]; taught over ordinary there 2 [2, 2]"
    # each window's fit: its length, the time constant of the mean rate, and the rate over seeds
    between = (
        f"    between the lessons, over 6 steps: time constant {ONE},"
        f" rate {RATE_ONE} [{RATE_ONE}, {RATE_ONE}]; expected 999.5"
    )
    after = (
        f"    after the second lesson, over 10 steps: time constant {TWO},"
        f" rate {RATE_TWO} [{RATE_TWO}, {RATE_TWO}]"
    )
    # these runs, made without training, hold no record of the other parameters
    others = OTHERS + "not recorded"
    assert lines[1:] == [
        "gap_decides: 2 runs",
        "  first onset 20, gap 10; seeds 0, 1",
        excess,
        between,
        after + " (1 without)",
        others,
        "remove_the_excess: 2 runs",
        # a cell with one of the two seeds asked for says so
        "  condition cap, gap 10; seeds 0",
        excess + "; just after the change 0.5 [0.5, 0.5]",
        between,
        after,
        others,
        "  condition untouched, gap 10; seeds 0",
        excess,
        between,
        after,
        others,
        "beta2_sweep: no runs saved at vocabulary 256",
        # four runs read, two different: gap_decides.py's seed 0 and both continuations are one
        # run up to the second onset, and enter the mean once
        f"beta2 0.999: the mean rate between the lessons over the 2 of 2 different runs read"
        f" that have one is {RATE_ONE} per step, a time constant of {ONE}; the excess rose in 0"
        " of them; expected 999.5",
    ]


def test_a_large_multiple_is_printed_with_three_significant_figures(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))
    # an ordinary median that has decayed to almost nothing at the second onset, step 30
    second_moment = np.full((61, len(SUMMARY_COLUMNS)), math.nan)
    second_moment[:, SUMMARY_COLUMNS.index("taught_median")] = 5.2976109e-10
    second_moment[:, SUMMARY_COLUMNS.index("ordinary_median")] = 1e-17
    run = synthetic_run(SHORT, second_moment=second_moment)
    save("gap_decides", vocabulary=VOCABULARY, seed=0, first_onset=20, gap=10, run=run)
    experiment(NAME).main(vocabulary=VOCABULARY, seeds=(0,))
    assert (
        capsys.readouterr()
        .out.splitlines()[3]
        .endswith("; taught over ordinary there 5.3e+07 [5.3e+07, 5.3e+07]")
    )


def with_record(seed, largest):
    """A run of SHORT, made without training, whose mean second moment of every parameter tensor
    is 1 at the first onset and at the second onset twice that, but `largest` times for the
    second block's MLP output bias and 50 times for the embedding."""
    record = np.full((4, len(PARAMETER_NAMES)), math.nan)
    record[0] = 1.0
    record[2] = 2.0
    record[2, PARAMETER_NAMES.index("blocks.1.mlp_out.bias")] = largest
    record[2, PARAMETER_NAMES.index("token_embedding.weight")] = 50.0
    return halving(seed=seed, parameter_second_moment=record)


def test_what_the_first_lesson_left_on_the_other_parameters(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))
    for seed, largest in ((0, 9.0), (1, 5.0)):
        run = with_record(seed, largest)
        save("gap_decides", vocabulary=VOCABULARY, seed=seed, first_onset=20, gap=10, run=run)
    script = experiment(NAME)
    script.main(vocabulary=VOCABULARY, seeds=(0,))
    # the embedding is left out: its excess is read on the taught rows
    assert capsys.readouterr().out.splitlines()[6] == (
        OTHERS + "median 2, largest 9 (blocks.1.mlp_out.bias)"
    )
    # each tensor's ratio is its mean over the seeds of the cell
    script.main(vocabulary=VOCABULARY, seeds=(0, 1))
    assert capsys.readouterr().out.splitlines()[6] == (
        OTHERS + "median 2, largest 7 (blocks.1.mlp_out.bias)"
    )


def test_a_rising_excess_has_no_time_constant(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))
    # seed 0's excess doubles every two updates between the lessons, and seed 1's halves every
    # update
    for seed, taught in ((0, RISING), (1, TAUGHT_MEDIANS)):
        run = halving(taught=taught, seed=seed)
        save("gap_decides", vocabulary=VOCABULARY, seed=seed, first_onset=20, gap=10, run=run)
    script = experiment(NAME)
    script.main(vocabulary=VOCABULARY, seeds=(0,))
    lines = capsys.readouterr().out.splitlines()
    rose = f"{-math.log(2) / 2:.3g}"  # the rate of seed 0, below 0
    assert lines[4] == (
        f"    between the lessons, over 6 steps: the excess rose over the window, rate {rose}"
        f" [{rose}, {rose}]; expected 999.5"
    )
    assert lines[-1] == (
        "beta2 0.999: the mean rate between the lessons over the 1 of 1 different runs read that"
        f" have one is {rose} per step, so the time constant is not defined; the excess rose in"
        " 1 of them; expected 999.5"
    )
    columns = table("gap_decides")
    assert columns["rate"][0] == pytest.approx(-math.log(2) / 2, rel=1e-12)
    assert math.isnan(columns["time_constant"][0])  # no time constant for a rate below 0
    # with seed 1, the mean of the rates, ln 2 / 4, is above 0: the time constant is its inverse
    script.main(vocabulary=VOCABULARY, seeds=(0, 1))
    lines = capsys.readouterr().out.splitlines()
    mean = f"{math.log(2) / 4:.3g}"
    assert lines[4] == (
        f"    between the lessons, over 6 steps: time constant {4 / math.log(2):.4g}, rate {mean}"
        f" [{rose}, {RATE_ONE}] (1 of 2 rose); expected 999.5"
    )
    assert lines[-1] == (
        "beta2 0.999: the mean rate between the lessons over the 2 of 2 different runs read that"
        f" have one is {mean} per step, a time constant of {4 / math.log(2):.4g}; the excess rose"
        " in 1 of them; expected 999.5"
    )


def test_a_window_of_one_step_is_said_to_be_one_step(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))
    # the second lesson one step after the first: the window between them is the one update from
    # the first exit, 24, to the second onset, 25. The excess halves every update.
    schedule = dataclasses.replace(SHORT, gap=5)
    second_moment = np.full((61, len(SUMMARY_COLUMNS)), math.nan)
    second_moment[:, SUMMARY_COLUMNS.index("taught_median")] = 1 + 2.0 ** (40 - STEPS)
    second_moment[:, SUMMARY_COLUMNS.index("ordinary_median")] = 1.0
    run = synthetic_run(schedule, second_moment=second_moment)
    save("gap_decides", vocabulary=VOCABULARY, seed=0, first_onset=20, gap=5, run=run)
    experiment(NAME).main(vocabulary=VOCABULARY, seeds=(0,))
    lines = capsys.readouterr().out.splitlines()
    assert lines[4] == (
        f"    between the lessons, over 1 step: time constant {ONE},"
        f" rate {RATE_ONE} [{RATE_ONE}, {RATE_ONE}]; expected 999.5"
    )
    # the window after the second lesson, from its exit, 29, to the readout, 39
    assert lines[5].startswith("    after the second lesson, over 10 steps: ")


def test_a_beta2_whose_runs_have_no_rate_says_so(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))
    # the taught median equals the ordinary median at every step: an excess of 0 has no rate
    run = halving(taught=np.ones(61))
    save("gap_decides", vocabulary=VOCABULARY, seed=0, first_onset=20, gap=10, run=run)
    experiment(NAME).main(vocabulary=VOCABULARY, seeds=(0,))
    lines = capsys.readouterr().out.splitlines()
    assert lines[4] == "    between the lessons, over 6 steps: no rate (1 without); expected 999.5"
    assert lines[-1] == (
        "beta2 0.999: no run read has a rate between the lessons, so the time constant is not"
        " defined; expected 999.5"
    )


def test_a_second_call_replaces_a_table(saved_runs, capsys):
    script = experiment(NAME)
    script.main(vocabulary=VOCABULARY, seeds=(0, 1))
    script.main(vocabulary=VOCABULARY, seeds=(1,))  # a table holds the seeds of the last call
    assert table("gap_decides")["seed"].tolist() == [1]
    # remove_the_excess.py has no run of seed 1: its table of the first call is kept, and said to be
    assert table("remove_the_excess")["seed"].tolist() == [0, 0]
    kept = "remove_the_excess: no runs saved at vocabulary 256 for these seeds; "
    assert kept + "the table an earlier call saved is kept" in capsys.readouterr().out.splitlines()


def test_nothing_saved_is_said_and_nothing_is_raised(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))
    run = halving(optimiser=adam(0.99))  # saved at another vocabulary
    save("beta2_sweep", vocabulary=4096, seed=0, beta2=0.99, gap=300, lesson_steps=156, run=run)
    experiment(NAME).main(vocabulary=VOCABULARY, seeds=(0,))
    lines = capsys.readouterr().out.splitlines()
    sources = ("gap_decides", "remove_the_excess", "beta2_sweep")
    assert lines[1:] == [f"{source}: no runs saved at vocabulary 256" for source in sources]
    assert saved_keys(NAME) == []


@pytest.mark.parametrize(
    ("vocabulary", "seeds", "message"),
    [
        (100, (0,), "multiple of 8 and at least 256, got 100"),
        (VOCABULARY, (6,), r"got \(6,\)"),
        (VOCABULARY, (), r"got \(\)"),
    ],
)
def test_wrong_arguments_are_refused(tmp_path, monkeypatch, vocabulary, seeds, message):
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))
    with pytest.raises(ValueError, match=message):
        experiment(NAME).main(vocabulary=vocabulary, seeds=seeds)
    assert list(tmp_path.iterdir()) == []
