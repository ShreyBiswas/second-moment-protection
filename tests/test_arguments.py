import argparse
import subprocess
import sys
from pathlib import Path

import pytest

from second_moment_protection.arguments import check_arguments, from_command_line, parser
from second_moment_protection.task import FULL_VOCABULARY

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)
DOCSTRING = (
    "Does the gap decide?\n\nA second paragraph, which --help shows as it is written:\n"
    "    python script.py --vocabulary 4096 --seeds 0\n"
)


def test_a_vocabulary_the_task_can_hold_and_seeds_a_script_runs_are_accepted():
    assert check_arguments(256, (0,), SEEDS) is None
    assert check_arguments(FULL_VOCABULARY, [2, 0, 1], SEEDS) is None
    assert check_arguments(4096, (1, 2), [0, 1, 2]) is None


@pytest.mark.parametrize(
    ("vocabulary", "seeds", "message"),
    [
        (100, (0,), "vocabulary must be a multiple of 8 and at least 256, got 100"),
        (260, (0,), "vocabulary must be a multiple of 8 and at least 256, got 260"),
        (248, (0,), "vocabulary must be a multiple of 8 and at least 256, got 248"),
        (256, (3,), r"seeds must be one or more distinct values from \(0, 1, 2\), got \(3,\)"),
        (256, [1, 5], r"distinct values from \(0, 1, 2\), got \(1, 5\)"),
        (256, (0, 0), r"distinct values from \(0, 1, 2\), got \(0, 0\)"),
        (256, (), r"distinct values from \(0, 1, 2\), got \(\)"),
    ],
)
def test_other_arguments_are_refused(vocabulary, seeds, message):
    with pytest.raises(ValueError, match=message):
        check_arguments(vocabulary, seeds, SEEDS)


def test_the_command_line_gives_the_vocabulary_and_the_seeds(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["script.py"])
    assert from_command_line(DOCSTRING, SEEDS) == (FULL_VOCABULARY, [0, 1, 2])
    monkeypatch.setattr(sys, "argv", ["script.py", "--vocabulary", "4096", "--seeds", "2", "0"])
    assert from_command_line(DOCSTRING, SEEDS) == (4096, [2, 0])


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--seeds", "3"], "choose from 0, 1, 2"),
        (["--vocabulary", "100"], "vocabulary must be a multiple of 8 and at least 256, got 100"),
        (["--seeds", "1", "1"], "distinct values from (0, 1, 2), got (1, 1)"),
    ],
)
def test_the_command_line_ends_the_script_for_a_value_that_is_refused(
    monkeypatch, capsys, arguments, message
):
    monkeypatch.setattr(sys, "argv", ["script.py", *arguments])
    with pytest.raises(SystemExit) as ended:
        from_command_line(DOCSTRING, SEEDS)
    printed = capsys.readouterr()
    assert ended.value.code == 2 and message in printed.err and printed.out == ""


@pytest.mark.parametrize("flag", ["--help", "-h"])
def test_help_shows_the_whole_docstring_as_written_then_the_arguments(monkeypatch, capsys, flag):
    monkeypatch.setattr(sys, "argv", ["script.py", flag])
    with pytest.raises(SystemExit) as ended:
        from_command_line(DOCSTRING, SEEDS)
    shown = capsys.readouterr().out
    assert ended.value.code == 0
    # the usage line, then the docstring with its line breaks and indents, then the arguments
    assert shown.startswith(
        "usage: script.py [-h] [--vocabulary V] [--seeds S [S ...]]\n\n"
        + DOCSTRING
        + "\noptions:\n"
    )
    assert "  --vocabulary V     tokens per vocabulary (default: 524288)\n" in shown
    assert "  --seeds S [S ...]  one or more of 0, 1, 2 (default: all of them)\n" in shown


def test_the_parser_every_script_shares():
    made = parser(DOCSTRING, SEEDS)
    assert made.formatter_class is argparse.RawDescriptionHelpFormatter
    assert made.description == DOCSTRING
    given = made.parse_args([])
    assert (given.vocabulary, given.seeds) == (FULL_VOCABULARY, [0, 1, 2])
    given = made.parse_args(["--vocabulary", "4096", "--seeds", "2", "0"])
    assert (given.vocabulary, given.seeds) == (4096, [2, 0])
    # the parser reads; check_arguments refuses, so a repeated seed passes here
    assert made.parse_args(["--seeds", "1", "1"]).seeds == [1, 1]


def test_arguments_imports_no_torch():
    code = "\n".join(
        [
            "import sys",
            "import second_moment_protection.arguments",
            "names = sorted(m for m in sys.modules if m.startswith('second_moment_protection'))",
            "print(names, 'torch' in sys.modules)",
        ]
    )
    finished = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    names = [
        "second_moment_protection",
        "second_moment_protection.arguments",
        "second_moment_protection.schedule",
        "second_moment_protection.task",
    ]
    assert finished.stdout.strip() == f"{names} False"
