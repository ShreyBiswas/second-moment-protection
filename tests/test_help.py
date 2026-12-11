"""Every script of experiments/ and figures/ answers -h and --help with its docstring and its
arguments, and does nothing else."""

import ast
import re
import runpy
import sys
from pathlib import Path

import pytest

import style
from second_moment_protection import results, training

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = [
    *sorted((ROOT / "experiments").glob("*.py")),
    *sorted(path for path in (ROOT / "figures").glob("*.py") if path.name != "style.py"),
]
FIGURE_FLAGS = "[--vocabulary V] [--seeds S [S ...]] [--results FOLDER] [--out FOLDER]"


def command_lines(docstring: str, command: str) -> list[str]:
    """Each line of docstring that begins with command, joined to the lines after it that are
    indented further, which continue it."""
    lines = docstring.splitlines()
    found = []
    for k, line in enumerate(lines):
        if line.strip().startswith(command):
            depth = len(line) - len(line.lstrip())
            words = [line.strip()]
            for after in lines[k + 1 :]:
                if not after.strip() or len(after) - len(after.lstrip()) <= depth:
                    break
                words.append(after.strip())
            found.append(" ".join(words))
    return found


def refuse(*args, **kwargs):
    raise AssertionError("--help must train, load and save nothing")


def test_the_scripts_are_every_experiment_and_every_figure_script():
    assert len(SCRIPTS) == 16  # seven experiments and nine figure scripts
    assert [path.parent.name for path in SCRIPTS].count("experiments") == 7


@pytest.mark.parametrize("flag", ["--help", "-h"])
@pytest.mark.parametrize("path", SCRIPTS, ids=lambda path: f"{path.parent.name}/{path.stem}")
def test_a_script_given_help_prints_its_docstring_and_arguments_and_does_nothing_else(
    path, flag, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv(results.RESULTS_VARIABLE, str(tmp_path / "results"))
    monkeypatch.setenv(training.STATES_VARIABLE, str(tmp_path / "states"))
    monkeypatch.setattr(style, "OUT", tmp_path / "out")
    for module, name in (
        (results, "save"),
        (results, "load"),
        (training, "train"),
        (training, "continue_training"),
        (training, "state_before_second_lesson"),
    ):
        monkeypatch.setattr(module, name, refuse)
    monkeypatch.setattr(sys, "argv", [str(path), flag])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(path), run_name="__main__")
    assert stopped.value.code == 0
    shown = capsys.readouterr().out
    assert shown.startswith(f"usage: {path.name} ")
    docstring = ast.get_docstring(ast.parse(path.read_text()), clean=False).strip()
    assert docstring in shown  # whole, as it is written
    listed = shown.replace(docstring, "")
    # the docstring's command lines, and every flag they name listed after it with -h, --help
    command = f"python {path.parent.name}/{path.name}"
    usage = command_lines(docstring, command)
    if path.parent.name == "figures":
        assert usage == [f"{command} {FIGURE_FLAGS}"]
    else:
        # the full-size command, then the quick one
        assert usage == [command, f"{command} --vocabulary 4096 --seeds 0"]
    for named in re.findall(r"--[a-z]+", " ".join(usage)):
        assert named in listed, named
    assert "-h, --help" in listed
    # nothing trained, saved or written
    assert not (tmp_path / "results").exists() and not (tmp_path / "states").exists()
    assert not (tmp_path / "out").exists()
