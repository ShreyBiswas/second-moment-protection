"""run_all.sh runs every experiment in the README's order, with the arguments it is given, and
stops at the first failure. A `python` on PATH that records its arguments stands in for Python."""

import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUN_ALL = ROOT / "run_all.sh"
ORDER = [
    "gap_decides",
    "remove_the_excess",
    "weaker_second_lesson",
    "without_adam",
    "beta2_sweep",
    "excess_and_decay",
    "write_ratio_law",
]
# One line per call: the folder it was run in, then each argument, all separated by tabs. It
# ends with status FAIL_STATUS when its arguments, joined by spaces, are FAIL_ON.
RECORDER = """#!/usr/bin/env bash
(IFS=$'\\t'; printf '%s\\t%s\\n' "$PWD" "$*") >> "$RECORD"
if [[ "$*" == "$FAIL_ON" ]]; then exit "$FAIL_STATUS"; fi
"""


def run(tmp_path, *arguments, fail_on="", fail_status=0):
    """run_all.sh with arguments, started from tmp_path with the recorder first on PATH: its
    exit status, and the calls recorded as (folder, [arguments])."""
    folder = tmp_path / "bin"
    folder.mkdir()
    recorder = folder / "python"
    recorder.write_text(RECORDER)
    recorder.chmod(0o755)
    record = tmp_path / "calls.txt"
    record.touch()
    environment = os.environ | {
        "PATH": f"{folder}{os.pathsep}{os.environ['PATH']}",
        "RECORD": str(record),
        "FAIL_ON": fail_on,
        "FAIL_STATUS": str(fail_status),
    }
    finished = subprocess.run(
        [str(RUN_ALL), *arguments],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    calls = [line.split("\t") for line in record.read_text().splitlines()]
    return finished.returncode, [(Path(call[0]), call[1:]) for call in calls]


def test_run_all_is_an_executable_bash_script():
    assert os.access(RUN_ALL, os.X_OK)
    lines = RUN_ALL.read_text().splitlines()
    assert lines[0] == "#!/usr/bin/env bash"
    assert "set -euo pipefail" in lines
    assert subprocess.run(["bash", "-n", str(RUN_ALL)], timeout=60).returncode == 0


def test_every_script_reads_the_arguments_first_then_runs_with_them_in_order(tmp_path):
    status, calls = run(tmp_path, "--vocabulary", "4096", "--seeds", "0")
    assert status == 0
    given = ["--vocabulary", "4096", "--seeds", "0"]
    assert [arguments for _, arguments in calls] == [
        [f"experiments/{name}.py", *given, "--help"] for name in ORDER
    ] + [[f"experiments/{name}.py", *given] for name in ORDER]
    # each from the folder that holds run_all.sh, wherever it was started from
    assert {folder.resolve() for folder, _ in calls} == {ROOT}


def test_with_no_arguments_every_script_runs_at_full_size_with_all_of_its_seeds(tmp_path):
    status, calls = run(tmp_path)
    assert status == 0
    assert [arguments for _, arguments in calls] == [
        [f"experiments/{name}.py", "--help"] for name in ORDER
    ] + [[f"experiments/{name}.py"] for name in ORDER]


def test_a_seed_the_sweep_does_not_run_stops_everything_before_the_first_run(tmp_path):
    # beta2_sweep.py ends with argparse's status 2 for seed 3, before it reaches --help
    status, calls = run(
        tmp_path,
        "--seeds",
        "3",
        fail_on="experiments/beta2_sweep.py --seeds 3 --help",
        fail_status=2,
    )
    assert status == 2
    assert [arguments for _, arguments in calls] == [
        [f"experiments/{name}.py", "--seeds", "3", "--help"] for name in ORDER[:5]
    ]


@pytest.mark.parametrize("failing", ["remove_the_excess", "write_ratio_law"])
def test_a_script_that_fails_stops_the_scripts_after_it(tmp_path, failing):
    status, calls = run(
        tmp_path, "--seeds", "1", fail_on=f"experiments/{failing}.py --seeds 1", fail_status=1
    )
    assert status == 1
    second = [arguments for _, arguments in calls[len(ORDER) :]]
    assert second == [
        [f"experiments/{name}.py", "--seeds", "1"] for name in ORDER[: ORDER.index(failing) + 1]
    ]


def test_the_order_is_the_readmes_and_holds_every_experiment():
    readme = (ROOT / "README.md").read_text()
    quick = re.findall(
        r"^ *python experiments/(\w+)\.py --vocabulary 4096 --seeds 0$", readme, re.MULTILINE
    )
    assert quick == ORDER
    assert sorted(ORDER) == sorted(path.stem for path in (ROOT / "experiments").glob("*.py"))
    assert re.search(r"scripts=\(([^)]*)\)", RUN_ALL.read_text()).group(1).split() == ORDER
