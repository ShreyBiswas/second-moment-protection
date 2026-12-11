import dataclasses
import hashlib
import importlib.metadata
import json
import math
import platform
import re
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from second_moment_protection import __version__, results
from second_moment_protection.model import new_model
from second_moment_protection.results import (
    PACKAGE,
    RESULTS_VARIABLE,
    cell_of,
    code_version,
    label,
    load,
    load_run,
    result_folder,
    results_root,
    run_once,
    save,
    save_table,
    saved,
    saved_keys,
    saved_run,
    saved_runs,
)
from second_moment_protection.schedule import Lesson
from second_moment_protection.statistics import preference_at
from second_moment_protection.stream import build_stream
from second_moment_protection.training import Run, adam, sgd, train
from tests.small import RUN_ARRAYS, RUN_VALUES, SHORT, VOCABULARY, assert_same_run, synthetic_run

ROOT = Path(results.__file__).resolve().parents[1]
COMMIT = "0123456789abcdef0123456789abcdef01234567"
VERSION = re.compile(r"git:[0-9a-f]{40}(\+dirty:[0-9a-f]{12})?|version:\d+\.\d+\.\d+:[0-9a-f]{12}")
KEY = {"vocabulary": 4096, "seed": 0, "first_onset": 1500, "gap": 300}
FOLDER = "first_onset-1500_gap-300_seed-0_vocabulary-4096_c9769428c43c"


@pytest.fixture(scope="module")
def runs():
    """A run stopped at its second onset, the same with a recorded change, a diverged run."""
    stream = build_stream(SHORT, 0, VOCABULARY)
    stopped = train(new_model(0, VOCABULARY), stream, until=30)
    noted = dataclasses.replace(stopped, changes=({"step": 5, "did": "x"},))
    diverged = train(new_model(0, VOCABULARY), stream, optimiser=sgd(1e3))
    assert diverged.diverged_at is not None  # this learning rate diverges within a few steps
    return stopped, noted, diverged


def same(first, second):
    """Equal preferences, NaN included."""
    return np.array_equal(
        np.asarray(first, dtype=float), np.asarray(second, dtype=float), equal_nan=True
    )


def test_a_run_loads_back_field_for_field(tmp_path, runs):
    assert {field.name for field in dataclasses.fields(Run)} == {*RUN_ARRAYS, *RUN_VALUES}
    for seed, run in enumerate(runs):
        save(
            "gap_decides",
            root=tmp_path,
            vocabulary=VOCABULARY,
            seed=seed,
            first_onset=20,
            gap=10,
            run=run,
        )
        loaded = load(
            "gap_decides", root=tmp_path, vocabulary=VOCABULARY, seed=seed, first_onset=20, gap=10
        )
        assert set(loaded) == {"run", "key", "provenance"}
        back = loaded["run"]
        assert type(back) is Run
        for name in RUN_ARRAYS:
            before, after = getattr(run, name), getattr(back, name)
            assert after.dtype == before.dtype and after.shape == before.shape
            assert np.array_equal(after, before, equal_nan=before.dtype.kind == "f")
            assert not after.flags.writeable
        for name in RUN_VALUES:
            assert getattr(back, name) == getattr(run, name)
            assert type(getattr(back, name)) is type(getattr(run, name))
        # the preference is computed from a saved run alone
        for step in back.evaluation_steps:
            assert same(preference_at(back, int(step)), preference_at(run, int(step)))


def test_missing_values_are_nan_in_arrays_and_null_in_json(tmp_path, runs):
    stopped, _, diverged = runs
    assert np.isnan(stopped.writes[1]).all() and np.isnan(stopped.taught_second_moment[3]).all()
    assert np.isnan(diverged.second_moment).all()  # SGD keeps no second moment
    for seed, run in ((0, stopped), (1, diverged)):
        folder = save("gap_decides", root=tmp_path, seed=seed, run=run)
        text = (folder / "result.json").read_text()
        fields = json.loads(text)["values"]["run"]["fields"]
        assert fields["diverged_at"] == {"type": "json", "value": run.diverged_at}
        assert fields["changes"] == {"type": "json", "value": []}
        assert "NaN" not in text
        back = load("gap_decides", root=tmp_path, seed=seed)["run"]
        assert np.array_equal(back.writes, run.writes, equal_nan=True)
    assert (
        '"value": null'
        in (result_folder("gap_decides", root=tmp_path, seed=0) / "result.json").read_text()
    )


def test_the_layout_on_disk(tmp_path, runs):
    folder = save("gap_decides", root=tmp_path, **KEY, run=runs[0], extra=np.arange(3))
    assert folder == tmp_path / "gap_decides" / FOLDER
    assert sorted(path.name for path in folder.iterdir()) == ["extra.npy", "result.json", "run"]
    assert sorted(path.name for path in (folder / "run").iterdir()) == sorted(
        f"{name}.npy" for name in RUN_ARRAYS
    )
    text = (folder / "result.json").read_text()
    record = json.loads(text)
    assert set(record) == {"script", "key", "code_version", "saved", "environment", "values"}
    assert (record["script"], record["key"]) == ("gap_decides", KEY)
    entry = record["values"]["run"]
    assert (entry["type"], entry["class"]) == ("dataclass", f"{PACKAGE}.training:Run")
    loss = entry["fields"]["loss"]
    assert (loss["type"], loss["file"], loss["dtype"], loss["shape"]) == (
        "array",
        "run/loss.npy",
        "float64",
        [30],
    )
    assert loss["sha256"] == hashlib.sha256((folder / "run" / "loss.npy").read_bytes()).hexdigest()
    assert record["values"]["extra"]["file"] == "extra.npy"
    for machine in (str(tmp_path), str(Path.home()), socket.gethostname()):
        assert machine not in text  # nothing about the machine is recorded


@pytest.mark.parametrize(
    ("key", "folder"),
    [
        pytest.param(KEY, FOLDER, id="the-key-of-a-quick-run"),
        pytest.param(
            {"gap": 300, "first_onset": 1500, "vocabulary": 4096, "seed": 0},
            FOLDER,
            id="keyword-order",
        ),
        pytest.param({**KEY, "seed": np.int64(0)}, FOLDER, id="numpy-integer"),
        pytest.param(
            {**KEY, "vocabulary": 524_288},
            "first_onset-1500_gap-300_seed-0_vocabulary-524288_95fd4a4f15ec",
            id="full-size",
        ),
        pytest.param(
            {**KEY, "gap": 300.0},
            "first_onset-1500_gap-300.0_seed-0_vocabulary-4096_40a1d987a272",
            id="a-float-is-another-key",
        ),
        pytest.param(
            {**KEY, "beta2": 0.999},
            "beta2-0.999_first_onset-1500_gap-300_seed-0_vocabulary-4096_cf42624c8efa",
            id="float-value",
        ),
        pytest.param(
            {"condition": "reset v, counters kept", "gap": 300, "seed": 0, "vocabulary": 4096},
            "condition-reset-v-counters-kept_gap-300_seed-0_vocabulary-4096_19efe57037cf",
            id="text-value",
        ),
    ],
)
def test_the_folder_of_a_key(tmp_path, key, folder):
    assert result_folder("gap_decides", root=tmp_path, **key) == tmp_path / "gap_decides" / folder


def test_every_scalar_value_is_part_of_the_key(tmp_path):
    save("gap_decides", root=tmp_path, seed=0, count=3, values=np.arange(2))
    assert not saved("gap_decides", root=tmp_path, seed=0)
    assert saved("gap_decides", root=tmp_path, seed=0, count=3)
    loaded = load("gap_decides", root=tmp_path, count=3, seed=0)
    assert loaded["key"] == {"seed": 0, "count": 3} and set(loaded) == {
        "values",
        "key",
        "provenance",
    }


def test_saved_finds_a_result_by_its_key_values(tmp_path, runs):
    assert not saved("gap_decides", root=tmp_path, **KEY)
    save("gap_decides", root=tmp_path, **KEY, run=runs[0])
    assert saved("gap_decides", root=tmp_path, **KEY)
    assert saved("gap_decides", root=tmp_path, **{**KEY, "seed": np.int64(0)})
    assert not saved("gap_decides", root=tmp_path, **{**KEY, "seed": 1})
    assert not saved("gap_decides", root=tmp_path, **{**KEY, "gap": 300.0})
    assert not saved("gap_decides", root=tmp_path, vocabulary=4096, seed=0, first_onset=1500)
    assert not saved("remove_the_excess", root=tmp_path, **KEY)


def test_plain_values_and_dataclasses_of_the_package_load_back(tmp_path):
    info = {"a": 1.5, "b": [1, 2], "c": np.int64(3), "d": None, "e": True}
    save(
        "gap_decides",
        root=tmp_path,
        seed=0,
        values=np.arange(4.0),
        flags=np.array([True, False]),
        info=info,
        sizes=(1, 2),
        schedule=SHORT,
        lesson=Lesson(20, 24),
    )
    loaded = load("gap_decides", root=tmp_path, seed=0)
    assert (
        loaded["values"].tolist() == [0.0, 1.0, 2.0, 3.0] and not loaded["values"].flags.writeable
    )
    assert loaded["flags"].dtype == np.bool_ and loaded["flags"].tolist() == [True, False]
    assert loaded["info"] == {"a": 1.5, "b": [1, 2], "c": 3, "d": None, "e": True}
    assert type(loaded["info"]["c"]) is int and loaded["sizes"] == [1, 2]
    assert loaded["schedule"] == SHORT and loaded["lesson"] == Lesson(20, 24)


def test_a_second_save_with_the_same_key_is_refused(tmp_path, runs):
    save("gap_decides", root=tmp_path, **KEY, run=runs[0])
    with pytest.raises(FileExistsError, match="replace=True"):
        save("gap_decides", root=tmp_path, **KEY, run=runs[2])
    assert load("gap_decides", root=tmp_path, **KEY)["run"].diverged_at is None  # the first is kept
    save("gap_decides", root=tmp_path, **KEY, replace=True, other={"a": 1})
    loaded = load("gap_decides", root=tmp_path, **KEY)
    assert set(loaded) == {"other", "key", "provenance"} and loaded["other"] == {"a": 1}
    assert [path.name for path in (tmp_path / "gap_decides").iterdir()] == [FOLDER]


def test_a_failed_save_keeps_the_earlier_result(tmp_path, runs, monkeypatch):
    save("gap_decides", root=tmp_path, **KEY, run=runs[0])
    broken = dataclasses.replace(runs[0], changes=({"step": 5, "did": object()},))
    with pytest.raises(TypeError):  # a value JSON cannot hold, inside a dataclass
        save("gap_decides", root=tmp_path, **KEY, replace=True, run=broken)
    written, real_save = [], np.save

    def fail_at_the_second_array(*args, **kwargs):
        written.append(args[0])
        if len(written) == 2:
            raise OSError("no space left on the device")
        return real_save(*args, **kwargs)

    monkeypatch.setattr(results.np, "save", fail_at_the_second_array)
    with pytest.raises(OSError, match="no space left"):
        save("gap_decides", root=tmp_path, **KEY, replace=True, run=runs[2])
    assert len(written) == 2  # the save failed while it was writing
    kept = load("gap_decides", root=tmp_path, **KEY)["run"]
    assert kept.diverged_at is None and kept.changes == ()  # the first run is kept
    # and no partial folder is left beside it
    assert [path.name for path in (tmp_path / "gap_decides").iterdir()] == [FOLDER]


def test_a_save_killed_halfway_never_looks_saved(tmp_path, runs):
    folder = result_folder("gap_decides", root=tmp_path, **KEY)
    stale = folder.with_name(f".{folder.name}.partial")  # what a killed save leaves
    stale.mkdir(parents=True)
    (stale / "result.json").write_text(json.dumps({"key": KEY}))
    folder.mkdir()  # and the folder itself, left without its result.json
    (folder / "loss.npy").write_bytes(b"left over")
    assert not saved("gap_decides", root=tmp_path, **KEY)
    assert saved_keys("gap_decides", root=tmp_path) == []
    with pytest.raises(FileNotFoundError):
        load("gap_decides", root=tmp_path, **KEY)
    save("gap_decides", root=tmp_path, **KEY, run=runs[0])
    assert not stale.exists() and saved("gap_decides", root=tmp_path, **KEY)
    assert not (folder / "loss.npy").exists()


def test_saved_keys_reads_the_keys_from_the_json_files(tmp_path, runs):
    for seed in (1, 0):
        for gap in (3000, 300):
            save(
                "gap_decides",
                root=tmp_path,
                vocabulary=4096,
                seed=seed,
                first_onset=1500,
                gap=gap,
                run=runs[0],
            )
    assert saved_keys("gap_decides", root=tmp_path, gap=300) == [
        {**KEY, "seed": 0},
        {**KEY, "seed": 1},
    ]
    assert [(key["gap"], key["seed"]) for key in saved_keys("gap_decides", root=tmp_path)] == [
        (300, 0),
        (300, 1),
        (3000, 0),
        (3000, 1),
    ]
    assert saved_keys("gap_decides", root=tmp_path, gap=300, seed=np.int64(1)) == [
        {**KEY, "seed": 1}
    ]
    assert saved_keys("gap_decides", root=tmp_path, beta2=0.999) == []
    assert saved_keys("remove_the_excess", root=tmp_path) == []
    with pytest.raises(TypeError):
        saved_keys("gap_decides", root=tmp_path, run=runs[0])


def test_lookup_compares_the_key_stored_in_the_json(tmp_path, runs):
    folder = save("gap_decides", root=tmp_path, **KEY, run=runs[0])
    record = json.loads((folder / "result.json").read_text())
    record["key"]["seed"] = 7  # as if the file had been edited by hand
    (folder / "result.json").write_text(json.dumps(record))
    assert not saved("gap_decides", root=tmp_path, **KEY)
    with pytest.raises(ValueError, match="seed"):
        load("gap_decides", root=tmp_path, **KEY)
    assert saved_keys("gap_decides", root=tmp_path) == [{**KEY, "seed": 7}]


def test_a_changed_array_file_is_refused(tmp_path, runs):
    folder = save("gap_decides", root=tmp_path, **KEY, run=runs[0])
    np.save(folder / "run" / "loss.npy", np.zeros(30))
    with pytest.raises(ValueError, match="sha256"):
        load("gap_decides", root=tmp_path, **KEY)


def test_a_key_never_saved(tmp_path):
    with pytest.raises(FileNotFoundError):
        load("gap_decides", root=tmp_path, **KEY)


@dataclasses.dataclass
class Elsewhere:
    a: int


@pytest.mark.parametrize(
    ("script", "values", "error"),
    [
        pytest.param(
            "gap_decides", {**KEY, "seed": True, "x": np.zeros(2)}, TypeError, id="bool-key-value"
        ),
        pytest.param(
            "gap_decides",
            {**KEY, "seed": np.bool_(True), "x": np.zeros(2)},
            TypeError,
            id="numpy-bool-key-value",
        ),
        pytest.param(
            "gap_decides",
            {**KEY, "beta2": math.nan, "x": np.zeros(2)},
            ValueError,
            id="nan-key-value",
        ),
        pytest.param(
            "gap_decides",
            {**KEY, "beta2": math.inf, "x": np.zeros(2)},
            ValueError,
            id="infinite-key-value",
        ),
        pytest.param("gap_decides", {"x": np.zeros(2)}, ValueError, id="no-key-value"),
        pytest.param("gap_decides", KEY, ValueError, id="no-result"),
        pytest.param("gap_decides", {**KEY, "x": object()}, TypeError, id="object"),
        pytest.param("gap_decides", {**KEY, "x": None}, TypeError, id="none"),
        pytest.param(
            "gap_decides", {**KEY, "x": np.array([object()])}, TypeError, id="object-array"
        ),
        pytest.param("gap_decides", {**KEY, "x": {"a": math.nan}}, ValueError, id="nan-in-json"),
        pytest.param("gap_decides", {**KEY, "x": {1: 2}}, TypeError, id="dict-key-not-text"),
        pytest.param("gap_decides", {**KEY, "key": np.zeros(2)}, ValueError, id="reserved-key"),
        pytest.param(
            "gap_decides", {**KEY, "provenance": np.zeros(2)}, ValueError, id="reserved-provenance"
        ),
        pytest.param(
            "gap_decides", {**KEY, "Seed": 0, "x": np.zeros(2)}, ValueError, id="name-pattern"
        ),
        pytest.param("Gap Decides", {**KEY, "x": np.zeros(2)}, ValueError, id="script-name"),
        pytest.param(
            "gap_decides", {**KEY, "x": Elsewhere(1)}, TypeError, id="dataclass-of-another-module"
        ),
        pytest.param(
            "gap_decides", {**KEY, "x": Lesson(SHORT, 3)}, TypeError, id="nested-dataclass"
        ),
    ],
)
def test_save_refusals(tmp_path, script, values, error):
    with pytest.raises(error):
        save(script, root=tmp_path, **values)
    assert not list(tmp_path.rglob("result.json")) and not list(tmp_path.rglob("*.partial"))


@pytest.mark.parametrize("lookup", [saved, load, result_folder])
def test_lookup_takes_key_values_only(tmp_path, lookup):
    with pytest.raises(TypeError):
        lookup("gap_decides", root=tmp_path, **KEY, run=np.zeros(2))
    with pytest.raises(ValueError):
        lookup("gap_decides", root=tmp_path)
    with pytest.raises(ValueError):
        lookup("Gap Decides", root=tmp_path, **KEY)


def test_the_results_folder(tmp_path, monkeypatch, runs):
    assert (RESULTS_VARIABLE, PACKAGE) == (
        "SECOND_MOMENT_PROTECTION_RESULTS",
        "second_moment_protection",
    )
    monkeypatch.delenv(RESULTS_VARIABLE, raising=False)
    assert results_root() == ROOT / "results"
    assert results_root(tmp_path) == tmp_path
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path / "elsewhere"))
    assert results_root() == tmp_path / "elsewhere"
    assert (
        save("gap_decides", **KEY, run=runs[0]) == tmp_path / "elsewhere" / "gap_decides" / FOLDER
    )
    assert saved("gap_decides", **KEY) and saved_keys("gap_decides") == [KEY]


def test_provenance(tmp_path, runs):
    save("gap_decides", root=tmp_path, **KEY, run=runs[0])
    loaded = load("gap_decides", root=tmp_path, **KEY)
    assert loaded["key"] == KEY
    provenance = loaded["provenance"]
    assert set(provenance) == {"script", "code_version", "saved", "environment"}
    assert provenance["script"] == "gap_decides" and VERSION.fullmatch(provenance["code_version"])
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", provenance["saved"])
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": importlib.metadata.version("torch"),
    }
    assert provenance["environment"] == versions


def test_code_version_here():
    assert VERSION.fullmatch(code_version())


def git_reporting(status, commands=None):
    """A stand-in for subprocess.run that answers as git would, with this working-tree status."""

    def run(command, **kwargs):
        if commands is not None:
            commands.append((command, kwargs))
        output = COMMIT + "\n" if "rev-parse" in command else status
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    return run


def test_code_version_of_committed_and_uncommitted_code(monkeypatch):
    monkeypatch.setattr(results.subprocess, "run", git_reporting(""))
    assert code_version() == f"git:{COMMIT}"
    monkeypatch.setattr(results.subprocess, "run", git_reporting("?? experiments/x.py\n"))
    assert code_version() == f"git:{COMMIT}+dirty:{results._source_digest(ROOT)}"


def test_git_status_takes_no_lock_and_looks_only_at_this_folder(monkeypatch):
    commands = []
    monkeypatch.setattr(results.subprocess, "run", git_reporting("", commands))
    code_version()
    status = [(command, kwargs) for command, kwargs in commands if "status" in command]
    assert [command for command, _ in status] == [
        ["git", "--no-optional-locks", "status", "--porcelain", "--", "."]
    ]
    assert all(Path(kwargs["cwd"]).resolve() == ROOT for _, kwargs in commands)


def test_code_version_without_git(monkeypatch):
    def no_git(*args, **kwargs):
        raise OSError("git is not installed")

    monkeypatch.setattr(results.subprocess, "run", no_git)
    assert code_version() == f"version:{__version__}:{results._source_digest(ROOT)}"


def test_the_source_digest_follows_the_bytes_of_the_source(tmp_path):
    (tmp_path / "second_moment_protection").mkdir()
    (tmp_path / "experiments").mkdir()
    module = tmp_path / "second_moment_protection" / "a.py"
    module.write_bytes(b"x = 1\n")
    (tmp_path / "experiments" / "b.py").write_bytes(b"y = 2\n")
    first = results._source_digest(tmp_path)
    # experiments/ sorts before second_moment_protection/
    assert first == "fadece37bfff" == hashlib.sha256(b"y = 2\nx = 1\n").hexdigest()[:12]
    module.write_bytes(b"x = 2\n")
    second = results._source_digest(tmp_path)
    assert second != first
    (tmp_path / "notes.md").write_text("not source")
    (tmp_path / "second_moment_protection" / "c.txt").write_text("not source")
    assert results._source_digest(tmp_path) == second  # only .py files in the two folders count


def test_results_imports_no_torch_and_no_other_module():
    code = "\n".join(
        [
            "import sys",
            "import second_moment_protection.results",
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
    assert (
        finished.stdout.strip()
        == "['second_moment_protection', 'second_moment_protection.results'] False"
    )


def test_saved_run_gives_the_run_saved_under_a_key_or_none(tmp_path, runs):
    stopped, _, diverged = runs
    assert saved_run("gap_decides", root=tmp_path, schedule=SHORT, optimiser=adam(), **KEY) is None
    save("gap_decides", root=tmp_path, **KEY, run=stopped)
    save("gap_decides", root=tmp_path, **{**KEY, "seed": 1}, run=diverged)
    assert_same_run(
        saved_run("gap_decides", root=tmp_path, schedule=SHORT, optimiser=adam(), **KEY), stopped
    )
    assert_same_run(
        saved_run(
            "gap_decides",
            root=tmp_path,
            schedule=SHORT,
            optimiser=adam(),
            **{**KEY, "seed": np.int64(0)},
        ),
        stopped,
    )
    assert_same_run(
        load_run("gap_decides", root=tmp_path, schedule=SHORT, optimiser=adam(), **KEY), stopped
    )
    # a run that diverged is saved like any other: it is found, not trained again
    found = saved_run(
        "gap_decides", root=tmp_path, schedule=SHORT, optimiser=sgd(1e3), **{**KEY, "seed": 1}
    )
    assert found.diverged_at is not None
    assert_same_run(found, diverged)


def test_saved_run_refuses_a_run_made_with_another_schedule_or_optimiser(tmp_path, runs):
    save("gap_decides", root=tmp_path, **KEY, run=runs[0])
    folder = str(result_folder("gap_decides", root=tmp_path, **KEY))
    # what was asked for, and the setting each message must show as asked and as found
    asked = [
        (dataclasses.replace(SHORT, end=80), adam(), "'end': 80", "'end': 60"),
        (SHORT, adam(0.99), "'beta2': 0.99,", "'beta2': 0.999,"),
        (SHORT, sgd(0.03), "'name': 'sgd'", "'name': 'adam'"),
    ]
    for schedule, optimiser, wanted, found in asked:
        for lookup in (saved_run, load_run):
            with pytest.raises(ValueError) as refusal:
                lookup("gap_decides", root=tmp_path, schedule=schedule, optimiser=optimiser, **KEY)
            message = str(refusal.value)
            assert folder in message and wanted in message and found in message
            assert message.endswith("Delete that folder to train the run again.")
    assert saved("gap_decides", root=tmp_path, **KEY)  # the saved run is left where it was


def test_saved_run_refuses_a_result_that_holds_no_run(tmp_path):
    save("gap_decides", root=tmp_path, **KEY, other={"a": 1})
    folder = re.escape(str(result_folder("gap_decides", root=tmp_path, **KEY)))
    for lookup in (saved_run, load_run):
        with pytest.raises(ValueError, match=folder):
            lookup("gap_decides", root=tmp_path, schedule=SHORT, optimiser=adam(), **KEY)


def test_load_run_refuses_a_key_with_nothing_saved(tmp_path):
    shown = '{"first_onset": 1500, "gap": 300, "seed": 0, "vocabulary": 4096}'  # KEY, sorted
    message = f"no run of gap_decides is saved under the key {shown}"
    for seed in (0, np.int64(0)):  # a numpy integer is shown as the Python value it holds
        with pytest.raises(FileNotFoundError, match=re.escape(message)):
            load_run(
                "gap_decides",
                root=tmp_path,
                schedule=SHORT,
                optimiser=adam(),
                **{**KEY, "seed": seed},
            )


def test_saved_run_needs_a_schedule_and_an_optimiser_with_settings(tmp_path, runs):
    save("gap_decides", root=tmp_path, **KEY, run=runs[0])
    for schedule, optimiser in (
        (SHORT.settings(), adam()),
        (SHORT, adam().settings()),
        (None, adam()),
    ):
        for lookup in (saved_run, load_run):
            with pytest.raises(TypeError):
                lookup("gap_decides", root=tmp_path, schedule=schedule, optimiser=optimiser, **KEY)
        # refused before anything is read: nothing is saved under seed 1, and None is not returned
        with pytest.raises(TypeError):
            saved_run(
                "gap_decides",
                root=tmp_path,
                schedule=schedule,
                optimiser=optimiser,
                **{**KEY, "seed": 1},
            )


@pytest.mark.parametrize("lookup", [saved_run, load_run])
def test_saved_run_takes_key_values_only(tmp_path, lookup):
    with pytest.raises(TypeError):
        lookup(
            "gap_decides", root=tmp_path, schedule=SHORT, optimiser=adam(), **KEY, run=np.zeros(2)
        )
    with pytest.raises(ValueError):
        lookup("gap_decides", root=tmp_path, schedule=SHORT, optimiser=adam())
    with pytest.raises(ValueError):
        lookup("Gap Decides", root=tmp_path, schedule=SHORT, optimiser=adam(), **KEY)


# the key of the runs `run_once` is tried on, and how its lines name that key
ONCE = {"seed": 0, "vocabulary": VOCABULARY, "first_onset": SHORT.first_onset, "gap": SHORT.gap}
NAMED = "seed 0, vocabulary 256, first onset 20, gap 10"


def never():
    raise AssertionError("nothing should be trained")


def test_run_once_trains_and_saves_a_run_that_is_not_saved_and_only_then(tmp_path, capsys):
    run, calls = synthetic_run(SHORT, steps=SHORT.readout), []

    def train():
        calls.append("trained")
        return run

    returned = run_once(
        "gap_decides", train, root=tmp_path, schedule=SHORT, optimiser=adam(), **ONCE
    )
    assert returned is run and calls == ["trained"]
    assert_same_run(load("gap_decides", root=tmp_path, **ONCE)["run"], run)
    # one line: the key in the order given, the step reached and the time taken
    line = NAMED + r": trained to step 44 and saved in \d+\.\d min\n"
    assert re.fullmatch(line, capsys.readouterr().out)
    again = run_once("gap_decides", never, root=tmp_path, schedule=SHORT, optimiser=adam(), **ONCE)
    assert_same_run(again, run)
    assert capsys.readouterr().out == ""  # a saved run is returned without a line


def test_run_once_says_where_a_run_that_diverged_ended(tmp_path, capsys):
    diverged = synthetic_run(SHORT, diverged_at=5, optimiser=sgd(30.0))
    returned = run_once(
        "without_adam",
        lambda: diverged,
        root=tmp_path,
        schedule=SHORT,
        optimiser=sgd(30.0),
        **ONCE,
        learning_rate=30.0,
    )
    assert returned is diverged and saved("without_adam", root=tmp_path, **ONCE, learning_rate=30.0)
    line = NAMED + r", learning rate 30\.0: diverged at step 5 and saved in \d+\.\d min\n"
    assert re.fullmatch(line, capsys.readouterr().out)


def test_run_once_says_what_else_the_minutes_of_its_line_include(tmp_path, capsys):
    run = synthetic_run(SHORT, steps=SHORT.readout)
    arguments = {"root": tmp_path, "schedule": SHORT, "optimiser": adam(), **ONCE}
    run_once("gap_decides", lambda: run, **arguments, includes="making the state at step 30")
    line = NAMED + r": trained to step 44 and saved in \d+\.\d min, including making the state"
    assert re.fullmatch(line + r" at step 30\n", capsys.readouterr().out)
    assert set(load("gap_decides", root=tmp_path, **ONCE)) == {"run", "key", "provenance"}
    # a run already saved is returned without a line, whatever it would have included
    run_once("gap_decides", never, **arguments, includes="making the state at step 30")
    assert capsys.readouterr().out == ""


def test_run_once_saves_the_other_results_beside_the_run(tmp_path, capsys):
    run = synthetic_run(SHORT, steps=SHORT.readout)
    arguments = {"root": tmp_path, "schedule": SHORT, "optimiser": adam(), **ONCE}
    run_once("beta2_sweep", lambda: run, **arguments, shown={"either": 0.5}, counts=np.arange(3))
    loaded = load("beta2_sweep", root=tmp_path, **ONCE)
    assert loaded["key"] == ONCE and loaded["shown"] == {"either": 0.5}
    assert loaded["counts"].tolist() == [0, 1, 2]
    assert_same_run(loaded["run"], run)
    # once the run is saved, the other results of a later call are not looked at
    run_once("beta2_sweep", never, **arguments, shown={"either": 0.75})
    assert load("beta2_sweep", root=tmp_path, **ONCE)["shown"] == {"either": 0.5}


def test_run_once_refuses_a_saved_run_of_another_schedule_or_optimiser(tmp_path, capsys):
    save("gap_decides", root=tmp_path, **ONCE, run=synthetic_run(SHORT, steps=SHORT.readout))
    folder = re.escape(str(result_folder("gap_decides", root=tmp_path, **ONCE)))
    longer = dataclasses.replace(SHORT, end=80)
    for schedule, optimiser in ((longer, adam()), (SHORT, adam(0.99))):
        with pytest.raises(ValueError, match=folder):
            run_once(
                "gap_decides", never, root=tmp_path, schedule=schedule, optimiser=optimiser, **ONCE
            )
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("values", "error", "message"),
    [
        ({**ONCE, "run": np.zeros(2)}, ValueError, "run is the name the run is saved under"),
        ({**ONCE, "shown": {1: 0.5}}, TypeError, "a dict's keys must be str"),
        ({**ONCE, "shown": object()}, TypeError, "which is not a result"),
        ({**ONCE, "Shown": [0.5]}, ValueError, "does not match"),
        ({**ONCE, "held": True}, TypeError, "neither a key value nor a result"),
        ({"shown": [0.5]}, ValueError, "a lookup needs at least one key value"),
    ],
)
def test_run_once_checks_its_keyword_values_before_anything_is_trained(
    tmp_path, values, error, message
):
    with pytest.raises(error, match=message):
        run_once("gap_decides", never, root=tmp_path, schedule=SHORT, optimiser=adam(), **values)
    with pytest.raises(TypeError, match="no settings"):
        run_once("gap_decides", never, root=tmp_path, schedule=None, optimiser=adam(), **ONCE)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("value", [3, "cap", 0.5, True])
def test_run_once_refuses_a_keyword_named_run_whatever_its_value(tmp_path, capsys, value):
    # the run is saved under the name run, so no other value may take that name, a key value
    # included: `never` fails the test if the run is trained
    with pytest.raises(ValueError, match="run is the name the run is saved under"):
        run_once(
            "gap_decides", never, root=tmp_path, schedule=SHORT, optimiser=adam(), **ONCE, run=value
        )
    assert list(tmp_path.iterdir()) == [] and capsys.readouterr().out == ""


def test_run_once_does_not_save_a_run_made_with_another_schedule_or_optimiser(tmp_path, capsys):
    longer = synthetic_run(dataclasses.replace(SHORT, end=80), steps=SHORT.readout)
    other = synthetic_run(SHORT, steps=SHORT.readout, optimiser=adam(0.99))
    for run, setting in ((longer, "'end': 80"), (other, "'beta2': 0.99,")):
        with pytest.raises(ValueError, match=r"train\(\) returned a run made with .*" + setting):
            run_once(
                "gap_decides", lambda: run, root=tmp_path, schedule=SHORT, optimiser=adam(), **ONCE
            )
    assert list(tmp_path.iterdir()) == [] and capsys.readouterr().out == ""


def test_run_once_keeps_the_result_another_process_saved_meanwhile(tmp_path, capsys):
    # in a real call the two are one run; here their answers differ, to tell which one comes back
    theirs = synthetic_run(SHORT, {SHORT.readout: 0}, steps=SHORT.readout)
    ours = synthetic_run(SHORT, {SHORT.readout: 2240}, steps=SHORT.readout)

    def train_while_another_process_saves_the_key():
        save("gap_decides", root=tmp_path, **ONCE, run=theirs)
        return ours

    returned = run_once(
        "gap_decides",
        train_while_another_process_saves_the_key,
        root=tmp_path,
        schedule=SHORT,
        optimiser=adam(),
        **ONCE,
    )
    assert_same_run(returned, theirs)
    assert_same_run(load("gap_decides", root=tmp_path, **ONCE)["run"], theirs)
    kept = ": saved by another process meanwhile, and that result is kept\n"
    assert capsys.readouterr().out == NAMED + kept


def test_run_once_raises_when_a_save_is_refused_and_nothing_is_saved(tmp_path, monkeypatch, capsys):
    def refuse(script, **arguments):
        raise FileExistsError("a partial folder is in the way")

    monkeypatch.setattr(results, "save", refuse)
    run = synthetic_run(SHORT, steps=SHORT.readout)
    with pytest.raises(FileExistsError, match="a partial folder is in the way"):
        run_once(
            "gap_decides", lambda: run, root=tmp_path, schedule=SHORT, optimiser=adam(), **ONCE
        )
    assert capsys.readouterr().out == ""


def test_a_cell_is_a_key_without_its_vocabulary_and_seed():
    key = {"vocabulary": 4096, "seed": 3, "gap": 300, "first_onset": 1500}
    assert cell_of(key) == (("first_onset", 1500), ("gap", 300))  # in the order of the names
    assert label(cell_of(key)) == "first onset 1500, gap 300"
    assert label(key.items()) == "vocabulary 4096, seed 3, gap 300, first onset 1500"
    assert cell_of({"seed": 0, "vocabulary": 256}) == () and label(()) == ""
    assert label(cell_of({"seed": 0, "loss_scale": 0.1, "condition": "beta2 0.9"})) == (
        "condition beta2 0.9, loss scale 0.1"
    )


def test_saved_runs_gives_a_script_s_runs_cell_by_cell_and_loads_one_at_a_time(
    tmp_path, monkeypatch
):
    keys = [
        {"vocabulary": VOCABULARY, "seed": 1, "gap": 20, "condition": "cap"},
        {"vocabulary": VOCABULARY, "seed": 0, "gap": 20, "condition": "cap"},
        {"vocabulary": VOCABULARY, "seed": 0, "gap": 10, "condition": "untouched"},
        # a seed not asked for
        {"vocabulary": VOCABULARY, "seed": 2, "gap": 10, "condition": "cap"},
        {"vocabulary": 4096, "seed": 0, "gap": 10, "condition": "cap"},  # another vocabulary
    ]
    for key in keys:
        run = synthetic_run(SHORT, seed=key["seed"], steps=SHORT.readout)
        save("remove_the_excess", root=tmp_path, **key, run=run)
    # a result without a seed in its key, as a table is saved
    save("remove_the_excess", root=tmp_path, vocabulary=VOCABULARY, table="x", values=[1])
    loads, real_load = [], results.load

    def counting_load(script, **arguments):
        loads.append(arguments["seed"])
        return real_load(script, **arguments)

    monkeypatch.setattr(results, "load", counting_load)
    found = saved_runs("remove_the_excess", root=tmp_path, seeds=(0, 1), vocabulary=VOCABULARY)
    assert loads == []
    key, run = next(found)
    # the cell (condition cap, gap 20) comes before (condition untouched, gap 10), seed 0 first
    assert key == keys[1] and run.seed == 0 and loads == [0]
    assert [key for key, _ in found] == [keys[0], keys[2]] and loads == [0, 1, 0]
    assert list(saved_runs("remove_the_excess", root=tmp_path, seeds=(3,))) == []
    assert list(saved_runs("gap_decides", root=tmp_path, seeds=(0,))) == []
    # without a value to match, the runs of both vocabularies
    both = saved_runs("remove_the_excess", root=tmp_path, seeds=(0,), condition="cap")
    assert [key for key, _ in both] == [keys[4], keys[1]]


def test_save_table_saves_one_array_per_column_and_says_what_it_did(tmp_path):
    rows = [
        {"seed": 0, "condition": "cap", "gap": 10, "value": 0.5, "count": 3},
        {"seed": 1, "condition": "untouched", "gap": 10, "value": math.nan, "count": 4.0},
    ]

    def table():
        return load("excess_and_decay", root=tmp_path, vocabulary=4096, table="remove_the_excess")

    arguments = {"vocabulary": 4096, "root": tmp_path}
    line = save_table("excess_and_decay", "remove_the_excess", rows, **arguments)
    assert line == "remove_the_excess: 2 runs"
    saved_table = table()
    assert set(saved_table) == {"seed", "condition", "gap", "value", "count", "key", "provenance"}
    assert saved_table["key"] == {"vocabulary": 4096, "table": "remove_the_excess"}
    assert saved_table["seed"].dtype == np.int64 and saved_table["seed"].tolist() == [0, 1]
    assert saved_table["condition"].dtype.kind == "U"
    assert saved_table["condition"].tolist() == ["cap", "untouched"]
    # a missing value is NaN, and a column that is not all ints is float64
    assert saved_table["value"].dtype == np.float64 and math.isnan(saved_table["value"][1])
    assert saved_table["count"].dtype == np.float64 and saved_table["count"].tolist() == [3.0, 4.0]
    # no rows: nothing is saved, the earlier table is kept, and the line says so
    line = save_table("excess_and_decay", "remove_the_excess", [], **arguments)
    assert line == (
        "remove_the_excess: no runs saved at vocabulary 4,096 for these seeds;"
        " the table an earlier call saved is kept"
    )
    assert table()["seed"].tolist() == [0, 1]
    line = save_table("excess_and_decay", "beta2_sweep", [], **arguments)
    assert line == "beta2_sweep: no runs saved at vocabulary 4,096"
    assert saved_keys("excess_and_decay", root=tmp_path) == [
        {"table": "remove_the_excess", "vocabulary": 4096}
    ]
    # rows of a later call take the table's place
    line = save_table("excess_and_decay", "remove_the_excess", rows[:1], **arguments)
    assert line == "remove_the_excess: 1 runs" and table()["seed"].tolist() == [0]
