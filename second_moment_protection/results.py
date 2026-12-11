"""Saving results under their key, and loading them back.

A script saves what it found under a key of plain values, such as the vocabulary, the seed, the
first onset and the gap. `save` takes the key and the results together as keyword values and tells
them apart by type. A numpy scalar is first turned into the Python value it holds. Then a str, an
int or a finite float is part of the key, and anything else is a result. So 300 and 300.0 are
different keys, and a single number meant as a result goes inside a dict, a list or a dataclass. A
bool is neither and is refused, and so is a float that is NaN or infinite.

A result is an array, a dataclass of this package such as a `Run`, or a dict, list or tuple of JSON
values. Each array is saved in a `.npy` file of its own, and its sha256 is recorded and checked when
it is loaded. Each field of a dataclass is saved on its own, as an array or as a JSON value.
Everything that is not an array goes into `result.json`, beside the key and the provenance: the
script, the version of the code, the time of the save in UTC, and the versions of Python, numpy and
torch. Nothing about the machine is recorded. NaN may stand in an array and is refused in a JSON
value.

The folder of a key is computed from the key: a readable name made from its sorted items, then the
first 12 hex digits of the sha256 of its canonical JSON. A lookup computes the folder and then
compares the key stored in its `result.json`; nothing parses a folder name. A save writes into a
hidden partial folder beside the target and renames it once `result.json`, written last, is
complete, so a result is either complete or absent.

The experiment scripts work through three more functions. `run_once` gives the run of a key and
trains it only if it is not saved. `saved_runs` reads the runs a script saved, cell by cell; a
cell is a key without its vocabulary and seed (`cell_of`), and `label` is how it is printed.
`save_table` saves what a script read from another script's runs, one array per column.

Besides the package's version, this module imports numpy and the standard library only. torch's
version is read from the installed package's metadata, and the module of a saved dataclass is
imported when the dataclass is loaded, so loading a `Run` imports torch.
"""

import dataclasses
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

import second_moment_protection

RESULTS_VARIABLE = "SECOND_MOMENT_PROTECTION_RESULTS"
PACKAGE = "second_moment_protection"

_NAME = re.compile(r"[a-z][a-z0-9_]*")
_RESERVED = ("key", "provenance")  # the entries `load` adds beside the results
_PROVENANCE = ("script", "code_version", "saved", "environment")


def results_root(root: Path | None = None) -> Path:
    """The folder of saved results: `root` when given, else the folder named by the environment
    variable RESULTS_VARIABLE when it is set, else `results/` beside the package."""
    if root is not None:
        return Path(root)
    if RESULTS_VARIABLE in os.environ:
        return Path(os.environ[RESULTS_VARIABLE])
    return Path(__file__).resolve().parents[1] / "results"


def result_folder(script: str, *, root: Path | None = None, **key) -> Path:
    """The folder of the result of `script` under `key`, whether or not a result is saved there.

    TypeError for a value that is not a key value. ValueError for no key value, or for a script
    name or a keyword name that does not match [a-z][a-z0-9_]*."""
    key = _key(script, key)
    canonical = _canonical(key)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    readable = "_".join(
        f"{name}-{re.sub(r'[^A-Za-z0-9.]+', '-', str(key[name])).strip('-')}"
        for name in sorted(key)
    )
    return results_root(root) / script / f"{readable[:150]}_{digest}"


def save(
    script: str, *, root: Path | None = None, replace: bool = False, **key_and_results
) -> Path:
    """Save the results among `key_and_results` under the key among them, and return the folder.

    Every name and value is checked before anything is written. FileExistsError if a result is
    already saved under the key, unless `replace` is True. The values are written into a hidden
    partial folder beside the result's folder, `result.json` last, and the partial folder then
    takes the folder's place. A save that fails leaves no partial folder and keeps any earlier
    result."""
    key, results = _split(script, key_and_results)
    folder = result_folder(script, root=root, **key)
    if (folder / "result.json").exists() and not replace:
        raise FileExistsError(
            f"a result is already saved in {folder}; pass replace=True to replace it"
        )
    partial = folder.with_name(f".{folder.name}.partial")
    if partial.exists():
        shutil.rmtree(partial)  # left by a save that stopped before its rename
    partial.mkdir(parents=True)
    try:
        values = {name: _write_result(partial, name, value) for name, value in results.items()}
        record = {
            "script": script,
            "key": key,
            "code_version": code_version(),
            "saved": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "torch": importlib.metadata.version("torch"),
            },
            "values": values,
        }
        text = json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"
        (partial / "result.json").write_text(text)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    if folder.exists():
        shutil.rmtree(folder)  # the result replaced, or a folder left without its result.json
    partial.rename(folder)
    return folder


def saved(script: str, *, root: Path | None = None, **key) -> bool:
    """Whether a result of `script` is saved under `key`: its folder holds a `result.json`
    whose stored key is `key`. Refuses the arguments `result_folder` refuses."""
    key = _key(script, key)
    path = result_folder(script, root=root, **key) / "result.json"
    return path.exists() and _same_key(json.loads(path.read_text())["key"], key)


def load(script: str, *, root: Path | None = None, **key) -> dict[str, Any]:
    """The results of `script` saved under `key`, with "key", the stored key, and "provenance",
    the script, the code version, the time of the save and the environment.

    An array comes back read-only, a JSON value as stored (a tuple as a list), and a dataclass as
    its class. FileNotFoundError if no result is saved under the key. ValueError if the key stored
    in `result.json` is not `key`, if an array file does not match its recorded sha256, or if a
    stored class is not of this package. Refuses the arguments `result_folder` refuses."""
    key = _key(script, key)
    folder = result_folder(script, root=root, **key)
    path = folder / "result.json"
    if not path.exists():
        raise FileNotFoundError(
            f"no result of {script} is saved under the key {_shown(key)}: {folder} holds no "
            f"result.json"
        )
    record = json.loads(path.read_text())
    if not _same_key(record["key"], key):
        raise ValueError(
            f"the result saved in {folder} is of the key {_shown(record['key'])}, not of the key "
            f"asked for, {_shown(key)}"
        )
    loaded = {name: _read_value(folder, entry) for name, entry in record["values"].items()}
    loaded["key"] = record["key"]
    loaded["provenance"] = {name: record[name] for name in _PROVENANCE}
    return loaded


def saved_run(script: str, *, schedule, optimiser, root: Path | None = None, **key):
    """The run `script` saved under `key`, as the entry named "run" of its result, or None when
    no result is saved under `key`.

    `schedule` and `optimiser` are what the run must have been made with: anything with a
    `settings()` method, such as a Schedule and an Adam or SGD. The optimiser is the one the run
    started with. TypeError, before anything is read, if either has no `settings()` method.
    ValueError, naming the result's folder, if the result holds no entry named "run", or if the
    run's recorded schedule or optimiser is not the one asked for; the run is left where it is.
    Refuses the arguments `result_folder` refuses."""
    for name, value in (("schedule", schedule), ("optimiser", optimiser)):
        if not callable(getattr(value, "settings", None)):
            raise TypeError(
                f"{name} is of type {type(value).__name__}, which has no settings() method"
            )
    if not saved(script, root=root, **key):
        return None
    folder = result_folder(script, root=root, **key)
    loaded = load(script, root=root, **key)
    if "run" not in loaded:
        raise ValueError(f"{folder} holds no entry named run")
    run = loaded["run"]
    found = {"schedule": run.schedule, "optimiser": run.optimiser}
    wanted = {"schedule": schedule.settings(), "optimiser": optimiser.settings()}
    if found != wanted:
        raise ValueError(
            f"{folder} holds a run made with {found}, not {wanted}."
            " Delete that folder to train the run again."
        )
    return run


def load_run(script: str, *, schedule, optimiser, root: Path | None = None, **key):
    """As `saved_run`, but FileNotFoundError when no result is saved under `key`."""
    run = saved_run(script, schedule=schedule, optimiser=optimiser, root=root, **key)
    if run is None:
        raise FileNotFoundError(
            f"no run of {script} is saved under the key {_shown(_key(script, key))}"
        )
    return run


def run_once(
    script: str,
    train: Callable[[], Any],
    *,
    schedule,
    optimiser,
    root: Path | None = None,
    includes: str | None = None,
    **key_and_results,
):
    """The run of `script` under the key among `key_and_results`, trained only if it is not saved.

    A run saved under the key is returned as `saved_run` gives it, with the same refusals:
    `train` is not called and nothing is printed. Otherwise `train()`, a function of no arguments
    that returns a `Run`, is called, the run is saved under the key as the entry named "run", one
    line is printed, and the run is returned. The line names the key, the step the run reached or
    diverged at, and the minutes `train()` and the save took, such as
    "vocabulary 4096, seed 0, gap 300: trained to step 3,756 and saved in 2.1 min". `includes`,
    when given, names what else `train()` does, which those minutes include, and the line ends
    with it: ", including making the state at step 1,800".

    The keyword values are told apart as `save` tells them apart. Those that are not key values
    are results saved beside the run when it is trained; they are checked before `train()` is
    called and ignored when the run is already saved.

    The run a key names is the same whoever trains it. So when another process saves the key
    while `train()` runs, that result is kept, a line says so, and the saved run is returned.

    ValueError, before anything is looked up, for a keyword named "run", whatever its value.
    ValueError, with nothing saved, if the run `train()` returns was not made with `schedule` and
    `optimiser`. FileExistsError if the save is refused and no result is saved under the key after
    all."""
    if "run" in key_and_results:
        raise ValueError("run is the name the run is saved under, and cannot name another result")
    key, results = _tell_apart(key_and_results)
    run = saved_run(script, schedule=schedule, optimiser=optimiser, root=root, **key)
    if run is not None:
        return run
    started = time.perf_counter()
    run = train()
    found = {"schedule": run.schedule, "optimiser": run.optimiser}
    wanted = {"schedule": schedule.settings(), "optimiser": optimiser.settings()}
    if found != wanted:
        raise ValueError(f"train() returned a run made with {found}, not {wanted}")
    shown = label(key.items())
    try:
        save(script, root=root, **key, **results, run=run)
    except FileExistsError:
        kept = saved_run(script, schedule=schedule, optimiser=optimiser, root=root, **key)
        if kept is None:
            raise
        print(f"{shown}: saved by another process meanwhile, and that result is kept", flush=True)
        return kept
    minutes = (time.perf_counter() - started) / 60
    if run.diverged_at is None:
        reached = f"trained to step {run.steps:,}"
    else:
        reached = f"diverged at step {run.diverged_at:,}"
    line = f"{shown}: {reached} and saved in {minutes:.1f} min"
    if includes is not None:
        line += f", including {includes}"
    print(line, flush=True)
    return run


def saved_runs(
    script: str, *, seeds, root: Path | None = None, **some
) -> Iterator[tuple[dict[str, Any], Any]]:
    """The runs `script` saved under the keys that hold every item of `some` and a seed among
    `seeds`: (key, run) pairs, sorted by the key's cell (`cell_of`) and then by its seed. Each run
    is loaded when its pair is reached, so a loop over them holds one run at a time.

    A key without a seed is left out. KeyError if a result holds no entry named "run". Refuses
    the arguments `saved_keys` refuses, at the first pair."""
    keys = [key for key in saved_keys(script, root=root, **some) if key.get("seed") in seeds]
    for key in sorted(keys, key=lambda key: (cell_of(key), key["seed"])):
        yield key, load(script, root=root, **key)["run"]


def cell_of(key: dict) -> tuple:
    """A key without its vocabulary and seed, as (name, value) pairs in the order of the names:
    what the runs of one cell of an experiment share."""
    return tuple((name, key[name]) for name in sorted(key) if name not in ("vocabulary", "seed"))


def label(items) -> str:
    """(name, value) pairs as they are printed, such as "first onset 1500, gap 300" for the cell
    (("first_onset", 1500), ("gap", 300))."""
    return ", ".join(f"{name.replace('_', ' ')} {value}" for name, value in items)


def save_table(
    script: str, source: str, rows: Sequence[dict], *, vocabulary: int, root: Path | None = None
) -> str:
    """Save what `script` read from the runs of `source` at `vocabulary`, and return the line that
    says so.

    `rows` holds one dict per run, all with the same names. The table is saved under the key
    (vocabulary, table=source), in place of the one saved before, as one 1-D array per name:
    int64 where every value is an int, a unicode array where every value is a str, and float64
    for everything else, with NaN where a value is missing. The line is "<source>: <n> runs".

    With no rows nothing is saved, so a table an earlier call saved is kept. The line is then
    "<source>: no runs saved at vocabulary <vocabulary>", followed, when there is such a table, by
    " for these seeds; the table an earlier call saved is kept"."""
    if not rows:
        line = f"{source}: no runs saved at vocabulary {vocabulary:,}"
        if saved(script, root=root, vocabulary=vocabulary, table=source):
            line += " for these seeds; the table an earlier call saved is kept"
        return line
    columns = {}
    for name in rows[0]:
        values = [row[name] for row in rows]
        if all(isinstance(value, str) for value in values):
            columns[name] = np.array(values, dtype=str)
        elif all(isinstance(value, int) and not isinstance(value, bool) for value in values):
            columns[name] = np.array(values, dtype=np.int64)
        else:
            columns[name] = np.array(values, dtype=np.float64)
    save(script, root=root, replace=True, vocabulary=vocabulary, table=source, **columns)
    return f"{source}: {len(rows)} runs"


def saved_keys(script: str, *, root: Path | None = None, **some) -> list[dict[str, Any]]:
    """Every key under which a result of `script` is saved and that holds every item of `some`,
    read from the `result.json` files and sorted by their canonical JSON text.

    `some` holds key values only, and may be empty. A folder whose name starts with "." or that
    holds no `result.json` is skipped. TypeError for a value that is not a key value; ValueError
    for a name that does not match [a-z][a-z0-9_]*."""
    some = _key(script, some, allow_empty=True)
    folder = results_root(root) / script
    if not folder.is_dir():
        return []
    keys = []
    for each in folder.iterdir():
        path = each / "result.json"
        if each.name.startswith(".") or not path.is_file():
            continue
        key = json.loads(path.read_text())["key"]
        if _same_key({name: key[name] for name in some if name in key}, some):
            keys.append(key)
    return sorted(keys, key=_canonical)


def code_version() -> str:
    """The version of the code that is running.

    "git:<commit>" when git reports no change under the folder that holds the package and the
    experiments, "git:<commit>+dirty:<digest>" when it reports one, and
    "version:<package version>:<digest>" when git cannot be run there. The digest is
    `_source_digest` of that folder. The status is read with --no-optional-locks, so git writes
    nothing into the repository."""
    here = Path(__file__).resolve().parents[1]
    options = {"cwd": here, "capture_output": True, "text": True, "check": True, "timeout": 10}
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], **options).stdout.strip()
        status = subprocess.run(
            ["git", "--no-optional-locks", "status", "--porcelain", "--", "."], **options
        ).stdout
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return f"version:{second_moment_protection.__version__}:{_source_digest(here)}"
    if not status.strip():
        return f"git:{commit}"
    return f"git:{commit}+dirty:{_source_digest(here)}"


def _source_digest(root: Path) -> str:
    """The first 12 hex digits of the sha256 of the bytes of every `.py` file under
    `root / "second_moment_protection"` and `root / "experiments"`, in sorted order. A missing
    folder adds nothing."""
    digest = hashlib.sha256()
    for path in sorted(
        p
        for folder in ("second_moment_protection", "experiments")
        for p in (root / folder).rglob("*.py")
    ):
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def _canonical(key: dict) -> str:
    """The canonical JSON text of a key: sorted, without spaces, NaN refused."""
    return json.dumps(key, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _same_key(first: dict, second: dict) -> bool:
    """Whether two keys are the same, compared as canonical JSON text, so that 300 and 300.0
    differ although they are equal in Python."""
    return _canonical(first) == _canonical(second)


def _shown(key: dict) -> str:
    """A key as it is shown in a message."""
    return json.dumps(key, sort_keys=True)


def _check_name(name: str, what: str) -> None:
    """ValueError unless `name`, the name of a script or of a keyword as `what` says, matches
    [a-z][a-z0-9_]*. ValueError too for a keyword named "key" or "provenance", the two entries
    `load` adds beside the results."""
    if not _NAME.fullmatch(name):
        raise ValueError(f"{what} {name!r} does not match [a-z][a-z0-9_]*")
    if what == "keyword" and name in _RESERVED:
        raise ValueError(f"{name!r} is reserved: load returns it beside the results")


def _scalar(value):
    """A numpy scalar as the Python value it holds; any other value as it is."""
    if isinstance(value, np.bool_ | np.integer | np.floating):
        return value.item()
    return value


def _is_key_value(name: str, value) -> bool:
    """Whether `value`, with numpy scalars already turned into Python values, is part of a key: a
    str, an int or a finite float. TypeError for a bool and ValueError for a float that is NaN or
    infinite, which are neither key values nor results."""
    if isinstance(value, bool):
        raise TypeError(f"{name} is the bool {value}, which is neither a key value nor a result")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} is {value}; a key value must be finite")
    return isinstance(value, str | int | float)


def _split(script: str, values: dict) -> tuple[dict, dict]:
    """The keyword values of a save as its key and its results, each checked. ValueError for a
    name that does not match, or for no key value or no result; the errors of `_is_key_value`
    and `_check_result` for a value that is neither."""
    _check_name(script, "script")
    key, results = _tell_apart(values)
    if not key:
        raise ValueError("a save needs at least one key value: a str, an int or a finite float")
    if not results:
        raise ValueError(
            "a save needs at least one result: an array, a dataclass of this package, or a dict, "
            "a list or a tuple of JSON values"
        )
    return key, results


def _tell_apart(values: dict) -> tuple[dict, dict]:
    """Keyword values as key values and results, with numpy scalars turned into Python values,
    each checked: the one place where `save` and `run_once` tell the two apart. Either may be
    empty. ValueError for a name that does not match; the errors of `_is_key_value` and
    `_check_result` for a value that is neither."""
    key, results = {}, {}
    for name, value in values.items():
        _check_name(name, "keyword")
        value = _scalar(value)
        if _is_key_value(name, value):
            key[name] = value
        else:
            _check_result(name, value)
            results[name] = value
    return key, results


def _key(script: str, values: dict, *, allow_empty: bool = False) -> dict:
    """The key values of a lookup, with numpy scalars turned into Python values. TypeError for a
    value that is not a key value; ValueError for a name that does not match, or for no key value
    unless `allow_empty`."""
    _check_name(script, "script")
    key = {}
    for name, value in values.items():
        _check_name(name, "keyword")
        value = _scalar(value)
        if not _is_key_value(name, value):
            raise TypeError(
                f"{name} is of type {type(value).__name__}; a lookup takes key values only: "
                f"a str, an int or a finite float"
            )
        key[name] = value
    if not key and not allow_empty:
        raise ValueError("a lookup needs at least one key value")
    return key


def _is_dataclass_instance(value) -> bool:
    return dataclasses.is_dataclass(value) and not isinstance(value, type)


def _check_result(name: str, value) -> None:
    """Refuse `value` unless it is a result: an array whose dtype is not object, a dataclass of
    this package whose fields are arrays or JSON values, or a dict, a list or a tuple of JSON
    values. TypeError for any other value; the errors of `_json_value` for a JSON value."""
    if isinstance(value, np.ndarray):
        _check_array(name, value)
    elif _is_dataclass_instance(value):
        cls = type(value)
        if not cls.__module__.startswith(f"{PACKAGE}."):
            raise TypeError(
                f"{name} is a {cls.__module__}.{cls.__qualname__}; only the dataclasses of "
                f"{PACKAGE} are saved"
            )
        for field in dataclasses.fields(value):
            where, item = f"{name}.{field.name}", getattr(value, field.name)
            if isinstance(item, np.ndarray):
                _check_array(where, item)
            elif _is_dataclass_instance(item):
                raise TypeError(f"{where} holds a dataclass; a dataclass inside one is not saved")
            else:
                _json_value(item, where)
    elif isinstance(value, dict | list | tuple):
        _json_value(value, name)
    else:
        raise TypeError(f"{name} is of type {type(value).__name__}, which is not a result")


def _check_array(where: str, array: np.ndarray) -> None:
    if array.dtype.hasobject:
        raise TypeError(f"{where} is an array of objects, which is not saved")


def _json_value(value, where: str):
    """`value` as plain JSON: None, a bool, an int, a finite float, a str, or a list or a str-keyed
    dict of these. A numpy scalar becomes the Python value it holds and a tuple becomes a list.
    ValueError for a NaN or infinite float; TypeError for a dict key that is not a str or for any
    other value."""
    value = _scalar(value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{where} is {value}, which JSON cannot hold; NaN belongs in an array")
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, list | tuple):
        return [_json_value(item, f"{where}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, dict):
        plain = {}
        for name, item in value.items():
            if not isinstance(name, str):
                raise TypeError(f"{where} has the key {name!r}; a dict's keys must be str")
            plain[name] = _json_value(item, f"{where}[{name!r}]")
        return plain
    raise TypeError(f"{where} is of type {type(value).__name__}, which is not a JSON value")


def _write_result(folder: Path, name: str, value) -> dict:
    """Write a checked result into `folder` and return its entry in `result.json`."""
    if isinstance(value, np.ndarray):
        return _write_array(folder, f"{name}.npy", value)
    if _is_dataclass_instance(value):
        return _write_dataclass(folder, name, value)
    return _write_json(value, name)


def _write_array(folder: Path, file: str, array: np.ndarray) -> dict:
    """Write `array` to `folder / file` and return its entry: file, dtype, shape and the sha256
    of the file's bytes."""
    path = folder / file
    path.parent.mkdir(exist_ok=True)
    np.save(path, array, allow_pickle=False)
    return {
        "type": "array",
        "file": file,
        "dtype": str(array.dtype),
        "shape": list(array.shape),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _write_dataclass(folder: Path, name: str, value) -> dict:
    """Write each array field of `value` to `folder / name / <field>.npy` and return its entry:
    its class, and each field's entry, an array's or a JSON value's."""
    fields = {}
    for field in dataclasses.fields(value):
        item = getattr(value, field.name)
        if isinstance(item, np.ndarray):
            fields[field.name] = _write_array(folder, f"{name}/{field.name}.npy", item)
        else:
            fields[field.name] = _write_json(item, f"{name}.{field.name}")
    cls = type(value)
    return {"type": "dataclass", "class": f"{cls.__module__}:{cls.__qualname__}", "fields": fields}


def _write_json(value, where: str) -> dict:
    return {"type": "json", "value": _json_value(value, where)}


def _read_value(folder: Path, entry: dict):
    """The value an entry of `result.json` describes, read from `folder`."""
    if entry["type"] == "array":
        return _read_array(folder, entry)
    if entry["type"] == "dataclass":
        return _read_dataclass(folder, entry)
    return entry["value"]  # a JSON value, as stored


def _read_array(folder: Path, entry: dict) -> np.ndarray:
    """The array of an entry, read-only. ValueError if the file's sha256 is not the recorded
    one."""
    path = folder / entry["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"{path} does not match the sha256 recorded in result.json")
    array = np.load(path, allow_pickle=False)
    array.setflags(write=False)
    return array


def _read_dataclass(folder: Path, entry: dict):
    """The dataclass of an entry, built from its fields. Its module is imported here. ValueError
    for anything but a dataclass of this package: a module outside the package is refused before
    it is imported, and a name in it that is not a dataclass defined there is refused before it is
    called."""
    module, _, name = entry["class"].partition(":")
    refusal = f"{entry['class']} is not a dataclass of {PACKAGE}, and is not loaded"
    if not module.startswith(f"{PACKAGE}."):
        raise ValueError(refusal)
    cls = getattr(importlib.import_module(module), name, None)
    if not (isinstance(cls, type) and dataclasses.is_dataclass(cls) and cls.__module__ == module):
        raise ValueError(refusal)
    return cls(**{field: _read_value(folder, item) for field, item in entry["fields"].items()})
