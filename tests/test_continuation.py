import copy
import dataclasses
import hashlib
import json
import math
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from second_moment_protection import training as training_module
from second_moment_protection.model import new_model, resolve_device
from second_moment_protection.results import load, save
from second_moment_protection.schedule import Schedule
from second_moment_protection.stream import build_stream
from second_moment_protection.training import (
    STATES_VARIABLE,
    State,
    _advance,
    _capture,
    _check_notes,
    _resume,
    _start,
    adam,
    continue_training,
    sgd,
    state_before_second_lesson,
    state_saved,
    states_root,
)
from tests.small import SHORT, TINY, VOCABULARY, assert_same_run


def refuse_to_train(*args, **kwargs):
    raise AssertionError("trained although the state was saved")


def assert_same_training(a, b):
    """Two live trainings hold equal weights, moments, step counters and seen masks."""
    assert a.step == b.step
    weights_a, weights_b = a.model.state_dict(), b.model.state_dict()
    assert list(weights_a) == list(weights_b)
    for name in weights_a:
        assert torch.equal(weights_a[name], weights_b[name]), name
    for parameter_a, parameter_b in zip(a.model.parameters(), b.model.parameters(), strict=True):
        entry_a, entry_b = a.optimiser.state[parameter_a], b.optimiser.state[parameter_b]
        for name in ("step", "exp_avg", "exp_avg_sq"):
            assert torch.equal(entry_a[name], entry_b[name]), name
    assert torch.equal(a.seen, b.seen)


def assert_same_state(x, y):
    """Two states hold equal keys, weights, optimiser states, masks and records."""
    assert (x.key, x.step, x.parameter_names) == (y.key, y.step, y.parameter_names)
    assert list(x.weights) == list(y.weights)
    for name in x.weights:
        assert torch.equal(x.weights[name], y.weights[name]), name
    assert x.optimiser["param_groups"] == y.optimiser["param_groups"]
    assert list(x.optimiser["state"]) == list(y.optimiser["state"])
    for index, entry in x.optimiser["state"].items():
        assert list(entry) == list(y.optimiser["state"][index])
        for name, value in entry.items():
            assert torch.equal(value, y.optimiser["state"][index][name]), (index, name)
    assert x.seen.dtype == y.seen.dtype == np.bool_ and np.array_equal(x.seen, y.seen)
    assert_same_run(x.run, y.run)


@pytest.fixture(scope="module")
def stream():
    return build_stream(SHORT, seed=0, vocabulary=VOCABULARY)


@pytest.fixture(scope="module")
def whole(stream):
    """SHORT trained without interruption, kept live for its final weights and moments."""
    training = _start(new_model(0, VOCABULARY), stream, adam())
    _advance(training, stream, SHORT.end)
    return training


@pytest.fixture(scope="module")
def saved(stream, tmp_path_factory):
    """The state at the second onset: trained and saved, then found again on disk."""
    root = tmp_path_factory.mktemp("states")
    trained = state_before_second_lesson(stream, root=root)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(training_module, "_start", refuse_to_train)
        loaded = state_before_second_lesson(stream, root=root)
    return SimpleNamespace(root=root, trained=trained, loaded=loaded)


def test_the_state_before_the_second_lesson(saved, stream):
    state = saved.trained
    assert isinstance(state, State) and state.step == SHORT.second_lesson.onset == 30
    assert state.key == {
        "seed": 0,
        "vocabulary": 256,
        "schedule": SHORT.settings(),
        "optimiser": adam().settings(),
    }
    assert state.parameter_names == tuple(
        name for name, _ in new_model(0, VOCABULARY).named_parameters()
    )
    assert all(tensor.device.type == "cpu" for tensor in state.weights.values())
    assert np.array_equal(state.seen, stream.seen_before(30))
    assert state.run.steps == 30 and state.run.evaluation_steps.tolist() == [0, 20, 24]
    assert {entry["step"].item() for entry in state.optimiser["state"].values()} == {30.0}


def test_a_saved_state_is_found_again_and_equals_the_one_trained(saved):
    assert_same_state(saved.loaded, saved.trained)


def digest(key):
    """12 hex digits of the sha256 of the key's canonical JSON."""
    canonical = json.dumps(key, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def test_where_and_how_a_state_is_saved(saved):
    readable = "seed-0_vocabulary-256_first_onset-20_gap-10_lesson_steps-4_adam-0.999"
    name = f"{readable}_{digest(saved.trained.key)}"
    assert [path.name for path in saved.root.iterdir()] == [name]  # and no partial folder is left
    assert sorted(path.name for path in (saved.root / name).iterdir()) == ["key.json", "state.pt"]
    record = json.loads((saved.root / name / "key.json").read_text())
    assert record == {
        "key": saved.trained.key,
        "step": 30,
        "torch": torch.__version__,
        "device": resolve_device().type,
    }


def test_whether_a_state_is_saved_can_be_asked_before_it_is_made(saved, stream, tmp_path):
    # the state is saved under the root of the fixture, and under no other root
    assert state_saved(stream, root=saved.root)
    assert not state_saved(stream, root=tmp_path)
    assert not state_saved(stream, adam(0.99), root=saved.root)  # another optimiser's state
    assert list(tmp_path.iterdir()) == []  # asking makes nothing


def test_states_root(tmp_path, monkeypatch):
    assert STATES_VARIABLE == "SECOND_MOMENT_PROTECTION_STATES"
    monkeypatch.delenv(STATES_VARIABLE, raising=False)
    assert states_root() == Path(training_module.__file__).resolve().parents[1] / "states"
    monkeypatch.setenv(STATES_VARIABLE, str(tmp_path / "elsewhere"))
    assert states_root() == tmp_path / "elsewhere"
    assert states_root(tmp_path / "given") == tmp_path / "given"


def test_a_save_cut_short_is_not_a_saved_state(tmp_path, monkeypatch):
    monkeypatch.setenv(STATES_VARIABLE, str(tmp_path))
    tiny = build_stream(TINY, seed=0, vocabulary=VOCABULARY)
    key = {
        "seed": 0,
        "vocabulary": 256,
        "schedule": TINY.settings(),
        "optimiser": adam().settings(),
    }
    name = f"seed-0_vocabulary-256_first_onset-2_gap-2_lesson_steps-2_adam-0.999_{digest(key)}"
    partial = tmp_path / f".{name}.partial"
    partial.mkdir()
    (partial / "state.pt").write_bytes(b"cut short")  # as if a save had stopped before its rename
    state = state_before_second_lesson(tiny)
    assert state.step == 4 and state.key == key
    # TINY's lessons are back to back: step 4 is both the first exit and the second onset
    assert (
        np.isfinite(state.run.taught_second_moment[:3]).all()
        and np.isnan(state.run.taught_second_moment[3]).all()
    )
    assert np.array_equal(state.run.taught_second_moment[1], state.run.taught_second_moment[2])
    assert [path.name for path in tmp_path.iterdir()] == [name]
    monkeypatch.setattr(training_module, "_start", refuse_to_train)
    assert_same_state(state_before_second_lesson(tiny), state)


def test_a_state_another_process_saved_meanwhile_is_kept(saved, stream, tmp_path, monkeypatch):
    real_capture = training_module._capture
    (name,) = [path.name for path in saved.root.iterdir()]

    def another_process_saves_it(training):
        state = real_capture(training)
        # while this process trained, another one made the same state and saved it
        training_module._save_state(state, tmp_path / name, "cpu")
        (tmp_path / name / "theirs").write_text("")
        return state

    monkeypatch.setattr(training_module, "_capture", another_process_saves_it)
    state = state_before_second_lesson(stream, root=tmp_path)
    assert_same_state(state, saved.trained)
    # the state saved first is kept, and this process's partial folder is dropped
    assert [path.name for path in tmp_path.iterdir()] == [name]
    assert (tmp_path / name / "theirs").exists()


def copy_of_the_saved_state(saved, root, **changes):
    """Copy the saved state's folder under root, with entries of key.json replaced."""
    (folder,) = saved.root.iterdir()
    shutil.copytree(folder, root / folder.name)
    record = json.loads((root / folder.name / "key.json").read_text())
    record.update(changes)
    (root / folder.name / "key.json").write_text(json.dumps(record))


def test_a_saved_state_under_another_key_is_refused(saved, stream, tmp_path):
    copy_of_the_saved_state(saved, tmp_path, key={**saved.trained.key, "seed": 7})
    with pytest.raises(ValueError) as refusal:
        state_before_second_lesson(stream, root=tmp_path)
    assert '"seed": 7' in str(refusal.value) and '"seed": 0' in str(refusal.value)


def test_the_torch_version_and_device_of_a_saved_state_are_not_checked(
    saved, stream, tmp_path, monkeypatch
):
    copy_of_the_saved_state(saved, tmp_path, torch="0.0.0", device="elsewhere")
    monkeypatch.setattr(training_module, "_start", refuse_to_train)
    assert_same_state(state_before_second_lesson(stream, root=tmp_path), saved.trained)


def test_a_run_that_diverges_before_the_second_onset_gives_no_state(stream, tmp_path):
    with pytest.raises(RuntimeError):
        state_before_second_lesson(stream, sgd(1e3), root=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_continuation_that_changes_nothing_equals_the_uninterrupted_run(saved, stream, whole):
    resumed = _resume(saved.loaded, stream)
    run = _advance(resumed, stream, SHORT.end)
    assert_same_training(resumed, whole)
    assert_same_run(run, whole.run)


def test_two_continuations_from_one_state_are_equal_and_leave_it_unchanged(saved, stream):
    before = copy.deepcopy(saved.trained)
    first = continue_training(saved.trained, stream, 34)
    second = continue_training(saved.trained, stream, 34)
    assert first.steps == 34
    assert_same_run(second, first)
    assert_same_state(saved.trained, before)


def test_a_continuation_extends_the_records_of_its_state(saved, stream, whole):
    assert_same_run(continue_training(saved.trained, stream, 30), saved.trained.run)
    run = continue_training(saved.trained, stream, 34)
    assert np.array_equal(run.loss, whole.run.loss[:34])
    assert np.array_equal(run.second_moment, whole.run.second_moment[:35], equal_nan=True)
    assert run.evaluation_steps.tolist() == [0, 20, 24, 34]


def edited(state, edit):
    """A deep copy of the state with edit applied to every parameter's optimiser entry."""
    state = copy.deepcopy(state)
    for entry in state.optimiser["state"].values():
        edit(entry)
    return state


NEGATIVE_CONTROLS = {
    "fresh optimiser": lambda state: dataclasses.replace(
        state, optimiser=adam().build(new_model(0, VOCABULARY).parameters()).state_dict()
    ),
    "counters restarted": lambda state: edited(state, lambda entry: entry["step"].zero_()),
    "first moment lost": lambda state: edited(state, lambda entry: entry["exp_avg"].zero_()),
    "second moment lost": lambda state: edited(state, lambda entry: entry["exp_avg_sq"].zero_()),
}


@pytest.mark.parametrize("control", NEGATIVE_CONTROLS)
def test_each_part_of_the_optimiser_state_matters(saved, stream, whole, control):
    run = continue_training(NEGATIVE_CONTROLS[control](saved.trained), stream, 32)
    assert run.loss[30] == whole.run.loss[30]  # the weights at the onset are the same
    assert run.loss[31] != whole.run.loss[31]  # the first update from the onset is not


def test_loading_a_state_and_continuing_set_the_deterministic_mode(saved, stream, monkeypatch):
    torch.use_deterministic_algorithms(False)
    continue_training(saved.trained, stream, 30)
    assert torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(False)
    monkeypatch.setattr(training_module, "_start", refuse_to_train)
    state_before_second_lesson(stream, root=saved.root)  # a load: nothing is trained
    assert torch.are_deterministic_algorithms_enabled()


def test_a_captured_state_shares_no_memory_with_the_live_training(whole):
    state = _capture(whole)
    live = [
        *whole.model.state_dict().values(),
        *(t for entry in whole.optimiser.state.values() for t in entry.values()),
    ]
    held = [
        *state.weights.values(),
        *(t for entry in state.optimiser["state"].values() for t in entry.values()),
    ]
    addresses = {tensor.untyped_storage().data_ptr() for tensor in live}
    assert not any(tensor.untyped_storage().data_ptr() in addresses for tensor in held)
    assert np.array_equal(state.seen, whole.seen.numpy()) and not np.shares_memory(
        state.seen, whole.seen.numpy()
    )


def test_a_state_is_not_captured_inside_a_lesson():
    tiny = build_stream(TINY, seed=0, vocabulary=VOCABULARY)
    training = _start(new_model(0, VOCABULARY), tiny, adam())
    _advance(training, tiny, 3)  # the first lesson trains batches 2 and 3
    with pytest.raises(ValueError):
        _capture(training)


def test_continue_training_refuses_a_stream_or_state_that_does_not_match(saved, stream):
    others = [
        build_stream(SHORT, seed=1, vocabulary=VOCABULARY),
        build_stream(SHORT, seed=0, vocabulary=264),
        build_stream(
            Schedule(20, 10, 4, readout_delay=10, end=60, evaluation_every=10),
            seed=0,
            vocabulary=VOCABULARY,
        ),
    ]
    for other in others:
        with pytest.raises(ValueError):
            continue_training(saved.trained, other, 34)
    seen = saved.trained.seen.copy()
    seen[0] = not seen[0]
    names = saved.trained.parameter_names[::-1]
    for state in (
        dataclasses.replace(saved.trained, seen=seen),
        dataclasses.replace(saved.trained, parameter_names=names),
    ):
        with pytest.raises(ValueError):
            continue_training(state, stream, 34)
    for until, error in ((29, ValueError), (61, ValueError), (34.0, TypeError), (True, TypeError)):
        with pytest.raises(error):
            continue_training(saved.trained, stream, until)


def test_changes_are_called_in_order_before_every_update(saved, stream):
    calls = []

    def recorder(name):
        def change(step, training):
            seen = np.array_equal(training.seen.cpu().numpy(), stream.seen_before(step))
            calls.append((name, step, training.step, seen))

        return change

    run = continue_training(saved.trained, stream, 33, changes=[recorder("a"), recorder("b")])
    assert calls == [(name, step, step, True) for step in (30, 31, 32) for name in ("a", "b")]
    assert run.changes == ()


def test_what_a_change_notes_arrives_in_the_run(saved, stream):
    def note(step, training):
        if step == 31:
            training.notes.append({"step": step, "what": "noted"})

    assert continue_training(saved.trained, stream, 33, changes=[note]).changes == (
        {"step": 31, "what": "noted"},
    )


def test_a_loss_scale_lasts_one_update_and_the_recorded_loss_is_unscaled(saved, stream, whole):
    scales = []

    def double_at_30(step, training):
        scales.append(training.loss_scale)
        if step == 30:
            training.loss_scale = 2.0

    run = continue_training(saved.trained, stream, 33, changes=[double_at_30])
    assert scales == [1.0, 1.0, 1.0]  # set back to 1.0 before the changes of every update
    assert run.loss[30] == whole.run.loss[30]  # recorded before scaling
    assert run.loss[31] != whole.run.loss[31]  # update 31 trained on the scaled loss


def test_an_optimiser_put_in_place_by_a_change_takes_the_next_update(saved, stream, whole):
    kept = {"seen": []}

    def reset_at_30(step, training):
        if step == 30:
            kept["replaced"] = training.optimiser
            training.optimiser = kept["replacement"] = adam().build(training.model.parameters())
        kept["seen"].append(np.array_equal(training.seen.cpu().numpy(), stream.seen_before(step)))

    run = continue_training(saved.trained, stream, 33, changes=[reset_at_30])
    replaced, replacement = kept["replaced"], kept["replacement"]
    assert kept["seen"] == [True, True, True]
    assert {replacement.state[p]["step"].item() for p in replacement.param_groups[0]["params"]} == {
        3.0
    }
    assert {replaced.state[p]["step"].item() for p in replaced.param_groups[0]["params"]} == {30.0}
    assert not np.array_equal(run.second_moment[31], whole.run.second_moment[31])
    # which rows were seen is carried by the run, not read from the new optimiser's empty moments
    assert np.array_equal(run.second_moment[31:34, 6], whole.run.second_moment[31:34, 6])


def test_after_a_switch_to_sgd_the_second_moment_is_missing(saved, stream):
    def switch_at_30(step, training):
        if step == 30:
            training.optimiser = sgd(0.01).build(training.model.parameters())

    run = continue_training(saved.trained, stream, 34, changes=[switch_at_30])
    assert np.isfinite(run.second_moment[30]).all() and np.isnan(run.second_moment[31:]).all()
    assert np.isnan(
        run.taught_second_moment[3]
    ).all()  # the second exit, reached with no second moment
    assert np.isfinite(run.parameter_second_moment[:3]).all()
    assert np.isnan(run.parameter_second_moment[3]).all()
    assert np.isfinite(
        run.writes[1]
    ).all()  # the second lesson's writes are measured under any optimiser


# every value a note may hold, nested as a change may nest it
ACCEPTED = [
    {},
    {"x": np.float64(1.5)},
    {"x": [1, 2.5, None, True, "s", {"b": []}]},
    {"a": {"b": {"c": -0.0}}},
]


@pytest.mark.parametrize("note", ACCEPTED)
def test_a_note_of_plain_values_is_accepted(note):
    _check_notes([note], 0, 30)


@pytest.mark.parametrize(
    ("note", "error", "message"),
    [
        (
            {"x": math.nan},
            ValueError,
            "the note made at step 30['x'] is nan; a note's numbers must be finite",
        ),
        (
            {"x": [1.0, {"y": -math.inf}]},
            ValueError,
            "the note made at step 30['x'][1]['y'] is -inf; a note's numbers must be finite",
        ),
        (
            {"x": (1, 2)},
            TypeError,
            "the note made at step 30['x'] is of type tuple, which a note cannot hold",
        ),
        (
            {"x": np.float32(1.5)},
            TypeError,
            "the note made at step 30['x'] is of type float32, which a note cannot hold",
        ),
        (
            {"x": np.int64(3)},
            TypeError,
            "the note made at step 30['x'] is of type int64, which a note cannot hold",
        ),
        ({"x": np.True_}, TypeError, "which a note cannot hold"),
        (
            {"x": np.zeros(2)},
            TypeError,
            "the note made at step 30['x'] is of type ndarray, which a note cannot hold",
        ),
        (
            {"x": torch.tensor(1.0)},
            TypeError,
            "the note made at step 30['x'] is of type Tensor, which a note cannot hold",
        ),
        ({1: 2}, TypeError, "the note made at step 30 has the key 1; a note's keys must be str"),
        ("text", TypeError, "the note made at step 30 is a str, not a dict"),
    ],
)
def test_a_note_that_would_not_load_back_equal_is_refused(note, error, message):
    with pytest.raises(error, match=re.escape(message)):
        _check_notes([note], 0, 30)


def test_only_the_notes_made_at_this_step_are_checked():
    _check_notes([{"x": math.nan}, {"y": 1}], 1, 30)  # the first note is not this step's


@pytest.mark.parametrize(
    ("value", "error", "message"),
    [
        (
            math.nan,
            ValueError,
            "the note made at step 31['x'] is nan; a note's numbers must be finite",
        ),
        (
            (1, 2),
            TypeError,
            "the note made at step 31['x'] is of type tuple, which a note cannot hold",
        ),
        (
            np.int64(3),
            TypeError,
            "the note made at step 31['x'] is of type int64, which a note cannot hold",
        ),
    ],
)
def test_a_note_that_cannot_be_saved_stops_the_continuation_at_its_step(
    saved, stream, value, error, message
):
    calls, held = [], []

    def bad_note_at_31(step, training):
        calls.append(step)
        held[:] = [training]
        if step == 31:
            training.notes.append({"x": value})

    with pytest.raises(error, match=re.escape(message)):
        continue_training(saved.trained, stream, 44, changes=[bad_note_at_31])
    assert calls == [30, 31]
    assert held[0].step == 31  # the update of step 31 was not made


def test_every_note_accepted_loads_back_equal(saved, stream, tmp_path):
    def notes_at_30(step, training):
        if step == 30:
            training.notes.extend(ACCEPTED)

    run = continue_training(saved.trained, stream, 31, changes=[notes_at_30])
    save("remove_the_excess", root=tmp_path, seed=0, run=run)
    back = load("remove_the_excess", root=tmp_path, seed=0)["run"]
    assert back.changes == run.changes == tuple(ACCEPTED)


def test_a_continuation_draws_no_initial_weights(saved, stream, whole, monkeypatch):
    def no_draw(*args, **kwargs):
        raise AssertionError("the initial weights of a continuation were drawn")

    monkeypatch.setattr(training_module, "new_model", no_draw)
    before = torch.get_rng_state()
    assert_same_run(continue_training(saved.trained, stream, SHORT.end), whole.run)
    assert torch.equal(torch.get_rng_state(), before)
