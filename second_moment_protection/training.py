"""Training a model on a stream, and the records a run keeps.

`Adam` and `SGD` hold an optimiser's settings, and `build` makes the torch optimiser from them,
with all of a model's parameters in one group. `build` sets the optimiser's options explicitly
rather than relying on torch's defaults. `settings` gives the values a run records. `adam` and
`sgd` make the settings from plain arguments: they turn numpy scalars into Python floats, since
torch refuses a numpy float32 beta, and refuse values out of range.

`train` trains a model on a stream from step 0 and returns a `Run`, the records of every step.
It is made of two parts: `_start` builds the optimiser and records step 0, and `_advance` trains
up to a given step and returns the records so far. Between them the live state is a `Training`.
Before every update `_advance` calls the changes it is given with the step and that state.

A run records the loss of every batch before the update that trains it, and after every update
the seven-column summary of the embedding's second moment. It records how far each lesson moves
the taught rows, the taught rows' second moment at the onset and the exit of both lessons, the
mean second moment of every parameter tensor at the same four steps, and at every evaluation the
class the model names for each probe row and its accuracy on the holdout set. Training draws
nothing from torch's or numpy's global generators: the holdout set comes from its own seeded
generator. `train`, `state_before_second_lesson` and `continue_training` put torch in its
deterministic mode first.

A `State` is everything a continuation starts from: the weights, the optimiser's moments and
counters, the seen mask and the records so far, all on the CPU. `state_before_second_lesson`
gives the state at the second lesson's onset. It trains it once and saves it in a folder named
after its key, and later calls load it from there. `continue_training` trains on from a state with
a new model and optimiser loaded from a copy of it, so the state itself never changes and any
number of continuations start from the same place.
"""

import copy
import dataclasses
import hashlib
import json
import math
import os
import shutil
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .model import Classifier, _uninitialised, new_model, resolve_device
from .moments import SUMMARY_COLUMNS, embedding_second_moment, summary, taught_values
from .schedule import Schedule, _integer
from .stream import Stream

# With deterministic algorithms on, torch refuses cuBLAS matrix products on a GPU unless this is
# set before cuBLAS starts.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

EVALUATION_BATCH = 2_048  # rows per forward pass at an evaluation, for the probe and holdout sets
MARKS = ("first_onset", "first_exit", "second_onset", "second_exit")
STATES_VARIABLE = "SECOND_MOMENT_PROTECTION_STATES"  # names the folder of saved states


@dataclass(frozen=True)
class Adam:
    """Adam's settings. The defaults are torch's."""

    learning_rate: float = 1e-3
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8

    def build(self, parameters) -> torch.optim.Adam:
        """A torch Adam over `parameters`, in one group, with no weight decay."""
        return torch.optim.Adam(
            parameters,
            lr=self.learning_rate,
            betas=(self.beta1, self.beta2),
            eps=self.epsilon,
            weight_decay=0.0,
            amsgrad=False,
            maximize=False,
            foreach=False,
            capturable=False,
            differentiable=False,
            fused=False,
        )

    def settings(self) -> dict:
        """The name "adam" and the four fields by name."""
        return {"name": "adam", **asdict(self)}


@dataclass(frozen=True)
class SGD:
    """SGD's settings: heavy-ball momentum, with no dampening and no weight decay."""

    learning_rate: float
    momentum: float = 0.9

    def build(self, parameters) -> torch.optim.SGD:
        """A torch SGD over `parameters`, in one group."""
        return torch.optim.SGD(
            parameters,
            lr=self.learning_rate,
            momentum=self.momentum,
            dampening=0,
            weight_decay=0,
            nesterov=False,
            maximize=False,
            foreach=False,
            differentiable=False,
            fused=False,
        )

    def settings(self) -> dict:
        """The name "sgd" and the two fields by name."""
        return {"name": "sgd", **asdict(self)}


def adam(beta2: float = 0.999) -> Adam:
    """Adam with torch's defaults and the given `beta2`, stored as a Python float.

    ValueError unless 0 <= beta2 < 1; NaN is refused."""
    beta2 = float(beta2)
    if not 0 <= beta2 < 1:
        raise ValueError(f"beta2 must be at least 0 and below 1, not {beta2}")
    return Adam(beta2=beta2)


def sgd(learning_rate: float, momentum: float = 0.9) -> SGD:
    """SGD with the given learning rate and momentum, both stored as Python floats.

    ValueError unless learning_rate > 0 and 0 <= momentum < 1; NaN is refused."""
    learning_rate = float(learning_rate)
    momentum = float(momentum)
    if not learning_rate > 0:
        raise ValueError(f"learning_rate must be above 0, not {learning_rate}")
    if not 0 <= momentum < 1:
        raise ValueError(f"momentum must be at least 0 and below 1, not {momentum}")
    return SGD(learning_rate=learning_rate, momentum=momentum)


@dataclass(frozen=True, eq=False)
class Run:
    """The records of one run, as training returns them.

    `loss` is float64 (steps,): loss[b] is the mean cross-entropy of batch b under the weights
    after b updates, unscaled. `second_moment` is float64 (steps + 1, 7) in SUMMARY_COLUMNS order:
    row s is the summary after s updates, all NaN where the optimiser holds no second moment.
    `evaluation_steps` is int64 (E,), the evaluated steps reached whose logits were all finite. An
    evaluation at `diverged_at` is kept when it was the loss of that step's batch that was not
    finite; `preference_at` and `holdout_accuracy_at` still report that step as missing.
    `answers` is int8 (E, 2240), the class the model names for each probe row; `holdout_accuracy`
    is float64 (E,). The probe classes are copied from the probe set, so a saved run can be read
    alone. `writes` is float64 (2, 256), [lesson, taught row], with column i the row
    task.taught_rows[i]: per update, the mean over the columns of the absolute change of the row,
    summed over the lesson's updates; a row is NaN until the lesson is done.
    `taught_second_moment` is float64 (4, 256), the taught rows' row means at each of MARKS; a row
    is NaN where the mark was not reached or there is no second moment.
    `parameter_second_moment` is float64 (4, P), the mean second moment of each of the model's P
    parameter tensors at each of MARKS, with column j the parameter `parameter_names[j]`, in
    `named_parameters()` order; a row is NaN where the mark was not reached or the optimiser keeps
    no second moment, as SGD does not, and 0 under an Adam that has not stepped yet. It shows what
    the first lesson leaves outside the taught rows. `changes` holds what each change did, in
    order, and is always a tuple.
    """

    seed: int
    vocabulary: int
    schedule: dict  # Schedule.settings() of the stream
    optimiser: dict  # settings() of the optimiser the run started with
    steps: int  # updates done
    # the step at which the run was found to have diverged, and where it ended: steps ==
    # diverged_at. Either the loss of the batch trained from that step was not finite, and that
    # update was not applied, or the logits of the evaluation after that many updates were not all
    # finite, and that evaluation is not recorded. Statistics treat every step at or after it as
    # missing. None if neither happened. The weights after the last update are checked only when
    # the run stops at an evaluated step, as the readout and the end of the stream always are.
    diverged_at: int | None
    loss: np.ndarray
    second_moment: np.ndarray
    evaluation_steps: np.ndarray
    answers: np.ndarray
    holdout_accuracy: np.ndarray
    first_lesson_class: np.ndarray
    second_lesson_class: np.ndarray
    writes: np.ndarray
    taught_second_moment: np.ndarray
    parameter_second_moment: np.ndarray
    parameter_names: tuple[str, ...]
    changes: tuple[dict, ...]

    def __post_init__(self):
        object.__setattr__(self, "parameter_names", tuple(self.parameter_names))
        object.__setattr__(self, "changes", tuple(self.changes))


@dataclass(frozen=True, eq=False)
class State:
    """The complete state of a run after `step` updates, held on the CPU.

    `key` is {"seed", "vocabulary", "schedule", "optimiser"}: the run's seed and vocabulary, its
    schedule's settings and the settings of the optimiser it started with. `weights` are copies
    of the model's state dict and `optimiser` a copy of the optimiser's, with both moments and
    the step counters. `parameter_names` are the model's parameters in `named_parameters()`
    order. `seen` is bool (rows,) and equals the stream's `seen_before(step)`. `run` holds the
    records of steps 0 to `step`. A state is never taken inside a lesson, so it holds no write
    sums in progress.
    """

    key: dict
    step: int
    weights: dict[str, Tensor]
    optimiser: dict
    parameter_names: tuple[str, ...]
    seen: np.ndarray
    run: Run


@dataclass(eq=False)
class Training:
    """The live state of a run between updates, and what a change is given.

    `seen` is bool (rows,) on the model's device: the tokens of batches 0 to step - 1. It is
    updated from every batch trained and never derived from the optimiser. `run` holds the
    records as of the last return of `_advance`; a change reads `step`, `seen`, `model`,
    `optimiser`, `loss_scale` and `notes` instead, which are current at every call. A change may
    edit the optimiser in place or assign another, and may set `loss_scale` for the coming update.
    What a change appends to `notes` becomes the run's `changes`. While the changes of a
    continuation are called, `run.steps` is the step the continuation started from, so a change
    that acts once acts when the step equals it. A note is a dict of the values `_check_notes`
    accepts, so that a saved run gives it back equal. `_writes` holds the write sums of both
    lessons, float64 (2, 256), so that a lesson trained over several calls adds up.
    """

    model: Classifier
    optimiser: torch.optim.Optimizer
    seen: Tensor
    step: int
    run: Run
    loss_scale: float = 1.0
    notes: list[dict] = field(default_factory=list)
    _writes: Tensor | None = field(default=None, repr=False)


# A change is called as change(step, training) before the update from step to step + 1.
Change = Callable[[int, Training], None]


def _set_deterministic_mode() -> None:
    """Deterministic algorithms on, cuDNN's benchmark off, and TF32 off for matrix products."""
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def train(
    model: Classifier, stream: Stream, optimiser: Adam | SGD = adam(), until: int | None = None
) -> Run:
    """Train `model` on `stream` from step 0, on the model's device, until `until` updates are
    done (the end of the stream when None), and return the run.

    The run stops early at a batch whose loss is not finite, or at an evaluation whose logits are
    not all finite. ValueError if the model's seed or vocabulary differs from the stream's, or
    `until` is outside [0, schedule.end]; TypeError if `until` is not an integer."""
    _set_deterministic_mode()
    end = stream.schedule.end
    if until is None:
        until = end
    else:
        until = _integer(until, "until")
        if not 0 <= until <= end:
            raise ValueError(f"until must be in [0, {end}], not {until}")
    return _advance(_start(model, stream, optimiser), stream, until)


def states_root(root: Path | None = None) -> Path:
    """The folder of saved states: `root` when given, else the folder named by the environment
    variable STATES_VARIABLE when it is set, else `states/` beside the package."""
    if root is not None:
        return Path(root)
    if STATES_VARIABLE in os.environ:
        return Path(os.environ[STATES_VARIABLE])
    return Path(__file__).resolve().parents[1] / "states"


def state_before_second_lesson(
    stream: Stream,
    optimiser: Adam | SGD = adam(),
    *,
    root: Path | None = None,
    device: str | torch.device | None = None,
) -> State:
    """The state of the run of `stream` under `optimiser` at the second lesson's onset.

    The state is loaded when it is saved under its key in `states_root(root)`. Otherwise a new
    model is trained on `device` up to the onset, and the state is saved and returned. Only the
    key stored with a saved state is compared: ValueError, naming both keys, if it differs from
    the key asked for. RuntimeError, with nothing saved, if the run diverges by the onset."""
    _set_deterministic_mode()
    task, schedule = stream.task, stream.schedule
    key, folder = _state_place(stream, optimiser, root)
    if folder.exists():
        return _load_state(folder, key)
    device = resolve_device(device)
    training = _start(new_model(task.seed, task.vocabulary, device=device), stream, optimiser)
    onset = schedule.second_lesson.onset
    run = _advance(training, stream, onset)
    if run.diverged_at is not None:
        raise RuntimeError(
            f"the run diverged at step {run.diverged_at}, by the second onset at step {onset}"
        )
    state = _capture(training)
    _save_state(state, folder, device.type)
    return state


def state_saved(
    stream: Stream, optimiser: Adam | SGD = adam(), *, root: Path | None = None
) -> bool:
    """Whether the state `state_before_second_lesson` gives for `stream` and `optimiser` is saved
    in `states_root(root)`, so that it would be loaded rather than trained. Nothing is read or
    made."""
    _, folder = _state_place(stream, optimiser, root)
    return folder.exists()


def _state_place(stream: Stream, optimiser: Adam | SGD, root: Path | None) -> tuple[dict, Path]:
    """The key of the state of `stream` under `optimiser` at the second lesson's onset, and the
    folder in `states_root(root)` it is saved in."""
    task = stream.task
    key = _state_key(task.seed, task.vocabulary, stream.schedule.settings(), optimiser.settings())
    return key, states_root(root) / _folder_name(key)


def continue_training(
    state: State,
    stream: Stream,
    until: int,
    changes: Sequence[Change] = (),
    *,
    device: str | torch.device | None = None,
) -> Run:
    """Train on from `state` until `until` updates are done, calling every change before every
    update, and return the state's run extended to the step reached.

    The model and optimiser are new, loaded from a copy of the state, so the state is never
    modified. ValueError if the stream's seed, vocabulary or schedule differs from the state's
    key, if the state's seen mask is not the stream's at its step, if its parameter names differ
    from the model's, or if `until` is outside [state.step, schedule.end]; TypeError if `until`
    is not an integer."""
    _set_deterministic_mode()
    until = _integer(until, "until")
    end = stream.schedule.end
    if not state.step <= until <= end:
        raise ValueError(f"until must be in [{state.step}, {end}], not {until}")
    return _advance(_resume(state, stream, device=device), stream, until, changes)


def _start(model: Classifier, stream: Stream, optimiser: Adam | SGD) -> Training:
    """The training of `model` on `stream` at step 0: the optimiser built, nothing seen, and the
    second-moment summary, the taught values at any mark at step 0 and the evaluation at step 0
    recorded. If the logits of that evaluation are not all finite, it is not recorded and the run
    has diverged at step 0. ValueError if the model's seed or vocabulary differs from the
    stream's."""
    task = stream.task
    if (model.seed, model.vocabulary) != (task.seed, task.vocabulary):
        raise ValueError(
            f"the model is of seed {model.seed} at vocabulary {model.vocabulary}, the stream of "
            f"seed {task.seed} at vocabulary {task.vocabulary}"
        )
    device = model.token_embedding.weight.device
    columns = len(task.taught_rows)  # writes and taught_second_moment have one per taught row
    names = tuple(name for name, _ in model.named_parameters())
    empty = Run(
        seed=task.seed,
        vocabulary=task.vocabulary,
        schedule=stream.schedule.settings(),
        optimiser=optimiser.settings(),
        steps=0,
        diverged_at=None,
        loss=np.empty(0, dtype=np.float64),
        second_moment=np.empty((0, len(SUMMARY_COLUMNS)), dtype=np.float64),
        evaluation_steps=np.empty(0, dtype=np.int64),
        answers=np.empty((0, len(task.probe_set.tokens)), dtype=np.int8),
        holdout_accuracy=np.empty(0, dtype=np.float64),
        first_lesson_class=task.probe_set.first_lesson_class.copy(),
        second_lesson_class=task.probe_set.second_lesson_class.copy(),
        writes=np.full((2, columns), np.nan),
        taught_second_moment=np.full((len(MARKS), columns), np.nan),
        parameter_second_moment=np.full((len(MARKS), len(names)), np.nan),
        parameter_names=names,
        changes=(),
    )
    training = Training(
        model=model,
        optimiser=optimiser.build(model.parameters()),
        seen=torch.zeros(task.rows, dtype=torch.bool, device=device),
        step=0,
        run=empty,
        _writes=torch.zeros(2, columns, dtype=torch.float64, device=device),
    )
    records = _Records(training, stream)
    finite = records.add(training)
    training.run = records.run(training, diverged_at=None if finite else 0)
    return training


def _advance(training: Training, stream: Stream, until: int, changes: Sequence[Change] = ()) -> Run:
    """Train the batches from `training.step` to `until - 1` in place, and return the run extended
    to the step reached, which is also stored in `training.run`.

    Before each update `loss_scale` is set back to 1.0 and every change is called in order with
    the step and the training. The notes they appended are then checked with `_check_notes`, so a
    note it refuses raises before the step's batch is trained. Once the last update is made,
    `loss_scale` is set back to 1.0, since no update follows. The run stops at a batch whose loss
    is not finite: that step becomes `diverged_at`, its update is not applied and nothing is
    recorded for it. It also stops after an update at whose step the logits of the evaluation are
    not all finite: that step becomes `diverged_at`, and its evaluation is not recorded. A run
    that has diverged is trained no further. ValueError if `until` is outside [training.step,
    schedule.end]; TypeError if it is not an integer."""
    end = stream.schedule.end
    until = _integer(until, "until")
    if not training.step <= until <= end:
        raise ValueError(f"until must be in [{training.step}, {end}], not {until}")
    records = _Records(training, stream)
    diverged_at = training.run.diverged_at
    noted = len(training.notes)
    while diverged_at is None and training.step < until:
        step = training.step
        training.loss_scale = 1.0
        for change in changes:
            change(step, training)
        _check_notes(training.notes, noted, step)
        noted = len(training.notes)
        model, optimiser = training.model, training.optimiser
        tokens, labels = (
            torch.from_numpy(array).to(records.device) for array in stream.batch(step)
        )
        loss = F.cross_entropy(model(tokens), labels)
        value = loss.item()
        if not math.isfinite(value):
            diverged_at = step
            break
        if training.loss_scale != 1.0:
            loss = loss * training.loss_scale
        lesson = records.lesson_of(step)
        weight = model.token_embedding.weight
        if lesson is not None:
            before = weight.detach()[records.taught].clone()
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        records.loss.append(value)
        if lesson is not None:
            moved = (weight.detach()[records.taught] - before).abs().mean(dim=1).double()
            training._writes[lesson] += moved
        training.seen[tokens.flatten()] = True
        training.step = step + 1
        if not records.add(training):
            diverged_at = training.step
    # a loss scale lasts one update, and no update follows here
    training.loss_scale = 1.0
    training.run = records.run(training, diverged_at)
    return training.run


def _check_notes(notes: list, start: int, step: int) -> None:
    """Refuse a note made at `step` that a saved run would not give back equal.

    `notes[start:]` are the notes the changes of `step` appended; those before them are not
    checked. Each must be a dict with str keys whose values are None, bools, ints, finite floats,
    strs, lists of these or dicts of these with str keys. An np.float64 is a float. TypeError for
    a note that is not a dict, a key that is not a str, or a value of any other type, such as a
    tuple, a tensor, an array, a numpy integer or bool, or a numpy float other than np.float64;
    ValueError for a float that is NaN or infinite. The message names the step and where in the
    note the value is. A run is saved long after its notes are made, so a note that could not be
    saved, or would come back different, is refused at the step that made it."""
    for note in notes[start:]:
        if not isinstance(note, dict):
            raise TypeError(f"the note made at step {step} is a {type(note).__name__}, not a dict")
        _check_note_value(note, f"the note made at step {step}")


def _check_note_value(value, where: str) -> None:
    """Refuse `value`, found at `where` in a note, unless a note may hold it; dicts and lists are
    checked through to every value they hold."""
    if value is None or isinstance(value, bool | int | str):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{where} is {value}; a note's numbers must be finite")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _check_note_value(item, f"{where}[{index}]")
        return
    if isinstance(value, dict):
        for name, item in value.items():
            if not isinstance(name, str):
                raise TypeError(f"{where} has the key {name!r}; a note's keys must be str")
            _check_note_value(item, f"{where}[{name!r}]")
        return
    raise TypeError(f"{where} is of type {type(value).__name__}, which a note cannot hold")


def _capture(training: Training) -> State:
    """The state of `training` at its step. The weights, the optimiser state and the seen mask are
    copied to the CPU, so they share no memory with the live training; the run is the training's
    own, which training never writes again once returned. ValueError if the step is strictly
    inside a lesson, after its onset and before its exit: the write sums in progress are not part
    of a state."""
    run, step = training.run, training.step
    schedule = Schedule(**run.schedule)
    for lesson in (schedule.first_lesson, schedule.second_lesson):
        if lesson.onset < step < lesson.exit:
            raise ValueError(
                f"step {step} is inside the lesson from {lesson.onset} to {lesson.exit}"
            )
    model = training.model
    return State(
        key=_state_key(run.seed, run.vocabulary, run.schedule, run.optimiser),
        step=step,
        weights={name: _on_cpu(tensor) for name, tensor in model.state_dict().items()},
        optimiser=_on_cpu(training.optimiser.state_dict()),
        parameter_names=tuple(name for name, _ in model.named_parameters()),
        seen=training.seen.cpu().numpy().copy(),
        run=run,
    )


def _resume(state: State, stream: Stream, *, device: str | torch.device | None = None) -> Training:
    """The training of `state` on `stream`, with a new model on `device` and a new optimiser,
    loaded from copies of the state's weights and optimiser state.

    ValueError if the stream's seed, vocabulary or schedule differs from the state's key, if the
    state's seen mask differs from the stream's at its step, or if its parameter names differ
    from the new model's."""
    task, schedule = stream.task, stream.schedule
    wanted = {"seed": task.seed, "vocabulary": task.vocabulary, "schedule": schedule.settings()}
    found = {name: state.key[name] for name in wanted}
    if found != wanted:
        raise ValueError(f"the state is of {found}, the stream of {wanted}")
    if not np.array_equal(state.seen, stream.seen_before(state.step)):
        raise ValueError(f"the state's seen mask differs from the stream's at step {state.step}")
    model = _uninitialised(task.seed, task.vocabulary, device=device)
    names = tuple(name for name, _ in model.named_parameters())
    if names != state.parameter_names:
        raise ValueError("the state's parameter names differ from the model's")
    model.load_state_dict(state.weights)  # copies into the parameters
    optimiser = _optimiser_of(state.key["optimiser"]).build(model.parameters())
    # load_state_dict keeps the tensors it is given: without the copy, training would change the
    # state, and the next continuation from it would start from the wrong place
    optimiser.load_state_dict(copy.deepcopy(state.optimiser))
    device = model.token_embedding.weight.device
    writes = np.where(np.isnan(state.run.writes), 0.0, state.run.writes)
    return Training(
        model=model,
        optimiser=optimiser,
        seen=torch.tensor(state.seen, device=device),
        step=state.step,
        run=state.run,
        notes=list(state.run.changes),
        _writes=torch.tensor(writes, dtype=torch.float64, device=device),
    )


def _on_cpu(value):
    """`value` with every tensor in it copied to the CPU, through dicts, lists and tuples. The
    copy is explicit: on the CPU, `.to("cpu")` returns the same tensor."""
    if isinstance(value, Tensor):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {name: _on_cpu(item) for name, item in value.items()}
    if isinstance(value, list):
        return [_on_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_on_cpu(item) for item in value)
    return value


def _optimiser_of(settings: dict) -> Adam | SGD:
    """The Adam or SGD whose `settings()` are `settings`."""
    options = dict(settings)
    name = options.pop("name")
    kinds = {"adam": Adam, "sgd": SGD}
    if name not in kinds:
        raise ValueError(f"no optimiser is named {name!r}")
    return kinds[name](**options)


def _state_key(seed: int, vocabulary: int, schedule: dict, optimiser: dict) -> dict:
    """The key of a state: the run's seed and vocabulary, and copies of its schedule's settings
    and of the settings of the optimiser it started with."""
    return {
        "seed": seed,
        "vocabulary": vocabulary,
        "schedule": dict(schedule),
        "optimiser": dict(optimiser),
    }


def _folder_name(key: dict) -> str:
    """The folder of the state of `key`: a readable name, then the first 12 hex digits of the
    sha256 of the key's canonical JSON, which tells apart keys the readable name does not."""
    schedule, optimiser = key["schedule"], key["optimiser"]
    name = optimiser["name"]
    value = optimiser["beta2"] if name == "adam" else optimiser["learning_rate"]
    readable = (
        f"seed-{key['seed']}_vocabulary-{key['vocabulary']}"
        f"_first_onset-{schedule['first_onset']}_gap-{schedule['gap']}"
        f"_lesson_steps-{schedule['lesson_steps']}_{name}-{value!s}"
    )
    canonical = json.dumps(key, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    return f"{readable}_{digest}"


def _save_state(state: State, folder: Path, device: str) -> None:
    """Save `state` in `folder`: `key.json` with the key, the step, torch's version and the type
    of the device it was trained on, and `state.pt` with the rest. Both files are written into a
    hidden partial folder beside it, which is renamed once both are complete, so a saved state is
    whole or absent. The state a key names is the same whoever trains it, so when another process
    has saved it in `folder` meanwhile, that one is kept and the partial folder is dropped."""
    partial = folder.with_name(f".{folder.name}.partial")
    if partial.exists():
        shutil.rmtree(partial)  # left by a save that stopped before its rename
    partial.mkdir(parents=True)
    record = {
        "key": state.key,
        "step": state.step,
        "torch": str(torch.__version__),
        "device": device,
    }
    (partial / "key.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    run = {
        part.name: _as_tensor(getattr(state.run, part.name))
        for part in dataclasses.fields(state.run)
    }
    contents = {
        "weights": state.weights,
        "optimiser": state.optimiser,
        "parameter_names": state.parameter_names,
        "seen": torch.tensor(state.seen),
        "run": run,
    }
    torch.save(contents, partial / "state.pt")
    try:
        partial.rename(folder)
    except OSError:
        if not folder.exists():
            raise
        shutil.rmtree(partial)  # another process saved the same state meanwhile


def _as_tensor(value):
    """An array as a tensor, which torch loads without unpickling numpy; anything else as it
    is."""
    return torch.tensor(value) if isinstance(value, np.ndarray) else value


def _load_state(folder: Path, key: dict) -> State:
    """The state saved in `folder`. ValueError, naming both keys, if the key stored in its
    `key.json` is not `key`; the other entries of `key.json` are not compared."""
    record = json.loads((folder / "key.json").read_text())
    if record["key"] != key:
        stored, wanted = (json.dumps(each, sort_keys=True) for each in (record["key"], key))
        raise ValueError(
            f"the state saved in {folder.name} is of key {stored}, not of the key asked for, "
            f"{wanted}"
        )
    contents = torch.load(folder / "state.pt", map_location="cpu", weights_only=True)
    run = {
        name: value.numpy() if isinstance(value, Tensor) else value
        for name, value in contents["run"].items()
    }
    return State(
        key=key,
        step=record["step"],
        weights=contents["weights"],
        optimiser=contents["optimiser"],
        parameter_names=contents["parameter_names"],
        seen=contents["seen"].numpy(),
        run=Run(**run),
    )


def _mark_steps(schedule: Schedule) -> tuple[int, ...]:
    """The steps of MARKS, in MARKS order."""
    first, second = schedule.first_lesson, schedule.second_lesson
    return first.onset, first.exit, second.onset, second.exit


def _second_moment(model: Classifier, optimiser: torch.optim.Optimizer) -> Tensor | None:
    """The embedding's second moment as a run records it. The live tensor when the optimiser holds
    one; a table of zeros under an Adam that has not stepped yet; None under an optimiser that
    keeps none, such as SGD."""
    v = embedding_second_moment(model, optimiser)
    if v is None and isinstance(optimiser, torch.optim.Adam):
        return torch.zeros_like(model.token_embedding.weight.detach())
    return v


def _parameter_means(model: Classifier, optimiser: torch.optim.Optimizer) -> np.ndarray:
    """The mean of the optimiser's second moment of each parameter of `model`, float64 (P,), in
    `named_parameters()` order, as a run records it at a mark: computed in the moment's float32
    and read back in one transfer. 0 for a parameter Adam holds no second moment for yet; all NaN
    under an optimiser that keeps none, such as SGD."""
    if not isinstance(optimiser, torch.optim.Adam):
        return np.full(len(list(model.parameters())), np.nan)
    means = []
    for parameter in model.parameters():
        # state.get, because indexing the optimiser's state would add an empty entry
        v = optimiser.state.get(parameter, {}).get("exp_avg_sq")
        means.append(parameter.new_zeros(()) if v is None else v.mean())
    return np.array(torch.stack(means).double().tolist(), dtype=np.float64)


def _logits(model: Classifier, tokens: Tensor) -> Tensor:
    """The model's logits for each row, EVALUATION_BATCH rows per forward pass."""
    logits = [
        model(tokens[i : i + EVALUATION_BATCH]) for i in range(0, len(tokens), EVALUATION_BATCH)
    ]
    return torch.cat(logits)


def _evaluate(
    model: Classifier, probes: Tensor, holdout_tokens: Tensor, holdout_labels: Tensor
) -> tuple[np.ndarray, float] | None:
    """The class the model names for each probe row, int8, and its accuracy on the holdout set;
    None if any logit of either set is not finite, since the class named is then not a measure of
    the model. The model runs in eval mode with no gradients and its weights are only read."""
    model.eval()
    with torch.no_grad():
        probe_logits = _logits(model, probes)
        holdout_logits = _logits(model, holdout_tokens)
    model.train()
    if not (torch.isfinite(probe_logits).all() and torch.isfinite(holdout_logits).all()):
        return None
    answers = probe_logits.argmax(dim=-1)
    accuracy = (holdout_logits.argmax(dim=-1) == holdout_labels).double().mean().item()
    return answers.to(torch.int8).cpu().numpy(), accuracy


def _extended(array: np.ndarray, rows: list) -> np.ndarray:
    """A new array: `array` followed by `rows`, in the dtype of `array`."""
    added = np.array(rows, dtype=array.dtype).reshape(-1, *array.shape[1:])
    return np.concatenate([array, added])


class _Records:
    """What one call of `_start` or `_advance` adds to the run it starts from.

    The new rows are kept in lists, and `run` returns a new Run with new arrays, so a run that was
    returned is never written again. The probe tokens, the holdout set and the taught rows are
    made into tensors on the model's device once per call."""

    def __init__(self, training: Training, stream: Stream):
        task, schedule = stream.task, stream.schedule
        self.base = training.run
        self.device = training.model.token_embedding.weight.device
        self.taught = torch.tensor(task.taught_rows, device=self.device)
        self.query = task.query
        self.probes = torch.tensor(task.probe_set.tokens, device=self.device)
        holdout = task.holdout()
        self.holdout_tokens = torch.tensor(holdout.tokens, device=self.device)
        self.holdout_labels = torch.tensor(holdout.labels, device=self.device)
        self.lessons = (schedule.first_lesson, schedule.second_lesson)
        self.marks = _mark_steps(schedule)
        self.evaluations = frozenset(schedule.evaluations)
        self.loss: list[float] = []
        self.second_moment: list[np.ndarray] = []
        self.evaluation_steps: list[int] = []
        self.answers: list[np.ndarray] = []
        self.holdout_accuracy: list[float] = []
        self.taught_second_moment = self.base.taught_second_moment.copy()
        self.parameter_second_moment = self.base.parameter_second_moment.copy()

    def lesson_of(self, step: int) -> int | None:
        """0 if `step` is in the first lesson, 1 if it is in the second, None otherwise."""
        return next((row for row, lesson in enumerate(self.lessons) if step in lesson), None)

    def add(self, training: Training) -> bool:
        """The records of `training.step`: the summary row, the taught values and every
        parameter's mean second moment at every mark that falls on it, and an evaluation if one
        is due. False, with no evaluation recorded, if the evaluation's logits are not all finite:
        the run has diverged at this step."""
        step = training.step
        v = _second_moment(training.model, training.optimiser)
        if v is None:
            row = np.full(len(SUMMARY_COLUMNS), np.nan)
        else:
            row = summary(v, taught_rows=self.taught, seen=training.seen, query_row=self.query)
        self.second_moment.append(row)
        for mark, mark_step in enumerate(self.marks):
            if mark_step == step:
                means = _parameter_means(training.model, training.optimiser)
                self.parameter_second_moment[mark] = means
                if v is not None:
                    self.taught_second_moment[mark] = taught_values(v, self.taught)
        if step in self.evaluations:
            evaluation = _evaluate(
                training.model, self.probes, self.holdout_tokens, self.holdout_labels
            )
            if evaluation is None:
                return False
            answers, accuracy = evaluation
            self.evaluation_steps.append(step)
            self.answers.append(answers)
            self.holdout_accuracy.append(accuracy)
        return True

    def run(self, training: Training, diverged_at: int | None) -> Run:
        """The run as of `training.step`: the run this call started from, extended by the rows
        recorded since. A lesson's writes are taken from the training once its exit is reached."""
        base = self.base
        writes = np.full_like(base.writes, np.nan)
        for row, lesson in enumerate(self.lessons):
            if training.step >= lesson.exit:
                writes[row] = training._writes[row].cpu().numpy()
        return dataclasses.replace(
            base,
            steps=training.step,
            diverged_at=diverged_at,
            loss=_extended(base.loss, self.loss),
            second_moment=_extended(base.second_moment, self.second_moment),
            evaluation_steps=_extended(base.evaluation_steps, self.evaluation_steps),
            answers=_extended(base.answers, self.answers),
            holdout_accuracy=_extended(base.holdout_accuracy, self.holdout_accuracy),
            writes=writes,
            taught_second_moment=self.taught_second_moment,
            parameter_second_moment=self.parameter_second_moment,
            changes=tuple(training.notes),
        )
