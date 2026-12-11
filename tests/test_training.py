import copy
import dataclasses
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from second_moment_protection.model import new_model
from second_moment_protection.moments import (
    embedding_second_moment,
    row_means,
    summary,
    taught_values,
)
from second_moment_protection.schedule import Schedule
from second_moment_protection.statistics import preference_at
from second_moment_protection.stream import build_stream
from second_moment_protection.training import (
    EVALUATION_BATCH,
    MARKS,
    SGD,
    Adam,
    Run,
    Training,
    _advance,
    _start,
    adam,
    sgd,
    train,
)
from tests.small import RUN_ARRAYS, RUN_VALUES, SHORT, TINY, VOCABULARY, assert_same_run

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def stream():
    return build_stream(SHORT, seed=0, vocabulary=VOCABULARY)


@pytest.fixture(scope="module")
def whole(stream):
    """SHORT trained in one call, with the global torch generator before and after."""
    before = torch.get_rng_state()
    run = train(new_model(0, VOCABULARY), stream)
    return SimpleNamespace(run=run, rng_before=before, rng_after=torch.get_rng_state())


@pytest.fixture(scope="module")
def stepped(stream):
    """SHORT trained one update per _advance call, with what the tests need after every update."""
    taught = torch.from_numpy(stream.task.taught_rows.copy())
    training = _start(new_model(0, VOCABULARY), stream, adam())
    record = SimpleNamespace(
        training=training,
        loss=[],
        weights=[],
        moment=[None],
        seen=[training.seen.clone()],
        runs={},
        copies={},
    )
    for step in range(SHORT.end):
        tokens, labels = (torch.from_numpy(array) for array in stream.batch(step))
        with torch.no_grad():
            record.loss.append(F.cross_entropy(training.model(tokens), labels).item())
        record.weights.append(training.model.token_embedding.weight.detach()[taught].clone())
        run = _advance(training, stream, step + 1)
        record.runs[step + 1] = run
        record.copies[step + 1] = copy.deepcopy(run)
        record.moment.append(embedding_second_moment(training.model, training.optimiser).clone())
        record.seen.append(training.seen.clone())
    record.weights.append(training.model.token_embedding.weight.detach()[taught].clone())
    return record


def evaluate(model, tokens):
    """The class the model names for each row, EVALUATION_BATCH rows per forward pass."""
    with torch.no_grad():
        logits = [
            model(tokens[i : i + EVALUATION_BATCH]) for i in range(0, len(tokens), EVALUATION_BATCH)
        ]
    return torch.cat(logits).argmax(dim=-1).numpy()


def test_adam():
    assert adam() == Adam(learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-08)
    assert adam().settings() == {
        "name": "adam",
        "learning_rate": 0.001,
        "beta1": 0.9,
        "beta2": 0.999,
        "epsilon": 1e-08,
    }
    assert adam(0.99).settings()["beta2"] == 0.99 and adam(0.0).beta2 == 0.0
    assert type(adam(np.float64(0.99)).beta2) is float
    with pytest.raises(dataclasses.FrozenInstanceError):
        adam().beta2 = 0.9
    group = (
        adam(np.float32(0.99)).build([torch.nn.Parameter(torch.zeros(2))]).param_groups[0]
    )  # torch refuses a numpy float32 beta
    expected = {
        "lr": 0.001,
        "betas": (0.9, float(np.float32(0.99))),
        "eps": 1e-08,
        "weight_decay": 0.0,
        "amsgrad": False,
        "maximize": False,
        "foreach": False,
        "capturable": False,
        "differentiable": False,
        "fused": False,
    }
    assert {name: group[name] for name in expected} == expected
    for beta2 in (1.0, -0.1, float("nan")):
        with pytest.raises(ValueError):
            adam(beta2)


def test_sgd():
    assert sgd(0.1) == SGD(learning_rate=0.1, momentum=0.9)
    assert sgd(0.1).settings() == {"name": "sgd", "learning_rate": 0.1, "momentum": 0.9}
    group = sgd(0.1).build([torch.nn.Parameter(torch.zeros(2))]).param_groups[0]
    expected = {
        "lr": 0.1,
        "momentum": 0.9,
        "dampening": 0,
        "weight_decay": 0,
        "nesterov": False,
        "maximize": False,
        "foreach": False,
        "differentiable": False,
        "fused": False,
    }
    assert {name: group[name] for name in expected} == expected
    for learning_rate, momentum in (
        (0.0, 0.9),
        (-1.0, 0.9),
        (float("nan"), 0.9),
        (0.1, 1.0),
        (0.1, -0.1),
    ):
        with pytest.raises(ValueError):
            sgd(learning_rate, momentum)


@pytest.mark.parametrize("beta2", [0.9, 0.99, 0.999, 0.9999])
def test_adam_multiplies_the_second_moment_of_a_row_with_no_gradient_by_beta2(beta2):
    parameter = torch.nn.Parameter(torch.full((2, 4), 0.02))
    optimiser = adam(beta2).build([parameter])
    for _ in range(5):
        parameter.grad = torch.tensor([[0.01, -0.02, 0.003, 0.5], [0.0, 0.0, 0.0, 0.0]])
        optimiser.step()
    state = optimiser.state[parameter]
    trace = [state["exp_avg_sq"][0].clone()]
    for _ in range(1000):
        parameter.grad = torch.zeros(
            2, 4
        )  # zero, not None: the row is in the table but not in the batch
        optimiser.step()
        trace.append(state["exp_avg_sq"][0].clone())
    for n in range(1, 1001):  # one float32 multiplication by float32(beta2) at every step
        assert torch.equal(trace[n], trace[n - 1] * beta2), n
        assert np.array_equal(trace[n].numpy(), trace[n - 1].numpy() * np.float32(beta2)), n
    if beta2 != 0.9:  # at 0.9 the moment turns subnormal within 1,000 steps
        closed_form = trace[0].double() * beta2 ** torch.arange(1001, dtype=torch.float64)[:, None]
        torch.testing.assert_close(torch.stack(trace).double(), closed_form, rtol=1e-4, atol=0)
    assert state["step"].item() == 1005.0
    assert not state["exp_avg_sq"][1].any() and not state["exp_avg"][1].any()
    assert torch.equal(parameter.detach()[1], torch.full((4,), 0.02))


def test_the_short_schedule():
    assert (SHORT.first_lesson.onset, SHORT.first_lesson.exit) == (20, 24)
    assert (SHORT.second_lesson.onset, SHORT.second_lesson.exit) == (30, 34)
    assert SHORT.readout == 44 and SHORT.evaluations == (0, 20, 24, 34, 40, 44, 60)


def test_constants_and_the_fields_of_a_run():
    assert EVALUATION_BATCH == 2048
    assert MARKS == ("first_onset", "first_exit", "second_onset", "second_exit")
    names = [field.name for field in dataclasses.fields(Run)]
    assert names == [*RUN_VALUES[:-2], *RUN_ARRAYS, "parameter_names", "changes"]
    # assert_same_run compares every field
    assert set(names) == {*RUN_VALUES, *RUN_ARRAYS}


def test_start(stream):
    training = _start(new_model(0, VOCABULARY), stream, adam())
    assert isinstance(training, Training)
    assert (training.step, training.loss_scale, training.notes) == (0, 1.0, [])
    assert (
        training.seen.dtype == torch.bool
        and training.seen.shape == (513,)
        and not training.seen.any()
    )
    assert isinstance(training.optimiser, torch.optim.Adam)
    assert (
        len(training.optimiser.param_groups) == 1
        and len(training.optimiser.param_groups[0]["params"]) == 38
    )
    assert training.run.steps == 0 and training.run.evaluation_steps.tolist() == [0]
    fresh = new_model(0, VOCABULARY).state_dict()
    for name, tensor in training.model.state_dict().items():
        assert torch.equal(tensor, fresh[name]), (
            name
        )  # the evaluation at step 0 only read the weights


def test_what_a_run_records(whole, stream):
    run, task = whole.run, stream.task
    assert (run.seed, run.vocabulary, run.steps, run.diverged_at, run.changes) == (
        0,
        256,
        60,
        None,
        (),
    )
    assert run.schedule == SHORT.settings() and run.optimiser == adam().settings()
    assert run.loss.dtype == np.float64 and run.loss.shape == (60,) and np.isfinite(run.loss).all()
    assert run.second_moment.dtype == np.float64 and run.second_moment.shape == (61, 7)
    assert run.evaluation_steps.dtype == np.int64 and run.evaluation_steps.tolist() == [
        0,
        20,
        24,
        34,
        40,
        44,
        60,
    ]
    assert run.answers.dtype == np.int8 and run.answers.shape == (7, 2240)
    assert 0 <= run.answers.min() and run.answers.max() <= 7
    assert run.holdout_accuracy.dtype == np.float64 and run.holdout_accuracy.shape == (7,)
    assert np.array_equal(run.holdout_accuracy * 2048, np.round(run.holdout_accuracy * 2048))
    assert run.first_lesson_class.dtype == np.int64
    assert np.array_equal(run.first_lesson_class, task.probe_set.first_lesson_class)
    assert np.array_equal(run.second_lesson_class, task.probe_set.second_lesson_class)
    assert (
        run.writes.dtype == np.float64
        and run.writes.shape == (2, 256)
        and np.isfinite(run.writes).all()
    )
    assert run.taught_second_moment.dtype == np.float64 and run.taught_second_moment.shape == (
        4,
        256,
    )
    names = tuple(name for name, _ in new_model(0, VOCABULARY).named_parameters())
    assert run.parameter_names == names and len(names) == 38
    assert run.parameter_second_moment.dtype == np.float64
    assert run.parameter_second_moment.shape == (4, 38)
    assert np.isfinite(run.parameter_second_moment).all()
    with pytest.raises(dataclasses.FrozenInstanceError):
        run.steps = 0


def test_training_draws_no_random_numbers(whole):
    assert torch.equal(whole.rng_before, whole.rng_after)


def test_evaluations_at_other_steps_do_not_change_training(whole):
    # SHORT but for evaluation_every: no evaluation at 20 or 40, and one at 30
    other = Schedule(20, 10, 4, readout_delay=10, end=60, evaluation_every=30)
    run = train(new_model(0, VOCABULARY), build_stream(other, seed=0, vocabulary=VOCABULARY))
    assert run.evaluation_steps.tolist() == [0, 24, 30, 34, 44, 60]
    assert whole.run.evaluation_steps.tolist() == [0, 20, 24, 34, 40, 44, 60]
    assert np.array_equal(run.loss, whole.run.loss)
    assert np.array_equal(run.second_moment, whole.run.second_moment, equal_nan=True)


def test_training_in_steps_equals_training_in_one_call(stepped, whole):
    assert_same_run(stepped.training.run, whole.run)


def test_loss_b_is_the_loss_of_batch_b_before_the_update_that_trains_it(stepped):
    assert stepped.training.run.loss.tolist() == stepped.loss


def test_second_moment_row_s_is_the_summary_after_s_updates(stepped, stream):
    run, task = stepped.training.run, stream.task
    taught = torch.from_numpy(task.taught_rows.copy())
    assert np.array_equal(
        run.second_moment[0], [0, 0, np.nan, np.nan, np.nan, np.nan, 1.0], equal_nan=True
    )
    for s in range(1, SHORT.end + 1):
        seen = torch.from_numpy(stream.seen_before(s))
        expected = summary(stepped.moment[s], taught_rows=taught, seen=seen, query_row=task.query)
        assert np.array_equal(run.second_moment[s], expected, equal_nan=True), s


def test_the_run_carries_the_seen_mask_of_the_stream(stepped, stream):
    for s, seen in enumerate(stepped.seen):
        assert seen.dtype == torch.bool and np.array_equal(seen.numpy(), stream.seen_before(s)), s
    for s in range(1, SHORT.end + 1):
        assert torch.equal(row_means(stepped.moment[s]) > 0, stepped.seen[s]), (
            s
        )  # dense Adam: v > 0 once seen


def test_writes_are_the_summed_mean_absolute_change_of_each_taught_row(stepped, stream):
    run = stepped.training.run
    for row, lesson in enumerate((SHORT.first_lesson, SHORT.second_lesson)):
        expected = np.zeros(256)
        for s in range(lesson.onset, lesson.exit):
            expected += (
                (stepped.weights[s + 1] - stepped.weights[s]).abs().mean(dim=1).double().numpy()
            )
        assert np.array_equal(run.writes[row], expected), row
        seen = stream.seen_before(lesson.exit)[stream.task.taught_rows]
        assert np.array_equal(run.writes[row] > 0, seen), (
            row
        )  # a row moves once its token has been seen


def test_taught_values_are_kept_at_the_four_marks(stepped, stream):
    taught = torch.from_numpy(stream.task.taught_rows.copy())
    steps = (
        SHORT.first_lesson.onset,
        SHORT.first_lesson.exit,
        SHORT.second_lesson.onset,
        SHORT.second_lesson.exit,
    )
    for row, step in enumerate(steps):
        expected = taught_values(stepped.moment[step], taught)
        assert np.array_equal(stepped.training.run.taught_second_moment[row], expected), MARKS[row]


def test_every_parameter_s_mean_second_moment_is_kept_at_the_four_marks(whole, stream):
    training = _start(new_model(0, VOCABULARY), stream, adam())
    marks = (
        SHORT.first_lesson.onset,
        SHORT.first_lesson.exit,
        SHORT.second_lesson.onset,
        SHORT.second_lesson.exit,
    )
    for row, step in enumerate(marks):
        _advance(training, stream, step)
        state = training.optimiser.state
        # the mean of each tensor's second moment in float32, as Adam holds it, read as float64
        expected = [
            state[p]["exp_avg_sq"].mean().double().item() for p in training.model.parameters()
        ]
        assert whole.run.parameter_second_moment[row].tolist() == expected, MARKS[row]
    names = [name for name, _ in training.model.named_parameters()]
    embedding = names.index("token_embedding.weight")
    # the embedding's column is the mean over every row of the table, not over the taught rows
    assert (
        whole.run.parameter_second_moment[2, embedding] < whole.run.taught_second_moment[2].mean()
    )


def test_unfinished_lessons_and_marks_not_reached_are_nan(stepped):
    runs = stepped.copies
    assert np.isnan(runs[22].writes).all()
    assert np.isfinite(runs[24].writes[0]).all() and np.isnan(runs[24].writes[1]).all()
    assert (
        np.isfinite(runs[20].taught_second_moment[0]).all()
        and np.isnan(runs[20].taught_second_moment[1:]).all()
    )
    assert (
        np.isfinite(runs[20].parameter_second_moment[0]).all()
        and np.isnan(runs[20].parameter_second_moment[1:]).all()
    )
    assert np.isnan(runs[30].parameter_second_moment[3]).all()
    assert (
        np.isfinite(runs[30].taught_second_moment[:3]).all()
        and np.isnan(runs[30].taught_second_moment[3]).all()
    )
    assert np.isfinite(runs[34].writes).all() and np.isfinite(runs[34].taught_second_moment).all()


def test_a_run_that_stops_early_holds_what_was_done_and_nothing_more(stepped):
    early, full = stepped.copies[22], stepped.training.run
    assert early.steps == 22 and early.loss.shape == (22,) and early.second_moment.shape == (23, 7)
    assert early.evaluation_steps.tolist() == [0, 20] and early.answers.shape == (2, 2240)
    assert np.array_equal(early.loss, full.loss[:22])
    assert np.array_equal(early.second_moment, full.second_moment[:23], equal_nan=True)
    assert np.array_equal(early.answers, full.answers[:2])


def test_a_returned_run_is_never_changed_by_later_training(stepped):
    for s in (1, 22, 24, 30, 34):
        assert_same_run(stepped.runs[s], stepped.copies[s])


def test_an_evaluation_reads_the_model_at_its_step(stepped, stream):
    run, task = stepped.training.run, stream.task
    probes = torch.from_numpy(task.probe_set.tokens.copy())
    holdout = task.holdout()
    for index, model in ((0, new_model(0, VOCABULARY)), (-1, stepped.training.model)):
        assert np.array_equal(run.answers[index], evaluate(model, probes))
        correct = (evaluate(model, torch.from_numpy(holdout.tokens.copy())) == holdout.labels).sum()
        assert run.holdout_accuracy[index] == correct / 2048


def test_train_sets_the_deterministic_mode_and_can_stop_at_step_0(stream):
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run = train(new_model(0, VOCABULARY), stream, until=np.int64(0))
    assert torch.are_deterministic_algorithms_enabled() and not torch.backends.cudnn.benchmark
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    assert run.steps == 0 and run.loss.shape == (0,) and run.second_moment.shape == (1, 7)
    assert run.evaluation_steps.tolist() == [0] and run.answers.shape == (1, 2240)
    assert np.isnan(run.writes).all() and np.isnan(run.taught_second_moment).all()


def test_a_mark_at_step_0_holds_the_zero_moment_of_a_new_adam():
    early = build_stream(
        Schedule(0, 2, 2, readout_delay=2, end=8, evaluation_every=8), seed=0, vocabulary=VOCABULARY
    )
    run = train(new_model(0, VOCABULARY), early, until=0)
    assert (
        run.taught_second_moment[0].tolist() == [0.0] * 256
        and np.isnan(run.taught_second_moment[1:]).all()
    )
    # every parameter's too: Adam holds no second moment before its first step
    assert run.parameter_second_moment[0].tolist() == [0.0] * 38
    assert np.isnan(run.parameter_second_moment[1:]).all()


def test_importing_training_sets_the_cublas_workspace():
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] in (
        ":4096:8",
        ":16:8",
    )  # the two deterministic settings


def test_train_refuses_a_model_of_another_stream_and_a_step_outside_it(stream):
    with pytest.raises(ValueError):
        train(new_model(1, VOCABULARY), stream)
    with pytest.raises(ValueError):
        train(new_model(0, 264), stream)
    for until, error in ((-1, ValueError), (61, ValueError), (30.0, TypeError), (True, TypeError)):
        with pytest.raises(error):
            train(new_model(0, VOCABULARY), stream, until=until)


def test_a_run_whose_loss_stops_being_finite_ends_there(stream):
    training = _start(new_model(0, VOCABULARY), stream, sgd(1e3))
    run = _advance(training, stream, SHORT.end)
    # a new model's first loss is finite, and this learning rate overflows within a few updates
    assert 1 <= run.diverged_at < 20
    assert run.steps == run.diverged_at == training.step == len(run.loss)
    assert np.isfinite(run.loss).all()
    assert run.second_moment.shape == (run.steps + 1, 7) and np.isnan(run.second_moment).all()
    assert run.evaluation_steps.tolist() == [0] and run.answers.shape == (1, 2240)
    assert np.isnan(run.writes).all() and np.isnan(run.taught_second_moment).all()


def finite_logits(model, tokens):
    """Whether every logit the model gives for the rows is finite, EVALUATION_BATCH rows at a
    time."""
    with torch.no_grad():
        return all(
            bool(torch.isfinite(model(tokens[i : i + EVALUATION_BATCH])).all())
            for i in range(0, len(tokens), EVALUATION_BATCH)
        )


def test_an_evaluation_whose_logits_are_not_finite_is_not_recorded_and_ends_the_run():
    # SHORT with an evaluation after every update. SGD at this learning rate blows the weights up
    # within a few updates, and the evaluation after that update comes before the next batch's loss.
    every_step = Schedule(20, 10, 4, readout_delay=10, end=60, evaluation_every=1)
    stream = build_stream(every_step, seed=0, vocabulary=VOCABULARY)
    task = stream.task
    evaluated = torch.from_numpy(np.concatenate([task.probe_set.tokens, task.holdout().tokens]))
    training = _start(new_model(0, VOCABULARY), stream, sgd(1e3))
    finite = {0: finite_logits(training.model, evaluated)}  # by step: the model's logits
    while training.run.diverged_at is None and training.step < every_step.end:
        _advance(training, stream, training.step + 1)
        finite[training.step] = finite_logits(training.model, evaluated)
    run, step = training.run, training.run.diverged_at
    assert step is not None and 1 <= step < 20
    assert run.steps == step == training.step
    assert all(finite[s] for s in range(step)) and not finite[step]
    # every evaluation recorded is of finite logits; the one at the divergence is not recorded
    assert run.evaluation_steps.tolist() == list(range(step))
    assert run.answers.shape == (step, 2240) and run.holdout_accuracy.shape == (step,)
    assert run.loss.shape == (step,) and np.isfinite(run.loss).all()
    assert run.second_moment.shape == (step + 1, 7)
    value, share = preference_at(run, step)
    assert math.isnan(value) and math.isnan(share)
    # a run told to stop right after the update that blew the weights up records it too
    assert_same_run(train(new_model(0, VOCABULARY), stream, sgd(1e3), until=step), run)


def test_a_model_whose_logits_are_not_finite_at_step_0_is_not_trained(stream):
    model = new_model(0, VOCABULARY)
    # a probe token that batch 0 does not hold: the evaluation at step 0 is not finite, and the
    # loss of batch 0 is
    row = np.setdiff1d(stream.task.probe_set.tokens[:, :2], stream.batch(0)[0])[0]
    with torch.no_grad():
        model.token_embedding.weight[row] = float("nan")
    run = train(model, stream)
    assert (run.steps, run.diverged_at) == (0, 0)
    assert run.loss.shape == (0,) and run.second_moment.shape == (1, 7)
    assert run.evaluation_steps.tolist() == [] and run.answers.shape == (0, 2240)
    assert run.holdout_accuracy.shape == (0,)


def test_under_sgd_the_second_moment_is_recorded_as_missing():
    run = train(
        new_model(0, VOCABULARY),
        build_stream(TINY, seed=0, vocabulary=VOCABULARY),
        sgd(0.01),
        until=4,
    )
    assert run.optimiser == {"name": "sgd", "learning_rate": 0.01, "momentum": 0.9}
    assert run.diverged_at is None and np.isfinite(run.loss).all()
    assert run.second_moment.shape == (5, 7) and np.isnan(run.second_moment).all()
    assert np.isnan(
        run.taught_second_moment
    ).all()  # the first onset and exit are reached, with no second moment
    assert np.isnan(run.parameter_second_moment).all()
    assert np.isfinite(run.writes[0]).all() and np.isnan(run.writes[1]).all()


def test_a_run_holds_its_changes_as_a_tuple(whole):
    run = dataclasses.replace(whole.run, changes=[{"step": 30, "what": "noted"}])
    assert run.changes == ({"step": 30, "what": "noted"},)


def test_training_imports_neither_statistics_nor_results():
    code = "import sys, second_moment_protection.training; print(' '.join(sys.modules))"
    shown = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    held = set(shown.stdout.split())
    assert "second_moment_protection.training" in held
    assert not {"second_moment_protection.statistics", "second_moment_protection.results"} & held
