import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from second_moment_protection.model import new_model
from second_moment_protection.schedule import Schedule
from second_moment_protection.stream import build_stream
from second_moment_protection.training import _advance, _start, adam
from second_moment_protection.write_ratio import GRADIENT, _written, measured, simulate
from tests.small import SHORT, TINY, VOCABULARY

pytestmark = pytest.mark.filterwarnings("error")  # no division by zero, no empty median

LEARNING_RATE, EPSILON = 1e-3, 1e-8  # adam()'s
# the beta2 sweep's cells, all at first onset 1,500: (beta2, gap, lesson_steps)
SWEEP = (
    [(0.99, gap, 156) for gap in (160, 200, 250, 300, 3000)]
    + [(0.999, gap, 156) for gap in (300, 450, 700, 1000, 1500, 2200, 3000)]
    + [(0.9999, gap, 156) for gap in (300, 700, 1500, 3000)]
    + [(0.999, 3000, 624), (0.9999, 3000, 624)]
)


def test_the_gradient():
    assert GRADIENT == 1.0  # every ratio pinned below was computed with it


@pytest.mark.parametrize("beta2", [0.999, 0.9])
def test_one_batch_in_each_lesson_gives_one_nineteenth(beta2):
    # batch 0 trains with +1 at counter 1 and batch 1 with -1 at counter 2, so the second update
    # has m_hat = -0.01 / 0.19 and v_hat = 1 for any beta2. With the same sign it would be 1.
    schedule = Schedule(0, 1, 1, readout_delay=0, end=2)
    assert simulate(schedule, beta2) == pytest.approx(1 / 19, rel=1e-12)
    first, second = _written(schedule, beta2)
    assert first == pytest.approx(LEARNING_RATE / (1 + EPSILON), rel=1e-12)
    assert second == pytest.approx(LEARNING_RATE / 19 / (1 + EPSILON), rel=1e-12)


def test_a_quiet_batch_between_the_lessons_moves_the_moments_and_counts_in_neither():
    # batch 1 trains neither lesson; batch 2, the second lesson, has counter 3,
    # m_hat = -0.019 / 0.271 and v_hat = (1 + b^2) / (1 + b + b^2)
    b = 0.999
    v_hat = (1 + b**2) / (1 + b + b**2)
    expected = (0.019 / 0.271) * (1 + EPSILON) / (math.sqrt(v_hat) + EPSILON)
    assert simulate(Schedule(0, 2, 1, readout_delay=0, end=3), b) == pytest.approx(
        expected, rel=1e-12
    )


@pytest.mark.parametrize(
    ("schedule", "beta2", "second_beta2", "second_scale", "ratio"),
    [
        (SHORT, 0.999, None, 1.0, 0.3563327542430966),
        (SHORT, 0.999, 0.99, 1.0, 0.46341981543172767),
        (SHORT, 0.999, 0.9, 1.0, 0.30256234865826),
        (SHORT, 0.999, None, 0.1, 0.39236024924235074),
        (SHORT, 0.999, 0.9, 0.1, 1.8217734357522353),
        (TINY, 0.999, None, 1.0, 0.1174766023641199),
        (Schedule(1500, 300), 0.999, None, 1.0, 0.5587893539374119),
        (Schedule(1500, 3000), 0.999, None, 1.0, 1.003818332933485),
        (Schedule(6000, 300), 0.999, None, 1.0, 0.5401187786156089),
        (Schedule(6000, 3000), 0.999, None, 1.0, 0.8984240952250073),
        (Schedule(1500, 3000), 0.9999, None, 1.0, 0.8682448476079083),
        (Schedule(1500, 160), 0.99, None, 1.0, 0.6688077270936454),
        (Schedule(1500, 3000, 624), 0.999, None, 1.0, 0.9327580723875277),
        (Schedule(1500, 3000, 624), 0.9999, None, 1.0, 0.7804746329912179),
    ],
)
def test_simulated_ratios(schedule, beta2, second_beta2, second_scale, ratio):
    # computed in float64 by this simulation, whose sums the torch test below checks; they guard the
    # hit pattern, the counter, the sign and where beta2 and the scale apply
    assert simulate(schedule, beta2, second_beta2, second_scale) == pytest.approx(ratio, rel=1e-12)
    assert type(simulate(schedule, beta2, second_beta2, second_scale)) is float


def test_what_the_simulation_depends_on():
    assert simulate(SHORT, 0.999, 0.999) == simulate(SHORT, 0.999)
    # nothing after the second exit enters
    assert simulate(dataclasses.replace(SHORT, readout_delay=0, end=200), 0.999) == simulate(
        SHORT, 0.999
    )
    # the first onset enters, through the bias correction
    assert simulate(Schedule(6000, 300), 0.999) < simulate(Schedule(1500, 300), 0.999)
    ratios = [
        simulate(Schedule(1500, gap), 0.999) for gap in (300, 450, 700, 1000, 1500, 2200, 3000)
    ]
    assert all(shorter < longer for shorter, longer in zip(ratios, ratios[1:]))
    # at beta2 0.99 the excess has decayed after a gap of 3,000: both lessons write the same
    assert simulate(Schedule(1500, 3000), 0.99) == pytest.approx(1.0, abs=1e-6)


def test_the_ratio_depends_on_the_gradient_only_through_epsilon(monkeypatch):
    at_one = [simulate(Schedule(1500, gap, steps), beta2) for beta2, gap, steps in SWEEP]
    # 6.6e-3: the size of a taught row's gradient on a hit, as a previous experiment estimated it
    monkeypatch.setattr("second_moment_protection.write_ratio.GRADIENT", 6.6e-3)
    moved = [
        abs(simulate(Schedule(1500, gap, steps), beta2) / ratio - 1)
        for (beta2, gap, steps), ratio in zip(SWEEP, at_one)
    ]
    assert max(moved) < 1e-5  # the bound GRADIENT's comment states
    assert max(moved) > 1e-6  # and simulate reads GRADIENT when it is called


def by_torch(schedule, beta2, second_beta2=None, second_scale=1.0, hits=None):
    """Both lessons' summed step sizes of one float64 coordinate trained by torch's Adam with the
    simulation's gradients, and Adam's step counter at the second exit. `hits` holds, for each
    lesson, the steps whose batches give the row its gradient; by default every second batch of
    the lesson from its onset, the simulation's pattern."""
    row = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
    optimiser = adam(beta2).build([row])
    lessons = (schedule.first_lesson, schedule.second_lesson)
    written = [0.0, 0.0]
    for step in range(schedule.second_lesson.exit):
        lesson = next((i for i, each in enumerate(lessons) if step in each), None)
        gradient = 0.0
        if lesson is None:
            hit = False
        elif hits is None:
            hit = (step - lessons[lesson].onset) % 2 == 0
        else:
            hit = step in hits[lesson]
        if hit:
            gradient = GRADIENT if lesson == 0 else -second_scale * GRADIENT
        during = second_beta2 if lesson == 1 and second_beta2 is not None else beta2
        optimiser.param_groups[0]["betas"] = (0.9, during)
        row.grad = torch.full_like(row, gradient)  # zero, never None, so that the counter advances
        before = row.detach().clone()
        optimiser.step()
        if lesson is not None:
            written[lesson] += (row.detach() - before).abs().item()
    return tuple(written), optimiser.state[row]["step"].item()


@pytest.mark.parametrize(
    ("schedule", "beta2", "second_beta2", "second_scale"),
    [
        (SHORT, 0.999, None, 1.0),
        (SHORT, 0.999, 0.9, 0.1),
        (TINY, 0.999, None, 1.0),
        (Schedule(1500, 300), 0.999, None, 1.0),
        (Schedule(1500, 300), 0.999, 0.99, 1.0),
        (Schedule(1500, 300), 0.999, 0.9, 0.03),
        (Schedule(1500, 3000), 0.9999, None, 1.0),
        (Schedule(1500, 160), 0.99, None, 1.0),
    ],
)
def test_the_simulation_is_adam_as_torch_computes_it(schedule, beta2, second_beta2, second_scale):
    written, counter = by_torch(schedule, beta2, second_beta2, second_scale)
    assert counter == schedule.second_lesson.exit
    assert _written(schedule, beta2, second_beta2, second_scale) == pytest.approx(
        written, rel=1e-12
    )


# lessons of 16 batches, 20 to 36 and 40 to 56, readout 66
LONGER = dataclasses.replace(SHORT, gap=20, lesson_steps=16, end=80)


def lesson_hits(stream, lesson, vocabulary):
    """For each taught token of `vocabulary` (1 or 2), the steps of `lesson` whose batch in the
    stream holds it, read from the stream's batches."""
    hits = {int(token): [] for token in stream.task.taught[vocabulary - 1].ravel()}
    for step in range(lesson.onset, lesson.exit):
        for token in set(stream.batch(step)[0][:, :2].ravel().tolist()) & hits.keys():
            hits[token].append(step)
    return hits


def test_the_simulation_hits_a_row_where_the_stream_holds_its_token():
    stream = build_stream(LONGER, seed=0, vocabulary=VOCABULARY)
    first, second = LONGER.first_lesson, LONGER.second_lesson
    # the first lesson rewards vocabulary 1's taught tokens, the second vocabulary 2's
    rewarded = {first: lesson_hits(stream, first, 1), second: lesson_hits(stream, second, 2)}
    for lesson, hits in rewarded.items():
        for token, steps in hits.items():
            # every second batch of the lesson, from its first batch or from its second
            assert steps[0] - lesson.onset in (0, 1), token
            assert steps == list(range(steps[0], lesson.exit, 2)), token
        starts = [steps[0] - lesson.onset for steps in hits.values()]
        assert starts.count(0) == starts.count(1) == 64
    # a token of the first batch is hit at the steps where the simulation puts the gradient, so
    # Adam given the hits read from the stream writes what the simulation sums
    hits = [
        next(steps for steps in rewarded[lesson].values() if steps[0] == lesson.onset)
        for lesson in (first, second)
    ]
    assert hits == [list(range(20, 36, 2)), list(range(40, 56, 2))]
    for beta2 in (0.999, 0.99):
        written, _ = by_torch(LONGER, beta2, hits=hits)
        assert _written(LONGER, beta2) == pytest.approx(written, rel=1e-12)


@pytest.mark.parametrize(
    "arguments",
    [
        (SHORT, 1.0),
        (SHORT, -0.1),
        (SHORT, math.nan),
        (SHORT, 0.999, 1.0),
        (SHORT, 0.999, math.nan),
        (SHORT, 0.999, None, 0.0),
        (SHORT, 0.999, None, -1.0),
        (SHORT, 0.999, None, math.nan),
        (SHORT, 0.999, None, math.inf),
    ],
)
def test_simulate_refuses_values_out_of_range(arguments):
    with pytest.raises(ValueError):
        simulate(*arguments)


def test_simulate_refuses_a_schedule_that_is_not_a_schedule():
    with pytest.raises(TypeError):
        simulate((1500, 300), 0.999)


def writes(first, second):
    """A run as measured reads it."""
    return SimpleNamespace(writes=np.array([first, second], dtype=np.float64))


def test_measured_is_the_median_of_each_rows_own_ratio():
    # per-row ratios 0.25, 0.5, 1.0 and 4.0, median 0.75; the ratio of the medians is 1.0, of the
    # sums 0.967, and the median of the inverse ratios 1.5
    assert measured(writes([1.0, 2.0, 4.0, 0.5], [0.25, 1.0, 4.0, 2.0])) == 0.75


def test_a_row_the_first_lesson_did_not_move_is_left_out():
    # counted, the two last rows would give a median of NaN (0 / 0) or 1.0 (3 / 0 alone)
    assert measured(writes([1.0, 2.0, 4.0, 0.5, 0.0, 0.0], [0.25, 1.0, 4.0, 2.0, 3.0, 0.0])) == 0.75


@pytest.mark.parametrize(
    ("first", "second"),
    [
        pytest.param([1.0, 2.0], [math.nan, math.nan], id="second-lesson-not-finished"),
        pytest.param([math.nan, math.nan], [math.nan, math.nan], id="no-lesson-finished"),
        pytest.param([1.0, 2.0], [0.5, math.nan], id="one-write-missing"),
        pytest.param([0.0, 0.0], [1.0, 2.0], id="no-row-moved-in-the-first-lesson"),
    ],
)
def test_without_writes_to_compare_the_ratio_is_missing(first, second):
    assert math.isnan(measured(writes(first, second)))


@pytest.mark.parametrize("shape", [(256,), (3, 256), (1, 256)])
def test_measured_refuses_writes_that_are_not_two_lessons_of_rows(shape):
    with pytest.raises(ValueError):
        measured(SimpleNamespace(writes=np.ones(shape)))


@pytest.fixture(scope="module")
def tiny():
    """SHORT at 256 tokens, seed 0, trained to its first exit and then on to its readout, with the
    taught rows' weights after every update: weights[s] is after s updates."""
    stream = build_stream(SHORT, seed=0, vocabulary=VOCABULARY)
    taught = torch.tensor(stream.task.taught_rows)
    weights = []

    def keep(step, training):
        weights.append(training.model.token_embedding.weight.detach()[taught].clone())

    training = _start(new_model(0, VOCABULARY), stream, adam())
    at_first_exit = _advance(training, stream, SHORT.first_lesson.exit, [keep])
    run = _advance(training, stream, SHORT.readout, [keep])
    weights.append(training.model.token_embedding.weight.detach()[taught].clone())
    return SimpleNamespace(at_first_exit=at_first_exit, run=run, weights=weights)


def test_the_measured_ratio_of_a_tiny_run_is_counted_by_hand(tiny):
    weights = tiny.weights

    def written(lesson):
        moved = [
            (weights[s + 1].double() - weights[s].double()).abs().mean(dim=1)
            for s in range(lesson.onset, lesson.exit)
        ]
        return torch.stack(moved).sum(dim=0).numpy()

    by_hand = np.median(written(SHORT.second_lesson) / written(SHORT.first_lesson))
    assert (tiny.run.writes > 0).all()  # every taught row moved in both lessons: none is left out
    assert measured(tiny.run) == pytest.approx(by_hand, rel=1e-6)
    # regression guard on the reading of the run's writes: seed 0, exact on the torch build it was
    # computed with, and within what another build may change
    assert measured(tiny.run) == pytest.approx(0.7401194879620474, rel=1e-4)


def test_a_run_stopped_before_the_second_exit_has_no_measured_ratio(tiny):
    assert not np.isnan(tiny.at_first_exit.writes[0]).any()
    assert np.isnan(tiny.at_first_exit.writes[1]).all()
    assert math.isnan(measured(tiny.at_first_exit))
