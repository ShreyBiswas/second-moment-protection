"""What the figure tests share: a hand-made run saved where a figure script looks for it, the size
of a PNG, the labels of a figure that cross, and what must lie clear of the axes."""

import struct
from itertools import combinations
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg

from second_moment_protection.results import save
from tests.small import synthetic_run

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def saved_run(root: Path, needed, first_lesson_answers=None, **given):
    """Save a hand-made run under needed's script and key in root, and return it.

    tests.small.synthetic_run(needed.schedule, first_lesson_answers, seed=needed.key["seed"],
    vocabulary=needed.key["vocabulary"], optimiser=needed.optimiser, **given), saved with
    results.save(needed.script, root=root, run=run, **needed.key). steps defaults to the
    schedule's end for a run of gap_decides and to its readout for every other script."""
    if "steps" not in given and "diverged_at" not in given:
        schedule = needed.schedule
        given["steps"] = schedule.end if needed.script == "gap_decides" else schedule.readout
    run = synthetic_run(
        needed.schedule,
        first_lesson_answers,
        seed=needed.key["seed"],
        vocabulary=needed.key["vocabulary"],
        optimiser=needed.optimiser,
        **given,
    )
    save(needed.script, root=root, run=run, **needed.key)
    return run


def png_size(path) -> tuple[int, int]:
    """The width and height in pixels that a PNG file's header states, read with read_bytes."""
    head = Path(path).read_bytes()[:24]
    assert head[:8] == PNG_SIGNATURE, f"{path} is not a PNG file"
    return struct.unpack(">II", head[16:24])


def crossings(fig) -> list[str]:
    """Every crossing of a label placed in a figure, as a sentence; [] when none.

    The figure is given an Agg canvas and drawn without rendering. The labels are every visible
    text of every axes' `texts` (annotations included) and every text of fig.texts. A crossing:
    two labels whose boxes overlap; a label whose box lies partly inside and partly outside the
    box of its axes; a label whose box passes the figure's edge."""
    FigureCanvasAgg(fig)
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    edge = fig.bbox
    labels = [
        (text, axes)
        for axes in fig.axes
        for text in axes.texts
        if text.get_visible() and text.get_text()
    ] + [(text, None) for text in fig.texts if text.get_visible() and text.get_text()]
    boxes = [(text.get_text(), text.get_window_extent(renderer), axes) for text, axes in labels]
    found = []
    for (one, first, _), (other, second, _) in combinations(boxes, 2):
        if first.overlaps(second):
            found.append(f"{one!r} overlaps {other!r}")
    for text, box, axes in boxes:
        if axes is not None:
            frame = axes.bbox
            inside = frame.contains(box.x0, box.y0) and frame.contains(box.x1, box.y1)
            outside = not frame.overlaps(box)
            if not (inside or outside):
                found.append(f"{text!r} crosses the edge of its axes")
        if not (edge.contains(box.x0, box.y0) and edge.contains(box.x1, box.y1)):
            found.append(f"{text!r} passes the edge of the figure")
    return found


def assert_clear_of_the_axes(fig) -> None:
    """Each legend and each axis label of the figure lies inside the figure; the line that says
    what was drawn, and each legend, cross no axes with its tick labels, axis labels and title;
    and the line crosses no legend. AssertionError otherwise."""
    renderer = FigureCanvasAgg(fig).get_renderer()
    fig.draw_without_rendering()
    (written,) = [text for text in fig.texts if "tokens per vocabulary" in text.get_text()]
    legends = [legend.get_window_extent(renderer) for legend in fig.legends]
    edge = fig.bbox
    for box in legends:
        inside = edge.contains(box.x0, box.y0) and edge.contains(box.x1, box.y1)
        assert inside, f"a legend passes the edge of the figure: {box.bounds} in {edge.bounds}"
    for axes in fig.axes:
        for label in (axes.xaxis.label, axes.yaxis.label):
            if label.get_visible() and label.get_text():
                box = label.get_window_extent(renderer)
                inside = edge.contains(box.x0, box.y0) and edge.contains(box.x1, box.y1)
                assert inside, f"{label.get_text()!r} passes the edge of the figure"
    for box in [written.get_window_extent(renderer), *legends]:
        assert not any(box.overlaps(axes.get_tightbbox(renderer)) for axes in fig.axes)
    assert not any(written.get_window_extent(renderer).overlaps(legend) for legend in legends)
