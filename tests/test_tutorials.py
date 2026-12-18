import numpy as np
import pytest
from fastapi import HTTPException

from inkmotion import VideoConfig
from inkmotion.lesson_video import LessonGuide
from inkmotion.render import build_timeline
from inkmotion.tutorials import LESSONS, lesson
from server import app


@pytest.mark.parametrize("key", LESSONS)
@pytest.mark.parametrize("duration,fmt", [(180, "landscape"), (360, "shorts"), (240, "square")])
def test_demonstrations_match_instructions(key, duration, fmt):
    item = lesson(key)
    cfg = VideoConfig(duration=duration, format=fmt, preview=True)
    segments, info = build_timeline(item.drawing, cfg)
    guide = LessonGuide(item, segments, duration-6, *info["size"])
    assert len(guide.steps) == len(item.steps) >= 7
    assert not guide.update(0)
    assert guide.banner.shape == (guide.height, info["size"][0], 3)
    assert all(s.pts[:, 1].min() > guide.height for s in segments)
    for i, step in enumerate(guide.steps):
        paths = [s for s, stroke in zip(segments, item.drawing.strokes) if stroke.priority == i]
        assert paths[0].t_move == pytest.approx(step.draw)
        assert paths[-1].t_end == pytest.approx(step.practice)
        assert step.end - step.practice > 3
        assert not guide.update(step.start)
        assert guide.update(step.draw + 0.1)
        assert guide.state[2] == item.steps[i]
        assert not guide.update(step.practice + 0.1)
        assert guide.state[1] == "Your turn"
    assert guide.steps[-1].end == pytest.approx(duration-6)
    assert guide.update(duration-2)
    assert guide.state[1] == "Well done!"
    assert all(s.t_start < s.t_end and np.isfinite(s.pts).all() for s in segments)


def test_tutorial_project_and_validation(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "store", app.LocalStorage(tmp_path))
    project = app.create_tutorial("turtle")
    pid = project["id"]
    assert project["video"]["duration"] == 240
    assert app.store.path(pid, "drawing.png").is_file()
    assert app.get_project(pid)["steps"] == lesson("turtle").steps
    assert app.strokes(pid)["strokes"][0]["priority"] == 0
    for duration in (179, 361):
        with pytest.raises(HTTPException) as error:
            app.preview(pid, {"duration": duration})
        assert error.value.status_code == 400
    with pytest.raises(HTTPException):
        app.process(pid, {})
    with pytest.raises(HTTPException):
        app.create_tutorial("unknown")
