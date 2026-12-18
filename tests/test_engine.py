import subprocess
import threading

import cv2
import numpy as np
import pytest

from inkmotion import Cancelled, DrawConfig, StrokeSet, VideoConfig, extract_strokes, render_still, render_video
from inkmotion.render import build_timeline
from inkmotion.strokes import trace_skeleton


def square_image() -> np.ndarray:
    img = np.full((400, 400, 3), 255, np.uint8)
    cv2.rectangle(img, (100, 100), (300, 300), (0, 0, 0), 4)
    return img


def test_trace_skeleton_line_is_one_stroke():
    sk = np.zeros((20, 50), bool)
    sk[10, 5:45] = True
    paths = trace_skeleton(sk)
    assert len(paths) == 1
    assert len(paths[0]) == 40


def test_square_becomes_few_long_strokes_matching_geometry():
    ss = extract_strokes(square_image(), DrawConfig(style="outline", work_size=400))
    assert 1 <= len(ss.strokes) <= 4
    pts = np.vstack([s.points for s in ss.strokes])
    # the drawing stays on the original square outline (geometry preserved)
    assert pts[:, 0].min() == pytest.approx(100, abs=6)
    assert pts[:, 0].max() == pytest.approx(300, abs=6)
    assert sum(s.length for s in ss.strokes) == pytest.approx(800, rel=0.15)


def test_extraction_is_deterministic_and_round_trips_json():
    a = extract_strokes(square_image(), DrawConfig(style="stipple", work_size=400))
    b = extract_strokes(square_image(), DrawConfig(style="stipple", work_size=400))
    assert a.to_json() == b.to_json()
    assert StrokeSet.from_json(a.to_json()).to_json() == a.to_json()


@pytest.mark.parametrize("style", ["realistic", "pencil", "oil", "paint", "ballpoint", "outline", "ink", "hatch", "stipple", "single_line"])
def test_every_style_produces_strokes(style):
    img = np.full((300, 300, 3), 255, np.uint8)
    cv2.circle(img, (150, 150), 100, (40, 40, 40), -1)
    ss = extract_strokes(img, DrawConfig(style=style, work_size=300))
    assert ss.strokes
    assert "<svg" in ss.to_svg()


def test_timeline_fits_requested_duration():
    ss = extract_strokes(square_image(), DrawConfig(work_size=400))
    for dur in (5, 30):
        segs, info = build_timeline(ss, VideoConfig(duration=dur, hold=1, preview=True))
        assert segs[-1].t_end <= dur - 1 + 0.05
        assert all(s.t_move <= s.t_start <= s.t_end for s in segs)


def test_render_writes_mp4_with_right_size_and_length(tmp_path):
    ss = extract_strokes(square_image(), DrawConfig(work_size=400))
    out = tmp_path / "v.mp4"
    render_video(ss, VideoConfig(format="shorts", duration=2, preview=True), out)
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                            "-show_entries", "stream=width,height,nb_read_frames", "-of", "csv=p=0", str(out)],
                           capture_output=True, text=True).stdout.strip()
    w, h, n = map(int, probe.split(","))
    assert (w, h) == (480, 852) and n == 60


def test_ink_appears_only_where_the_pen_has_been(tmp_path):
    """Halfway through, part of the square is drawn and part is still blank."""
    ss = extract_strokes(square_image(), DrawConfig(work_size=400))
    vcfg = VideoConfig(format="square", duration=4, hold=0.5, preview=True, paper_texture=False, show_pen=False)
    out = tmp_path / "v.mp4"
    render_video(ss, vcfg, out)
    cap = cv2.VideoCapture(str(out))
    frames = []
    ok, f = cap.read()
    while ok:
        frames.append((f < 128).sum())
        ok, f = cap.read()
    assert frames[0] == 0                      # blank paper at the start
    assert 0 < frames[len(frames) // 2] < frames[-1]   # partly drawn halfway
    assert all(b >= a - 50 for a, b in zip(frames, frames[1:]))  # ink only grows


def test_cancel_stops_render_and_removes_file(tmp_path):
    ss = extract_strokes(square_image(), DrawConfig(work_size=400))
    ev = threading.Event()
    ev.set()
    out = tmp_path / "v.mp4"
    with pytest.raises(Cancelled):
        render_video(ss, VideoConfig(duration=3, preview=True), out, cancel=ev)
    assert not out.exists()


@pytest.mark.parametrize("style", ["oil", "paint"])
def test_painting_reproduces_the_picture(style):
    """Brush strokes take their colours from the photo, so the finished painting
    should be close to it (shapes and colours kept)."""
    img = np.full((240, 240, 3), (200, 210, 220), np.uint8)
    cv2.rectangle(img, (40, 40), (140, 200), (30, 60, 200), -1)
    cv2.circle(img, (170, 90), 45, (60, 160, 40), -1)
    ss = extract_strokes(img, DrawConfig(style=style, work_size=240))
    out = render_still(ss, VideoConfig(format="square", margin=0, paper_texture=False, preview=True))
    out = cv2.resize(out, (240, 240), interpolation=cv2.INTER_AREA)
    err = np.abs(out.astype(int) - img.astype(int)).mean()
    assert err < 30, err


@pytest.mark.parametrize("tool", ["pen", "pencil", "brush"])
def test_hand_holds_the_tool_at_the_tip(tool):
    """The hand is drawn next to the tip (down-right of it), never on the far side, and never crashes off-frame."""
    from inkmotion.hand import HandRig
    W, H = 640, 360
    rig = HandRig(W, H, tool, "medium")
    frame = np.full((H, W, 3), 245, np.uint8)
    rig.draw(frame, np.array([200.0, 120.0]), 0.0, (30, 60, 200))
    changed = np.abs(frame.astype(int) - 245).sum(2) > 30
    ys, xs = np.nonzero(changed)
    assert changed[110:130, 190:215].any()                 # the tool point is at the tip
    assert not changed[:100, :].any() and not changed[:, :180].any()
    for tip in ([-500.0, -500.0], [W * 1.05, H * 1.15], [W - 1.0, H - 1.0], [0.0, 0.0]):
        rig.draw(np.full((H, W, 3), 245, np.uint8), np.array(tip), 1.0, (30, 60, 200))


def test_hand_is_deterministic():
    from inkmotion.hand import HandRig
    frames = []
    for _ in range(2):
        f = np.full((360, 640, 3), 245, np.uint8)
        HandRig(640, 360, "pen", "dark").draw(f, np.array([300.0, 150.0]), 0.3)
        frames.append(f)
    assert np.array_equal(frames[0], frames[1])


def fake_hand_photo(transparent: bool = True) -> np.ndarray:
    """A hand-like shape: palm, forearm cut straight at the right edge, a pen pointing to the left."""
    img = np.zeros((300, 400, 4), np.uint8)
    img[..., :3] = (200, 200, 200) if not transparent else (0, 0, 0)
    img[..., 3] = 0 if transparent else 255
    shape = np.zeros((300, 400), np.uint8)
    cv2.ellipse(shape, (200, 160), (70, 60), 0, 0, 360, 255, -1)        # palm
    cv2.rectangle(shape, (230, 120), (330, 200), 255, -1)               # forearm, cut at x = 330
    pen = np.array([[40, 175], [150, 160], [150, 172]], np.int32)       # pen, tip at (40, 175)
    cv2.fillPoly(shape, [pen], 255)
    cv2.line(shape, (150, 166), (250, 152), 255, 12)
    on = shape > 0
    img[on, :3] = (120, 150, 205)
    img[on, 3] = 255
    return img


def test_hand_photo_tip_and_wrist_are_found():
    from inkmotion.handphoto import analyse, cut_out
    for transparent in (True, False):
        hands = cut_out(fake_hand_photo(transparent))
        assert len(hands) == 1
        info = analyse(hands[0])
        tip = np.array(info["tip"]) - np.array(hands[0].shape[1::-1]) / 2
        assert tip[0] < -120                                            # far left: the pen tip
        assert info["fore"][0] > 0.95                                   # forearm leaves to the right
        assert 60 <= info["arm_width"] <= 100                           # the 80 px wide cut


def test_hand_photo_sheet_is_split_and_drawn():
    from inkmotion.hand import HandRig
    from inkmotion.handphoto import cut_out
    one = fake_hand_photo()
    sheet = np.concatenate([one, one], axis=1)
    hands = cut_out(sheet)
    assert len(hands) == 2
    import tempfile, pathlib
    path = pathlib.Path(tempfile.mkdtemp()) / "hand.png"
    cv2.imwrite(str(path), hands[0])
    frame = np.full((360, 640, 3), 245, np.uint8)
    HandRig(640, 360, photo=str(path)).draw(frame, np.array([200.0, 120.0]), 0.0)
    changed = np.abs(frame.astype(int) - 245).sum(2) > 30
    assert changed[110:130, 190:215].any() and not changed[:, :180].any()

