import json
import subprocess
import wave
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
    from inkmotion.render import _tool_for
    segs, _ = build_timeline(ss, VideoConfig(preview=True))
    tools = {_tool_for(s) for s in segs}
    if style in ("realistic", "pencil"):
        assert tools == {"pencil"}
    elif style == "oil":
        assert tools == {"brush"}
    elif style == "paint":
        assert "brush" in tools and tools <= {"brush", "pen"}
    else:
        assert tools == {"pen"}


def test_brush_paint_is_local_to_each_render():
    from inkmotion.hand import HandRig
    from inkmotion.handphoto import GRIPS
    a, b = [HandRig(852, 480, photo=str(GRIPS["brush"])) for _ in range(2)]
    original = b.sp.rgb.copy()
    a.draw(np.full((480, 852, 3), 255, np.uint8), [150, 175], paint=(5, 20, 240))
    assert np.any(a.sp.rgb != original)
    np.testing.assert_array_equal(b.sp.rgb, original)


def test_timeline_fits_requested_duration():
    ss = extract_strokes(square_image(), DrawConfig(work_size=400))
    for dur in (5, 30):
        segs, info = build_timeline(ss, VideoConfig(duration=dur, hold=1, preview=True))
        assert segs[-1].t_end <= dur - 1 + 0.05
        assert all(s.t_move <= s.t_start <= s.t_end for s in segs)


@pytest.mark.parametrize("medium", ["oil", "paint"])
@pytest.mark.parametrize("duration", [10, 35, 60])
def test_midpoint_painting_preserves_order_and_finish(medium, duration):
    from inkmotion.strokes import Stroke
    paths = [np.array([[10, i], [90, i]], np.float32) for i in range(60)]
    strokes = [Stroke(i, "paint", 1, path, priority=10 + i // 20) for i, path in enumerate(paths)]
    if medium == "paint":
        strokes.append(Stroke(60, "outline", 1, paths[0], priority=30, brush="pen"))
    ss = StrokeSet(100, 100, strokes, medium=medium)
    segs, _ = build_timeline(ss, VideoConfig(duration=duration, preview=True))
    midpoint = next(i for i, s in enumerate(segs) if s.t_end >= duration / 2)
    assert segs[midpoint].t_end == pytest.approx(duration / 2)
    assert 0.5 < strokes[midpoint].points[0, 1] / 59 < 0.65
    assert segs[-1].t_end == pytest.approx(duration - 2, abs=0.11)
    assert all(a.t_end <= b.t_move <= b.t_start <= b.t_end for a, b in zip(segs, segs[1:]))
    assert all(a.pts[0, 1] < b.pts[0, 1] for a, b in zip(segs[:59], segs[1:60]))


def test_fabric_sleeve_keeps_folds_and_takes_tint():
    from inkmotion.hand import sleeve_strip
    blue, shadow, seam, _ = sleeve_strip(240, (85, 58, 43), 45)
    red, *_ = sleeve_strip(240, (35, 35, 140), 45)
    assert np.array_equal(blue[..., 3], red[..., 3])
    centre = blue.shape[1] // 2
    fabric = blue[int(seam) + 20:400, centre]
    assert fabric[:, 3].min() > 0.95
    assert fabric[:, 0].std() > 5
    assert red[100, centre, 2] > blue[100, centre, 2]
    assert shadow.shape == blue.shape[:2]


def test_pause_before_travel_keeps_tip_at_previous_endpoint():
    from inkmotion.render import _pen_position
    ss = extract_strokes(square_image(), DrawConfig(work_size=400))
    segs, _ = build_timeline(ss, VideoConfig(preview=True))
    pauses = 0
    for k in range(1, len(segs)):
        a, b = segs[k - 1], segs[k]
        if b.t_move <= a.t_end:
            continue
        t = (a.t_end + b.t_move) / 2
        tip, lift, index = _pen_position(segs, k, t, None, None, segs[-1].t_end)
        assert index == k - 1 and 0 <= lift <= 1
        np.testing.assert_allclose(tip, a.pts[-1])
        pauses += 1
    assert pauses


@pytest.mark.parametrize("tool", ["pencil", "pen", "brush"])
def test_grip_has_visible_tip_and_connected_wrist(tool):
    from inkmotion.handphoto import GRIPS
    from inkmotion.hand import HandRig
    rig = HandRig(852, 480, photo=str(GRIPS[tool]))
    for x, y in [(150, 175), (500, 280), (340, 200)]:
        frame = np.full((480, 852, 3), 255, np.uint8)
        rig.draw(frame, [x, y])
        solid = (frame.mean(2) < 160).astype(np.uint8)
        assert solid[y-3:y+4, x:x+6].any()
        _, labels = cv2.connectedComponents(solid)
        # The thumb and sleeve must belong to the same silhouette.
        thumb = labels[y, x+65]
        assert thumb and (np.any(labels[-1] == thumb) or np.any(labels[:, -1] == thumb))


def test_render_writes_mp4_with_right_size_and_length(tmp_path):
    ss = extract_strokes(square_image(), DrawConfig(work_size=400))
    out = tmp_path / "v.mp4"
    render_video(ss, VideoConfig(format="shorts", duration=2, preview=True), out)
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                            "-show_entries", "stream=width,height,nb_read_frames", "-of", "csv=p=0", str(out)],
                           capture_output=True, text=True).stdout.strip()
    w, h, n = map(int, probe.split(","))
    assert (w, h) == (480, 852) and n == 60


@pytest.mark.parametrize("audio_seconds,preview", [(0.25, True), (3, True), (0.5, False)])
def test_music_ends_at_last_video_frame(tmp_path, audio_seconds, preview):
    audio = tmp_path / "music.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setparams((1, 2, 44100, 0, "NONE", ""))
        wav.writeframes(bytes(int(audio_seconds * 44100) * 2))
    out = tmp_path / "with-music.mp4"
    ss = extract_strokes(square_image(), DrawConfig(style="outline", work_size=400))
    cfg = VideoConfig(duration=2, hold=0.5, fps=60, preview=preview, show_pen=False)
    render_video(ss, cfg, out, audio_path=audio)
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "stream=codec_type,duration,nb_frames:format=duration", "-of", "json", str(out)
    ]))
    streams = {s["codec_type"]: s for s in probe["streams"]}
    assert int(streams["video"]["nb_frames"]) == 120
    for track in (streams["video"], streams["audio"], probe["format"]):
        assert float(track["duration"]) == pytest.approx(2, abs=1 / cfg.fps)


def test_ink_appears_only_where_the_pen_has_been(tmp_path):
    """Halfway through, part of the square is drawn and part is still blank."""
    ss = extract_strokes(square_image(), DrawConfig(work_size=400))
    vcfg = VideoConfig(format="square", duration=4, hold=0.5, preview=True, supplies=False, paper_texture=False, show_pen=False)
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


def test_saved_side_edge_is_repaired_without_moving_tip():
    from inkmotion.handphoto import _check_wrist
    bad = dict(tip=[40, 175], hem=[320, 190], fore=[0, 1], arm_width=25)
    info = _check_wrist(fake_hand_photo(), bad)
    assert info["tip"] == bad["tip"]
    assert info["fore"][0] > 0.95
    assert 70 < info["arm_width"] < 100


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



@pytest.mark.parametrize("style", ["classic", "rose", "umber"])
@pytest.mark.parametrize("tool", ["pencil", "pen", "brush"])
def test_all_outfits_align_with_each_tool(style, tool):
    from inkmotion.hand import HandRig
    from inkmotion.handphoto import HAND_GRIPS
    from inkmotion.config import SHIRTS
    path = HAND_GRIPS[style][tool]
    outfits = []
    for shirt in SHIRTS:
        rig = HandRig(852, 480, tool, photo=str(path), shirt=shirt)
        frame = np.full((480, 852, 3), 255, np.uint8)
        rig.draw(frame, [120, 160], paint=(25, 55, 170))
        assert (rig.sp.paint is not None) == (tool == "brush")
        assert frame[157:164, 120:126].min() < 175
        # A continuous silhouette from grip to cuff and off the page.
        _, labels = cv2.connectedComponents((frame.min(2) < 238).astype(np.uint8))
        thumb = labels[160, 185]
        assert thumb and (np.any(labels[-1] == thumb) or np.any(labels[:, -1] == thumb))
        outfits.append(frame)
    for i, a in enumerate(outfits):
        for b in outfits[:i]:
            assert np.array_equal(a[:, :265], b[:, :265])
            assert np.count_nonzero(a != b) > 5000


def test_video_options_validate_and_restore_outfits():
    assert VideoConfig.from_dict({}).hand_style == "classic"
    assert VideoConfig.from_dict({"hand_style": "rose", "shirt": "plaid"}).shirt == "plaid"
    for option in ["hand_style", "shirt"]:
        with pytest.raises(ValueError):
            VideoConfig.from_dict({option: "missing"})


@pytest.mark.parametrize("medium", ["pencil", "oil", "paint"])
def test_head_before_shoulders_even_when_bottom_outline_is_longest(medium):
    from inkmotion.order import order_strokes
    from inkmotion.strokes import Stroke
    strokes = []
    for y in (950, 500, 40):
        for layer in (0, 1, 2):
            kind = "paint" if medium != "pencil" else ("shade" if layer else "outline")
            points = np.array([[200, y], [600 if y == 950 else 250, y + 5]], np.float32)
            strokes.append(Stroke(len(strokes), kind, 1, points, priority=layer, px=12 - layer))
    ordered = order_strokes(strokes)
    assert [s.id for s in ordered] == [6, 7, 8, 3, 4, 5, 0, 1, 2]
    segs, _ = build_timeline(StrokeSet(800, 1000, ordered, medium=medium), VideoConfig())
    assert all(a.t_end <= b.t_move <= b.t_start <= b.t_end for a, b in zip(segs, segs[1:]))


def test_long_contour_sections_preserve_path_and_pressure():
    from inkmotion.order import _short_sections
    from inkmotion.strokes import Stroke
    points = np.column_stack([np.arange(100), np.arange(100)]).astype(np.float32)
    stroke = Stroke(0, "outline", 1, points, widths=np.linspace(0.2, 1.0, 100))
    parts = _short_sections([stroke], 15)
    assert len(parts) > 1
    assert sum(s.length for s in parts) == pytest.approx(stroke.length)
    for a, b in zip(parts, parts[1:]):
        np.testing.assert_array_equal(a.points[-1], b.points[0])
        assert a.widths[-1] == b.widths[0]


def test_foreground_order_and_protection_survive_cache():
    from inkmotion.render import make_surface, draw_ink
    img = np.full((240, 320, 3), (178, 203, 222), np.uint8)
    cv2.rectangle(img, (90, 30), (230, 210), (30, 40, 150), -1)
    original = extract_strokes(img, DrawConfig(style="oil", work_size=320))
    ss = StrokeSet.from_json(original.to_json())
    split = ss.subject_count
    assert 0 < split < len(ss.strokes)
    assert ss.silhouette[120, 160] and not ss.silhouette[5, 5]
    np.testing.assert_array_equal(ss.silhouette, original.silhouette)
    for phase, direction in [(ss.strokes[:split], 1), (ss.strokes[split:], -1)]:
        ys = [s.points[:, 1].mean() for s in phase]
        n = max(1, len(phase) // 8)
        assert direction * (np.mean(ys[-n:]) - np.mean(ys[:n])) > 50
    cfg = VideoConfig(duration=30, preview=True)
    segs, _ = build_timeline(ss, cfg)
    surface = make_surface(ss, cfg)
    initial = surface.canvas.copy()
    for i, seg in enumerate(segs):
        if i == split:
            subject = surface.canvas.copy()
            np.testing.assert_array_equal(subject[~surface.silhouette], initial[~surface.silhouette])
        surface.begin(i, seg)
        draw_ink(surface, i, seg, 0, seg.cum[-1])
        surface.end(i)
    np.testing.assert_array_equal(surface.canvas[surface.silhouette], subject[surface.silhouette])
    assert np.any(surface.canvas[~surface.silhouette] != initial[~surface.silhouette])


def test_ambiguous_scenes_keep_full_canvas_order():
    from inkmotion.order import foreground_mask
    gradient = np.tile(np.linspace(0, 255, 240, dtype=np.uint8)[None, :, None], (160, 1, 3))
    horizon = np.full_like(gradient, (220, 175, 95))
    horizon[80:] = (50, 125, 34)
    texture = np.random.default_rng(3).integers(256, size=gradient.shape, dtype=np.uint8)
    for image in [gradient, horizon, texture, np.full_like(gradient, 255)]:
        assert foreground_mask(image) is None
    ss = extract_strokes(horizon, DrawConfig(style="oil", work_size=240))
    assert not ss.subject_count and ss.silhouette is None
    assert ss.strokes[0].points[:, 1].mean() < ss.strokes[-1].points[:, 1].mean()
    still = render_still(ss, VideoConfig(format="square", preview=True))
    assert still[150, 240, 0] > 140 and still[330, 240, 0] < 120


def test_crossing_line_keeps_both_halves():
    from inkmotion.order import split_strokes
    from inkmotion.strokes import Stroke
    mask = np.zeros((10, 10), bool)
    mask[:, 3:7] = True
    path = np.column_stack([np.arange(10), np.full(10, 5)]).astype(np.float32)
    stroke = Stroke(0, "outline", 1, path, widths=np.linspace(0.2, 1, 10))
    fg, bg = split_strokes([stroke], mask)
    assert len(fg) == 1 and len(bg) == 2
    assert sum(s.length for s in fg + bg) == pytest.approx(stroke.length)
    assert bg[0].widths[-1] == fg[0].widths[0]
    assert bg[1].widths[0] == fg[0].widths[-1]


def test_editable_signature_fits_corner():
    from inkmotion.finishing import signature_paths
    assert VideoConfig().signature == "InkScape Art Studio"
    assert not signature_paths("  ", 480, 852, 0.06)
    with pytest.raises(ValueError, match="Signature"):
        VideoConfig.from_dict({"signature": "a" * 61})
    for text in ("A.", "Studio 42", "W" * 60):
        for w, h in ((480, 852), (852, 480), (1080, 1080)):
            points = np.vstack(signature_paths(text, w, h, 0.06))
            assert np.all(points.min(0) > (w * 0.5, h * 0.94))
            assert np.all(points.max(0) < (w, h))


@pytest.mark.parametrize("offset", [(100, 30), (30, 100)])
def test_supplies_match_medium_and_leave_art_clear(offset):
    from inkmotion.finishing import decorate
    frames = {}
    x, y = offset
    for medium in ("pen", "ballpoint", "pencil", "oil", "paint"):
        frame = np.full((480, 480, 3), 255, np.uint8)
        decorate(frame, medium, offset)
        assert frame.min() < 128
        assert frame[y:-y, x:-x].min() == 255
        frames[medium] = frame
    assert np.array_equal(frames["oil"], frames["paint"])
    assert not np.array_equal(frames["oil"], frames["pencil"])


def test_signature_after_art_survives_photo_fade(tmp_path):
    image = square_image()
    ss = extract_strokes(image, DrawConfig(work_size=400))
    cfg = VideoConfig(format="landscape", duration=5, hold=1.5, preview=True,
                      show_pen=False, paper_texture=False, supplies=False,
                      signature="Mia", show_original_at_end=True)
    out = tmp_path / "signed.mp4"
    info = render_video(ss, cfg, out, original=image)
    assert info["draw_end"] < info["signature_end"] <= cfg.duration - cfg.hold
    cap = cv2.VideoCapture(str(out))
    counts = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        counts.append(np.count_nonzero(frame[-30:, -160:, 0] < 180))
    cap.release()
    assert len(counts) == cfg.fps * cfg.duration
    assert max(counts[:int(info["draw_end"] * cfg.fps)]) == 0
    assert counts[-1] > 50
    assert any(0 < count < counts[-1] / 2 for count in counts)
