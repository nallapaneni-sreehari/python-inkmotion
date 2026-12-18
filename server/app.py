"""InkMotion web API + static frontend.

Run:  python -m uvicorn server.app:app --port 8000   then open http://localhost:8000
"""
from __future__ import annotations

from pathlib import Path

import cv2
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from inkmotion import (FORMATS, STYLES, DrawConfig, StrokeSet, VideoConfig, extract_strokes, load_image,
                       render_still, render_video)

from inkmotion.tutorials import LESSONS, lesson
from inkmotion.handphoto import analyse, cut_out, decode_image

from .jobs import JobQueue
from .storage import HandStore, LocalStorage

MAX_IMAGE_MB = 20
MAX_AUDIO_MB = 50
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".aac", ".ogg"}

app = FastAPI(title="InkMotion")
store = LocalStorage()
hands = HandStore()
jobs = JobQueue()
WEB = Path(__file__).resolve().parent.parent / "web"


def _project(pid: str) -> dict:
    try:
        return store.load(pid)
    except KeyError:
        raise HTTPException(404, "Project not found")


def _bad(e: Exception) -> HTTPException:
    return HTTPException(400, str(e))


# ---------------------------------------------------------------- strokes (cached)
def get_strokes(pid: str, draw: dict | None) -> tuple[StrokeSet, DrawConfig]:
    meta = store.load(pid)
    if meta.get("tutorial"):
        return lesson(meta["tutorial"]).drawing, DrawConfig()
    cfg = DrawConfig.from_dict(draw if draw is not None else (meta.get("draw") or {}))
    cache = store.path(pid, f"strokes_{cfg.key()}.json")
    if cache.exists():  # same analysis settings -> no need to analyse the image again
        return StrokeSet.load(cache), cfg
    ss = extract_strokes(store.path(pid, meta["image"]), cfg)
    ss.save(cache)
    return ss, cfg


# ---------------------------------------------------------------- API
@app.get("/api/options")
def options():
    return {"styles": STYLES, "formats": {k: list(v) for k, v in FORMATS.items()},
            "tutorials": {key: {"name": name, "group": group} for key, (name, group, _) in LESSONS.items()},
            "draw_defaults": DrawConfig().__dict__, "video_defaults": VideoConfig().__dict__}


@app.post("/api/tutorials/{key}")
def create_tutorial(key: str):
    if key not in LESSONS:
        raise HTTPException(404, "Unknown tutorial")
    item = lesson(key)
    cfg = VideoConfig(duration=240, format="landscape", supplies=False, ink_color="#182d4c")
    image = render_still(item.drawing, VideoConfig(format="square", ink_color=cfg.ink_color))
    png = cv2.imencode(".png", image)[1].tobytes()
    meta = store.create(f"How to draw - {item.title}", png, ".png")
    pid = meta["id"]
    store.path(pid, "drawing.png").write_bytes(png)
    store.path(pid, "drawing.svg").write_text(item.drawing.to_svg())
    return store.update(pid, tutorial=key, steps=item.steps, video=cfg.__dict__,
                        size=[image.shape[1], image.shape[0]], stats=item.drawing.stats(),
                        status="processed")


@app.post("/api/projects")
async def create_project(image: UploadFile = File(...), name: str = Form("")):
    ext = Path(image.filename or "").suffix.lower()
    if ext not in IMAGE_EXT:
        raise HTTPException(400, "Please upload a PNG, JPG or WEBP image")
    data = await image.read()
    if len(data) > MAX_IMAGE_MB * 1024 * 1024:
        raise HTTPException(400, f"Image is larger than {MAX_IMAGE_MB} MB")
    meta = store.create(name.strip() or Path(image.filename).stem, data, ext)
    try:
        img = load_image(store.path(meta["id"], meta["image"]))
    except ValueError as e:
        store.delete(meta["id"])
        raise _bad(e)
    return store.update(meta["id"], size=[img.shape[1], img.shape[0]])


@app.get("/api/projects")
def list_projects():
    return store.list()


@app.get("/api/projects/{pid}")
def get_project(pid: str):
    return _project(pid)


@app.delete("/api/projects/{pid}")
def delete_project(pid: str):
    _project(pid)
    store.delete(pid)
    return {"ok": True}


@app.post("/api/projects/{pid}/process")
def process(pid: str, draw: dict = Body(default={})):
    """Analyse the image into strokes (fast, so it runs right away)."""
    if _project(pid).get("tutorial"):
        raise HTTPException(400, "Tutorials already have ordered drawing steps")
    try:
        ss, cfg = get_strokes(pid, draw)
    except ValueError as e:
        raise _bad(e)
    store.path(pid, "drawing.svg").write_text(ss.to_svg())
    still = render_still(ss, VideoConfig(format="square"))
    cv2.imwrite(str(store.path(pid, "drawing.png")), still)
    return store.update(pid, draw=cfg.__dict__, stats=ss.stats(), status="processed")


@app.get("/api/projects/{pid}/strokes")
def strokes(pid: str):
    ss, _ = get_strokes(pid, None)
    return ss.to_json()


@app.post("/api/projects/{pid}/audio")
async def upload_audio(pid: str, audio: UploadFile = File(...)):
    meta = _project(pid)
    ext = Path(audio.filename or "").suffix.lower()
    if ext not in AUDIO_EXT:
        raise HTTPException(400, "Audio must be MP3, WAV, M4A, AAC or OGG")
    data = await audio.read()
    if len(data) > MAX_AUDIO_MB * 1024 * 1024:
        raise HTTPException(400, f"Audio is larger than {MAX_AUDIO_MB} MB")
    if meta.get("audio"):
        store.path(pid, meta["audio"]).unlink(missing_ok=True)
    store.path(pid, f"audio{ext}").write_bytes(data)
    return store.update(pid, audio=f"audio{ext}", audio_name=audio.filename)


@app.delete("/api/projects/{pid}/audio")
def remove_audio(pid: str):
    meta = _project(pid)
    if meta.get("audio"):
        store.path(pid, meta["audio"]).unlink(missing_ok=True)
    return store.update(pid, audio=None, audio_name=None)


def _start(pid: str, video: dict, preview: bool):
    meta = _project(pid)
    tutorial = lesson(meta["tutorial"]) if meta.get("tutorial") else None
    try:
        settings = {**meta["video"], **video} if tutorial else video
        vcfg = VideoConfig.from_dict({**settings, "preview": preview})
        if tutorial:
            if not 180 <= vcfg.duration <= 360:
                raise ValueError("Tutorial length must be 180 to 360 seconds")
            vcfg.show_original_at_end = False
    except (ValueError, TypeError) as e:
        raise _bad(e)
    use_audio = bool(video.get("use_audio", True)) and meta.get("audio")
    hand_id = vcfg.hand_photo
    if hand_id:                         # the browser sends a hand id; the engine gets the file
        try:
            vcfg.hand_photo = str(hands.image(hand_id))
        except KeyError:
            raise HTTPException(400, "That hand photo no longer exists. Pick another drawing hand.")
    kind = "preview" if preview else "render"

    def run(job):
        ss = tutorial.drawing if tutorial else get_strokes(pid, None)[0]
        out = "preview.mp4" if preview else f"drawing_{vcfg.format}.mp4"
        img = None if tutorial else load_image(store.path(pid, meta["image"]))
        info = render_video(ss, vcfg, store.path(pid, out), original=img, lesson=tutorial,
                            audio_path=store.path(pid, meta["audio"]) if use_audio else None,
                            progress=lambda f: setattr(job, "progress", f), cancel=job.cancel)
        m = store.load(pid)
        m["outputs"][kind] = out
        m["status"] = "rendered" if not preview else m["status"]
        # Restore the last successful settings even if only a preview was made.
        m["video"] = {**vcfg.__dict__, "hand_photo": hand_id, "preview": False}
        m["last_render"] = info["size"]
        store.save(m)
        return out

    job = jobs.submit(pid, kind, run)
    return job.public()


@app.post("/api/projects/{pid}/preview")
def preview(pid: str, video: dict = Body(default={})):
    return _start(pid, video, preview=True)


@app.post("/api/projects/{pid}/render")
def render(pid: str, video: dict = Body(default={})):
    return _start(pid, video, preview=False)


# ---------------------------------------------------------------- hand photos (shared by all projects)
@app.get("/api/hands")
def list_hands():
    return hands.list()


@app.post("/api/hands")
async def upload_hands(image: UploadFile = File(...)):
    """Add hand photos. An image with several hands adds one hand per hand."""
    ext = Path(image.filename or "").suffix.lower()
    if ext not in IMAGE_EXT:
        raise HTTPException(400, "Please upload a PNG, JPG or WEBP image")
    data = await image.read()
    if len(data) > MAX_IMAGE_MB * 1024 * 1024:
        raise HTTPException(400, f"Image is larger than {MAX_IMAGE_MB} MB")
    try:
        cuts = cut_out(decode_image(data))
        found = [analyse(c) for c in cuts]
    except ValueError as e:
        raise _bad(e)
    base = Path(image.filename or "hand").stem
    made = []
    for i, (cut, info) in enumerate(zip(cuts, found)):
        ok, png = cv2.imencode(".png", cut)
        name = base if len(cuts) == 1 else f"{base} {i + 1}"
        made.append(hands.create(name, png.tobytes(), {**info, "size": [cut.shape[1], cut.shape[0]]}))
    return made


@app.get("/api/hands/{hid}/image")
def hand_image(hid: str):
    try:
        return FileResponse(hands.image(hid), headers={"Cache-Control": "no-store"})
    except KeyError:
        raise HTTPException(404, "Hand not found")


@app.post("/api/hands/{hid}/tip")
def set_hand_tip(hid: str, tip: dict = Body(...)):
    """Move the pen tip (pixels of the cut-out), when the automatic one is wrong."""
    try:
        meta = hands.load(hid)
    except KeyError:
        raise HTTPException(404, "Hand not found")
    try:
        x, y = float(tip["x"]), float(tip["y"])
    except (KeyError, TypeError, ValueError):
        raise HTTPException(400, "Send the tip as {x, y}")
    w, h = meta["size"]
    if not (0 <= x <= w and 0 <= y <= h):
        raise HTTPException(400, "The tip must be inside the picture")
    return hands.update(hid, tip=[round(x, 1), round(y, 1)])


@app.delete("/api/hands/{hid}")
def delete_hand(hid: str):
    try:
        hands.delete(hid)
    except KeyError:
        raise HTTPException(404, "Hand not found")
    return {"deleted": hid}


@app.get("/api/jobs")
def list_jobs():
    return [j.public() for j in sorted(jobs.jobs.values(), key=lambda j: -j.created)][:30]


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    try:
        return jobs.get(job_id).public()
    except KeyError:
        raise HTTPException(404, "Job not found")


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    try:
        job = jobs.get(job_id)
    except KeyError:
        raise HTTPException(404, "Job not found")
    job.cancel.set()
    return job.public()


@app.get("/api/projects/{pid}/files/{name}")
def project_file(pid: str, name: str):
    _project(pid)
    try:
        p = store.path(pid, name)
    except KeyError:
        raise HTTPException(404, "File not found")
    if not p.exists() or name == "project.json":
        raise HTTPException(404, "File not found")
    return FileResponse(p, headers={"Cache-Control": "no-store"})


@app.get("/api/projects/{pid}/export")
def export(pid: str):
    meta = _project(pid)
    out = meta["outputs"].get("render")
    if not out or not store.path(pid, out).exists():
        raise HTTPException(404, "No finished video yet. Render one first.")
    safe = "".join(c if c.isalnum() or c in "-_ " else "_" for c in meta["name"]).strip() or "drawing"
    return FileResponse(store.path(pid, out), media_type="video/mp4", filename=f"{safe}_{out}")


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
