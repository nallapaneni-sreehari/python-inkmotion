"""Projects on the local disk: data/projects/<id>/project.json + files.

All file access goes through this class, so it can be swapped for S3 later.
"""
from __future__ import annotations

import json
import shutil
import time
import uuid
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "projects"
HANDS = Path(__file__).resolve().parent.parent / "data" / "hands"


class LocalStorage:
    def __init__(self, root: Path = DATA):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def dir(self, pid: str) -> Path:
        if not pid.isalnum():
            raise KeyError(pid)
        d = self.root / pid
        if not (d / "project.json").exists():
            raise KeyError(pid)
        return d

    def create(self, name: str, image_bytes: bytes, ext: str) -> dict:
        pid = uuid.uuid4().hex[:10]
        d = self.root / pid
        d.mkdir(parents=True)
        (d / f"original{ext}").write_bytes(image_bytes)
        meta = {"id": pid, "name": name, "created": time.time(), "image": f"original{ext}",
                "status": "uploaded", "stats": None, "draw": None, "video": None,
                "audio": None, "outputs": {}}
        self.save(meta)
        return meta

    def load(self, pid: str) -> dict:
        return json.loads((self.dir(pid) / "project.json").read_text())

    def save(self, meta: dict) -> None:
        (self.root / meta["id"] / "project.json").write_text(json.dumps(meta, indent=2))

    def update(self, pid: str, **changes) -> dict:
        meta = self.load(pid)
        meta.update(changes)
        self.save(meta)
        return meta

    def list(self) -> list[dict]:
        items = []
        for p in self.root.glob("*/project.json"):
            try:
                items.append(json.loads(p.read_text()))
            except (OSError, ValueError):
                continue
        return sorted(items, key=lambda m: -m["created"])

    def path(self, pid: str, name: str) -> Path:
        p = (self.dir(pid) / name).resolve()
        if p.parent != self.dir(pid).resolve():
            raise KeyError(name)
        return p

    def delete(self, pid: str) -> None:
        shutil.rmtree(self.dir(pid))


class HandStore:
    """Hand photos: data/hands/<id>/hand.png (cut-out) + hand.json (name, tip, wrist)."""

    def __init__(self, root: Path = HANDS):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def dir(self, hid: str) -> Path:
        if not hid.isalnum():
            raise KeyError(hid)
        d = self.root / hid
        if not (d / "hand.json").exists():
            raise KeyError(hid)
        return d

    def create(self, name: str, png: bytes, info: dict) -> dict:
        hid = uuid.uuid4().hex[:10]
        d = self.root / hid
        d.mkdir(parents=True)
        (d / "hand.png").write_bytes(png)
        meta = {"id": hid, "name": name, "created": time.time(), **info}
        (d / "hand.json").write_text(json.dumps(meta, indent=2))
        return meta

    def load(self, hid: str) -> dict:
        return json.loads((self.dir(hid) / "hand.json").read_text())

    def update(self, hid: str, **changes) -> dict:
        meta = {**self.load(hid), **changes}
        (self.dir(hid) / "hand.json").write_text(json.dumps(meta, indent=2))
        return meta

    def list(self) -> list[dict]:
        items = []
        for p in self.root.glob("*/hand.json"):
            try:
                items.append(json.loads(p.read_text()))
            except (OSError, ValueError):
                continue
        return sorted(items, key=lambda m: m["created"])

    def image(self, hid: str) -> Path:
        return self.dir(hid) / "hand.png"

    def delete(self, hid: str) -> None:
        shutil.rmtree(self.dir(hid))

