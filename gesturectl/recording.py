"""Record and replay landmark streams (air / game / gamepad modes).

    python main.py game --record session.jsonl      # play normally; landmarks are saved
    python tools/replay.py session.jsonl --mode game # run the controllers on them again

Only landmark coordinates are saved (no camera images): one JSON object per
frame with the time, image size, face points, hand points and 3D hand points.
This is how real-use problems can be reproduced and tuned without a camera.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from .detector import AirObservation


def _r(pts, nd):
    return [[round(v, nd) for v in p] for p in pts]


class Recorder:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.f = self.path.open("w", encoding="utf-8")

    def write(self, t: float, size: tuple[int, int], obs: AirObservation | None) -> None:
        obs = obs or AirObservation()
        rec = {"t": round(t, 4), "size": list(size),
               "face": _r(obs.face, 1) if obs.face else None,
               "hands": {k: _r(v, 1) for k, v in obs.hands.items()},
               "world": {k: _r(v, 4) for k, v in obs.world.items()}}
        if obs.faces or obs.hands_all:     # multi-person fields (gamepad --players > 1)
            rec["faces"] = [_r(f, 1) if f else None for f in obs.faces]
            rec["hands_all"] = [_r(h, 1) if h else None for h in obs.hands_all]
            rec["world_all"] = [_r(w, 4) if w else None for w in obs.world_all]
        self.f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    def close(self) -> None:
        if not self.f.closed:
            self.f.close()


def read(path: str | Path) -> Iterator[tuple[float, tuple[int, int], AirObservation]]:
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            to_pts = lambda pts: [tuple(p) for p in pts] if pts else None     # noqa: E731
            obs = AirObservation(
                face=to_pts(d["face"]),
                hands={k: to_pts(v) for k, v in d.get("hands", {}).items()},
                world={k: to_pts(v) for k, v in d.get("world", {}).items()})
            obs.faces = [to_pts(f) for f in d.get("faces", [])]
            obs.hands_all = [to_pts(h) for h in d.get("hands_all", [])]
            obs.world_all = [to_pts(w) for w in d.get("world_all", [])]
            yield d["t"], tuple(d["size"]), obs
