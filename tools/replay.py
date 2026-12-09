"""Run a controller on a recorded landmark stream and print what it would do.

    python tools/replay.py session.jsonl --mode game
    python tools/replay.py session.jsonl --mode air --status   # also print status lines

Nothing is sent to the real mouse/keyboard/gamepad.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gesturectl.commands import LookVelocity, MoveBy, PadUpdate  # noqa: E402
from gesturectl.config import Config  # noqa: E402
from gesturectl.pipeline import make_controller  # noqa: E402
from gesturectl.recording import read  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("file", type=Path)
    ap.add_argument("--mode", choices=("air", "game", "gamepad"), required=True)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--status", action="store_true", help="print the status lines every second")
    a = ap.parse_args()
    cfg = Config.load(a.config) if a.config else Config()
    control = make_controller(a.mode, cfg)
    frames, faces, hands = 0, 0, Counter()
    kinds: Counter = Counter()
    last_status = -1.0
    for t, size, obs in read(a.file):
        frames += 1
        faces += obs.face is not None
        hands.update(obs.hands)
        for c in control.update(obs, size, t):
            if isinstance(c, (MoveBy, LookVelocity, PadUpdate)):
                kinds[type(c).__name__] += 1
                continue
            kinds[type(c).__name__] += 1
            print(f"{t:8.2f}  {c}")
        if a.status and t - last_status >= 1.0:
            last_status = t
            print(f"{t:8.2f}  | " + " | ".join(control.status()))
    print(f"\n{frames} frames: face in {faces}, left hand in {hands['left']}, "
          f"right hand in {hands['right']}")
    print("commands: " + ", ".join(f"{k} {v}" for k, v in kinds.most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
