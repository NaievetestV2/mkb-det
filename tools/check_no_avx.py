"""Run the OpenCV landmark backend on the sample photos and print what it finds.

Used to show the program works on CPUs without AVX, e.g. under emulation:
    qemu-x86_64 -cpu Westmere .venv/bin/python tools/check_no_avx.py
(Westmere = SSE4.2, no AVX, like Pentium/Celeron laptops). The same command with
--backend mediapipe reproduces the "compiled with avx" crash.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from gesturectl.detector import make_detector  # noqa: E402
from gesturectl.hand_pose import classify_pose  # noqa: E402

ASSETS = ROOT / "tests" / "assets"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="opencv", choices=("opencv", "mediapipe"))
    args = ap.parse_args(argv)
    print(f"backend {args.backend}, cv2 {cv2.__version__}")
    for name in ("pointing_up", "victory", "fist", "thumb_up"):
        with make_detector("hand", ROOT / "models", args.backend) as det:
            t = time.perf_counter()
            p = det.detect(cv2.imread(str(ASSETS / f"{name}.jpg")), 0.0)
            print(f"hand {name}: {len(p) if p else 0} points, pose "
                  f"{classify_pose(p, 0.6) if p else '-'} ({time.perf_counter() - t:.2f} s)")
    with make_detector("face", ROOT / "models", args.backend) as det:
        p = det.detect(cv2.imread(str(ASSETS / "portrait.jpg")), 0.0)
        print(f"face portrait: {len(p) if p else 0} points")
    with make_detector("air", ROOT / "models", args.backend) as det:
        o = det.detect(cv2.imread(str(ASSETS / "victory.jpg")), 0.0)
        print(f"air victory: hands {sorted(o.hands)}, face {'yes' if o.face else 'no'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
