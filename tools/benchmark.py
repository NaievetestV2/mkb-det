"""Measure detection + gesture logic time per frame. Prints real measurements only.

    python tools/benchmark.py hand --images DIR_OR_FILES...   # still images (repeated)
    python tools/benchmark.py face --video clip.mp4
    python tools/benchmark.py hand --camera 0 --seconds 20     # live webcam, also reports FPS
    python tools/benchmark.py air --images tests/assets          # two hands + face + air logic

Use the webcam form on the target computer to fill in the FPS column of report table 15.
"""
from __future__ import annotations

import argparse
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from gesturectl.config import Config  # noqa: E402
from gesturectl.detector import make_detector  # noqa: E402
from gesturectl.pipeline import make_controller  # noqa: E402


def frames_from(args):
    if args.images:
        paths = []
        for p in map(Path, args.images):
            paths += sorted(p.glob("*.jpg")) + sorted(p.glob("*.png")) if p.is_dir() else [p]
        imgs = [(str(p), cv2.imread(str(p))) for p in paths]
        imgs = [(n, i) for n, i in imgs if i is not None]
        if not imgs:
            sys.exit("no readable images")
        for _ in range(args.repeat):
            yield from imgs
        return
    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        sys.exit("cannot open video source")
    end = time.monotonic() + args.seconds
    try:
        while time.monotonic() < end:
            ok, frame = cap.read()
            if not ok:
                break
            yield ("frame", frame)
    finally:
        cap.release()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("hand", "face", "air", "game", "gamepad"))
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", nargs="+")
    src.add_argument("--video")
    src.add_argument("--camera", type=int)
    ap.add_argument("--repeat", type=int, default=20, help="passes over the images")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--backend", default="auto", choices=("auto", "mediapipe", "opencv"))
    args = ap.parse_args(argv)

    cfg = Config()
    control = make_controller(args.mode, cfg)
    times, found = [], 0
    t_start = time.perf_counter()
    with make_detector(args.mode, args.models, args.backend) as det:
        for i, (_, frame) in enumerate(frames_from(args)):
            t0 = time.perf_counter()
            pts = det.detect(frame, t0)
            control.update(pts, (frame.shape[1], frame.shape[0]), t0)
            dt = time.perf_counter() - t0
            if i >= args.warmup:
                times.append(dt * 1000)
                found += (bool(pts.face or pts.hands) if args.mode in ("air", "game", "gamepad")
                          else pts is not None)
    wall = time.perf_counter() - t_start
    if not times:
        sys.exit("not enough frames")
    times.sort()
    print(f"machine: {platform.platform()} | {platform.processor() or platform.machine()} | "
          f"python {platform.python_version()}")
    print(f"backend: {type(det).__name__}")
    print(f"mode {args.mode}: {len(times)} frames measured (after {args.warmup} warm-up), "
          f"landmarks found in {found}")
    print(f"per frame ms: mean {statistics.mean(times):.1f}  median {statistics.median(times):.1f}  "
          f"p95 {times[int(0.95 * (len(times) - 1))]:.1f}  max {times[-1]:.1f}")
    print(f"processing-only rate: {1000 / statistics.mean(times):.1f} frames/s")
    if args.camera is not None or args.video:
        print(f"end-to-end rate incl. capture: {(len(times) + args.warmup) / wall:.1f} frames/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
