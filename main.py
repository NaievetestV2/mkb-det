"""ระบบควบคุมคอมพิวเตอร์ด้วยท่าทางใบหน้าและมือ - command line entry point.

    python main.py hand            # hand mode
    python main.py face            # face mode
    python main.py hand --dry-run  # print commands instead of moving the mouse
    python main.py --help

Exit codes: 0 ok, 1 runtime error, 2 model/config problem, 3 camera problem.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from gesturectl import __version__
from gesturectl import platform_support as plat
from gesturectl.config import Config

ROOT = Path(__file__).resolve().parent


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Control the computer with hand or face gestures.")
    p.add_argument("mode", nargs="?", default="hand", choices=("hand", "face"))
    p.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--config", type=Path, help="JSON file with threshold overrides")
    p.add_argument("--write-config", type=Path, metavar="FILE",
                   help="write the default config to FILE and exit")
    p.add_argument("--models", type=Path, default=ROOT / "models", help="folder with .task models")
    p.add_argument("--dry-run", action="store_true",
                   help="do not control the real mouse/keyboard; print the commands instead")
    p.add_argument("--no-preview", action="store_true", help="hide the camera image")
    p.add_argument("--log-features", type=Path, metavar="CSV",
                   help="write per-frame gesture measurements (numbers only, no images) to CSV")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.write_config:
        Config().save(args.write_config)
        print(f"wrote {args.write_config}")
        return 0
    try:
        cfg = Config.load(args.config) if args.config else Config()
    except (OSError, ValueError) as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    for note in plat.environment_warnings():
        print(f"warning: {note}", file=sys.stderr)
    plat.enable_dpi_awareness()          # before any Tk window (Windows only)

    from gesturectl.camera import Camera, CameraError
    from gesturectl.detector import LandmarkDetector, ModelMissingError
    from gesturectl.output import PynputBackend, RecordingBackend

    try:
        detector = LandmarkDetector(args.mode, args.models)
    except ModelMissingError as exc:
        print(exc, file=sys.stderr)
        return 2
    try:
        camera = Camera(args.camera, args.width, args.height)
    except CameraError as exc:
        detector.close()
        print(exc, file=sys.stderr)
        return 3

    log_file = None
    try:
        backend = RecordingBackend(echo=print) if args.dry_run else PynputBackend()
        from gesturectl.app import App
        log_file = (open(args.log_features, "w", newline="", encoding="utf-8")
                    if args.log_features else None)
        app = App(args.mode, cfg, backend, camera, detector, preview=not args.no_preview,
                  feature_log=log_file)
    except Exception:
        camera.release()
        detector.close()
        if log_file:
            log_file.close()
        raise
    try:
        return app.run()
    finally:
        if log_file:
            log_file.close()
            print(f"feature log written to {args.log_features}")


if __name__ == "__main__":
    sys.exit(main())
