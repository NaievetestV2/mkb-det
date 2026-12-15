"""ระบบควบคุมคอมพิวเตอร์ด้วยท่าทางใบหน้าและมือ - command line entry point.

    python main.py hand            # hand mode
    python main.py face            # face mode
    python main.py air             # air mode: face = mouse, write letters in the air, poses = keys
    python main.py air --teach กขค # draw these characters once each to teach your handwriting
    python main.py game            # Minecraft-like games: face = look, left hand = walk, right = act
    python main.py gamepad         # backup: virtual Xbox 360 pad (needs: pip install vgamepad)
    python main.py hand --dry-run  # print commands instead of moving the mouse
    python main.py --gui           # settings window (mode + every option); also the
                                   # no-argument start of a windowed .exe/.AppImage build
    python main.py --help

Exit codes: 0 ok, 1 runtime error, 2 model/config/gamepad problem, 3 camera problem.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from gesturectl import __version__
from gesturectl import platform_support as plat
from gesturectl.config import Config

ROOT = plat.resource_dir()   # repo root from source; the bundle dir (_MEIPASS) when frozen


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Control the computer with hand or face gestures.")
    # mode stays None when omitted: main() turns that into the settings
    # window (no-tty / frozen / --gui) or the historic "hand" default (tty).
    p.add_argument("mode", nargs="?", default=None,
                   choices=("hand", "face", "air", "game", "gamepad"))
    p.add_argument("--gui", action="store_true",
                   help="open the settings window (mode + every option in one place) "
                        "instead of launching directly")
    p.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    p.add_argument("--width", type=int, help="camera width (default 640; 1280 in air/game/gamepad)")
    p.add_argument("--height", type=int, help="camera height (default 480; 720 in air/game/gamepad)")
    p.add_argument("--config", type=Path, help="JSON file with threshold overrides")
    p.add_argument("--write-config", type=Path, metavar="FILE",
                   help="write the default config to FILE and exit")
    p.add_argument("--models", type=Path, default=ROOT / "models", help="folder with .task models")
    p.add_argument("--backend", choices=("auto", "mediapipe", "opencv"), default="auto",
                   help="landmark engine: auto = mediapipe, or opencv when the CPU has no AVX")
    p.add_argument("--dry-run", action="store_true",
                   help="do not control the real mouse/keyboard; print the commands instead")
    p.add_argument("--no-preview", action="store_true", help="hide the camera image")
    air = p.add_argument_group("air mode")
    air.add_argument("--lang", choices=("en", "th", "num"), help="language written at start")
    air.add_argument("--writing-hand", choices=("right", "left"), help="hand that writes")
    air.add_argument("--teach", metavar="CHARS", default="",
                     help="learn your handwriting: write each of CHARS once, in order")
    p.add_argument("--record", type=Path, metavar="FILE",
                   help="air/game/gamepad: save the landmarks (no images) to FILE for replay")
    p.add_argument("--remote-detect", metavar="HOST:PORT",
                   help="run detection on another PC (tools/remote_detect_server.py there); "
                        "camera and all output stay here air/game/gamepad modes")
    p.add_argument("--remote-token", default="",
                   help="shared secret for --remote-detect (default: MKB_DETECT_TOKEN env)")
    pad = p.add_argument_group("gamepad mode")
    pad.add_argument("--players", type=int, choices=(1, 2, 3, 4), default=1,
                     help="how many people get their own pad (default 1)")
    pad.add_argument("--bluetooth", action="store_true",
                     help="advertise HID gamepad(s) over Bluetooth for phones/tablets "
                          "instead of vgamepad on this PC (Linux + BlueZ, experimental)")
    air.add_argument("--teach-set", choices=("en", "th", "num"),
                     help="learn your handwriting for a whole set: write every character once")
    air.add_argument("--user-templates", type=Path, default=ROOT / "user_templates.json",
                     metavar="FILE", help="your taught characters (default: %(default)s)")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def parse_args(argv=None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def _stdin_isatty() -> bool:
    try:
        return bool(sys.stdin and sys.stdin.isatty())
    except Exception:                           # a windowed exe may have no stdin at all
        return False


def _launcher_seeds(args) -> dict:
    """argparse values worth pre-filling in the settings window."""
    seeds = {}
    for dest in ("camera", "width", "height", "backend", "dry_run", "no_preview",
                 "lang", "writing_hand", "teach", "teach_set", "record",
                 "remote_detect", "remote_token", "players", "bluetooth"):
        value = getattr(args, dest)
        if value is not None:
            seeds[dest] = value
    return seeds


def main(argv=None, _cfg: Config | None = None) -> int:
    args = parse_args(argv)
    if args.write_config:
        Config().save(args.write_config)
        print(f"wrote {args.write_config}")
        return 0
    # No mode given: a windowed/frozen build (no console, no tty) and an
    # explicit --gui open the settings window; an interactive terminal keeps
    # the historic behaviour (mode defaults to "hand").
    if args.gui or (args.mode is None
                    and (getattr(sys, "frozen", False) or not _stdin_isatty())):
        plat.enable_dpi_awareness()             # before any Tk window (Windows only)
        from gesturectl.launcher import run_launcher
        return run_launcher(mode=args.mode or "hand", config_path=args.config,
                            flag_values=_launcher_seeds(args),
                            starter=lambda a, cfg: main(a, _cfg=cfg))
    if args.mode is None:
        args.mode = "hand"
    try:
        # _cfg comes from the settings window, which already validated it and
        # holds values the user may not have saved to the config file yet.
        cfg = _cfg if _cfg is not None else (
            Config.load(args.config) if args.config else Config())
        if args.lang:
            cfg.charset = args.lang
        if args.writing_hand:
            cfg.writing_hand = args.writing_hand
        args.teach = "".join(args.teach.split())        # "ก ข ค" works too
        if args.teach_set:
            from gesturectl.charsets import CHARSETS
            args.teach += CHARSETS[args.teach_set]
            cfg.charset = args.teach_set
        two_hands = args.mode in ("air", "game", "gamepad")
        # hands are small at 1-2 m: a bigger image helps (use --width 640 --height 480 on slow PCs)
        args.width = args.width or (1280 if two_hands else 640)
        args.height = args.height or (720 if two_hands else 480)
        if args.record and not two_hands:
            raise ValueError("--record works in air, game and gamepad modes")
        if args.teach and args.mode != "air":
            raise ValueError("--teach only works in air mode")
    except (OSError, ValueError) as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    for note in plat.environment_warnings():
        print(f"warning: {note}", file=sys.stderr)
    plat.enable_dpi_awareness()          # before any Tk window (Windows only)

    from gesturectl.camera import Camera, CameraError
    from gesturectl.detector import ModelMissingError, choose_backend, make_detector
    from gesturectl.output import PynputBackend, RecordingBackend

    control = None
    if args.mode == "air":
        from gesturectl.pipeline import make_controller
        from gesturectl.recognizer import append_template
        try:
            control = make_controller(
                "air", cfg, user_templates=args.user_templates, teach=args.teach,
                on_teach=lambda cs, ch, cloud: append_template(args.user_templates, cs, ch, cloud))
        except (OSError, ValueError) as exc:
            print(f"template error: {exc}", file=sys.stderr)
            return 2
    gamepad = None
    if args.mode == "gamepad":
        from gesturectl.gamepad import GamepadUnavailable, RecordingGamepad, VGamepadBackend
        try:
            if args.dry_run:
                gamepad = RecordingGamepad(echo=print)
            elif args.bluetooth:
                from gesturectl.btpad import BtHidBackend
                gamepad = BtHidBackend()      # devices register lazily on first update
            else:
                gamepad = VGamepadBackend()
        except GamepadUnavailable as exc:
            print(exc, file=sys.stderr)
            return 2
    if args.remote_detect:
        if args.mode not in ("air", "game", "gamepad"):
            print("--remote-detect works in air, game and gamepad modes", file=sys.stderr)
            return 2
        host, _, port = args.remote_detect.rpartition(":")
        token = args.remote_token or os.environ.get("MKB_DETECT_TOKEN", "")
        if not host or not port.isdigit() or not token:
            print("--remote-detect needs HOST:PORT and --remote-token/MKB_DETECT_TOKEN",
                  file=sys.stderr)
            return 2
        from gesturectl.remote_detect import RemoteDetector
        try:
            detector = RemoteDetector(host, int(port), token, args.mode,
                                      swap_hands=cfg.swap_hands,
                                      num_people=args.players if args.mode == "gamepad" else 1)
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"remote detector: {exc}", file=sys.stderr)
            return 2
        print(f"landmarks: remote detector at {host}:{port} (camera/output stay local)")
    else:
        backend_name = choose_backend(args.backend)
        if backend_name == "opencv":
            print("landmarks: OpenCV backend (this CPU has no AVX, or --backend opencv)")
        try:
            detector = make_detector(args.mode, args.models, backend_name, cfg.swap_hands,
                                     num_people=args.players if args.mode == "gamepad" else 1)
        except ModelMissingError as exc:
            print(exc, file=sys.stderr)
            return 2
    try:
        camera = Camera(args.camera, args.width, args.height)
    except CameraError as exc:
        detector.close()
        print(exc, file=sys.stderr)
        return 3

    try:
        backend = RecordingBackend(echo=print) if args.dry_run else PynputBackend()
        from gesturectl.app import App
        app = App(args.mode, cfg, backend, camera, detector, preview=not args.no_preview,
                  control=control, gamepad=gamepad, gamepad_players=args.players,
                  global_hotkeys=args.mode in ("air", "game", "gamepad"))
        if args.record:
            from gesturectl.recording import Recorder
            app.pipeline.recorder = Recorder(args.record)
            print(f"recording landmarks to {args.record}")
    except Exception:
        camera.release()
        detector.close()
        raise
    return app.run()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        # A windowed build (.exe/AppImage GUI launch) has NO console: an uncaught
        # crash is invisible ("the exe does nothing"). Leave the traceback in
        # mkb-det.log next to the program and, for frozen builds, pop a dialog
        # pointing at it. In a terminal the traceback still prints as before.
        import traceback

        frozen = bool(getattr(sys, "frozen", False))
        bases = [os.path.dirname(sys.executable), os.getcwd()] if frozen else [os.getcwd()]
        log = os.path.join(bases[0], "mkb-det.log")
        for base in bases:      # exe dir may be read-only (AppImage mount)
            log = os.path.join(base, "mkb-det.log")
            try:
                with open(log, "a", encoding="utf-8") as fh:
                    traceback.print_exc(file=fh)
                break
            except OSError:
                continue
        if frozen:
            try:
                import tkinter as tk
                from tkinter import messagebox

                root = tk.Tk()
                root.withdraw()
                messagebox.showerror("mkb-det crashed",
                                     f"See the error log:\n{log}")
                root.destroy()
            except Exception:
                pass
        raise
