"""Live head-look diagnostic: what does game mode see while you sit still and while you turn?

Opens the webcam, runs the real game-mode pipeline (AirDetector + HeadLook + default
config) for about 90 seconds and shows phase prompts on the camera window:

  0. calibrate  - look at the middle of the screen, hold still (max 12 s)
  1. still #1   - sit still, do not move (30 s)
  2. turn       - turn your head left and right slowly, a few times (20 s)
  3. still #2   - sit still again (30 s)

Every frame is written to a CSV (default /tmp/opencode/look_diag.csv) with the raw
head angles, the offset from the calibrated neutral, the slack-held position, the
range units (u, v: +-1 = edge of the follow range) and what HeadLook emitted
(follow pixels dx/dy, continuous turning vx/vy in px/s). At the end a summary per
phase prints: drift while still, and whether the velocity path (|u| > 1, i.e. the
view spinning on its own) was active.

    python tools/diag_look.py [--out FILE] [--camera N]   (Esc or q in the window to stop early)
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gesturectl.camera import Camera                     # noqa: E402
from gesturectl.config import Config                     # noqa: E402
from gesturectl.detector import AirDetector              # noqa: E402
from gesturectl.game_control import HeadLook             # noqa: E402
from gesturectl.head import head_angles                  # noqa: E402

PHASES = (("calibrate", 12.0, "LOOK AT THE MIDDLE OF THE SCREEN - HOLD STILL"),
          ("still1", 30.0, "SIT STILL - DO NOT MOVE YOUR HEAD"),
          ("turn", 20.0, "NOW TURN YOUR HEAD LEFT AND RIGHT SLOWLY A FEW TIMES"),
          ("still2", 30.0, "SIT STILL AGAIN - DO NOT MOVE"))
COLUMNS = ("phase", "t", "face", "bright", "yaw", "pitch", "off_x", "off_y", "held_x", "held_y",
           "u", "v", "dx", "dy", "vx", "vy")
SNAP_DIR = Path("/tmp/opencode/diag_snap")


def open_camera(index: int):
    """The camera is sometimes held by another process (PipeWire/portal): retry."""
    last = None
    for attempt in range(8):
        try:
            return Camera(index, 1280, 720)
        except Exception as exc:                    # CameraError, or a wedged device
            last = exc
            print(f"camera busy, retry {attempt + 1}/8 ({exc})")
            time.sleep(2.0)
    raise SystemExit(f"camera unavailable: {last}")


def phase_at(elapsed: float) -> tuple[str, float, str]:
    acc = 0.0
    for name, secs, prompt in PHASES:
        acc += secs
        if elapsed < acc:
            return name, acc - elapsed, prompt
    return PHASES[-1][0], 0.0, PHASES[-1][2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/tmp/opencode/look_diag.csv"))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--secs", type=float, default=None, help="stop after N seconds (default: full run)")
    args = ap.parse_args()

    cam = open_camera(args.camera)
    det = AirDetector(ROOT / "models")
    look = HeadLook(Config())
    rows: list[dict] = []
    start = time.monotonic()
    total = sum(s for _, s, _ in PHASES)
    if args.secs:
        total = min(total, args.secs)
    last_phase, calibrated_at = "", None
    no_face_since: float | None = None
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    for old in SNAP_DIR.glob("*.png"):
        old.unlink()
    window = "head-look diagnostic - Esc/q quits"

    while True:
        frame = cam.read()
        if frame is None:                       # camera reads on a thread now: None just
            if cam.stalled:                     # means "no new frame yet" - only a stall stops us
                print("camera stalled (no frame for >0.5s); stopping")
                break
            time.sleep(0.005)
            continue
        t = time.monotonic() - start
        name, left, prompt = phase_at(t)
        if name != last_phase:
            print(f"[{t:5.1f}s] phase {name}: {prompt}")
            last_phase = name
        obs = det.detect(frame, t)
        face = obs.face
        bright = float(frame.mean())
        if face is None and no_face_since is None:
            no_face_since = t
        elif face is not None:
            no_face_since = None
        if int(t * 2) % 4 == 0 and not (SNAP_DIR / f"snap_{int(t * 2):04d}.png").exists():
            cv2.imwrite(str(SNAP_DIR / f"snap_{int(t * 2):04d}.png"), frame)   # every ~2 s
        dx, dy, vx, vy = look.update(face, t)
        yaw = pitch = float("nan")
        if face:
            yaw, pitch = head_angles(face)
        if name == "calibrate" and not look.calibrating and calibrated_at is None:
            calibrated_at = t
        held = look.held or (float("nan"), float("nan"))
        u, v = look.value
        rows.append({"phase": name, "t": f"{t:.3f}", "face": int(face is not None),
                     "bright": f"{bright:.1f}",
                     "yaw": f"{yaw:.4f}", "pitch": f"{pitch:.4f}",
                     "off_x": f"{look.head.value[0]:.4f}", "off_y": f"{look.head.value[1]:.4f}",
                     "held_x": f"{held[0]:.4f}", "held_y": f"{held[1]:.4f}",
                     "u": f"{u:.3f}", "v": f"{v:.3f}", "dx": f"{dx:.1f}", "dy": f"{dy:.1f}",
                     "vx": f"{vx:.1f}", "vy": f"{vy:.1f}"})

        cv2.putText(frame, prompt, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                    (0, 255, 255), 3, cv2.LINE_AA)
        if no_face_since is not None and t - no_face_since > 3.0:
            cv2.putText(frame, "NO FACE VISIBLE - sit 1 m from the camera, face lit",
                        (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3, cv2.LINE_AA)
        state = ("CALIBRATING" if look.calibrating else f"u {u:+.2f}  v {v:+.2f}"
                  f"  follow {look.pos[0]:+.0f}px  spin {vx:+.0f}px/s")
        cv2.putText(frame, state, (20, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 255, 0), 2, cv2.LINE_AA)
        if no_face_since is not None:
            print(f"\r{t:5.1f}s {name:9s} face=0 bright={bright:5.1f} NO FACE - "
                  f"move into view!   ", end="", flush=True)
        else:
            print(f"\r{t:5.1f}s {name:9s} face=1 bright={bright:5.1f} "
                  f"u {u:+.2f} spin {vx:+6.1f}px/s   ", end="", flush=True)
        cv2.imshow(window, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")) or t >= total:
            break

    cam.release()
    cv2.destroyAllWindows()
    if hasattr(det, "close"):
        det.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {len(rows)} frames to {args.out}")
    faces = sum(int(r["face"]) for r in rows)
    if faces == 0:
        print("WARNING: no face was visible in ANY frame - check snapshots in "
              f"{SNAP_DIR} (the run is useless for drift analysis)")
    elif faces < len(rows) * 0.5:
        print(f"warning: face visible in only {faces}/{len(rows)} frames")

    print("\nper phase (face = frames with a face):")
    for name, _, _ in PHASES:
        r = [x for x in rows if x["phase"] == name]
        if not r:
            continue
        seen = [x for x in r if int(x["face"])]   # int in memory, "1" after a CSV read
        line = (f"  {name:9s} {len(r):4d} frames, face in {len(seen):4d}")
        if name == "calibrate":
            line += "" if look.calibrating or calibrated_at is None else \
                f", calibrated after {calibrated_at:.1f}s"
        if seen and name != "calibrate":
            off = [float(x["off_x"]) for x in seen]
            us = [abs(float(x["u"])) for x in seen]
            vxs = [abs(float(x["vx"])) for x in seen]
            span = float(seen[-1]["t"]) - float(seen[0]["t"]) or 1.0
            slope = (off[-1] - off[0]) / span * 60.0        # face widths per minute
            moved = sum(math.hypot(float(x["dx"]), float(x["dy"])) for x in seen)
            spin = sum(v / len(seen) for v in vxs)
            line += (f" | off_x mean {sum(off)/len(off):+.3f} sd {std(off):.3f}"
                     f" drift {slope:+.3f} fw/min | max|u| {max(us):.2f}"
                     f" frames past edge {sum(1 for x in us if x > 1):d}/{len(us)}"
                     f" | spin avg {spin:.0f} max {max(vxs):.0f} px/s"
                     f" | view moved {moved:.0f}px")
        print(line)
    return 0


def std(v: list[float]) -> float:
    m = sum(v) / len(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / len(v))


if __name__ == "__main__":
    raise SystemExit(main())
