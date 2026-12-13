"""Record hand landmarks AND the physical pad's buttons in one process, so the two
streams share a clock exactly (this is the "copy my controller" recording).

    python tools/record_labels.py /tmp/opencode/lab            # guided, no pad needed
    python tools/record_labels.py /tmp/opencode/lab --device "Xbox"   # pad = ground truth

Writes two files:

    lab.jsonl        landmarks, one JSON object per frame (same schema as --record)
    lab.btns.jsonl   ground truth: a header with t0, then evdev events (t = absolute
                     time.monotonic()) and/or guided-prompt marks

Both use absolute time.monotonic() (the landmark file stores t relative to the t0 in
the header) so ../tools/pad_eval.py can join them without guessing.

Two label sources, and they can be used together:

* **the real pad** (``--device``): every button/axis event is written as it happens.
  This is the useful one - you press the buttons on your controller while doing the
  gesture you would naturally do in the air, and the tool learns which landmark
  measure corresponds to which button.
* **the guided script** (``--guided``, on by default when no pad is found): the
  terminal names a button, you hold the gesture for that button, then a "rest" pause.
  The marks are the labels, so this works with no controller at all.

Ctrl+C stops and writes a final rest mark.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GUIDED = [                       # label, seconds. "rest" = neutral grip, no button.
    ("rest", 3.0),
    ("a", 3.0), ("rest", 1.5), ("b", 3.0), ("rest", 1.5),
    ("x", 3.0), ("rest", 1.5), ("y", 3.0), ("rest", 1.5),
    ("up", 3.0), ("rest", 1.5), ("down", 3.0), ("rest", 1.5),
    ("left", 3.0), ("rest", 1.5), ("right", 3.0), ("rest", 1.5),
    ("lb", 2.0), ("rest", 1.0), ("rb", 2.0), ("rest", 1.0),
    ("lt", 2.0), ("rest", 1.0), ("rt", 2.0), ("rest", 1.5),
    ("stick_l_right", 2.5), ("rest", 1.0), ("stick_l_left", 2.5), ("rest", 1.0),
    ("stick_l_up", 2.5), ("rest", 1.0), ("stick_l_down", 2.5), ("rest", 1.0),
    ("stick_r_right", 2.5), ("rest", 1.0), ("stick_r_left", 2.5), ("rest", 1.0),
    ("stick_r_up", 2.5), ("rest", 1.0), ("stick_r_down", 2.5), ("rest", 2.0),
]

STICK_PROMPTS = {                # guided stick marks -> what pad_eval expects the axis to do
    "stick_l_right": ("left", "x", +1), "stick_l_left": ("left", "x", -1),
    "stick_l_up": ("left", "y", -1), "stick_l_down": ("left", "y", +1),
    "stick_r_right": ("right", "x", +1), "stick_r_left": ("right", "x", -1),
    "stick_r_up": ("right", "y", -1), "stick_r_down": ("right", "y", +1),
}

# --pinch takes (lab4): the face buttons/D-pad are pressed by pinching the thumb to a
# fingertip and holding the pinch. Finger assignment mirrors the pad (index pinch is the
# easiest, pinky the hardest - the least-used buttons get the hardest fingers).
PINCH_INSTRUCT = {
    "a": "extend INDEX finger out to touch your right thumb - hold",
    "b": "extend MIDDLE finger out to touch your right thumb - hold",
    "x": "extend RING finger out to touch your right thumb - hold",
    "y": "extend PINKY finger out to touch your right thumb - hold",
    "down": "extend INDEX finger out to touch your left thumb - hold",
    "right": "extend MIDDLE finger out to touch your left thumb - hold",
    "left": "extend RING finger out to touch your left thumb - hold",
    "up": "extend PINKY finger out to touch your left thumb - hold",
}


def _pad():
    """record_pad's device picker (same dir), so both tools agree on what a pad is."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from record_pad import find_pad
    return find_pad


AXIS_KEYS = ("ABS_X", "ABS_Y", "ABS_RX", "ABS_RY")


def _axis_ranges(dev) -> dict:
    """{name: [min, max]} for the stick axes, so pad_eval can normalise the values.

    evdev 2.x gives (code, AbsInfo) tuples in capabilities(); AbsInfo has .min/.max.
    """
    if dev is None:
        return {}
    from evdev import ecodes
    try:
        caps = dev.capabilities().get(ecodes.EV_ABS, [])
    except Exception:
        return {}
    out = {}
    for entry in caps:
        code, info = entry if isinstance(entry, tuple) else (entry, None)
        name = ecodes.ABS.get(code)
        if name in AXIS_KEYS and info is not None:
            out[name] = [int(info.min), int(info.max)]
    return out


class PadReader(threading.Thread):
    """evdev events -> JSONL, stamped with absolute time.monotonic() at read time."""

    def __init__(self, dev, out):
        super().__init__(daemon=True)
        self.dev, self.out = dev, out
        self.count = 0
        self.stop = False

    def run(self):
        from evdev import ecodes
        try:
            for ev in self.dev.read_loop():
                if self.stop:
                    return
                if ev.type not in (ecodes.EV_KEY, ecodes.EV_ABS):
                    continue
                self.out.write(json.dumps({"t": round(time.monotonic(), 4), "type": ev.type,
                                           "code": ev.code, "value": ev.value}) + "\n")
                self.out.flush()
                self.count += 1
        except OSError:
            return


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out", type=Path, help="prefix for the two output files")
    p.add_argument("--device", default=None, help="evdev path or name substring")
    p.add_argument("--no-pad", action="store_true", help="never touch a controller")
    p.add_argument("--guided", action="store_true",
                   help="always run the prompt script (default: only when no pad)")
    p.add_argument("--pinch", action="store_true",
                   help="guided buttons are PINCHES (thumb to the named fingertip, held); "
                        "bumper/trigger/stick prompts unchanged")
    p.add_argument("--no-guided", action="store_true", help="never prompt")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--width", type=int, default=1280)    # same as the gamepad mode in
    p.add_argument("--height", type=int, default=720)    # main.py: train on what the app sees
    p.add_argument("--models", default="models")
    p.add_argument("--countdown", type=float, default=5.0)
    p.add_argument("--players", type=int, default=1)
    a = p.parse_args()

    from gesturectl.camera import Camera, CameraError
    from gesturectl.detector import make_detector
    from gesturectl.recording import Recorder

    dev = None
    if not a.no_pad:
        dev = _pad()(a.device)
        if dev is None:
            print("no controller found - using the guided prompts only\n"
                  "  (list devices with: python tools/record_pad.py --list)",
                  file=sys.stderr)

    btn_path = a.out.with_suffix(a.out.suffix + ".btns.jsonl")
    lm_path = a.out.with_suffix(a.out.suffix + ".jsonl")

    detector = make_detector("gamepad", a.models, num_people=a.players)
    try:
        camera = Camera(a.camera, a.width, a.height)
    except CameraError as exc:
        detector.close()
        print(exc, file=sys.stderr)
        return 3

    print(f"landmarks -> {lm_path}\nlabels    -> {btn_path}")
    if dev is not None:
        print(f"pad       -> {getattr(dev, 'name', '?')} ({getattr(dev, 'path', '?')})"
              " - press the real buttons while doing the hand gestures")
    guided = (a.guided or a.pinch or dev is None) and not a.no_guided
    print(f"get into your grip - recording starts in {a.countdown:.0f} s")
    warm_end = time.monotonic() + a.countdown
    while time.monotonic() < warm_end:          # warm the detector, record nothing yet
        frame = camera.read()
        if frame is not None:
            detector.detect(frame, 0.0)

    btns = btn_path.open("w", encoding="utf-8")
    recorder = Recorder(lm_path)
    t0 = time.monotonic()
    btns.write(json.dumps({"t0": t0, "landmarks": lm_path.name,
                           "device": getattr(dev, "path", None),
                           "name": getattr(dev, "name", None),
                           "axes": _axis_ranges(dev)}) + "\n")
    btns.flush()

    reader = None
    if dev is not None:
        reader = PadReader(dev, btns)
        reader.start()

    def mark(label: str) -> None:
        btns.write(json.dumps({"t": round(time.monotonic(), 4), "mark": label}) + "\n")
        btns.flush()

    print("recording - Ctrl+C to stop")
    print("both EMPTY hands in the imaginary grip must be IN the frame, at pad height -")
    print("holding the real pad up occludes your palms (lab2: hands seen only 40%, garbage")
    print("landmarks); a pad in your lap is below the camera entirely (lab1: 0 hands)")
    mark("rest")
    frames, next_prompt, prompt_at = 0, 0, 0.0
    hands_seen, status_at = 0, 0.0
    if guided:
        prompt_at = time.monotonic()
    try:
        while True:
            frame = camera.read()
            if frame is None:
                continue
            t = time.monotonic() - t0
            obs = detector.detect(frame, t)
            recorder.write(t, (frame.shape[1], frame.shape[0]), obs)
            frames += 1
            hands_seen += len(obs.hands) >= 2           # both hands: one hand is half a grip
            if t - status_at >= 5.0:                    # hands below the frame must be
                status_at = t                           # visible HERE, not at eval time
                pct = 100 * hands_seen / max(1, frames)
                print(f"  [{t:6.1f}s] both hands in frame: {pct:.0f}% of frames"
                      + ("" if pct >= 50 else
                         "  <-- raise both hands (empty grip, pad-height) into the frame!"))
            if guided and next_prompt < len(GUIDED) and time.monotonic() >= prompt_at:
                label, dur = GUIDED[next_prompt]
                mark(label)
                if label in STICK_PROMPTS:
                    side, axis, sign = STICK_PROMPTS[label]
                    want = {"x": {1: "RIGHT", -1: "LEFT"}, "y": {1: "DOWN", -1: "UP"}}[axis][sign]
                    what = f"push the {'LEFT' if side == 'left' else 'RIGHT'} stick {want} (imaginary grip)"
                elif a.pinch and label in PINCH_INSTRUCT:
                    what = PINCH_INSTRUCT[label]
                elif label == "rest":
                    what = "hold still: REST"
                else:
                    what = f"press: {label.upper()}"
                print(f"  [{t:6.1f}s] {what:<52}({dur:.1f}s)")
                next_prompt += 1
                prompt_at = time.monotonic() + dur
                if next_prompt >= len(GUIDED):
                    print("script finished - keep playing or Ctrl+C to stop")
                    guided = False
                    mark("rest")
    except KeyboardInterrupt:
        pass
    finally:
        if reader is not None:
            reader.stop = True
        camera.release()
        detector.close()
        try:
            mark("rest")
        except Exception:
            pass
        btns.close()
        recorder.close()
    pct = 100 * hands_seen / max(1, frames)
    print(f"\ndone: {frames} frames ({pct:.0f}% with hands), "
          f"{reader.count if reader else 0} pad events")
    if pct < 50:
        print("WARNING: most frames have no hands - this take cannot be evaluated. "
              "Retake with the pad held up in the frame.")
    print(f"now: python tools/pad_eval.py {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
