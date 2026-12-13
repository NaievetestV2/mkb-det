"""Evaluate a labeled recording against the pad's ground truth.

    python tools/pad_eval.py /tmp/opencode/lab            # lab.jsonl + lab.btns.jsonl

`tools/record_labels.py` makes the pair: hand landmarks plus either the physical
pad's evdev events or guided-prompt marks. This script then answers, from the
data and nothing else:

1. **Does the stick point the right way?** Frames where the real stick is pushed
   past half are compared with the app's stick axis by axis (the "right goes
   left" class of bug shows up here as an agreement near 0%).
2. **How well does the current mapper do on the buttons?** Per button, the
   frames it was really held vs the frames the app held it (precision/recall).
3. **Which landmark measure should press each button?** Every candidate measure
   (pinches, finger curls, thumb offset/height) is tried as a single threshold
   rule per button and ranked by F1 - i.e. the recording's own answer to
   "what gesture should press B?".

Re-run it after every mapping change on a fresh take; nothing here is guessed.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict, namedtuple
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gesturectl.config import Config                     # noqa: E402
from gesturectl.detector import AirObservation           # noqa: E402
from gesturectl.game_control import (GamepadControl, _palm_frame,  # noqa: E402
                                     _palm_height)
from gesturectl.hand_pose import PoseTracker             # noqa: E402

RIGHT_BUTTONS = ("a", "b", "x", "y", "rb", "rt", "start")
LEFT_BUTTONS = ("up", "down", "left", "right", "lb", "lt", "back")
ALL_BUTTONS = RIGHT_BUTTONS + LEFT_BUTTONS
FEATURES = ("pinch_index", "pinch_middle", "pinch_ring", "pinch_pinky",
            "curl_index", "curl_middle", "curl_ring", "curl_pinky",
            "thumb_x", "thumb_y", "thumb_abs", "thumb_h")
TIPS = {"index": 8, "middle": 12, "ring": 16, "pinky": 20}
PAD_NAMES = {                    # Linux evdev -> the names the config uses
    "BTN_SOUTH": "a", "BTN_EAST": "b", "BTN_NORTH": "y", "BTN_WEST": "x",
    "BTN_TL": "lb", "BTN_TR": "rb", "BTN_TL2": "lt", "BTN_TR2": "rt",
    "BTN_SELECT": "back", "BTN_START": "start", "BTN_MODE": "guide",
}
STICK_CODES = {"left": ("ABS_X", "ABS_Y"), "right": ("ABS_RX", "ABS_RY")}
HAT_CODES = ("ABS_HAT0X", "ABS_HAT0Y")

Labels = namedtuple("Labels", "t0 events axis_events axes from_pad")


# --- loading ---------------------------------------------------------------------------------

def load_frames(path: Path):
    out = []
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        d = json.loads(line)
        obs = AirObservation(face=d.get("face"), hands=d.get("hands") or {},
                             world=d.get("world") or {}, faces=d.get("faces") or [],
                             hands_all=d.get("hands_all") or [],
                             world_all=d.get("world_all") or [])
        out.append((d["t"], tuple(d.get("size") or (1280, 720)), obs))
    return out


def _code_name(code: int) -> str:
    """evdev code -> its name. evdev 2.x: ABS/KEY are code->name, BTN may be a tuple
    of aliases (304 -> ('BTN_A', 'BTN_GAMEPAD', 'BTN_SOUTH'))."""
    from evdev import ecodes
    name = ecodes.ABS.get(code) or ecodes.KEY.get(code)
    if name:
        return name
    for n in ecodes.BTN.get(code, ()):
        if isinstance(n, str) and n.startswith("BTN_"):
            return n
    return str(code)


def _pad_button(code: int) -> str | None:
    """evdev code -> our button name (any alias may match the Xbox-style names)."""
    from evdev import ecodes
    names = ecodes.BTN.get(code)
    if names is None:
        return PAD_NAMES.get(_code_name(code))
    if isinstance(names, str):
        names = (names,)
    for n in names:
        if n in PAD_NAMES:
            return PAD_NAMES[n]
    return None


def load_labels(path: Path) -> Labels:
    """Read what tools/record_labels.py wrote.

    events are ('press' | 'release' | 'mark', t, name); axis_events are (t, name, value)
    with t relative to the header's t0 (the landmark file's own zero).
    """
    t0, axes = None, {}
    events, axis_events = [], []
    hat = {k: 0 for k in HAT_CODES}
    hat_now = [None]

    def rel_time(d) -> float:
        return d["t"] - t0

    def set_hat(t: float) -> None:              # D-pad: one direction, released on change
        x, y = hat[HAT_CODES[0]], hat[HAT_CODES[1]]
        name = ("up" if y < 0 else "down") if y else \
            (("left" if x < 0 else "right") if x else None)
        if name != hat_now[0]:
            if hat_now[0]:
                events.append(("release", t, hat_now[0]))
            if name:
                events.append(("press", t, name))
            hat_now[0] = name

    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        d = json.loads(line)
        if "t0" in d:
            t0 = d["t0"]
            axes = d.get("axes") or {}
            continue
        if t0 is None:
            continue
        t = rel_time(d)
        if "mark" in d:
            events.append(("mark", t, None if d["mark"] == "rest" else d["mark"]))
            continue
        if d.get("type") == 1:                            # EV_KEY
            name = _pad_button(d["code"])
            if not name:
                continue
            if d["value"] == 1:
                events.append(("press", t, name))
            elif d["value"] == 0:
                events.append(("release", t, name))
            # value 2 = autorepeat: already held
        elif d.get("type") == 3:                          # EV_ABS
            name = _code_name(d["code"])
            if name in hat:
                hat[name] = d["value"]
                set_hat(t)
            elif name in ("ABS_X", "ABS_Y", "ABS_RX", "ABS_RY"):
                axis_events.append((t, name, d["value"]))
    from_pad = any(k != "mark" for k, _t, _n in events)
    return Labels(t0, events, axis_events, axes, from_pad)


def build_truth(events):
    """[(t, frozenset)] step function of the held buttons, for bisection."""
    steps, cur = [], set()
    for kind, t, name in events:
        if kind == "mark":
            cur = set() if name is None else {name}
        elif kind == "press":
            cur.add(name)
        else:
            cur.discard(name)
        if steps and abs(steps[-1][0] - t) < 1e-9:
            steps[-1] = (t, frozenset(cur))
        else:
            steps.append((t, frozenset(cur)))
    return steps


def truth_lookup(steps, t):
    if not steps or t < steps[0][0]:
        return frozenset()
    lo, hi = 0, len(steps) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if steps[mid][0] <= t:
            lo = mid
        else:
            hi = mid - 1
    return steps[lo][1]


# --- landmark measures -----------------------------------------------------------------------

def hand_size(pts) -> float:
    if not pts or len(pts) < 21:
        return 1.0
    return max(math.dist(pts[0][:3], pts[9][:3]), math.dist(pts[5][:3], pts[17][:3])) or 1.0


def features(obs, side: str, pose: PoseTracker) -> dict:
    p, w = obs.hands.get(side), obs.world.get(side)
    pose.update(p, w)
    out = {k: None for k in FEATURES}
    for f in ("index", "middle", "ring", "pinky"):
        out[f"curl_{f}"] = pose.curls.get(f)
    if not p or len(p) < 21:
        return out
    q = w if (w and len(w) >= 21) else p
    size = hand_size(q)
    for f, i in TIPS.items():
        # Same space as the hand size: world landmarks are metres, image ones pixels -
        # mixing them gave pinch values in the hundreds (caught on a real take).
        out[f"pinch_{f}"] = math.dist(q[4][:3], q[i][:3]) / size
    out["thumb_x"], out["thumb_y"] = _palm_frame(q)
    out["thumb_h"] = _palm_height(w)
    return out


def neutral(frames, steps) -> dict:
    """Median feature value over frames labelled rest, per (hand, feature)."""
    acc = defaultdict(list)
    for t, _size, obs in frames:
        if truth_lookup(steps, t):
            continue
        for side in ("left", "right"):
            if not obs.hands.get(side):
                continue
            for k, v in features(obs, side, PoseTracker(Config().thumb_out)).items():
                if v is not None:
                    acc[(side, k)].append(v)
    out = {}
    for key, vals in acc.items():
        vals.sort()
        out[key] = vals[len(vals) // 2]
    return out


def measure_values(rows, side: str, feat: str, rest: dict):
    """Per-frame value of one measure, thumb measures relative to the learnt rest."""
    if not feat.startswith("thumb_"):
        return [r[side][feat] for _t, r in rows]
    bx = rest.get((side, "thumb_x"), 0.0) or 0.0
    by = rest.get((side, "thumb_y"), 0.0) or 0.0
    out = []
    for _t, r in rows:
        f = r[side]
        if feat == "thumb_h":
            out.append(f["thumb_h"])
        elif f["thumb_x"] is None or f["thumb_y"] is None:
            out.append(None)
        elif feat == "thumb_x":
            out.append(f["thumb_x"] - bx)
        elif feat == "thumb_y":
            out.append(f["thumb_y"] - by)
        else:                                           # thumb_abs: distance from the centre
            out.append(math.hypot(f["thumb_x"] - bx, f["thumb_y"] - by))
    return out


# --- the statistics --------------------------------------------------------------------------

def best_rule(values, labels):
    """Best single threshold for "this measure says pressed" -> (F1, '>'|'<', threshold).

    O(n log n): one sort and suffix counts, not a scan per candidate threshold
    (a take is ~10k frames x 12 measures x 14 buttons).
    """
    pairs = sorted((v, bool(y)) for v, y in zip(values, labels) if v is not None)
    n = len(pairs)
    if n < 10 or not any(y for _v, y in pairs):
        return 0.0, ">", 0.0
    pos = [0] * (n + 1)
    neg = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        pos[i] = pos[i + 1] + (1 if pairs[i][1] else 0)
        neg[i] = neg[i + 1] + (0 if pairs[i][1] else 1)
    total_pos, total_neg = pos[0], neg[0]
    best = (0.0, ">", pairs[0][0])
    for i in range(n):
        if i and pairs[i - 1][0] == pairs[i][0]:
            continue      # equal values: no threshold can tell them apart (a constant
                          # measure would otherwise "separate" the frames by sort order)
        t = pairs[0][0] if i == 0 else (pairs[i - 1][0] + pairs[i][0]) / 2.0
        tp, fp, fn = pos[i], neg[i], total_pos - pos[i]      # v > t: pairs[i:]
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 > best[0]:
            best = (f1, ">", t)
        tp, fp, fn = total_pos - pos[i], total_neg - neg[i], pos[i]   # v < t: pairs[:i]
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 > best[0]:
            best = (f1, "<", t)
    return best


def axis_series(axis_events, name):
    return [(t, v) for t, n, v in axis_events if n == name]


def axis_at(series, t):
    """Last value at or before t (series is chronological)."""
    if not series:
        return None
    lo, hi = 0, len(series) - 1
    if t < series[0][0]:
        return series[0][1]
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if series[mid][0] <= t:
            lo = mid
        else:
            hi = mid - 1
    return series[lo][1]


def normalise(v, rng):
    if v is None or not rng:
        return None
    lo, hi = float(rng[0]), float(rng[1])
    if hi <= lo:
        return None
    return 2.0 * (v - lo) / (hi - lo) - 1.0


def stick_report(frames, labels, states):
    """App stick vs the physical pad's sticks, per hand and axis."""
    if not labels.axis_events or not labels.axes:
        print("\nstick vs the pad: skipped (no stick axes in this recording - "
              "connect the pad to tools/record_labels.py)")
        return
    for side in ("left", "right"):
        cx, cy = STICK_CODES[side]
        sx, sy = axis_series(labels.axis_events, cx), axis_series(labels.axis_events, cy)
        if not sx or not sy:
            continue
        agree = defaultdict(int)
        n = pushed = app_any = 0
        for (t, _size, _obs), st in zip(frames, states):
            px = normalise(axis_at(sx, t), labels.axes.get(cx))
            py = normalise(axis_at(sy, t), labels.axes.get(cy))
            ax, ay = getattr(st, "lx" if side == "left" else "rx"), \
                getattr(st, "ly" if side == "left" else "ry")
            if abs(ax) >= 0.15 or abs(ay) >= 0.15:
                app_any += 1
            if px is None or py is None or math.hypot(px, py) < 0.5:
                continue
            pushed += 1
            if abs(ax) < 0.15 and abs(ay) < 0.15:      # app had no stick to compare
                continue
            n += 1
            if abs(ax) >= 0.15 and abs(px) >= 0.15:
                agree["x"] += 1 if (ax > 0) == (px > 0) else 0
                agree["nx"] += 1
            if abs(ay) >= 0.15 and abs(py) >= 0.15:
                agree["y"] += 1 if (ay > 0) == (py > 0) else 0
                agree["ny"] += 1
        if not n:
            if not pushed:
                why = "the pad's stick was never pushed past half"
            elif not app_any:
                why = (f"the pad's stick was pushed on {pushed} frames but the app's "
                       f"stick never moved - are the hands in the frame? (see above)")
            else:
                why = "the two sticks were never pushed at the same time"
            print(f"  {side:5}: cannot judge - {why}")
            continue
        xs = f"{100 * agree['x'] / agree['nx']:3.0f}%" if agree["nx"] else " n/a"
        ys = f"{100 * agree['y'] / agree['ny']:3.0f}%" if agree["ny"] else " n/a"
        print(f"  {side:5}: x agrees {xs} ({agree['nx']} frames)   "
              f"y agrees {ys} ({agree['ny']} frames)   [{n} pushed frames]")
        for axis, got, tot in (("x", agree["x"], agree["nx"]), ("y", agree["y"], agree["ny"])):
            if tot and got / tot < 0.25:
                lo = "left" if side == "left" else "right"
                print(f"         -> {lo} stick {axis} is REVERSED vs the pad: that is the "
                      f"\"moves the other way\" bug, and this take proves it")


# Guided-take stick prompts (tools/record_labels.py STICK_PROMPTS; mirrored here so
# this tool stays standalone): "stick_r_up" means the user was asked to push the right
# stick up then, so ly/ry must read negative on those frames.
STICK_MARKS = {
    "stick_l_right": ("left", "x", +1), "stick_l_left": ("left", "x", -1),
    "stick_l_up": ("left", "y", -1), "stick_l_down": ("left", "y", +1),
    "stick_r_right": ("right", "x", +1), "stick_r_left": ("right", "x", -1),
    "stick_r_up": ("right", "y", -1), "stick_r_down": ("right", "y", +1),
}
STICK_ATTR = {"left": {"x": "lx", "y": "ly"}, "right": {"x": "rx", "y": "ry"}}


def guided_stick_report(frames, steps, lag, states):
    """App stick vs the prompted pushes of a guided take (no pad connected).

    Holding a real pad up occludes the palms (lab2: chance-level agreement on
    garbage landmarks), so guided takes check direction on clean air-grip
    landmarks instead: during a "stick_r_right" mark the app's rx must be > 0.
    """
    counts = {(s, a): [0, 0] for s in ("left", "right") for a in ("x", "y")}
    for (t, _size, obs), st in zip(frames, states):
        for name in truth_lookup(steps, t - lag):
            if name not in STICK_MARKS:
                continue
            side, axis, sign = STICK_MARKS[name]
            if not obs.hands.get(side):
                continue            # only judge frames where the hand was seen
            v = getattr(st, STICK_ATTR[side][axis])
            if abs(v) < 0.15:
                continue
            counts[(side, axis)][1] += 1
            counts[(side, axis)][0] += 1 if (v > 0) == (sign > 0) else 0
    if not any(tot for _agree, tot in counts.values()):
        print("\nstick vs the guided prompts: the app's stick never moved on a "
              "prompted push - cannot judge")
        return
    print("\nstick vs the guided prompts:")
    for side in ("left", "right"):
        parts = []
        for axis in ("x", "y"):
            agree, tot = counts[(side, axis)]
            parts.append(f"{axis} agrees {100 * agree // tot}% ({tot} frames)" if tot
                         else f"{axis} n/a")
            if tot >= 10 and agree / tot < 0.25:
                parts.append(f"-> {side} stick {axis} reads REVERSED on these seen-hand "
                             f"frames - check the take quality (presence/framing) before "
                             f"flipping a sign")
        print(f"  {side:5}: " + "   ".join(parts))


# --- main ------------------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("prefix", type=Path, help="prefix used for tools/record_labels.py")
    ap.add_argument("--lag", type=float, default=None,
                    help="label delay in seconds (default: search -0.2..+0.2)")
    ap.add_argument("--top", type=int, default=3, help="candidate rules to show per button")
    ap.add_argument("--emit", action="store_true",
                    help="also print the suggested rule per button (F1 >= 0.5)")
    a = ap.parse_args()

    lm_path = a.prefix.with_suffix(a.prefix.suffix + ".jsonl")
    bt_path = a.prefix.with_suffix(a.prefix.suffix + ".btns.jsonl")
    if not lm_path.exists() or not bt_path.exists():
        print(f"missing {lm_path.name} or {bt_path.name}", file=sys.stderr)
        return 2
    frames = load_frames(lm_path)
    if not frames:
        print(f"{lm_path.name} has no frames", file=sys.stderr)
        return 2
    labels = load_labels(bt_path)
    steps = build_truth(labels.events)
    if not any(s for _t, s in steps):
        print("no button labels found - was the pad connected, or did the guided "
              "script run? (python tools/record_labels.py --help)", file=sys.stderr)
        return 3

    cfg = Config()
    rows = []
    pose = {"left": PoseTracker(cfg.thumb_out), "right": PoseTracker(cfg.thumb_out)}
    for t, _size, obs in frames:
        rows.append((t, {s: features(obs, s, pose[s]) for s in ("left", "right")}))
    rest = neutral(frames, steps)

    # One global lag: the landmark is stamped when the frame is read, the pad event
    # when the kernel delivers it, so they can be a frame apart.
    def truth_for(lag):
        return [truth_lookup(steps, t - lag) for t, _s, _o in frames]

    def score_lag(lag):
        tr = truth_for(lag)
        tot, n = 0.0, 0
        for name in ALL_BUTTONS:
            side = "right" if name in RIGHT_BUTTONS else "left"
            ys = [name in x for x in tr]
            if not 3 < sum(ys) < len(ys) - 3:
                continue
            best = max(best_rule(measure_values(rows, side, f, rest), ys)[0]
                       for f in ("thumb_abs", "thumb_h", "pinch_index", "pinch_middle"))
            tot += best
            n += 1
        return tot / n if n else 0.0

    lags = [a.lag] if a.lag is not None else [x / 100 for x in (-20, -10, 0, 10, 20)]
    lag = max(lags, key=score_lag)
    truth = truth_for(lag)

    # What the shipped mapper does, frame by frame.
    gc = GamepadControl(cfg)
    states = []
    for t, size, obs in frames:
        gc.update(obs, size, t)
        states.append(gc.states[0])

    dur = frames[-1][0] - frames[0][0]
    print(f"{lm_path.name}: {len(frames)} frames, {dur:.0f} s "
          f"({len(frames) / max(dur, 1e-6):.1f} fps), labels from "
          f"{'the pad' if labels.from_pad else 'the guided script'}, lag {lag:+.2f} s")

    # Hands in frame: a pad held in the lap records perfectly and evaluates to
    # nothing (lab1: face 97%, hands 0%) - say so up front instead of 14 empty rows.
    seen = {s: sum(1 for _t, _sz, obs in frames if obs.hands.get(s)) for s in ("left", "right")}
    total = max(1, len(frames))
    print(f"hands in frame: left {100 * seen['left'] / total:.0f}%   "
          f"right {100 * seen['right'] / total:.0f}%")
    for s in ("left", "right"):
        if seen[s] < total * 0.10:
            print(f"WARNING: the {s} hand is (almost) never in the frame - hold the pad up "
                  f"at chest height, both hands visible, and retake. The {s}-side rows "
                  f"below are meaningless on this take.")

    stick_report(frames, labels, states)
    if not labels.axis_events:
        guided_stick_report(frames, steps, lag, states)

    print("\ncurrent mapper vs the pad:")
    print(f"  {'button':6} {'truth':>7} {'app':>7} {'prec':>6} {'recall':>6}")
    for name in ALL_BUTTONS:
        ys = [name in tr for tr in truth]
        # lt/rt are analogue trigger values, never members of PadState.buttons:
        # without this they would score 0 forever. 0.05 = past the trigger dead zone.
        if name == "lt":
            pred = [st.lt > 0.05 for st in states]
        elif name == "rt":
            pred = [st.rt > 0.05 for st in states]
        else:
            pred = [name in st.buttons for st in states]
        tp = sum(1 for y, p in zip(ys, pred) if y and p)
        fp = sum(1 for y, p in zip(ys, pred) if p and not y)
        fn = sum(1 for y, p in zip(ys, pred) if y and not p)
        if not sum(ys) and not sum(pred):
            continue
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        print(f"  {name:6} {sum(ys):7d} {sum(pred):7d} {prec:6.2f} {rec:6.2f}   "
              f"({100 * sum(ys) / len(ys):.1f}% / {100 * sum(pred) / len(pred):.1f}%)")

    print("\nbest single measure per button (ranked by F1 on these frames):")
    suggested = []
    for name in ALL_BUTTONS:
        side = "right" if name in RIGHT_BUTTONS else "left"
        ys = [name in tr for tr in truth]
        if sum(ys) < 5:
            continue
        scored = []
        for feat in FEATURES:
            f1, direction, th = best_rule(measure_values(rows, side, feat, rest), ys)
            if f1 > 0:
                base = 0.0
                if feat in ("thumb_x", "thumb_y"):
                    base = rest.get((side, feat), 0.0) or 0.0
                scored.append((f1, feat, direction, th + base))
        scored.sort(reverse=True)
        top = ", ".join(f"{f} {d}{t:.2f} (F1 {f1:.2f})" for f1, f, d, t in scored[: a.top])
        print(f"  {name:6} {sum(ys):5d} frames: {top or 'no separable measure'}")
        if scored and scored[0][0] >= 0.5:
            f1, f, d, t = scored[0]
            suggested.append(f"  {name:6} {f} {d} {t:.2f}    (F1 {f1:.2f})")

    if a.emit:
        print("\nsuggested mapping (best rule per button, F1 >= 0.5):")
        print("\n".join(suggested) or "  none - no single measure separated a button "
                                      "on this take")

    print("\nlegend: pinch_* in hand sizes (thumb tip to that fingertip / hand size), "
          "curl_* in degrees, thumb_* offset from the learnt stick centre (hand sizes), "
          "thumb_h = thumb height above the palm plane.\n"
          "A press threshold is only as good as the take: record the real pad while doing "
          "the gestures naturally, then re-run this.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
