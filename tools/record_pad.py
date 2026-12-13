"""Record a physical Bluetooth gamepad's raw inputs (evdev) with timestamps.

    python tools/record_pad.py /tmp/opencode/realpad_inputs.jsonl
    # in another terminal, the landmark side:
    python main.py gamepad --dry-run --record /tmp/opencode/realpad.jsonl

Hold the real pad in play grip and do the movements (sticks to full tilt in
each direction, face buttons, D-pad, triggers, bumpers). The two streams
share time.monotonic() (landmark t is relative to app start) and are synced
offline by cross-correlating stick axes. Ctrl+C stops.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _abs_codes(caps) -> set:
    """ABS codes from a capabilities dict (evdev 2.x gives (code, AbsInfo) tuples)."""
    from evdev import ecodes
    return {c[0] if isinstance(c, tuple) else c for c in caps.get(ecodes.EV_ABS, [])}


def find_pad(prefer: str | None = None):
    from evdev import InputDevice, ecodes, list_devices
    cands = []
    for path in list_devices():
        try:
            d = InputDevice(path)
        except Exception:
            continue
        caps = d.capabilities()
        if ecodes.ABS_X in _abs_codes(caps) \
                and ecodes.BTN_SOUTH in caps.get(ecodes.EV_KEY, []):
            cands.append(d)
    if prefer:
        for d in cands:
            if d.path == prefer or prefer.lower() in d.name.lower():
                return d
        return None
    if len(cands) == 1:
        return cands[0]
    printable = "\n".join(f"  {d.path}  {d.name}" for d in cands) or "  (none found)"
    print(f"gamepad candidates:\n{printable}\n"
          "pass --device PATH or a name substring", file=sys.stderr)
    return None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out", nargs="?", type=Path, help="output JSONL path (not needed for --list)")
    p.add_argument("--device", default=None,
                   help="evdev path or name substring (default: auto-detect)")
    p.add_argument("--list", action="store_true", help="list candidate devices and exit")
    a = p.parse_args()
    if not a.list and a.out is None:
        p.error("out is required unless --list is given")
    if a.list:
        from evdev import InputDevice, ecodes, list_devices
        for path in list_devices():
            try:
                d = InputDevice(path)
                caps = d.capabilities()
                gamepadish = ecodes.ABS_X in _abs_codes(caps) \
                    and ecodes.BTN_SOUTH in caps.get(ecodes.EV_KEY, [])
                print(f"{path}  {d.name}  {'GAMEPAD' if gamepadish else ''}")
            except Exception:
                pass
        return 0
    dev = find_pad(a.device)
    if dev is None:
        return 2
    info = {}
    try:
        i = dev.info
        info = {"vendor": i.vendor, "product": i.product, "version": i.version,
                "bustype": i.bustype}
    except Exception:
        pass
    print(f"recording {dev.path} ({dev.name}) -> {a.out}  (Ctrl+C stops)")
    with a.out.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"device": dev.path, "name": dev.name, **info}) + "\n")
        f.flush()
        try:
            for event in dev.read_loop():
                f.write(json.dumps({"t": round(time.monotonic(), 4), "type": event.type,
                                    "code": event.code, "value": event.value}) + "\n")
                f.flush()
        except KeyboardInterrupt:
            pass
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
