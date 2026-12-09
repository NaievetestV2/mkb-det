"""Synthetic (simulated) landmarks for logic tests. NOT camera data.

Hand: 21 points in a 640x480 image, palm facing the camera, fingers pointing up.
Face: 478 points; only the indices the controllers read are placed meaningfully.
"""
from __future__ import annotations

SIZE = (640, 480)

_WRIST = (320.0, 420.0)
_MCP = {"index": (290.0, 330.0), "middle": (315.0, 325.0), "ring": (340.0, 330.0),
        "pinky": (362.0, 340.0)}
_BASE = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}


def hand(index=False, middle=False, ring=False, pinky=False, thumb_to=None,
         offset=(0.0, 0.0), scale=1.0, thumb=None):
    """Build 21 hand points. thumb_to: None, 'index' or 'middle' (pinch that fingertip).

    thumb (air mode): None = default position (counts as out), True = clearly out,
    False = tucked against the middle finger's knuckle.
    """
    pts = [(0.0, 0.0)] * 21
    pts[0] = _WRIST
    pts[1], pts[2], pts[3], pts[4] = (290, 400), (270, 380), (255, 360), (245, 345)
    up = {"index": index, "middle": middle, "ring": ring, "pinky": pinky}
    for name, mcp in _MCP.items():
        b = _BASE[name]
        x, y = mcp
        pts[b] = mcp
        if up[name]:     # extended: joints march away from the wrist
            pts[b + 1], pts[b + 2], pts[b + 3] = (x, y - 35), (x, y - 60), (x, y - 80)
        else:            # folded: tip comes back towards the wrist
            pts[b + 1], pts[b + 2], pts[b + 3] = (x, y - 30), (x, y - 10), (x, y + 10)
    if thumb is True:
        pts[4] = (220, 330)
    elif thumb is False:
        pts[3], pts[4] = (300, 360), (308, 340)         # 0.23 palm widths from P9
    if thumb_to:
        tx, ty = pts[{"index": 8, "middle": 12}[thumb_to]]
        pts[4] = (tx - 4, ty + 3)                       # 5 px from the fingertip
    cx, cy = _WRIST
    return [(cx + (x - cx) * scale + offset[0], cy + (y - cy) * scale + offset[1])
            for x, y in pts]


# Ready-made gestures (report table 6)
def point(**kw): return hand(index=True, **kw)
def two(**kw): return hand(index=True, middle=True, **kw)
def fist(**kw): return hand(**kw)
def open_hand(**kw): return hand(True, True, True, True, **kw)
def pinch_index(**kw): return hand(True, True, True, True, thumb_to="index", **kw)
def pinch_middle(**kw): return hand(False, True, True, True, thumb_to="middle", **kw)


def _eye(pts, idx, cx, cy, h):
    """Place p1..p6; EAR = (2h + 2h) / (2 * 40) = h / 20 for this geometry."""
    p1, p2, p3, p4, p5, p6 = idx
    pts[p1], pts[p4] = (cx - 20, cy), (cx + 20, cy)
    pts[p2], pts[p3] = (cx - 7, cy - h), (cx + 7, cy - h)
    pts[p6], pts[p5] = (cx - 7, cy + h), (cx + 7, cy + h)


def face(left_open=True, right_open=True, mouth_open=False, nose=(0.0, 0.0)):
    """Build 478 face points. EAR open 0.30 / closed 0.05; MAR closed 0.05 / open 0.60.

    'left' / 'right' are the SUBJECT's eyes (MediaPipe L_EYE / R_EYE).
    """
    from gesturectl.geometry import L_EYE, R_EYE
    pts = [(320.0, 240.0)] * 478
    _eye(pts, R_EYE, 280, 220, 6.0 if right_open else 1.0)
    _eye(pts, L_EYE, 360, 220, 6.0 if left_open else 1.0)
    o = 12.0 if mouth_open else 1.0
    pts[78], pts[308] = (300, 320), (340, 320)
    pts[13], pts[14] = (320, 320 - o), (320, 320 + o)
    pts[1] = (320 + nose[0], 270 + nose[1])
    pts[234], pts[454] = (260.0, 260.0), (380.0, 260.0)      # cheeks (face width 120 px)
    pts[10], pts[152] = (320.0, 170.0), (320.0, 350.0)       # forehead, chin
    return pts


def run(control, frames, t0=0.0, dt=1 / 30):
    """Feed (points) frames at 30 fps; return [(t, [commands])] for frames with output."""
    out = []
    t = t0
    for pts in frames:
        cmds = control.update(pts, SIZE, t)
        if cmds:
            out.append((round(t, 4), cmds))
        t += dt
    return out


def flat(results):
    return [c for _, cmds in results for c in cmds]


def pose(name: str, **kw):
    """Air-mode pose by name, e.g. pose("index+middle"), pose("fist"), pose("thumb")."""
    if name == "open":
        parts = {"thumb", "index", "middle", "ring", "pinky"}
    elif name == "fist":
        parts = set()
    else:
        parts = set(name.split("+"))
    return hand(index="index" in parts, middle="middle" in parts, ring="ring" in parts,
                pinky="pinky" in parts, thumb="thumb" in parts, **kw)
