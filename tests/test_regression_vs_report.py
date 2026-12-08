"""Compare gesturectl with the report's original prototype (reference/report_gestures.py).

Same synthetic input into both. With stable_frames=1 the results must match
everywhere except the deliberate fixes listed in PROJECT_ANALYSIS.md section 7.
"""
import sys

import synth
from gesturectl import commands as C
from gesturectl.config import Config
from gesturectl.face_control import FaceControl
from gesturectl.hand_control import HandControl

sys.path.insert(0, str(__import__("conftest").ROOT / "reference"))
import report_gestures as R  # noqa: E402


def as_tuple(cmd):
    if isinstance(cmd, C.Move):
        return ("move", round(cmd.x, 9), round(cmd.y, 9))
    if isinstance(cmd, C.Click):
        return ("click", cmd.button)
    if isinstance(cmd, C.Scroll):
        return ("scroll", cmd.dy)
    return {C.Press: ("press",), C.Release: ("release",), C.ToggleKeyboard: ("keyboard",)}[type(cmd)]


def norm_ref(cmd):
    return ("move", round(cmd[1], 9), round(cmd[2], 9)) if cmd[0] == "move" else cmd


def run_both(new, ref, seq):
    a, b = [], []
    for i, pts in enumerate(seq):
        t = i / 30
        a.append([as_tuple(c) for c in new.update(pts, synth.SIZE, t)])
        b.append([norm_ref(c) for c in ref.update(pts, synth.SIZE, t)])
    return a, b


def f(make, n, **kw):
    return [make(**kw)] * n


HAND_SESSION = (f(synth.point, 10) + [synth.point(offset=(i * 5, i * 3)) for i in range(15)]
                + f(synth.pinch_index, 8) + f(synth.open_hand, 6)                 # click
                + f(synth.pinch_index, 30) + [synth.pinch_index(offset=(i * 4, 0)) for i in range(10)]
                + f(synth.open_hand, 6)                                           # drag
                + f(synth.pinch_middle, 10) + f(synth.open_hand, 6)               # right click
                + f(synth.two, 5) + [synth.two(offset=(0, -i * 4)) for i in range(20)]  # scroll
                + f(synth.fist, 40) + f(synth.open_hand, 5))                      # keyboard


def test_hand_mode_identical_to_report_on_clean_input():
    a, b = run_both(HandControl(Config(stable_frames=1, pinch_style="strict", pinch_release=0.35)), R.HandControl(R.Config()), HAND_SESSION)
    assert a == b
    kinds = {c[0] for frame in a for c in frame}
    assert kinds == {"move", "click", "press", "release", "scroll", "keyboard"}


def test_face_mode_identical_to_report():
    seq = (f(synth.face, 5) + [synth.face(nose=(i * 2, -i)) for i in range(20)]
           + f(synth.face, 20, left_open=False) + f(synth.face, 5)
           + f(synth.face, 20, right_open=False) + f(synth.face, 5)
           + f(synth.face, 10, left_open=False, right_open=False)
           + f(synth.face, 40, mouth_open=True) + [None] * 3 + f(synth.face, 5))
    a, b = run_both(FaceControl(Config()), R.FaceControl(R.Config()), seq)
    assert a == b


def test_C3_report_clicks_when_hand_leaves_frame_mid_pinch_we_do_not():
    seq = f(synth.pinch_index, 5) + [None] * 3
    a, b = run_both(HandControl(Config(stable_frames=1, pinch_style="strict", pinch_release=0.35)), R.HandControl(R.Config()), seq)
    assert ("click", "left") in [c for fr in b for c in fr]
    assert ("click", "left") not in [c for fr in a for c in fr]


def test_C5_report_clicks_on_one_misclassified_frame_default_config_does_not():
    seq = f(synth.open_hand, 5) + [synth.pinch_index()] + f(synth.open_hand, 5)
    a, b = run_both(HandControl(Config(pinch_style="strict")), R.HandControl(R.Config()), seq)
    assert ("click", "left") in [c for fr in b for c in fr]
    assert a == [[]] * len(seq)
