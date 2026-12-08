"""Face mode logic (report table 7) on synthetic landmarks."""
import pytest

import synth
from gesturectl.commands import Click, Move, ToggleKeyboard
from gesturectl.config import Config
from gesturectl.face_control import FaceControl

CFG = Config()
FPS = 30


def frames(seconds, **kw):
    return [synth.face(**kw)] * round(seconds * FPS)


def non_moves(res):
    return [c for c in synth.flat(res) if not isinstance(c, Move)]


def test_first_frame_is_neutral_and_cursor_centred():
    c = FaceControl(CFG)
    assert c.update(synth.face(), synth.SIZE, 0.0) == [Move(0.5, 0.5)]


def test_head_turn_moves_cursor_mirrored_with_gain():
    c = FaceControl(CFG)
    c.update(synth.face(), synth.SIZE, 0.0)
    m = c.update(synth.face(nose=(32, -24)), synth.SIZE, 0.1)[0]     # 5 % right, 5 % up in image
    assert m.x == pytest.approx(0.5 - 0.05 * 6)
    assert m.y == pytest.approx(0.5 - 0.05 * 6)


def test_left_wink_held_is_left_click():
    c = FaceControl(CFG)
    res = synth.run(c, frames(.2) + frames(1.0, left_open=False) + frames(.2))
    assert non_moves(res) == [Click("left")]


def test_right_wink_held_is_right_click():
    c = FaceControl(CFG)
    res = synth.run(c, frames(.2) + frames(1.0, right_open=False) + frames(.2))
    assert non_moves(res) == [Click("right")]


def test_normal_blink_does_not_click():
    c = FaceControl(CFG)
    seq = frames(.2) + frames(.3, left_open=False, right_open=False) + frames(.2) \
        + frames(.3, left_open=False) + frames(.2)                   # 300 ms < 500 ms hold
    assert non_moves(synth.run(c, seq)) == []


def test_both_eyes_closed_long_does_not_click():
    c = FaceControl(CFG)
    assert non_moves(synth.run(c, frames(2.0, left_open=False, right_open=False))) == []


def test_cursor_frozen_while_eye_closed():
    c = FaceControl(CFG)
    res = synth.run(c, frames(.2) + frames(.4, left_open=False, nose=(60, 0)))
    moves = [x for x in synth.flat(res) if isinstance(x, Move)]
    assert all(m == Move(0.5, 0.5) for m in moves)


def test_mouth_open_held_toggles_keyboard_once():
    c = FaceControl(CFG)
    res = synth.run(c, frames(2.5, mouth_open=True))
    assert non_moves(res) == [ToggleKeyboard()]


def test_face_lost_resets_hold():
    c = FaceControl(CFG)
    seq = frames(.4, left_open=False) + [None] * 3 + frames(.4, left_open=False)
    assert non_moves(synth.run(c, seq)) == []


def test_recalibrate_takes_new_neutral():
    c = FaceControl(CFG)
    c.update(synth.face(), synth.SIZE, 0.0)
    c.recalibrate()
    assert c.update(synth.face(nose=(50, 30)), synth.SIZE, 0.1) == [Move(0.5, 0.5)]


def test_too_few_points_raises():
    with pytest.raises(ValueError):
        FaceControl(CFG).update([(0, 0)] * 21, synth.SIZE, 0)


def test_gesture_label():
    c = FaceControl(CFG)
    c.update(synth.face(right_open=False), synth.SIZE, 0)
    assert c.gesture == "RIGHT_EYE_CLOSED"
    c.update(None, synth.SIZE, 0.1)
    assert c.gesture == "NO_FACE"
