"""Hand mode logic (report table 6) on synthetic landmarks."""
import math

import pytest

import synth
from gesturectl.commands import Click, Move, Press, Release, Scroll, ToggleKeyboard
from gesturectl.config import Config
from gesturectl.hand_control import (FIST, PINCH_INDEX, PINCH_MIDDLE, POINT, REST, TWO,
                                     HandControl, classify_hand)

CFG = Config()
FPS = 30


def frames(gesture, seconds, **kw):
    return [gesture(**kw)] * round(seconds * FPS)


@pytest.mark.parametrize("pts, expected", [
    (synth.point(), POINT), (synth.two(), TWO), (synth.fist(), FIST),
    (synth.pinch_index(), PINCH_INDEX), (synth.pinch_middle(), PINCH_MIDDLE),
    (synth.open_hand(), REST), (synth.hand(index=True, pinky=True), REST),
])
def test_classify_each_gesture(pts, expected):
    assert classify_hand(pts, CFG) == expected


@pytest.mark.parametrize("scale, offset", [(0.5, (0, 0)), (1.6, (0, 0)), (1.0, (-150, 40))])
def test_classification_is_scale_and_position_invariant(scale, offset):
    for make, g in ((synth.point, POINT), (synth.pinch_index, PINCH_INDEX), (synth.fist, FIST)):
        assert classify_hand(make(scale=scale, offset=offset), CFG) == g


def test_pinch_threshold_is_configurable():
    assert classify_hand(synth.pinch_index(), Config(pinch=0.01)) != PINCH_INDEX


def test_degenerate_palm_does_not_crash():
    pts = [(100.0, 100.0)] * 21
    assert classify_hand(pts, CFG) in (REST, FIST)


def test_wrong_number_of_points_raises():
    with pytest.raises(ValueError):
        classify_hand([(0, 0)] * 5, CFG)


def test_point_moves_cursor_mirrored_with_margin():
    c = HandControl(Config(stable_frames=1))
    cmds = c.update(synth.point(), synth.SIZE, 0.0)
    assert len(cmds) == 1 and isinstance(cmds[0], Move)
    x_img, y_img = 290 / 640, 330 / 480                  # index MCP (#5)
    assert cmds[0].x == pytest.approx(((1 - x_img) - 0.2) / 0.6)
    assert cmds[0].y == pytest.approx((y_img - 0.2) / 0.6)
    right = c.update(synth.point(offset=(100, 0)), synth.SIZE, 0.04)[0]
    assert right.x < cmds[0].x                            # hand right in image -> cursor left (mirror)


def test_short_pinch_is_left_click_on_release():
    c = HandControl(CFG)
    out = synth.flat(synth.run(c, frames(synth.point, .2) + frames(synth.pinch_index, .3)
                               + frames(synth.open_hand, .2)))
    assert [x for x in out if not isinstance(x, Move)] == [Click("left")]


def test_long_pinch_is_drag():
    c = HandControl(CFG)
    seq = (frames(synth.pinch_index, 1.0) + frames(synth.pinch_index, .3, offset=(40, 0))
           + frames(synth.open_hand, .2, offset=(40, 0)))
    res = synth.run(c, seq)
    kinds = [type(x).__name__ for x in synth.flat(res) if not isinstance(x, Move)]
    assert kinds == ["Press", "Release"]
    press_t = next(t for t, cmds in res if Press() in cmds)
    # hold 0.6 s, counted from the frame the debounced pinch is accepted (+1 frame), +-1 frame rounding
    assert 0.6 <= press_t <= 0.6 + 2 / FPS + 1e-3
    moves = [x for x in synth.flat(res) if isinstance(x, Move)]
    assert moves and moves[-1].x < moves[0].x                # cursor followed the hand while dragging


def test_middle_pinch_is_one_right_click():
    c = HandControl(CFG)
    out = synth.flat(synth.run(c, frames(synth.open_hand, .2) + frames(synth.pinch_middle, 1.0)
                               + frames(synth.open_hand, .2)))
    assert out == [Click("right")]


def test_two_fingers_scroll_direction():
    c = HandControl(CFG)
    seq = frames(synth.two, .2) + [synth.two(offset=(0, -dy)) for dy in range(0, 60, 4)]
    up = [x for x in synth.flat(synth.run(c, seq)) if isinstance(x, Scroll)]
    assert up and all(s.dy == 1 for s in up)
    c = HandControl(CFG)
    seq = frames(synth.two, .2) + [synth.two(offset=(0, dy)) for dy in range(0, 60, 4)]
    down = [x for x in synth.flat(synth.run(c, seq)) if isinstance(x, Scroll)]
    assert down and all(s.dy == -1 for s in down)


def test_small_two_finger_jitter_does_not_scroll():
    c = HandControl(CFG)
    seq = [synth.two(offset=(0, (-1) ** i * 5)) for i in range(60)]   # +-5 px ~ 1 % of height
    assert not any(isinstance(x, Scroll) for x in synth.flat(synth.run(c, seq)))


def test_fist_held_one_second_toggles_keyboard_once():
    c = HandControl(CFG)
    res = synth.run(c, frames(synth.fist, 3.0))
    assert synth.flat(res) == [ToggleKeyboard()]
    assert 1.0 <= res[0][0] <= 1.0 + 2 / FPS + 1e-3
    res = synth.run(c, frames(synth.open_hand, .2) + frames(synth.fist, 1.2), t0=3.0)
    assert synth.flat(res) == [ToggleKeyboard()]               # again only after re-making the fist


def test_short_fist_does_nothing():
    c = HandControl(CFG)
    assert synth.run(c, frames(synth.fist, .8) + frames(synth.open_hand, .3)) == []


def test_open_hand_rests():
    assert synth.run(HandControl(CFG), frames(synth.open_hand, 2)) == []


# --- behaviour changed on purpose (PROJECT_ANALYSIS.md C3, C5) ---------------
def test_hand_leaving_frame_during_pinch_does_not_click():
    c = HandControl(CFG)
    out = synth.flat(synth.run(c, frames(synth.pinch_index, .3) + [None] * 10))
    assert Click("left") not in out


def test_hand_leaving_frame_during_drag_releases_button():
    c = HandControl(CFG)
    out = synth.flat(synth.run(c, frames(synth.pinch_index, 1.0) + [None]))
    assert out.count(Press()) == 1 and out[-1] == Release()
    assert c.drag is False


def test_single_frame_flicker_is_ignored():
    c = HandControl(CFG)
    seq = frames(synth.open_hand, .2) + [synth.pinch_index()] + frames(synth.open_hand, .2)
    assert synth.run(c, seq) == []


def test_finish_releases_drag():
    c = HandControl(CFG)
    synth.run(c, frames(synth.pinch_index, 1.0))
    assert c.finish() == [Release()]
    assert c.finish() == []


# --- natural-curl clicking (PoseTracker bands loosened from 0.35/95-130) --------------
# User verdict: "clicking is too hard on all modes that use hand". The synth
# poses pinch fingertip-to-fingertip and fist fully folded; a real hand holds
# a natural pinch ~0.4 palm widths apart and a relaxed fist curls ~120-150
# degrees. Both must latch now (live_play14-19 replay: pinch episodes 43 -> 74,
# fist episodes 128 -> 132 at PINCH_ON 0.42 / CURL 90/122).
def _to3d(pts):
    return [(x / 1000, y / 1000, 0.0) for x, y in pts]


def test_a_natural_pinch_latches():
    """A thumb held ~0.40 palm widths from the index tip (a natural pinch, not
    a fingertip touch) reads "pinch" - the old PINCH_ON 0.35 missed every one."""
    from gesturectl.hand_pose import PoseTracker
    pts = [list(p) for p in synth.pinch_index()]
    tip = pts[8]
    dist = 0.40 * ((pts[5][0] - pts[17][0]) ** 2 + (pts[5][1] - pts[17][1]) ** 2) ** 0.5
    pts[4] = [tip[0] + dist, tip[1]]
    pts = [tuple(p) for p in pts]
    assert PoseTracker().raw(pts, _to3d(pts)) == "pinch"
    far = [tuple(p) for p in pts]
    far[4] = (tip[0] + dist * 2.2, tip[1])                  # clearly open: no latch
    assert PoseTracker().raw(far, _to3d(far)) != "pinch"


def test_a_natural_curl_fist_latches():
    """A relaxed fist curling each finger ~130 degrees at the PIP (inside the
    old 95/130 band's dead zone) reads "fist" and stays latched."""
    from gesturectl.hand_pose import PoseTracker, finger_curl
    pts = synth.hand(index=True, middle=True, ring=True, pinky=True, thumb=False)
    w = [list(p) for p in _to3d(pts)]
    for base in (5, 9, 13, 17):                             # bend every finger at its PIP
        pip = (w[base + 1][0], w[base + 1][1])
        a = math.radians(115)      # + the ~18 deg wrist->MCP->PIP joint = ~133 total
        for i in (base + 2, base + 3):
            dx, dy = w[i][0] - pip[0], w[i][1] - pip[1]
            seg = math.hypot(dx, dy)
            w[i] = (w[i][0], pip[1] + dy * math.cos(a), seg * math.sin(a))
    curl = finger_curl([tuple(p) for p in w], (0, 5, 6, 7, 8))
    assert 120 < curl < 145                                 # the natural-curl band in question
    pts2 = [(p[0] * 1000, p[1] * 1000) for p in w]
    tr = PoseTracker()
    pose = None
    for _ in range(5):
        pose = tr.update(pts2, [tuple(p) for p in w])
    assert pose == "fist"
