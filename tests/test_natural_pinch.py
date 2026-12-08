"""Natural pinch (ring/pinky curled) and pinch hysteresis.

Added after user testing (2026-12-08): "pinch often ignored" with ring + pinky curled.
Cause: the report's rule (table 6) only recognises a pinch with ring + pinky extended.
"""
import io

import numpy as np
import pytest

import synth
from gesturectl.commands import Click, Move, Press, ToggleKeyboard
from gesturectl.config import Config
from gesturectl.hand_control import (FIST, PINCH_INDEX, PINCH_MIDDLE, POINT, HandControl,
                                     classify_hand)
from gesturectl.output import Executor, RecordingBackend
from gesturectl.pipeline import Pipeline

NATURAL, STRICT = Config(), Config(pinch_style="strict")


def frames(make, seconds, **kw):
    return [make(**kw)] * round(seconds * 30)


def test_user_report_reproduced_strict_rule_reads_natural_pinch_as_point():
    assert classify_hand(synth.natural_pinch(), STRICT) == POINT


def test_natural_style_recognises_natural_pinches():
    assert classify_hand(synth.natural_pinch(), NATURAL) == PINCH_INDEX
    assert classify_hand(synth.natural_pinch_middle(), NATURAL) == PINCH_MIDDLE


@pytest.mark.parametrize("scale, offset", [(0.5, (0, 0)), (1.5, (0, 0)), (1, (-120, 30))])
def test_natural_pinch_scale_and_position_invariant(scale, offset):
    assert classify_hand(synth.natural_pinch(scale=scale, offset=offset), NATURAL) == PINCH_INDEX


def test_fist_with_thumb_on_index_is_still_fist_not_pinch():
    """The thumb-index ratio of a fist is below the pinch threshold; openness tells them apart."""
    assert classify_hand(synth.fist_thumb_over(), NATURAL) == FIST


def test_report_style_pinch_still_works_in_natural_mode():
    assert classify_hand(synth.pinch_index(), NATURAL) == PINCH_INDEX
    assert classify_hand(synth.pinch_middle(), NATURAL) == PINCH_MIDDLE


def test_natural_pinch_clicks_end_to_end():
    c = HandControl(NATURAL)
    seq = frames(synth.point, .3) + frames(synth.natural_pinch, .3) + frames(synth.point, .3)
    out = [x for x in synth.flat(synth.run(c, seq)) if not isinstance(x, Move)]
    assert out == [Click("left")]


def test_natural_pinch_held_drags_not_keyboard_toggle():
    c = HandControl(NATURAL)
    out = synth.flat(synth.run(c, frames(synth.natural_pinch, 1.5) + frames(synth.point, .2)))
    assert Press() in out and ToggleKeyboard() not in out


def test_natural_middle_pinch_right_clicks_once():
    c = HandControl(NATURAL)
    out = synth.flat(synth.run(c, frames(synth.point, .2) + frames(synth.natural_pinch_middle, .6)
                               + frames(synth.point, .2)))
    assert [x for x in out if not isinstance(x, Move)] == [Click("right")]


def pinch_at_ratio(r):
    """Natural pinch whose thumb-index ratio is exactly r (thumb moved along x)."""
    pts = synth.natural_pinch()
    from gesturectl.geometry import dist
    palm = dist(pts[5], pts[17])
    tx, ty = pts[8]
    pts[4] = (tx + r * palm, ty)
    return pts


def test_hysteresis_keeps_a_wobbling_pinch_as_one_click():
    """Ratio wobbling 0.30 <-> 0.40 around the 0.35 threshold (seen as 'flaky' clicks)."""
    wobble = [pinch_at_ratio(0.30 if i % 4 < 2 else 0.40) for i in range(12)]   # 0.4 s: shorter than the 0.6 s drag hold
    seq = frames(synth.point, .2) + wobble + frames(synth.point, .3)
    with_h = [x for x in synth.flat(synth.run(HandControl(NATURAL), seq)) if isinstance(x, Click)]
    no_h = [x for x in synth.flat(synth.run(HandControl(Config(pinch_release=0.35)), seq))
            if isinstance(x, Click)]
    assert with_h == [Click("left")]
    assert len(no_h) > 1                      # without hysteresis the same input clicks repeatedly


def test_pinch_releases_once_past_release_threshold():
    seq = frames(synth.point, .2) + [pinch_at_ratio(0.30)] * 6 + [pinch_at_ratio(0.50)] * 4
    out = [x for x in synth.flat(synth.run(HandControl(NATURAL), seq)) if isinstance(x, Click)]
    assert out == [Click("left")]


@pytest.mark.parametrize("data, msg", [({"pinch_style": "loose"}, "pinch_style"),
                                       ({"pinch_style": 1}, "string"),
                                       ({"pinch_release": 0.3}, "pinch_release")])
def test_config_validation(data, msg):
    with pytest.raises(ValueError, match=msg):
        Config.from_dict(data)


def test_feature_log_writes_numbers_only():
    class Det:
        def __init__(self, seq): self.seq = iter(seq)
        def detect(self, f, t): return next(self.seq)
    buf = io.StringIO()
    seq = [synth.natural_pinch(), None]
    p = Pipeline("hand", Det(seq), Executor(RecordingBackend(), (100, 100), NATURAL), NATURAL,
                 feature_log=buf)
    for i in range(2):
        p.process(np.zeros((480, 640, 3), np.uint8), i / 30)
    lines = buf.getvalue().strip().splitlines()
    assert lines[0].startswith("t,raw,gesture,r_index")
    assert lines[1].split(",")[1] == PINCH_INDEX and lines[2].split(",")[1] == "NO_HAND"
    assert len(lines) == 3
