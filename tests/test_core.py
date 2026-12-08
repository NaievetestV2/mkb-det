"""Unit tests: geometry, One Euro filter, Hold, Debouncer, Config."""
import json
import math
import random
import statistics

import pytest

from gesturectl.config import Config
from gesturectl.filters import OneEuro
from gesturectl.geometry import L_EYE, R_EYE, dist, ear, mar, ratio
from gesturectl.timing import Debouncer, Hold
from synth import face

ROOT = __import__("conftest").ROOT


# --- geometry ---------------------------------------------------------------
def test_dist_and_ratio():
    assert dist((0, 0), (3, 4)) == 5
    assert ratio(1, 4) == 0.25
    assert ratio(1, 0) == math.inf


def test_ear_open_and_closed_values():
    assert ear(face(), L_EYE) == pytest.approx(0.30)
    assert ear(face(left_open=False), L_EYE) == pytest.approx(0.05)
    assert ear(face(left_open=False), R_EYE) == pytest.approx(0.30)   # other eye untouched


def test_ear_degenerate_eye_never_counts_as_closed():
    pts = [(1.0, 1.0)] * 478
    assert ear(pts, L_EYE) == math.inf


def test_mar_values_and_degenerate():
    assert mar(face()) == pytest.approx(0.05)
    assert mar(face(mouth_open=True)) == pytest.approx(0.60)
    assert mar([(1.0, 1.0)] * 478) == 0.0


# --- One Euro ---------------------------------------------------------------
def test_one_euro_first_sample_passes_through_and_constant_stays():
    f = OneEuro()
    assert f(100.0, 0.0) == 100.0
    for i in range(1, 30):
        assert f(100.0, i / 30) == pytest.approx(100.0)


def test_one_euro_reduces_jitter():
    """Report table 10, 'filter' case: signal spread after filtering < before."""
    rng = random.Random(42)
    raw = [500 + rng.gauss(0, 8) for _ in range(300)]
    f = OneEuro()
    out = [f(x, i / 30) for i, x in enumerate(raw)]
    assert statistics.pstdev(out[30:]) < statistics.pstdev(raw[30:]) / 2


def test_one_euro_follows_fast_motion():
    f = OneEuro(beta=0.05)
    out = [f(float(i * 20), i / 30) for i in range(60)]   # 600 px/s ramp
    assert out[-1] > 0.9 * 59 * 20


def test_one_euro_repeated_timestamp_keeps_last_value():
    f = OneEuro()
    f(0.0, 0.0)
    v = f(10.0, 0.1)
    assert f(999.0, 0.1) == v
    assert f(999.0, 0.05) == v


def test_one_euro_rejects_bad_params():
    with pytest.raises(ValueError):
        OneEuro(min_cutoff=0)


# --- Hold -------------------------------------------------------------------
def test_hold_fires_once_after_duration():
    h = Hold(0.5)
    fired = [h.update(True, t / 10) for t in range(10)]
    assert fired == [False] * 5 + [True] + [False] * 4


def test_hold_resets_when_released():
    h = Hold(0.5)
    assert not h.update(True, 0.0)
    assert not h.update(True, 0.4)
    assert not h.update(False, 0.45)
    assert not h.update(True, 0.5)
    assert not h.update(True, 0.9)
    assert h.update(True, 1.0)


def test_hold_progress():
    h = Hold(1.0)
    assert h.progress(0) == 0
    h.update(True, 2.0)
    assert h.progress(2.25) == 0.25
    assert h.progress(9.0) == 1.0


# --- Debouncer --------------------------------------------------------------
def test_debouncer_passthrough_with_one_frame():
    d = Debouncer("A", 1)
    assert [d.update(v) for v in "ABBA"] == list("ABBA")


def test_debouncer_ignores_single_frame_flicker():
    d = Debouncer("A", 2)
    assert [d.update(v) for v in "ABAABBB"] == list("AAAAABB")


def test_debouncer_needs_consecutive_frames():
    d = Debouncer("A", 3)
    assert [d.update(v) for v in "BBCBBB"] == list("AAAAAB")


# --- Config -----------------------------------------------------------------
def test_defaults_match_report_tables_6_and_7():
    c = Config()
    assert (c.pinch, c.ear, c.mar) == (0.35, 0.18, 0.50)
    assert (c.hold_blink, c.hold_toggle, c.hold_drag, c.gain) == (0.5, 1.0, 0.6, 6.0)
    assert c.scroll_step == 0.03 and c.active_margin == 0.2


def test_config_partial_override_and_roundtrip(tmp_path):
    c = Config.from_dict({"pinch": 0.3, "stable_frames": 3})
    assert c.pinch == 0.3 and c.stable_frames == 3 and c.ear == 0.18
    p = tmp_path / "c.json"
    c.save(p)
    assert Config.load(p) == c


@pytest.mark.parametrize("data, msg", [
    ({"pinchh": 1}, "unknown"),
    ({"pinch": "0.3"}, "number"),
    ({"pinch": True}, "number"),
    ({"pinch": -1}, "> 0"),
    ({"stable_frames": 0}, ">= 1"),
    ({"stable_frames": 1.5}, "integer"),
    ({"active_margin": 0.5}, "active_margin"),
])
def test_config_rejects_bad_values(data, msg):
    with pytest.raises(ValueError, match=msg):
        Config.from_dict(data)


def test_config_load_errors(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{nope")
    with pytest.raises(ValueError, match="invalid JSON"):
        Config.load(bad)
    bad.write_text("[1]")
    with pytest.raises(ValueError, match="object"):
        Config.load(bad)


def test_example_config_file_is_valid():
    data = json.loads((ROOT / "config.example.json").read_text())
    assert Config.from_dict(data) == Config()
