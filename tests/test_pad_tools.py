"""The labeled-recording tools (tools/record_labels.py -> tools/pad_eval.py).

The recording half needs a camera and a controller; the evaluation half is pure
arithmetic on the two JSONL files, so it is tested here with takes built from the
synthetic grip. Nothing touches the real camera or /dev/input.
"""
import json
import math
import sys

import pytest

import synth
from conftest import ROOT
from test_game import grip, to3d

sys.path.insert(0, str(ROOT / "tools"))
import pad_eval  # noqa: E402

SIZE = [640, 480]
DT = 0.1


def _frame(t, right=None, left=None):
    hands, world = {}, {}
    for side, pts in (("left", left), ("right", right)):
        if pts is None:
            continue
        hands[side] = pts
        world[side] = to3d(pts)
    return {"t": round(t, 3), "size": SIZE, "hands": hands, "world": world}


def _write(prefix, frames, label_lines):
    lm = prefix.with_suffix(prefix.suffix + ".jsonl")
    bt = prefix.with_suffix(prefix.suffix + ".btns.jsonl")
    lm.write_text("".join(json.dumps(f) + "\n" for f in frames), encoding="utf-8")
    bt.write_text("".join(json.dumps(x) + "\n" for x in label_lines), encoding="utf-8")
    return lm, bt


def _run(monkeypatch, capsys, prefix, *extra):
    monkeypatch.setattr(sys, "argv", ["pad_eval.py", str(prefix), *extra])
    assert pad_eval.main() == 0
    return capsys.readouterr().out


def _pinched():
    """The grip with the thumb tip put on the index fingertip (a pinch)."""
    pts = grip()
    pts[4] = pts[8]
    return pts


def test_pad_eval_ranks_the_measure_a_button_was_actually_made_with(tmp_path, monkeypatch, capsys):
    """A take where the only change is a thumb-to-index pinch must come back with
    pinch_index as the top rule for that button - that is the whole point of the
    tool: the data says which gesture should press it."""
    frames = []
    for i in range(60):
        pinched = 30 <= i < 50
        frames.append(_frame(i * DT, right=_pinched() if pinched else grip()))
    labels = [{"t0": 0.0}, {"t": 0.0, "mark": "rest"},
              {"t": 3.0, "mark": "b"}, {"t": 5.0, "mark": "rest"}]
    prefix = tmp_path / "take"
    _write(prefix, frames, labels)

    out = _run(monkeypatch, capsys, prefix, "--top", "12", "--emit")
    assert "labels from the guided script" in out
    row = [ln for ln in out.splitlines() if ln.strip().startswith("b ") and "frames:" in ln]
    assert row, out
    # Several measures can separate a synthetic pinch perfectly (the thumb both gets
    # closer to the fingertip and moves in the palm frame); the pinch must be among
    # the rules the tool offers.
    assert "pinch_index" in row[0] and "F1 1.00" in row[0]
    assert "b      " in out                                 # --emit suggestion


def test_pad_eval_catches_a_stick_that_points_the_wrong_way(tmp_path, monkeypatch, capsys):
    """The "moves right but goes left" class of bug: the app's right stick says +x
    while the pad's right stick says -x on the same frames. The take must report it
    as reversed instead of leaving it to a live play session to notice."""
    pytest.importorskip("evdev")
    frames = [_frame(i * DT, right=grip() if i < 10 else grip(thumb=(0.30, 0)))
              for i in range(40)]
    labels = [
        {"t0": 0.0, "axes": {"ABS_X": [-32768, 32767], "ABS_Y": [-32768, 32767],
                             "ABS_RX": [-32768, 32767], "ABS_RY": [-32768, 32767]}},
        {"t": 0.0, "type": 3, "code": 3, "value": -20000},     # ABS_RX far left
        {"t": 0.0, "type": 3, "code": 4, "value": 0},           # ABS_RY centred
        {"t": 0.2, "type": 1, "code": 304, "value": 1},         # BTN_SOUTH down
        {"t": 3.5, "type": 1, "code": 304, "value": 0},
    ]
    prefix = tmp_path / "take"
    _write(prefix, frames, labels)

    out = _run(monkeypatch, capsys, prefix)
    assert "labels from the pad" in out
    assert "right stick x is REVERSED" in out
    assert "  a " in out                                       # the button itself is scored


def test_pad_eval_reports_a_missing_pad_instead_of_crashing(tmp_path, monkeypatch, capsys):
    frames = [_frame(i * DT, right=grip()) for i in range(20)]
    labels = [{"t0": 0.0}, {"t": 0.0, "mark": "rest"}, {"t": 1.0, "mark": "a"}]
    prefix = tmp_path / "take"
    _write(prefix, frames, labels)
    out = _run(monkeypatch, capsys, prefix)
    assert "no stick axes in this recording" in out


def test_best_rule_finds_the_separating_threshold():
    values = [0.10, 0.12, 0.08, 0.11] * 5 + [0.90, 0.88, 0.95, 0.92] * 5
    labels = [False] * 20 + [True] * 20
    f1, direction, th = pad_eval.best_rule(values, labels)
    assert f1 == pytest.approx(1.0)
    assert direction == ">" and 0.2 < th < 0.8


def test_best_rule_handles_a_reversed_measure():
    """A measure that is SMALL when pressed must be found as '<', not ignored."""
    values = [0.9, 0.8, 0.95] * 6 + [0.1, 0.05, 0.12] * 6
    labels = [False] * 18 + [True] * 18
    f1, direction, _th = pad_eval.best_rule(values, labels)
    assert f1 == pytest.approx(1.0) and direction == "<"


def test_truth_is_a_set_so_two_held_buttons_both_count():
    """A real pad holds combinations (LB+RT, D-pad+face); the truth must not collapse
    to the last event."""
    events = [("press", 0.0, "lb"), ("press", 0.5, "rt")]
    steps = pad_eval.build_truth(events)
    assert pad_eval.truth_lookup(steps, 1.0) == frozenset({"lb", "rt"})
    events.append(("release", 2.0, "lb"))
    steps = pad_eval.build_truth(events)
    assert pad_eval.truth_lookup(steps, 3.0) == frozenset({"rt"})


def test_hat_is_one_direction_at_a_time():
    """The D-pad arrives as two hat axes; pressing right must not also release a
    held 'up' into nothing (one direction at a time, released on change)."""
    pytest.importorskip("evdev")
    lines = [{"t0": 0.0},
             {"t": 0.0, "type": 3, "code": 17, "value": -1},     # up
             {"t": 1.0, "type": 3, "code": 17, "value": 0},      # let go of up...
             {"t": 1.0, "type": 3, "code": 16, "value": 1},      # ...and press right
             {"t": 2.0, "type": 3, "code": 16, "value": 0},
             {"t": 2.0, "type": 3, "code": 17, "value": 0}]
    import json as _json
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.btns.jsonl"
        p.write_text("".join(_json.dumps(x) + "\n" for x in lines), encoding="utf-8")
        labels = pad_eval.load_labels(p)
    steps = pad_eval.build_truth(labels.events)
    assert pad_eval.truth_lookup(steps, 0.5) == frozenset({"up"})
    assert pad_eval.truth_lookup(steps, 1.5) == frozenset({"right"})
    assert pad_eval.truth_lookup(steps, 2.5) == frozenset()


def test_record_labels_module_imports_and_lists_its_axes():
    sys.path.insert(0, str(ROOT / "tools"))
    import record_labels
    assert record_labels._axis_ranges(None) == {}
    assert "GUIDED" in dir(record_labels)
    assert any(lbl == "stick_r_right" for lbl, _d in record_labels.GUIDED)
    # lab4 pinch assignment covers every face/D-pad button exactly once per hand
    assert set(record_labels.PINCH_INSTRUCT) == {"a", "b", "x", "y",
                                                 "up", "down", "left", "right"}


def test_guided_stick_prompts_check_direction_on_clean_landmarks(tmp_path, monkeypatch, capsys):
    """lab2 held a real pad up: the pad occludes the palms, landmarks were garbage
    and stick agreement was chance. Guided takes (empty grip, prompted pushes)
    check direction on clean landmarks instead - right must agree, and a pushed
    wrong way must be reported REVERSED, not shrugged at."""
    labels = [{"t0": 0.0}, {"t": 0.0, "mark": "rest"},
              {"t": 1.0, "mark": "stick_r_right"}, {"t": 3.0, "mark": "rest"}]
    for name, thumb, expect in (("good", (0.30, 0), "x agrees 100%"),
                                ("bad", (-0.30, 0), "REVERSED")):
        frames = [_frame(i * DT, right=grip() if i < 10 else grip(thumb=thumb))
                  for i in range(40)]
        prefix = tmp_path / name
        _write(prefix, frames, labels)
        out = _run(monkeypatch, capsys, prefix)
        assert "stick vs the guided prompts" in out, out
        assert expect in out, out


def test_pad_eval_warns_when_the_hands_were_never_in_frame(tmp_path, monkeypatch, capsys):
    """lab1 burned a whole take: the pad was in the user's lap, so the landmark
    file held a face and zero hands, and the eval printed 14 meaningless rows.
    The eval must say that first, in words."""
    frames = [_frame(i * DT) for i in range(30)]              # no hands at all
    labels = [{"t0": 0.0}, {"t": 0.0, "mark": "rest"},
              {"t": 1.0, "mark": "a"}, {"t": 2.0, "mark": "rest"}]
    prefix = tmp_path / "take"
    _write(prefix, frames, labels)
    out = _run(monkeypatch, capsys, prefix)
    assert "hands in frame: left 0%" in out and "right 0%" in out
    assert "never in the frame" in out


def test_pad_eval_scores_triggers_from_the_trigger_floats(tmp_path, monkeypatch, capsys):
    """lt/rt are analogue values, never members of PadState.buttons - scoring them
    from .buttons made them read 0 forever. A take whose middle finger presses
    (the synth grip's trigger gesture) must show app rt frames > 0."""
    frames = []
    for i in range(60):
        pressed = 30 <= i < 50
        frames.append(_frame(i * DT,
                             right=grip() if pressed else grip(middle=True)))
    labels = [{"t0": 0.0}, {"t": 0.0, "mark": "rest"},
              {"t": 3.0, "mark": "rt"}, {"t": 5.0, "mark": "rest"}]
    prefix = tmp_path / "take"
    _write(prefix, frames, labels)
    out = _run(monkeypatch, capsys, prefix)
    row = [ln for ln in out.splitlines() if ln.strip().startswith("rt ")]
    assert row and int(row[0].split()[2]) > 0, out          # app column is not 0
