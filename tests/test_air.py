"""Air mode: recognizer, pose maps, two-hand assignment, AirControl, held keys.

Hand landmarks here are SYNTHETIC (tests/synth.py) except where marked
needs_models/needs_assets (MediaPipe on its own sample photos).
"""
import json
import subprocess
import sys

import numpy as np
import pytest

import synth
from conftest import ASSETS, ROOT, needs_assets, needs_models
from gesturectl import air_keymap as km
from gesturectl.air_control import AirControl, PoseKeys
from gesturectl.charsets import CHARSETS
from gesturectl.commands import Click, KeyDown, KeyUp, MouseDown, MouseUp, Move, Tap, TypeText
from gesturectl.config import Config
from gesturectl.face_wheel import (FaceWheel, WheelState, eye_aspect_ratios, face_width,
                                   mouth_height_ratio, segment_index)
from gesturectl.detector import AirObservation, assign_hands
from gesturectl.hand_pose import classify_pose
from gesturectl.output import Executor, RecordingBackend
from gesturectl.pipeline import Pipeline
from gesturectl.recognizer import (DEFAULT_TEMPLATES, N_POINTS, Recognizer, append_template,
                                   cloud_distance, load_recognizer, resample, to_cloud)

DT = 1 / 30
sys.path.insert(0, str(ROOT / "tools"))       # build_templates


# --- recognizer ------------------------------------------------------------------
def circle(n=40, start=0.0, cx=0.0, cy=0.0, r=1.0):
    a = np.linspace(start, start + 2 * np.pi, n)
    return [list(zip(cx + r * np.cos(a), cy + r * np.sin(a)))]


def toy_recognizer():
    rec = Recognizer()
    rec.add_drawing("t", "o", circle())
    rec.add_drawing("t", "l", [[(0, 0), (0, 10)]])
    rec.add_drawing("t", "x", [[(0, 0), (1, 1)], [(1, 0), (0, 1)]])
    return rec


def test_resample_is_evenly_spaced():
    r = resample([[(0, 0), (31, 0)]])
    assert r.shape == (N_POINTS, 2)
    assert np.allclose(np.diff(r[:, 0]), 1.0)


def test_resample_keeps_a_dot_stroke():
    """The dot of an i is a zero-length stroke; it must still get points."""
    r = resample([[(0, 0), (0, 10)], [(0, -3)]])
    assert (r[:, 1] == -3).sum() >= 1


def test_resample_single_point_and_empty():
    assert resample([[(5, 5)]]).shape == (N_POINTS, 2)
    with pytest.raises(ValueError):
        resample([])


def test_cloud_is_scale_and_position_invariant():
    a = to_cloud(circle())
    b = to_cloud(circle(cx=100, cy=-40, r=17))
    assert np.allclose(a, b, atol=1e-9)


def test_distance_to_itself_is_zero():
    c = to_cloud(circle())
    assert cloud_distance(c, c[None])[0] == pytest.approx(0, abs=1e-9)


def test_recognize_ignores_stroke_order_and_direction():
    rec = toy_recognizer()
    assert rec.recognize([[(1, 0), (0, 1)], [(1, 1), (0, 0)]], "t")[0].label == "x"
    assert rec.recognize(circle(start=2.0)[::-1], "t")[0].label == "o"


def test_recognize_noisy_circle_and_top_labels_are_distinct():
    rng = np.random.default_rng(0)
    noisy = [[(x + rng.normal(0, .05), y + rng.normal(0, .05)) for x, y in circle(50)[0]]]
    res = toy_recognizer().recognize(noisy, "t", top=3)
    assert [m.label for m in res][0] == "o"
    assert len({m.label for m in res}) == 3
    assert res[0].distance <= res[1].distance <= res[2].distance


def test_unknown_charset_gives_no_match():
    assert toy_recognizer().recognize(circle(), "nope") == []


def test_template_shape_is_checked():
    with pytest.raises(ValueError):
        Recognizer().add("t", "a", np.zeros((5, 2)))


def test_save_load_and_append(tmp_path):
    rec = toy_recognizer()
    path = tmp_path / "t.json"
    rec.save(path)
    again = Recognizer()
    assert again.load(path) == 3
    assert again.labels("t") == ["l", "o", "x"]
    append_template(path, "t", "v", to_cloud([[(0, 0), (1, 2), (2, 0)]]))
    assert set(json.loads(path.read_text(encoding="utf-8"))["t"]) == {"l", "o", "x", "v"}


def test_shipped_templates_cover_every_character():
    rec = load_recognizer()
    for cs, chars in CHARSETS.items():
        assert rec.labels(cs) == sorted(chars), cs


def test_user_templates_are_added_to_the_shipped_ones(tmp_path):
    path = tmp_path / "mine.json"
    append_template(path, "en", "a", to_cloud(circle()))
    base = load_recognizer()._labels["en"].count("a")
    rec = load_recognizer(path)
    assert rec._labels["en"].count("a") == base + 1


def test_shipped_templates_are_reproducible_from_fonts():
    """tools/build_templates.py regenerates the same JSON (only where the fonts exist)."""
    bt = pytest.importorskip("build_templates", reason="tools/ not importable")
    if not all(bt.available_fonts(cs) for cs in ("en", "th", "num")):
        pytest.skip("fonts not installed")
    rebuilt = bt.build(log=lambda *_: None).to_dict()
    shipped = json.loads(DEFAULT_TEMPLATES.read_text(encoding="utf-8"))
    assert rebuilt.keys() == shipped.keys()
    for cs in shipped:
        assert rebuilt[cs].keys() == shipped[cs].keys()
        label = next(iter(shipped[cs]))
        assert np.allclose(rebuilt[cs][label], shipped[cs][label], atol=2e-3)


# --- pose names and pose maps -------------------------------------------------------------
@pytest.mark.parametrize("name", ["fist", "open", "index", "thumb", "thumb+index",
                                  "index+middle", "pinky", "thumb+pinky", "index+pinky",
                                  "middle+ring+pinky", "thumb+index+middle",
                                  "index+middle+ring+pinky"])
def test_synthetic_poses_classify(name):
    assert classify_pose(synth.pose(name), Config().thumb_out) == name


def test_canonical_pose_any_order_and_errors():
    assert km.canonical_pose("middle+index") == "index+middle"
    assert km.canonical_pose("thumb+index+middle+ring+pinky") == "open"
    for bad in ("", "foo", "index+index", "index+"):
        with pytest.raises(ValueError):
            km.canonical_pose(bad)


@pytest.mark.parametrize("action, writing, ok", [
    ("pen", True, True), ("pen", False, False), ("rest", False, True), ("lang", False, True),
    ("key:shift", False, True), ("key:ctrl+shift", False, True), ("key:f5", False, True),
    ("key:a", False, True), ("key:+", False, True), ("key:", False, False),
    ("key:hyper", False, False), ("key:ctrl+nope", False, False), ("text:.", True, True),
    ("text:", True, False), ("jump", False, False)])
def test_validate_action(action, writing, ok):
    if ok:
        km.validate_action(action, writing)
    else:
        with pytest.raises(ValueError):
            km.validate_action(action, writing)


def test_action_keys():
    assert km.action_keys("key:ctrl+shift") == ["ctrl", "shift"]
    assert km.action_keys("key:+") == ["+"]


def test_config_pose_maps_merge_with_defaults_and_round_trip(tmp_path):
    cfg = Config.from_dict({"other_poses": {"middle+index": "key:f5"}, "writing_hand": "left",
                            "swap_hands": True, "charset": "th"})
    assert cfg.other_poses["index+middle"] == "key:f5"
    assert cfg.other_poses["fist"] == "key:shift"            # untouched defaults stay
    path = tmp_path / "c.json"
    cfg.save(path)
    again = Config.load(path)
    assert again == cfg


@pytest.mark.parametrize("bad", [{"writing_hand": "middle"}, {"writing_hand": 1},
                                 {"swap_hands": "yes"}, {"charset": "jp"},
                                 {"other_poses": {"index": "pen"}}, {"other_poses": []},
                                 {"writing_poses": {"index": 5}}, {"pose_hold": -1},
                                 {"commit_gap": 0}])
def test_config_rejects_bad_air_values(bad):
    with pytest.raises(ValueError):
        Config.from_dict(bad)


def test_default_maps_are_valid_and_pen_only_on_writing_hand():
    km.parse_keymap(km.WRITING_HAND_DEFAULT, writing=True)
    km.parse_keymap(km.OTHER_HAND_DEFAULT, writing=False)
    assert "pen" not in km.OTHER_HAND_DEFAULT.values()


# --- handedness --------------------------------------------------------------------------
LEFT_PTS = [(100.0, 100.0)] * 21     # image left
RIGHT_PTS = [(500.0, 100.0)] * 21    # image right


def test_mediapipe_labels_are_inverted_for_unmirrored_frames():
    hands = assign_hands([("Left", LEFT_PTS), ("Right", RIGHT_PTS)])
    assert hands["right"] == LEFT_PTS and hands["left"] == RIGHT_PTS


def test_swap_hands_keeps_mediapipe_labels():
    hands = assign_hands([("Left", LEFT_PTS)], swap=True)
    assert list(hands) == ["left"]


@pytest.mark.parametrize("swap", [False, True])
def test_same_label_twice_falls_back_to_position(swap):
    hands = assign_hands([("Left", RIGHT_PTS), ("Left", LEFT_PTS)], swap=swap)
    assert set(hands) == {"left", "right"}
    user_right = LEFT_PTS if not swap else RIGHT_PTS
    assert hands["right"] == user_right


# --- PoseKeys ------------------------------------------------------------------------
def test_posekeys_holds_key_after_delay_and_releases_on_change():
    pk = PoseKeys({"fist": "key:shift"}, hold=0.25)
    assert pk.update("fist", 0.0) == ([], [])
    assert pk.update("fist", 0.2) == ([], [])
    assert pk.update("fist", 0.25) == ([KeyDown("shift")], [])
    assert pk.update("fist", 1.0) == ([], [])                  # stays held, no repeat
    assert pk.update("open", 1.1) == ([KeyUp("shift")], [])
    assert pk.update(None, 1.2) == ([], [])


def test_posekeys_combo_released_in_reverse_order():
    pk = PoseKeys({"thumb": "key:ctrl+shift"}, hold=0.0)
    assert pk.update("thumb", 0.0)[0] == [KeyDown("ctrl"), KeyDown("shift")]
    assert pk.update(None, 0.1)[0] == [KeyUp("shift"), KeyUp("ctrl")]


def test_posekeys_one_shot_fires_once_per_pose():
    pk = PoseKeys({"pinky": "lang"}, hold=0.1)
    events = [e for t in np.arange(0, 1, DT) for e in pk.update("pinky", t)[1]]
    assert events == ["lang"]
    pk.update("open", 1.0)
    assert [e for t in np.arange(1.1, 1.5, DT) for e in pk.update("pinky", t)[1]] == ["lang"]


def test_posekeys_timer_does_not_run_while_disarmed():
    pk = PoseKeys({"pinky": "text:!"}, hold=0.25)
    for t in np.arange(0, 1, DT):
        assert pk.update("pinky", t, armed=False) == ([], [])
    assert pk.update("pinky", 1.1)[1] == []                    # needs a fresh 0.25 s
    assert pk.update("pinky", 1.4)[1] == ["text:!"]


# --- AirControl -------------------------------------------------------------------------
def tip_offset(x, y, name="index"):
    """Offset that puts the index fingertip at user-view (x, y) - user view is mirrored."""
    tx, ty = synth.pose(name)[8]
    return (synth.SIZE[0] - x - tx, y - ty)


def stroke_path(points, n=40):
    pts = np.array(points, float)
    cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    t = np.linspace(0, cum[-1], n)
    return list(zip(np.interp(t, cum, pts[:, 0]), np.interp(t, cum, pts[:, 1])))


class Driver:
    """Feeds AirObservations at 30 fps and collects the commands."""

    def __init__(self, control):
        self.c, self.t, self.out = control, 0.0, []

    def frame(self, right=None, left=None, face=None, n=1):
        for _ in range(n):
            hands = {k: v for k, v in (("right", right), ("left", left)) if v is not None}
            self.out += self.c.update(AirObservation(face, hands), synth.SIZE, self.t)
            self.t += DT
        return self

    def write(self, points, left=None):
        for x, y in stroke_path(points):
            self.frame(right=synth.pose("index", offset=tip_offset(x, y)), left=left)
        return self

    def lift(self, left=None, seconds=1.5):
        return self.frame(right=synth.pose("open"), left=left, n=int(seconds / DT))

    def keys(self):
        return [c for c in self.out if not isinstance(c, Move)]


CIRCLE = [(250 + 60 * np.cos(a), 200 - 60 * np.sin(a))
          for a in np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, 30)]
LINE = [(250, 150), (250, 300)]


def make(cfg=None, rec=None, **kw):
    cfg = cfg or Config()
    return Driver(AirControl(cfg, rec or toy_recognizer(), **kw))


def toy_cfg(**kw):
    return Config(charset="en", **kw)


def toy(**kw):
    """AirControl over the toy recognizer, writing into charset 't'."""
    d = make(toy_cfg(), **kw)
    d.c.charset = "t"
    return d


def test_write_a_letter_types_it_after_the_pause():
    d = toy().write(CIRCLE)
    assert d.keys() == []                              # nothing until the pen has rested
    d.lift(seconds=1.0)
    assert d.keys() == []                              # commit_gap is 1.2 s
    d.lift(seconds=0.3)
    assert d.keys() == [TypeText("o")]
    assert d.c.strokes == [] and "o" in d.c.message


def test_ink_is_kept_in_camera_pixels_for_the_overlay():
    d = toy().write(LINE)
    xs = [x for s in d.c.strokes for x, _ in s]
    assert all(abs(x - (synth.SIZE[0] - 250)) < 3 for x in xs)   # unmirrored camera x


def test_two_strokes_make_one_letter():
    d = toy().write([(200, 150), (300, 250)]).lift(seconds=0.3)
    d.write([(300, 150), (200, 250)]).lift()
    assert d.keys() == [TypeText("x")]


def test_hand_leaving_commits_after_the_pause_too():
    d = toy().write(LINE)
    d.frame(n=45)
    assert d.keys() == [TypeText("l")]


def test_tiny_scribble_is_ignored():
    d = toy().write([(250, 200), (252, 203)]).lift()
    assert d.keys() == [] and "small" in d.c.message


def test_shift_pose_upper_cases_and_is_kept_held():
    d = toy()
    shift = synth.pose("fist")
    d.frame(right=synth.pose("open"), left=shift, n=10)
    assert d.keys() == [KeyDown("shift")]
    d.write(CIRCLE, left=shift).lift(left=shift)
    assert d.keys()[1:] == [KeyUp("shift"), TypeText("O"), KeyDown("shift")]
    d.frame(right=synth.pose("open"), left=synth.pose("open"), n=3)
    assert d.keys()[-1] == KeyUp("shift")


def test_ctrl_pose_plus_written_letter_is_a_shortcut():
    d = toy()
    ctrl = synth.pose("thumb")
    d.frame(right=synth.pose("open"), left=ctrl, n=10)
    d.write([(200, 150), (300, 250)], left=ctrl).lift(seconds=0.3, left=ctrl)
    d.write([(300, 150), (200, 250)], left=ctrl).lift(left=ctrl)
    assert d.keys() == [KeyDown("ctrl"), Tap("x")]


def test_other_hand_keys_and_release_when_hand_leaves():
    d = make(toy_cfg(air_legacy=True))   # split mode: index+middle scrolls instead
    d.frame(right=synth.pose("open"), left=synth.pose("index+middle"), n=15)
    assert d.keys() == [KeyDown("backspace")]
    d.frame(right=synth.pose("open"), n=3)                       # left hand gone
    assert d.keys() == [KeyDown("backspace"), KeyUp("backspace")]


def test_both_hands_can_hold_keys_at_once():
    # Legacy mixed-hand semantics: the writing hand can hold a key too. In
    # split mode (default) the writing hand only captures strokes, so this
    # old behaviour is pinned to air_legacy=True.
    cfg = toy_cfg(writing_poses={"fist": "key:w"}, air_legacy=True)
    d = make(cfg)
    d.frame(right=synth.pose("fist"), left=synth.pose("fist"), n=15)
    assert set(d.keys()) == {KeyDown("w"), KeyDown("shift")}
    assert set(d.c.held_keys) == {"w", "shift"}


def test_language_and_digit_toggles():
    d = make(Config(charset="en"))
    d.frame(left=synth.pose("pinky"), n=15)
    assert d.c.charset == "th" and d.c.language == "th"
    d.frame(left=synth.pose("open"), n=3).frame(left=synth.pose("thumb+index"), n=15)
    assert d.c.charset == "num"
    d.frame(left=synth.pose("open"), n=3).frame(left=synth.pose("thumb+index"), n=15)
    assert d.c.charset == "th"                                   # back to the language
    d.frame(left=synth.pose("open"), n=3).frame(left=synth.pose("pinky"), n=15)
    assert d.c.charset == "en"


def test_fix_replaces_last_letter_with_next_guess():
    d = toy().write(CIRCLE).lift()
    first = d.c.last.candidates
    d.frame(right=synth.pose("open"), left=synth.pose("thumb+index+middle"), n=15)
    assert d.keys() == [TypeText("o"), Tap("backspace"), TypeText(first[1])]
    d.frame(left=synth.pose("open"), n=3).frame(left=synth.pose("thumb+index+middle"), n=15)
    assert d.keys()[-2:] == [Tap("backspace"), TypeText(first[2])]


def test_fix_does_nothing_after_another_key():
    d = toy().write(CIRCLE).lift()
    d.frame(left=synth.pose("index"), n=15).frame(left=synth.pose("open"), n=3)   # space
    d.frame(left=synth.pose("thumb+index+middle"), n=15)
    assert Tap("backspace") not in d.keys()


def test_writing_hand_punctuation_only_without_pending_ink():
    d = toy()
    d.frame(right=synth.pose("index+middle"), n=15)
    assert d.keys() == [TypeText(".")]
    d2 = toy().write(LINE)
    d2.frame(right=synth.pose("index+middle"), n=45)              # pen-up pose mid-letter
    assert d2.keys() == [TypeText("l")]                           # letter only
    d2.frame(right=synth.pose("index+middle"), n=45)
    assert d2.keys() == [TypeText("l")]                           # still: the pose must change
    d2.frame(right=synth.pose("open"), n=3).frame(right=synth.pose("index+middle"), n=15)
    assert d2.keys() == [TypeText("l"), TypeText(".")]


def test_punctuation_with_shift_held_is_typed_exactly():
    d = toy()
    d.frame(left=synth.pose("fist"), right=synth.pose("open"), n=10)
    d.frame(left=synth.pose("fist"), right=synth.pose("index+middle"), n=15)
    assert d.keys() == [KeyDown("shift"), KeyUp("shift"), TypeText("."), KeyDown("shift")]


def test_left_handed_writer():
    cfg = toy_cfg(writing_hand="left")
    d = make(cfg)
    d.c.charset = "t"
    for x, y in stroke_path(LINE):
        d.frame(left=synth.pose("index", offset=tip_offset(x, y)))
    d.frame(left=synth.pose("open"), right=synth.pose("open"), n=45)
    assert d.keys() == [TypeText("l")]
    d.frame(right=synth.pose("fist"), n=15)                      # right hand is now the key hand
    assert d.keys()[-1] == KeyDown("shift")


def test_face_moves_the_mouse_in_air_mode():
    d = make(Config(air_legacy=True)).frame(face=synth.face(), n=19)   # legacy: face cursor
    assert not any(isinstance(c, Move) for c in d.out)
    d.frame(face=synth.face(), n=3)
    assert any(isinstance(c, Move) for c in d.out)


def test_split_mouse_hand_drives_cursor_face_does_not():
    """Split default (user spec): the mouse HAND moves the cursor; the face
    only feeds the wheel, so face frames alone emit no Move at all."""
    d = make(toy_cfg())
    d.frame(face=synth.face(), n=25)                       # calibrated, then still ahead
    assert not any(isinstance(c, Move) for c in d.out)
    d.frame(left=synth.pose("open", offset=(-150, -100)), n=3)   # mouse hand appears
    moves = [c for c in d.out if isinstance(c, Move)]
    assert moves
    first = moves[-1]
    d.frame(left=synth.pose("open", offset=(50, -100)), n=3)     # hand moved image-right
    right = [c for c in d.out if isinstance(c, Move)][-1]
    assert right.x < first.x                                      # cursor follows mirrored
    d.frame(left=synth.pose("open", offset=(50, 80)), n=3)       # hand moved down
    down = [c for c in d.out if isinstance(c, Move)][-1]
    assert down.y > right.y
    n_moves = len([c for c in d.out if isinstance(c, Move)])
    d.frame(right=synth.pose("index"), n=3)                       # writing hand only
    assert len([c for c in d.out if isinstance(c, Move)]) == n_moves


def test_split_face_cursor_restored_when_hand_cursor_disabled():
    d = make(Config(air_hand_cursor=False))
    d.frame(face=synth.face(), n=25)
    assert any(isinstance(c, Move) for c in d.out)


def test_split_mouse_hand_index_middle_scrolls():
    """Split scroll: hold index+middle on the mouse hand, move up/down -
    hand mode's gesture. The pose's key (default Backspace) is suppressed."""
    from gesturectl.commands import Scroll
    d = toy()
    d.frame(right=synth.pose("open"), left=synth.pose("index+middle"), n=12)
    assert not any(isinstance(c, Scroll) for c in d.out)
    assert not any(isinstance(c, KeyDown) for c in d.out)      # no Backspace in split
    d.frame(right=synth.pose("open"), left=synth.pose("index+middle", offset=(0, -60)), n=4)
    scrolls = [c for c in d.out if isinstance(c, Scroll)]
    assert scrolls and scrolls[-1].dy == 1                     # hand up = scroll up
    d.frame(right=synth.pose("open"), left=synth.pose("index+middle", offset=(0, 60)), n=4)
    scrolls = [c for c in d.out if isinstance(c, Scroll)]
    assert scrolls[-1].dy == -1                                # hand down = scroll down
    d.frame(right=synth.pose("open"), left=synth.pose("open"), n=6)          # leave pose
    d.frame(right=synth.pose("open"), left=synth.pose("index+middle", offset=(0, -60)), n=10)
    settled = len([c for c in d.out if isinstance(c, Scroll)])   # re-entry may scroll once
    d.frame(right=synth.pose("open"), left=synth.pose("index+middle", offset=(0, -60)), n=5)
    assert len([c for c in d.out if isinstance(c, Scroll)]) == settled  # held still: no scroll


def test_finish_releases_everything_and_drops_ink():
    d = toy()
    d.frame(left=synth.pose("fist"), right=synth.pose("open"), n=10)
    d.write(LINE, left=synth.pose("fist"))
    assert d.c.finish() == [KeyUp("shift")]
    assert d.c.strokes == [] and d.c.held_keys == []


def test_teach_mode_learns_instead_of_typing():
    taught = []
    d = toy(teach="v", on_teach=lambda cs, ch, cloud: taught.append((cs, ch, cloud.shape)))
    assert "v" in d.c.message
    d.write([(200, 150), (250, 250), (300, 150)]).lift()
    assert d.keys() == []
    assert taught == [("t", "v", (N_POINTS, 2))]
    assert "v" in d.c.recognizer.labels("t")
    d.write([(200, 150), (250, 250), (300, 150)]).lift()
    assert d.keys() == [TypeText("v")]


def test_teaching_a_digit_from_the_letter_set_files_it_under_num():
    taught = []
    d = make(Config(charset="en"), Recognizer(), teach="7",
             on_teach=lambda cs, ch, cloud: taught.append((cs, ch)))
    d.write([(200, 150), (260, 150), (220, 240)]).lift()
    assert taught == [("num", "7")]


@pytest.mark.parametrize("charset, shape, expected", [
    ("en", [(0, 0), (60, 0), (0, 80), (60, 80)], "z"),
    ("en", [(0, 0), (30, 80), (60, 0)], "v"),
    ("en", [(0, 0), (15, 80), (30, 30), (45, 80), (60, 0)], "w"),
    ("num", [(0, 0), (60, 0), (20, 90)], "7"),
])
def test_shipped_templates_read_simple_finger_paths(charset, shape, expected):
    """Sharp synthetic paths; real accuracy is measured on real handwriting
    (tools/build_uji_templates.py), where people write 'w' rounded, so 'w' may come second."""
    d = make(Config(charset=charset), load_recognizer())
    d.write([(200 + x, 150 + y) for x, y in shape]).lift()
    assert len(d.keys()) == 1 and expected in d.c.last.candidates


# --- split hands, face wheel, legacy mode ------------------------------------------------
def prime_face(d, n=30):
    """Open-eyes frames: HeadMouse/FaceWheel learn baselines + the neutral pose."""
    return d.frame(face=synth.face(), n=n)


def arm_wheel(d, eye="right", n=20):
    """Wink one subject eye with the mouth open, past wheel_hold (0.45 s)."""
    wink = {"left_open": False} if eye == "left" else {"right_open": False}
    return d.frame(face=synth.face(mouth_open=True, **wink), n=n)


def test_face_wheel_landmark_metrics_on_synthetic_faces():
    open_face = synth.face()
    shut = synth.face(left_open=False, right_open=False, mouth_open=True)
    assert face_width(open_face) == 120.0
    ear_l, ear_r = eye_aspect_ratios(open_face)
    assert (ear_l, ear_r) == pytest.approx((0.30, 0.30))
    ear_l, ear_r = eye_aspect_ratios(shut)
    assert (ear_l, ear_r) == pytest.approx((0.05, 0.05))
    assert mouth_height_ratio(open_face) == pytest.approx(2 / 120)
    assert mouth_height_ratio(shut) == pytest.approx(24 / 120)


def test_segment_index_centres_and_clamps():
    assert segment_index(0.0, 7, 0.15) == 3
    assert segment_index(-0.15, 7, 0.15) == 0
    assert segment_index(0.15, 7, 0.15) == 6
    assert segment_index(-10.0, 7, 0.15) == 0      # far past the range: clamps, never wraps
    assert segment_index(10.0, 7, 0.15) == 6
    assert segment_index(0.3, 1, 0.15) == 0


def test_face_wheel_standalone_activate_select_confirm():
    w = FaceWheel(Config())
    t = 0.0
    for _ in range(30):                            # learn baselines + neutral
        assert w.update(synth.face(), t) == []
        t += DT
    for _ in range(20):                            # wink subject-right + mouth open
        assert w.update(synth.face(right_open=False, mouth_open=True), t) == []
        t += DT
    assert w.state is not None and w.state.selected_key == "backspace"   # neutral = middle
    cmds = []
    for _ in range(20):                            # swapped wink confirms, yaw supplied
        cmds += w.update(synth.face(left_open=False), t, yaw=0.5)
        t += DT
    assert cmds == [Tap("end")]
    assert w.state is None


def test_wheel_activate_yaw_select_then_swapped_wink_taps_key():
    d = toy()
    prime_face(d)
    arm_wheel(d)
    assert d.c.wheel.state is not None
    assert not any(isinstance(c, (Click, Tap)) for c in d.out)   # the arming wink must not click
    # nose +x pixels = user turned LEFT = first key; nose -x = RIGHT = last key
    d.frame(face=synth.face(nose=(60.0, 0.0)), n=20)
    assert d.c.wheel.state.selected_key == "tab"
    d.frame(face=synth.face(), n=60)
    assert d.c.wheel.state.selected_key == "backspace"
    d.frame(face=synth.face(nose=(-60.0, 0.0)), n=20)
    assert d.c.wheel.state.selected_key == "end"
    # Close the OTHER eye to confirm, keeping the head turned (selection is
    # the live yaw at the confirm moment, settled after the hold).
    d.frame(face=synth.face(left_open=False, nose=(-60.0, 0.0)), n=20)
    assert d.keys() == [Tap("end")]
    assert d.c.wheel.state is None


def test_normal_blink_talking_and_plain_wink_never_arm_the_wheel():
    d = toy()
    prime_face(d)
    # Blink: BOTH eyes close (even with the mouth open) - fails the one-eye rule.
    d.frame(face=synth.face(left_open=False, right_open=False, mouth_open=True), n=12)
    d.frame(face=synth.face(mouth_open=True), n=5)
    assert d.c.wheel.state is None
    # Talking: mouth flaps open/closed with both eyes open.
    for i in range(30):
        d.frame(face=synth.face(mouth_open=(i % 3 == 0)))
    assert d.c.wheel.state is None
    # Plain wink, mouth closed: the old wink click may fire, the wheel must not.
    d.frame(face=synth.face(right_open=False), n=20)
    assert d.c.wheel.state is None
    assert not any(isinstance(c, Tap) for c in d.out)


def test_face_lost_exits_wheel_without_firing_and_squeeze_cancels():
    d = toy()
    prime_face(d)
    arm_wheel(d)
    assert d.c.wheel.state is not None
    d.frame(face=None, n=3)
    assert d.c.wheel.state is None and not any(isinstance(c, Tap) for c in d.out)

    d2 = toy()
    prime_face(d2)
    arm_wheel(d2)
    d2.frame(face=synth.face(left_open=False, right_open=False), n=25)   # both-eye squeeze
    assert d2.c.wheel.state is None and not any(isinstance(c, Tap) for c in d2.out)


def test_split_mouse_hand_holds_keys_writing_hand_only_writes():
    d = toy()
    assert (d.c.mouse_side, d.c.writing_side) == ("left", "right")   # split defaults
    shift = synth.pose("fist")                                       # mouse-hand pose map
    d.frame(right=synth.pose("open"), left=shift, n=10)
    assert d.keys() == [KeyDown("shift")]
    d.write(CIRCLE, left=shift).lift(left=shift)
    assert d.keys()[1:] == [KeyUp("shift"), TypeText("O"), KeyDown("shift")]

    cfg = toy_cfg(writing_poses={"fist": "key:w"}, air_legacy=False)
    d2 = make(cfg)
    d2.frame(right=synth.pose("fist"), left=synth.pose("open"), n=15)
    assert KeyDown("w") not in d2.keys()        # writing hand: key actions ignored in split


def test_split_pinch_mouse_hand_both_present_and_solo_fallback():
    # Both hands up: writing-hand pinch does nothing, mouse-hand pinch clicks left.
    d = toy()
    d.frame(right=synth.pinch_index(), left=synth.pose("open"), n=20)
    assert not any(isinstance(c, MouseDown) for c in d.out)
    d.frame(right=synth.pose("open"), left=synth.pinch_index(), n=20)
    assert MouseDown("left") in d.keys()
    d.frame(right=synth.pose("open"), left=synth.pose("open"), n=5)
    assert MouseUp("left") in d.keys()

    # One hand only: pinch meaning follows WHICH hand (mouse = left always,
    # writing alone = right) - never how many hands are visible.
    solo_r = toy()
    solo_r.frame(right=synth.pinch_index(), n=20)
    assert solo_r.keys() == [MouseDown("right")]
    solo_l = toy()
    solo_l.frame(left=synth.pinch_index(), n=20)
    assert solo_l.keys() == [MouseDown("left")]
    solo_l.frame(left=synth.pose("open"), n=5)
    assert solo_l.keys()[-1] == MouseUp("left")


def test_legacy_mode_old_hands_and_no_wheel():
    d = make(toy_cfg(air_legacy=True))
    d.c.charset = "t"
    assert d.c.wheel is None and d.c.wheel_state is None
    # Old mixed semantics: writing-hand pinch (other hand present) = left click.
    d.frame(right=synth.pinch_index(), left=synth.pose("open"), n=20)
    assert MouseDown("left") in d.keys()
    d.frame(right=synth.pose("open"), left=synth.pose("open"), n=5)
    # The wheel arming pose must never produce a wheel (or a Tap) in legacy.
    d2 = make(toy_cfg(air_legacy=True))
    prime_face(d2)
    arm_wheel(d2, n=25)
    assert d2.c.wheel_state is None
    assert not any(isinstance(c, Tap) for c in d2.out)


@pytest.mark.parametrize("keys", [["ctrl"], ["tab", "alt"], ["shift"], ["cmd"],
                                  ["tab", "tab"], ["hyper"], [], ["tab", "ctrl+c"]])
def test_face_wheel_keys_reject_modifiers_and_bad_keys(keys):
    with pytest.raises(ValueError):
        Config.from_dict({"face_wheel_keys": keys})


def test_face_wheel_keys_must_be_a_list_and_defaults_are_modifier_free():
    with pytest.raises(ValueError):
        Config.from_dict({"face_wheel_keys": "tab"})
    cfg = Config()
    assert cfg.face_wheel_keys == ["tab", "esc", "delete", "backspace", "f5", "home", "end"]
    assert Config.from_dict({"face_wheel_keys": ["f5", "home"]}).face_wheel_keys == ["f5", "home"]


@pytest.mark.parametrize("bad", ["middle", 1, ""])
def test_air_mouse_hand_is_validated(bad):
    with pytest.raises(ValueError):
        Config.from_dict({"air_mouse_hand": bad})


def test_air_mouse_hand_colliding_with_writing_hand_falls_back_to_opposite():
    c = AirControl(Config(writing_hand="left"), toy_recognizer())
    assert (c.writing_side, c.mouse_side) == ("left", "right")   # writing wins


def test_overlay_draws_wheel_only_when_given_and_active():
    from gesturectl import overlay
    frame = np.zeros((480, 640, 3), np.uint8)
    plain = overlay.draw(frame.copy(), [], [])
    wheel = WheelState(tuple(Config().face_wheel_keys), 3)
    drawn = overlay.draw(frame.copy(), [], [], wheel=wheel)
    assert drawn.shape == plain.shape
    assert np.any(drawn != plain)
    assert drawn[240 + 70, 320].tolist() != plain[240 + 70, 320].tolist()   # selected segment
    inactive = overlay.draw(frame.copy(), [], [], wheel=WheelState(wheel.keys, 3, active=False))
    assert np.array_equal(inactive, plain)


def test_pipeline_air_result_carries_wheel_state():
    frames = [AirObservation(synth.face(), {}) for _ in range(30)]
    frames += [AirObservation(synth.face(right_open=False, mouth_open=True), {}) for _ in range(20)]
    cfg = Config()
    pipe = Pipeline("air", FakeAirDetector(frames), Executor(RecordingBackend(), (640, 480), cfg),
                    cfg, control=AirControl(cfg, toy_recognizer()))
    frame = np.zeros((480, 640, 3), np.uint8)
    res = None
    for i in range(len(frames)):
        res = pipe.process(frame, i * DT)
    assert res.wheel is not None and res.wheel.selected_key in cfg.face_wheel_keys


# --- executor and pipeline ------------------------------------------------------------
def test_executor_never_double_presses_and_releases_all_on_stop():
    b = RecordingBackend()
    ex = Executor(b, (100, 100), Config())
    ex.execute_all([KeyDown("shift"), KeyDown("shift"), KeyDown("ctrl"), Tap("c"),
                    TypeText("ก"), KeyUp("w")], 0)
    assert b.calls == [("key_down", "shift"), ("key_down", "ctrl"), ("tap", "c"), ("type", "ก")]
    ex.safe_stop()
    assert b.calls[-2:] == [("key_up", "ctrl"), ("key_up", "shift")]
    assert ex.held_keys == []


class FakeAirDetector:
    def __init__(self, frames):
        self.frames = iter(frames)

    def detect(self, frame, t):
        return next(self.frames)


def test_pipeline_air_returns_ink_and_pause_releases_keys():
    frames = [AirObservation(hands={"left": synth.pose("fist"),
                                    "right": synth.pose("index", offset=(i * 3, 0))})
              for i in range(20)]
    b = RecordingBackend()
    cfg = Config()
    pipe = Pipeline("air", FakeAirDetector(frames), Executor(b, (100, 100), cfg), cfg,
                    control=AirControl(cfg, toy_recognizer()))
    frame = np.zeros((480, 640, 3), np.uint8)
    res = None
    for i in range(20):
        res = pipe.process(frame, i * DT)
    assert res.ink and len(res.points) == 42
    assert ("key_down", "shift") in b.calls
    pipe.set_paused(True)
    assert b.calls[-1] == ("key_up", "shift")
    assert pipe.control.strokes == []


# --- real MediaPipe on its sample photos ------------------------------------------------
@needs_models
@needs_assets
@pytest.mark.parametrize("photo, pose", [("fist", "fist"), ("pointing_up", "index"),
                                         ("victory", "index+middle"), ("thumb_up", "thumb")])
def test_real_photo_poses(photo, pose):
    import cv2
    from gesturectl.detector import AirDetector
    with AirDetector(ROOT / "models") as det:          # fresh detector: no tracking across photos
        obs = det.detect(cv2.imread(str(ASSETS / f"{photo}.jpg")), 0.0)
    assert len(obs.hands) == 1
    (points,) = obs.hands.values()
    assert classify_pose(points, Config().thumb_out) == pose


@needs_models
@needs_assets
def test_real_photo_face_in_air_detector():
    import cv2
    from gesturectl.detector import AirDetector
    with AirDetector(ROOT / "models") as det:
        obs = det.detect(cv2.imread(str(ASSETS / "portrait.jpg")), 0.0)
    assert obs.face is not None and len(obs.face) == 478


# --- command line ------------------------------------------------------------------------
def run_main(*args):
    return subprocess.run([sys.executable, str(ROOT / "main.py"), *args],
                          capture_output=True, text=True, timeout=60)


def test_cli_lists_air_mode():
    r = run_main("--help")
    assert r.returncode == 0 and "air" in r.stdout and "--teach" in r.stdout


def test_cli_teach_outside_air_mode_is_a_config_error():
    r = run_main("hand", "--teach", "a")
    assert r.returncode == 2 and "air mode" in r.stderr
