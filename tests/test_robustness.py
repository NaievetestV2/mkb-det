"""Fixes after the first real use (bug report 2026-12-09): distance, hand sides,
pose stability, head direction, clicks, recording. Synthetic landmarks unless a
test says it uses the MediaPipe sample photos."""
import json
import math
import subprocess
import sys

import numpy as np
import pytest

import synth
from conftest import ASSETS, ROOT, needs_assets, needs_models
from gesturectl.commands import Click, MouseDown, MouseUp, Move
from gesturectl.config import Config
from gesturectl.detector import (AirObservation, FaceRegion, HandSides, SearchRegion,
                                 face_width, pick_face)
from gesturectl.hand_pose import PoseTracker
from gesturectl.head import HeadMouse, head_angles
from gesturectl.recording import Recorder, read

DT = 1 / 30
MODELS = ROOT / "models"


# --- poses -------------------------------------------------------------------------------
def flat3d(pts):
    return [(x / 1000, y / 1000, 0.0) for x, y in pts]


@needs_models
@needs_assets
@pytest.mark.parametrize("photo, pose", [("pointing_up", "index"), ("victory", "index+middle"),
                                         ("fist", "fist"), ("thumb_up", "thumb")])
def test_3d_pose_on_sample_photos(photo, pose):
    """Uses the OpenCV engine's 3D points (runs on any CPU)."""
    import cv2
    from gesturectl.cv_landmarks import HandTracker
    hand = HandTracker(MODELS / "hand_landmarker.task").process(
        cv2.cvtColor(cv2.imread(str(ASSETS / f"{photo}.jpg")), cv2.COLOR_BGR2RGB))[0]
    assert PoseTracker().update(hand.points.tolist(), hand.world.tolist()) == pose


def test_one_odd_frame_does_not_change_the_pose():
    t = PoseTracker()
    fist, point = synth.pose("fist"), synth.pose("index")
    for _ in range(5):
        t.update(fist, flat3d(fist))
    assert t.update(point, flat3d(point)) == "fist"           # 1 of 5 votes
    assert t.update(fist, flat3d(fist)) == "fist"
    for _ in range(3):
        pose = t.update(point, flat3d(point))
    assert pose == "index"                                     # 3 of 5 votes


def bent_index(curl_deg):
    """Hand with the index finger bent by curl_deg in total at PIP and DIP (2 equal bends)."""
    pts = synth.hand(index=True, thumb=False)
    x0, y0 = pts[5]
    ang, step = -math.pi / 2 + math.radians(18.4), math.radians((curl_deg - 18.4) / 2)
    x, y = x0, y0
    # MCP -> PIP straight on from the wrist->MCP line, then bend twice
    out = [(x0, y0)]
    for i, length in enumerate((35, 25, 20)):
        if i > 0:
            ang += step
        x, y = x + length * math.cos(ang), y + length * math.sin(ang)
        out.append((x, y))
    pts[5:9] = out
    return pts


def index_with_curl(target):
    """bent_index() whose measured total curl is `target` degrees (found by bisection)."""
    from gesturectl.hand_pose import FINGER_CHAINS, finger_curl
    lo, hi = 0.0, 300.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if finger_curl(flat3d(bent_index(mid)), FINGER_CHAINS["index"]) < target:
            lo = mid
        else:
            hi = mid
    return bent_index(lo)


def test_finger_state_has_hysteresis():
    from gesturectl.hand_pose import FINGER_CHAINS, finger_curl
    t = PoseTracker(window=1, need=1)
    straight, mid = index_with_curl(40), index_with_curl(115)
    assert finger_curl(flat3d(mid), FINGER_CHAINS["index"]) == pytest.approx(115, abs=1)
    assert t.update(straight, flat3d(straight)) == "index"
    assert t.update(mid, flat3d(mid)) == "index"               # 115 < 130: stays extended
    t2 = PoseTracker(window=1, need=1)
    curled = index_with_curl(200)
    t2.update(curled, flat3d(curled))
    assert t2.update(mid, flat3d(mid)) == "fist"               # 115 > 95: stays curled


def pinch_hand():
    pts = synth.hand(middle=True, ring=True, pinky=True)
    pts[5:9] = bent_index(110)[5:9]
    pts[4] = (pts[8][0] + 5, pts[8][1] + 5)                   # thumb tip on the index tip
    return pts


def test_pinch_is_its_own_pose_but_a_fist_is_not_a_pinch():
    p = pinch_hand()
    assert PoseTracker().update(p, flat3d(p)) == "pinch"
    f = synth.pose("fist")
    f[4] = (f[8][0] + 3, f[8][1] + 3)                          # thumb over the curled index
    assert PoseTracker().update(f, flat3d(f)) == "fist"


@needs_models
@needs_assets
def test_fist_photo_is_not_a_pinch():
    import cv2
    from gesturectl.cv_landmarks import HandTracker
    hand = HandTracker(MODELS / "hand_landmarker.task").process(
        cv2.cvtColor(cv2.imread(str(ASSETS / "fist.jpg")), cv2.COLOR_BGR2RGB))[0]
    assert PoseTracker().update(hand.points.tolist(), hand.world.tolist()) == "fist"


# --- which hand is which ------------------------------------------------------------------
def hand_at(x):
    return synth.pose("open", offset=(x - 320, 0))


def test_two_hands_are_sided_by_position_whatever_the_labels():
    s = HandSides()
    # unmirrored image: the user's right hand is further left in the image
    for labels in (("Left", "Left"), ("Right", "Left"), ("Left", "Right")):
        sides = s.assign([(labels[0], hand_at(150)), (labels[1], hand_at(500))])
        assert sides == ["right", "left"]
    assert HandSides(swap=True).assign([("Left", hand_at(150)), ("Left", hand_at(500))]) == \
        ["left", "right"]


def test_one_hand_uses_the_side_of_the_face_then_keeps_its_side():
    s = HandSides()
    face = synth.face()                                        # nose at x = 320, 120 px wide
    assert s.assign([("Left", hand_at(500))], face) == ["left"]          # label says right
    assert s.assign([("Left", hand_at(470))], face) == ["left"]          # tracked: same hand
    s2 = HandSides()
    assert s2.assign([("Right", hand_at(130))], face) == ["right"]
    for x in range(180, 400, 50):                              # moves across the middle
        assert s2.assign([("Right", hand_at(x))], None) == ["right"]


def test_hand_in_front_of_the_face_falls_back_to_the_label():
    assert HandSides().assign([("Left", hand_at(330))], synth.face()) == ["right"]


def test_hands_with_almost_the_same_x_keep_their_sides():
    """Gamepad pose, one hand higher than the other: their x order jitters from frame to
    frame, but the sides must not flip (the right hand would drive the left stick)."""
    s = HandSides()
    right = synth.pose("open", offset=(-18, 160))      # user's right: image left, lower
    left = synth.pose("open", offset=(18, -160))       # ... and the left hand, higher
    assert s.assign([("Left", right), ("Right", left)]) == ["right", "left"]
    right2 = synth.pose("open", offset=(10, 160))      # jitter: the x order flips
    left2 = synth.pose("open", offset=(-10, -160))
    assert s.assign([("Left", right2), ("Right", left2)]) == ["right", "left"]


def test_one_hand_keeps_its_side_when_both_were_near():
    """One hand drops out for a frame while both were in front of the face: the side
    comes from last frame's position, not from the model's label (right about half)."""
    s = HandSides()
    face = synth.face()                                # nose at x = 320
    right = synth.pose("open", offset=(-40, 120))      # in front of the face, slightly left
    left = synth.pose("open", offset=(40, 120))
    assert s.assign([("Left", right), ("Right", left)], face) == ["right", "left"]
    assert s.assign([("Right", right)], face) == ["right"]   # its label says "Right" = wrong


def test_never_two_hands_on_one_side():
    from gesturectl.detector import _observation
    obs = _observation(None, [("Left", hand_at(150)), ("Left", hand_at(500))],
                       [None, None], HandSides())
    assert set(obs.hands) == {"left", "right"} and obs.world == {}


# --- search regions -------------------------------------------------------------------------
def scaled_face(scale, dx=0.0, dy=0.0):
    return [(320 + (x - 320) * scale + dx, 240 + (y - 240) * scale + dy) for x, y in synth.face()]


def test_hand_search_zooms_in_only_when_the_face_is_small():
    r = SearchRegion()
    assert r.update(synth.face(), (640, 480)) is None          # 120 px face: whole image
    box = r.update(scaled_face(0.3), (640, 480))               # 36 px face (far away)
    assert box is not None and box[2] - box[0] < 640 * 0.75
    assert r.update(scaled_face(0.3, dx=10), (640, 480)) == box    # small move: same box
    assert r.update(scaled_face(0.3, dx=100), (640, 480)) != box


def test_face_search_cycles_tiles_then_keeps_the_one_that_found_it():
    r = FaceRegion()
    size = (1280, 720)
    assert r.current(size) is None
    seen = []
    for _ in range(len(r.tiles)):
        r.update(None, size)
        seen.append(r.current(size))
    assert set(seen) == set(r.tiles) and len(r.tiles) == 10
    tile = (460, 360, 820, 720)
    r.box = tile
    face = [(640 + (x - 320) * 0.4, 540 + (y - 240) * 0.4) for x, y in synth.face()]
    r.update(face, size)
    assert r.box == tile                                       # face well inside: keep


def test_face_search_stays_two_frames_after_moving():
    r = FaceRegion()
    r.current((1280, 720))
    face = [(470 + (x - 320) * 0.4, 380 + (y - 240) * 0.4) for x, y in synth.face()]
    r.box = (460, 360, 820, 720)                               # face at the tile's corner
    r.update(face, (1280, 720))
    moved = r.box
    assert moved not in r.tiles
    r.update(None, (1280, 720))
    r.update(None, (1280, 720))
    assert r.box == moved                                      # MediaPipe gets time to re-detect
    r.update(None, (1280, 720))
    assert r.box != moved


def test_the_biggest_face_in_frame_is_the_one_tracked():
    """A second person in the room must not steal the tracking: the user sits closest,
    so their face is the biggest (MediaPipe's own pick flickered frame by frame and the
    view jumped between the two head angles)."""
    user = scaled_face(1.0, dx=-150)                    # close to the camera
    someone_else = scaled_face(0.2, dx=200)             # further away
    assert pick_face([someone_else, user]) is user
    assert pick_face([user, someone_else]) is user
    assert pick_face([someone_else]) is someone_else
    assert pick_face([]) is None


@needs_models
@needs_assets
def test_far_away_user_is_found_with_zoom_and_lost_without():
    """Real photo shrunk into a 1280x720 frame (face 67 px wide), OpenCV engine."""
    import cv2
    from gesturectl.detector import CvAirDetector
    small = cv2.resize(cv2.imread(str(ASSETS / "portrait.jpg")), None, fx=0.35, fy=0.35,
                       interpolation=cv2.INTER_AREA)
    canvas = np.full((720, 1280, 3), 90, np.uint8)
    h, w = small.shape[:2]
    canvas[700 - h:700, 500:500 + w] = small
    for zoom, expect in ((False, False), (True, True)):
        d = CvAirDetector(MODELS, zoom=zoom)
        for i in range(15):
            obs = d.detect(canvas, i * DT)
        assert (obs.face is not None) is expect
        if zoom:
            assert len(obs.hands) == 1 and 60 < face_width(obs.face) < 75


# --- head direction ----------------------------------------------------------------------------
def transform(pts, scale=1.0, shift=(0.0, 0.0), roll_deg=0.0):
    a = math.radians(roll_deg)
    c, s = math.cos(a), math.sin(a)
    return [(320 + ((x - 320) * c - (y - 240) * s) * scale + shift[0],
             240 + ((x - 320) * s + (y - 240) * c) * scale + shift[1]) for x, y in pts]


def test_head_direction_ignores_distance_position_and_tilt():
    turned = synth.face(nose=(-24, 12))
    ref = head_angles(turned)
    assert ref[0] == pytest.approx(0.2) and ref[1] > 0        # user's right, looking down
    for kw in ({"scale": 0.3}, {"scale": 2.0}, {"shift": (200, -100)}, {"roll_deg": 20}):
        assert head_angles(transform(turned, **kw)) == pytest.approx(ref, abs=1e-9)


class FaceDriver:
    def __init__(self, cfg=None):
        self.m, self.t, self.out = HeadMouse(cfg or Config()), 0.0, []

    def frame(self, face, n=1):
        for _ in range(n):
            self.out += self.m.update(face, synth.SIZE, self.t)
            self.t += DT
        return self

    def moves(self):
        return [c for c in self.out if isinstance(c, Move)]


def test_head_mouse_calibrates_then_maps_turns_to_screen_edges():
    cfg = Config()
    d = FaceDriver(cfg).frame(synth.face(), n=25)
    assert d.moves()[-1].x == pytest.approx(0.5) and d.moves()[-1].y == pytest.approx(0.5)
    d.frame(synth.face(nose=(-cfg.head_range_x * 120, 0)), n=30)   # full turn to the right
    assert d.moves()[-1].x == pytest.approx(1.0, abs=0.01)
    d.frame(synth.face(nose=(cfg.head_range_x * 60, 0)), n=30)     # half turn to the left
    assert d.moves()[-1].x == pytest.approx(0.25, abs=0.01)


def test_head_mouse_same_cursor_near_and_far():
    a = FaceDriver().frame(synth.face(), n=25).frame(synth.face(nose=(-9, 0)), n=30)
    far = [transform(synth.face(), scale=0.3)]
    b = FaceDriver().frame(far[0], n=25).frame(transform(synth.face(nose=(-9, 0)), scale=0.3), n=30)
    assert a.moves()[-1].x == pytest.approx(b.moves()[-1].x, abs=1e-6)


def low_ear_face(left=True, right=True):
    """A face whose open eyes read only EAR 0.15 (camera below the face): the fixed
    0.18 threshold of face mode would call them closed all the time."""
    f = synth.face(left_open=left, right_open=right)
    from gesturectl.geometry import L_EYE, R_EYE
    for idx, is_open in ((L_EYE, left), (R_EYE, right)):
        p1, p2, p3, p4, p5, p6 = idx
        cy = f[p1][1]
        h = 3.0 if is_open else 1.0
        for top, bottom in ((p2, p6), (p3, p5)):
            f[top] = (f[top][0], cy - h)
            f[bottom] = (f[bottom][0], cy + h)
    return f


def test_wink_click_adapts_to_the_users_own_eyes():
    d = FaceDriver().frame(low_ear_face(), n=40)
    assert not any(isinstance(c, Click) for c in d.out)       # open eyes are not a wink
    d.frame(low_ear_face(left=False), n=15)
    assert [c for c in d.out if isinstance(c, Click)] == [Click("left")]
    d.frame(low_ear_face(), n=5).frame(low_ear_face(right=False), n=15)
    assert [c for c in d.out if isinstance(c, Click)][-1] == Click("right")


def test_blink_is_not_a_click_and_cursor_freezes_while_winking():
    d = FaceDriver().frame(low_ear_face(), n=40)
    d.frame(low_ear_face(left=False, right=False), n=15)
    assert not any(isinstance(c, Click) for c in d.out)
    n = len(d.moves())
    d.frame(low_ear_face(left=False), n=5)
    assert len(d.moves()) == n


# --- air mode pinch clicks ---------------------------------------------------------------------
def test_air_pinch_clicks_by_hand_mouse_left_writing_solo_right():
    from gesturectl.air_control import AirControl
    from gesturectl.recognizer import Recognizer
    c = AirControl(Config(), Recognizer())
    t, out = 0.0, []
    p = pinch_hand()
    for _ in range(15):
        out += c.update(AirObservation(None, {"right": p}, {"right": flat3d(p)}), synth.SIZE, t)
        t += DT
    # split pinch follows WHICH hand pinches (writing hand solo = right
    # button; mouse hand = left); Move commands filtered out (the mouse
    # hand drives the cursor in split mode now)
    clicks = lambda cmds: [c for c in cmds if not isinstance(c, Move)]
    assert clicks(out) == [MouseDown("right")]
    for _ in range(4):
        out += c.update(AirObservation(None, {"right": synth.pose("open")}), synth.SIZE, t)
        t += DT
    assert clicks(out)[-1] == MouseUp("right")
    for _ in range(15):
        out += c.update(AirObservation(None, {"left": p}, {"left": flat3d(p)}), synth.SIZE, t)
        t += DT
    assert clicks(out)[-1] == MouseDown("left")
    assert c.finish()[0] == MouseUp("left")


# --- recording ------------------------------------------------------------------------------------
def test_recording_round_trip_and_replay_tool(tmp_path):
    path = tmp_path / "s.jsonl"
    rec = Recorder(path)
    obs = AirObservation(synth.face(), {"right": synth.pose("fist")},
                         {"right": flat3d(synth.pose("fist"))})
    for i in range(20):
        rec.write(i * DT, synth.SIZE, obs if i else None)
    rec.close()
    frames = list(read(path))
    assert len(frames) == 20 and frames[0][2].face is None
    t, size, back = frames[1]
    assert size == synth.SIZE and back.hands["right"][0] == pytest.approx(obs.hands["right"][0])
    assert json.loads(path.read_text().splitlines()[1])["world"]["right"][0][2] == 0.0
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "replay.py"), str(path),
                        "--mode", "game"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "MouseDown(button='left')" in r.stdout and "20 frames: face in 19" in r.stdout


def test_cli_record_needs_a_two_hand_mode():
    r = subprocess.run([sys.executable, str(ROOT / "main.py"), "hand", "--record", "x.jsonl"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "--record" in r.stderr
