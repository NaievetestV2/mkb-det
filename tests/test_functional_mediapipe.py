"""Functional tests: REAL MediaPipe models on REAL photos (MediaPipe's public test images).

No webcam in the test environment, so still photos are fed as video frames.
Expected values were observed by running the models, then fixed here as regressions.
"""
import cv2
import pytest

from conftest import ASSETS, MODELS, needs_assets, needs_models
from gesturectl.commands import Click, Move, ToggleKeyboard
from gesturectl.config import Config
from gesturectl.geometry import L_EYE, R_EYE, ear, mar
from gesturectl.hand_control import FIST, POINT, TWO, classify_hand
from gesturectl.output import Executor, RecordingBackend
from gesturectl.pipeline import Pipeline

pytestmark = [needs_models, needs_assets]


@pytest.fixture
def fresh_hand_detector():
    """New detector per test: VIDEO mode tracks across frames, so unrelated photos fed
    one after another would inherit the previous photo's hand position."""
    from gesturectl.detector import LandmarkDetector
    with LandmarkDetector("hand", MODELS) as d:
        yield d


@pytest.fixture(scope="module")
def hand_detector():
    from gesturectl.detector import LandmarkDetector
    with LandmarkDetector("hand", MODELS) as d:
        yield d


@pytest.fixture(scope="module")
def face_detector():
    from gesturectl.detector import LandmarkDetector
    with LandmarkDetector("face", MODELS) as d:
        yield d


def img(name):
    im = cv2.imread(str(ASSETS / name))
    assert im is not None
    return im


_t = [0.0]


def next_t():
    _t[0] += 0.05
    return _t[0]


@pytest.mark.parametrize("name, gesture", [
    ("pointing_up.jpg", POINT), ("victory.jpg", TWO), ("fist.jpg", FIST),
])
@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("style", ["natural", "strict"])
def test_real_photo_classified_as_expected(fresh_hand_detector, name, gesture, mirrored, style):
    frame = img(name)
    if mirrored:
        frame = cv2.flip(frame, 1)                 # other hand / other side of the camera
    pts = fresh_hand_detector.detect(frame, 0.0)
    assert pts is not None and len(pts) == 21
    assert classify_hand(pts, Config(pinch_style=style)) == gesture


@pytest.mark.parametrize("mirrored", [False, True])
def test_real_fist_has_pinch_like_ratio_but_is_not_a_pinch(fresh_hand_detector, mirrored):
    """Real fist: thumb-index ratio below the pinch threshold, index curled into the palm."""
    from gesturectl.hand_control import finger_openness, pinch_ratios
    frame = cv2.flip(img("fist.jpg"), 1) if mirrored else img("fist.jpg")
    pts = fresh_hand_detector.detect(frame, 0.0)
    cfg = Config()
    assert pinch_ratios(pts)[0] < cfg.pinch
    assert finger_openness(pts)[0] < cfg.pinch_open
    assert classify_hand(pts, cfg) == FIST


def test_thumbs_up_is_read_as_fist_known_limitation(fresh_hand_detector):
    """The thumb is not part of the finger test (report table 6), so a thumbs-up
    counts as FIST and, held for 1 s, toggles the keyboard. Documented in TEST_REPORT."""
    pts = fresh_hand_detector.detect(img("thumb_up.jpg"), 0.0)
    assert classify_hand(pts, Config()) == FIST


def test_no_hand_in_blank_frame(hand_detector):
    import numpy as np
    assert hand_detector.detect(np.zeros((480, 640, 3), np.uint8), next_t()) is None


def test_repeated_timestamps_are_accepted(hand_detector):
    frame = img("victory.jpg")
    t = next_t()
    assert hand_detector.detect(frame, t) is not None
    assert hand_detector.detect(frame, t) is not None     # would raise in raw MediaPipe VIDEO mode


def test_face_landmarks_and_metrics_on_portrait(face_detector):
    pts = face_detector.detect(img("portrait.jpg"), next_t())
    assert pts is not None and len(pts) == 478
    cfg = Config()
    # open (smiling) eyes stay above the closed-eye threshold, but only just
    assert cfg.ear < ear(pts, L_EYE) < 0.25 and cfg.ear < ear(pts, R_EYE) < 0.25
    assert mar(pts) < cfg.mar                               # a smile with teeth is not "mouth open"


def run_pipeline(detector, mode, frame, seconds, fps=30):
    b = RecordingBackend()
    toggled = []
    e = Executor(b, (1920, 1080), Config(), on_toggle_keyboard=lambda: toggled.append(1))
    p = Pipeline(mode, detector, e, Config())
    t0 = next_t() + 1
    for i in range(int(seconds * fps)):
        p.process(frame, t0 + i / fps)
    p.shutdown()
    _t[0] = t0 + seconds + 1
    return b.calls, toggled


def test_pipeline_real_fist_held_toggles_keyboard_once(hand_detector):
    calls, toggled = run_pipeline(hand_detector, "hand", img("fist.jpg"), 1.5)
    assert toggled == [1]
    assert all(c[0] != "click" for c in calls)


def test_pipeline_real_pointing_moves_cursor_only(hand_detector):
    calls, toggled = run_pipeline(hand_detector, "hand", img("pointing_up.jpg"), 0.5)
    assert calls and all(c[0] == "move" for c in calls) and toggled == []
    xs = {c[1] for c in calls}
    assert all(0 <= x <= 1919 for x in xs)


def test_pipeline_real_face_tracks_without_clicking(face_detector):
    calls, toggled = run_pipeline(face_detector, "face", img("portrait.jpg"), 1.0)
    assert calls and all(c[0] == "move" for c in calls) and toggled == []
    assert calls[0][1:] == (960, 540)            # neutral frame -> screen centre (1919/2 rounded)
