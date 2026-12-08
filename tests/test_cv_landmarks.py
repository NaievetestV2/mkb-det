"""OpenCV landmark backend (cv_landmarks.py) for CPUs without AVX.

The functional tests compare it with the mediapipe package on MediaPipe's own
sample photos (both use the same model files), so they need an AVX CPU.
"""
import math

import numpy as np
import pytest

from conftest import ASSETS, ROOT, needs_assets, needs_models
from gesturectl import cv_landmarks as cl
from gesturectl import platform_support as plat
from gesturectl.detector import (CvAirDetector, CvLandmarkDetector, choose_backend,
                                 make_detector)
from gesturectl.hand_pose import classify_pose

MODELS = ROOT / "models"


# --- pure geometry ------------------------------------------------------------------------
@pytest.mark.parametrize("size, count", [(192, 2016), (128, 896)])
def test_ssd_anchor_counts_match_model_outputs(size, count):
    a = cl.ssd_anchors(size)
    assert a.shape == (count, 2)
    assert a.min() > 0 and a.max() < 1


def test_rotation_hand_pointing_up_is_zero_and_right_is_quarter_turn():
    assert cl.rotation(0, 100, 0, 0, 90) == pytest.approx(0)            # wrist below finger
    assert cl.rotation(0, 0, 100, 0, 90) == pytest.approx(math.pi / 2)   # pointing right


def test_roi_shift_moves_along_the_rotated_up_axis():
    r = cl.Roi(100, 100, 50, 50, 0).transformed(2.0, -0.5)
    assert (r.cx, r.cy, r.w) == (100, 75, 100)                           # up in the image
    r = cl.Roi(100, 100, 50, 50, math.pi / 2).transformed(1.0, -0.5)
    assert r.cx == pytest.approx(125) and r.cy == pytest.approx(100)     # up = image right


@pytest.mark.parametrize("angle", [0.0, 0.7, -2.0])
def test_crop_matrices_are_inverse(angle):
    roi = cl.Roi(320, 240, 120, 120, angle)
    to_crop, to_img = roi.matrix(224)
    p = np.array([300.0, 250.0])
    q = to_crop[:, :2] @ p + to_crop[:, 2]
    assert to_img[:, :2] @ q + to_img[:, 2] == pytest.approx(p)
    centre = to_img[:, :2] @ (112, 112) + to_img[:, 2]
    assert centre == pytest.approx((320, 240))


def test_roi_from_points_contains_them():
    pts = np.array([[10.0, 10], [50, 20], [30, 80]])
    roi = cl.roi_from_points(pts, 0.3)
    to_crop, _ = roi.matrix(100)
    q = pts @ to_crop[:, :2].T + to_crop[:, 2]
    assert q.min() >= -1e-6 and q.max() <= 100 + 1e-6


def test_weighted_nms_merges_overlapping_boxes():
    a = cl.Detection(0.9, np.array([0, 0, 10, 10.0]), np.zeros((1, 2)))
    b = cl.Detection(0.6, np.array([1, 1, 11, 11.0]), np.ones((1, 2)))
    c = cl.Detection(0.8, np.array([50, 50, 60, 60.0]), np.zeros((1, 2)))
    out = cl.weighted_nms([a, b, c], 0.3)
    assert len(out) == 2 and out[0].score == 0.9
    assert out[0].box[0] == pytest.approx(0.6 / 1.5)                     # score-weighted average


# --- backend choice --------------------------------------------------------------------------
CPUINFO_PENTIUM = "processor\t: 0\nflags\t\t: fpu sse sse2 ssse3 sse4_1 sse4_2 aes\n"
CPUINFO_CORE = "processor\t: 0\nflags\t\t: fpu sse sse2 sse4_2 avx avx2 fma\n"


def test_cpu_has_avx_reads_cpuinfo():
    assert plat.cpu_has_avx(CPUINFO_PENTIUM) is False
    assert plat.cpu_has_avx(CPUINFO_CORE) is True
    assert plat.cpu_has_avx("nothing here") is None


@pytest.mark.parametrize("requested, has_avx, expect", [
    ("auto", False, "opencv"), ("auto", True, "mediapipe"), ("auto", None, "mediapipe"),
    ("opencv", True, "opencv"), ("mediapipe", False, "mediapipe")])
def test_choose_backend(requested, has_avx, expect, monkeypatch):
    monkeypatch.delenv("GESTURECTL_BACKEND", raising=False)
    assert choose_backend(requested, has_avx) == expect


def test_choose_backend_env_override_and_bad_value(monkeypatch):
    monkeypatch.setenv("GESTURECTL_BACKEND", "opencv")
    assert choose_backend("auto", True) == "opencv"
    with pytest.raises(ValueError):
        choose_backend("tpu", True)


# --- against mediapipe on real photos ---------------------------------------------------------
def rotate(img, k):
    return np.ascontiguousarray(np.rot90(img, k))


@needs_models
@needs_assets
@pytest.mark.parametrize("photo", ["pointing_up", "victory", "fist", "thumb_up"])
@pytest.mark.parametrize("turn", [0, 1])
def test_hand_matches_mediapipe(photo, turn):
    import cv2
    from gesturectl.detector import LandmarkDetector
    img = rotate(cv2.imread(str(ASSETS / f"{photo}.jpg")), turn)
    with LandmarkDetector("hand", MODELS) as mp_det:
        ref = np.array(mp_det.detect(img, 0.0))
    ours = np.array(CvLandmarkDetector("hand", MODELS).detect(img, 0.0))
    palm = np.linalg.norm(ref[5] - ref[17])
    err = np.linalg.norm(ours - ref, axis=1).mean() / palm
    assert err < 0.1, f"mean error {err:.3f} palm widths"
    assert classify_pose(ours.tolist(), 0.6) == classify_pose(ref.tolist(), 0.6)


@needs_models
@needs_assets
@pytest.mark.parametrize("flip", [False, True])
def test_handedness_label_matches_mediapipe(flip):
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    img = cv2.imread(str(ASSETS / "victory.jpg"))
    if flip:
        img = cv2.flip(img, 1)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    opts = vision.HandLandmarkerOptions(base_options=BaseOptions(
        model_asset_path=str(MODELS / "hand_landmarker.task")), num_hands=1)
    with vision.HandLandmarker.create_from_options(opts) as h:
        label = h.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).handedness[0][0].category_name
    assert cl.HandTracker(MODELS / "hand_landmarker.task").process(rgb)[0].label == label


@needs_models
@needs_assets
@pytest.mark.parametrize("turn", [0, 1])
def test_face_matches_mediapipe(turn):
    import cv2
    from gesturectl.detector import LandmarkDetector
    img = rotate(cv2.imread(str(ASSETS / "portrait.jpg")), turn)
    with LandmarkDetector("face", MODELS) as mp_det:
        ref = np.array(mp_det.detect(img, 0.0))
    det = CvLandmarkDetector("face", MODELS)
    for _ in range(2):                                   # detection, then tracking
        ours = np.array(det.detect(img, 0.0))
        eyes = np.linalg.norm(ref[33] - ref[263])
        assert np.linalg.norm(ours - ref, axis=1).mean() / eyes < 0.05
    assert len(ours) == 478


@needs_models
@needs_assets
def test_no_hand_and_no_face_give_none():
    import cv2
    blank = np.zeros((480, 640, 3), np.uint8)
    assert CvLandmarkDetector("hand", MODELS).detect(blank, 0.0) is None
    assert CvLandmarkDetector("face", MODELS).detect(blank, 0.0) is None
    face_only = cv2.imread(str(ASSETS / "portrait.jpg"))[:560]   # crop above the crossed arms
    assert CvLandmarkDetector("hand", MODELS).detect(face_only, 0.0) is None


@needs_models
@needs_assets
def test_air_detector_and_factory():
    import cv2
    assert isinstance(make_detector("game", MODELS, "opencv"), CvAirDetector)
    assert isinstance(make_detector("hand", MODELS, "opencv"), CvLandmarkDetector)
    det = make_detector("air", MODELS, "opencv")
    obs = det.detect(cv2.imread(str(ASSETS / "victory.jpg")), 0.0)
    assert len(obs.hands) == 1 and obs.face is None
    obs = det.detect(cv2.imread(str(ASSETS / "portrait.jpg")), 0.1)
    assert obs.face is not None and len(obs.face) == 478
