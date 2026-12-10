"""MediaPipe hand / face landmarks WITHOUT the mediapipe package (OpenCV DNN backend).

Why: the mediapipe wheels are compiled with AVX and abort with "Illegal
instruction" on CPUs without it (Pentium / Celeron / older Atom laptops).
OpenCV's wheels pick CPU features at run time, and OpenCV 4.8+ can read
TensorFlow Lite files, so the very same models from the .task bundles that
tools/download_models.py fetches are run here with cv2.dnn.

The steps re-implement MediaPipe's published graphs (hand_landmarker /
face_landmarker): SSD palm/face detection with anchors and weighted NMS,
a rotated region of interest, the landmark model on that crop, and tracking
by deriving the next region from the landmarks. Constants come from those
graphs' calculator options. tests/test_cv_landmarks.py compares the results
with the mediapipe package on real photos.
"""
from __future__ import annotations

import math
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


# --- model loading ------------------------------------------------------------------
def load_tflite(task_file: str | Path, member: str):
    """A cv2.dnn net for one .tflite inside a MediaPipe .task bundle (a zip file)."""
    with zipfile.ZipFile(task_file) as z:
        data = np.frombuffer(z.read(member), dtype=np.uint8)
    return cv2.dnn.readNetFromTFLite(data)


# --- SSD detection (palm / face) ------------------------------------------------------
def ssd_anchors(size: int, strides=(8, 16, 16, 16)) -> np.ndarray:
    """SsdAnchorsCalculator with fixed_anchor_size, aspect ratio 1 + interpolated scale:
    two anchors per layer per cell; layers with the same stride share one grid."""
    anchors = []
    i = 0
    while i < len(strides):
        same = 0
        while i + same < len(strides) and strides[i + same] == strides[i]:
            same += 1
        grid = math.ceil(size / strides[i])
        for y in range(grid):
            for x in range(grid):
                for _ in range(2 * same):
                    anchors.append(((x + 0.5) / grid, (y + 0.5) / grid))
        i += same
    return np.asarray(anchors, dtype=np.float32)


@dataclass
class Detection:
    score: float
    box: np.ndarray        # xmin, ymin, xmax, ymax in image pixels
    keypoints: np.ndarray  # (k, 2) image pixels


def letterbox(img: np.ndarray, size: int):
    """Resize keeping aspect ratio, pad to a square (as ImageToTensor keep_aspect_ratio)."""
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nw, nh = round(w * scale), round(h * scale)
    out = np.zeros((size, size, 3), np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    out[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out, scale, px, py


def to_blob(img_rgb: np.ndarray, value_range: tuple[float, float]) -> np.ndarray:
    lo, hi = value_range
    x = img_rgb.astype(np.float32) * ((hi - lo) / 255.0) + lo
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])          # NCHW


def weighted_nms(dets: list[Detection], iou_threshold: float) -> list[Detection]:
    """MediaPipe's WEIGHTED non-max suppression: overlapping boxes are averaged by score."""
    dets = sorted(dets, key=lambda d: -d.score)
    out = []
    while dets:
        top = dets[0]
        group, rest = [], []
        for d in dets:
            (group if iou(top.box, d.box) > iou_threshold else rest).append(d)
        w = np.array([d.score for d in group])[:, None]
        box = (np.stack([d.box for d in group]) * w).sum(0) / w.sum()
        kps = (np.stack([d.keypoints for d in group]) * w[:, :, None]).sum(0) / w.sum()
        out.append(Detection(top.score, box, kps))
        dets = rest
    return out


def iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class SsdDetector:
    def __init__(self, net, size: int, num_keypoints: int, value_range, score_threshold=0.5,
                 nms_threshold=0.3):
        self.net, self.size, self.k = net, size, num_keypoints
        self.range, self.threshold, self.nms = value_range, score_threshold, nms_threshold
        self.anchors = ssd_anchors(size)
        self.outputs = net.getUnconnectedOutLayersNames()

    def detect(self, img_rgb: np.ndarray) -> list[Detection]:
        boxed, scale, px, py = letterbox(img_rgb, self.size)
        self.net.setInput(to_blob(boxed, self.range))
        outs = self.net.forward(self.outputs)
        reg = next(o for o in outs if o.shape[-1] > 1).reshape(len(self.anchors), -1)
        cls = next(o for o in outs if o.shape[-1] == 1).reshape(-1)
        scores = 1 / (1 + np.exp(-np.clip(cls.astype(np.float64), -100, 100)))
        keep = np.nonzero(scores >= self.threshold)[0]
        s = self.size
        dets = []
        for i in keep:
            ax, ay = self.anchors[i]
            r = reg[i]
            cx, cy = r[0] / s + ax, r[1] / s + ay
            w, h = r[2] / s, r[3] / s
            kps = r[4:4 + 2 * self.k].reshape(self.k, 2) / s + (ax, ay)
            # letterbox -> image pixels
            box = (np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]) * s
                   - (px, py, px, py)) / scale
            kps = (kps * s - (px, py)) / scale
            dets.append(Detection(float(scores[i]), box, kps))
        return weighted_nms(dets, self.nms)


# --- rotated regions of interest --------------------------------------------------------
@dataclass
class Roi:
    cx: float
    cy: float
    w: float
    h: float
    angle: float          # radians, counter-clockwise in image coordinates (MediaPipe rotation)

    def transformed(self, scale: float, shift_y: float = 0.0) -> "Roi":
        """RectTransformationCalculator: shift along the rotated y axis, square_long, scale."""
        c, s = math.cos(self.angle), math.sin(self.angle)
        dx = -self.h * shift_y * s
        dy = self.h * shift_y * c
        side = max(self.w, self.h) * scale
        return Roi(self.cx + dx, self.cy + dy, side, side, self.angle)

    def matrix(self, size: int) -> np.ndarray:
        """Affine map from image pixels to the size x size crop."""
        c, s = math.cos(self.angle), math.sin(self.angle)
        # crop point (u, v) in [0,size) maps to image: centre + R * ((u/size-0.5)*w, (v/size-0.5)*h)
        a = np.array([[c * self.w / size, -s * self.h / size, 0.0],
                      [s * self.w / size, c * self.h / size, 0.0]])
        a[:, 2] = (self.cx, self.cy) - a[:, :2] @ (size / 2, size / 2)
        return cv2.invertAffineTransform(a), a          # image->crop, crop->image


def rotation(x0, y0, x1, y1, target_deg: float) -> float:
    """MediaPipe ComputeRotation: angle that turns the (p0 -> p1) vector to target_deg."""
    r = math.radians(target_deg) - math.atan2(-(y1 - y0), x1 - x0)
    return r - 2 * math.pi * math.floor((r + math.pi) / (2 * math.pi))


def roi_from_points(points: np.ndarray, angle: float) -> Roi:
    """Smallest rect aligned to `angle` around the points (landmarks -> next frame ROI)."""
    c, s = math.cos(angle), math.sin(angle)
    centre = points.mean(0)
    rel = points - centre
    # rotate into the ROI frame (by -angle)
    rx = rel[:, 0] * c + rel[:, 1] * s
    ry = -rel[:, 0] * s + rel[:, 1] * c
    mx, my = (rx.max() + rx.min()) / 2, (ry.max() + ry.min()) / 2
    cx = centre[0] + mx * c - my * s
    cy = centre[1] + mx * s + my * c
    return Roi(cx, cy, rx.max() - rx.min(), ry.max() - ry.min(), angle)


def crop(img_rgb: np.ndarray, roi: Roi, size: int):
    to_crop, to_img = roi.matrix(size)
    patch = cv2.warpAffine(img_rgb, to_crop, (size, size), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    return patch, to_img


# --- hands --------------------------------------------------------------------------------
PALM_SIZE, HAND_SIZE = 192, 224
HAND_ROI_POINTS = (0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18)   # palm + lower fingers, as MediaPipe


@dataclass
class Hand:
    points: np.ndarray     # (21, 2) image pixels
    right_score: float     # model's probability of a right hand (selfie/mirrored convention)
    presence: float
    world: np.ndarray | None = None   # (21, 3) metric 3D points (hand-centred)

    @property
    def label(self) -> str:
        return "Right" if self.right_score > 0.5 else "Left"


class HandTracker:
    def __init__(self, task_file: str | Path, max_hands: int = 1, presence_threshold=0.5):
        self.palm = SsdDetector(load_tflite(task_file, "hand_detector.tflite"), PALM_SIZE, 7,
                                (0.0, 1.0))
        self.net = load_tflite(task_file, "hand_landmarks_detector.tflite")
        self.outputs = self.net.getUnconnectedOutLayersNames()
        self.max_hands, self.presence_threshold = max_hands, presence_threshold
        self.rois: list[Roi] = []
        # palm detection is the slow part: while at least one hand is tracked, look for
        # the next one only every `search_every` frames (MediaPipe looks every frame)
        self.search_every = 3
        self._frame = 0

    def _landmarks(self, img_rgb, roi: Roi) -> Hand | None:
        patch, to_img = crop(img_rgb, roi, HAND_SIZE)
        self.net.setInput(to_blob(patch, (0.0, 1.0)))
        outs = dict(zip(self.outputs, self.net.forward(self.outputs)))
        lm = outs["Identity"].reshape(21, 3)[:, :2]
        presence = float(outs["Identity_1"].reshape(-1)[0])
        right = float(outs["Identity_2"].reshape(-1)[0])
        if presence < self.presence_threshold:
            return None
        pts = lm @ to_img[:, :2].T + to_img[:, 2]
        world = outs["Identity_3"].reshape(21, 3) if "Identity_3" in outs else None
        return Hand(pts, right, presence, world)

    @staticmethod
    def _roi_from_palm(d: Detection) -> Roi:
        (x0, y0), (x1, y1) = d.keypoints[0], d.keypoints[2]      # wrist -> middle finger MCP
        b = d.box
        roi = Roi((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1],
                  rotation(x0, y0, x1, y1, 90))
        return roi.transformed(2.6, -0.5)

    @staticmethod
    def _roi_from_hand(h: Hand) -> Roi:
        p = h.points
        x0, y0 = p[0]
        mid = (p[5] + p[17]) / 2 * 0.25 + p[9] * 0.75
        angle = rotation(x0, y0, mid[0], mid[1], 90)
        return roi_from_points(p[list(HAND_ROI_POINTS)], angle).transformed(2.0, -0.1)

    def _palms(self, img_rgb: np.ndarray, box=None) -> list[Detection]:
        """Palm detections in image pixels; with box (x0, y0, x1, y1) only inside it,
        at a larger scale (helps when the user is far from the camera)."""
        if box is None:
            return self.palm.detect(img_rgb)
        x0, y0, x1, y1 = box
        dets = self.palm.detect(np.ascontiguousarray(img_rgb[y0:y1, x0:x1]))
        off = np.array([x0, y0])
        return [Detection(d.score, d.box + np.tile(off, 2), d.keypoints + off) for d in dets]

    def process(self, img_rgb: np.ndarray, box=None) -> list[Hand]:
        hands: list[Hand] = []
        for roi in self.rois:                          # tracking
            h = self._landmarks(img_rgb, roi)
            if h is not None:
                hands.append(h)
        self._frame += 1
        searching = not hands or self._frame % self.search_every == 0
        if len(hands) < self.max_hands and searching:  # look for (more) hands
            for d in self._palms(img_rgb, box):
                roi = self._roi_from_palm(d)
                if any(_overlaps(roi, h) for h in hands):
                    continue
                h = self._landmarks(img_rgb, roi)
                if h is not None:
                    hands.append(h)
                if len(hands) == self.max_hands:
                    break
        hands = _dedupe(hands)[: self.max_hands]
        self.rois = [self._roi_from_hand(h) for h in hands]
        return hands

    def reset(self) -> None:
        self.rois = []


def _bbox(p: np.ndarray) -> np.ndarray:
    return np.array([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()])


def _overlaps(roi: Roi, h: Hand, threshold=0.5) -> bool:
    b = np.array([roi.cx - roi.w / 4, roi.cy - roi.h / 4, roi.cx + roi.w / 4, roi.cy + roi.h / 4])
    return iou(b, _bbox(h.points)) > threshold * 0.5 or (
        b[0] <= h.points[9][0] <= b[2] and b[1] <= h.points[9][1] <= b[3])


def _dedupe(hands: list[Hand], threshold=0.5) -> list[Hand]:
    out: list[Hand] = []
    for h in sorted(hands, key=lambda h: -h.presence):
        if all(iou(_bbox(h.points), _bbox(o.points)) < threshold for o in out):
            out.append(h)
    return out


# --- face ---------------------------------------------------------------------------------
FACE_DET_SIZE, FACE_SIZE = 128, 256


class FaceTracker:
    def __init__(self, task_file: str | Path, presence_threshold=0.5):
        self.det = SsdDetector(load_tflite(task_file, "face_detector.tflite"), FACE_DET_SIZE, 6,
                               (-1.0, 1.0))
        self.net = load_tflite(task_file, "face_landmarks_detector.tflite")
        self.outputs = self.net.getUnconnectedOutLayersNames()
        self.presence_threshold = presence_threshold
        self.roi: Roi | None = None

    def _landmarks(self, img_rgb, roi: Roi) -> np.ndarray | None:
        patch, to_img = crop(img_rgb, roi, FACE_SIZE)
        self.net.setInput(to_blob(patch, (0.0, 1.0)))
        outs = self.net.forward(self.outputs)
        lm = next(o for o in outs if o.size == 478 * 3).reshape(478, 3)[:, :2]
        score = next(o for o in outs if o.size == 1 and o.ndim == 4).reshape(-1)[0]
        presence = 1 / (1 + math.exp(-float(score)))
        if presence < self.presence_threshold:
            return None
        return lm @ to_img[:, :2].T + to_img[:, 2]

    def _detect(self, img_rgb: np.ndarray, box=None) -> list[Detection]:
        if box is None:
            return self.det.detect(img_rgb)
        x0, y0, x1, y1 = box
        off = np.array([x0, y0])
        return [Detection(d.score, d.box + np.tile(off, 2), d.keypoints + off)
                for d in self.det.detect(np.ascontiguousarray(img_rgb[y0:y1, x0:x1]))]

    def process(self, img_rgb: np.ndarray, box=None) -> np.ndarray | None:
        """Face landmarks in image pixels; box (x0, y0, x1, y1) limits where a lost face
        is searched for (zoomed in), tracking always uses the whole image."""
        pts = self._landmarks(img_rgb, self.roi) if self.roi is not None else None
        if pts is None:
            dets = self._detect(img_rgb, box)
            if not dets:
                self.roi = None
                return None
            # the user sits closest, so the biggest box is theirs: score alone
            # flickered between people in the room (same bug as pick_face in detector)
            d = max(dets, key=lambda d: (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]))
            (x0, y0), (x1, y1) = d.keypoints[0], d.keypoints[1]      # right eye -> left eye
            b = d.box
            roi = Roi((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1],
                      rotation(x0, y0, x1, y1, 0)).transformed(1.5)
            pts = self._landmarks(img_rgb, roi)
            if pts is None:
                self.roi = None
                return None
        angle = rotation(*pts[33], *pts[263], 0)
        self.roi = roi_from_points(pts, angle).transformed(1.5)
        return pts

    def reset(self) -> None:
        self.roi = None
