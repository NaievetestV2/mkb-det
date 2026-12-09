"""$P point-cloud recognizer for air-written characters.

Vatavu, R.-D., Anthony, L., & Wobbrock, J. O. (2012). Gestures as point clouds:
a $P recognizer for user interface prototypes. ICMI '12, 273-280.
https://doi.org/10.1145/2388676.2388732

A drawing is treated as an unordered cloud of points, so stroke order, stroke
direction and the number of strokes do not matter. That is what lets templates
be generated from font glyphs (tools/build_templates.py) without recorded
handwriting, and it suits air-writing, where people start strokes differently.

Matching is vectorised over all templates with numpy (one greedy cloud match
per start point and direction, as in the paper, epsilon = 0.5).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

N_POINTS = 32
DATA = Path(__file__).resolve().parent / "data"
DEFAULT_TEMPLATES = DATA / "templates.json"                    # font skeletons (all charsets)
HANDWRITING_TEMPLATES = DATA / "handwriting_templates.json"    # real pen data (en, num): UJIpenchars2
SHARED_TEMPLATES = DATA / "shared_user_templates.json"         # taught samples shipped as default
Stroke = Sequence[tuple[float, float]]


def path_length(points: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()) if len(points) > 1 else 0.0


def _resample_one(a: np.ndarray, k: int) -> np.ndarray:
    """k points evenly spaced along one stroke (both ends included when k > 1)."""
    if k == 1 or len(a) == 1:
        return np.repeat(a[:1], k, axis=0)
    seg = np.linalg.norm(np.diff(a, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] == 0:
        return np.repeat(a[:1], k, axis=0)
    targets = np.linspace(0.0, cum[-1], k)
    return np.stack([np.interp(targets, cum, a[:, 0]), np.interp(targets, cum, a[:, 1])], axis=1)


def resample(strokes: Sequence[Stroke], n: int = N_POINTS) -> np.ndarray:
    """n points spread along the strokes in proportion to their length (pen-up jumps excluded).

    Every stroke counts as at least 5 % of the drawing's size, so a dot (the
    dot of i/j, a short Thai mark) still gets points instead of vanishing.
    """
    arrs = [np.asarray(s, dtype=float).reshape(-1, 2) for s in strokes if len(s) > 0]
    if not arrs:
        raise ValueError("no points")
    allp = np.vstack(arrs)
    size = float((allp.max(axis=0) - allp.min(axis=0)).max())
    if size == 0:                                    # a single dot: replicate it
        return np.repeat(allp[:1], n, axis=0)
    lengths = np.array([max(path_length(a), 0.05 * size) for a in arrs])
    share = lengths / lengths.sum() * n
    counts = np.maximum(1, np.floor(share).astype(int))
    while counts.sum() > n:                          # more strokes than points: trim the largest
        counts[counts.argmax()] -= 1
    for i in np.argsort(-(share - np.floor(share)))[: n - counts.sum()]:
        counts[i] += 1                               # largest remainders get the leftovers
    while counts.sum() < n:
        counts[counts.argmax()] += 1
    return np.vstack([_resample_one(a, int(k)) for a, k in zip(arrs, counts) if k > 0])


def normalize(points: np.ndarray) -> np.ndarray:
    """Scale uniformly into a unit box (keeping aspect ratio), then centre on the centroid."""
    pts = np.asarray(points, dtype=float)
    span = (pts.max(axis=0) - pts.min(axis=0)).max()
    if span > 0:
        pts = (pts - pts.min(axis=0)) / span
    return pts - pts.mean(axis=0)


def to_cloud(strokes: Sequence[Stroke], n: int = N_POINTS) -> np.ndarray:
    return normalize(resample(strokes, n))


def _greedy(dist: np.ndarray, start: int) -> np.ndarray:
    """Greedy match of row points onto unmatched column points, for every template at once.

    dist: (M, n, n) with dist[m, i, j] = distance from point i of one cloud to point j of
    the other. Returns the weighted total (M,). The k-th match is weighted 1 - k/n:
    early, more reliable matches count more ($P paper).
    """
    m, n, _ = dist.shape
    matched = np.zeros((m, n), dtype=bool)
    total = np.zeros(m)
    rows = np.arange(m)
    i = start
    for k in range(n):
        d = np.where(matched, np.inf, dist[:, i, :])
        j = d.argmin(axis=1)
        total += (1 - k / n) * d[rows, j]
        matched[rows, j] = True
        i = (i + 1) % n
    return total


def cloud_distance(cloud: np.ndarray, templates: np.ndarray) -> np.ndarray:
    """$P GreedyCloudMatch distance from `cloud` (n,2) to each template (M,n,2); lower is better."""
    n = cloud.shape[0]
    forward = np.linalg.norm(cloud[None, :, None, :] - templates[:, None, :, :], axis=3)
    backward = forward.transpose(0, 2, 1)                       # template point -> drawing point
    step = max(1, int(math.floor(n ** 0.5)))                     # epsilon = 0.5
    best = np.full(templates.shape[0], np.inf)
    for start in range(0, n, step):
        best = np.minimum(best, _greedy(forward, start))
        best = np.minimum(best, _greedy(backward, start))
    return best


@dataclass
class Match:
    label: str
    distance: float


class Recognizer:
    """Holds templates per character set ('en', 'th', 'num', ...)."""

    def __init__(self, n: int = N_POINTS):
        self.n = n
        self._labels: dict[str, list[str]] = {}
        self._clouds: dict[str, list[np.ndarray]] = {}
        self._stack: dict[str, np.ndarray] = {}

    @property
    def charsets(self) -> list[str]:
        return list(self._labels)

    def add(self, charset: str, label: str, cloud: np.ndarray) -> None:
        cloud = np.asarray(cloud, dtype=float)
        if cloud.shape != (self.n, 2):
            raise ValueError(f"template must be ({self.n}, 2), got {cloud.shape}")
        self._labels.setdefault(charset, []).append(label)
        self._clouds.setdefault(charset, []).append(cloud)
        self._stack.pop(charset, None)

    def add_drawing(self, charset: str, label: str, strokes: Sequence[Stroke]) -> None:
        self.add(charset, label, to_cloud(strokes, self.n))

    def labels(self, charset: str) -> list[str]:
        return sorted(set(self._labels.get(charset, [])))

    def recognize(self, strokes: Sequence[Stroke], charset: str, top: int = 3) -> list[Match]:
        """Best `top` distinct labels, best first. Empty list if the charset has no templates."""
        if charset not in self._labels:
            return []
        if charset not in self._stack:
            self._stack[charset] = np.stack(self._clouds[charset])
        d = cloud_distance(to_cloud(strokes, self.n), self._stack[charset])
        out: list[Match] = []
        for idx in np.argsort(d):
            label = self._labels[charset][idx]
            if all(m.label != label for m in out):
                out.append(Match(label, float(d[idx])))
                if len(out) == top:
                    break
        return out

    # --- persistence: {"charset": {"label": [[[x, y] * n], ...]}} -------------
    def load(self, path: str | Path) -> int:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        count = 0
        for charset, by_label in data.items():
            for label, clouds in by_label.items():
                for c in clouds:
                    self.add(charset, label, np.asarray(c, dtype=float))
                    count += 1
        return count

    def to_dict(self, charsets: Iterable[str] | None = None) -> dict:
        out: dict = {}
        for cs in charsets or self._labels:
            for label, cloud in zip(self._labels[cs], self._clouds[cs]):
                out.setdefault(cs, {}).setdefault(label, []).append(
                    np.round(cloud, 3).tolist())
        return out

    def save(self, path: str | Path, charsets: Iterable[str] | None = None) -> None:
        Path(path).write_text(json.dumps(self.to_dict(charsets), ensure_ascii=False),
                              encoding="utf-8")


def append_template(path: str | Path, charset: str, label: str, cloud: np.ndarray) -> None:
    """Add one template to a JSON file (created if missing); used by --teach."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    data.setdefault(charset, {}).setdefault(label, []).append(np.round(cloud, 3).tolist())
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def load_recognizer(user_templates: str | Path | None = None) -> Recognizer:
    """Font templates + real handwriting + shipped taught samples + the user's own drawings."""
    rec = Recognizer()
    for path in (DEFAULT_TEMPLATES, HANDWRITING_TEMPLATES, SHARED_TEMPLATES):
        if path.is_file():
            rec.load(path)
    if user_templates and Path(user_templates).is_file():
        rec.load(user_templates)
    return rec
