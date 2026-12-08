"""Proxy accuracy test for the air-writing recognizer (leave-one-font-out).

THIS IS NOT A USER STUDY. No real air-writing data exists for this project yet.
What it measures: for each font F, templates are built from every *other* font,
and each glyph of F is turned into a pen path (its skeleton pixels chained into
strokes), distorted (rotation, shear, uneven scale, hand-tremor noise), and fed
through the same Recognizer.recognize() the app uses. So it estimates how well
the templates cope with letter shapes they have never seen - an upper-bound
style proxy; real finger drawings will be noisier.

    python tools/eval_recognizer.py                 # all charsets, seed 0
    python tools/eval_recognizer.py --charset th --seed 1
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_templates as bt  # noqa: E402

from gesturectl.charsets import CHARSETS  # noqa: E402
from gesturectl.recognizer import Recognizer, normalize  # noqa: E402


def chain_strokes(pts: np.ndarray, jump: float = 3.0) -> list[np.ndarray]:
    """Order skeleton pixels into pen strokes: walk to the nearest unvisited pixel,
    lift the pen when the nearest one is farther than `jump` pixels."""
    left = list(range(len(pts)))
    order = np.lexsort((pts[:, 0], pts[:, 1]))
    cur = int(order[0])
    left.remove(cur)
    strokes, stroke = [], [pts[cur]]
    while left:
        cand = pts[left]
        d = np.linalg.norm(cand - pts[cur], axis=1)
        k = int(d.argmin())
        if d[k] > jump:
            strokes.append(np.asarray(stroke))
            stroke = []
        cur = left.pop(k)
        stroke.append(pts[cur])
    strokes.append(np.asarray(stroke))
    return strokes                       # single pixels kept: the dot of i/j is one


def distort(strokes: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
    allp = np.vstack(strokes)
    centre = allp.mean(axis=0)
    size = float((allp.max(axis=0) - allp.min(axis=0)).max()) or 1.0
    a = np.radians(rng.uniform(-12, 12))
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    shear = np.array([[1, rng.uniform(-0.15, 0.15)], [0, 1]])
    scale = np.diag(rng.uniform(0.85, 1.15, 2))
    m = rot @ shear @ scale
    out = []
    for s in strokes:
        q = (s - centre) @ m.T + centre
        q = q + rng.normal(0, 0.02 * size, q.shape)          # tremor: 2 % of letter size
        out.append(q)
    return out


def evaluate(charset: str, seed: int = 0, log=print) -> dict:
    rng = np.random.default_rng(seed)
    fonts = bt.available_fonts(charset)
    clouds = {f.name: {ch: bt.glyph_cloud(ch, f) for ch in CHARSETS[charset]} for f in fonts}
    top1 = top3 = total = 0
    confusions: Counter = Counter()
    t_rec = []
    for held in fonts:
        rec = Recognizer()
        for name, by_ch in clouds.items():
            if name != held.name:
                for ch, c in by_ch.items():
                    if c is not None:
                        rec.add(charset, ch, c)
        for ch in CHARSETS[charset]:
            pts = bt.skeleton_points(bt.render(ch, held))
            if len(pts) < 3:
                continue
            drawing = distort(chain_strokes(pts), rng)
            t0 = time.perf_counter()
            res = rec.recognize([s.tolist() for s in drawing], charset, top=3)
            t_rec.append(time.perf_counter() - t0)
            labels = [m.label for m in res]
            total += 1
            top1 += labels[0] == ch
            top3 += ch in labels
            if labels[0] != ch:
                confusions[(ch, labels[0])] += 1
    out = {"charset": charset, "fonts": len(fonts), "queries": total,
           "top1": top1 / total, "top3": top3 / total,
           "ms_median": 1000 * float(np.median(t_rec)),
           "confusions": confusions.most_common(10)}
    log(f"{charset}: {total} queries, {len(fonts)} fonts (leave-one-out) | "
        f"top-1 {out['top1']:.1%}  top-3 {out['top3']:.1%} | "
        f"median {out['ms_median']:.0f} ms/character")
    log("   most common mistakes (true->guess x count): "
        + ", ".join(f"{a}->{b} x{n}" for (a, b), n in out["confusions"]))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="leave-one-font-out proxy accuracy")
    p.add_argument("--charset", choices=sorted(CHARSETS), action="append")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    for cs in args.charset or ["en", "num", "th"]:
        evaluate(cs, args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
