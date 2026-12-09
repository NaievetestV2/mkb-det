"""Handwriting templates from real pen data: UJI Pen Characters v2 (CC BY 4.0).

Prat, Castro, Llorens, Marzal & Vilar (2008), UJIpenchars2, UCI Machine Learning
Repository, https://doi.org/10.24432/C5JG6H - 60 writers, 2 samples of each
character on a tablet. Used for English lower case and digits (there is no
public Thai online-handwriting set; Thai keeps the font templates + --teach).

    # download ujipenchars2.txt from https://archive.ics.uci.edu/dataset/177
    python tools/build_uji_templates.py ujipenchars2.txt            # evaluate + write
    python tools/build_uji_templates.py ujipenchars2.txt --per-char 12 --no-write

Evaluation is writer-independent: templates come only from the "trn" writers,
accuracy is measured on the 20 "tst" writers. The templates written to
gesturectl/data/handwriting_templates.json are then rebuilt from all writers.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gesturectl.charsets import EN, NUM  # noqa: E402
from gesturectl.recognizer import (DEFAULT_TEMPLATES, Recognizer, cloud_distance,  # noqa: E402
                                   to_cloud)

OUT = ROOT / "gesturectl" / "data" / "handwriting_templates.json"
SETS = {"en": EN, "num": NUM}


def parse(path: Path) -> list[tuple[str, str, list[np.ndarray]]]:
    """[(char, writer id, strokes)], y pointing down as in the camera image."""
    out = []
    lines = path.read_text(encoding="latin-1").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("WORD "):
            _, ch, wid = line.split(" ", 2)
            n = int(lines[i + 1].split()[1])
            strokes = []
            for k in range(n):
                nums = lines[i + 2 + k].split("#", 1)[1].split()
                strokes.append(np.array(nums, dtype=float).reshape(-1, 2))
            out.append((ch, wid, strokes))
            i += 2 + n
        else:
            i += 1
    return out


def writer(wid: str) -> str:
    return wid.rsplit("-", 1)[0]                 # trn_UJI_W01-02 -> trn_UJI_W01


def pick(clouds: list[np.ndarray], k: int) -> list[np.ndarray]:
    """k representative samples: greedy k-medoids-style cover under the $P distance."""
    if len(clouds) <= k:
        return clouds
    stack = np.stack(clouds)
    d = np.stack([cloud_distance(c, stack) for c in clouds])      # (N, N)
    d = (d + d.T) / 2
    chosen = [int(d.sum(axis=1).argmin())]                         # the medoid first
    near = d[chosen[0]].copy()
    while len(chosen) < k:
        nxt = int(near.argmax())                                   # worst-covered sample
        chosen.append(nxt)
        near = np.minimum(near, d[nxt])
    return [clouds[i] for i in chosen]


def build(samples, k: int, writers_ok) -> dict[str, dict[str, list[np.ndarray]]]:
    by = defaultdict(list)
    for ch, wid, strokes in samples:
        for cs, chars in SETS.items():
            if ch in chars and writers_ok(writer(wid)):
                by[(cs, ch)].append(to_cloud(strokes))
    out: dict = defaultdict(dict)
    for (cs, ch), clouds in sorted(by.items()):
        out[cs][ch] = pick(clouds, k)
    return out


def recognizer_from(tpl: dict, extra_fonts: bool) -> Recognizer:
    rec = Recognizer()
    if extra_fonts:
        rec.load(DEFAULT_TEMPLATES)
    for cs, by in tpl.items():
        for ch, clouds in by.items():
            for c in clouds:
                rec.add(cs, ch, c)
    return rec


def evaluate(rec: Recognizer, samples, writers_ok) -> dict[str, tuple[float, float, int]]:
    res = {}
    for cs, chars in SETS.items():
        top1 = top3 = n = 0
        for ch, wid, strokes in samples:
            if ch not in chars or not writers_ok(writer(wid)):
                continue
            m = [x.label for x in rec.recognize(strokes, cs, top=3)]
            n += 1
            top1 += bool(m) and m[0] == ch
            top3 += ch in m
        res[cs] = (top1 / n, top3 / n, n)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data", type=Path, help="ujipenchars2.txt")
    ap.add_argument("--per-char", type=int, default=16, help="templates kept per character")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    samples = parse(a.data)
    print(f"{len(samples)} samples, {len({writer(w) for _, w, _ in samples})} writers")
    trn = lambda w: w.startswith("trn")                   # noqa: E731
    tst = lambda w: w.startswith("tst")                   # noqa: E731

    font = Recognizer()
    font.load(DEFAULT_TEMPLATES)
    print("test writers (never seen), top-1 / top-3:")
    t0 = time.perf_counter()
    for name, rec in (("font templates (before)", font),
                      (f"UJI trn writers, {a.per_char}/char", recognizer_from(build(samples, a.per_char, trn), False)),
                      (f"UJI trn + fonts", recognizer_from(build(samples, a.per_char, trn), True))):
        r = evaluate(rec, samples, tst)
        print(f"  {name:34s} " + "  ".join(f"{cs} {t1:.1%} / {t3:.1%} (n={n})" for cs, (t1, t3, n) in r.items()))
    print(f"  ({time.perf_counter() - t0:.0f} s)")

    if not a.no_write:
        tpl = build(samples, a.per_char, lambda w: True)
        data = {cs: {ch: [np.round(c, 3).tolist() for c in cl] for ch, cl in by.items()}
                for cs, by in tpl.items()}
        OUT.write_text(json.dumps(data), encoding="utf-8")
        print(f"wrote {OUT} ({sum(len(v) for by in data.values() for v in by.values())} templates)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
