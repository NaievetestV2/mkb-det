"""Build the air-writing templates (gesturectl/data/templates.json) from font glyphs.

Nobody has recorded air-written Thai/English for this project, so the templates
come from fonts: each character is rendered, thinned to a one-pixel skeleton
(the "pen path"), and reduced to N evenly spread points with k-means. The $P
recognizer ignores stroke order, so a skeleton cloud can be compared with a
drawing resampled along the user's finger path.

Several fonts per script give some variety in letter shape (looped / loopless
Thai heads, single- or double-storey 'a', handwriting-like Purisa and Comic
Neue). Users can add their own drawings on top: python main.py air --teach ก

    python tools/build_templates.py            # writes gesturectl/data/templates.json
    python tools/build_templates.py --list     # show which fonts were found

Needs Pillow and opencv-contrib (cv2.ximgproc.thinning) - both come with the
dev requirements; the generated JSON is committed so end users need neither.
Fonts on Debian/Ubuntu: fonts-thai-tlwg fonts-dejavu-core fonts-liberation fonts-comic-neue
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gesturectl.charsets import CHARSETS  # noqa: E402
from gesturectl.recognizer import N_POINTS, Recognizer, normalize  # noqa: E402

FONT_DIRS = [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"),
             Path.home() / ".fonts", Path("C:/Windows/Fonts"), Path("/Library/Fonts")]

# file names (searched under FONT_DIRS); missing ones are skipped
THAI_FONTS = ["Garuda.ttf", "Kinnari.ttf", "Laksaman.ttf", "Loma.otf", "Norasi.ttf",
              "Purisa.ttf", "Sawasdee.ttf", "Umpush.ttf", "Waree.ttf", "TlwgTypo.ttf",
              "TlwgTypist.ttf"]
LATIN_FONTS = ["DejaVuSans.ttf", "LiberationSans-Regular.ttf", "ComicNeue-Regular.otf",
               "Purisa.ttf", "Sawasdee.ttf", "Garuda.ttf", "Umpush.ttf", "Waree.ttf",
               "TlwgTypo.ttf"]
FONTS_FOR = {"en": LATIN_FONTS, "num": LATIN_FONTS, "th": THAI_FONTS}

RENDER_SIZE = 120


def find_font(name: str) -> Path | None:
    for d in FONT_DIRS:
        if d.is_dir():
            hit = next(d.rglob(name), None)
            if hit:
                return hit
    return None


def render(char: str, font_path: Path, size: int = RENDER_SIZE) -> np.ndarray:
    """Binary glyph image (uint8 0/255). BASIC layout: no shaping, no dotted circle on marks."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(str(font_path), size, layout_engine=ImageFont.Layout.BASIC)
    canvas = size * 2
    img = Image.new("L", (canvas, canvas), 0)
    draw = ImageDraw.Draw(img)
    l, t, r, b = draw.textbbox((0, 0), char, font=font)
    draw.text(((canvas - (r - l)) / 2 - l, (canvas - (b - t)) / 2 - t), char, fill=255, font=font)
    return (np.asarray(img) > 127).astype(np.uint8) * 255


def skeleton_points(binary: np.ndarray) -> np.ndarray:
    import cv2
    skel = cv2.ximgproc.thinning(binary)
    ys, xs = np.nonzero(skel)
    return np.stack([xs, ys], axis=1).astype(float)


def kmeans_points(pts: np.ndarray, k: int = N_POINTS, iters: int = 15) -> np.ndarray:
    """k points spread evenly over `pts`. Deterministic: farthest-point init, then Lloyd."""
    if len(pts) == 0:
        raise ValueError("empty glyph")
    if len(pts) <= k:
        return pts[np.arange(k) % len(pts)]
    order = np.lexsort((pts[:, 0], pts[:, 1]))
    centres = [pts[order[0]]]
    d = np.linalg.norm(pts - centres[0], axis=1)
    for _ in range(k - 1):
        centres.append(pts[d.argmax()])
        d = np.minimum(d, np.linalg.norm(pts - centres[-1], axis=1))
    c = np.asarray(centres)
    for _ in range(iters):
        assign = np.linalg.norm(pts[:, None, :] - c[None], axis=2).argmin(axis=1)
        for j in range(k):
            members = pts[assign == j]
            if len(members):
                c[j] = members.mean(axis=0)
    return c


def glyph_cloud(char: str, font_path: Path) -> np.ndarray | None:
    pts = skeleton_points(render(char, font_path))
    if len(pts) < 3:
        return None                      # font has no (visible) glyph for this character
    return normalize(kmeans_points(pts))


def available_fonts(charset: str) -> list[Path]:
    return [p for p in (find_font(n) for n in FONTS_FOR[charset]) if p is not None]


def build(charsets=("en", "th", "num"), exclude: set[str] = frozenset(), log=print) -> Recognizer:
    rec = Recognizer()
    for cs in charsets:
        fonts = [f for f in available_fonts(cs) if f.name not in exclude]
        missing = 0
        for font in fonts:
            for ch in CHARSETS[cs]:
                cloud = glyph_cloud(ch, font)
                if cloud is None:
                    missing += 1
                    continue
                rec.add(cs, ch, cloud)
        log(f"{cs}: {len(CHARSETS[cs])} characters x {len(fonts)} fonts"
            f" ({missing} glyphs missing) -> {sum(1 for _ in rec._labels.get(cs, []))} templates")
    return rec


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=ROOT / "gesturectl" / "data" / "templates.json")
    p.add_argument("--list", action="store_true", help="list the fonts found and exit")
    args = p.parse_args(argv)
    if args.list:
        for cs in FONTS_FOR:
            print(cs, [f.name for f in available_fonts(cs)])
        return 0
    if not all(available_fonts(cs) for cs in FONTS_FOR):
        print("no fonts found for some character set; install fonts-thai-tlwg / fonts-dejavu-core",
              file=sys.stderr)
        return 1
    rec = build()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rec.save(args.out)
    print(f"wrote {args.out} ({args.out.stat().st_size // 1024} KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
