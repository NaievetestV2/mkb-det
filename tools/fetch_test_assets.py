"""Download real sample photos used by the functional tests (tests/assets/).

They are MediaPipe's own public test images (Apache License 2.0), not photos of
the project's users. They let the full MediaPipe pipeline be tested without a webcam.
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

DEST = Path(__file__).resolve().parent.parent / "tests" / "assets"
FILES = {
    "pointing_up.jpg": "https://storage.googleapis.com/mediapipe-assets/pointing_up.jpg",
    "victory.jpg": "https://storage.googleapis.com/mediapipe-assets/victory.jpg",
    "fist.jpg": "https://storage.googleapis.com/mediapipe-assets/fist.jpg",
    "thumb_up.jpg": "https://storage.googleapis.com/mediapipe-assets/thumb_up.jpg",
    "portrait.jpg": "https://storage.googleapis.com/mediapipe-assets/portrait.jpg",
}


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        path = DEST / name
        if path.is_file():
            print(f"{name}: present")
            continue
        try:
            urllib.request.urlretrieve(url, path)
            print(f"{name}: downloaded")
        except OSError as exc:
            print(f"{name}: FAILED {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
