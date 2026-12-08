"""Download the MediaPipe hand and face landmarker models into ./models.

    python tools/download_models.py
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gesturectl.detector import MODEL_FILES, MODEL_URLS  # noqa: E402


def main(dest: Path = ROOT / "models") -> int:
    dest.mkdir(parents=True, exist_ok=True)
    for mode, name in MODEL_FILES.items():
        path = dest / name
        if path.is_file() and path.stat().st_size > 0:
            print(f"{name}: already present")
        else:
            print(f"{name}: downloading ...")
            tmp = path.with_suffix(".part")
            try:
                urllib.request.urlretrieve(MODEL_URLS[mode], tmp)
            except OSError as exc:
                print(f"  failed: {exc}", file=sys.stderr)
                tmp.unlink(missing_ok=True)
                return 1
            tmp.replace(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"  {path.stat().st_size:,} bytes  sha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
