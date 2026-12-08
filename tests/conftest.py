import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

ASSETS = Path(__file__).resolve().parent / "assets"
MODELS = ROOT / "models"


def has_display() -> bool:
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY"))
    return True


def has_tk() -> bool:
    try:
        import tkinter  # noqa: F401
        return True
    except ImportError:
        return False


needs_gui = pytest.mark.skipif(not (has_tk() and has_display()),
                               reason="needs tkinter and a display (Linux: run under xvfb-run)")
needs_models = pytest.mark.skipif(
    not ((MODELS / "hand_landmarker.task").is_file() and (MODELS / "face_landmarker.task").is_file()),
    reason="run tools/download_models.py first")
needs_assets = pytest.mark.skipif(not (ASSETS / "pointing_up.jpg").is_file(),
                                  reason="run tools/fetch_test_assets.py first")
