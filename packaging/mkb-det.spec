# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for mkb-det (onedir, windowed).

Build (from the repo root, with the project venv active):
    python -m PyInstaller --noconfirm --clean packaging/mkb-det.spec
Output: dist/mkb-det/mkb-det(.exe) plus a _internal/ folder holding the
bundled MediaPipe models and the handwriting templates. Launching the exe
with no arguments opens the settings window (gesturectl.launcher), so
end users never need a terminal. PyInstaller is a build-time-only tool:
install it with `pip install pyinstaller` (the tools/build_exe.* scripts
do this) - it is deliberately NOT in requirements.txt.
"""
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

# SPECPATH is set by PyInstaller to this spec's folder (packaging/).
SPEC_DIR = Path(SPECPATH).resolve()
ROOT = SPEC_DIR if (SPEC_DIR / "main.py").is_file() else SPEC_DIR.parent

datas = []
for model in sorted((ROOT / "models").glob("*.task")):
    datas.append((str(model), "models"))
data_dir = ROOT / "gesturectl" / "data"
if data_dir.is_dir():
    # recognizer.py resolves templates relative to its own __file__, so the
    # bundled destination must keep the gesturectl/data layout.
    datas.append((str(data_dir), "gesturectl/data"))

hiddenimports = []
try:    # mediapipe loads much of itself dynamically (tasks python vision, ...)
    hiddenimports += collect_submodules("mediapipe")
except Exception:
    hiddenimports.append("mediapipe")
hiddenimports += ["pynput", "pynput.keyboard", "pynput.mouse"]
if sys.platform.startswith("win"):
    hiddenimports += ["pynput.keyboard._win32", "pynput.mouse._win32", "vgamepad"]
elif sys.platform == "darwin":
    hiddenimports += ["pynput.keyboard._darwin", "pynput.mouse._darwin"]
else:
    # Linux: evdev (uinput mouse + virtual pad) and the X11 pynput backends.
    hiddenimports += ["pynput.keyboard._xorg", "pynput.mouse._xorg", "evdev"]

icon = ROOT / "packaging" / ("mkb-det.ico" if sys.platform.startswith("win")
                             else "mkb-det.png")

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,          # onedir: binaries go to COLLECT below
    name="mkb-det",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,                      # mediapipe/opencv are already compressed well
    console=False,                  # windowed: launching opens the settings GUI
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(icon) if icon.is_file() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="mkb-det",
)
