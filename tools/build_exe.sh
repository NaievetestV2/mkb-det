#!/usr/bin/env bash
# Build a PyInstaller onedir executable for this platform (mkb-det.exe on
# Windows via the .bat twin; a plain `mkb-det` binary on Linux/macOS).
# PyInstaller is build-time-only and installed on demand - it is NOT in
# requirements.txt.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
"$PYTHON" -m pip install pyinstaller
"$PYTHON" -m PyInstaller --noconfirm --clean packaging/mkb-det.spec

echo "Built: dist/mkb-det/mkb-det"
echo "Send the whole dist/mkb-det folder (binary + _internal with the bundled models)."
