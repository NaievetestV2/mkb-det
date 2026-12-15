#!/usr/bin/env bash
# Build dist/mkb-det.AppImage (Linux): PyInstaller onedir build (the same
# spec as the .exe) wrapped in an AppDir with desktop file + icon.
# Needs `appimagetool` on PATH to produce the final .AppImage; without it
# the script still leaves a ready-to-pack dist/AppDir and says so.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
"$PYTHON" -m pip install pyinstaller
"$PYTHON" -m PyInstaller --noconfirm --clean packaging/mkb-det.spec

APPDIR="dist/AppDir"
rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/bin" \
         "$APPDIR/usr/share/applications" \
         "$APPDIR/usr/share/icons/hicolor/256x256/apps"
cp -r dist/mkb-det "$APPDIR/usr/bin/mkb-det"
cp packaging/mkb-det.desktop "$APPDIR/mkb-det.desktop"
cp packaging/mkb-det.desktop "$APPDIR/usr/share/applications/mkb-det.desktop"
cp packaging/mkb-det.png "$APPDIR/mkb-det.png"
cp packaging/mkb-det.png "$APPDIR/usr/share/icons/hicolor/256x256/apps/mkb-det.png"
cat > "$APPDIR/AppRun" <<'EOF'
#!/bin/sh
HERE="$(dirname "$(readlink -f "${0}")")"
exec "$HERE/usr/bin/mkb-det/mkb-det" "$@"
EOF
chmod +x "$APPDIR/AppRun" "$APPDIR/usr/bin/mkb-det/mkb-det"

if command -v appimagetool >/dev/null 2>&1; then
    ARCH="${ARCH:-x86_64}" appimagetool "$APPDIR" "dist/mkb-det.AppImage"
    echo "Built: dist/mkb-det.AppImage (double-click it; the settings window opens)"
else
    echo "AppDir ready at dist/AppDir, but appimagetool was not found on PATH."
    echo "Install it (https://github.com/AppImage/appimagetool releases) or run:"
    echo "  appimagetool dist/AppDir dist/mkb-det.AppImage"
fi
