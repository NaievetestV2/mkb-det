#!/usr/bin/env sh
# Run the whole test suite. On a Linux machine without a desktop, starts a virtual
# X server (Xvfb) and the Openbox window manager so GUI/focus tests can run.
#   tools/run_tests.sh [pytest args]     (uses $PYTHON, default: python3)
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
if [ "$(uname)" = "Linux" ] && [ -z "$DISPLAY" ] && command -v xvfb-run >/dev/null; then
  exec xvfb-run -a -s "-screen 0 1280x800x24" sh -c \
    "if command -v openbox >/dev/null; then (openbox >/dev/null 2>&1 &); export GESTURECTL_WM=openbox; sleep 1; fi; $PY -m pytest $*"
fi
exec $PY -m pytest "$@"
