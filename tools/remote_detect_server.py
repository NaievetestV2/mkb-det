"""Run landmark detection for a remote laptop (see gesturectl/remote_detect.py).

On the beefy home PC (the one with AVX):

    MKB_DETECT_TOKEN=secret python tools/remote_detect_server.py 7777

On the laptop (camera + all output stay there):

    MKB_DETECT_TOKEN=secret python main.py game --remote-detect <home-pc>:7777

Use a private network (Tailscale/WireGuard) between the two machines;
never expose this port to the public internet.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gesturectl.detector import choose_backend, make_detector  # noqa: E402
from gesturectl.remote_detect import serve  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("port", nargs="?", type=int, default=7777, help="listen port (default 7777)")
    p.add_argument("--host", default="0.0.0.0",
                   help="bind address (default all interfaces; prefer the Tailscale IP)")
    p.add_argument("--token", default=os.environ.get("MKB_DETECT_TOKEN", ""),
                   help="shared secret (default: MKB_DETECT_TOKEN env)")
    p.add_argument("--models", default="models", help="folder with .task models")
    p.add_argument("--backend", choices=("auto", "mediapipe", "opencv"), default="auto")
    a = p.parse_args()
    if not a.token:
        print("error: set --token or MKB_DETECT_TOKEN (both machines must match)",
              file=sys.stderr)
        return 2
    backend = choose_backend(a.backend)

    def factory(mode, swap_hands, num_people):
        return make_detector(mode, a.models, backend, swap_hands, num_people)

    serve(a.host, a.port, a.token, factory)
    return 0


if __name__ == "__main__":
    sys.exit(main())
