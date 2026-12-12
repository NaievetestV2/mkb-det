"""Remote landmark detection: frames go to a beefy PC, landmarks come back.

Split for a weak laptop (e.g. a school laptop whose CPU has no AVX, where
the MediaPipe wheel cannot run at all) + a strong home PC: this machine
captures the camera and does ALL output (mouse/keyboard/local virtual pad/
Bluetooth stay local), the remote machine only runs the detectors and
returns the landmark stream - the same AirObservation the pipeline
already consumes, so every controller above it is unchanged.

Wire protocol (TCP; run it over a private network such as Tailscale -
never expose it raw to the internet; a shared token is required):
  frame:    <d t + <I payload_len + payload>   (little-endian)
  request:  JPEG bytes of the camera frame
  handshake (first client message): t=-1.0, payload=JSON
      {"token": ..., "mode": ..., "swap_hands": bool, "num_people": int}
  response: t echoed (+1.0), payload=JSON observation (recording schema
      plus faces/hands_all/world_all); t=-2.0 = rejected handshake.

Landmarks are tiny; the JPEG upload dominates bandwidth. At 848x480 q70
it is a few Mbit/s - fine on school WiFi + home broadband. The client is
blocking (one round trip + inference per frame), so favour small frames:
capture size is the laptop's --width/--height flags.
"""
from __future__ import annotations

import json
import socket
import struct

from .detector import AirObservation

_HEADER = struct.Struct("<dI")
HANDSHAKE_T = -1.0
REJECT_T = -2.0


def _send_msg(sock: socket.socket, t: float, payload: bytes) -> None:
    sock.sendall(_HEADER.pack(t, len(payload)) + payload)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("remote detector connection closed")
        buf += chunk
    return buf


def _recv_msg(sock: socket.socket) -> tuple[float, bytes]:
    t, size = _HEADER.unpack(_recv_exact(sock, _HEADER.size))
    return t, (_recv_exact(sock, size) if size else b"")


def _round_pts(pts, nd: int):
    return [[round(float(x), nd) for x in p] for p in pts] if pts else None


def observation_to_json(obs: AirObservation) -> bytes:
    """AirObservation -> wire JSON (same rounding as recording.py)."""
    return json.dumps({
        "face": _round_pts(obs.face, 1),
        "hands": {k: _round_pts(v, 1) for k, v in obs.hands.items()},
        "world": {k: _round_pts(v, 4) for k, v in obs.world.items()},
        "faces": [_round_pts(f, 1) for f in obs.faces],
        "hands_all": [_round_pts(h, 1) for h in obs.hands_all],
        "world_all": [_round_pts(w, 4) for w in obs.world_all],
    }, separators=(",", ":")).encode()


def _to_pts(pts):
    return [tuple(p) for p in pts] if pts else None


def observation_from_json(payload: bytes) -> AirObservation:
    d = json.loads(payload)
    return AirObservation(
        face=_to_pts(d.get("face")),
        hands={k: _to_pts(v) for k, v in d.get("hands", {}).items()},
        world={k: _to_pts(v) for k, v in d.get("world", {}).items()},
        faces=[_to_pts(f) for f in d.get("faces", [])],
        hands_all=[_to_pts(h) for h in d.get("hands_all", [])],
        world_all=[_to_pts(w) for w in d.get("world_all", [])],
    )


class RemoteDetector:
    """Detector-protocol client (see module docstring): JPEG out, landmarks in."""

    def __init__(self, host: str, port: int, token: str, mode: str,
                 swap_hands: bool = False, num_people: int = 1,
                 quality: int = 70, timeout: float = 10.0):
        self._addr = (host, port)
        self._token, self._mode = token, mode
        self._swap, self._num_people = swap_hands, num_people
        self._quality, self._timeout = quality, timeout
        self._sock: socket.socket | None = None
        self._connect()          # fail fast at startup, not mid-session

    def _connect(self) -> None:
        try:
            sock = socket.create_connection(self._addr, timeout=self._timeout)
        except OSError as exc:
            raise RuntimeError(
                f"cannot reach the remote detector at {self._addr[0]}:{self._addr[1]} "
                f"({exc}); is tools/remote_detect_server.py running there, and are both "
                "machines on the same private network (e.g. Tailscale)?") from exc
        sock.settimeout(self._timeout)
        hello = json.dumps({"token": self._token, "mode": self._mode,
                            "swap_hands": self._swap,
                            "num_people": self._num_people}).encode()
        _send_msg(sock, HANDSHAKE_T, hello)
        t, payload = _recv_msg(sock)
        if t == REJECT_T:
            sock.close()
            raise RuntimeError(
                f"remote detector rejected the token ({payload.decode(errors='replace')}); "
                "MKB_DETECT_TOKEN must match on both machines")
        self._sock = sock

    def detect(self, frame_bgr, t: float) -> AirObservation:
        import cv2
        if self._sock is None:
            self._connect()
        ok, buf = cv2.imencode(".jpg", frame_bgr,
                               [cv2.IMWRITE_JPEG_QUALITY, self._quality])
        if not ok:
            return AirObservation()
        try:
            _send_msg(self._sock, t, buf.tobytes())
            _echo, payload = _recv_msg(self._sock)
        except (OSError, ConnectionError):
            self.close()         # next frame reconnects; this one reads as face-lost
            return AirObservation()
        return observation_from_json(payload)

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def __enter__(self) -> "RemoteDetector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def serve_client(conn: socket.socket, token: str, make_detector_fn) -> None:
    """One client connection: handshake, then frame -> landmarks until EOF.

    make_detector_fn(mode, swap_hands, num_people) -> detector with
    detect(frame, t) (detector.make_detector's shape, minus models/backend).
    """
    import cv2
    import numpy as np
    detector = None
    try:
        t, payload = _recv_msg(conn)
        try:
            hello = json.loads(payload) if t == HANDSHAKE_T else {}
        except (json.JSONDecodeError, UnicodeDecodeError):
            hello = {}
        if t != HANDSHAKE_T or hello.get("token") != token:
            _send_msg(conn, REJECT_T, b"bad token")
            return
        detector = make_detector_fn(hello.get("mode", "game"),
                                    bool(hello.get("swap_hands", False)),
                                    int(hello.get("num_people", 1)))
        _send_msg(conn, 0.0, b"ok")
        frames = 0
        while True:
            t, payload = _recv_msg(conn)
            frame = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            obs = detector.detect(frame, t) if frame is not None else AirObservation()
            _send_msg(conn, t, observation_to_json(obs))
            frames += 1
            if frames % 150 == 0:
                print(f"remote detector: {frames} frames served", flush=True)
    except (ConnectionError, OSError, json.JSONDecodeError, UnicodeDecodeError):
        pass
    finally:
        if detector is not None:
            try:
                detector.close()
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass


def serve(host: str, port: int, token: str, make_detector_fn) -> None:
    """Accept loop (one client at a time - a laptop driving one desktop)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(1)
        print(f"remote detector listening on {host}:{port}", flush=True)
        while True:
            conn, addr = srv.accept()
            print(f"remote detector: client {addr[0]}:{addr[1]}", flush=True)
            serve_client(conn, token, make_detector_fn)
            print("remote detector: client disconnected", flush=True)
