"""Remote detection (gesturectl/remote_detect.py): loopback protocol tests
with a fake detector - no MediaPipe/models needed."""
import socket
import threading

import numpy as np
import pytest

from gesturectl.detector import AirObservation
from gesturectl.remote_detect import (RemoteDetector, observation_from_json,
                                      observation_to_json, serve)


class FakeDetector:
    """Detector-protocol stand-in: fixed observation regardless of frame."""

    def detect(self, frame, t):
        return AirObservation(
            face=[(float(i), float(i + 1)) for i in range(478)],
            hands={"left": [(1.0, 2.0)] * 21, "right": [(3.0, 4.0)] * 21},
            world={"left": [(0.1, 0.2, 0.3)] * 21},
            faces=[[(9.0, 9.0)] * 478],
            hands_all=[[(1.0, 2.0)] * 21],
            world_all=[[(0.1, 0.2, 0.3)] * 21])

    def close(self):
        pass


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _start_server(token="secret"):
    port = _free_port()
    th = threading.Thread(
        target=serve, args=("127.0.0.1", port, token,
                            lambda mode, swap, n: FakeDetector()),
        daemon=True)
    th.start()
    for _ in range(100):                     # wait until actually listening
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            import time
            time.sleep(0.05)
    return port


def test_remote_detector_roundtrip():
    port = _start_server()
    det = RemoteDetector("127.0.0.1", port, "secret", "game")
    try:
        obs = det.detect(np.zeros((48, 64, 3), np.uint8), 1.5)
    finally:
        det.close()
    assert obs.face is not None and len(obs.face) == 478
    assert obs.face[3] == (3.0, 4.0)
    assert len(obs.hands["left"]) == 21 and len(obs.hands["right"]) == 21
    assert obs.world["left"][0] == (0.1, 0.2, 0.3)
    assert obs.faces and len(obs.faces[0]) == 478          # multiplayer fields survive
    assert obs.world_all[0][0] == (0.1, 0.2, 0.3)


def test_remote_detector_bad_token_rejected():
    port = _start_server()
    with pytest.raises(RuntimeError, match="rejected the token"):
        RemoteDetector("127.0.0.1", port, "wrong", "game")


def test_remote_detector_unreachable_is_clear_error():
    port = _free_port()
    with pytest.raises(RuntimeError, match="cannot reach the remote detector"):
        RemoteDetector("127.0.0.1", port, "secret", "game")


def test_observation_json_roundtrip():
    obs = AirObservation(
        face=[(1.26, 2.34)] * 478,
        hands={"right": [(5.0, 6.0)] * 21},
        world_all=[None, [(0.12345, 0.0, 0.0)] * 21])
    back = observation_from_json(observation_to_json(obs))
    assert back.face[0] == (1.3, 2.3)                      # rounded to 0.1 like recordings
    assert back.hands["right"][0] == (5.0, 6.0)
    assert back.world_all[0] is None and back.world_all[1][0] == (0.1235, 0.0, 0.0)
