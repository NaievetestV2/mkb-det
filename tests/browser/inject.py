"""Real OS input for tests/browser/pointer_lock.js (called by it at each step)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gesturectl.output import PynputBackend  # noqa: E402

b = PynputBackend()
step = sys.argv[1]
if step == "click":                      # a real click: browsers only lock the pointer on a user gesture
    b.move(400, 300)
    time.sleep(0.2)
    b.click("left")
elif step == "look":                     # what GameControl sends: MoveBy -> move_rel
    for _ in range(20):
        b.move_rel(10, -5)
        time.sleep(0.03)
elif step == "hold":
    b.key_down("w"); time.sleep(0.8); b.key_up("w")
    b.mouse_down("left"); time.sleep(0.3); b.mouse_up("left")
    b.mouse_down("right"); time.sleep(0.1); b.mouse_up("right")
    b.tap("e")
    b.scroll(-1)
