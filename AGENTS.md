# AGENTS.md — mkb-det

Gesture-based computer control (Thai school project, โรงเรียนเตรียมอุดมศึกษาพัฒนาการ, ปี 2569):
one webcam + MediaPipe drives mouse, keyboard, and game input from hand/face gestures.
Python 3.12/3.13 · OpenCV · MediaPipe 1.2.3 · pynput · Tkinter. Runs on Windows, macOS, Linux (X11 only).

User-facing docs are **Thai** (README.md, on-screen labels). Code comments, docstrings and
tests are **English**. Keep that split: Thai only in Tk label strings and Thai docs.

## Commands

```bash
source .venv/bin/activate          # always; deps live in .venv
python main.py {hand|face|air|game|gamepad}   # positional mode (see main.py --help for flags)
python -m pytest tests/ -q         # full suite (~355 pass, 40 skip on a dev box)
tools/run_tests.sh                 # same, but wraps Xvfb+openbox for headless Linux (no $DISPLAY)
python tools/download_models.py    # models/ must hold face_landmarker.task + hand_landmarker.task
```

- Baseline env failures on this headless box (NOT code bugs): `test_shipped_templates_are_reproducible_from_fonts`
  and the `test_backend_types_text_one_key_at_a_time[thai]` group need Thai fonts
  (`fonts-thai-tlwg`/`fonts-noto`); `test_pynput_moves_real_cursor` + `test_virtual_keyboard_click_does_not_steal_focus`
  need a real desktop cursor. Everything else must be green.
- Tests that need models/assets are marked `needs_models` / `needs_assets` and skip when absent.
- Config = dataclass defaults in `gesturectl/config.py`, overridden per-key from a JSON file
  (`config.example.json` only shows a subset). `Config(...)` validates (e.g. `look_deadzone <
  min(look_range, look_range_y)`, `stick_deadzone < stick_range`) — invalid values raise, and
  tests assert that. Changing a default means checking `tests/`, `README.md` (Thai docs quote
  every default) and `config.example.json`.

## Architecture

| Module | Role |
|---|---|
| `main.py` | CLI, mode selection, camera loop, clean shutdown (`detector.close()`) |
| `pipeline.py` | wires camera → detector → control → output; `--record`/replay support |
| `camera.py` | webcam capture (cv2), simulated camera for tests |
| `detector.py` | MediaPipe/OpenCV landmarker wrappers, `HandSides` (left/right), `SearchRegion`/`FaceRegion` (ROI re-centres once the target leaves it) |
| `hand_pose.py` | `PoseTracker`: hand landmarks → pose (pinch/fist/open…) via world landmarks |
| `head.py` | `head_angles` (nose vs. face outline) + `HeadTracker` (OneEuro, still-frame calibration) |
| `game_control.py` | `HeadLook` (game view), `GameControl` (walk stick), `PadHand`/`GamepadControl` (virtual gamepad logic) |
| `gamepad.py` | vgamepad/ ViGEm wrapper (Windows; experimental on Linux `/dev/uinput`; no macOS) |
| `game_keymap.py` | key/button names allowed in config |
| `output.py` | `Executor` (pynput/Recording backend) + `MotionPump` (120 Hz thread that spreads look motion between camera frames) |
| `hotkeys.py` | global F8/F9 in a **separate process** (a pynput listener thread shares the GC with MediaPipe and dies) |
| `x11_typer.py` | Thai typing on X11 by borrowing 2 spare keycodes (see invariants) |
| `filters.py` | OneEuro filter |
| `config.py` | all tunables + validation |
| `app.py` | Tk UI per mode; F8 pause / F9 recalibrate, drains `hotkeys` events |
| `cv_landmarks.py` | OpenCV DNN backend for CPUs without AVX |
| `recording.py`, `tools/` | record/replay, benchmarks, signal checks (`check_head_signal.py`) |

Game/gamepad modes are **post-report extensions** (the written report covers hand/face/air only).

## Invariants — do not break

1. **Camera image is never mirrored.** User's right hand = image left. Left/right sides are
   assigned by **position**, not MediaPipe's handedness label (wrong ~50% of the time):
   `HandSides` keeps last frame's sides (hysteresis: two-hand nearest-matching, one-hand
   nearest-previous), only then face side, only then the label. `swap_hands` config flips all of it.
2. **Units:** head/walk offsets and rest slack are in *face widths*; gamepad thumb in *hand
   sizes*; curls/triggers in degrees. All magic numbers live in `config.py` (or module constants
   next to the code that uses them) with comments giving the real-world angle.
3. **Calibration learns only from still frames.** `HeadTracker`, `BodyStick` (walk) and `PadHand`
   (gamepad rest) take a median of N frames and **restart the count when a frame is far from the
   ones collected** (a neutral/rest caught mid-motion makes the view drift or the stick read a
   constant offset for the whole session), with a give-up cap so calibration can never stick.
   `F9`/`recalibrate()` resets all of them.
4. **OneEuro timestamps must strictly increase.** If `t` goes backwards the filter freezes and
   `update()` keeps returning the previous value — tests must thread the returned `t` along.
5. **Look motion is continuous, not per-frame jumps:** `HeadLook.update` returns follow distance
   + velocity; `MotionPump` (output.py) emits small `MoveBy` steps at 120 Hz and stops itself
   0.3 s after frames stop. Games read movementX/Y under pointer lock, so absolute moves are wrong.
6. **x11_typer borrows from the live X server keymap, which outlives the process.**
   `close()` (registered with `atexit`) must give keycodes back, and `_borrowed()` reclaims
   keycodes left by killed runs — otherwise each run eats 2 keycodes and the Thai GUI tests
   eventually fail with "no spare X keycodes to borrow" (this really happened on this box).
7. **Never install `opencv-python` alongside:** mediapipe ships `opencv-contrib-python`; both
   overwrite each other's `cv2/`. Never upgrade mediapipe casually (1.2.3 pinned; model files
   `models/*.task` are version-coupled).
8. **No-AVX CPUs:** the mediapipe wheel crashes (`binary was compiled with avx`); the code
   detects that and falls back to `cv_landmarks.py` (OpenCV DNN, same model files). Keep the
   fallback import paths lazy so AVX machines never load it.
9. **Linux = X11 only** (pynput cannot drive Wayland). GUI tests therefore only make sense with
   `$DISPLAY`; `tools/run_tests.sh` provides Xvfb+openbox when absent.
10. **F8/F9 must keep working while the game has focus** — they arrive via the `hotkeys.py`
    subprocess queue (`GlobalHotkeys.drain()` in `app.handle_hotkeys`), never via Tk bindings.

## Fixes made this session (first real use)

1. **Game head-look spun constantly** ("rotates everywhere all the time"): gain cut ~4× and
   slack 3× — `look_follow` 600→260, `look_range` 0.16→0.28 (~21°), `look_range_y` 0.06→0.12,
   `look_edge` 0.5→0.8, `look_speed` 900→350, `look_deadzone` 0.004→0.012. Plus stillness-checked
   neutral in `HeadTracker` (a head turning during startup used to *become* the neutral → endless
   drift). Full speed now needs a deliberate ~39° turn; face jitter at 1–2 m is swallowed.
2. **Gamepad right hand dead** ("thumb not detected"): `PadHand` rest now learns only from a
   still hand (`PAD_REST_SLACK`/`REST_GIVE_UP`), `stick_deadzone` 0.12→0.05 and `stick_range`
   0.45→0.22 (a real ~1 cm thumb push used to fall inside the dead zone), `HandSides` hysteresis
   stops the two close-together gamepad hands from swapping sides, and the gamepad status line
   shows raw thumb position per hand (`thumb x,y`) so you can see whether the thumb is tracked.
3. **x11_typer keymap leak** (above, invariant 6).

## Pending (from DEVELOPMENT_LOG.md "สิ่งที่ยังเหลือ")

Real-machine work: Windows/macOS testing; user trials for report tables 11–16; L1/L2 threshold
decisions; air-mode left/right + handwriting accuracy on a real camera; game/gamepad against
EaglercraftX/mcraft.fun and virtual gamepad on Windows; AVX-less CPU speed; user `--record`
tuning + Thai default templates; future items from report §5.5 (GUI settings page, auto-calibrate,
face-mode drag/scroll, word prediction).
