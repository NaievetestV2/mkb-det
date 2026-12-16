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
python tools/record_labels.py PREFIX   # landmarks + the real pad's buttons/sticks, one clock
python tools/pad_eval.py PREFIX --emit # stick direction vs the pad, per-button P/R, best rule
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
   `BodyStick`'s give-up is **spread-guarded** (only a >=5-frame stretch spanning <0.06 fw per
   axis qualifies - a sweeping hand's turning points drift 0.15+ fw and never do, measured
   play5/play12); status shows "learning rest place" meanwhile, and the game-mode countdown
   prompt names the left-hand step. `F9`/`recalibrate()` resets all of them.
4. **OneEuro timestamps must strictly increase.** If `t` goes backwards the filter freezes and
   `update()` keeps returning the previous value — tests must thread the returned `t` along.
5. **Look motion is continuous, not per-frame jumps:** `HeadLook` is rate control for yaw
   (head as a stick - deflection past `look_deadzone` -> turn rate, past `look_recenter` the
   centre chases) and bounded follow for pitch (dy steps toward the nod target, vy=0);
   `MotionPump` (output.py) emits small `MoveBy` steps at 120 Hz and stops itself 0.3 s after
   frames stop. Games read movementX/Y under pointer lock, so absolute moves are wrong.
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

## Fixes made in the first real-use session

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

> The look numbers in fix 1 were retuned again later — the current set lives in
> `config.py` and in the findings section below; trust neither this list nor old
> screenshots over `config.py`.

## Findings — measured this session (head-look v2 + face loss)

### Face loss: the face is backlit, not cropped (root cause)

Symptom: "turning right often makes the detection disappear, turning left is safe".
Established by replaying real recorded frames through MediaPipe offline
(IMAGE mode, `tools/diag_look.py`'s detector path + frame dumps in `/tmp/opencode/diag_snap/`):

- Offline IMAGE-mode detection **reproduces the live failures frame-for-frame** →
  it is frame content, not VIDEO-mode tracking and not our code.
- **The face is crushed to near-black**: face-box luminance 6–16/255, skin pixels
  10–30, while the background around the head reads 53–91 and a bright band behind/above
  the head 138–255 (strong backlight; frame median 17). The detector sits at its margin.
- Lowering `min_face_detection/presence_confidence` to 0.1–0.2 recovers *some* frames
  but never the extreme-yaw ones (they fail even at 0.01) → thresholds are not the fix.
- Mirroring the frame flips which failures recover → the left/right asymmetry is
  **which cheek is lit**, not anatomy or handedness. The losing side flips between
  sessions (play sessions lost the right more, diag3 the left) with the lighting.
- Losses happen at yaw rate ≈ 0 (not motion blur); face width at loss 130–188 px.
  Live confirmation: play4's hard right turn (yaw +0.6…+1.07) went `FACE LOST` mid-turn.
- **`FaceRegion`/`SearchRegion` are ruled out**: at this face size the ROI box is
  `None` (full frame). A loss is `FaceLandmarker` returning zero faces.
- Practical fix = **light the face** (a lamp or screen glow in front of the user).
  Do not "fix" it by dropping confidence to 0.01 (buys a few frames, not the big
  turns) and do not retune `look_*` for it — Minecraft's own sensitivity slider is the
  output knob. `v4l2-ctl` is not installed here, so camera exposure cannot be
  inspected or adjusted from the CLI.

### Startup: what "start centered looking forward" does today

Verified by replaying a `--record` session through the real `GameControl`
(`recording.read` + emulated startup gate/`recalibrate()`; `tools/replay.py` does the
same for any recording, minus the gate emulation):

- After the 10 s startup countdown + recalibrate the view **is** exactly centered
  (`look x +0.00 y −0.05`) and stays there while the head is steady — startup is fine.
- **Slack-park bias (fixed after play5):** `HeadLook.held` ratchets to a stop
  `look_deadzone` (0.03 fw) short of the offset it was chasing, so after any
  look-down/up or turn-and-back cycle the view parked up to 0.03 fw off-center.
  Vertically that was `0.03/0.07 × 260 ≈ 111 px` below center — 43% of the whole
  up/down range — while the head was at neutral, creeping back only via
  `LOOK_DRIFT_TAU` (90 s, suppressed during the 30 s warm-up). Now, while the head
  itself sits at the neutral (`|off| <= look_deadzone`), `held` decays exponentially
  to exact centre (`LOOK_RECENTRE_TAU` 2 s); decay targets 0, not `off`, so pure
  jitter at neutral still moves nothing.
- **Glance slam (calmed after play5; follow model since replaced by the stick model):** full-speed continuous turning started at
  `deadzone + look_edge·look_range` = 0.086 fw, but a casual look down at the keyboard
  reads 0.14–0.21 fw → every glance dived the view at `look_speed` (800, matched to the
  *transient* follow speed of a quick turn — the wrong number for a sustained spin).
  Now `look_speed` 350, `look_range_y` 0.10 (~22°) and `look_curve` 2.0 (squared: just
  past the edge creeps at ~5 px/s, full speed needs a deliberate ~39°). Replay of play5
  with the new numbers: frames with |v| > 1 fell 106 → 15, max |vy| 800 → 340.
- **Recentering the game camera at launch is impossible from outside the game**: we
  only send mouse deltas and cannot read the camera's pitch. Only an in-game mod
  (client-side "level view" keybind) or a cheats-on `/tp` can do it; the user accepted
  dropping the request.
- Run-level face presence is misleading: play4 read 69% faceless, but that is the
  food break — 92.8% face in the first 10 min, 0% while away (min 10→70), 85–93%
  after. Use per-slice or yaw-conditioned stats, not whole-run aggregates.

### play5 (lit face): lighting confirmed, two regressions traced

- **Face loss gone live:** with a lamp in front of the face, play5 (68 s) read 100%
  face presence, zero loss runs — vs play4's first 68 s at 95.2% with 13 loss runs,
  all at big yaw. The backlighting root cause above is confirmed fixed by lighting,
  not by any code change.
- **"Walking got worse" = `BodyStick` give-up latch (fixed):** no hand was in frame
  for the first ~44 s; the left hand then entered already sweeping up/down (amplitude
  ±1.6 fw). Samples reset every frame, so at the 45-frame give-up the rest latched
  onto the single sample just kept — mid-sweep, y ≈ 0 — and every later sweep extreme
  read as full W/S (DOWN s at offset y +0.79, UP 0.3 s later at −0.05, …). The longest
  still stretch before the cap was the sweep's top turning point (6 frames, y −1.28),
  so even a HeadTracker-style best-stretch give-up would latch an extreme. Fixed by
  dropping the give-up for `BodyStick` (invariant 3): rest only from `REST_FRAMES`
  still frames; replay of play5 now emits no walk keys during the sweep.
- **"Spinning more crazy" = the fb6173a retune (calmed):** `look_speed` 350→800
  (matched to transient follow speed, wrong for sustained spin), `look_range_y`
  0.12→0.07, plus losses no longer freeze the view mid-turn now that the face stays
  lit. Vertical did most of it (play5 replay: |v| > 1 on 106/683 frames, vy = 800).
  Retuned back (350 / 0.10 / curve 2.0) — see the glance-slam bullet above.

### Research: stick-model turning (play6 redesign, user-requested)

User diagnosis after play6 ("turning is completely shit... it's moving then pausing and then
moving again which when it moves again the movement has to catch up"): the follow-then-saturate
model moves, stops at its offset, then must catch up - a stutter. They proposed a gamepad-stick
model with an error room around centre, weighted deflection, continuous turn while leaned, and
auto-recentering of the centre so 360s are repeated pushes inside comfortable neck travel.
Research first (2026-12-10), findings:

- **PlayAbility** (commercial head-tracking): head yaw/pitch already shipped as gamepad **stick
  axes** with angle limits for full deflection + a deadzone resting area, plus a mouse
  "Continuous Mode" explicitly "for continuous in-game camera rotation". Relative (mouse-like)
  mode is the recommended one for games. Our redesign is this, with automatic recentring added.
- **Head-pointing studies** (e.g. MarkerMouse, gyro/opto head mouse): position vs velocity
  (rate) control compared - rate control suits smooth large-range motion; exponential-after-
  deadzone transfer functions are standard in head-mouse systems.
- **OpenTrack practice**: rotation deadzone is kept *small* (0.03-0.2 in tracker units) with
  curves + Accela adaptive smoothing; their wiki warns a steep centre drifts/oscillates and a
  completely flat centre feels dead - prefer a smooth shallow centre. Adopted as: modest
  deadband (0.05 fw) + expo weighting (`look_curve`) over the whole active range, not a huge
  hard dead zone. (Our measured rest jitter ~0.01 fw makes 0.05 a ~5-sigma room.)
- **Gamepad sticks**: expo curves (slow near centre for micro-correction, fast at extremes);
  deadzone just above the noise/drift level (~4-6%) - matches 0.05 fw ≈ 4 deg yaw.
- **Recentring**: TrackIR/OpenTrack centre is a manual hotkey. Ours is automatic: past
  `look_recenter` (0.34 fw ≈ 26 deg yaw; comfortable neck rotation is ~30-45 deg, anatomical
  max 70-90 deg) the neutral chases the pose at `LOOK_RECENTRE_CHASE` 0.25 fw/s with a latch
  (engage past the limit, disengage only at the inner point - without the latch the chase
  stops at the limit and parks at full rate, measured in tests). Pitch chase at 0.16 fw.
- **Minecraft gain**: at the default 50% sensitivity, yaw ≈ 0.15 deg/px, so `look_speed` 350 px/s
  ≈ 52 deg/s sustained - a 180 in ~3.4 s at full deflection. The in-game slider stays the
  output knob; do not chase it in code.
- Trade-off accepted: in stick semantics, looking down at the keyboard *is* a deflection, so
  the view pitches while you glance (replay play6: pitch turning on 49% of frames in a
  test-heavy session). The knobs are `look_deadzone`/`look_range_y`; do not re-add follow mode
  to fix glances - the user chose stick deliberately after living with follow.

Implemented as `HeadLook` v3: pure rate (dx/dy always 0; `look_follow`/`look_edge` removed),
slew-limited deflection (`LOOK_SLEW_RATE`), posture drift now per-axis and small-offset-only
so it cannot eat deliberate leans. Tests rewritten around stick semantics
(`test_head_is_a_stick_deadband_then_weighted_turn`,
`test_a_turn_held_far_past_the_recentre_keeps_turning_gently`, …).

### play7 (stick v3 live): gain was the violence, pitch corkscrewed on yaw

User live verdict: correction zone works, continuous looking works, but leaning a little past
the deadband "rotates 360 degrees in half a second" and the view "moves rapidly into an obtuse
triangle". Replay of play7 (236 s, 10.0 fps steady, face 99.8%) traced both:

- **Gain, not the model:** |vx| sat at the 350 px/s cap for 208 frames; longest episode
  integrated 977 px. The user plays at **~100% Minecraft sensitivity** (≈0.61 deg/px, measured
  formula `1.2*(0.6s+0.2)^3`), so 350 px/s was ~215 deg/s sustained. `look_speed` is now
  150 px/s (~92 deg/s max at their sens), `look_curve` 2.0 so just past the deadband creeps
  at ~4 deg/s. Do not raise it back without re-measuring in deg/s at the user's sens.
- **Yaw-pitch coupling (the corkscrew):** raw pitch droops to −0.09…−0.11 fw when yaw is
  −0.5…−0.6 (2D forehead/chin landmarks under yaw; corr(yaw,pitch)=+0.43), so pitch saturated
  during left turns - both axes >200 px/s on 163 frames. Fixes: `look_range_y` 0.10→0.16,
  `look_recenter_y` 0.16→0.22, and pitch authority fades with yaw deflection
  (`LOOK_PITCH_YAW_RANGE` 0.5 fw to `LOOK_PITCH_YAW_FLOOR` 0.25). Replay: diagonal frames
  163→5, |vy| p90 350→30. A true fix would use MediaPipe's 3D pose matrix - noted, not done.

### play8 (hybrid pitch): the 360-degree pitch spin was chase + coupling

User verdict: correction zone works, continuous yaw works but is still too fast and
"adjusts way too much" (overshoot); looking up/down felt like a full 360 rotation instead
of looking up/down; possibly related to their slanted face. Replay (196 s, steady 10 fps):

- **Pitch spun for 12.5 s straight** (t=181-194): the user was simply holding a left turn
  (raw yaw ≈ −0.5) the whole time. Two stacked causes: (a) the old forehead/chin pitch
  measure drooped −0.07…−0.14 fw under that yaw, and (b) pitch *rate* + pitch chase kept
  the rate alive indefinitely while deflected. Fixes: pitch measure switched to the eye
  line in `head_angles` (offline on play7+8 landmarks: corr(yaw,pitch) +0.43/+0.20 → −0.06/−0.10,
  and flat through the whole 13 s window; the user's slanted-face baseline is absorbed by
  calibration either way), and pitch is now a bounded **follow** (`look_pitch_follow` px at
  full nod, dy steps toward target, vy always 0) with no chase. Replay: that window drifts
  5 px in 13 s; pitch_pos is bounded ±120 px by construction. TrackIR-style absolute pitch
  is the established pattern for a clamped axis - yaw keeps stick+chase (unbounded), pitch
  follows. `look_recenter_y` removed.
- **Yaw overshoot**: gain 150→120 px/s (~73 deg/s at their 100% sens), curve 2.0→2.5, and
  the game-mode tracker smoothing loosened (`HeadTracker(min_cutoff=2.0, beta=0.3)` vs face
  mode's 1.0/0.1) because filter lag at 10 fps is what "adjusts way too much" feels like;
  the 0.05 fw deadband absorbs the extra jitter. Median |vx| on play8 replay: 18→6 px/s.
- Long-term proper fix for coupling remains MediaPipe's 3D facial transformation matrix;
  the eye-line measure is the measured-good 2D approximation. Note `head_angles` pitch
  changed definition for face mode too (same decoupling benefit; synth tests still pass).

### play9: garbage past the table edge, chase-unwind spin (user's mouse analogy)

User verdict: pitch follow "doesn't work"; their key insight - drag a mouse down far enough
and Minecraft would spin 360 looking straight down, but cable+table edge physically prevent
it; the camera is likely too sensitive. They asked for research on comparable projects first.
Findings (Tracky Mouse/evia­cam, PhoenixHeadTracker, OpenTrack, FPS camera math):

- Established tools bound the valid range explicitly: Tracky Mouse point mode recentres by
  pushing the cursor to the screen edge; OpenTrack/Phoenix use absolute mapping with designed
  saturation + a centre key; FPS cameras clamp pitch at ±89.x deg because at the clamp yaw
  degenerates (gimbal zone: spin-around-your-feet). A physical mouse has a hard table edge;
  landmark measures have no such stop - past ~65 deg yaw they whip.
- Play9 replay confirms: at raw yaw −0.95…−1.13 the eye-pitch measure itself swung
  0.25→0.53 fw in 0.6 s and vx flipped −120→+120 within a second (t=111-114 window) - we
  were following garbage. Second failure: after chase moved the centre right, returning the
  head to screen centre read as a large opposite deflection (full-rate unwind spin).
- Fixes: **valid-range freeze** past `LOOK_YAW_VALID` 0.85 fw from the calibration heading
  (table edge; state kept, slew resumes on return); **snap-back** - if the head physically
  returns to the calibration heading after a chase, the centre snaps to it (only when the
  centre actually moved, else small leans would eat the neutral); yaw damped 60% at full
  pitch travel (`LOOK_YAW_PITCH_DAMP`); pitch slew slowed (`LOOK_PITCH_SLEW_RATE` 0.8 fw/s);
  `look_pitch_follow` 120→90 px (~55 deg, clear of the clamp). Replay: pitch bounded ±90,
  median |vx| 2 px/s, p90 80→47.

### play10: the grid was too small (user: widen everything)

User verdict: "not working since beginning... you mapped a safe zone, and outside that safe
zone ~45 degrees is like a small grid when it's supposed to be a big grid, way bigger."
Measured deflections (play9+10): |defl_yaw| p50 0.11-0.12 fw, p90 0.26-0.29, max 0.38-0.59 -
against a full-rate range of 0.28 fw, so the top of the user's actual travel had nowhere
to go (saturation -> chase -> freeze all within ~21-26 deg). Widened to match the range
actually used: `look_range` 0.28->0.55 fw (~42 deg), `look_recenter` 0.34->0.70 (~54 deg;
valid freeze stays 0.85), `look_curve` 2.5->1.5 (the wide range itself spreads response),
`look_range_y` 0.20->0.30. Safe zone: yaw deadband 0.05->0.08 fw (~6 deg) and a **separate
pitch deadband** `look_deadzone_y` 0.04 (eye-pitch fw/deg is ~2.4x smaller than yaw, so a
shared deadband left ordinary small nods dead - pitch "not working" at session start was
partly this: neutral/baseline were fine, response just never engaged). Replay play9 on the
wide grid: |vx| p90 80->41 px/s. Neck-travel note: chase now engages at ~54 deg instead of
26 - the user's explicit trade for a big grid; snap-back still stops the return instantly.

### play11: wider still — finer response (user chose the option explicitly)

Play10's widening (range 0.55) saturated on only 2% of frames, yet the user still called
it not big enough ("like 100x bigger"). Asked with measured numbers on the table, they
chose "wider range, finer response" over a huge safe zone or absolute 1:1. Applied:
`look_range` 0.55->0.85 fw (~65 deg, full rate only at the valid edge), deadband
0.08->0.12 fw (~9 deg), curve 1.5->1.2 (near-linear), pitch range 0.30->0.45 and pitch
deadband 0.04->0.06 with it; `look_recenter` default moved past the valid freeze (0.95)
so the chase retires by default - turning around is repeated pushes, and the snap-back
still covers custom narrow configs (tested on one). Replay play11: |vx| p50 0 / p75 9 /
p90 28 px/s (was 14/50 at the 0.55 grid, 80+ narrow) - response now proportional across
the leans actually used. If the user still feels it too coarse/fast, the remaining knob
is `look_speed` in deg/s at their 100% MC sens - do not re-narrow the range.

### play12: sequential pulses + rushed startup (walking)

Two complaints: walking dead again, and movement back to "sequential mouse inputs instead of
continuous" (the widest grid was "better but still not working due to the aforementioned fact").

- **Walking:** replay shows the left hand was simply absent for t=10-50 s and moving when it
  appeared; the first full still stretch completed at t=80 s (of 107). No give-up can invent a
  rest that was never held - but the countdown prompt never mentioned the hand, so it now
  does for game mode. `BodyStick` also regained a give-up, now guarded by measured stillness
  (longest stretch with <0.06 fw spread; sweep turning points at 0.15-0.19 fw can never
  qualify - verified offline on play5+play12 landmarks, invariant 3 updated).
- **Sequential feel:** at the widest grid the p90 lean produced ~13 px/s - the 120 Hz pump
  emits that as isolated 1px pulses (~0.2 s apart), which reads as sequential steps, not the
  continuous locked motion of the play8 rates. Fix is gain shaping, not grid narrowing:
  `look_curve` 1.2->1.0 (linear) and `look_speed` 120->180 (max ~110 deg/s only at a ~65 deg
  lean; typical leans now 20-50 px/s continuous). Pitch grid back to responsive
  (`look_range_y` 0.45->0.30, deadband_y 0.06->0.04; play12 pitch_pos only reached
  -17..+21 px on the wide pitch grid - too weak to notice).

### play13: deep research (user-asleep autonomous session)

User verdict: walking keys show HELD (W/A/S/D) but the character doesn't move; head movement
"warping around instead of rotating smoothly". They demanded deep research into comparable
projects before more assumptions, and authorized live mouse/key experiments. Findings:

- **Walking keys were never broken in logic**: play13 replay shows sustained holds
  (W 2.3-3.5 s, S 8.1 s) and the rest learnt at t=22 s. Live experiment (pynput, same backend
  path, Minecraft focused+pointer-locked, screenshot diff): W-only 1.5 s -> diff 105 (huge,
  character definitely walked), mouse-only 120 px -> diff 20. Delivery works when the game
  window has focus. XTest key/motion events go to the focused window; with our Tk preview
  focused they iterate in our own window while status still shows HELD - and singleplayer
  design pauses when unfocused. Fix: `App` now warns (throttled log) when walk keys are held
  while our window has focus: "click the game window!"; README startup says the same.
- **Warping = rate stepping at 10 fps.** Tracky Mouse (1j01/tracky-mouse, MediaPipe-based):
  joystick mode ramps speed over **2.5 s of held deflection** (`pow(time/2500, 1.2)` ×
  `pow(distanceFactor, 1.0)`), deadzone = 30% of max magnitude, vector clamped to a circle
  (`joystickMaxMagnitude` 0.2) to stop angle jitter at extremes; head-tilt OneEuro at
  freq 60, mincutoff 0.01, beta 5.0. eViacam (`wxutil/mousecontrol.cpp`): velocity **low-pass
  filter** at the output stage + acceleration-by-distance array + sub-pixel delta threshold.
  PhoenixHeadTracker: gyro Euler degrees -> OpenTrack absolute curves + centre key.
  Adopted: asymmetric rate ramp in `HeadLook` (`LOOK_RATE_RAMP_TAU` 0.45 s attack, instant
  release) - brief leans stay gentle, held leans ease up smoothly, easing back stops at once.
  Play13 replay frame-delta p90 7->5 px/s at higher rates.
- pynput `mouse.Controller.move(dx,dy)` verified relative (position += delta) - backend
  semantics were never the warp source.

### play14 (live, real camera - user present): yaw still too fast, pitch park

User live verdict: turn rate still too fast; looking up/down "still doesn't work".
Replay of the session recording (`live_play14.jsonl`, 100% face presence):

- **Yaw too fast:** post-calibration |vx| p90 40 px/s, p99 68, max 110 (≈24°/s typical,
  67°/s peaks at the user's ~100% MC sens, 0.61°/px), and the rate *sustains* while the
  head is held turned, so aim corrections overshoot. Retuned: `look_speed` 180→140,
  `look_curve` 1.0→1.4. Replay of the same recording under the new numbers: moving-frame
  p90 52→29 px/s, max 110→75.
- **Pitch park (root cause of "up/down doesn't work"):** pitch follow worked early
  (pitch_pos −77…+44 in the first 50 s), but the working posture settled at raw pitch
  +0.09…+0.16 fw above the calibration neutral and stayed there for minutes. `_drift`
  only absorbs offsets ≤1.5×deadband — 0.045 fw for pitch, below the measured ~0.1 fw
  posture sink — so the neutral never adapted and pitch_pos parked ~+30 px (≈18° down)
  for the rest of the session; nods moved it only ±15 px around the park. Fix: pitch
  drift guard is now `LOOK_DRIFT_PITCH_GUARD` 0.12 fw; replay shows late-session
  pitch_pos back at 0…+12 px. Also `look_range_y` 0.30→0.22, `look_deadzone_y`
  0.04→0.03: a natural down-nod measures only ~+0.18 fw in the eye-pitch measure
  (up ~−0.26), so 0.30 left down-nods at half travel. Replay travel: −90…+64 px
  (was −77…+44). Regression test:
  `test_a_settled_pitch_posture_within_the_sink_guard_becomes_neutral`.
- **Virtual-camera verification (user away):** pixel-warping a frontal photo does NOT
  fake yaw — MediaPipe landmarks follow learned priors (a 194 px nose warp reads
  ~0.06 fw; ≥300 px loses the face). Real yawed photos track perfectly (Germanicus
  bust three-quarter view +0.361 fw, sd 0.0000 over 10 runs; mirrored −0.370). Fed via
  v4l2loopback (`yuyv422` pipe to ffmpeg; cv2.VideoWriter cannot open V4L2 in OpenCV
  5.1): the live chain confirmed — the recording shows sustained vx ≈ ±57 px/s during
  yaw phases, exactly 0.0 at neutral over 40k frames, view frozen with no face.
  Harness note: killing the feed mid-session starves the camera and the app exits via
  its 10-failure fail-safe (by design — one "clean test" run commanded nothing because
  the app had already exited).
- **Delivery was the gain bug (user: "turns too far and too fast"):** pynput's X11
  `mouse.move()` is NOT a relative-motion event — it queries the pointer position and
  sets it +delta via an absolute MotionNotify warp (`pynput/mouse/_xorg.py`). Under
  GLFW pointer lock (warp-back to centre after raw events) that multiplies deltas.
  Measured in Minecraft: 120 px commanded turned the view ~15° via a kernel uinput
  relative device, ~70–90° via one pynput move, ~40–60° via 1px steps (MotionPump).
  The uinput figure matches MC sensitivity 0.5 = 0.15°/px (options.txt) — so the
  play7 "user at ~100% sens (0.61°/px)" inference was this amplification wearing a
  sensitivity costume, and every `look_speed` retune since was calibrated against
  multiplied delivery. Fix: `output.UInputRelativeMover` (evdev uinput REL_X/REL_Y,
  Linux; added to requirements.txt) for the MotionPump look path, pynput fallback
  elsewhere; gains rescaled to honest pixels: `look_speed` 140→260 (~39°/s at full
  lean), `look_pitch_follow` 90→200 (~30°; the old 90 acted like ~360 px amplified).
  Lock-detection note for future debugging: XQueryPointer position still tracks
  synthetic core motion while locked, so "position didn't move" does NOT detect
  lock — the user's eyes (no cursor visible + view rotates) do. Synthetic XTest
  clicks also do not engage GLFW pointer lock; a physical click does.
- **play15 live (user: "first success in ages" on the uinput path):** feel verdicts —
  yaw ~6% slow (→ `look_speed` 276), pitch travel too small at hard nods (→ edge boost
  in `_pitch_target`: past `look_range_y` travel keeps growing at
  `LOOK_PITCH_EDGE_BOOST` 0.5/unit to a `LOOK_PITCH_EDGE_MAX` 1.5x cap ≈45° at a full
  hard nod; the `LOOK_YAW_VALID` freeze still guards true breakage), Esc made easier
  (left V-sign `index+middle` also taps Esc beside thumb+pinky). **GUI-cursor mode +
  on-screen keyboard (new, user-requested):** left `middle+ring` toggles
  `GameControl.gui_mode` — head deflection drives the pointer at `GUI_CURSOR_SPEED`
  1100 px/s (expo), pitch-follow dy suppressed (pitch_pos still tracks internally, so
  exit has no jump), walk/sprint suppressed (sneak kept for shift-click), right-hand
  click/scroll poses unchanged (fist = click/drag, index = right-click). Left
  `thumb+index` toggles the existing `VirtualKeyboard` popup, which types into the
  focused window without stealing focus (x11-override-redirect) — inventory clicking,
  creative-menu search typing and chat all work head-only. Must keep working on
  Windows and in browser clones (EaglercraftX/mcraft.fun): uinput is Linux-only and
  Windows now has its own relative mover (`Win32RelativeMover`, SendInput) - the old
  claim that "the pynput fallback is honest on Windows" was WRONG, see the Windows
  rotation finding below; menus unlock the pointer in browsers too, and browser Esc rides
  pointer-lock exit. Tests: `test_hard_nod_past_the_comfort_range_keeps_gaining_pitch_travel`,
  `test_gui_cursor_mode_steers_the_pointer_and_suppresses_walking`,
  `test_gui_keyboard_pose_and_easy_esc_pose`.
- **play15 follow-ups (user live verdicts):** yaw +1% more (→279); pitch still could
  not reach full up/down — edge boost strengthened 0.5→2.0 and cap 1.5→2.9x follow
  (~87° at a nod to the detection limit; ordinary nods unchanged, the
  `LOOK_YAW_VALID` freeze still guards breakage), with the yaw-damp factor clamped
  ≥0 (at 2.9x the unclamped factor would reverse yaw sign); ring/pinky extension
  relaxed in `PoseTracker` (3D enter 120°/exit 145° vs 95°/130° for index/middle;
  2D reach counts at 88% of PIP) — isolated ring/pinky cannot reach the straight
  band; inventory moved off bare-thumb to `thumb+middle` (bare thumb fired whenever
  a fist formed/opened, opening inventory constantly). Test:
  `test_ring_and_pinky_count_extended_at_relaxed_curls`.
- **play18 follow-ups:** on-screen keyboard defaults to English (`KeyboardState.thai
  = False`; the ไทย/EN button still toggles). Pitch: replaying play18, looking UP
  already reached the 2.9x cap (−580 px) but DOWN stuck at +131 px (~20°) — the
  eye-line measure saturates downward at ~+0.18 fw (hard-nod max) while upward
  travels to −0.38 fw, and raw pitch jumps >0.06 fw/frame near full nod (the
  "glitches out at 80 degrees" zone the user reported). Fix: `_pitch_target` uses
  an asymmetric down range `LOOK_PITCH_RANGE_DOWN` 0.11 fw so a natural hard
  down-nod reaches the same edge cap, plus a pitch-travel slew limit
  `LOOK_PITCH_POS_RATE` 600 px/s in `_pitch_dy` so glitch frames glide instead of
  snapping. Replay of the same play18 recording: down travel +131 → +422 px on
  brief glances (a held hard nod reaches the cap, per
  `test_hard_nod_past_the_comfort_range_keeps_gaining_pitch_travel`).
- **Linux virtual pad is native evdev now, not vgamepad:** vgamepad 0.2.0's Linux
  backend builds its uinput objects but no kernel device ever appears (verified by
  evdev enumeration before/after; 0.0.8 won't build on py3.12).
  `VGamepadBackend` on Linux uses `_Evdev360Pad` (evdev UInput, Xbox VID/PID
  045e:028e, `_pad_writes` mapping); Windows keeps vgamepad/ViGEm
  (requirements.txt: vgamepad win32-only, evdev linux). Smoke-verified live:
  `main.py gamepad` registers `mkb-det Gamepad` in /dev/input while running and
  removes it on exit; `--bluetooth` smoke also clean (adapter alias
  `mkb-det Pad 1`, discoverable). Watch out: evdev 2.0 `AbsInfo` fields are
  `min`/`max`, not `minimum`/`maximum`.
- **Multiple Bluetooth pads = one adapter per player:** a phone pairs by adapter
  BD_ADDR, so one dongle can only ever be one discoverable pad regardless of how
  many profiles it hosts. `BtHidBackend` therefore assigns player *i* to adapter
  `hci{i}` (`BtHidPad(name, adapter=...)` binds that adapter's address on the HID
  PSMs); a player whose adapter is missing is dropped with one warning instead of
  crashing the app. Extra pads = extra USB BT dongles.
- **Remote detection (weak laptop + strong home PC, user-requested):** the
  detector seam (`detect(frame, t) -> AirObservation`) is the split point —
  `gesturectl/remote_detect.py` (TCP, token handshake, JPEG frames out /
  landmarks JSON back, recording schema + faces/hands_all/world_all) +
  `tools/remote_detect_server.py` on the AVX machine (reuses
  `detector.make_detector`) + `--remote-detect HOST:PORT` /
  `--remote-token` (or `MKB_DETECT_TOKEN`) in main.py. Camera and ALL output
  (mouse/keyboard/local pad/Bluetooth) stay on the laptop; only landmarks
  cross the network, so output latency is local. Two-hand modes only
  (air/game/gamepad). Blocking client: fps ≈ 1/(RTT + inference); loopback
  E2E measured 70–184 ms/frame with real MediaPipe. Run it over Tailscale/
  WireGuard, never raw internet; shrink with `--width 848 --height 480`.
  Tests: `tests/test_remote_detect.py` (loopback with a fake detector).
- **Triggers felt dead (play18 user report):** full LT/RT needed 80° of extra
  middle-finger bend past grip rest (`(bend-10)/70`), but a gripped middle finger
  is already near its curl limit — squeezing adds only ~15–35°, pinning triggers
  at ~0.1–0.3, under most games' trigger deadzones. `trigger_range` 70→20 (full
  trigger at ~30° extra bend); the synth trigger test (straight→fully curled)
  still saturates. If a user's squeeze is weaker still, this knob is the fix.
- **Controller diagram in the status window (user-requested):**
  `gesturectl/pad_view.py` (`PadView`, Tk canvas) packs under the camera preview
  in gamepad mode: DualSense-style outline with grip annotations printed on it,
  live per-player stick caps/triggers/buttons from `PadUpdate` (App.step feeds
  it, with `calibrating = either PadHand.rest is None`), and a HOLD GRIP STILL
  panel while the rest is being learnt — calibration doubles as the grip
  tutorial. Screenshot-verified via a demo window; test
  `test_pad_view_shows_live_state_and_calibration_hint`.
- **Grip disambiguation fixes (play18 user reports):** "moving the stick moves the
  buttons" — a button press now arms only after the thumb reaches ≥0.34 hand sizes
  (well past full stick travel) and retracts (`PAD_PRESS_REACH`), so ordinary stick
  pushes never become presses; stick travel shortened (`stick_range` 0.22→0.13,
  `stick_deadzone` 0.05→0.03) so full deflection is a short push, not a stretch;
  LB/RB bend threshold 25°→12° (same gripped-finger trap as the triggers). The pad
  already speaks Xbox semantics end-to-end (ABXY/LB/RB/LT/RT/LS/RS/Back/Start/Guide
  names; Xbox VID/PID on the local evdev pad and vgamepad on Windows; diagram
  redrawn to the Xbox silhouette layout per the user's reference image). The
  Bluetooth pad stays generic HID — Android/Windows/Linux hosts accept it as a
  gamepad, iOS does not (see Multi-person section). Follow-up same session: user
  confirmed RB fixed; diagram redrawn again to their physical pad's PS layout
  (D-pad top-left, sticks bottom — the first redraw had Xbox-asymmetric sticks,
  which read as "right stick swapped with the arrows"); stick travel shortened
  again (`stick_range` 0.13→0.10, deadzone 0.03→0.02) after "thumb has to reach
  too far for the left joystick" — if a specific direction is still far, suspect
  2D projection of forward pushes and add per-axis gain next.
- **Buttons by thumb zone, not reach-retract (play18 follow-up):** "everything feels
  so apart, my thumbs are not that long" — the ≥0.34 hand-size reach-then-retract
  excursion was too far. Presses are now positional like the physical pad: thumb
  past `PAD_PRESS_ENTER` 0.16 (just beyond full stick travel 0.10) in a quadrant
  IS that button, held while there, exit hysteresis at `PAD_PRESS_EXIT` 0.12;
  stick reads 0 while pressing. Stick travel unchanged this round.
- **Buttons back to reach-retract, shorter (zone model failed live):** replaying
  the user's two-player recording showed the thumb sat past the 0.16 zone in
  ~99% of frames (median offset ~0.95 hand sizes from the learnt rest — natural
  grip drift/rotation swamps any positional zone), freezing the stick ("joycons
  stop moving after 2 secs", wrong-direction feel from rest bias). Presses are
  reach-then-retract again but at `PAD_PRESS_REACH` 0.20 / retract 0.07 (half the
  old excursion), and the thumb rest now auto-centres slowly while the thumb is
  inside the stick neighbourhood (deliberate pushes never adapt). Same recording
  also exposed the 2-player bug: `AirDetector` ROI zoom cropped detection to the
  primary face, so player 2 was never detected — multi-person now searches the
  full frame, and recordings store faces/hands_all/world_all.
- **Stick rest follows the play grip (play18 live, "joycons rarely move / wrong
  direction / stop after 2 secs"):** replaying the user's recording showed the
  thumb sitting a median ~0.9–1.2 hand sizes from the startup-learnt rest — the
  rest was learnt from presenting open hands, not the play grip, biasing every
  direction. Fixes in `PadHand`: rest samples only count outside the fully-open
  presenting pose (never-gripped keeps waiting instead of latching nothing),
  near-centre fast re-centring (existing), plus slow re-centring
  (0.004/frame) whenever the thumb is steady and not pressing, so a habitual
  settle point becomes the centre within ~a minute of play. Tests:
  `test_rest_is_learnt_from_grip_pose_not_presenting_hands`,
  `test_steady_thumb_recentres_a_biased_rest`.
- **Stick-up eaten + press flicker (play18 follow-up):** one-player recording
  replay showed up-excursions exist (off.y p5 ≈ −0.5) but face/D-pad buttons fired
  ~80% of frames: reach stayed pegged (thumb rarely returns under 0.08 to reset
  it), so inward wobbles kept re-triggering presses, and the dominant-axis button
  flickered during retracts ("mixing up X/Y/A/B/arrows"); meanwhile the fast
  near-centre adaptation (gate < stick_range) absorbed small up-pushes within
  ~2 s ("only down works"). Fixes: fast adapt gate narrowed to <2× deadzone,
  slow adapt 0.004→0.0025, press reach/retract 0.20/0.07→0.24/0.10, and the
  pressed button is latched from the reach-peak direction until the thumb
  returns to centre.
- **Press classification by trigger-moment position (play18 follow-up):** thumbs
  arc upward when reaching for the face cluster, so latching the button from
  the reach-peak direction kept firing Y ("keeps switching to Y, right side
  barely works"). The latched button now comes from the thumb offset at the
  trigger moment (where the thumb actually landed), reach eased back to 0.20
  (velocity gate + smoothing keep wobble presses out). A labeled physical-pad
  recording attempt (pad presented to camera, rest learnt mid-raise, mostly
  setup/idle) was not usable for a palm-frame remodel — that derivation needs
  a play-grip labeled take; deferred.
- **Press classification by cluster-relative peak (play18 follow-up):** trigger-
  moment classification changed nothing live (thumb still mid-arc, Y-biased).
  Buttons now classify by the reach-peak vector relative to a cluster centre
  forward of the stick rest (right (+0.06,-0.20), left (-0.06,-0.20) hand sizes —
  physical pad geometry: A/D-pad-down nearest the stick, Y/D-pad-up farthest),
  latched until thumb returns to centre; reach eased 0.24→0.14, retract 0.10→0.07
  (velocity gate + smoothing keep wobble presses out).
- **Physical-pad labeled recording (user idea):** replaying the first attempt
  (pad presented to the camera, unlabeled order) was chaotic — rest learnt
  mid-raise. The reliable version: user holds a real DualShock-style pad in
  play grip while `tools/record_pad.py` timestamps its evdev inputs on the
  same monotonic clock as the landmark recording, synced offline by
  cross-correlation. Also found/fixed in the same round: slow re-centring had
  a dead band (its gate was ≥stick_range while the fast gate was <2×deadzone,
  leaving mag≈0.10 un-adapted and saturated; slow gate now ≥2×deadzone), and
  thumb offsets are smoothed (0.6) with presses velocity-gated to actual
  retract motion.

- **Thumb height gates rest adaptation (play18):** stick caps sit raised and
  buttons flush, so thumb height above the palm plane (world landmarks,
  `_palm_height`: signed distance to the p5/p9/p17 plane, hand sizes) separates
  thumb-on-cap from thumb lifted to reach/present. Rest samples include height
  (slack 0.05) and both re-centring paths only adapt while |height − rest
  height| < 0.05 — a lifted thumb can no longer drag the centre. Press-by-
  height-drop was NOT shipped: the labeled physical-pad take was mostly
  setup/idle (height↔buttons correlation ~0.04 at best sync lag), so no
  validated threshold exists yet; needs a play-grip labeled take.

- **Thumb measured in 3D palm frame + stick click (play18):** `PadHand.thumb`
  now returns palm coordinates (index→pinky / wrist→middle axes, world 3D when
  available, 2D fallback) instead of image-frame offsets, with orientation sign
  from palm chirality (`off.x = orient·Δpx`, `off.y = −Δpy`) — verified against
  synth geometry and real-hand recordings (rotation no longer swings the stick;
  forward pushes register via depth). Stick click (L3/R3) fires when the thumb
  is in the stick zone and its height above the palm plane drops ≥0.04 hand
  sizes below rest height (caps raised, buttons flush). Synth tests pass via the
  2D fallback path (flat worlds).

### play20: "moves quite randomly" was a flipping axis, not the mapping

The 3D palm-frame thumb was already rotation-proof in synth data, but on real recordings it
was random. Measured on `one_players2.jsonl` / `two_players2.jsonl` (`/tmp/opencode/analyze_axes.py`):

- **The palm chirality sign flipped on 4-12% of frames** (left 12.4%, right 12.4%/8.7%/4.0%
  per file). Holding an imaginary pad means the palm is edge-on to the camera: |cross(ay,ax).z|
  has p50 only 0.13-0.24 and p5 0.009-0.07, so the sign is noise. Every flip inverted the whole
  stick x axis (`off.x = orient·Δpx`). Fix: latch the sign from the rest frames (`_orients`
  median) and never read it per frame.
- **Jitter ≈ travel**: palm-frame frame-to-frame jitter is 0.06-0.09 hand sizes while
  `stick_range` was 0.10 - i.e. the whole stick was noise, deadzone 0.02. Now smoothed
  (EMA 0.35) with `stick_deadzone` 0.08 and `stick_range` 0.30 (measured deliberate travel
  0.35-0.45/hand-size each way, p90 |off| 0.26-0.49).
- **Stick click fired on most frames**: the old height test `abs(hgt) < abs(rh) - 0.04` compared
  absolute values (sign-meaningless) and 0.04 sat below the 0.05 jitter, so L3/R3 toggled
  sprint/crouch constantly. Removed - a height drop cannot be told from the lift with one camera.
- **Physical model (user's own description, taken as the spec):** "the stick stays with ur hand,
  u reset it to center when needed... the stick resets after u lift finger up... u lift ur hands
  up from the sticks and press down on a specific small area near the stick... ur hand is level
  or goes on a ball curve." Implemented as a spring-return stick: while the thumb is lifted
  (|height - rest| > 0.18, release 0.10; measured |dh| p50 0.02-0.05, p90 0.17-0.30) the stick
  reads 0; **landing back near the take-off spot becomes the new centre** and the offset is
  measured from there, so posture drift (play18: ~0.9 hand sizes) can never bias a direction.
  Landing *away* from the take-off spot (≥0.14, with ≥3 lifted updates) presses the button of
  that dominant direction, held until the next lift. Lifting at the cap frees the thumb; a stick
  release lands where it took off and can never press a button.
- Auto-recentring is gone: it fought held pushes (1.5%/frame of a deliberate push decayed away
  over 3 s) and the user controls the centre themselves. Rest learning at startup is unchanged.

Replay of `one_players2.jsonl` (9990 frames) under the new model: stick output non-zero on
10.0% (left) / 4.6% (right) of frames with 0.1-0.2 full sign flips per minute and |off| p90
0.26/0.49 when pushed; presses are only the lift-and-land ones (`/tmp/opencode/replay_pad.py`).

### play21: the chirality sign was the "right moves left"; button -> stick was a state bug

Two live symptoms after play20: "sometimes even when u move right it moves left" and "when u
press a button it doesnt go back to joystick". Both are code bugs, both now covered by tests.

- **The stick x came from a per-frame palm chirality sign** (`-sign(cross(ay,ax).z)`), which is
  degenerate exactly in a gamepad grip: the palms are edge-on to the camera, so the 2D cross has
  p50 only |0.13-0.34| and its sign flips on 4-12% of frames - every flip inverting the whole x
  axis. The sign is now a property of the HAND SIDE alone (`PadHand._orient`), which is what the
  anatomy says and what the recordings show: the right hand's index->pinky axis has ax.x median
  -0.14 (88% of frames negative, i.e. the pinky knuckle is the user's right of the index), the
  left +0.11. The synth `grip()` helper now builds the MIRRORED (real grip) shape - the flat
  "palm to camera, fingers up" synth hand above is the presenting pose, so every synthetic
  gamepad test had been validating the wrong absolute sign.
- **Button -> stick return was misread as a new press**: lifting off a held button and putting
  the thumb back on the stick is a landing >=PAD_LAND_MOVE away from the *take-off* spot (which
  was the button), so it latched the button pointing at the stick and the stick stayed dead.
  Coming from a button now always means spring return; the landing spot becomes the centre.
- **The thumb-height lift is the noisiest signal we have** (10-40% of real frames cross the 0.18
  threshold for 1-2 frames, and 4+ frame runs are common), so nothing it triggers may be
  destructive: a lift shorter than PAD_LIFT_FRAMES is ignored outright (no zero, no re-centre),
  a landing within 0.08 of the take-off spot or within 0.10 of the stick just re-centres (a
  re-centre is harmless if spurious), a press needs >=0.14 of travel, and a lift that lasts
  longer than PAD_LIFT_GIVE_UP (12 frames ~1.2 s) re-learns the height baseline and gives the
  stick back - a drifted height baseline can no longer leave the stick dead.
- Replaying one_players2 through the new model: button-held frames 26.6% -> 0.5-2.1%, press
  episodes 9 (left) / 19 (right) in 15 min, full-sign stick flips 0-1 per session, and no
  lift ever reached the give-up cap.
- **Reference for buttons (researched, not used yet):** every hand-tracking -> controller bridge
  maps buttons to thumb-to-fingertip PINCHES, not to thumb height - ALVR's "Hand tracking
  controller bindings" (trigger = thumb+index pinch, Y/B = thumb+middle, X/A = thumb+ring,
  menu = thumb+little) and UmeFrame do exactly that, and 2D pinch distance is the one landmark
  measure MediaPipe is reliably good at. Measured on the user's recordings, pinch distances are
  well separated (thumb->index p1 0.04-0.09, p50 0.48-0.72 hand sizes), so a 3-frame-debounced
  pinch at ~0.12 is a viable **fallback** for the face buttons / D-pad if the lift-and-land
  mapping still misbehaves live. Not added now: it would double the ways a button can fire and
  the lift path needs a fair live test first.

### play22: labeled takes (real pad as ground truth), LT drift

Live after play21: "almost impossible to press the buttons" (and "lt also keeps getting held
sometimes"), with an explicit request: *a thing that trains by copying the real Bluetooth
controller's input, mapped to the gesture - with evaluation later*. Built the two halves of
that loop first, because guessing the press mapping again is exactly what has failed so far:

- **`tools/record_labels.py PREFIX`** records hand landmarks and the physical pad's evdev
  events in one process with one clock: `PREFIX.jsonl` (the usual `--record` schema) +
  `PREFIX.btns.jsonl` (header `t0` + absolute-time key/ABS events + guided-prompt marks).
  The pad is the ground truth; with no pad it falls back to a guided "press B now" script,
  which works but labels only what the script asked for. One-process recording removes the
  cross-correlation guessing the old two-terminal `tools/record_pad.py` needed.
- **`tools/pad_eval.py PREFIX [--emit]`** is the evaluation: (1) frames where the real stick
  is pushed past half are compared axis by axis with the app's stick (a reversed axis prints
  `right stick x is REVERSED` - the "moves the other way" bug shows up in seconds instead of a
  play session); (2) per-button precision/recall of the shipped mapper against the pad;
  (3) every candidate measure (four pinch distances, four finger curls, thumb offset from the
  learnt centre, thumb height) is fitted as a single-threshold rule per button and ranked by
  F1, with `--emit` printing the thresholds to paste into the mapping. `best_rule` is O(n log n)
  and refuses equal values as thresholds (a constant measure otherwise "separates" frames by
  sort order). Tests: `tests/test_pad_tools.py` (synthetic take -> pinch ranks top; a
  deliberate axis mismatch is reported reversed; two held buttons both count; hat axes are one
  direction at a time).
- **Pinch distances must be measured in the landmarks' own space**: the first real take came
  back with `pinch_index 624` because the 2-D pixel distance was divided by the 3-D
  (metre-scale) hand size.
- **LT held ("lt keeps getting held sometimes")** is baseline drift of the middle-curl rest:
  the rest is learnt once at startup, the hand settles into a tighter grip, and every extra
  degree reads as a squeeze for the rest of the session. `PadHand` now has a one-sided,
  slow trigger baseline (`_trig_base`, 8 s tau, fast while the trigger reads <0.30) that only
  ever learns a *tighter* grip and never adapts above `PAD_TRIGGER_GUARD` 0.60, so a
  deliberate squeeze (>=0.6) is never eaten; the bend is EMA-smoothed (`PAD_TRIGGER_SMOOTH`)
  so curl jitter cannot flick LT. Replay one_players2: LT>0.05 14.1% -> 12.2%, and the
  longest LT run there is a genuine 17 s full squeeze (curl 118-130 vs rest 87), untouched.
  Tests: `test_a_settled_tighter_grip_does_not_hold_the_trigger`,
  `test_a_deliberate_squeeze_is_not_eaten_by_the_trigger_drift` (synth hands cannot make a
  partial curl - `bent_middle(deg)` bends the middle finger out of the palm plane in world z).
- **Presses made easier at the user's request**: a landing now also presses when the thumb is
  already >=0.14 from the stick centre (not only when it travelled >=0.14 from the take-off
  spot), because the lift and the sideways travel are one ball-curve motion and the take-off
  spot is measured one frame into it. A landing within `PAD_LAND_RESWAY` 0.08 of the take-off
  spot stays a spring return (a stick released at full tilt must not press that direction -
  `test_landing_where_it_lifted_is_not_a_button` caught exactly that). Replay: one_players2
  button-held 0.5-2.1% -> 2.8-5.6%, same press episodes (the presses hold longer).
- Not done yet, and deliberately so: switching the face buttons/D-pad to ALVR-style pinches.
  The take from the user decides it - the tool ranks pinch vs curl vs lift on *their* hands,
  then the mapping changes once, with numbers before and after.
- **lab1 (first user take): framing, not the pad.** 1,564 frames, pad events perfect
  (sticks pushed 818/340 frames), but **zero hands in any frame** - face 97%, pad held in
  the lap below the camera, so every measure was empty and the eval printed 14 meaningless
  rows. Face buttons were also ~0.5 s taps. Fixes: `record_labels` defaults to the app's
  1280x720, prints `hands in frame: X%` every 5 s and warns at the end; `pad_eval` prints
  per-hand presence + a named warning, the stick report distinguishes pad-pushed/app-still,
  and lt/rt are now scored from the trigger floats (they are analogue, never in
  `PadState.buttons`, so they read 0 forever). Retake protocol: pad up at chest height, both
  hands in frame, each button held 2-3 s.
- **lab2 (real pad held up): that protocol is invalid - the pad occludes the palms.** Hands
  seen 40% (best in the last 20 s), face buttons were taps (a 8f, b 6f, x 6f, y 1f, bumpers/
  triggers never pressed) and stick agreement was chance-level (L 48%/38%, R 36%/18% on small
  n) - garbage landmarks, NOT evidence of a sign bug; nothing was flipped on it. The empty
  imaginary grip is what the tracker sees well, so training moved to guided air gestures:
  `record_labels --no-pad` prompts buttons AND stick directions (`stick_l_up` ... in
  `STICK_PROMPTS`); `pad_eval.guided_stick_report` checks app axis sign on those marks on
  clean landmarks. Live counter now requires BOTH hands. Test:
  `test_guided_stick_prompts_check_direction_on_clean_landmarks`.
- **lab3 (guided lift-and-land, performed deliberately): lift-and-land cannot HOLD a button.**
  879 frames, each prompt held ~3 s. Right stick confirmed (90%/90% on prompted pushes);
  lift-and-land recall ~0 for a/b/x/up/right - during the holds the median thumb offset was
  ~0.00 hand sizes (land, then settle back to centre) and |dh| only spiked transiently
  (max 0.4, median at rest level), so there is no held signal to latch. Rest position also
  wanders 0.1-0.27 hand sizes between segments, re-confirming why positional zones die.
  Left-side prompts mostly lost the left hand (hands at y~600-660/720, bottom edge; `left`
  prompt present 1/31 frames) - left stick remains unproven, not reversed. Also found:
  **LB stuck on 50.5% of frames** (left index rest learnt at 77 deg vs ~125 deg grip;
  right rest 132 deg, fine) - the bumper now has the trigger's drift baseline
  (`_bump_base`, unconditional slow adapt: stuck bend 20-50 deg overlaps a deliberate
  press, duration separates them; a >10 s deliberate hold self-releases). Replay: LB
  50.5% -> 16.3%.
- **lab4 (guided pinch, thumb-to-curled-fingertip style): pinch contact is strong,
  finger identity is mushy - and a low-quality take must not flip stick signs.** Hands in
  frame only 54%/59% (segments 0-26% for a/up/stick_l_down), pinch medians during prompts
  0.18-0.52 across ALL fingers (thumb pressing curled fingers shrinks every distance;
  during the middle pinch, index was closest at 0.18). Guided stick re-measured 38%/16% -
  but recounting rest changes showed the centre moved only 3x (the other 11-16 changes are
  height-baseline give-up relearns, by design), so this is take quality (present 19-57% in
  stick segments, inconsistent pushes), NOT a reversal: lab3's clean segments (90-100%
  presence, 90%/90%) remain the stick evidence. `guided_stick_report` now only counts
  seen-hand frames and says so. Buttons implemented as pinch v2 anyway, because contact is
  the strongest held signal found: candidate fingertip must be EXTENDED past its grip curl
  (`PINCH_EXTEND`, needs ring/pinky rest curls - rest tuple is now 7 fields) or truly
  touching (`PINCH_CONTACT`); closest gated fingertip wins, debounced; lift-and-land latch
  removed (lab3), pinch landings never recentre, recentres rate-limited
  (`PAD_RECENTRE_MIN`/`_STICK_MIN`). Synth `grip()` thumb moved to the measured real-grip
  distance (~0.69 hand sizes from the folded index tip) so stick pushes don't false-fire.
  lab5 (extend-to-meet-thumb instruction, hands centre-frame) tunes the thresholds.
- **Live after pinch v1: "stick not moving properly, pinch takes forever to register".**
  Root causes in code, fixed: (1) live pinch distances were computed on 2D image landmarks
  while every threshold came from lab4's WORLD-landmark measurements - in an edge-on grip
  the 2D hand-size normaliser collapses and distances inflate past the gates, so pinches
  rarely registered; pinch now uses world landmarks when available (2D fallback).
  (2) a latched pinch froze the stick (`_off_s` held at 0) until the distance drifted past
  exit hysteresis - a hard stick push now releases a loose pinch at once
  (`PINCH_STICK_OVERRIDE`, but only when the finger is no longer extended, since genuine
  pinch spots are far from centre too); true contact (< `PINCH_CONTACT` 0.26) fires on the
  first frame, no debounce wait. (3) offset EMA 0.35 -> 0.45 (push settles ~0.4 s not
  ~0.8 s at 10 fps). Lab4 replaying under the looser gates fires more buttons (its
  thumb-to-curled-fingertip style mostly registers via contact, finger identity still
  weak) - lab5 extend-style remains the tuning take.
- **gay.jsonl live: "left stick only goes top right, right stick only goes top left" +
  pinch over-firing.** Replay showed the startup-learnt centre sat ~0.37 hand sizes off the
  right thumb's play spot (constant full-left/up bias) and NEVER corrected: landings were
  rejected because the thumb travels 0.09-0.49 hand sizes during lifts (moved>=RESWAY and
  not near-centre -> no recentre by design), most lifts outlasted the height give-up (which
  ended the lift state, so the landing was never processed), and the pinch_near guard
  (0.35) blocked the rest. Fixes: landings after a give-up still count (judged against the
  pre-lift height reference, since the give-up relearns rh to the lifted height); a
  *travelled* landing (>=0.08) recentres (rate-limited 25f) - that IS the user's
  "put it down, that's centre" model; same-spot landings need a >=5-frame clear lift +
  50f rate limit (separates deliberate push-release from height noise during a held push);
  pinch_near guard tightened to true contact (0.20). Pinch gates tightened too
  (ENTER index .26/middle .36/ring .46/pinky .55, CONTACT .20; latched 20% -> 12-13% of
  gay frames). Gay replay after fixes: centre moves 3x/5x, raw offset medians ~0.00 both
  hands, stick quadrants spread all directions. Regression tests:
  `test_a_landing_after_the_give_up_still_recentres` (+ landing-rule updates).
- **gay.jsonl #2 (live): corners eaten by centre creep, pinch during pushes, edge hands.**
  Centre moves settled at (right) −0.47 and (left) y+0.29 - every travelled landing
  recentred FULLY, so pushing a corner then lifting there made the corner the centre and
  unreachable after. Recentring is now partial (`PAD_RECENTRE_PULL` 0.4 toward the landing
  spot): startup bias converges over a few lift cycles, corners survive. Up travel is
  anatomically ~half of down (raw ranges L y −0.11..+0.32, R −0.19..+0.25), so full up was
  unreachable at gain 1.5 - up gain is now 2.3 (max-up on gay: −0.94/−1.00). Pinch during
  pushes persisted through the speed gate (slow deliberate pushes): the gate is now
  *differential extension* - the pinched finger must extend >22 deg past rest AND >8 deg
  more than the most-extended other finger; thumb-to-curled-fingertip contact never fires
  (indistinguishable from a push). Gay replay: pinch-during-push right 71f -> 13f, left
  11f -> 0f. Hands present only ~35% (wrists at the bottom edge) drove the intermittent
  inversion: a hand with wrist/thumb/knuckles outside the frame now rests the stick
  instead of deflecting on hallucinated landmarks (`PadHand.update(..., size)` edge gate).
  Tests: `test_thumb_at_a_curled_fingertip_is_not_a_pinch` (replaces fast-pass-through),
  `test_pinch_needs_a_differentially_extended_finger`,
  `test_a_hand_half_out_of_frame_rests_the_stick`.
- **gay.jsonl #3 live ("same as the game-mode view problem - reach too big, tracking
  disappears at the spot; need it working before tomorrow"): travel distance was the
  problem, sim-verified on the recording.** Full deflection needed 0.30 hand sizes of thumb
  drag; far pushes shift the hand out of frame and my edge gate (which included the WRIST)
  zeroed the stick exactly at full deflection. Sim on gay: dz .05/range .15 drifts at centre
  (med 0.16) - rejected; **dz .06/range .18** chosen (right downR coverage 16->78 frames,
  left gains up-left, rest drift ~0.05). Edge gate now ignores wrist-only exits and uses a
  0.08 margin on thumb/knuckles only. Config comment + README updated; if too twitchy the
  user raises `stick_range` toward 0.22 in config.
- **gay.jsonl #3 live follow-up: inward extremes hard to reach.** Right centre had crept to
  palm-x −0.59 (inward side) eating leftward travel, and inward thumb travel is
  anatomically shorter (raw inward ranges ~0.2-0.38 vs outward 0.44-0.67). Fixes:
  `PAD_STICK_X_GAIN_IN` 1.7 for inward deflection (left +x, right −x), and recentring now
  clamps the centre to ±`PAD_CENTRE_CLAMP` 0.30 hand sizes of the startup centre per axis
  (`_rest0`) - gay replay: right centre deviation stops at exactly 0.30, inward saturation
  reachable both hands. Tests: `test_inward_deflection_gets_extra_gain`,
  `test_centre_creep_is_clamped_so_extremes_stay_reachable`.
- **gay.jsonl #4 live ("the thing drops detection when i go in those corners"): detector
  recall, not our code.** In the active window the left hand is absent for runs of 1-2
  frames constantly and for 5/9/19 frames mid-push while MediaPipe still returns the OTHER
  hand (43 frames with only the right, 17 with only the left) - landmarks were well inside
  the frame (the face ROI is inactive, 1% of frames), so the hand itself scores below the
  default 0.5 confidence at extreme thumb-across-palm poses and cannot re-acquire until the
  pose relaxes. Fixes: `HAND_DETECTION_CONFIDENCE`/`HAND_TRACKING_CONFIDENCE` 0.3 in
  `detector.py` (mediapipe 1.2.3 option names are `min_hand_detection_confidence`/
  `min_hand_presence_confidence`/`min_tracking_confidence`), and `PAD_GAP_FRAMES` 5:
  `PadHand` holds its last stick/button output through a <=5-frame dropout instead of
  stuttering to zero (past it the hand is really gone - the both-absent cluster at the end
  of gay.jsonl is the user lowering their hands, and it releases correctly). Replay on gay:
  mid-push blips held, hands-away still releases at 0.5 s. Tests:
  `test_a_detector_blip_holds_the_stick_but_a_real_loss_releases`.
  Note: some losses are optical - the last-present hand box reaches y 785 of 720 (below
  the frame), so bottom-corner pushes slide out of camera view; advise keeping hands
  higher / tilting the camera down if it persists.
- **Windows 11: "game mode doesnt rotate" (live): pynput's move() is an absolute warp
  on EVERY platform.** `_base.py` implements `move(dx, dy)` as `position = position +
  delta` and Windows `_position_set` is `GetCursorPos` + `SetCursorPos`: under GLFW
  pointer lock the game reads WM_INPUT raw motion only and SetCursorPos raises none, so
  the view never turns (same bug class as pynput's X11 warp, fixed there with uinput in
  play14; the earlier AGENTS claim that the Windows pynput fallback was honest
  SendInput-relative was wrong - pynput only uses SendInput for buttons). Fix:
  `Win32RelativeMover` in `output.py` posts SendInput with `MOUSEEVENTF_MOVE` (genuine
  relative motion, raw-input consumers see it); `relative_mover()` selects it on win32
  and warns once if UIPI blocks it (target window running elevated). GUI cursor mode
  keeps working (relative moves move the unlocked cursor normally). macOS still falls
  back to pynput's absolute CGEvent warp - untested there, expect the same problem
  under pointer lock. Tests: `test_windows_look_delivery_is_a_relative_sendinput_event`,
  `test_windows_platform_selects_the_sendinput_mover`.
- **Never block the Tk thread (Windows freeze, 2026-12-15).** User: app froze on
  Windows 11 ~50 s in, specifically "when u make a hand gesture". `App.step` runs on
  the Tk thread; a blocking native call there (`cap.read()` on a wedged Windows
  camera backend) or an exception escaping `step()` (kills the `after()` chain) =
  silent permanent freeze. Invariants now: (1) `Camera` reads on a daemon reader
  thread - `read()` returns only frames new since the last call (else `None`, not a
  failure); `stalled` (>0.5 s frameless) is what counts toward `camera_retries`;
  `release()` skips the real release if the reader is wedged in `read()`. (2) `step()`
  is exception-proof with exactly one reschedule per step. (3) A stage watchdog
  (3 s, stderr `app stuck for Xs in stage: Y`, once per episode, stages via
  `Pipeline.stage_hook`) is the first diagnostic for any "app froze" report - read
  its stage before guessing. pynput's Windows keyboard/mouse audit found NO blocking
  calls on the gesture path (single SendInput each; VkKeyScan/MapVirtualKey only) -
  if it still freezes live, the watchdog stage names the culprit. `Executor.execute_all`
  also wraps each command in try/except now. `tools/diag_look.py` updated to the
  non-blocking read. Follow-up same day: "keys HELD but nothing inputs" on Windows
  11 was NOT focus (play13's trap) but layout: pynput's char press resolves via
  `VkKeyScan('w')`, which finds no Latin-'w' key on a Thai layout and falls back to
  a UNICODE SendInput event (WM_CHAR only - GLFW never sees a keydown). Fix:
  `PynputBackend._key` presses single ASCII letters/digits by VIRTUAL-KEY code
  (`KeyCode.from_vk`) on win32 - layout-independent. The game-mode focus warning
  also draws into the preview status now (console log is invisible in windowed
  launches).
- **Reach-press buttons are the default (pinch legacy):** face/D-pad buttons press by
  leaving the cap, landing *still* in a cluster quadrant (right (+0.06,−0.20)/left
  (−0.06,−0.20) hs, dominant axis → Y/B/A/X or D-pad), held while the thumb stays at
  the spot; release on return (<0.14 hs), travel ≥0.12 hs from the spot, or lift-off.
  Entry needs confirmed lift + travel ≥0.08 + still touchdown (`PAD_REACH_STILL`
  0.035 hs/f, `PAD_REACH_ENTER` 0.20, confirm 2 frames) - gay.jsonl replay: 3 held
  frames L / 0 R vs 62-85% for a stillness-free latch (v1 rejected by measurement).
  Pinch (`PINCH_ENTER`/`PINCH_EXTEND`…) kept behind `pad_pinch_buttons` (default
  False; lab4 recall ~0 even legacy-gated). NOTE: lab3's land-near-centre-and-press
  style has NO positional signal and cannot fire reach-press either - the user must
  land OUT at the button spot and stay; a guided stay-out take is the missing live
  validation. Stick lightened (seasoneed "heavy to move"): `PAD_OFF_SMOOTH` 0.45→0.60
  (90% step in 2.5f vs 3.9f) + `PAD_STICK_GAIN` 1.15 module constant (effective full
  travel ~0.157 hs; config equivalent stick_range≈0.16 - don't stack both). Clicks
  loosened: `PINCH_ON/OFF` 0.35/0.50→0.42/0.57, curl bands 95/130→90/122 (raising them
  was measured BACKWARDS: fist frames fell - loosening curled-entry means LOWERING
  both); live_play14-19 replay: pinch episodes 43→74, fist unchanged-ish.
- **Multi-person pad identity (stable slots + binding hysteresis):** `assign_players`
  no longer re-sorts players by face size per frame (19 size-order swaps in 694
  two-face frames of two_players2.jsonl used to swap pads when player 2 leaned in).
  Faces match stable slots by nose position (gate 2 fw, freed after 45 missed frames,
  full reset when no face matches); a hand is a candidate only for its nearest face's
  slot; each (player, side) stays bound and rebinds only after a challenger wins 5
  consecutive frames. Player 0 now comes from `hands_all` too - the legacy
  `obs.hands` belonged to the OTHER face's neighbourhood in ~70% of two-face frames
  (the literal "player 2's hands drive pad 1"). Replay: pad teleports 59 → 18.
  `GamepadControl` owns the state dict (`_assign_state`, cleared on recalibrate);
  `players=1` is byte-for-byte the legacy path. Skin-tone identity was dropped: the
  seam is landmarks-only and recordings carry no pixels to validate colour against.
- **Air split + face wheel (default; `air_legacy: true` restores old air):** one hand
  is the mouse hand (`air_mouse_hand`, default "left" - opposite the writing-hand
  default so both keys don't collide; pinch = primary button, pose-key map), the
  other only writes strokes; with one hand visible its pinch clicks by side (solo
  fallback, so one-handed use works). Face wheel (`gesturectl/face_wheel.py`):
  wink-one-eye + open mouth held 0.45 s arms it; head yaw selects among
  `face_wheel_keys` (default tab/esc/delete/backspace/f5/home/end); closing the OTHER
  eye 0.35 s confirms (a both-eyes blink was rejected - involuntary blinks happen
  while aiming and must never fire); both-eye squeeze cancels; face loss exits
  silently. Ctrl/Alt/Shift/Cmd are REJECTED from `face_wheel_keys` by config
  validation - the face is too faulty to hold a modifier (user's rule). While the
  wheel arms/is active, HeadMouse output (wink-click, mouth keyboard toggle) is
  suppressed. Unmeasured on a real face: EAR baselines/mouth threshold/hold times are
  synthetic-tuned only. Follow-up (user spec clarified): in split mode the mouse
  HAND drives the cursor (index knuckle, hand-mode mapping, `air_hand_cursor`
  default True) - face outputs are dropped entirely and HeadMouse only feeds the
  wheel yaw; `air_hand_cursor: false` restores face steering inside split mode.
  Scroll (split mouse hand): `index+middle` held + hand moves up/down emits
  Scroll steps (`scroll_step` travel/notch, hand-mode gesture); the pose's key
  action is suppressed in split only (legacy keeps Backspace). Pinch rule
  simplified after user confusion: meaning follows WHICH hand pinches, not how
  many are visible - mouse hand = left button always, writing hand solo = right
  button (both hands up: writing pinch = nothing).
- **Frozen/GUI launch:** `python main.py --gui` (or a no-arg windowed PyInstaller
  build, or no mode without a tty) opens `gesturectl/launcher.py` - flag/config
  widgets generated from `flag_specs()` + `dataclasses.fields(Config)` (every CLI
  flag and every config field editable, Save writes config JSON, Launch validates
  via `Config.from_dict` and runs in-process); `tests/test_launcher.py` has a drift
  guard against argparse. `platform_support.resource_dir()` is the frozen-aware
  root (models/user_templates; recognizer templates are `__file__`-relative and
  bundled at the same layout). Packaging: `packaging/mkb-det.spec` (PyInstaller
  onedir, console=False, models+data bundled) + `tools/build_exe.bat/.sh` +
  `tools/build_appimage.sh` (appimagetool if present). PyInstaller is build-time-only
  - never in requirements.txt. `preview_always_on_top` config keeps the preview
  window topmost. Linux smoke build verified; the Windows .exe itself is unbuilt
  here (build on Windows with the .bat) - spec correctness inferred from the Linux
  build, Windows specifics unverified.

### Multi-person gamepad + Bluetooth HID pads (user-requested)

- **Multi-person**: `--players 1..4` **launch flag** (default 1 = unchanged; moved from
  config at user demand - player count and Bluetooth are per-launch choices, threaded
  main -> App -> Pipeline -> GamepadControl). The detector
  asks MediaPipe for that many faces and 2x hands (verified: `num_hands=8` creates fine);
  `AirObservation` gained `faces` (biggest first), `hands_all`, `world_all` alongside the
  legacy primary face/hands. `assign_players` keeps player 0 (closest) on the legacy
  HandSides path, then greedily gives each extra face the nearest unassigned hand per side
  of their nose. Each player has a PadHand pair and emits `PadUpdate(state, player=i)`
  (`PadUpdate.player` added, default 0); `VGamepadBackend`/`RecordingGamepad` keep one
  device/stream per player (player 0's `_pad`/`.states` preserved for back-compat).
  Recordings still store only the primary person (multi replay is single-player).
- **Bluetooth HID** (`gesturectl/btpad.py`, `--bluetooth` launch flag, Linux/BlueZ only):
  the PC registers an HID profile with bluetoothd (dbus) advertising a standard HID gamepad
  ("mkb-det Pad N" per player) and serves HIDP L2CAP control/interrupt channels; phones
  pair from their own Bluetooth settings - Android hosts generic HID gamepads, iOS accepts
  Bluetooth controllers - so no phone app is needed. Wire format is a 9-byte report
  (buttons/hat/axes/triggers) with a matching descriptor; the encoder is unit-tested, the
  transport is **experimental and unverified on hardware** (this dev box's venv lacks
  python-dbus - intended install is the system package; failure mode is a clear
  `GamepadUnavailable` message, never a crash). One BT device per player is structured for
  but separate BlueZ profiles per player may need distinct handling on real adapters.
  Registration chain verified live on the dev box (BlueZ 5.72): the profile object must be
  exported (Profile1 stub on a GLib loop thread) BEFORE RegisterProfile, this BlueZ takes a
  single UUID *string* (signature `osa{sv}` - an array gets UnknownMethod), D-Bus object
  paths reject hyphens (core dump in dbus-python - sanitize to [A-Za-z0-9_]), and binding
  HID PSMs 0x11/0x13 needs CAP_NET_BIND_SERVICE (NOT CAP_NET_RAW - well-known PSMs are
  gated by `l2cap_validate_bredr_psm`; verified live on kernel 7.0) on the Python binary
  (`sudo setcap cap_net_bind_service,cap_net_raw+eip $(readlink -f .venv/bin/python)`) -
  the error message says so when it happens. A wedged USB BT dongle shows as
  `Opcode 0x0c03 failed: -110` + "No default controller" while rfkill is clear: fix by
  cycling `/sys/bus/usb/devices/<dev>/authorized` 0→1 (sudo), not by restarting bluetoothd.
- **Phone called the pad "a computer" (CoD fix):** Android categorizes Bluetooth devices
  by Class of Device; the adapter classed itself Computer (0x007c0104), so the pad showed
  as a PC, not a controller. Fixed outside the repo: the adapter now classes as
  Peripheral/Gamepad **0x00000508**, persistent across bluetooth restarts via a systemd
  drop-in (`/etc/systemd/system/bluetooth.service.d/cod.conf` adds CAP_NET_ADMIN/
  CAP_NET_BIND_SERVICE/CAP_NET_RAW to bluetoothd's bounding set, plus
  `ExecStartPost=/usr/local/sbin/mkb-set-cod.sh`, which retries
  `hciconfig hci0 class 0x000508` until the interface is UP, journal markers `mkb-cod-*`).
  bluetoothd 5.72 ignores `Class=` in main.conf and `btmgmt class` hangs under systemd;
  hciconfig needs CAP_NET_RAW, which the stock bounding set lacks.
- **DualSense grip mapping** (user redesign after play13: pinky actions retired as hard to
  use): thumbs = sticks; middle-finger extra bend = analogue triggers LT/RT; index extra
  bend = LB/RB; thumb leaves the stick, reaches into a quadrant and retracts (presses
  down) = face buttons (right: up=Y, right=B, down=A, left=X) / D-pad (left), stick reads
  0 while pressing; open hand = Start/Back. `pad_*_fingers` config now only names the
  open-hand button. Thumb press detection is reach-then-retract on thumb offset
  (`PAD_PRESS_RETRACT`), which works in 2D; the 3D thumb-height signal does not separate
  from hard stick pushes in synth data (measured), so it is not used.

### Diagnostics toolkit

- `python main.py game --record FILE` → JSONL landmarks only (t, size, face, hands,
  world); replay any recording with `tools/replay.py FILE --mode game [--status]`.
- `tools/diag_look.py` — live 90 s protocol (calibrate / still / turn / still) → CSV of
  raw angles, slack-held position, range units and emitted motion; its offline
  IMAGE-mode path is also how the threshold and mirror sweeps were run on dumped frames.
- `/tmp/opencode/diag_snap/` (real frames) and `look_diag*.csv` (per-frame yaw/loss)
  are ephemeral artifacts of the root-cause work. Still missing: a loss-time pixel
  dump (env flag) so the backlighting never has to be re-derived.

### Code changes that came out of it

- `Pipeline(startup_countdown=…)` + `startup_left()`/`_gated()`: no frames reach the
  controller (and no neutral is learnt) until the countdown ends; `App` shows the
  countdown line and fires `recalibrate()` at 0. Why: a neutral caught while the user
  is still settling makes the view drift or spin for ever.
- Status is tri-state: `CALIBRATING - …` / `FACE LOST - view frozen until the face
  comes back` / `look x … y … (+-1 = edge, turns past it)`.
- `HeadLook` freeze-then-reanchor across face gaps (`LOOK_FACE_GAP`), posture-drift
  neutral (`_drift`) and slew-limited `held` (`LOOK_SLEW`) — see their docstrings.
- Post-play5: recentre pull (`LOOK_RECENTRE_TAU`), look retune (speed 350, range_y
  0.10, curve 2.0) and the `BodyStick` no-give-up latch fix above. Tests:
  `test_view_recentres_when_the_head_comes_back_to_neutral`,
  `test_walk_rest_is_not_latched_from_a_moving_hand`.
- Post-play6: `HeadLook` rewritten as stick/rate control with auto-recentre chase
  (research section above); `look_follow`/`look_edge` config keys removed (old config
  files naming them now fail `from_dict` loudly rather than silently - update by hand).

## Pending (from DEVELOPMENT_LOG.md "สิ่งที่ยังเหลือ")

User-requested feature queue (in rough priority): inventory/GUI navigation in game mode;
hotbar hold-to-repeat; PvP + casual control profiles; gesture threshold tuning. The
**chat keyboard overlay over the game window** (TV-remote grid) was deferred by the user
("we can do that later") — do not start it without asking.

Real-machine work: Windows/macOS testing; user trials for report tables 11–16; L1/L2 threshold
decisions; air-mode left/right + handwriting accuracy on a real camera; game/gamepad against
EaglercraftX/mcraft.fun and virtual gamepad on Windows; AVX-less CPU speed; user `--record`
tuning + Thai default templates; future items from report §5.5 (GUI settings page, auto-calibrate,
face-mode drag/scroll, word prediction).

Waiting on the user: one GUIDED PINCH take, extend-style (`tools/record_labels.py PREFIX
--pinch`: EXTEND the named finger out to touch the thumb and hold, hands in frame CENTER,
both-hands counter near 100%) to tune pinch thresholds and re-measure the left stick.
lab4's thumb-to-curled-fingertip style doesn't separate fingers; lab3 remains the stick
evidence (right 90%/90%) - do not flip signs on lab4.
