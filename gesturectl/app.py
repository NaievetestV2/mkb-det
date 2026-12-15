"""Tk application: camera preview window + virtual keyboard + main loop.

One GUI toolkit (Tk) for everything, on the main thread, so it behaves the same
on Windows, macOS and Linux (no cv2.imshow / Tk event-loop clash).

Keys in the preview window: Esc = quit, P = pause/resume, C = recalibrate face
(face, air, game and gamepad modes). With global_hotkeys (game modes) F8 = pause
and F9 = recalibrate also work while another window (the game) has focus.
"""
from __future__ import annotations

import math
import sys
import threading
import time
import tkinter as tk
import traceback

from . import overlay
from .camera import Camera
from .config import Config
from .detector import LandmarkDetector
from .commands import PadUpdate
from .output import Backend, Executor
from .pad_view import PadView
from .pipeline import Pipeline
from .virtual_keyboard import VirtualKeyboard

WATCHDOG_AFTER_S = 3.0    # no completed step for this long -> the loop is stuck somewhere native
WATCHDOG_POLL_S = 0.25

RECAL_COUNTDOWN = 10.0    # seconds counted 10 -> 0 after F9/C before the new neutral is
                          # sampled: the user needs time to read the prompt, put their eyes
                          # on the game and settle, or the neutral captures whatever they
                          # happened to be looking at (measured: that poisoned two sessions)


class App:
    def __init__(self, mode: str, cfg: Config, backend: Backend, camera: Camera,
                 detector: LandmarkDetector, preview: bool = True, log=print, control=None,
                 gamepad=None, global_hotkeys: bool = False,
                 startup_countdown: float = RECAL_COUNTDOWN, gamepad_players: int = 1):
        self.cfg, self.camera, self.detector, self.log = cfg, camera, detector, log
        self.root = tk.Tk()
        self.root.title(f"Gesture Control - {mode} mode  (Esc quit, P pause"
                        + (", C recalibrate" if mode != "hand" else "")
                        + (", F8/F9 anywhere)" if global_hotkeys else ")"))
        self.root.configure(bg="black")
        if preview:
            try:
                self.root.attributes("-topmost", bool(cfg.preview_always_on_top))
            except tk.TclError:
                pass    # some window managers reject -topmost; preview still works
        screen = (self.root.winfo_screenwidth(), self.root.winfo_screenheight())
        self.keyboard = VirtualKeyboard(self.root, backend)
        executor = Executor(backend, screen, cfg, on_toggle_keyboard=self.keyboard.toggle,
                            gamepad=gamepad)
        self._stage = "idle"               # current step stage, for the stuck watchdog
        self._last_step_at = time.monotonic()
        self._watchdog_reported = False
        self._watchdog_stop = threading.Event()
        self._watchdog_thread = None
        self.pipeline = Pipeline(mode, detector, executor, cfg, control=control,
                                 startup_countdown=startup_countdown,
                                 gamepad_players=gamepad_players,
                                 stage_hook=self._set_stage)
        self.preview = preview
        self.label = tk.Label(self.root, bg="black")
        if preview:
            self.label.pack()
        else:
            tk.Label(self.root, text="Preview off. Esc to quit.", fg="white", bg="black",
                     padx=20, pady=10).pack()
        self.pad_view = None
        if preview and mode == "gamepad":
            # live controller diagram: grip annotations in calibration, live
            # sticks/triggers/buttons while playing (pad_view.PadView)
            self.pad_view = PadView(self.root, players=gamepad_players)
            self.pad_view.pack()
        self.info = None
        if mode == "air":       # Tk can show Thai; cv2.putText on the preview cannot
            from tkinter import font as tkfont

            from .platform_support import thai_font
            self.info = tk.Label(self.root, bg="black", fg="#22D3EE", anchor="w",
                                 font=(thai_font(tkfont.families(self.root)), 16))
            self.info.pack(fill="x")
        self.root.bind("<Escape>", lambda e: self.quit())
        self.root.bind("<KeyPress-p>", lambda e: self.toggle_pause())
        self.root.bind("<KeyPress-P>", lambda e: self.toggle_pause())
        self.root.bind("<KeyPress-c>", lambda e: self.start_recalibration())
        self.root.bind("<KeyPress-C>", lambda e: self.start_recalibration())
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        self._photo = None
        self._failures = 0
        self._t0 = time.monotonic()
        self._running = False
        self.frames = 0
        self.recal_at: float | None = None     # countdown deadline; None = no countdown pending
        self._focus_warned_at = 0.0            # last focus warning (throttle, monotonic)
        self.hotkeys = None
        if global_hotkeys:
            from .hotkeys import GlobalHotkeys
            self.hotkeys = GlobalHotkeys()
            if not self.hotkeys.start():
                self.log("warning: global hotkeys F8/F9 unavailable; use P/C in this window")
                self.hotkeys = None
        self.log(f"screen {screen[0]}x{screen[1]}, keyboard focus mode: {self.keyboard.focus_mode}")

    def toggle_pause(self) -> None:
        self.pipeline.set_paused(not self.pipeline.paused)
        self.log("paused" if self.pipeline.paused else "resumed")

    def quit(self) -> None:
        self._running = False
        self.root.quit()

    def start_recalibration(self) -> None:
        """F9/C: count RECAL_COUNTDOWN down on the preview, then sample the new neutral."""
        if self.recal_at is None:                # a second press during the count changes nothing
            self.recal_at = time.monotonic() + RECAL_COUNTDOWN
            self.log(f"recalibrating in {RECAL_COUNTDOWN:.0f}s - look at your game and hold still")

    def handle_hotkeys(self) -> None:
        for event in self.hotkeys.drain() if self.hotkeys else ():
            if event == "pause":
                self.toggle_pause()
            elif event == "recalibrate":
                self.start_recalibration()

    def _countdown_line(self, t: float) -> str:
        """The countdown line for the preview, or "" when nothing is pending.

        F9/C samples the new neutral after RECAL_COUNTDOWN; the startup countdown is the
        same prompt before the very first neutral (see Pipeline.startup_left).
        """
        if self.recal_at is not None:
            left = self.recal_at - time.monotonic()
            if left <= 0:
                self.recal_at = None
                self.pipeline.recalibrate()
                self.log("recentred")
                return ""
            return f"recalibrating in {math.ceil(left)}s - look at your game"
        left = self.pipeline.startup_left(t)
        if left > 0:
            if self.pipeline.mode == "game":
                return (f"calibrating in {math.ceil(left)}s - look at your game, hold still, "
                        f"left hand resting still too (walk centre)")
            return f"calibrating in {math.ceil(left)}s - look at your game and hold still"
        return ""

    def _set_stage(self, stage: str) -> None:
        self._stage = stage

    def _note_step_done(self) -> None:
        self._last_step_at = time.monotonic()
        self._watchdog_reported = False

    def _watchdog_check(self, now: float | None = None) -> float | None:
        """Report a stuck loop once per episode; returns the stuck seconds or None."""
        now = time.monotonic() if now is None else now
        stuck = now - self._last_step_at
        if stuck > WATCHDOG_AFTER_S and not self._watchdog_reported:
            self._watchdog_reported = True
            print(f"app stuck for {stuck:.1f}s in stage: {self._stage}",
                  file=sys.stderr, flush=True)
            return stuck
        return None

    def _watchdog_loop(self) -> None:
        while not self._watchdog_stop.is_set():
            try:
                self._watchdog_check()
            except Exception:       # the watchdog itself must never throw
                pass
            self._watchdog_stop.wait(WATCHDOG_POLL_S)

    def _start_watchdog(self) -> None:
        if self._watchdog_thread is not None:
            return
        self._last_step_at = time.monotonic()
        self._watchdog_stop.clear()
        self._watchdog_thread = threading.Thread(target=self._watchdog_loop,
                                                 name="gesturectl-watchdog", daemon=True)
        self._watchdog_thread.start()

    def _stop_watchdog(self) -> None:
        self._watchdog_stop.set()
        if self._watchdog_thread is not None:
            self._watchdog_thread.join(timeout=1)
            self._watchdog_thread = None

    def step(self) -> None:
        """One frame, exception-proof: an exception escaping step() kills the
        Tk after() chain and the preview freezes silently (the Windows 11
        freeze) - so log it and reschedule. Exactly one reschedule per step
        on every path except a clean quit."""
        if not self._running:
            return
        try:
            delay = self._step_body()
        except Exception:
            print("warning: app step failed; the loop continues", file=sys.stderr)
            traceback.print_exc()
            delay = 100             # slower: a persistently failing step must not spin
        self._note_step_done()
        if delay is not None and self._running:
            self.root.after(delay, self.step)

    def _step_body(self) -> int | None:
        """Returns the ms delay before the next step, or None when quitting."""
        self._stage = "camera"
        self.handle_hotkeys()
        frame = self.camera.read()
        if frame is None:
            if not getattr(self.camera, "stalled", False):
                return 5            # reader thread has no new frame yet: not a failure
            self._failures += 1
            if self._failures >= self.cfg.camera_retries:
                self.log(f"camera returned no image {self._failures} times in a row - stopping")
                self.quit()
                return None
            return 30
        self._failures = 0
        t = time.monotonic() - self._t0
        line = self._countdown_line(t)           # countdown tick: fires pipeline.recalibrate at 0
        result = self.pipeline.process(frame, t)   # stage_hook marks detect/control/execute
        if self.pad_view is not None:
            ctrl = getattr(self.pipeline, "control", None)
            for cmd in result.commands:
                if isinstance(cmd, PadUpdate):
                    calib = False
                    players = getattr(ctrl, "players", None)
                    if players and cmd.player < len(players):
                        lh, rh = players[cmd.player]
                        calib = lh.rest is None or rh.rest is None
                    self.pad_view.set_state(cmd.player, cmd.state, calibrating=calib)
        self.frames += 1
        focus_warn = (self.pipeline.mode == "game"
                      and getattr(self.pipeline.control, "keys", None)
                      and self.root.focus_get() is not None)
        if focus_warn:
            # Walk keys go to the FOCUSED window (XTest/SendInput): with this preview
            # focused they iterate in our own window and the game never moves, while
            # the status line happily shows HELD (play13; repeated Windows 11).
            # Warn in the window itself too - the log line is invisible in
            # windowed/GUI launches with no console.
            now = time.monotonic()
            if now - self._focus_warned_at > 10.0:
                self._focus_warned_at = now
                self.log("walking keys held but THIS window has focus - click the game window!")
        self._stage = "render"
        if self.preview:
            status = ([line] if line else []) + result.status
            if focus_warn:
                status.append("keys held but THIS window has focus - click the game window!")
            view = overlay.draw(frame, result.points, status, self.pipeline.paused,
                                ink=result.ink, wheel=result.wheel)
            self._show(view)
        if self.info is not None and self.info.cget("text") != result.info:
            self.info.configure(text=result.info)
        self._stage = "idle"
        return 1

    def _show(self, view_bgr) -> None:
        import cv2
        ok, buf = cv2.imencode(".ppm", view_bgr)
        if ok:
            self._photo = tk.PhotoImage(data=buf.tobytes())
            self.label.configure(image=self._photo)

    def run(self) -> int:
        self._running = True
        self._start_watchdog()
        self.root.after(0, self.step)
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            pass
        finally:
            self._stop_watchdog()
            if self.hotkeys:
                self.hotkeys.stop()
            self.pipeline.shutdown()   # release a held mouse button no matter how we exit
            self.camera.release()
            self.detector.close()
            try:
                self.root.destroy()
            except tk.TclError:
                pass
        return 0
