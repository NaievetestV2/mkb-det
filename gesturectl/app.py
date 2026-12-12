"""Tk application: camera preview window + virtual keyboard + main loop.

One GUI toolkit (Tk) for everything, on the main thread, so it behaves the same
on Windows, macOS and Linux (no cv2.imshow / Tk event-loop clash).

Keys in the preview window: Esc = quit, P = pause/resume, C = recalibrate face
(face, air, game and gamepad modes). With global_hotkeys (game modes) F8 = pause
and F9 = recalibrate also work while another window (the game) has focus.
"""
from __future__ import annotations

import math
import time
import tkinter as tk

from . import overlay
from .camera import Camera
from .config import Config
from .detector import LandmarkDetector
from .commands import PadUpdate
from .output import Backend, Executor
from .pad_view import PadView
from .pipeline import Pipeline
from .virtual_keyboard import VirtualKeyboard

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
        screen = (self.root.winfo_screenwidth(), self.root.winfo_screenheight())
        self.keyboard = VirtualKeyboard(self.root, backend)
        executor = Executor(backend, screen, cfg, on_toggle_keyboard=self.keyboard.toggle,
                            gamepad=gamepad)
        self.pipeline = Pipeline(mode, detector, executor, cfg, control=control,
                                 startup_countdown=startup_countdown,
                                 gamepad_players=gamepad_players)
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

    def step(self) -> None:
        if not self._running:
            return
        self.handle_hotkeys()
        frame = self.camera.read()
        if frame is None:
            self._failures += 1
            if self._failures >= self.cfg.camera_retries:
                self.log(f"camera returned no image {self._failures} times in a row - stopping")
                return self.quit()
            self.root.after(30, self.step)
            return
        self._failures = 0
        t = time.monotonic() - self._t0
        line = self._countdown_line(t)           # countdown tick: fires pipeline.recalibrate at 0
        result = self.pipeline.process(frame, t)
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
        if (self.pipeline.mode == "game" and getattr(self.pipeline.control, "keys", None)
                and self.root.focus_get() is not None):
            # Walk keys go to the FOCUSED window (XTest): with this preview focused they
            # iterate in our own window and the game never moves, while the status line
            # happily shows HELD (play13). Warn instead of letting it look broken.
            now = time.monotonic()
            if now - self._focus_warned_at > 10.0:
                self._focus_warned_at = now
                self.log("walking keys held but THIS window has focus - click the game window!")
        if self.preview:
            status = ([line] if line else []) + result.status
            view = overlay.draw(frame, result.points, status, self.pipeline.paused,
                                ink=result.ink)
            self._show(view)
        if self.info is not None and self.info.cget("text") != result.info:
            self.info.configure(text=result.info)
        self.root.after(1, self.step)

    def _show(self, view_bgr) -> None:
        import cv2
        ok, buf = cv2.imencode(".ppm", view_bgr)
        if ok:
            self._photo = tk.PhotoImage(data=buf.tobytes())
            self.label.configure(image=self._photo)

    def run(self) -> int:
        self._running = True
        self.root.after(0, self.step)
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            pass
        finally:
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
