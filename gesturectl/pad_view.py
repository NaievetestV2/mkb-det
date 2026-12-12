"""Tk diagram of the imaginary gamepad (shown in the gamepad-mode window).

A white PS-layout controller silhouette (D-pad top-left, both sticks
along the bottom - the user's physical pad, play18) with
the grip annotations printed under it (thumb = stick, squeeze middle =
trigger, press index = bumper, thumb quadrant-press = face/D-pad, open
hand = Start/Back), drawn live from each player's PadState: stick caps
deflect, trigger tabs fill over the shoulders, pressed buttons light up.
While a player's hand rest is still being learnt the diagram shows a
HOLD GRIP STILL panel instead of live values, so calibration doubles as
the grip tutorial.
"""
from __future__ import annotations

import tkinter as tk

from .gamepad import NEUTRAL, PadState

BG = "#111318"
BODY_L = "#ececf1"        # white shell (like the reference image)
ELEM_L = "#d9d9e1"        # unpressed element fill on the shell
STICK_L = "#c9c9d4"       # stick cap fill
DARK = "#262932"          # outlines/text on the white shell
ACCENT = "#22D3EE"
DIM = "#7d8595"
TEXT = "#e8ecf3"

_PAD_W = 340
_PAD_H = 234
_STICK_TRAVEL = 11.0      # px the stick cap moves at full deflection
_TRIGGER_H = 18.0         # px trigger tab height at full press

_LS_C = (118, 160)    # PS-style layout like the user's physical pad: D-pad
_RS_C = (232, 160)    # top-left, both sticks along the bottom, face top-right


class PadView(tk.Frame):
    """One controller diagram per player, side by side."""

    def __init__(self, master, players: int = 1):
        super().__init__(master, bg=BG)
        self._players = max(1, int(players))
        self._cv = tk.Canvas(self, width=_PAD_W * self._players, height=_PAD_H,
                             bg=BG, highlightthickness=0)
        self._cv.pack(padx=4, pady=4)
        self._items: list[dict] = []
        self._states: list[PadState] = [NEUTRAL] * self._players
        self._calib: list[bool] = [True] * self._players
        for i in range(self._players):
            self._items.append(self._draw_pad(i * _PAD_W, i))
            self._redraw(i)

    # --- drawing (static parts, once) -------------------------------------
    def _draw_pad(self, ox: int, player: int) -> dict:
        cv = self._cv

        def at(x, y):
            return (ox + x, y)

        it: dict = {}
        it["title"] = cv.create_text(*at(170, 14), text=f"P{player + 1}",
                                     fill=TEXT, font=("TkDefaultFont", 11, "bold"))
        # trigger tabs peeking over the shoulders (fill height = LT/RT value)
        for key, x1, label in (("lt_fill", 58, "LT"), ("rt_fill", 222, "RT")):
            cv.create_rectangle(ox + x1, 16, ox + x1 + 60, 34, outline=DARK, fill=BODY_L)
            it[key] = cv.create_rectangle(ox + x1, 34, ox + x1 + 60, 34,
                                          outline="", fill=ACCENT)
            cv.create_text(*(ox + x1 + 30, 10), text=label, fill=TEXT,
                           font=("TkDefaultFont", 9, "bold"))
        # bumpers behind the body's top corners (only the top strip shows)
        for key, x1, label in (("lb", 50, "LB"), ("rb", 214, "RB")):
            it[key] = cv.create_rectangle(*(ox + x1, 36, ox + x1 + 76, 58),
                                          outline=DARK, fill=BODY_L)
            cv.create_text(*(ox + x1 + 38, 47), text=label, fill=DARK,
                           font=("TkDefaultFont", 9, "bold"))
        # grips bulging below the body (drawn first; the body covers their tops)
        for gx in (44, 238):
            cv.create_oval(*(ox + gx, 146, ox + gx + 58, 214), fill=BODY_L, outline=DARK, width=2)
        # white shell silhouette (smooth polygon, concave bottom centre)
        body = [(40, 92), (58, 54), (104, 38), (236, 38), (282, 54), (300, 92),
                (304, 138), (284, 196), (246, 212), (210, 174), (130, 174),
                (94, 212), (56, 196), (36, 138)]
        cv.create_polygon(*[c for x, y in body for c in (ox + x, y)],
                          smooth=True, fill=BODY_L, outline=DARK, width=2)
        # sticks: base ring + travelling cap (coords rewritten live)
        for key, (cx, cy) in (("ls", _LS_C), ("rs", _RS_C)):
            x, y = at(cx, cy)
            cv.create_oval(x - 29, y - 29, x + 29, y + 29, outline=DARK, width=2, fill=BODY_L)
            it[key] = cv.create_oval(x - 18, y - 18, x + 18, y + 18,
                                     outline=DARK, fill=STICK_L)
        # D-pad in its circular well (top-left cluster, PS-style layout)
        x, y = at(92, 96)
        cv.create_oval(x - 26, y - 26, x + 26, y + 26, outline=DARK, width=2, fill=BODY_L)
        it["dpad"] = {
            "up": cv.create_rectangle(*(ox + 83, 74, ox + 101, 92), outline=DARK, fill=ELEM_L),
            "down": cv.create_rectangle(*(ox + 83, 100, ox + 101, 118), outline=DARK, fill=ELEM_L),
            "left": cv.create_rectangle(*(ox + 70, 87, ox + 88, 105), outline=DARK, fill=ELEM_L),
            "right": cv.create_rectangle(*(ox + 96, 87, ox + 114, 105), outline=DARK, fill=ELEM_L),
        }
        # face buttons (right cluster: Y top, B right, A bottom, X left)
        it["buttons"] = {}
        for name, bx, by in (("y", 260, 64), ("b", 288, 96), ("a", 260, 128), ("x", 224, 96)):
            x, y = at(bx, by)
            it["buttons"][name] = cv.create_oval(x - 13, y - 13, x + 13, y + 13,
                                                 outline=DARK, fill=BODY_L)
            cv.create_text(x, y, text=name.upper(), fill=DARK,
                           font=("TkDefaultFont", 9, "bold"))
        # centre buttons: Back / Guide / Start
        for key, cx, label, r in (("back", 142, "Back", 8), ("guide", 170, "mkb", 14),
                                  ("start", 198, "Start", 8)):
            x, y = at(cx, 84 if key == "guide" else 92)
            it[key] = cv.create_oval(x - r, y - r, x + r, y + r, outline=DARK, fill=BODY_L)
            if key == "guide":
                cv.create_text(x, y, text=label, fill=DARK, font=("TkDefaultFont", 8, "bold"))
            else:
                cv.create_text(x, y - 16, text=label, fill=DARK, font=("TkDefaultFont", 7))
        # grip annotations (always visible - they teach the mapping)
        cv.create_text(*at(170, 216),
                       text="thumb = stick · squeeze middle = LT/RT · press index = LB/RB",
                       fill=DIM, font=("TkDefaultFont", 8))
        cv.create_text(*at(170, 228),
                       text="thumb quadrant press = face / D-pad · open hand = Start/Back",
                       fill=DIM, font=("TkDefaultFont", 8))
        # calibration hint panel (shown only while the rest is being learnt)
        it["hint_bg"] = cv.create_rectangle(*(ox + 64, 94, ox + 276, 142),
                                            fill=BG, outline=ACCENT)
        it["hint"] = cv.create_text(
            *at(170, 118), text="HOLD GRIP STILL\nlearning your hand rest…",
            fill=ACCENT, font=("TkDefaultFont", 11, "bold"), justify="center")
        return it

    # --- live redraw --------------------------------------------------------
    def set_state(self, player: int, state: PadState, calibrating: bool = False) -> None:
        if not (0 <= player < self._players):
            return
        self._states[player] = state
        self._calib[player] = calibrating
        self._redraw(player)

    def _redraw(self, player: int) -> None:
        cv, it = self._cv, self._items[player]
        ox = player * _PAD_W
        calib = self._calib[player]
        s = NEUTRAL if calib else self._states[player].clamped()
        state = "normal" if calib else "hidden"
        cv.itemconfigure(it["hint"], state=state)
        cv.itemconfigure(it["hint_bg"], state=state)
        cv.itemconfigure(it["title"],
                         text=f"P{player + 1}" + (" · learning grip…" if calib else ""))
        for key, (cx, cy), lx, ly, click in (
                ("ls", _LS_C, s.lx, s.ly, "ls"), ("rs", _RS_C, s.rx, s.ry, "rs")):
            dx, dy = lx * _STICK_TRAVEL, ly * _STICK_TRAVEL
            cv.coords(it[key], ox + cx - 18 + dx, cy - 18 + dy,
                      ox + cx + 18 + dx, cy + 18 + dy)
            cv.itemconfigure(it[key], fill=ACCENT if click in s.buttons else STICK_L)
        for key, x1, v in (("lt_fill", 58, s.lt), ("rt_fill", 222, s.rt)):
            cv.coords(it[key], ox + x1, 34 - _TRIGGER_H * v, ox + x1 + 60, 34)
        for name, bid in it["buttons"].items():
            cv.itemconfigure(bid, fill=ACCENT if name in s.buttons else BODY_L)
        for name in ("lb", "rb", "back", "start", "guide"):
            cv.itemconfigure(it[name], fill=ACCENT if name in s.buttons else BODY_L)
        for name, bid in it["dpad"].items():
            cv.itemconfigure(bid, fill=ACCENT if name in s.buttons else ELEM_L)
