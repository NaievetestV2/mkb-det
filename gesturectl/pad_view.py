"""Tk diagram of the imaginary gamepad (shown in the gamepad-mode window).

A DualSense-style outline with the grip annotations printed on it
(thumb = stick, squeeze middle = trigger, press index = bumper, thumb
quadrant-press = face/D-pad, open hand = Start/Back), drawn live from
each player's PadState: stick deflection, trigger fills and pressed
buttons highlight as you move. While a player's hand rest is still being
learnt the diagram is dimmed to neutral with a HOLD GRIP STILL hint, so
calibration doubles as the grip tutorial.
"""
from __future__ import annotations

import tkinter as tk

from .gamepad import NEUTRAL, PadState

BG = "#111318"
BODY = "#1d2129"
EDGE = "#3a4152"
STICK = "#2b303c"
ACCENT = "#22D3EE"
DIM = "#7d8595"
TEXT = "#e8ecf3"

_PAD_W = 340
_PAD_H = 234
_STICK_TRAVEL = 11.0      # px the stick cap moves at full deflection
_TRIGGER_W = 60.0         # px trigger bar width

_LS_C = (108, 102)
_RS_C = (196, 150)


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
        # trigger bars (fill rects resized live)
        for key, x1, label in (("lt_fill", 62, "LT"), ("rt_fill", 218, "RT")):
            cv.create_rectangle(*(ox + x1, 32, ox + x1 + _TRIGGER_W, 44),
                                outline=EDGE, fill=BODY)
            it[key] = cv.create_rectangle(*(ox + x1, 32, ox + x1, 44),
                                          outline="", fill=ACCENT)
            cv.create_text(*(ox + x1 + 30, 24), text=label, fill=DIM,
                           font=("TkDefaultFont", 9, "bold"))
        # bumpers
        for key, x1, label in (("lb", 62, "LB"), ("rb", 218, "RB")):
            it[key] = cv.create_rectangle(*(ox + x1, 50, ox + x1 + 60, 66),
                                          outline=EDGE, fill=BODY)
            cv.create_text(*(ox + x1 + 30, 58), text=label, fill=TEXT,
                           font=("TkDefaultFont", 9, "bold"))
        # body + grips (grips first so the body overlaps their tops)
        for gx in (48, 236):
            cv.create_oval(*(ox + gx, 150, ox + gx + 56, 214), fill=BODY, outline=EDGE, width=2)
        body = [(52, 78), (78, 60), (262, 60), (288, 78), (300, 128),
                (282, 190), (238, 204), (206, 168), (134, 168), (102, 204),
                (58, 190), (40, 128)]
        cv.create_polygon(*[c for x, y in body for c in (ox + x, y)],
                          smooth=True, fill=BODY, outline=EDGE, width=2)
        # sticks: base ring + travelling cap (coords rewritten live)
        for key, (cx, cy) in (("ls", _LS_C), ("rs", _RS_C)):
            x, y = at(cx, cy)
            cv.create_oval(x - 24, y - 24, x + 24, y + 24, outline=EDGE, width=2, fill=STICK)
            it[key] = cv.create_oval(x - 14, y - 14, x + 14, y + 14,
                                     outline=EDGE, fill=STICK)
        # D-pad (left cluster, Xbox layout, tucked inside the body curve)
        it["dpad"] = {
            "up": cv.create_rectangle(*(ox + 69, 132, ox + 87, 152), outline=EDGE, fill=BODY),
            "down": cv.create_rectangle(*(ox + 69, 156, ox + 87, 176), outline=EDGE, fill=BODY),
            "left": cv.create_rectangle(*(ox + 52, 145, ox + 70, 163), outline=EDGE, fill=BODY),
            "right": cv.create_rectangle(*(ox + 86, 145, ox + 104, 163), outline=EDGE, fill=BODY),
        }
        # face buttons (right cluster, PlayStation positions: Y top, B right, A bottom, X left)
        it["buttons"] = {}
        for name, bx, by in (("y", 252, 76), ("b", 280, 104), ("a", 252, 132), ("x", 224, 104)):
            x, y = at(bx, by)
            it["buttons"][name] = cv.create_oval(x - 12, y - 12, x + 12, y + 12,
                                                 outline=EDGE, fill=BODY)
            cv.create_text(x, y, text=name.upper(), fill=TEXT,
                           font=("TkDefaultFont", 9, "bold"))
        # centre buttons
        for key, cx, label in (("back", 142, "Back"), ("guide", 170, "mkb"), ("start", 198, "Start")):
            x, y = at(cx, 100)
            r = 9 if key == "guide" else 8
            it[key] = cv.create_oval(x - r, y - r, x + r, y + r, outline=EDGE, fill=BODY)
            cv.create_text(x, y - 20, text=label, fill=DIM, font=("TkDefaultFont", 7))
        # grip annotations (always visible - they teach the mapping)
        cv.create_text(*at(170, 216),
                       text="thumb = stick · squeeze middle = LT/RT · press index = LB/RB",
                       fill=DIM, font=("TkDefaultFont", 8))
        cv.create_text(*at(170, 228),
                       text="thumb quadrant press = face / D-pad · open hand = Start/Back",
                       fill=DIM, font=("TkDefaultFont", 8))
        # calibration hint (shown only while the rest is being learnt)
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
        cv.itemconfigure(it["hint"], state="normal" if calib else "hidden")
        cv.itemconfigure(it["hint_bg"], state="normal" if calib else "hidden")
        cv.itemconfigure(it["title"],
                         text=f"P{player + 1}" + (" · learning grip…" if calib else ""))
        for key, (cx, cy), lx, ly, click in (
                ("ls", _LS_C, s.lx, s.ly, "ls"), ("rs", _RS_C, s.rx, s.ry, "rs")):
            dx, dy = lx * _STICK_TRAVEL, ly * _STICK_TRAVEL
            cv.coords(it[key], ox + cx - 14 + dx, cy - 14 + dy,
                      ox + cx + 14 + dx, cy + 14 + dy)
            cv.itemconfigure(it[key], fill=ACCENT if click in s.buttons else STICK)
        for key, x1, v in (("lt_fill", 62, s.lt), ("rt_fill", 218, s.rt)):
            cv.coords(it[key], ox + x1, 32, ox + x1 + _TRIGGER_W * v, 44)
        for name, bid in it["buttons"].items():
            cv.itemconfigure(bid, fill=ACCENT if name in s.buttons else BODY)
        for name in ("lb", "rb"):
            cv.itemconfigure(it[name], fill=ACCENT if name in s.buttons else BODY)
        for name, bid in it["dpad"].items():
            cv.itemconfigure(bid, fill=ACCENT if name in s.buttons else BODY)
        for name in ("back", "start", "guide"):
            cv.itemconfigure(it[name], outline=ACCENT if name in s.buttons else EDGE)
