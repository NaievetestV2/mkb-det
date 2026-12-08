"""On-screen Thai/English keyboard (report 3.7, figure 8).

Floats above other windows and does not take keyboard focus, so the characters
it sends reach the program the user is typing in. Works with a real mouse too.
"""
from __future__ import annotations

import tkinter as tk
import tkinter.font as tkfont

from . import platform_support as plat
from .keyboard_layouts import KeyboardState, key_label
from .output import Backend

BG, KEY_BG, KEY_ACTIVE, FG = "#0B1533", "#16264F", "#22D3EE", "white"


class VirtualKeyboard(tk.Toplevel):
    def __init__(self, root: tk.Misc, typer: Backend, font_size: int = 18,
                 non_activating: bool = True):
        super().__init__(root, bg=BG)
        self.typer = typer
        self.state_ = KeyboardState()
        self.title("Virtual Keyboard")
        self.attributes("-topmost", True)
        self.font = (plat.thai_font(tkfont.families(self)), font_size)
        self.focus_mode = plat.make_non_activating(self) if non_activating else "normal"
        if non_activating and plat.needs_drag_handle():
            self._add_drag_handle()
        self.keys = tk.Frame(self, bg=BG)
        self.keys.pack(padx=8, pady=8)
        self.buttons: dict[str, tk.Button] = {}
        self.draw()
        self.withdraw()
        self.update_idletasks()   # X11: a withdraw+deiconify in one idle cycle leaves the window 'iconic'

    # --- window ------------------------------------------------------------
    def _add_drag_handle(self) -> None:
        bar = tk.Label(self, text="⠿  Virtual Keyboard  (drag to move)", bg=KEY_BG, fg=FG,
                       font=(self.font[0], 10))
        bar.pack(fill="x")
        bar.bind("<ButtonPress-1>", self._drag_start)
        bar.bind("<B1-Motion>", self._drag_move)

    def _drag_start(self, e) -> None:
        self._dx, self._dy = e.x_root - self.winfo_x(), e.y_root - self.winfo_y()

    def _drag_move(self, e) -> None:
        self.geometry(f"+{e.x_root - self._dx}+{e.y_root - self._dy}")

    def visible(self) -> bool:
        return self.state() != "withdrawn"

    def toggle(self) -> None:
        self.update_idletasks()
        if self.visible():
            self.withdraw()
        else:
            self.deiconify()
            self.lift()
            self.attributes("-topmost", True)

    # --- keys --------------------------------------------------------------
    def _button(self, parent, text, cmd, width=4, name=None) -> tk.Button:
        b = tk.Button(parent, text=text, command=cmd, width=width, font=self.font, bg=KEY_BG,
                      fg=FG, activebackground=KEY_ACTIVE, activeforeground=BG, relief="flat",
                      takefocus=0)
        b.pack(side="left", padx=2, pady=2)
        self.buttons[name or text] = b
        return b

    def draw(self) -> None:
        for w in self.keys.winfo_children():
            w.destroy()
        self.buttons.clear()
        for row in self.state_.rows():
            f = tk.Frame(self.keys, bg=BG)
            f.pack()
            for ch in row:
                self._button(f, key_label(ch), lambda c=ch: self.type_char(c), name=ch)
        f = tk.Frame(self.keys, bg=BG)
        f.pack()
        self._button(f, "Shift", self.toggle_shift, 6)
        self._button(f, "ไทย/EN", self.toggle_language, 7)
        self._button(f, "เว้นวรรค", lambda: self.typer.tap("space"), 18, name="space")
        self._button(f, "ลบ", lambda: self.typer.tap("backspace"), 6, name="backspace")
        self._button(f, "Enter", lambda: self.typer.tap("enter"), 6, name="enter")

    def type_char(self, ch: str) -> None:
        self.typer.type_text(ch)
        if self.state_.shift:
            self.state_.after_type()
            self.draw()

    def toggle_shift(self) -> None:
        self.state_.toggle_shift()
        self.draw()

    def toggle_language(self) -> None:
        self.state_.toggle_language()
        self.draw()
