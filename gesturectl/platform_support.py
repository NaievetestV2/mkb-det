"""OS-specific behaviour, kept in one place. Every function is safe to call on any OS.

| need                         | Windows                 | macOS                          | Linux (X11)                 |
|------------------------------|-------------------------|--------------------------------|-----------------------------|
| keyboard must not take focus | WS_EX_NOACTIVATE        | MacWindowStyle ... noActivates | override-redirect window    |
| screen coords match pynput   | SetProcessDpiAwareness  | (points on both sides)         | (pixels on both sides)      |
| camera backend               | DirectShow, then any    | AVFoundation                   | V4L2, then any              |
| Thai font                    | Leelawadee UI / Tahoma  | Thonburi                       | Noto Sans Thai / Loma / ... |
| OS permission notes          | -                       | Accessibility + Camera         | Wayland not supported       |
"""
from __future__ import annotations

import os
import sys

IS_WINDOWS = sys.platform.startswith("win")
IS_MACOS = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")

_THAI_FONTS = {
    "win": ("Leelawadee UI", "Leelawadee", "Tahoma"),
    "mac": ("Thonburi", "Sukhumvit Set", "Ayuthaya"),
    "linux": ("Noto Sans Thai", "Noto Sans Thai UI", "Loma", "Garuda", "Norasi", "TlwgTypo",
              "DejaVu Sans"),
}


def os_key() -> str:
    return "win" if IS_WINDOWS else "mac" if IS_MACOS else "linux"


def enable_dpi_awareness() -> bool:
    """Windows: make Tk screen size and pynput cursor coordinates use the same (physical) pixels.

    Must run before the first Tk window is created. Returns True if a call succeeded.
    """
    if not IS_WINDOWS:
        return False
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)      # per-monitor aware (Win 8.1+)
        return True
    except (AttributeError, OSError):
        try:
            return bool(ctypes.windll.user32.SetProcessDPIAware())  # Vista+
        except (AttributeError, OSError):
            return False


def make_non_activating(window) -> str:
    """Stop a Tk Toplevel from stealing keyboard focus when its buttons are clicked.

    Without this, characters typed by the virtual keyboard would go to the
    keyboard window itself instead of the program the user is typing in.
    Returns the technique used (for logging/tests).
    """
    window.update_idletasks()
    if IS_WINDOWS:
        import ctypes
        GWL_EXSTYLE, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW = -20, 0x08000000, 0x00000080
        user32 = ctypes.windll.user32
        hwnd = user32.GetParent(window.winfo_id())
        style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW)
        return "win32-noactivate"
    if IS_MACOS:
        try:
            window.tk.call("::tk::unsupported::MacWindowStyle", "style", window._w,
                           "utility", "noActivates")
            return "mac-noactivates"
        except Exception:   # older Tk builds: fall back to a plain topmost window
            return "mac-topmost-only"
    # X11: the window manager never gives focus to override-redirect windows.
    window.overrideredirect(True)
    return "x11-override-redirect"


def needs_drag_handle() -> bool:
    """Override-redirect windows (Linux) have no title bar, so we draw our own handle."""
    return not (IS_WINDOWS or IS_MACOS)


def thai_font(families: list[str] | tuple[str, ...]) -> str:
    available = set(families)
    for name in _THAI_FONTS[os_key()]:
        if name in available:
            return name
    return "TkDefaultFont"


def camera_backends() -> list[int]:
    """OpenCV capture backends to try, in order."""
    import cv2
    if IS_WINDOWS:
        return [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]   # DSHOW opens much faster on most webcams
    if IS_MACOS:
        return [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
    return [cv2.CAP_V4L2, cv2.CAP_ANY]


def environment_warnings(environ: dict[str, str] | None = None,
                         os_name: str | None = None) -> list[str]:
    """Problems we can detect before starting; shown to the user, never fatal.

    `environ` and `os_name` ("win" / "mac" / "linux") are injectable for tests.
    """
    env = os.environ if environ is None else environ
    name = os_name or os_key()
    notes: list[str] = []
    if name == "linux":
        if env.get("XDG_SESSION_TYPE", "").lower() == "wayland":
            notes.append("Wayland session detected: pynput cannot move the mouse or type into "
                         "native Wayland apps. Log in with an 'Xorg' / 'X11' session instead.")
        elif not env.get("DISPLAY"):
            notes.append("DISPLAY is not set: no X server to control (use --dry-run for testing).")
    elif name == "mac":
        notes.append("macOS: allow this terminal/Python in System Settings > Privacy & Security "
                     "> Camera AND > Accessibility, then restart it, or the mouse will not move.")
    return notes
