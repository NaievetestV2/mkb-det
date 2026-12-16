"""Air mode (user-requested extension; the report has only hand and face modes).

Two layouts, chosen by `air_legacy`:

* Split (default): one hand is the mouse hand (`air_mouse_hand`), the other
  writes. The mouse hand DRIVES THE CURSOR (index knuckle position, the
  hand-mode mapping: mirrored x, active-margin rescale), keeps the pose-key
  map (held modifiers/editing keys, language/digit/fix actions) and its pinch
  is the primary (left) mouse button; index+middle held + moving the hand
  up/down scrolls (hand mode's gesture; the pose's mapped key is suppressed
  in split mode - Backspace stays on the wheel). The writing hand only
  captures strokes (pen + punctuation poses - its key/mouse actions are
  ignored). Pinch meaning depends on WHICH hand, never on how many are
  visible: mouse hand = left button always; writing hand pinch = right
  button when it is the only hand shown (both hands up: it does nothing).
  The
  face does NOT steer or click in split mode - it only feeds the face wheel
  (wink + open mouth arms it, yaw selects, swapped wink confirms; never
  Ctrl/Alt - see face_wheel.py and config validation). `air_hand_cursor=False`
  restores face steering (HeadMouse) inside split mode.
* Legacy (`air_legacy=True`): the original mixed-hand behaviour, unchanged:
  writing hand = pen/punctuation/pinch-left, other hand = held keys/pinch-
  right, face = cursor/winks/mouth-toggles-keyboard. No wheel.

In both layouts the writing hand's index fingertip is a pen: index out = pen
down, any other pose = pen up. A letter is recognised when no ink has been
added for `commit_gap` seconds, then typed (English, Thai or digits).

A pose must be held `pose_hold` seconds before it acts; keys are released the
moment the pose changes, the hand leaves the image, or the program pauses/exits.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .air_keymap import action_keys
from .charsets import CHARSETS, LANGUAGES
from .commands import Command, KeyDown, KeyUp, MouseDown, MouseUp, Move, Scroll, Tap, TypeText
from .config import Config
from .detector import AirObservation
from .face_wheel import FaceWheel
from .filters import OneEuro
from .geometry import INDEX_MCP, INDEX_TIP, Point
from .hand_pose import PoseTracker
from .head import HeadMouse
from .keys import MODIFIERS
from .recognizer import Match, Recognizer, to_cloud

EVENTS = ("lang", "num", "fix")


class PoseKeys:
    """One hand's pose stream -> key holds and one-shot actions."""

    def __init__(self, keymap: dict[str, str], hold: float):
        self.keymap, self.hold = keymap, hold
        self.pose: str | None = None
        self.since = 0.0
        self.fired = False
        self.held: list[str] = []
        self.buttons: list[str] = []

    def action(self, pose: str | None) -> str:
        return self.keymap.get(pose, "rest") if pose else "rest"

    def release(self) -> list[Command]:
        out: list[Command] = [KeyUp(k) for k in reversed(self.held)]
        out += [MouseUp(b) for b in self.buttons]
        self.held, self.buttons, self.fired = [], [], False
        return out

    def update(self, pose: str | None, t: float, armed: bool = True
               ) -> tuple[list[Command], list[str]]:
        """Returns (key commands, one-shot actions such as 'lang' or 'text:.')."""
        out: list[Command] = []
        if pose != self.pose:
            out += self.release()
            self.pose, self.since = pose, t
        if not armed:
            if not self.fired:
                self.since = t          # the hold time only counts while armed
            return out, []
        action = self.action(pose)
        if self.fired or action in ("rest", "pen") or t - self.since < self.hold:
            return out, []
        self.fired = True
        if action.startswith("key:"):
            self.held = action_keys(action)
            return out + [KeyDown(k) for k in self.held], []
        if action.startswith("mouse:"):
            self.buttons = [action[6:]]
            return out + [MouseDown(action[6:])], []
        return out, [action]


@dataclass
class LastWrite:
    candidates: list[str]
    index: int
    typed: str


class AirControl:
    def __init__(self, cfg: Config, recognizer: Recognizer, teach: str = "",
                 on_teach=None):
        self.cfg, self.recognizer = cfg, recognizer
        self.face = HeadMouse(cfg)
        self.writing_side = cfg.writing_hand
        self.other_side = "left" if cfg.writing_hand == "right" else "right"
        # Split mode: the mouse hand is cfg.air_mouse_hand unless that names
        # the writing hand too, in which case writing wins (see config.py).
        self.mouse_side = (cfg.air_mouse_hand if cfg.air_mouse_hand != self.writing_side
                           else self.other_side)
        self.wheel = None if cfg.air_legacy else FaceWheel(cfg)
        self.mouse_pinch: PoseKeys | None = None   # split: mouse-hand pinch (both hands up)
        self.solo_pinch: PoseKeys | None = None    # split: one-hand-visible pinch fallback
        self._scroll_y: float | None = None        # split scroll: last knuckle-y baseline
        if cfg.air_legacy:
            self.writer = PoseKeys(cfg.writing_poses, cfg.pose_hold)
            self.other = PoseKeys(cfg.other_poses, cfg.pose_hold)
        else:
            # Writing hand captures strokes only: pen + text poses survive,
            # every key:/mouse: action on it becomes rest.
            writing_only = {p: a for p, a in cfg.writing_poses.items()
                            if a == "pen" or a.startswith("text:")}
            self.writer = PoseKeys(writing_only, cfg.pose_hold)
            # Mouse hand keeps the pose-key map; its pinch is handled by the
            # dedicated pinch trackers below, not by this map.
            mouse_map = {p: a for p, a in cfg.other_poses.items() if p != "pinch"}
            self.other = PoseKeys(mouse_map, cfg.pose_hold)
            self.mouse_pinch = PoseKeys({"pinch": "mouse:left"}, cfg.pose_hold)
            self.solo_pinch = PoseKeys({}, cfg.pose_hold)
        self.writer_pose = PoseTracker(cfg.thumb_out)
        self.other_pose = PoseTracker(cfg.thumb_out)   # mouse hand's tracker (split) / other hand's (legacy)
        self.charset = cfg.charset
        self.language = cfg.charset if cfg.charset in LANGUAGES else LANGUAGES[0]
        self.strokes: list[list[Point]] = []     # camera-pixel coordinates (unmirrored)
        self.pen = False
        self.last_ink_t = 0.0
        self.fx = OneEuro(cfg.min_cutoff * 2, cfg.beta, cfg.d_cutoff)
        self.fy = OneEuro(cfg.min_cutoff * 2, cfg.beta, cfg.d_cutoff)
        self.last: LastWrite | None = None
        self.message = ""                        # human-readable, may contain Thai
        self.teach_queue = list(teach)
        self.on_teach = on_teach                 # called after each taught character
        self.last_matches: list[Match] = []
        if self.teach_queue:
            self.message = f"teach mode - write {self.teach_queue[0]}"

    # --- helpers ---------------------------------------------------------------
    @property
    def gesture(self) -> str:
        return f"write {self.writer_pose.pose or '-'} | other {self.other_pose.pose or '-'}"

    @property
    def held_keys(self) -> list[str]:
        return self.other.held + self.writer.held

    @property
    def wheel_state(self):
        """FaceWheel snapshot for the overlay (None in legacy mode / inactive)."""
        return self.wheel.state if self.wheel is not None else None

    def _modifiers(self) -> list[str]:
        return [k for k in self.held_keys if k in MODIFIERS]

    def _type(self, text: str) -> list[Command]:
        """Type text exactly: lift held modifiers around it so Shift does not turn '.' into '>'."""
        mods = self._modifiers()
        return [KeyUp(k) for k in mods] + [TypeText(text)] + [KeyDown(k) for k in mods]

    def _emit_char(self, ch: str) -> tuple[list[Command], str]:
        """Commands for a written character, and the text it put on screen."""
        mods = self._modifiers()
        if any(m != "shift" for m in mods) and ch.isascii():
            return [Tap(ch)], ""                 # shortcut: Ctrl/Alt/Cmd (+Shift) + key
        if "shift" in mods and ch.isascii():
            ch = ch.upper()
        return self._type(ch), ch

    # --- events ----------------------------------------------------------------
    def _event(self, action: str) -> list[Command]:
        if action == "lang":
            i = LANGUAGES.index(self.language)
            self.language = LANGUAGES[(i + 1) % len(LANGUAGES)]
            self.charset = self.language
            self.message = f"language: {self.language}"
            return []
        if action == "num":
            self.charset = self.language if self.charset == "num" else "num"
            self.message = f"writing: {self.charset}"
            return []
        if action == "fix":
            return self._fix()
        if action.startswith("text:"):
            self.last = None
            return self._type(action[5:])
        raise ValueError(action)

    def _fix(self) -> list[Command]:
        """Swap the last written character for the next candidate (cycles through top 3)."""
        if not self.last or len(self.last.candidates) < 2:
            self.message = "nothing to fix"
            return []
        last = self.last
        last.index = (last.index + 1) % len(last.candidates)
        out: list[Command] = [Tap("backspace")] * len(last.typed)
        cmds, typed = self._emit_char(last.candidates[last.index])
        last.typed = typed
        self.message = f"fixed -> {last.candidates[last.index]}"
        return out + cmds

    # --- writing -----------------------------------------------------------------
    def _mirrored_strokes(self, size: tuple[int, int]) -> list[list[Point]]:
        """What the user sees in the mirrored preview: flip x."""
        return [[(size[0] - x, y) for x, y in s] for s in self.strokes if s]

    def _commit(self, size: tuple[int, int]) -> list[Command]:
        strokes = self._mirrored_strokes(size)
        self.strokes = []
        pts = [p for s in strokes for p in s]
        if not pts:
            return []
        span = max(max(x for x, _ in pts) - min(x for x, _ in pts),
                   max(y for _, y in pts) - min(y for _, y in pts))
        if span < self.cfg.min_ink * size[1]:
            self.message = "too small - ignored"
            return []
        if self.teach_queue:
            return self._teach(strokes)
        matches = self.recognizer.recognize(strokes, self.charset, top=3)
        self.last_matches = matches
        if not matches:
            self.message = f"no templates for '{self.charset}'"
            return []
        cmds, typed = self._emit_char(matches[0].label)
        self.last = LastWrite([m.label for m in matches], 0, typed)
        self.message = "read: " + "  ".join(f"{m.label} ({m.distance:.2f})" for m in matches)
        return cmds

    def _teach(self, strokes) -> list[Command]:
        ch = self.teach_queue.pop(0)
        charset = self.charset
        if charset in CHARSETS and ch not in CHARSETS[charset]:   # e.g. teaching digits while in 'en'
            charset = next((cs for cs, chars in CHARSETS.items() if ch in chars), charset)
        cloud = to_cloud(strokes, self.recognizer.n)
        self.recognizer.add(charset, ch, cloud)
        if self.on_teach:
            self.on_teach(charset, ch, cloud)
        nxt = f" - now write {self.teach_queue[0]}" if self.teach_queue else " - done"
        self.message = f"learned {ch}{nxt}"
        return []

    def _write(self, p: Sequence[Point] | None, size: tuple[int, int], t: float,
               world=None) -> list[Command]:
        pose = self.writer_pose.update(p, world)
        raw = self.writer_pose.votes[-1] if p else None
        # pen down needs the debounced pose; pen up follows the raw pose at once, so a
        # curling finger does not leave a hook at the end of every stroke
        pen = (p is not None and self.writer.action(pose) == "pen"
               and self.writer.action(raw) == "pen")
        if pen:
            x, y = p[INDEX_TIP]
            pt = (self.fx(x, t), self.fy(y, t))
            if not self.pen:
                self.strokes.append([])
            self.strokes[-1].append(pt)
            self.last_ink_t = t
        elif self.pen:
            self.fx.reset()
            self.fy.reset()
        self.pen = pen
        out, events = self.writer.update(pose, t, armed=not self.strokes)
        if self.strokes and not pen and t - self.last_ink_t >= self.cfg.commit_gap:
            out += self._commit(size)
            self.writer.fired = True      # the pen-up pose used while writing must change first
        for e in events:
            out += self._event(e)
        return out

    # --- main entry ----------------------------------------------------------------
    def update(self, obs: AirObservation | None, size: tuple[int, int], t: float) -> list[Command]:
        obs = obs or AirObservation()
        out = self.face.update(obs.face, size, t)
        if self.cfg.air_legacy:
            return out + self._hands_legacy(obs, size, t)
        return self._update_split(obs, size, t, out)

    def _hands_legacy(self, obs: AirObservation, size, t: float) -> list[Command]:
        """Original mixed-hand behaviour (air_legacy=True), unchanged."""
        out: list[Command] = []
        other = obs.hands.get(self.other_side)
        pose = self.other_pose.update(other, obs.world.get(self.other_side))
        cmds, events = self.other.update(pose, t)
        out += cmds
        if any(isinstance(c, KeyDown) and c.key not in MODIFIERS for c in cmds):
            self.last = None                     # a real key moved the text cursor: no fixing
        for e in events:
            out += self._event(e)
        out += self._write(obs.hands.get(self.writing_side), size, t,
                           obs.world.get(self.writing_side))
        return out

    def _hand_cursor(self, p: Sequence[Point], size: tuple[int, int]) -> Move:
        """Mouse-hand cursor: index knuckle, hand mode's mapping (x mirrored
        like looking in a mirror, active-margin rescale). The Executor
        OneEuro-smooths absolute Moves, so raw positions go straight out."""
        m = self.cfg.active_margin
        x = 1 - p[INDEX_MCP][0] / size[0]
        y = p[INDEX_MCP][1] / size[1]
        return Move((x - m) / (1 - 2 * m), (y - m) / (1 - 2 * m))

    def _update_split(self, obs: AirObservation, size, t: float,
                      face_out: list[Command]) -> list[Command]:
        """Split layout: mouse hand (cursor + poses + pinch), writing hand
        (strokes only), face = wheel only. See module docstring."""
        assert self.wheel is not None and self.mouse_pinch is not None and self.solo_pinch is not None
        yaw = None if self.face.head.calibrating else self.face.head.value[0]
        wheel_cmds = self.wheel.update(obs.face, t, yaw=yaw)
        # Hand-cursor mode (default): the face's Move/wink-click/keyboard-toggle
        # outputs are dropped entirely - HeadMouse still updates (above, in
        # update()) purely so its calibrated yaw feeds the wheel.
        if self.cfg.air_hand_cursor:
            out = []
        else:
            out = [] if self.wheel.suppress_face else list(face_out)
        if wheel_cmds:
            self.last = None                     # the wheel key moved the text cursor
            self.message = f"wheel: {wheel_cmds[0].key}"  # a Tap
        out += wheel_cmds

        mouse_pts = obs.hands.get(self.mouse_side)
        mouse_pose = self.other_pose.update(mouse_pts, obs.world.get(self.mouse_side))
        if self.cfg.air_hand_cursor and mouse_pts is not None:
            out.append(self._hand_cursor(mouse_pts, size))
        if mouse_pose == "index+middle" and mouse_pts is not None:
            # Scroll (split mouse hand only): hold index+middle, move the hand
            # up/down - hand mode's gesture and travel (`scroll_step` of the
            # frame height per notch). The pose's key action (default
            # Backspace) is suppressed while scrolling; it stays available on
            # the wheel and in legacy mode.
            out += self.other.update(None, t)[0]
            y = mouse_pts[INDEX_MCP][1] / size[1]
            if self._scroll_y is None:
                self._scroll_y = y
            elif abs(y - self._scroll_y) > self.cfg.scroll_step:
                out.append(Scroll(1 if y < self._scroll_y else -1))
                self._scroll_y = y
            cmds, events = [], []
        else:
            self._scroll_y = None
            cmds, events = self.other.update(mouse_pose, t)
        out += cmds
        if any(isinstance(c, KeyDown) and c.key not in MODIFIERS for c in cmds):
            self.last = None
        for e in events:
            out += self._event(e)
        out += self._write(obs.hands.get(self.writing_side), size, t,
                           obs.world.get(self.writing_side))

        # Pinch clicks: the meaning follows WHICH hand pinches, not how many
        # are visible - mouse hand = left button (both hands up, or solo),
        # writing hand = right button when alone (both hands up: nothing, it
        # is busy being the pen). The inactive tracker is fed None so a held
        # button releases the moment the situation changes.
        present = [s for s in (self.writing_side, self.mouse_side)
                   if obs.hands.get(s) is not None]
        if len(present) == 2:
            out += self.solo_pinch.update(None, t)[0]
            out += self.mouse_pinch.update(mouse_pose, t)[0]
        elif len(present) == 1:
            side = present[0]
            out += self.mouse_pinch.update(None, t)[0]
            self.solo_pinch.keymap = {"pinch": f"mouse:{'left' if side == self.mouse_side else 'right'}"}
            solo_pose = mouse_pose if side == self.mouse_side else self.writer_pose.pose
            out += self.solo_pinch.update(solo_pose, t)[0]
        else:
            out += self.mouse_pinch.update(None, t)[0]
            out += self.solo_pinch.update(None, t)[0]
        return out

    def finish(self) -> list[Command]:
        """Release every held key and drop unfinished ink (pause / exit)."""
        self.strokes, self.pen, self._scroll_y = [], False, None
        out = self.other.release() + self.writer.release()
        if self.mouse_pinch is not None:
            out += self.mouse_pinch.release()
        if self.solo_pinch is not None:
            out += self.solo_pinch.release()
        if self.wheel is not None:
            self.wheel.reset()
        self.writer_pose.reset()
        self.other_pose.reset()
        self.writer.pose = self.other.pose = None
        return out + self.face.finish()

    def status(self) -> list[str]:
        """ASCII lines for the preview overlay."""
        ink = f"ink {len(self.strokes)} stroke(s)" if self.strokes else "no ink"
        if self.cfg.air_legacy:
            lines = [f"mode: air   write: {self.charset}   pen {'DOWN' if self.pen else 'up'}   {ink}",
                     f"{self.writing_side} hand: {self.writer_pose.pose or '-'}   "
                     f"{self.other_side} hand: {self.other_pose.pose or '-'}"
                     f" -> {self.other.action(self.other_pose.pose)}",
                     f"face: {self.face.gesture}"]
        else:
            lines = [f"mode: air   write: {self.charset}   pen {'DOWN' if self.pen else 'up'}   {ink}"
                     f"   mouse hand: {self.mouse_side}",
                     f"{self.mouse_side} hand (mouse): {self.other_pose.pose or '-'}"
                     f" -> {self.other.action(self.other_pose.pose)}   "
                     f"{self.writing_side} hand (write): {self.writer_pose.pose or '-'}",
                     (f"cursor: {self.mouse_side} hand   face (wheel only): {self.face.gesture}"
                      if self.cfg.air_hand_cursor else f"face: {self.face.gesture}")]
            if self.wheel is not None and self.wheel.state is not None:
                lines.append(f"FACE WHEEL: {self.wheel.state.selected_key}"
                             f" - swap-eye wink confirms, squeeze both eyes cancels")
            elif self.wheel is not None and self.wheel.activation_pose:
                lines.append("FACE WHEEL: hold the wink + open mouth...")
        if self.held_keys:
            lines.append("HELD: " + " + ".join(self.held_keys))
        if self.teach_queue:
            lines.append(f"TEACH: {len(self.teach_queue)} character(s) left")
        return lines
