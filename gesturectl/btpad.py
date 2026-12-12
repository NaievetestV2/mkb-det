"""Bluetooth HID gamepad output: this PC advertises a standard Bluetooth HID
gamepad that phones/tablets pair with (Android hosts generic HID gamepads;
iOS accepts Bluetooth controllers since iOS 13), so gesture gamepad mode can
drive phone games - no app on the phone needed.

Experimental (Linux + BlueZ only): registers an HID profile with bluetoothd
via D-Bus and serves the two HIDP L2CAP channels (control 0x11, interrupt
0x13) from this process. Pair from the phone's Bluetooth settings while the
adapter is discoverable (we set Discoverable/Pairable on start). One device
per player; re-pairing after a restart is the phone's normal flow.

The wire format is a plain 9-byte HID report (no report ID):
[buttons A B X Y LB RB Back Start][LS RS Guide +pad][hat][LX][LY][RX][RY][LT][RT]
"""
from __future__ import annotations

import math
import socket
import threading
import xml.sax.saxutils as sax

from .gamepad import NEUTRAL, GamepadUnavailable, PadState

HID_UUID = "00001124-0000-1000-8000-00805F9B34FB"
_PSM_CONTROL, _PSM_INTERRUPT = 0x11, 0x13

_BUTTON_BITS = ("a", "b", "x", "y", "lb", "rb", "back", "start")
_BUTTON_BITS_1 = ("ls", "rs", "guide")
_HAT = {(0, -1): 0, (1, -1): 1, (1, 0): 2, (1, 1): 3, (0, 1): 4, (-1, 1): 5,
        (-1, 0): 6, (-1, -1): 7}   # (dx, dy) with dy down-positive -> HID hat (0=up, clockwise)


def _axis(v: float) -> int:
    return max(0, min(255, round((max(-1.0, min(1.0, v)) + 1.0) * 127.5)))


def encode_report(state: PadState) -> bytes:
    """PadState -> the 9-byte HID report defined by REPORT_DESCRIPTOR."""
    s = state.clamped()
    b0 = sum(1 << i for i, name in enumerate(_BUTTON_BITS) if name in s.buttons)
    b1 = sum(1 << i for i, name in enumerate(_BUTTON_BITS_1) if name in s.buttons)
    dx = ("right" in s.buttons) - ("left" in s.buttons)
    dy = ("down" in s.buttons) - ("up" in s.buttons)
    hat = _HAT.get((dx, dy), 8)
    return bytes((b0, b1, hat, _axis(s.lx), _axis(s.ly), _axis(s.rx), _axis(s.ry),
                  round(s.lt * 255), round(s.rt * 255)))


def _descriptor() -> bytes:
    """Standard HID gamepad descriptor matching encode_report's layout."""
    out: list[int] = []

    def item(tag: int, value: int) -> None:
        out.extend((tag, value & 0xFF, (value >> 8) & 0xFF) if tag in (0x26, 0x46) else (tag, value & 0xFF))

    def usage_page(page: int) -> None:
        item(0x05, page)

    def usage(u: int) -> None:
        item(0x09, u)

    def report(size: int, count: int) -> None:
        item(0x75, size)
        item(0x95, count)

    def logical(lo: int, hi: int) -> None:
        item(0x15, lo if lo >= 0 else 256 + lo)
        item(0x26, hi)

    def inp(kind: int) -> None:
        item(0x81, kind)

    usage_page(0x01)          # Generic Desktop
    usage(0x05)               # Gamepad
    out.extend((0xA1, 0x01))  # Collection (Application)
    usage_page(0x09)          # Button
    item(0x19, 1)             # Usage Minimum 1
    item(0x29, 8)             # Usage Maximum 8
    logical(0, 1)
    report(1, 8)
    inp(0x02)                 # Input (Data,Var,Abs)  -> byte 0
    item(0x19, 9)
    item(0x29, 11)
    report(1, 3)
    inp(0x02)                 # Input -> byte 1 low bits
    report(1, 5)
    inp(0x03)                 # Input (Const,Var,Abs) padding
    usage_page(0x01)
    usage(0x39)               # Hat Switch
    logical(0, 7)
    report(4, 1)
    inp(0x02)                 # Input -> hat nibble
    report(4, 1)
    inp(0x03)                 # padding
    for u in (0x30, 0x31, 0x33, 0x34):   # X, Y, Rx, Ry
        usage(u)
    logical(0, 255)
    report(8, 4)
    inp(0x02)                 # Input -> 4 axis bytes
    for u in (0x32, 0x35):    # Z, Rz (triggers)
        usage(u)
    report(8, 2)
    inp(0x02)                 # Input -> trigger bytes
    out.append(0xC0)          # End Collection
    return bytes(out)


REPORT_DESCRIPTOR = _descriptor()


def _service_record(name: str, desc: bytes) -> str:
    hexdesc = "".join(f"{b:02x}" for b in desc)
    return (
        '<?xml version="1.0" encoding="UTF-8" ?>'
        '<record><attribute id="0x0001"><sequence>'
        '<uuid value="0x1124"/></sequence></attribute>'
        '<attribute id="0x0004"><sequence>'
        '<sequence><uuid value="0x0100"/><uint16 value="0x0011"/></sequence>'
        '<sequence><uuid value="0x0011"/><uint16 value="0x0011"/></sequence>'
        '</sequence></attribute>'
        '<attribute id="0x0009"><sequence>'
        f'<sequence><uuid value="0x1124"/><uint16 value="0x0100"/></sequence>'
        '</sequence></attribute>'
        '<attribute id="0x0100"><text '
        f'value={sax.quoteattr(name)}/></attribute>'
        f'<attribute id="0x0201"><text value="{hexdesc}"/></attribute>'
        '<attribute id="0x0202"><uint16 value="0x0400"/></attribute>'
        '<attribute id="0x0203"><sequence>'
        '<sequence><uuid value="0x0011"/><uint16 value="0x0011"/></sequence>'
        '<sequence><uuid value="0x0013"/><uint16 value="0x0013"/></sequence>'
        '</sequence></attribute>'
        '<attribute id="0x0204"><uint16 value="0x0001"/></attribute>'
        '</record>')


class _ProfileObject:
    """Exported org.bluez.Profile1 stub: BlueZ refuses registration unless the
    profile object exists on our bus connection and implements Release()."""

    def __init__(self, bus, path: str) -> None:
        import dbus.service

        class _Obj(dbus.service.Object):
            @dbus.service.method("org.bluez.Profile1", in_signature="", out_signature="")
            def Release(self) -> None:
                pass

        self._obj = _Obj(bus, path)


_EXPORTED: dict = {}   # (id(bus connection), path) -> _ProfileObject, per process
_EXPORTED_LOCK = threading.Lock()


class BtHidPad:
    """One Bluetooth HID gamepad device (per player). Linux/BlueZ only."""

    def __init__(self, name: str = "mkb-det Pad", adapter: str = "hci0") -> None:
        if not hasattr(socket, "AF_BLUETOOTH"):
            raise GamepadUnavailable("Bluetooth HID needs Linux with BlueZ (AF_BLUETOOTH missing)")
        self.name = name
        self._adapter = adapter      # one adapter per pad: a phone pairs by BD_ADDR,
        self._addr: str | None = None  # so one dongle can only ever be one pad
        self._lock = threading.Lock()
        self._ctrl: socket.socket | None = None
        self._intr: socket.socket | None = None
        self._bus = None
        self._loop = None
        # D-Bus object paths only allow [A-Za-z0-9_]: a hyphen ("mkb-det") makes
        # dbus-python abort with an assertion + core dump instead of raising.
        import re
        self._path = "/org/mkbdet/bthid/" + re.sub(r"[^A-Za-z0-9_]", "_", name)
        self._register()
        self._listen()

    # -- BlueZ profile -----------------------------------------------------
    def _register(self) -> None:
        try:
            import dbus
            from dbus.mainloop.glib import DBusGMainLoop
            from gi.repository import GLib
        except Exception as exc:
            raise GamepadUnavailable(
                "Bluetooth HID needs python-dbus visible to THIS Python: the apt "
                "python3-dbus package only installs for the system Python, so in a venv "
                "add /usr/lib/python3/dist-packages (a .pth file in the venv's "
                "site-packages, or PYTHONPATH) - or pip install dbus-python after "
                f"'sudo apt install libdbus-1-dev'. details: {exc}") from exc
        DBusGMainLoop(set_as_default=True)
        bus = dbus.SystemBus()
        # Export the Profile1 object first (BlueZ validates it), on a GLib loop
        # thread: dbus.service requires a mainloop-attached connection.
        ready = threading.Event()
        holder: dict = {}

        def setup() -> None:
            try:
                with _EXPORTED_LOCK:
                    key = (id(bus), self._path)
                    if key not in _EXPORTED:
                        try:
                            _EXPORTED[key] = _ProfileObject(bus, self._path)
                        except RuntimeError:
                            # already a handler on this connection (shared SystemBus
                            # singleton / earlier pad in this process): reuse it
                            _EXPORTED[key] = _ProfileObject.__new__(_ProfileObject)
                holder["profile"] = _EXPORTED[key]
            except Exception as exc:                       # pragma: no cover - reported below
                holder["error"] = exc
            ready.set()

        self._loop = GLib.MainLoop()
        threading.Thread(target=self._loop.run, daemon=True).start()
        threading.Thread(target=setup, daemon=True).start()
        if not ready.wait(10) or "error" in holder:
            raise GamepadUnavailable(
                f"could not export the Bluetooth profile object: {holder.get('error', 'timeout')}")
        self._profile_obj = holder["profile"]
        try:
            adapter = bus.get_object("org.bluez", "/org/bluez/" + self._adapter)
            props = dbus.Interface(adapter, "org.freedesktop.DBus.Properties")
            try:
                self._addr = str(props.Get("org.bluez.Adapter1", "Address", signature="ss"))
            except Exception as exc:
                raise GamepadUnavailable(
                    f"Bluetooth adapter {self._adapter} not found (each BT pad needs its "
                    f"own adapter: hci0, hci1, ... - plug a USB BT dongle per extra pad): {exc}") from exc
            for prop in ("Powered", "Pairable", "Discoverable"):
                try:
                    # explicit signature: without introspection dbus-python GUESSES
                    # from the Python values (Boolean -> "b"), and Set then goes out
                    # as "ssb" instead of "ssv" and BlueZ rejects it.
                    props.Set("org.bluez.Adapter1", prop, dbus.Boolean(True),
                              signature="ssv")
                except Exception:
                    pass        # best-effort: a wedged/unpowered adapter rejects Set;
                                # registration below is the real test, and the desktop
                                # Bluetooth toggle can power it from the GUI
            try:
                # the PHONE scans for the adapter's alias, not our profile name -
                # without this it lists the machine name and the pad is "invisible"
                props.Set("org.bluez.Adapter1", "Alias", self.name, signature="ssv")
                props.Set("org.bluez.Adapter1", "DiscoverableTimeout",
                          dbus.UInt32(0), signature="ssv")   # never time out mid-pair
            except Exception:
                pass
            manager = bus.get_object("org.bluez", "/org/bluez")
            profile_manager = dbus.Interface(manager, "org.bluez.ProfileManager1")
            # NOTE: this BlueZ generation takes ONE UUID string (signature osa{sv}),
            # not an array - introspect to confirm before “fixing” this.
            try:
                # explicit signature: with an empty introspection cache dbus-python
                # guesses "ssa{ss}" from the plain values and the call dies with
                # TypeError before it even reaches BlueZ (seen live in the app).
                profile_manager.RegisterProfile(
                    self._path, HID_UUID,
                    {"Name": self.name, "ServiceRecord": _service_record(self.name, REPORT_DESCRIPTOR),
                     "AutoConnect": dbus.Boolean(True)},
                    signature="osa{sv}")
            except Exception as exc:
                if "already" not in str(exc).lower() and "Already" not in type(exc).__name__:
                    raise
                # profile from an earlier pad/run in this process: reuse it
            self._bus = bus
        except Exception as exc:
            raise GamepadUnavailable(
                "could not register the Bluetooth HID profile (needs BlueZ running; "
                f"pair this PC from your phone's Bluetooth settings): {exc}") from exc

    # -- L2CAP channels ------------------------------------------------------
    def _listen(self) -> None:
        for psm, is_ctrl in ((_PSM_CONTROL, True), (_PSM_INTERRUPT, False)):
            sock = socket.socket(socket.AF_BLUETOOTH, socket.SOCK_SEQPACKET, socket.BTPROTO_L2CAP)
            try:
                sock.bind((self._addr or "00:00:00:00:00:00", psm))
                sock.listen(1)
            except OSError as exc:
                sock.close()
                raise GamepadUnavailable(
                    f"could not listen on Bluetooth L2CAP PSM 0x{psm:02x} (well-known "
                    "HID PSMs need CAP_NET_BIND_SERVICE, not CAP_NET_RAW: grant it once "
                    "with 'sudo setcap "
                    "cap_net_bind_service,cap_net_raw+eip $(readlink -f .venv/bin/python)'): "
                    f"{exc}") from exc
            threading.Thread(target=self._accept_loop, args=(sock, is_ctrl), daemon=True).start()

    def _accept_loop(self, listen_sock: socket.socket, is_ctrl: bool) -> None:
        while True:
            try:
                conn, _ = listen_sock.accept()
            except OSError:
                return
            with self._lock:
                if is_ctrl:
                    self._ctrl = conn
                else:
                    self._intr = conn
            threading.Thread(target=self._serve, args=(conn, is_ctrl), daemon=True).start()

    def _serve(self, conn: socket.socket, is_ctrl: bool) -> None:
        try:
            while conn.recv(64):
                if is_ctrl:
                    conn.sendall(b"\x00")          # HIDP handshake: success
        except OSError:
            pass
        finally:
            with self._lock:
                if is_ctrl and self._ctrl is conn:
                    self._ctrl = None
                if not is_ctrl and self._intr is conn:
                    self._intr = None
            conn.close()

    # -- output ---------------------------------------------------------------
    def update(self, s: PadState) -> None:
        with self._lock:
            sock = self._intr
        if sock is None:
            return                                    # nobody paired yet: drop silently
        try:
            sock.sendall(b"\xa1" + encode_report(s))
        except OSError:
            with self._lock:
                if self._intr is sock:
                    self._intr = None

    def reset(self) -> None:
        self.update(NEUTRAL)

    def close(self) -> None:
        for sock in (self._ctrl, self._intr):
            if sock is not None:
                sock.close()
        if self._bus is not None:
            try:
                import dbus
                manager = self._bus.get_object("org.bluez", "/org/bluez")
                dbus_iface = dbus.Interface(manager, "org.bluez.ProfileManager1")
                dbus_iface.UnregisterProfile(self._path, signature="o")
            except Exception:
                pass
        if self._loop is not None:
            self._loop.quit()


class BtHidBackend:
    """Gamepad backend speaking Bluetooth HID; one device per player.

    Each player needs a separate Bluetooth adapter (hci0, hci1, ...): a
    phone pairs by adapter BD_ADDR, so one adapter can only ever be ONE
    discoverable pad no matter how many profiles it hosts. Players without
    an adapter are dropped with a single warning (plug a USB BT dongle per
    extra pad) instead of killing the app.
    """

    def __init__(self) -> None:
        self._pads: dict[int, BtHidPad] = {}
        self._dead: set[int] = set()

    def _pad(self, player: int) -> BtHidPad | None:
        pad = self._pads.get(player)
        if pad is None:
            if player in self._dead:
                return None
            try:
                pad = BtHidPad(f"mkb-det Pad {player + 1}", adapter=f"hci{player}")
            except GamepadUnavailable as exc:
                self._dead.add(player)
                print(f"warning: Bluetooth pad {player + 1} unavailable ({exc}); "
                      f"player {player + 1} updates dropped until adapter hci{player} exists")
                return None
            self._pads[player] = pad
        return pad

    def update(self, s: PadState, player: int = 0) -> None:
        pad = self._pad(player)
        if pad is not None:
            pad.update(s)

    def reset(self) -> None:
        for pad in self._pads.values():
            pad.reset()
