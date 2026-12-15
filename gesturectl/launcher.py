"""Graphical launcher / settings window (the no-terminal entry point).

Opened when the program starts with no mode (a windowed PyInstaller build
has no console and no arguments) or with ``--gui``. Everything is generated
from data, not hand-written per option:

* :func:`flag_specs` mirrors ``main.py``'s argparse options (the drift
  guard in tests/test_launcher.py fails if argparse gains an option that
  is not listed here);
* :func:`config_specs` is generated from ``dataclasses.fields(Config)`` -
  one widget per field, typed after the field type.

The pure helpers (:func:`build_config`, :func:`build_argv`,
:func:`config_texts`) are Tk-free so they can be unit-tested headless.
``Launch`` validates the settings (invalid combinations show the
``ValueError`` in-window instead of crashing), destroys the launcher
window, and only then starts the app in-process via the ``starter``
callable supplied by ``main``.
"""
from __future__ import annotations

import json
import tkinter as tk
from dataclasses import MISSING, dataclass, fields
from pathlib import Path
from tkinter import ttk

from .charsets import CHARSETS
from .config import Config
from .platform_support import enable_dpi_awareness, resource_dir

MODES = ("hand", "face", "air", "game", "gamepad")

# str Config fields with an obvious closed set of values -> combobox.
CONFIG_CHOICES = {
    "writing_hand": ("right", "left"),
    "air_mouse_hand": ("right", "left"),
    "charset": tuple(sorted(CHARSETS)),
}


@dataclass(frozen=True)
class FlagSpec:
    """One CLI flag from main.py's argparse, as a launcher widget."""

    dest: str
    label: str
    kind: str                     # "bool" | "int" | "str" | "path" | "choice"
    choices: tuple = ()
    default: object = ""          # widget-ready ("" = omit the flag)
    flag: str = ""                # "--long-name"; derived from dest when empty

    @property
    def cli_flag(self) -> str:
        return self.flag or "--" + self.dest.replace("_", "-")


def flag_specs() -> list[FlagSpec]:
    """Every argparse option of main.py (except --help/--version/--gui,
    which are actions of the launcher itself), in argparse order."""
    root = resource_dir()
    return [
        FlagSpec("mode", "mode", "choice", MODES, "hand"),
        FlagSpec("camera", "camera index", "int", default="0"),
        FlagSpec("width", "width (blank = per-mode default)", "int"),
        FlagSpec("height", "height (blank = per-mode default)", "int"),
        FlagSpec("config", "config file", "path"),
        FlagSpec("write_config", "write default config to (then exit)", "path"),
        FlagSpec("models", "models folder", "path", default=str(root / "models")),
        FlagSpec("backend", "landmark backend", "choice",
                 ("auto", "mediapipe", "opencv"), "auto"),
        FlagSpec("dry_run", "dry run (print, do not control)", "bool", default=False),
        FlagSpec("no_preview", "no preview window", "bool", default=False),
        FlagSpec("lang", "language (air)", "choice", ("", "en", "th", "num")),
        FlagSpec("writing_hand", "writing hand (air)", "choice", ("", "right", "left")),
        FlagSpec("teach", "teach characters (air)", "str"),
        FlagSpec("teach_set", "teach a whole set (air)", "choice", ("", "en", "th", "num")),
        FlagSpec("record", "record landmarks to (air/game/gamepad)", "path"),
        FlagSpec("remote_detect", "remote detector HOST:PORT", "str"),
        FlagSpec("remote_token", "remote detector token", "str"),
        FlagSpec("players", "players (gamepad)", "choice", ("1", "2", "3", "4"), "1"),
        FlagSpec("bluetooth", "Bluetooth pads (Linux/gamepad)", "bool", default=False),
        FlagSpec("user_templates", "user templates file", "path",
                 default=str(root / "user_templates.json")),
    ]


@dataclass(frozen=True)
class ConfigSpec:
    """One Config dataclass field, as a launcher widget."""

    name: str
    kind: str                     # "bool" | "int" | "float" | "str" | "choice" | "list" | "dict"
    choices: tuple = ()
    default: object = None


def _type_name(field_type) -> str:
    if isinstance(field_type, str):
        return field_type                       # postponed annotations
    return getattr(field_type, "__name__", str(field_type))


def config_specs() -> list[ConfigSpec]:
    """One spec per Config field, generated from the dataclass."""
    specs = []
    for f in fields(Config):
        t = _type_name(f.type)
        default = f.default_factory() if f.default_factory is not MISSING else f.default
        if t == "bool":
            kind, choices = "bool", ()
        elif t == "int":
            kind, choices = "int", ()
        elif t == "float":
            kind, choices = "float", ()
        elif t == "str" and f.name in CONFIG_CHOICES:
            kind, choices = "choice", CONFIG_CHOICES[f.name]
        elif t == "str":
            kind, choices = "str", ()
        elif t.startswith("list"):
            kind, choices = "list", ()
        elif t.startswith("dict"):
            kind, choices = "dict", ()
        else:                                   # pragma: no cover - new type needs a widget kind
            raise AssertionError(f"no widget kind for Config field {f.name!r} of type {t!r}")
        if isinstance(default, (dict, list)):
            default = type(default)(default)    # copy mutable defaults
        specs.append(ConfigSpec(f.name, kind, choices, default))
    return specs


# --- pure value <-> text conversion (no Tk) ---------------------------------

def format_value(spec: ConfigSpec, value) -> object:
    """Widget-ready initial value for a Config field value."""
    if spec.kind == "bool":
        return bool(value)
    if spec.kind == "list":
        return ", ".join(value)
    if spec.kind == "dict":
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def config_texts(cfg: Config) -> dict:
    """Widget-ready values for every Config field of ``cfg``."""
    return {s.name: format_value(s, getattr(cfg, s.name)) for s in config_specs()}


def parse_value(spec, raw):
    """Parse one widget value back to the Python value Config expects."""
    try:
        if spec.kind == "bool":
            if isinstance(raw, bool):
                return raw
            text = str(raw).strip().lower()
            if text in ("true", "1", "yes", "on"):
                return True
            if text in ("false", "0", "no", "off", ""):
                return False
            raise ValueError(f"expected true/false, got {raw!r}")
        if spec.kind == "int":
            return int(str(raw).strip())
        if spec.kind == "float":
            return float(str(raw).strip())
        if spec.kind in ("str", "choice"):
            text = "" if raw is None else str(raw)
            if spec.kind == "choice" and spec.choices and text not in spec.choices:
                raise ValueError(f"must be one of {', '.join(spec.choices)}, got {text!r}")
            return text
        if spec.kind == "list":
            if isinstance(raw, (list, tuple)):
                values = [str(v) for v in raw]
            else:
                values = [v.strip() for v in str(raw).split(",") if v.strip()]
            return values
        if spec.kind == "dict":
            if isinstance(raw, dict):
                return dict(raw)
            data = json.loads(str(raw))
            if not isinstance(data, dict):
                raise ValueError(f"expected a JSON object, got {data!r}")
            return data
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{spec.name}: {exc}") from None
    raise AssertionError(f"unknown kind {spec.kind!r}")       # pragma: no cover


def build_config(raw: dict) -> Config:
    """Widget values -> validated Config. Raises ValueError (config
    validation included) so the launcher can show it in-window."""
    specs = {s.name: s for s in config_specs()}
    data = {}
    for name, value in raw.items():
        if name not in specs:
            raise ValueError(f"unknown setting {name!r}")
        data[name] = parse_value(specs[name], value)
    return Config.from_dict(data)


def _is_true(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes", "on")


def build_argv(values: dict) -> list[str]:
    """Flag widget values -> argv for main.main (mode first). Blank/False
    values are omitted so argparse's own defaults apply."""
    argv = [str(values.get("mode") or "hand")]
    for spec in flag_specs():
        if spec.dest == "mode":
            continue
        value = values.get(spec.dest, spec.default)
        if spec.kind == "bool":
            if _is_true(value):
                argv.append(spec.cli_flag)
        elif value not in ("", None):
            argv += [spec.cli_flag, str(value)]
    return argv


def default_config_path() -> Path:
    """Where 'Save settings' writes when the config-file field is blank."""
    return Path.cwd() / "config.json"


def find_config_file(explicit=None) -> Path | None:
    """The config file to preload: the explicit one if given, else
    ./config.json, else one next to the program (repo/bundle root)."""
    if explicit:
        return Path(explicit)
    for candidate in (Path.cwd() / "config.json", resource_dir() / "config.json"):
        if candidate.is_file():
            return candidate
    return None


# --- Tk window ---------------------------------------------------------------

class Launcher:
    """Settings window: mode radio buttons, one widget per flag and per
    Config field, Launch / Save-settings buttons and a status line."""

    def __init__(self, root, config: Config | None = None, mode: str = "hand",
                 flag_values: dict | None = None):
        self.root = root
        self.config = config if config is not None else Config()
        self.argv: list[str] | None = None      # set by launch(); None = closed without launching
        self.flag_vars: dict[str, tk.Variable] = {}
        self.config_vars: dict[str, tk.Variable] = {}
        root.title("mkb-det - settings")
        root.geometry("780x660")
        root.minsize(560, 420)
        self._status_var = tk.StringVar(value="")

        mode_frame = ttk.Frame(root)
        mode_frame.pack(fill="x", padx=8, pady=(8, 2))
        ttk.Label(mode_frame, text="mode:").pack(side="left")
        self.mode_var = tk.StringVar(value=mode if mode in MODES else "hand")
        for m in MODES:
            ttk.Radiobutton(mode_frame, text=m, value=m,
                            variable=self.mode_var).pack(side="left", padx=4)

        canvas = tk.Canvas(root, highlightthickness=0)
        scrollbar = ttk.Scrollbar(root, orient="vertical", command=canvas.yview)
        body = ttk.Frame(canvas)
        body.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=body, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        canvas.bind("<Button-4>", lambda e: canvas.yview_scroll(-3, "units"))
        canvas.bind("<Button-5>", lambda e: canvas.yview_scroll(3, "units"))
        canvas.bind_all("<MouseWheel>",
                        lambda e: canvas.yview_scroll(-1 if e.delta > 0 else 1, "units"))

        seeds = flag_values or {}
        flags_frame = ttk.LabelFrame(body, text="launch options")
        flags_frame.pack(fill="x", padx=8, pady=4)
        for spec in flag_specs():
            if spec.dest == "mode":
                continue
            self._flag_row(flags_frame, spec, seeds.get(spec.dest, spec.default))
        config_frame = ttk.LabelFrame(body, text="settings (saved to the config file)")
        config_frame.pack(fill="x", padx=8, pady=4)
        texts = config_texts(self.config)
        for spec in config_specs():
            self._config_row(config_frame, spec, texts[spec.name])

        buttons = ttk.Frame(root)
        buttons.pack(fill="x", padx=8, pady=4)
        ttk.Button(buttons, text="Launch", command=self.launch).pack(side="left")
        ttk.Button(buttons, text="Save settings", command=self.save_settings).pack(
            side="left", padx=6)
        status = ttk.Label(root, textvariable=self._status_var, wraplength=740,
                           foreground="#b00020")
        status.pack(fill="x", padx=8, pady=(0, 8))
        self._status_label = status

    # -- widget rows ---------------------------------------------------------
    def _row(self, parent, label_text):
        row = ttk.Frame(parent)
        row.pack(fill="x", padx=4, pady=1)
        ttk.Label(row, text=label_text, width=34).pack(side="left")
        return row

    def _flag_row(self, parent, spec: FlagSpec, value):
        row = self._row(parent, spec.label)
        if spec.kind == "bool":
            var = tk.BooleanVar(value=_is_true(value))
            ttk.Checkbutton(row, variable=var).pack(side="left")
        elif spec.kind == "choice":
            var = tk.StringVar(value="" if value is None else str(value))
            ttk.Combobox(row, textvariable=var, values=list(spec.choices),
                         state="readonly", width=30).pack(side="left", fill="x", expand=True)
        else:
            var = tk.StringVar(value="" if value is None else str(value))
            ttk.Entry(row, textvariable=var).pack(side="left", fill="x", expand=True)
        self.flag_vars[spec.dest] = var

    def _config_row(self, parent, spec: ConfigSpec, value):
        row = self._row(parent, spec.name)
        if spec.kind == "bool":
            var = tk.BooleanVar(value=bool(value))
            ttk.Checkbutton(row, variable=var).pack(side="left")
        elif spec.kind == "choice":
            var = tk.StringVar(value=str(value))
            ttk.Combobox(row, textvariable=var, values=list(spec.choices),
                         state="readonly", width=30).pack(side="left", fill="x", expand=True)
        else:
            var = tk.StringVar(value=str(value))
            ttk.Entry(row, textvariable=var,
                      width=62 if spec.kind in ("dict", "list") else 30).pack(
                          side="left", fill="x", expand=True)
        self.config_vars[spec.name] = var

    # -- actions -------------------------------------------------------------
    def show_error(self, message: str) -> None:
        self._status_var.set(message)
        self._status_label.configure(foreground="#b00020")

    def show_status(self, message: str) -> None:
        self._status_var.set(message)
        self._status_label.configure(foreground="#0b6e2f")

    def collect_flag_values(self) -> dict:
        values = {}
        for spec in flag_specs():
            if spec.dest == "mode":
                values["mode"] = self.mode_var.get()
            else:
                values[spec.dest] = self.flag_vars[spec.dest].get()
        return values

    def collect_config_raw(self) -> dict:
        return {name: var.get() for name, var in self.config_vars.items()}

    def try_config(self) -> Config | None:
        """Build + validate the settings; on error show it and return None."""
        try:
            return build_config(self.collect_config_raw())
        except ValueError as exc:
            self.show_error(str(exc))
            return None

    def save_settings(self) -> Path | None:
        cfg = self.try_config()
        if cfg is None:
            return None
        self.config = cfg
        text = str(self.flag_vars["config"].get()).strip()
        path = Path(text) if text else default_config_path()
        try:
            cfg.save(path)
        except OSError as exc:
            self.show_error(f"could not save settings: {exc}")
            return None
        self.show_status(f"saved settings to {path}")
        return path

    def launch(self) -> None:
        """Validate, remember argv+config, destroy this window. The caller
        (run_launcher) starts the app only after the window is gone."""
        cfg = self.try_config()
        if cfg is None:
            return
        self.config = cfg
        self.argv = build_argv(self.collect_flag_values())
        self.root.destroy()


def run_launcher(mode: str = "hand", config_path=None, flag_values: dict | None = None,
                 starter=None) -> int:
    """Open the settings window; on Launch, destroy it and call
    ``starter(argv, config)`` in-process (e.g. ``main.main``). Closing the
    window without Launch exits 0 without starting anything."""
    enable_dpi_awareness()                      # before the first Tk window
    found = find_config_file(config_path)
    cfg = Config()
    load_error = None
    if found is not None and found.is_file():
        try:
            cfg = Config.load(found)
        except (OSError, ValueError) as exc:
            load_error = f"{found}: {exc} (using defaults)"
    seeds = dict(flag_values or {})
    if found is not None and "config" not in seeds:
        seeds["config"] = str(found)
    root = tk.Tk()
    launcher = Launcher(root, config=cfg, mode=mode, flag_values=seeds)
    if load_error:
        launcher.show_error(load_error)
    root.mainloop()
    if launcher.argv is None:
        return 0
    if starter is not None:
        return starter(launcher.argv, launcher.config)
    return 0
