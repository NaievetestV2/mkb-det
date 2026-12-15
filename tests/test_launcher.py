"""Launcher/settings-window tests: spec coverage + drift guard against
main.py's argparse, value roundtrips, and a Tk widget smoke test.
No camera, no models, no display for the pure-logic tests.
"""
import json
import sys
from dataclasses import fields

import pytest

import main
from conftest import ROOT, needs_gui
from gesturectl import launcher
from gesturectl.config import Config
from gesturectl.platform_support import resource_dir


def test_flag_specs_cover_every_argparse_option():
    """Drift guard: every argparse dest must have a launcher widget spec.

    --help/--version are argparse-internal actions and --gui IS the
    launcher window, so those three have no widget by design.
    """
    parser = main.build_parser()
    dests = {a.dest for a in parser._actions}
    assert "gui" in dests and "mode" in dests
    spec_dests = {s.dest for s in launcher.flag_specs()}
    missing = dests - {"help", "version", "gui"} - spec_dests
    assert not missing, f"argparse options missing from the launcher spec: {sorted(missing)}"
    assert spec_dests <= dests, f"launcher specs with no argparse option: {sorted(spec_dests - dests)}"


def test_config_specs_cover_every_config_field():
    specs = {s.name: s for s in launcher.config_specs()}
    assert set(specs) == {f.name for f in fields(Config)}
    topmost = specs["preview_always_on_top"]
    assert topmost.kind == "bool" and topmost.default is False
    kinds = {s.kind for s in specs.values()}
    assert {"bool", "int", "float", "str", "choice", "list", "dict"} <= kinds


def test_config_values_roundtrip_through_text():
    cfg = Config.from_dict({"pinch": 0.42, "stable_frames": 3,
                            "preview_always_on_top": True, "charset": "th",
                            "face_wheel_keys": ["tab", "f6"],
                            "writing_poses": {"fist": "key:ctrl"}})
    rebuilt = launcher.build_config(launcher.config_texts(cfg))
    assert rebuilt == cfg


def test_build_config_rejects_an_invalid_combo_instead_of_crashing():
    texts = launcher.config_texts(Config())
    texts["look_range"] = "0.1"            # look_deadzone (0.12) must be smaller
    with pytest.raises(ValueError, match="look_deadzone"):
        launcher.build_config(texts)
    texts = launcher.config_texts(Config())
    texts["writing_poses"] = "{not json"   # pose maps are JSON entries
    with pytest.raises(ValueError, match="writing_poses"):
        launcher.build_config(texts)


def test_save_load_json_roundtrip(tmp_path):
    cfg = launcher.build_config({**launcher.config_texts(Config()),
                                 "pinch": "0.5", "preview_always_on_top": True,
                                 "face_wheel_keys": "tab, esc , f5"})
    path = tmp_path / "settings.json"
    cfg.save(path)
    assert Config.load(path) == cfg
    assert json.loads(path.read_text())["pinch"] == 0.5


def test_build_argv_roundtrips_through_argparse():
    argv = launcher.build_argv({"mode": "game", "camera": "1", "width": "",
                                "dry_run": True, "players": "2"})
    assert argv[0] == "game"
    assert "--width" not in argv                      # blank = argparse per-mode default
    args = main.parse_args(argv)
    assert (args.mode, args.camera, args.dry_run, args.players) == ("game", 1, True, 2)
    assert args.width is None


def test_resource_dir_frozen_and_from_source(monkeypatch, tmp_path):
    assert resource_dir() == ROOT
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert resource_dir() == tmp_path


@pytest.fixture
def root():
    import tkinter as tk
    r = tk.Tk()
    yield r
    try:
        r.destroy()
    except tk.TclError:
        pass


@needs_gui
def test_launcher_widgets_cover_every_flag_and_field(root):
    win = launcher.Launcher(root, config=Config(pinch=0.4), mode="air")
    assert {s.dest for s in launcher.flag_specs()} - {"mode"} == set(win.flag_vars)
    assert {s.name for s in launcher.config_specs()} == set(win.config_vars)
    assert win.mode_var.get() == "air"
    # editing a widget updates the built Config
    win.config_vars["pinch"].set("0.55")
    cfg = win.try_config()
    assert cfg is not None and cfg.pinch == 0.55
    # an invalid combination is shown in-window, not raised
    win.config_vars["look_range"].set("0.01")
    assert win.try_config() is None
    assert "look_deadzone" in win._status_var.get()
    # launch destroys the window and produces a parseable argv
    win.config_vars["look_range"].set("0.85")
    win.flag_vars["dry_run"].set(True)
    win.launch()
    assert win.argv is not None and win.argv[0] == "air"
    assert main.parse_args(win.argv).dry_run is True


@needs_gui
def test_save_settings_writes_the_config_file(root, tmp_path):
    win = launcher.Launcher(root, config=Config())
    target = tmp_path / "my.json"
    win.flag_vars["config"].set(str(target))
    win.config_vars["pinch"].set("0.61")
    assert win.save_settings() == target
    assert Config.load(target).pinch == 0.61
    assert "saved" in win._status_var.get()
