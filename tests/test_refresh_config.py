"""Config refresh logic (docker/refresh_config.py) — seeding, up-to-date
no-op, and the stale-refresh that backs up + preserves [stash]."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "refresh_config",
    Path(__file__).resolve().parents[1] / "docker" / "refresh_config.py",
)
refresh_config = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(refresh_config)
refresh = refresh_config.refresh


EXAMPLE_V1 = """[stash]
url = "http://192.168.1.2:6969"
api_key = ""
timeout = 30

[scoring]
max_duration = 30.0
"""

EXAMPLE_V2 = """[stash]
url = "http://192.168.1.2:6969"
api_key = ""
timeout = 30

[scoring]
max_duration = 30.0
high = 0.55
"""


def _paths(tmp_path):
    ex = tmp_path / "config.example.toml"
    cfg = tmp_path / "config.toml"
    ver = tmp_path / ".config_version"
    return ex, cfg, ver


def test_seeds_when_missing(tmp_path):
    ex, cfg, ver = _paths(tmp_path)
    ex.write_text(EXAMPLE_V1)
    assert refresh(ex, cfg, ver, log=lambda *_: None) == "seeded"
    assert cfg.read_text() == EXAMPLE_V1
    assert ver.read_text()  # fingerprint stored


def test_noop_when_unchanged(tmp_path):
    ex, cfg, ver = _paths(tmp_path)
    ex.write_text(EXAMPLE_V1)
    refresh(ex, cfg, ver, log=lambda *_: None)
    # user tweaks their file; example is unchanged → must NOT be touched
    cfg.write_text(EXAMPLE_V1 + "\n# my notes\n")
    before = cfg.read_text()
    assert refresh(ex, cfg, ver, log=lambda *_: None) == "current"
    assert cfg.read_text() == before


def test_refresh_backs_up_and_preserves_stash(tmp_path):
    ex, cfg, ver = _paths(tmp_path)
    ex.write_text(EXAMPLE_V1)
    refresh(ex, cfg, ver, log=lambda *_: None)

    # an install from before the defaults were kept beside it: a stale scoring value
    # (an old default) AND a real api key in config.toml
    (tmp_path / ".config_version.defaults").unlink()
    cfg.write_text(
        '[stash]\nurl = "http://10.0.0.9:9999"\napi_key = "SECRET123"\ntimeout = 45\n\n'
        "[scoring]\nmax_duration = 0.0\n"
    )
    # ship new defaults
    ex.write_text(EXAMPLE_V2)
    action = refresh(ex, cfg, ver, now="TS", log=lambda *_: None)
    assert action == "refreshed"

    new = cfg.read_text()
    # tuning was refreshed (stale max_duration=0 gone, new default present)
    assert "max_duration = 30.0" in new and "max_duration = 0.0" not in new
    assert "high = 0.55" in new
    # connection block carried across
    assert 'url = "http://10.0.0.9:9999"' in new
    assert 'api_key = "SECRET123"' in new
    assert "timeout = 45" in new
    # old file backed up verbatim
    backup = tmp_path / "config.toml.bak.TS"
    assert backup.exists() and "max_duration = 0.0" in backup.read_text()


def test_missing_example_is_noop(tmp_path):
    ex, cfg, ver = _paths(tmp_path)
    assert refresh(ex, cfg, ver, log=lambda *_: None) == "current"
    assert not cfg.exists()


REAL = (Path(__file__).resolve().parents[1] / "config.example.toml").read_text(encoding="utf-8")


def _set(text, sec, key, val):
    import re

    a = text.index(f"[{sec}]")
    return text[:a] + re.sub(rf"(?m)^{key}\s*=.*$", lambda m: f"{key} = {val}", text[a:], count=1)


def test_every_setting_of_yours_survives_an_update(tmp_path):
    import tomllib

    ex, cfg, ver = _paths(tmp_path)
    ex.write_text(REAL, encoding="utf-8")
    refresh(ex, cfg, ver, log=lambda *_: None)
    mine = _set(REAL, "auth", "password", r'"h\"i\\ é"')
    mine = _set(mine, "seedbox", "qbt_password", '"pw"')
    mine = _set(mine, "scoring", "max_duration", "12.5")
    cfg.write_text(mine + '\n[later]\nx = ["a", "b"]\n', encoding="utf-8")
    ex.write_text(_set(REAL, "scoring", "high", "0.77") + "\n# new\n", encoding="utf-8")
    assert refresh(ex, cfg, ver, log=lambda *_: None) == "refreshed"
    got = tomllib.loads(cfg.read_text(encoding="utf-8"))
    assert got["auth"]["password"] == 'h"i\\ é' and got["seedbox"]["qbt_password"] == "pw"
    assert got["scoring"]["max_duration"] == 12.5 and got["later"]["x"] == ["a", "b"]
    assert got["scoring"]["high"] == 0.77                                # untouched by you: the new default


def test_passwords_survive_the_first_update_from_before_defaults_were_kept(tmp_path):
    import tomllib

    ex, cfg, ver = _paths(tmp_path)
    ex.write_text(REAL, encoding="utf-8")
    cfg.write_text(_set(_set(REAL, "auth", "password", '"pw"'), "scoring", "max_duration", "0.0"), encoding="utf-8")
    ver.write_text("older")
    assert refresh(ex, cfg, ver, log=lambda *_: None) == "refreshed"
    got = tomllib.loads(cfg.read_text(encoding="utf-8"))
    assert got["auth"]["password"] == "pw" and got["scoring"] == tomllib.loads(REAL)["scoring"]


def test_a_file_that_cant_be_read_is_left_alone(tmp_path):
    ex, cfg, ver = _paths(tmp_path)
    ex.write_text(EXAMPLE_V2)
    cfg.write_text('[auth]\npassword = "oops\n')
    assert refresh(ex, cfg, ver, log=lambda *_: None) == "kept"
    assert cfg.read_text() == '[auth]\npassword = "oops\n'
