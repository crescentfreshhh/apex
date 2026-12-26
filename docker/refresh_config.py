#!/usr/bin/env python3
"""Keep /config/config.toml in step with the image's bundled defaults.

config.toml is seeded once and then lives in the persistent /config volume, so
new defaults (and fixes to old ones — e.g. a corrected max_duration) never reach
an existing install, and a stale value silently overrides the shipped default.

On every start this compares the bundled config.example.toml against a stored
fingerprint. When the defaults have changed it backs up the current file and
writes the fresh one, with every value you set yourself carried across: passwords,
addresses, folders, tuning. A default you never touched takes its new value.

Pure-Python and side-effect-free except for the given paths, so the core is
unit-tested; the container entrypoint calls main().
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
import tomllib
from pathlib import Path

EXAMPLE = Path("/opt/peaks/config.example.toml")
CONFIG = Path("/config/config.toml")
VERSION = Path("/config/.config_version")


# sections that hold your own settings, not tuning: carried even when what the
# defaults used to be isn't known (installs from before they were kept)
YOURS = ("auth", "stash", "library", "schedule", "seedbox")


def _toml(v) -> str | None:
    """A plain value as TOML text (None: a kind that isn't carried)."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False).replace("\x7f", "\\u007f")
    if isinstance(v, list):
        items = [_toml(x) for x in v]
        return None if None in items else "[" + ", ".join(items) + "]"
    return None


def _changed(old: dict, was: dict | None) -> dict[tuple[str, str], object]:
    """{(section, key): value} you set yourself: what differs from the defaults the
    file was made from, or, not knowing those, the sections that are yours."""
    out = {}
    for sec, vals in old.items():
        if not isinstance(vals, dict) or (was is None and sec not in YOURS):
            continue
        for k, v in vals.items():
            base = (was or {}).get(sec)
            if was is None or not isinstance(base, dict) or k not in base or base[k] != v:
                out[(sec, k)] = v
    return out


def _carry(example_text: str, mine: dict) -> str:
    """The new defaults with your own values put in their places."""
    todo = {k: t for k, v in mine.items() if (t := _toml(v)) is not None}
    out, sec, open_list = [], "", False
    heads: dict[str, int] = {}
    for line in example_text.splitlines():
        if open_list:                                 # the rest of a list that was replaced
            open_list = "]" not in line.split("#")[0]
            continue
        head = re.match(r"\s*\[([^\[\]]+)\]", line)
        if head:
            sec = head.group(1).strip()
            out.append(line)
            heads[sec] = len(out)
            continue
        key = re.match(r"\s*([A-Za-z0-9_-]+)\s*=\s*(.*)", line)
        if key and (sec, key.group(1)) in todo:
            out.append(f"{key.group(1)} = {todo.pop((sec, key.group(1)))}")
            open_list = key.group(2).startswith("[") and "]" not in key.group(2).split("#")[0]
            continue
        out.append(line)
    for sec, at in sorted(heads.items(), key=lambda x: -x[1]):          # keys the defaults don't list
        out[at:at] = [f"{k} = {t}" for (s, k), t in todo.items() if s == sec]
    for sec in dict.fromkeys(s for s, _ in todo if s not in heads):
        out += ["", f"[{sec}]", *(f"{k} = {t}" for (s, k), t in todo.items() if s == sec)]
    return "\n".join(out) + "\n"


def _write(path: Path, text: str) -> None:
    """All of it or nothing, with the permissions it had."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    if path.exists():
        shutil.copymode(path, tmp)
    os.replace(tmp, path)


def refresh(
    example: Path, config: Path, version: Path, *, now: str | None = None, log=print
) -> str:
    """Reconcile `config` with `example`. Returns the action taken:
    'seeded' | 'current' | 'refreshed' | 'kept' (yours couldn't be read or carried:
    left exactly as it is)."""
    if not example.exists():
        return "current"
    example_text = example.read_text(encoding="utf-8")
    new_hash = hashlib.md5(example_text.encode()).hexdigest()
    defaults = version.with_name(version.name + ".defaults")     # what the file was made from

    if not config.exists():
        _write(config, example_text)
        _write(defaults, example_text)
        _write(version, new_hash)
        log("config: seeded config.toml from defaults")
        return "seeded"

    if version.exists() and version.read_text().strip() == new_hash:
        if not defaults.exists():                                # from now on they're known
            _write(defaults, example_text)
        return "current"

    # defaults changed (or this is the first versioned start): back up + refresh
    try:
        old = tomllib.loads(config.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log(f"config: config.toml can't be read ({exc}); left as it is")
        return "kept"
    try:
        was = tomllib.loads(defaults.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        was = None
    mine = _changed(old, was)
    merged = _carry(example_text, mine)
    try:
        got = tomllib.loads(merged)
        lost = [f"{s}.{k}" for (s, k), v in mine.items() if (got.get(s) or {}).get(k) != v]
    except ValueError as exc:
        lost = [str(exc)]
    if lost:
        log(f"config: couldn't carry {', '.join(lost)} to the new defaults; config.toml left as it is")
        return "kept"

    ts = now or time.strftime("%Y%m%d-%H%M%S")
    backup = config.with_name(f"config.toml.bak.{ts}")
    shutil.copy2(config, backup)
    _write(config, merged)
    _write(defaults, example_text)
    _write(version, new_hash)
    log(f"config: refreshed config.toml to new defaults (kept your own settings; previous file saved as {backup.name})")
    return "refreshed"


def main() -> None:
    try:
        refresh(EXAMPLE, CONFIG, VERSION)
    except Exception as exc:  # never let a config hiccup stop the container
        print(f"config: refresh skipped ({exc})")


if __name__ == "__main__":
    main()
