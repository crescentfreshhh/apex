"""Whisparr's stuck imports, in plain words — pure rules, testable without
Whisparr (Service reads its queue in web/seedjobs.py).

Whisparr sends "needs help importing" (manual interaction required) when a
finished download can't be imported on its own. Its queue says why, per item;
this turns those messages into a few reasons you can act on. Peaks only reads
Whisparr — it never changes anything there.

Also: a torrent's info-hash from its .torrent bytes or magnet link, so Peaks
can tell which stuck downloads are ones it added to qBittorrent.
"""

from __future__ import annotations

import base64
import hashlib
import re

# reason key → (plain words, what to do in Whisparr), checked in this order
REASONS: list[tuple[str, re.Pattern, str, str]] = [
    ("not_upgrade", re.compile(r"not an upgrade|not a .*upgrade|existing file|already (exists|imported)|"
                               r"quality .*(not|isn't) wanted|cutoff", re.I),
     "Not better than the copy you already have",
     "Whisparr keeps your existing file. Remove the download from the queue (Activity → Queue → ✕), or import it by hand if you want it anyway."),
    ("no_match", re.compile(r"unknown (movie|scene|series|episode)|unable to (parse|identify|match)|"
                            r"couldn'?t (find|match|parse)|not found|no (matching|match)|was not matched|"
                            r"manual import required|matched to .* by id", re.I),
     "Whisparr couldn't tell which scene it is",
     "Open Whisparr → Activity → Queue, click the download and use Manual Import to pick the scene."),
    ("not_monitored", re.compile(r"not monitored|unmonitored|not in (your|the) library|not added", re.I),
     "The scene isn't in Whisparr (or isn't monitored)",
     "Add or monitor the scene in Whisparr, then retry the import from Activity → Queue."),
    ("no_video", re.compile(r"no (video|files|media)|sample|no files found|unsupported|"
                            r"not a (valid )?video", re.I),
     "No usable video in the download (only a sample, or nothing Whisparr can play)",
     "Remove it from the queue in Whisparr — there's nothing worth importing."),
    ("path", re.compile(r"path|permission|access (is )?denied|does not exist|remote path|"
                        r"read-?only|disk|space", re.I),
     "Whisparr can't reach the files (a folder path or permission problem)",
     "Check Whisparr → Settings → Download Clients → Remote Path Mappings, and that the folder is readable."),
]
OTHER = ("other", "Something else", "Open Whisparr → Activity → Queue to read its message.")
STUCK_STATES = {"importpending", "importblocked", "failedpending"}


def reason_of(messages: list[str]) -> str:
    text = " · ".join(m for m in messages if m)
    for key, rx, _, _ in REASONS:
        if rx.search(text):
            return key
    return OTHER[0]


def reason_words(key: str) -> tuple[str, str]:
    for k, _, words, todo in REASONS:
        if k == key:
            return words, todo
    return OTHER[1], OTHER[2]


def _messages(rec: dict) -> list[str]:
    out = []
    for sm in rec.get("statusMessages") or []:
        out += [m for m in (sm.get("messages") or []) if m]
        if not sm.get("messages") and sm.get("title"):
            out.append(sm["title"])
    if rec.get("errorMessage"):
        out.append(rec["errorMessage"])
    return out


def is_stuck(rec: dict) -> bool:
    state = str(rec.get("trackedDownloadState") or "").lower()
    status = str(rec.get("trackedDownloadStatus") or "").lower()
    return state in STUCK_STATES or (status in ("warning", "error") and state != "downloading")


def stuck_items(records: list[dict], ours: set[str] | None = None, now_iso: str | None = None) -> dict:
    """The queue's stuck downloads, grouped by reason: {total, peaks, groups:[{reason,
    words, todo, n, peaks, items:[{title, hash, message, size, peaks}]}]}."""
    ours = {h.upper() for h in (ours or set())}
    groups: dict[str, dict] = {}
    for rec in records or []:
        if not is_stuck(rec):
            continue
        msgs = _messages(rec)
        key = reason_of(msgs)
        h = str(rec.get("downloadId") or "").upper()
        mine = bool(h and h in ours)
        words, todo = reason_words(key)
        g = groups.setdefault(key, {"reason": key, "words": words, "todo": todo, "n": 0, "peaks": 0, "items": []})
        g["n"] += 1
        g["peaks"] += mine
        g["items"].append({"title": rec.get("title") or "", "hash": h, "message": (msgs[0] if msgs else "")[:300],
                           "size": int(rec.get("size") or 0), "peaks": mine,
                           "added": rec.get("added") or ""})
    order = [k for k, *_ in REASONS] + [OTHER[0]]
    out = sorted(groups.values(), key=lambda g: (-g["n"], order.index(g["reason"])))
    return {"total": sum(g["n"] for g in out), "peaks": sum(g["peaks"] for g in out), "groups": out}


def client_categories(clients: list[dict]) -> set[str]:
    """The qBittorrent categories Whisparr's download clients use."""
    cats = set()
    for c in clients or []:
        if not c.get("enable", True):
            continue
        for f in c.get("fields") or []:
            if "category" in str(f.get("name") or "").lower() and "imported" not in str(f.get("name") or "").lower():
                v = str(f.get("value") or "").strip()
                if v:
                    cats.add(v)
    return cats


# --- info-hash ----------------------------------------------------------------------------

def _bdecode_end(b: bytes, i: int) -> int:
    """Index just past the bencoded value starting at i."""
    c = b[i:i + 1]
    if c == b"i":
        return b.index(b"e", i) + 1
    if c in (b"l", b"d"):
        i += 1
        while b[i:i + 1] != b"e":
            i = _bdecode_end(b, i)
        return i + 1
    colon = b.index(b":", i)
    return colon + 1 + int(b[i:colon])


def info_hash(kind: str, payload) -> str | None:
    """Upper-case hex v1 info-hash of a .torrent (bytes) or a magnet link; None if
    it can't be read (it's only used to recognise Peaks' own downloads)."""
    try:
        if kind == "magnet":
            m = re.search(r"xt=urn:btih:([0-9A-Za-z]+)", str(payload))
            if not m:
                return None
            v = m.group(1)
            if len(v) == 32:                                   # base32 form
                return base64.b32decode(v.upper()).hex().upper()
            return v.upper() if len(v) == 40 else None
        b = bytes(payload)
        if b[:1] != b"d":
            return None
        i = 1
        while b[i:i + 1] != b"e":
            kend = _bdecode_end(b, i)
            key = b[b.index(b":", i) + 1:kend]
            vend = _bdecode_end(b, kend)
            if key == b"info":
                return hashlib.sha1(b[kend:vend]).hexdigest().upper()
            i = vend
    except (ValueError, IndexError, TypeError):
        return None
    return None
