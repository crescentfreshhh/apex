"""The user's keeper grading scheme, as one pure source of truth.

Stash ratings stop at 5 stars, so every keeper ties at the top. The O-counter is
used as the grade *above* 5 stars — not as an event count:

    unrated / 2-4 stars        → unreviewed
    1 star  (rating100 <= 20)  → rejected (Peaks hides these everywhere)
    5 stars, O = 17            → exceptionnelle
    5 stars, O = 18            → legendaire
    5 stars, O = 19            → merveilleuse   (the very top)
    5 stars, any other O       → anomaly        (to revalidate)

There used to be an Upscale tier (5 stars, O = 0, tag "personal upscale"); it
was retired once every one of those scenes was re-graded. A 5★ scene with O 0
now reads as an anomaly, and a scene still carrying the old tag as a tag
conflict — stragglers surface instead of being filed silently.

Merveilleuse was once the lowest keeper (O = 16) and was retired. It is now the
top grade, above Légendaire, with an O-count of its own: a scene still at 16 reads
as an anomaly, never as top shelf. Only you give it: the tier model learns from it
as Légendaire and never suggests it. Flat scenes only — VR's top is 5★.

A tier can be retired in two steps (settings.json), though none is open to it now
(`RETIRABLE`), so what an older version saved there is ignored:

* **draining** (`draining_tiers`): the tier still exists and still grades, but
  the tier model stops learning from it, and Peaks suggests a live tier for each;
* **retired** (`retired_tiers`): its O-count reads as an anomaly, it can't be
  graded into, and it leaves every list.

Tier keys are stable ASCII ids; display names are configurable (settings.json
`tier_names`) and default to the user's own names.
"""

from __future__ import annotations

# ordered worst → best among graded keepers, with the review states around them
TIERS: tuple[str, ...] = (
    "unreviewed", "rejected", "anomaly",
    "exceptionnelle", "legendaire", "merveilleuse",
)

KEEPER_TIERS: tuple[str, ...] = ("exceptionnelle", "legendaire", "merveilleuse")
# the best of the best: never suggested lower, never promoted by a saved moment
TOP_TIERS: tuple[str, ...] = ("legendaire", "merveilleuse")

DEFAULT_NAMES: dict[str, str] = {
    "unreviewed": "Unreviewed",
    "rejected": "Rejected",
    "anomaly": "Anomaly",
    "merveilleuse": "Merveilleuse",
    "exceptionnelle": "Exceptionnelle",
    "legendaire": "Légendaire",
}

# grade → (rating100, o_counter). o_counter None = leave the O-count untouched.
GRADES: dict[str, tuple[int, int | None]] = {
    "merveilleuse": (100, 19),
    "legendaire": (100, 18),
    "exceptionnelle": (100, 17),
    "reject": (20, None),
}

_O_TIER = {17: "exceptionnelle", 18: "legendaire", 19: "merveilleuse"}

# VR is graded on the stars alone — no O-count, no tier tags, no Merveilleuse:
#   unrated / 2-3 stars → unreviewed · 1 star → rejected
#   4 stars (80)        → exceptionnelle · 5 stars (100) → legendaire (both organized)
VR_GRADES: dict[str, int] = {"legendaire": 100, "exceptionnelle": 80, "reject": 20}
_VR_TIER = {100: "legendaire", 80: "exceptionnelle"}

# keeper tiers that can be drained and retired: none now
RETIRABLE: tuple[str, ...] = ()
_RETIRED: set[str] = set()
_DRAINING: set[str] = set()


def set_retired(tiers, draining=()) -> None:
    """The process-wide retired and draining tiers (the service sets these from
    its settings). A tier can't be both: retired wins."""
    _RETIRED.clear()
    _RETIRED.update(t for t in tiers or () if t in RETIRABLE)
    _DRAINING.clear()
    _DRAINING.update(t for t in draining or () if t in RETIRABLE and t not in _RETIRED)


def is_top(tier) -> bool:
    """Légendaire or better."""
    return tier in TOP_TIERS


def draining() -> tuple[str, ...]:
    return tuple(t for t in KEEPER_TIERS if t in _DRAINING)


def learned_tiers() -> tuple[str, ...]:
    """Keeper tiers the tier model learns from: live and not being drained."""
    return tuple(t for t in KEEPER_TIERS if t not in _RETIRED and t not in _DRAINING)


def retired() -> tuple[str, ...]:
    return tuple(t for t in KEEPER_TIERS if t in _RETIRED)


def keeper_tiers() -> tuple[str, ...]:
    """The keeper tiers still in use, worst → best."""
    return tuple(t for t in KEEPER_TIERS if t not in _RETIRED)


def grades() -> dict[str, tuple[int, int | None]]:
    """The grades that can be applied now (a retired tier can't be graded into)."""
    return {g: v for g, v in GRADES.items() if g not in _RETIRED}

# weights for ranking by tier (performer leaderboard, statistics)
TIER_WEIGHT: dict[str, int] = {"exceptionnelle": 2, "legendaire": 3, "merveilleuse": 4}


def tier_of(rating100, o_counter, vr: bool = False) -> str:
    """The tier for a scene's Stash rating (0-100 scale, None = unrated) and
    O-count — or, for VR (`vr=True`), its stars alone (see VR_GRADES)."""
    try:
        r = int(rating100) if rating100 is not None else 0
    except (TypeError, ValueError):
        r = 0
    if r <= 0:
        return "unreviewed"
    if r <= 20:
        return "rejected"
    if vr:
        if r in _VR_TIER:
            return _VR_TIER[r]
        return "unreviewed" if r <= 60 else "anomaly"     # 2-3★ unreviewed; 4½★ etc. to revalidate
    if r < 100:
        return "unreviewed"
    try:
        o = int(o_counter or 0)
    except (TypeError, ValueError):
        o = 0
    t = _O_TIER.get(o, "anomaly")
    return "anomaly" if t in _RETIRED else t


def tier_names(overrides: dict | None = None) -> dict[str, str]:
    """Display names, with any user overrides applied (unknown keys ignored)."""
    names = dict(DEFAULT_NAMES)
    for k, v in (overrides or {}).items():
        if k in names and isinstance(v, str) and v.strip():
            names[k] = v.strip()[:40]
    return names


# --- tier tags (drive the user's renamer plugin) ---------------------------------
# Grading into one of these tiers gives the scene exactly ONE of these tags (all
# others removed) and marks it organized; the renamer plugin then files it into
# that tier's folder. Two tier tags at once break the plugin. Names are
# configurable (settings.json `tier_tags`); these are the defaults.

TIER_TAGS: dict[str, str] = {
    "legendaire": "legendaire",
    "exceptionnelle": "exceptionnelle",
    "merveilleuse": "merveilleuse",
}

# tags of retired tiers: grading still strips them (the renamer may have a rule
# for them), and a scene carrying one is a tag conflict until it's re-graded
RETIRED_TIER_TAGS: dict[str, str] = {
    "upscale": "personal upscale",
}


def tier_tags(overrides: dict | None = None, live: bool = True) -> dict[str, str]:
    """Tier → tag name. `live` leaves out retired tiers (their tags then read as
    retired tags: see `retired_tags`)."""
    tags = dict(TIER_TAGS)
    for k, v in (overrides or {}).items():
        if k in tags and isinstance(v, str) and v.strip():
            tags[k] = v.strip()[:80]
    return {k: v for k, v in tags.items() if not (live and k in _RETIRED)}


def retired_tags(overrides: dict | None = None) -> dict[str, str]:
    """Tags of retired tiers, old and new: grading strips them, carrying one is a conflict."""
    out = dict(RETIRED_TIER_TAGS)
    every = tier_tags(overrides, live=False)
    out.update({t: every[t] for t in _RETIRED if t in every})
    return out


def tag_state(tier: str, tag_names: list[str], organized: bool,
              tags: dict[str, str] | None = None, old: dict[str, str] | None = None,
              vr: bool = False) -> dict:
    """How a scene's tier tags line up with its grade.

    {present: [tiers whose tag it carries], conflict: str|None, needs_sync: bool}
    conflict: two or more tier tags, or a tier tag that disagrees with the
    O-count grade. needs_sync: a tagged tier missing its tag / organized flag,
    or carrying another tier's tag (fixable by the explicit tag sync)."""
    tags = {k: v for k, v in (tags or TIER_TAGS).items() if k not in _RETIRED}
    old = old if old is not None else retired_tags()
    have = {n.strip().lower() for n in tag_names or []}
    present = [t for t, name in tags.items() if name.lower() in have]
    retired = [t for t, name in old.items() if name.lower() in have]
    conflict = None
    if retired:
        conflict = "carries a retired tier tag (" + ", ".join(old[t] for t in retired) + ")"
    elif len(present) >= 2:
        conflict = "several tier tags"
    elif present and present[0] != tier:
        conflict = "tier tag disagrees with the grade"
    if vr:                       # VR carries no tier tags: nothing to sync, nothing to disagree with
        return {"present": present, "conflict": None, "needs_sync": False}
    needs_sync = (tier in tags and (present != [tier] or not organized)) or bool(retired)
    return {"present": present, "conflict": conflict, "needs_sync": needs_sync}


# --- file quality ------------------------------------------------------------

RES_CLASSES: tuple[str, ...] = ("SD", "720p", "1080p", "1440p", "4K", "5K", "6K", "7K", "8K")


def res_class(width, height) -> str | None:
    """Resolution class. Up to 1440p it goes by the SHORT side, so vertical
    video classifies like landscape (1080x1920 is 1080p). From 4K up it goes by
    the LONG side — how 4K–8K (and VR, often 2:1 side-by-side: 5760x2880 is 6K,
    8192x4096 is 8K) are named — so a 3840x1920 VR file is 4K, not 1080p."""
    try:
        w, h = int(width), int(height)
    except (TypeError, ValueError):
        return None
    short, long_ = min(w, h), max(w, h)
    if short <= 0:
        return None
    if long_ >= 3800 or short >= 2000:
        if long_ >= 7600:
            return "8K"
        if long_ >= 6600:
            return "7K"
        if long_ >= 5600:
            return "6K"
        if long_ >= 4800:
            return "5K"
        return "4K"
    if short >= 1400:
        return "1440p"
    if short >= 1000:
        return "1080p"
    if short >= 700:
        return "720p"
    return "SD"


def quality_of(meta: dict) -> dict:
    """Quality facts for a scene from its Stash file metadata: resolution class,
    megabits/s, frame rate, codec, and bits per pixel per frame (bpp) — bitrate
    normalized by resolution and fps, so a 1080p and a 4K file are comparable."""
    w, h = meta.get("width"), meta.get("height")
    try:
        br = float(meta.get("bit_rate") or 0)
    except (TypeError, ValueError):
        br = 0.0
    try:
        fps = float(meta.get("frame_rate") or 0)
    except (TypeError, ValueError):
        fps = 0.0
    bpp = None
    try:
        if br > 0 and fps > 0 and int(w) > 0 and int(h) > 0:
            bpp = br / (int(w) * int(h) * fps)
    except (TypeError, ValueError):
        bpp = None
    try:
        dims = (int(w), int(h)) if int(w) > 0 and int(h) > 0 else None
    except (TypeError, ValueError):
        dims = None
    return {
        "res": res_class(w, h),
        "w": dims[0] if dims else None,
        "h": dims[1] if dims else None,
        "mbps": round(br / 1e6, 1) if br > 0 else None,
        "fps": round(fps, 2) if fps > 0 else None,
        "codec": (meta.get("video_codec") or "").lower() or None,
        "bpp": round(bpp, 4) if bpp is not None else None,
    }
