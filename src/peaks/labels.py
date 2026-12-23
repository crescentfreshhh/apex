"""Label store for Tier-2 training.

A label is a yes/no verdict on a single frame: "(this scene, this timestamp)
is / isn't the thing I want." Labels are grouped by **profile** (the taste tag,
e.g. "apex" or "apex:heels") so each profile trains its own classifier.

Backed by a plain JSON file — small, human-inspectable, gitignore-friendly.
Upserts are keyed by (cache key, rounded time, profile) so re-rating a frame
overwrites rather than duplicates.
"""

from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass
from pathlib import Path
from time import time as _now


@dataclass
class Label:
    key: str  # scene cache key (file fingerprint)
    time: float  # timestamp in seconds
    label: int  # 1 = positive (want it), 0 = negative
    profile: str  # taste tag this label belongs to
    scene_id: str | None = None
    ts: float = 0.0  # when the rating was made (unix time); 0 = pre-dates the field
    source: str = "explicit"  # "explicit" (👍/👎/⭐) or "engage" (implicit, from watching)
    weight: float = 1.0       # training weight (implicit signals count for less)


class LabelStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._labels: dict[tuple, Label] = {}
        self.load()

    @staticmethod
    def _id(key: str, time: float, profile: str) -> tuple:
        return (key, round(float(time), 2), profile)

    def load(self) -> None:
        from . import atomic

        self._labels = {}
        # a file two overlapping saves left damaged is repaired here (the first
        # complete snapshot is kept); anything else raises rather than reading as empty
        for d in atomic.read_json(self.path, default=[]):
            lab = Label(**d)
            self._labels[self._id(lab.key, lab.time, lab.profile)] = lab

    def save(self) -> Path:
        # its own temp file, flushed, then swapped in — hand-collected work must
        # survive a crash *and* two saves at once
        from . import atomic

        return atomic.write_json(self.path, [asdict(l) for l in self._labels.values()], indent=2)

    @classmethod
    @contextlib.contextmanager
    def editing(cls, path: str | Path):
        """Load → change → save with the file held, so two changes arriving
        together can't drop each other: `with LabelStore.editing(p) as s: s.add(…)`.
        Saves on a clean exit."""
        from . import atomic

        with atomic.edit_lock(path):
            store = cls(path)
            yield store
            store.save()

    def add(
        self,
        key: str,
        time: float,
        label: int,
        profile: str,
        scene_id: str | None = None,
        source: str = "explicit",
        weight: float = 1.0,
    ) -> None:
        lab = Label(
            key=key, time=float(time), label=int(label), profile=profile,
            scene_id=scene_id, ts=_now(),  # re-rating counts as recent activity
            source=source, weight=float(weight),
        )
        self._labels[self._id(key, time, profile)] = lab

    def move(self, lab: Label, profile: str) -> None:
        """This mark belongs to `profile` instead: its answer and date stay. One you
        already gave there stands. Caller should save()."""
        self._labels.pop(self._id(lab.key, lab.time, lab.profile), None)
        k = self._id(lab.key, lab.time, profile)
        if k not in self._labels:
            lab.profile = profile
            self._labels[k] = lab

    def remove_where(self, pred) -> int:
        """Delete every label matching `pred(label)`. Caller should save()."""
        drop = [k for k, lab in self._labels.items() if pred(lab)]
        for k in drop:
            del self._labels[k]
        return len(drop)

    def for_profile(self, profile: str) -> list[Label]:
        return [l for l in self._labels.values() if l.profile == profile]

    def labeled_ids(self, profile: str) -> set[tuple[str, float]]:
        """(key, rounded time) pairs already labeled for `profile` — used to
        exclude them from fresh labeling candidates."""
        return {
            (l.key, round(l.time, 2))
            for l in self._labels.values()
            if l.profile == profile
        }

    def counts(self, profile: str) -> tuple[int, int]:
        """(👍, 👎) you gave explicitly — implicit engagement isn't counted."""
        labs = [lab for lab in self.for_profile(profile) if lab.source == "explicit"]
        pos = sum(1 for l in labs if l.label == 1)
        return pos, len(labs) - pos

    def remove_one(self, key: str, time: float, profile: str) -> bool:
        """Delete one specific label (key, time, profile). Returns True if it
        existed. Caller should save(). Used by the taste label editor."""
        k = self._id(key, time, profile)
        if k in self._labels:
            del self._labels[k]
            return True
        return False

    def remove(self, profile: str, newer_than: float | None = None) -> int:
        """Delete labels for `profile`. With `newer_than` (unix ts), only those
        rated at/after it — an "undo the last N minutes". Returns how many were
        removed. Caller should save()."""
        drop = [
            k for k, lab in self._labels.items()
            if lab.profile == profile
            and (newer_than is None or (lab.ts or 0.0) >= newer_than)
        ]
        for k in drop:
            del self._labels[k]
        return len(drop)

    def profiles(self) -> list[str]:
        return sorted({l.profile for l in self._labels.values()})

    def __len__(self) -> int:
        return len(self._labels)

    def __iter__(self):
        return iter(self._labels.values())
