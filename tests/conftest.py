"""Shared test isolation.

The web service persists GUI settings (models, sampling, clip length, export
quality) to PEAKS_SETTINGS (default /config/settings.json) and writes reels to
PEAKS_EXPORT_DIR (default /config/exports). A test that saves a setting without
pointing those at a temp dir would leak into the real /config and change the
behaviour of every later test that builds a Service — so pin both to a
per-test temp dir for every test.
"""

import pytest
from pathlib import Path


@pytest.fixture(autouse=True)
def _isolate_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("PEAKS_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.setenv("PEAKS_EXPORT_DIR", str(tmp_path / "exports"))
    monkeypatch.setenv("PEAKS_WARM_ON_START", "0")   # no background start-up load in tests
    # no minute-by-minute scheduler thread per app: dozens pile up across the
    # suite and their work lands in other tests' timing / memory measurements
    monkeypatch.setenv("PEAKS_SCHEDULER", "0")


@pytest.fixture(autouse=True)
def _isolate_measure_state(tmp_path, monkeypatch):
    """Ratings and grades bump the taste-measure counter under the configured
    models dir; tests that build a default Config (relative "models") would
    otherwise write it into the repo."""
    try:
        import peaks.web.service as svc_mod
    except ImportError:  # web extras not installed
        return
    monkeypatch.setattr(svc_mod.Service, "_measure_state_path",
                        lambda self: tmp_path / "taste-measure" / "measure_state.json")
    # …and the on-disk scene list, when a test builds a default Config
    real = svc_mod.Service._catalogue_disk_path
    monkeypatch.setattr(svc_mod.Service, "_catalogue_disk_path",
                        lambda self: real(self) if Path(self.cfg.modeling.dir).is_absolute()
                        else tmp_path / "catalogue_cache.json.gz")


@pytest.fixture(autouse=True)
def _isolate_labels(tmp_path, monkeypatch):
    """ModelingConfig.labels_path defaults to the relative "labels.json"; a test
    that builds a default Config would read and write the repo-root file (and
    leak labels between tests). Point every reader of the configured labels
    path at a per-test temp file whenever that path is relative."""
    try:
        import peaks.web.service as svc_mod
    except ImportError:  # web extras not installed
        return
    from peaks import atomic
    from peaks.labels import LabelStore

    def labels_path(self):
        p = Path(self.cfg.modeling.labels_path)
        return p if p.is_absolute() else tmp_path / "labels.json"

    Service = svc_mod.Service
    monkeypatch.setattr(Service, "_label_store",
                        lambda self: LabelStore(labels_path(self)))
    monkeypatch.setattr(Service, "_label_lock",
                        lambda self: atomic.edit_lock(labels_path(self)))
    monkeypatch.setattr(Service, "_label_edit",
                        lambda self: LabelStore.editing(labels_path(self)))
    # the backup/restore source list reads the path directly too
    real_parts = Service._part_sources

    def part_sources(self):
        parts = real_parts(self)
        if "labels" in parts:
            parts["labels"] = (labels_path(self), parts["labels"][1])
        return parts

    monkeypatch.setattr(Service, "_part_sources", part_sources)


@pytest.fixture(autouse=True)
def _reset_tier_state():
    """Retired/draining tiers are process-wide (peaks.tiers); a Service sets them
    from its settings. Start every test with none, so pure tier tests see the
    full scheme and one test's retirement never leaks into the next."""
    from peaks.tiers import set_retired

    set_retired(())
    yield
    set_retired(())
