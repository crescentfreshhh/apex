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
    monkeypatch.setenv("PEAKS_QUIET_START_MIN", "0")  # a just-built test app starts its jobs at once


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
    """Taste marks go to "labels.json" where Peaks runs. Left there by one test, they changed what
    a later one found, so whether that one passed depended on which ran first."""
    from peaks.config import ModelingConfig

    real = ModelingConfig.__init__

    def init(self, *a, **k):
        real(self, *a, **k)
        if self.labels_path == "labels.json":
            self.labels_path = str(tmp_path / "labels.json")

    monkeypatch.setattr(ModelingConfig, "__init__", init)


@pytest.fixture(autouse=True)
def _reset_tier_state():
    """Retired/draining tiers are process-wide (peaks.tiers); a Service sets them
    from its settings. Start every test with none, so pure tier tests see the
    full scheme and one test's retirement never leaks into the next."""
    from peaks.tiers import set_retired

    set_retired(())
    yield
    set_retired(())


@pytest.fixture(autouse=True)
def _no_leftover_concept_pass(monkeypatch):
    """A mark on a concept starts a background pass a minute later. The state folder comes from
    the environment, so one left by an earlier test would write into a later test's folder."""
    import threading

    yield
    for t in threading.enumerate():
        if isinstance(t, threading.Timer) and getattr(t.function, "__name__", "") == "highlights_warm":
            t.cancel()
    for t in threading.enumerate():
        if t.name == "peaks-highlights-warm":
            t._started.wait(30)                         # (seen in the moment before it has started)
            t.join(30)
