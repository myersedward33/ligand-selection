"""Skip tests whose inputs are absent.

The raw files are licensed and never committed, so a fresh clone has neither them nor anything
built from them. Tests marked `needs_raw` read the raw files; tests marked `needs_build` read
data/interim or data/processed, which the pipeline regenerates. Everything else runs on the
committed results and code alone, so the tests pass on a fresh clone.
"""
import pytest

from ligsel.paths import INTERIM_DIR, PROCESSED_DIR

BUILT = [PROCESSED_DIR / "joined.csv", PROCESSED_DIR / "kraken_2025.csv.gz", INTERIM_DIR / "si_yields.csv"]


def _raw_present() -> bool:
    try:
        from ligsel.acquire import verify
        return verify() == []
    except Exception:
        return False


def pytest_configure(config):
    config.addinivalue_line("markers", "needs_raw: reads the licensed raw files (see data/README.md)")
    config.addinivalue_line("markers", "needs_build: reads data/interim or data/processed (build the pipeline first; see README.md)")


def pytest_collection_modifyitems(config, items):
    skip_raw = pytest.mark.skip(reason="raw files not present; see data/README.md")
    skip_build = pytest.mark.skip(reason="pipeline outputs not built; see Reproducing the results in README.md")
    raw_ok = None
    built_ok = all(p.exists() for p in BUILT)
    for item in items:
        if "needs_raw" in item.keywords:
            raw_ok = _raw_present() if raw_ok is None else raw_ok
            if not raw_ok:
                item.add_marker(skip_raw)
        if "needs_build" in item.keywords and not built_ok:
            item.add_marker(skip_build)
