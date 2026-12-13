import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest


@pytest.fixture(autouse=True)
def _default_strategy(monkeypatch):
    """Most tests exercise the score strategy / M5 defaults; trend tests set STRATEGY=trend explicitly."""
    monkeypatch.setenv("STRATEGY", "score")
