"""Incremental bar cache: fetch the full history once, then only the last few bars per poll."""
from typing import Dict, Optional

import numpy as np

COLUMNS = ("time", "open", "high", "low", "close", "tick_volume")
INCREMENTAL_BARS = 3


class BarCache:
    def __init__(self, capacity: int, bar_seconds: int):
        self.capacity = capacity
        self.bar_seconds = bar_seconds
        self.data: Dict[str, np.ndarray] = {}
        self.needs_full = True

    @property
    def size(self) -> int:
        return len(self.data["time"]) if self.data else 0

    def request_count(self) -> int:
        return self.capacity if self.needs_full else INCREMENTAL_BARS

    def update(self, rates: Optional[dict]) -> bool:
        """Merge a bridge `__rates__` payload. Returns True if the latest bar changed."""
        if not rates or not rates.get("columns") or not rates["columns"].get("time"):
            return False
        cols = rates["columns"]
        new = {c: np.asarray(cols[c], dtype=float if c != "time" else np.int64) for c in COLUMNS}

        if self.needs_full or not self.data:
            self.data = {c: new[c][-self.capacity:] for c in COLUMNS}
            self.needs_full = False
            return True

        first_new = new["time"][0]
        last_cached = self.data["time"][-1]
        if first_new > last_cached + self.bar_seconds:
            # Possibly missed bars beyond the incremental window; refetch everything next poll.
            self.needs_full = True
            return False

        before = self.data["close"][-1], self.data["time"][-1]
        keep = self.data["time"] < first_new
        merged = {c: np.concatenate((self.data[c][keep], new[c])) for c in COLUMNS}
        self.data = {c: merged[c][-self.capacity:] for c in COLUMNS}
        return (self.data["close"][-1], self.data["time"][-1]) != before or not keep.all()

    def ohlc(self):
        d = self.data
        return d["open"], d["high"], d["low"], d["close"]

    @property
    def last_bar_time(self) -> int:
        return int(self.data["time"][-1])
