from __future__ import annotations

import sys
import threading
from collections import Counter

from tqdm import tqdm


class BatchProgress:
    """Thread-safe optimization/metric progress for one task partition."""

    def __init__(self, label: str, total: int, *, evaluate: bool) -> None:
        if total <= 0:
            raise ValueError(f"Progress total must be positive, got {total}")
        self._lock = threading.Lock()
        self._optimization_counts: Counter[str] = Counter()
        self._metric_counts: Counter[str] = Counter()
        self._quality_counts: Counter[str] = Counter()
        self._optimization_sequences: set[str] = set()
        self._metric_sequences: set[str] = set()
        self._resumed_count = 0
        self._optimization_bar = tqdm(
            total=total,
            desc=f"{label} optimize",
            unit="seq",
            position=0,
            leave=True,
            dynamic_ncols=True,
        )
        self._metric_bar = (
            tqdm(
                total=total,
                desc=f"{label} metrics ",
                unit="seq",
                position=1,
                leave=True,
                dynamic_ncols=True,
            )
            if evaluate
            else None
        )

    @staticmethod
    def _short_sequence(sequence: str, width: int = 40) -> str:
        value = str(sequence)
        if len(value) <= width:
            return value
        return "…" + value[-(width - 1) :]

    def optimization_done(
        self,
        status: str,
        sequence: str,
        *,
        resumed: bool = False,
    ) -> None:
        normalized = "success" if status == "success" else "failed"
        with self._lock:
            if sequence in self._optimization_sequences:
                return
            self._optimization_sequences.add(sequence)
            self._optimization_counts[normalized] += 1
            if resumed:
                self._resumed_count += 1
            self._optimization_bar.set_postfix(
                ok=self._optimization_counts["success"],
                failed=self._optimization_counts["failed"],
                resumed=self._resumed_count,
                last=self._short_sequence(sequence),
                refresh=False,
            )
            self._optimization_bar.update(1)

    def metric_done(
        self,
        status: str,
        quality_status: str,
        sequence: str,
    ) -> None:
        if self._metric_bar is None:
            return
        if status == "success":
            normalized = "success"
        elif status == "failed":
            normalized = "failed"
        else:
            normalized = "skipped"
        with self._lock:
            if sequence in self._metric_sequences:
                return
            self._metric_sequences.add(sequence)
            self._metric_counts[normalized] += 1
            if quality_status:
                self._quality_counts[str(quality_status)] += 1
            postfix = {"ok": self._metric_counts["success"], "failed": self._metric_counts["failed"], "skipped": self._metric_counts["skipped"], "last": self._short_sequence(sequence)}
            if self._quality_counts["pass"] or self._quality_counts["poor"]:
                postfix["poor"] = self._quality_counts["poor"]
            self._metric_bar.set_postfix(**postfix, refresh=False)
            self._metric_bar.update(1)

    def write(self, message: str) -> None:
        with self._lock:
            tqdm.write(str(message), file=sys.stderr)

    def close(self) -> None:
        with self._lock:
            self._optimization_bar.close()
            if self._metric_bar is not None:
                self._metric_bar.close()
