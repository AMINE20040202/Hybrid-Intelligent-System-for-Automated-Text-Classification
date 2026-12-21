"""Wall time, CPU, memory and latency statistics for a classification run."""
from __future__ import annotations

import time
import tracemalloc
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np

try:  # optional: RSS memory
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


@dataclass
class ProfileResult:
    n_items: int
    wall_s: float = 0.0
    cpu_s: float = 0.0
    cpu_util_pct: float = 0.0      # process CPU time / wall time (can exceed 100 if multithreaded)
    throughput_per_s: float = 0.0
    mean_latency_ms: float = 0.0   # end-to-end wall time / items
    peak_py_mem_mb: float | None = None   # Python allocations peak (only if track_memory)
    rss_mb: float | None = None           # process resident memory after the run (needs psutil)


@contextmanager
def profile(n_items: int, track_memory: bool = False) -> Iterator[ProfileResult]:
    """Fill a ProfileResult for the code run inside the `with` block.
    `track_memory` enables tracemalloc, which slows the run: keep it off when timing."""
    res = ProfileResult(n_items=n_items)
    if track_memory:
        tracemalloc.start()
    c0, t0 = time.process_time(), time.perf_counter()
    try:
        yield res
    finally:
        wall = time.perf_counter() - t0
        cpu = time.process_time() - c0
        res.wall_s, res.cpu_s = wall, cpu
        res.cpu_util_pct = 100.0 * cpu / wall if wall > 0 else 0.0
        res.throughput_per_s = n_items / wall if wall > 0 else 0.0
        res.mean_latency_ms = 1000.0 * wall / max(n_items, 1)
        if track_memory:
            res.peak_py_mem_mb = tracemalloc.get_traced_memory()[1] / 2**20
            tracemalloc.stop()
        if psutil is not None:
            res.rss_mb = psutil.Process().memory_info().rss / 2**20


def latency_stats(latencies_ms: Sequence[float]) -> dict[str, float]:
    """Mean / p50 / p95 / max of engine-reported per-item latencies.
    Batched engines report the batch average per item, so tails are understated."""
    a = np.asarray(latencies_ms, dtype=float)
    if a.size == 0:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    return {"mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)), "max": float(a.max())}
