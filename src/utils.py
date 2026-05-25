from __future__ import annotations

import os

import psutil


def measure_memory_mb() -> float:
    """Current process RSS memory in MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024
