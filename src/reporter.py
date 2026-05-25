from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tabulate import tabulate


def print_summary(model_name: str, aggregates: dict[str, Any]) -> None:
    rows = [
        ["Model", model_name],
        ["Instruction Following", _fmt_pct(aggregates.get("instruction_following_accuracy"))],
        ["Adversarial Accuracy", _fmt_pct(aggregates.get("adversarial_accuracy"))],
        ["Consistency", _fmt_float(aggregates.get("consistency_score"), 3)],
        ["Mean TTFT (ms)", _fmt_float(aggregates.get("mean_ttft_ms"), 1)],
        [
            "Mean Throughput (tok/s)",
            _fmt_float(aggregates.get("mean_throughput_toks_per_sec"), 1),
        ],
        ["Mean Peak Mem (MB)", _fmt_float(aggregates.get("mean_peak_memory_mb"), 1)],
        ["N Evaluated", str(aggregates.get("n_evaluated", 0))],
    ]
    print("\nEvaluation Summary")
    print(tabulate(rows, tablefmt="simple"))


def save_results(path: str, payload: dict[str, Any]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.0%}"


def _fmt_float(value: float | None, decimals: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{decimals}f}"
