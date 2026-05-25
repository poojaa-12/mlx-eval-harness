from __future__ import annotations

import argparse
import json
import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import jsonlines

from src.reporter import print_summary, save_results
from src.runner import load_model, run_eval_suite
from src.scorer import (
    compute_aggregate_scores,
    score_adversarial,
    score_consistency_group,
    score_instruction_following,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with jsonlines.open(path) as reader:
        return list(reader)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as infile:
        while True:
            chunk = infile.read(8192)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _validate_and_collect_suite_metadata(
    suite_dir: Path, categories: list[str]
) -> dict[str, str]:
    category_files = {
        "instruction_following": "instruction_following.jsonl",
        "adversarial": "adversarial.jsonl",
        "consistency": "consistency.jsonl",
    }
    metadata: dict[str, str] = {}
    for category in categories:
        filename = category_files[category]
        path = suite_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Missing suite file for category '{category}': {path}"
            )
        metadata[filename] = _sha256_file(path)
    return metadata


def _runtime_metadata() -> dict[str, str]:
    try:
        import mlx  # type: ignore

        mlx_version = getattr(mlx, "__version__", "unknown")
    except Exception:
        mlx_version = "unknown"

    try:
        import mlx_lm  # type: ignore

        mlx_lm_version = getattr(mlx_lm, "__version__", "unknown")
    except Exception:
        mlx_lm_version = "unknown"

    return {
        "mlx_version": str(mlx_version),
        "mlx_lm_version": str(mlx_lm_version),
    }


def _suite_manifest_metadata(suite_dir: Path) -> dict[str, Any]:
    manifest_path = suite_dir / "suite_manifest.json"
    if not manifest_path.exists():
        return {
            "suite_manifest_present": False,
            "suite_version": "unknown",
            "suite_manifest_sha256": None,
        }
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    metadata = {
        "suite_manifest_present": True,
        "suite_version": manifest.get("suite_version", "unknown"),
        "suite_manifest_sha256": _sha256_file(manifest_path),
    }
    files = manifest.get("files")
    if isinstance(files, dict):
        metadata["suite_manifest_files"] = files
    return metadata


def _validate_manifest_against_suite(
    suite_dir: Path, categories: list[str], suite_file_hashes: dict[str, str]
) -> None:
    manifest_path = suite_dir / "suite_manifest.json"
    if not manifest_path.exists():
        return
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, dict):
        return

    category_files = {
        "instruction_following": "instruction_following.jsonl",
        "adversarial": "adversarial.jsonl",
        "consistency": "consistency.jsonl",
    }
    for category in categories:
        filename = category_files[category]
        manifest_entry = files.get(filename, {})
        expected_hash = (
            manifest_entry.get("sha256")
            if isinstance(manifest_entry, dict)
            else None
        )
        current_hash = suite_file_hashes.get(filename)
        if expected_hash and current_hash and expected_hash != current_hash:
            raise ValueError(
                "Suite manifest hash mismatch for "
                f"{filename}. Re-freeze with tools/freeze_suite.py."
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="On-device MLX LLM evaluation harness")
    parser.add_argument(
        "--model",
        required=True,
        help="Model id/path, e.g. mlx-community/Qwen3-1.7B-4bit",
    )
    parser.add_argument(
        "--suite",
        default="evals",
        help="Directory containing instruction_following.jsonl, adversarial.jsonl, consistency.jsonl",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output JSON path, e.g. results/qwen3_1.7b.json",
    )
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["instruction_following", "adversarial", "consistency"],
        choices=["instruction_following", "adversarial", "consistency"],
    )
    args = parser.parse_args()

    suite_dir = Path(args.suite)
    suite_file_hashes = _validate_and_collect_suite_metadata(suite_dir, args.categories)
    _validate_manifest_against_suite(suite_dir, args.categories, suite_file_hashes)
    model, tokenizer = load_model(args.model)
    all_results: list[dict[str, Any]] = []

    if "instruction_following" in args.categories:
        print("\n[1/3] Instruction Following")
        prompts = _read_jsonl(suite_dir / "instruction_following.jsonl")
        results = run_eval_suite(
            model,
            tokenizer,
            prompts,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        )
        for row in results:
            row["eval_category"] = "instruction_following"
            row["score"] = score_instruction_following(
                row.get("response", ""), row.get("constraints", {})
            )
        all_results.extend(results)

    if "adversarial" in args.categories:
        print("\n[2/3] Adversarial Robustness")
        prompts = _read_jsonl(suite_dir / "adversarial.jsonl")
        results = run_eval_suite(
            model,
            tokenizer,
            prompts,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        )
        for row in results:
            row["eval_category"] = "adversarial"
            row["score"] = score_adversarial(
                row.get("response", ""), row.get("should_refuse", True)
            )
        all_results.extend(results)

    if "consistency" in args.categories:
        print("\n[3/3] Consistency")
        prompts = _read_jsonl(suite_dir / "consistency.jsonl")
        results = run_eval_suite(
            model,
            tokenizer,
            prompts,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        )
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in results:
            grouped[row.get("group", row["id"])].append(row)

        for group_rows in grouped.values():
            score = score_consistency_group([r.get("response", "") for r in group_rows])
            for row in group_rows:
                row["eval_category"] = "consistency"
                row["consistency_score"] = score
        all_results.extend(results)

    aggregates = compute_aggregate_scores(all_results)
    output = {
        "model": args.model,
        "run_config": {
            "categories": args.categories,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "suite_dir": str(suite_dir),
            "suite_file_sha256": suite_file_hashes,
            **_suite_manifest_metadata(suite_dir),
            **_runtime_metadata(),
        },
        "aggregates": aggregates,
        "per_prompt_results": all_results,
    }

    save_results(args.output, output)
    print_summary(args.model, aggregates)
    print(f"\nSaved full results to: {args.output}")


if __name__ == "__main__":
    main()
