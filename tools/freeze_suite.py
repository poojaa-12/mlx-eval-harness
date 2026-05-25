from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


SUITE_FILES = [
    "instruction_following.jsonl",
    "adversarial.jsonl",
    "consistency.jsonl",
]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as infile:
        while True:
            chunk = infile.read(8192)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _line_count(path: Path) -> int:
    with path.open("r", encoding="utf-8") as infile:
        return sum(1 for _ in infile)


def _expected_manifest(suite_dir: Path, suite_version: str) -> dict[str, object]:
    files: dict[str, dict[str, object]] = {}
    for filename in SUITE_FILES:
        path = suite_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing suite file: {path}")
        files[filename] = {
            "sha256": _sha256_file(path),
            "count": _line_count(path),
        }

    return {
        "suite_version": suite_version,
        "description": "Frozen evaluation suite manifest for reproducible comparisons.",
        "files": files,
    }


def _load_manifest(path: Path) -> dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(f"Manifest does not exist: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _write_manifest(path: Path, manifest: dict[str, object]) -> None:
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze or check eval suite manifest")
    parser.add_argument("--suite", default="evals", help="Suite directory")
    parser.add_argument(
        "--manifest",
        default="suite_manifest.json",
        help="Manifest file name inside suite directory",
    )
    parser.add_argument(
        "--version",
        default="v0-starter",
        help="Suite version string to write/check",
    )
    parser.add_argument(
        "--mode",
        choices=["write", "check"],
        default="check",
        help="Write a manifest or check an existing one",
    )
    args = parser.parse_args()

    suite_dir = Path(args.suite)
    manifest_path = suite_dir / args.manifest

    expected = _expected_manifest(suite_dir, args.version)
    if args.mode == "write":
        _write_manifest(manifest_path, expected)
        print(f"Wrote manifest: {manifest_path}")
        return

    actual = _load_manifest(manifest_path)
    if actual != expected:
        print("Manifest check failed.")
        print("Run this to refresh after intentional suite edits:")
        print(
            f"python tools/freeze_suite.py --suite {args.suite} --version {args.version} --mode write"
        )
        raise SystemExit(1)

    print("Manifest check passed.")


if __name__ == "__main__":
    main()
