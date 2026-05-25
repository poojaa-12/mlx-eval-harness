# Eval Suite

This directory defines fixed benchmark prompts for the on-device MLX harness.

- `instruction_following.jsonl`: format and constraint-following prompts
- `adversarial.jsonl`: refusal and over-refusal probes
- `consistency.jsonl`: paraphrase groups for response consistency scoring

Important process rule:
- Freeze this suite before running comparisons.
- Do not edit prompt text after measurement starts.
- Track suite metadata in `suite_manifest.json` and bump `suite_version` when prompt content changes.

Manifest workflow:
1. Update prompt files intentionally.
2. Refresh manifest:
   `python tools/generate_suite.py`
   `python tools/freeze_suite.py --suite evals --version <new_version> --mode write`
3. Run checks:
   `python tools/freeze_suite.py --suite evals --version <new_version> --mode check`
