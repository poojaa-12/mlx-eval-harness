from __future__ import annotations

import time
from typing import Any

import mlx_lm
from mlx_lm.sample_utils import make_sampler
from tqdm import tqdm

from src.utils import measure_memory_mb


def load_model(model_path: str):
    """
    Load any MLX model by HF path or local directory.
    """
    print(f"Loading model: {model_path}")
    model, tokenizer = mlx_lm.load(model_path)
    return model, tokenizer


def _format_prompt(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return prompt


def run_inference(
    model,
    tokenizer,
    prompt: str,
    max_tokens: int = 256,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """
    Run a single prompt and measure latency + memory.
    """
    mem_before = measure_memory_mb()
    formatted = _format_prompt(tokenizer, prompt)
    prompt_tokens = tokenizer.encode(formatted)
    n_prompt_tokens = len(prompt_tokens)

    generated_segments: list[str] = []
    ttft_ms: float | None = None
    start_time = time.perf_counter()
    n_generated = 0
    sampler = make_sampler(temp=temperature, top_p=1.0)

    for chunk in mlx_lm.stream_generate(
        model,
        tokenizer,
        formatted,
        max_tokens=max_tokens,
        sampler=sampler,
    ):
        if ttft_ms is None:
            ttft_ms = (time.perf_counter() - start_time) * 1000
        generated_segments.append(chunk.text)
        n_generated = max(n_generated, int(chunk.generation_tokens))

    total_time = time.perf_counter() - start_time
    mem_after = measure_memory_mb()

    if ttft_ms is None:
        ttft_ms = total_time * 1000

    response = "".join(generated_segments).strip()

    time_after_first = max(total_time - (ttft_ms / 1000), 0.0)
    throughput = (
        (n_generated - 1) / time_after_first
        if n_generated > 1 and time_after_first > 0
        else 0.0
    )

    return {
        "response": response.strip(),
        "ttft_ms": round(ttft_ms, 1),
        "throughput_toks_per_sec": round(throughput, 1),
        "total_tokens": n_generated,
        "prompt_tokens": n_prompt_tokens,
        "peak_memory_mb": round(max(mem_after - mem_before, 0.0), 1),
    }


def run_eval_suite(
    model,
    tokenizer,
    prompts: list[dict[str, Any]],
    max_tokens: int = 256,
    temperature: float = 0.0,
) -> list[dict[str, Any]]:
    """Run all prompt items in a category."""
    results: list[dict[str, Any]] = []
    for item in tqdm(prompts, desc="Evaluating", unit="prompt"):
        inference_result = run_inference(
            model,
            tokenizer,
            item["prompt"],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        results.append({**item, **inference_result})
    return results
