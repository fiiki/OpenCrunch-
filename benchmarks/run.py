#!/usr/bin/env python3
"""Benchmark runner for OpenCrunch compression strategies."""

import json
import os
import sys
import time
from pathlib import Path

# Ensure the package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from opencrunch.compressor import Compressor
from opencrunch.pruner import Pruner
from opencrunch.quality import QualityScorer
from opencrunch.auditor import Auditor


def load_conversations(path: str | None = None) -> list[dict]:
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "sample_conversations.json")
    with open(path) as f:
        return json.load(f)


def run_benchmark(conversations: list[dict]) -> list[dict]:
    strategies = ["trim", "dedup", "summarize"]
    scorer = QualityScorer()
    results = []

    for convo in conversations:
        name = convo["name"]
        messages = convo["messages"]

        for strategy in strategies:
            compressor = Compressor(strategy=strategy)
            pruner = Pruner(threshold=0.3)

            t0 = time.perf_counter()
            compressed = compressor.compress(messages)
            pruned = pruner.prune(compressed)
            elapsed = time.perf_counter() - t0

            comp_stats = compressor.stats(messages, pruned)
            quality = scorer.report(messages, pruned)

            results.append({
                "conversation": name,
                "strategy": strategy,
                "original_messages": comp_stats["original_messages"],
                "result_messages": comp_stats["compressed_messages"],
                "original_tokens": comp_stats["original_tokens"],
                "result_tokens": comp_stats["compressed_tokens"],
                "reduction_pct": comp_stats["reduction_pct"],
                "quality_overall": quality["overall"],
                "quality_coverage": quality["coverage"],
                "quality_coherence": quality["coherence"],
                "elapsed_ms": round(elapsed * 1000, 2),
            })

    return results


def print_results(results: list[dict]) -> None:
    header = (
        f"{'Conversation':<20} {'Strategy':<12} {'Msgs':>6} {'Result':>6} "
        f"{'Tokens':>7} {'Result':>7} {'Reduction':>9} {'Quality':>8} {'Time':>8}"
    )
    print("\n" + "=" * len(header))
    print("OpenCrunch Benchmark Results")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for r in results:
        print(
            f"{r['conversation']:<20} {r['strategy']:<12} {r['original_messages']:>6} "
            f"{r['result_messages']:>6} {r['original_tokens']:>7} {r['result_tokens']:>7} "
            f"{r['reduction_pct']:>8.1f}% {r['quality_overall']:>7.3f} "
            f"{r['elapsed_ms']:>6.2f}ms"
        )

    print("-" * len(header))

    # Summary
    avg_reduction = sum(r["reduction_pct"] for r in results) / len(results)
    avg_quality = sum(r["quality_overall"] for r in results) / len(results)
    print(f"\nAverage reduction: {avg_reduction:.1f}%")
    print(f"Average quality:   {avg_quality:.3f}")
    print()


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else None
    conversations = load_conversations(path)
    print(f"Loaded {len(conversations)} conversation(s)")
    results = run_benchmark(conversations)
    print_results(results)


if __name__ == "__main__":
    main()
