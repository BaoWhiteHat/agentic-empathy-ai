"""Rebuild per-experiment usage and latency summaries from preserved raw JSON."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("backend/evaluate/benchmark/results/phase5_refinement")
REGISTRY = ROOT / "architecture_experiment_registry.json"
RATES = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-6-luna": (0.10, 0.50),
    "text-embedding-3-small": (0.02, 0.0),
}


def normalize_model(name: str) -> str:
    if "gpt-4o-mini" in name:
        return "gpt-4o-mini"
    if "gpt-6-luna" in name:
        return "gpt-6-luna"
    return name


def artifact_usage(filename: str) -> tuple[dict[str, dict[str, int]], list[float], float]:
    data = json.loads((ROOT / filename).read_text(encoding="utf-8"))
    usage: dict[str, dict[str, int]] = {}
    latencies: list[float] = []
    retrieval_seconds = 0.0

    def walk(node: object) -> None:
        nonlocal retrieval_seconds
        if isinstance(node, dict):
            model = node.get("model")
            if isinstance(model, str) and ("input_tokens" in node or "output_tokens" in node):
                key = normalize_model(model)
                row = usage.setdefault(key, {"input_tokens": 0, "output_tokens": 0, "calls": 0})
                row["input_tokens"] += int(node.get("input_tokens") or 0)
                row["output_tokens"] += int(node.get("output_tokens") or 0)
                row["calls"] += 1
                if isinstance(node.get("latency_s"), (int, float)):
                    latencies.append(float(node["latency_s"]))
            if isinstance(node.get("embedding_model"), str) and (
                "embedding_tokens" in node or "embedding_tokens_recorded" in node
            ):
                row = usage.setdefault(
                    "text-embedding-3-small", {"input_tokens": 0, "output_tokens": 0, "calls": 0}
                )
                row["input_tokens"] += int(
                    node.get("embedding_tokens", node.get("embedding_tokens_recorded", 0)) or 0
                )
                row["calls"] += 1
            for key in ("embedding_and_similarity_seconds", "embedding_latency_s"):
                if isinstance(node.get(key), (int, float)):
                    retrieval_seconds += float(node[key])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(data)
    return usage, latencies, retrieval_seconds


def main() -> None:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    for experiment in registry["experiments"]:
        usage: dict[str, dict[str, int]] = {}
        latencies: list[float] = []
        retrieval_seconds = 0.0
        for filename in experiment["cost_artifacts"]:
            file_usage, file_latencies, file_retrieval_s = artifact_usage(filename)
            for model, values in file_usage.items():
                target = usage.setdefault(model, {"input_tokens": 0, "output_tokens": 0, "calls": 0})
                for key in target:
                    target[key] += values[key]
            latencies.extend(file_latencies)
            retrieval_seconds += file_retrieval_s
        cost = 0.0
        for model, values in usage.items():
            in_rate, out_rate = RATES.get(model, (0.0, 0.0))
            cost += (values["input_tokens"] * in_rate + values["output_tokens"] * out_rate) / 1_000_000
        experiment["recorded_api_usage"] = usage
        experiment["estimated_api_cost_usd"] = round(cost, 10)
        experiment["latency_summary"] = {
            "recorded_model_call_latency_total_s": round(sum(latencies), 4),
            "recorded_model_call_count_with_latency": len(latencies),
            "memory_embedding_and_similarity_total_s": round(retrieval_seconds, 4),
            "note": "Model-call latency sums concurrent/independent experiment calls and is descriptive; it is not wall-clock study duration. Embedding and similarity time is separately reported when saved.",
        }
    REGISTRY.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    print(f"Updated {len(registry['experiments'])} registry entries in {REGISTRY}")


if __name__ == "__main__":
    main()
