"""Measure local graph construction/PPR/selection time on the frozen B2 dev cases."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "backend/evaluate/benchmark/development"))
from probe_graph_ppr_memory_b2_200 import BASE, PHASE5, controls, graph_ppr  # noqa: E402

BASE_OUTPUT = json.loads(BASE.read_text(encoding="utf8"))
OUT = PHASE5 / "v3_memory_graph_ppr_b2_200_local_overhead.json"
rows = []
for row in BASE_OUTPUT["results"]:
    case_id = str(row["case_id"])
    case = controls.BY_ID[case_id]
    turns = controls.prepare_history(case)["turns"]
    bm25_ids = row["retrieval"]["bm25"].get("selected_turn_ids", [])
    hybrid_ids = row["retrieval"]["current_hybrid_v3_exact"].get("selected_turn_ids", [])
    started = time.perf_counter()
    selected, details = graph_ppr(row["question"], turns, bm25_ids, hybrid_ids)
    elapsed = time.perf_counter() - started
    rows.append({"case_id": case_id, "latency_s": elapsed, "selected_turn_count": len(selected),
                 "graph_nodes": details["graph_nodes"], "graph_edges": details["graph_edges"],
                 "query_concept_count": details["query_concept_count"],
                 "context_tokens_o200k": details["selected_context_tokens_o200k"]})
    print(case_id, round(elapsed, 4), flush=True)

latencies = sorted(row["latency_s"] for row in rows)
output = {
    "description": "Single local replay of graph construction, 12-step PPR and token-budgeted turn selection; no provider call or answer generation.",
    "n_cases": len(rows),
    "mean_latency_s": sum(latencies) / len(latencies),
    "median_latency_s": latencies[len(latencies) // 2],
    "p95_latency_s": latencies[int(0.95 * (len(latencies) - 1))],
    "max_latency_s": max(latencies),
    "mean_graph_nodes": sum(row["graph_nodes"] for row in rows) / len(rows),
    "mean_graph_edges": sum(row["graph_edges"] for row in rows) / len(rows),
    "mean_context_tokens_o200k": sum(row["context_tokens_o200k"] for row in rows) / len(rows),
    "case_measurements": rows,
}
OUT.write_text(json.dumps(output, indent=2), encoding="utf8")
print(json.dumps({k: v for k, v in output.items() if k != "case_measurements"}, indent=2))
