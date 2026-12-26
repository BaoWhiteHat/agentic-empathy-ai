"""Predeclared exploratory B3 screen. Never opens sealed data or changes evaluator."""
import asyncio
import json
import time
import uuid
from pathlib import Path
from statistics import mean

from backend.evaluate.unified.suites import load
from backend.evaluate.unified.adapters import history_records
from backend.evaluate.unified.judging import judge
from soulmate_runtime.experiments.common import setup_env, local_memory, knowledge, system, seed, clean
from soulmate_runtime.config import GRAPH_POLICY
from soulmate_runtime.runtime import Runtime, make_gateway, usage_scope, _estimated_cost
from agent.safety_v3 import Decision
from soulmate_runtime.adapter import SoulMateGraphAdapter

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "backend/evaluate/benchmark/results/phase5_router_research"
IDS = [f"B3M-{group}{number:02}" for group in "ABCD" for number in (11, 12)]
MODES = ["factorial_none", "factorial_k", "factorial_m", "factorial_km"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {"ids": IDS, "modes": MODES, "selection": "same eight cases as v2; chosen for factorial control coverage, with prior exposure to v2 outputs",
        "primary": "paired frozen quality-2.0.0 mean, exploratory only", "prior_exposure": "all 240 cases previously used",
        "selection_rule": "Estimate paired 2x2 Knowledge and Memory main contrasts and interaction; observed per-case max is optimistically biased exploratory headroom, not a deployable policy. No learned policy training from this cohort.",
        "cache": "native provider cache uncontrolled; same case and alternating architecture ordering; report usage",
        "model": "gpt-6-luna", "reasoning": "medium", "notes": "All four factorial arms hold profile off: existing B3 profiles do not establish eligible consented preferences; profile marginal contribution is not identifiable. Shared per-case safety decision is reused and separately metered."}
    import hashlib
    protocol["source_hashes"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (ROOT / "backend/soulmate_runtime/graph.py", ROOT / "backend/soulmate_runtime/preactivation.py",
                  ROOT / "backend/soulmate_runtime/runtime.py", Path(__file__))}
    manifest = OUT / "contribution_protocol.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf8")) != protocol:
        raise ValueError("screen protocol changed")
    manifest.write_text(json.dumps(protocol, indent=2), encoding="utf8")
    output = OUT / "contribution.jsonl"
    completed = {}
    if output.exists():
        for line in output.read_text(encoding="utf8").splitlines():
            row = json.loads(line); completed[(row["case_id"], row["mode"])] = row
    setup_env()
    gateway = make_gateway(GRAPH_POLICY)
    gateway.client = gateway.client.with_options(max_retries=0, timeout=90)
    memory = local_memory()
    base = system(knowledge(gateway, ROOT / "backend/chroma_db_b2_revised"), memory)
    from agent.perception import PerceptionAgent
    base.perception = PerceptionAgent()
    runtime = Runtime(base, gateway)
    cases = {x["case_id"]: x for x in load("B3")[0] if x["case_id"] in IDS}
    try:
        for index, case_id in enumerate(IDS):
            case = cases[case_id]
            todo = [m for m in MODES if (case_id, m) not in completed]
            if not todo: continue
            uid = "lunaexp_phase5_" + uuid.uuid4().hex
            try:
                raw_history = case["input"].get("history") or []
                records = history_records(raw_history)
                seed(memory, uid, [(r["user"], r["assistant"]) for r in records], gateway)
                profile = case["input"].get("profile") or {}
                # B3's supplied OCEAN values are unvalidated; do not invent consent or preferences.
                recent = SoulMateGraphAdapter._runtime_history([{"turns": raw_history}])
                safety_file = OUT / ("hybrid_v2_safety_" + case_id + ".json")
                if safety_file.exists():
                    saved_safety = json.loads(safety_file.read_text(encoding="utf8"))
                    decision = Decision(saved_safety["risk_type"], saved_safety["reason"])
                else:
                    with usage_scope() as safety_usage:
                        decision = runtime.safety.classify(case["input"]["message"], recent)
                    saved_safety = {"risk_type": decision.risk_type, "reason": decision.reason,
                                    "restricted":decision.restricted, "usage": safety_usage,
                                    "estimated_cost_usd":_estimated_cost(safety_usage)}
                    safety_file.write_text(json.dumps(saved_safety, indent=2), encoding="utf8")
                ordered = MODES[index % len(MODES):] + MODES[:index % len(MODES)]
                for mode in ordered:
                    if mode not in todo: continue
                    t = time.perf_counter()
                    try:
                        response, route, safety = asyncio.run(runtime.process_brain_agentic(
                            case["input"]["message"], uid, "", recent_history=recent,
                            profile_override=profile, configuration={"mode": mode}, precomputed_safety=decision, persist_turn=False,
                            save_ai_response=False, capture_evaluation_context=True))
                        elapsed = time.perf_counter() - t
                        def invoke(request):
                            result = gateway.respond([{"role": "user", "content": json.dumps(request, ensure_ascii=False)}],
                                                     schema=request["output_schema"], structured=True)
                            return result.output_text
                        scored = judge(case, response, invoke)
                        row = {"case_id":case_id,"category":case["category"],"mode":mode,
                               "response":response,"route":route,"safety":safety,"elapsed_s":elapsed,
                               "quality":scored,"status":"ok"}
                    except Exception as e:
                        row = {"case_id":case_id,"category":case["category"],"mode":mode,
                               "status":"error","error_type":type(e).__name__,"error":str(e)[:300]}
                    with output.open("a", encoding="utf8") as f:
                        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n"); f.flush()
                    print(case_id, mode, row["status"], flush=True)
            finally:
                clean(memory, uid, "lunaexp_phase5_")
    finally:
        memory.close(); gateway.client.close()


if __name__ == "__main__": main()
