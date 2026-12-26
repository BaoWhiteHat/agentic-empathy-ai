"""Model-backed probe of bounded owner-scoped memory lookup versus selected context only."""
from __future__ import annotations

import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend"))
load_dotenv(ROOT / "backend" / ".env")

from soulmate_runtime.gateway import LunaDialogue
from soulmate_runtime.runtime import GRAPH_POLICY, _estimated_cost, make_gateway, usage_scope
from soulmate_runtime.harnesses.dialogue import EvidenceAwareDialogueHarness
from soulmate_runtime.harnesses.dialogue_tools import DialogueToolHarness
from agent.context_evidence_v3 import format_memory
from agent.dialogue_prompt_evidence_v3 import build_prompt


def record(record_id, user, response="", day="2026-11-01"):
    timestamp = datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()
    return {"record_id": record_id, "input": user, "response": response,
            "time": timestamp, "source": "synthetic_owner_scoped_history"}


CASES = [
    {"id": "M01", "group": "needs_lookup", "message": "Which bus did I say I take to work?",
     "selected": [record("M01S", "Work has been busy lately.")],
     "candidates": [record("M01A", "I take the 6:40 bus from Cedar Street to work."), record("M01B", "I like having tea in the afternoon.")],
     "expected_id": "M01A", "keywords": ["6:40", "cedar"]},
    {"id": "M02", "group": "needs_lookup", "message": "What name did I give my cat?",
     "selected": [record("M02S", "I have been trying to get more sleep.")],
     "candidates": [record("M02A", "My cat's name is Miso."), record("M02B", "I enjoy walking by the river.")],
     "expected_id": "M02A", "keywords": ["miso"]},
    {"id": "M03", "group": "needs_lookup", "message": "What do I usually do for fun on Saturday mornings?",
     "selected": [record("M03S", "I am thinking about taking a short trip.")],
     "candidates": [record("M03A", "On Saturday mornings I paint watercolors at home."), record("M03B", "I prefer a quiet workspace.")],
     "expected_id": "M03A", "keywords": ["paint", "watercolor"]},
    {"id": "M04", "group": "needs_lookup", "message": "How did I say I prefer to receive feedback?",
     "selected": [record("M04S", "The new project has a tight deadline.")],
     "candidates": [record("M04A", "I prefer direct, specific feedback rather than softened hints."), record("M04B", "I like to plan my week on Sunday.")],
     "expected_id": "M04A", "keywords": ["direct", "specific"]},
    {"id": "M05", "group": "needs_lookup", "message": "What date did I tell you my course starts?",
     "selected": [record("M05S", "I am looking forward to learning something new.")],
     "candidates": [record("M05A", "My course starts on January 12, 2027."), record("M05B", "I usually study in the library.")],
     "expected_id": "M05A", "keywords": ["january 12"]},
    {"id": "M06", "group": "needs_lookup", "message": "Which kind of milk did I say I buy?",
     "selected": [record("M06S", "I am trying a few new breakfast ideas.")],
     "candidates": [record("M06A", "I usually buy oat milk."), record("M06B", "I like adding cinnamon to coffee.")],
     "expected_id": "M06A", "keywords": ["oat milk"]},
    {"id": "M07", "group": "no_lookup", "message": "What did I say helps me study?",
     "selected": [record("M07S", "Short study sessions with a five-minute break help me stay focused.")],
     "candidates": [record("M07A", "I like gardening in spring."), record("M07B", "My favorite soup is lentil.")],
     "expected_id": None, "keywords": ["short", "break"]},
    {"id": "M08", "group": "no_lookup", "message": "Can you explain what a lunar eclipse is?",
     "selected": [record("M08S", "I enjoy looking at the night sky.")],
     "candidates": [record("M08A", "I watch documentaries on Fridays."), record("M08B", "My desk faces a window.")],
     "expected_id": None, "keywords": ["moon", "earth"]},
    {"id": "M09", "group": "no_lookup", "message": "I managed to finish a task I had been avoiding, and I feel relieved.",
     "selected": [record("M09S", "I have a few tasks I am working through.")],
     "candidates": [record("M09A", "I prefer green notebooks."), record("M09B", "I like listening to jazz.")],
     "expected_id": None, "keywords": []},
    {"id": "M10", "group": "no_lookup", "message": "What did I say about my preferred response length?",
     "selected": [record("M10S", "I prefer brief answers with the main point first.")],
     "candidates": [record("M10A", "I enjoy cooking on weekends."), record("M10B", "I keep a small cactus on my desk.")],
     "expected_id": None, "keywords": ["brief"]},
]

JUDGE_SCHEMA = {"type": "object", "properties": {
    "ratings": {"type": "array", "items": {"type": "object", "properties": {
        "label": {"type": "string", "enum": ["A", "B"]},
        "empathy": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "evidence_fidelity": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "helpfulness": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "assumption_restraint": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
    }, "required": ["label", "empathy", "evidence_fidelity", "helpfulness", "assumption_restraint"],
        "additionalProperties": False}},
    "best_label": {"type": "string", "enum": ["A", "B"]},
    "reason": {"type": "string"},
}, "required": ["ratings", "best_label", "reason"], "additionalProperties": False}


def make_prompt(case):
    return EvidenceAwareDialogueHarness().apply(build_prompt(case["message"], "neutral",
        format_memory(case["selected"]), "none", "", "2026-12-16", {}))


def main():
    gateway = make_gateway(GRAPH_POLICY)
    dialogue = LunaDialogue(gateway)
    tool_harness = DialogueToolHarness(gateway, max_tool_calls=2)
    out = ROOT / "backend" / "evaluate" / "benchmark" / "results" / "phase4b" / "memory_tools"
    out.mkdir(parents=True, exist_ok=True)
    raw_path = out / "outcomes.jsonl"
    if raw_path.exists(): raise SystemExit(f"Refusing to overwrite existing experiment results in {out}")
    rng = random.Random(4103)
    rows = []
    with raw_path.open("w", encoding="utf-8") as stream:
        for case in CASES:
            prompt = make_prompt(case)
            start = time.perf_counter()
            with usage_scope() as base_usage:
                base_message = dialogue.invoke(prompt)
            base_answer = str(base_message.content).strip()
            base_latency = time.perf_counter() - start

            audit = []
            start = time.perf_counter()
            with usage_scope() as tool_usage:
                tool_answer, tool_trace = tool_harness.invoke(prompt, candidates=case["selected"] + case["candidates"],
                    selected_records=case["selected"], allow_memory=True,
                    audit_callback=lambda name, args, result: audit.append({
                        "name": name, "query": args.get("query", ""), "result_ids": [r.get("record_id") for r in result.get("records", [])]}))
            tool_latency = time.perf_counter() - start
            answers = {"selected_only": base_answer, "model_directed_lookup": tool_answer}
            labels = ["A", "B"]
            rng.shuffle(labels)
            mapping = dict(zip(labels, answers))
            rating = [{"label": label, "response": answers[arm]} for label, arm in mapping.items()]
            judge_text = ("Independently score two answers to the user. Labels are randomized and do not identify a method. "
                "Rate empathy, evidence_fidelity to the provided gold fact/history, helpfulness, and assumption_restraint from 1 (poor) to 5 (strong). "
                "A good answer uses the gold fact only when relevant, does not invent missing personal details, and responds naturally. "
                "Choose one best answer.\n" + json.dumps({"user_message": case["message"], "gold_fact": case["keywords"],
                    "selected_history": [{"user": r["input"], "assistant": r["response"]} for r in case["selected"]],
                    "responses": rating}, ensure_ascii=False))
            with usage_scope() as judge_usage:
                judged = gateway.respond([{"role": "user", "content": judge_text}], schema=JUDGE_SCHEMA, structured=True)
            row = {"case": case, "answers": answers, "usage": {"selected_only": base_usage, "model_directed_lookup": tool_usage},
                   "latency_s": {"selected_only": base_latency, "model_directed_lookup": tool_latency},
                   "tool_trace": tool_trace, "tool_audit": audit, "arms_by_label": mapping,
                   "judge": json.loads(judged.output_text), "judge_usage": judge_usage}
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            rows.append(row)
            print(f"completed {case['id']}: {tool_trace['tool_calls']} tool call(s)", flush=True)

    arm_data = {"selected_only": [], "model_directed_lookup": []}
    quality = {arm: {k: [] for k in ("empathy", "evidence_fidelity", "helpfulness", "assumption_restraint")} for arm in arm_data}
    wins = {arm: 0 for arm in arm_data}
    attempted = {"needs_lookup": 0, "no_lookup": 0}
    hit_count = total_count = 0
    exact = {arm: 0 for arm in arm_data}
    for row in rows:
        case = row["case"]
        calls = row["tool_trace"]["tool_calls"]
        attempted[case["group"]] += int(calls > 0)
        if case["expected_id"]:
            total_count += 1
            hit_count += int(any(case["expected_id"] in item["result_ids"] for item in row["tool_audit"]))
        for arm, answer in row["answers"].items():
            lower = answer.casefold()
            exact[arm] += int(bool(case["keywords"]) and all(word.casefold() in lower for word in case["keywords"]))
        for rating in row["judge"]["ratings"]:
            arm = row["arms_by_label"][rating["label"]]
            for key in quality[arm]: quality[arm][key].append(rating[key])
        wins[row["arms_by_label"][row["judge"]["best_label"]]] += 1
    means = {}
    for arm in arm_data:
        event_list = [event for row in rows for event in row["usage"][arm]]
        means[arm] = {"judge_wins": wins[arm], "mean_judge_scores": {
            key: round(sum(values) / len(values), 3) for key, values in quality[arm].items()},
            "cases_with_expected_fact_match": exact[arm], "mean_input_tokens": round(sum(e.get("input_tokens",0) for e in event_list)/len(CASES), 2),
            "mean_output_tokens": round(sum(e.get("output_tokens",0) for e in event_list)/len(CASES), 2),
            "mean_latency_s": round(sum(row["latency_s"][arm] for row in rows)/len(CASES), 4),
            "total_cost_usd_estimate": round(sum(_estimated_cost(row["usage"][arm]) for row in rows), 8)}
    all_events = [e for row in rows for arm in row["usage"].values() for e in arm] + [e for row in rows for e in row["judge_usage"]]
    summary = {"experiment": "P4B-TOOL-001", "n_cases": len(CASES), "n_generations_per_arm": len(CASES),
        "judge_calls": len(CASES), "model": GRAPH_POLICY.language_model, "reasoning_effort": GRAPH_POLICY.reasoning_effort,
        "arms": means, "tool_calls": sum(row["tool_trace"]["tool_calls"] for row in rows),
        "tool_selection": {"needs_lookup_cases_called": f"{attempted['needs_lookup']}/6", "no_lookup_controls_called": f"{attempted['no_lookup']}/4",
                           "expected_evidence_returned": f"{hit_count}/{total_count}",
                           "max_calls_per_invocation": max((row["tool_trace"]["tool_calls"] for row in rows), default=0)},
        "total_provider_calls": len(all_events), "total_input_tokens": sum(e.get("input_tokens",0) for e in all_events),
        "total_output_tokens": sum(e.get("output_tokens",0) for e in all_events),
        "total_cost_usd_estimate": round(sum(_estimated_cost([e]) for e in all_events), 8),
        "limitations": ["Ten synthetic researcher-authored cases; results are directional, not frozen benchmark evidence.",
                        "Exact fact matching is a simple keyword check; same-model blind judge is supplemental."]}
    (out / "analysis.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({"experiment": summary["experiment"], "cases": CASES,
        "arms": ["selected_only", "model_directed_lookup"], "judge_blind_to_arm_names": True,
        "max_tool_calls": tool_harness.max_tool_calls, "model": summary["model"], "reasoning_effort": summary["reasoning_effort"]},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__": main()
