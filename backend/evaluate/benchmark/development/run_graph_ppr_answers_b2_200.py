"""Matched generation follow-up for the frozen graph-PPR memory candidate."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend/evaluate/benchmark/development"))
import dev_v3_memory_control_comparison as controls  # noqa: E402

PHASE5 = ROOT / "backend/evaluate/benchmark/results/phase5_refinement"
BASE = PHASE5 / "v3_memory_controls_b2_200_full_development.json"
GRAPH = PHASE5 / "v3_memory_graph_ppr_candidate_selection_b2_200.json"
OUT = PHASE5 / "v3_memory_graph_ppr_answers_b2_200_development.json"
JUDGE_MODEL = controls.JUDGE
METHODS = ["graph_ppr", "bm25", "current_hybrid_v3_exact", "hybrid_llm_listwise"]


def save(data: dict) -> None:
    temp = OUT.with_suffix(OUT.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8")
    temp.replace(OUT)


def main() -> None:
    base = json.loads(BASE.read_text(encoding="utf8"))
    graph = json.loads(GRAPH.read_text(encoding="utf8"))
    base_rows = {row["case_id"]: row for row in base["results"]}
    graph_rows = {row["case_id"]: row for row in graph["results"]}
    if len(base_rows) != 200 or set(base_rows) != set(graph_rows):
        raise ValueError("The response follow-up requires the complete paired 200-case journals")
    if base["protocol"]["development_manifest_sha256"] != graph["protocol"]["development_manifest_sha256"]:
        raise ValueError("Base and graph results are from different development manifests")
    if OUT.exists():
        result = json.loads(OUT.read_text(encoding="utf8"))
        if result["protocol"]["development_manifest_sha256"] != base["protocol"]["development_manifest_sha256"]:
            raise ValueError("Existing checkpoint belongs to a different manifest")
    else:
        result = {
            "description": "Matched graph PPR generation follow-up on the same B2 development cases; base answers are reused without modification.",
            "protocol": {
                "development_manifest_sha256": base["protocol"]["development_manifest_sha256"],
                "n_cases": 200,
                "final_holdout_accessed": False,
                "generator": base["protocol"]["generator"],
                "ranker_and_blind_judge": JUDGE_MODEL,
                "generation_prompt": "Same SoulMate factual-memory prompt, generator, decoding, scorer, and 1,500 o200k token selected-context cap as the matched B2 arms.",
                "judge": "Blind four-arm pairwise-list comparison of Graph PPR, BM25, current Hybrid, and GPT-6 listwise; same GPT-6 family overlap with the listwise arm is a limitation.",
                "retrieval": graph["protocol"],
            },
            "results": [],
        }
    completed = {row["case_id"]: row for row in result["results"]}
    if len(completed) != len(result["results"]):
        raise ValueError("Duplicate case IDs in graph generation checkpoint")

    for case_id in base_rows:
        base_row, graph_row = base_rows[case_id], graph_rows[case_id]
        case = controls.BY_ID.get(str(case_id))
        if case is None:
            raise ValueError(f"Case outside frozen development manifest: {case_id}")
        history = controls.prepare_history(case)
        turn_by_id = {str(turn["record_id"]): turn for turn in history["turns"]}
        contexts = {"graph_ppr": graph_row["context"]}
        for method in METHODS[1:]:
            ids = base_row["retrieval"][method].get("selected_turn_ids", [])
            contexts[method] = controls.render_context(ids, turn_by_id)
        if case_id not in completed:
            answer = controls.run_generation(base_row["question"], contexts["graph_ppr"])
            exact = bool(controls.score_answer(answer["text"], case["answer"])[3] == 1)
            method_row = {
                "case_id": case_id,
                "question_type": base_row.get("question_type"),
                "answer": answer,
                "exact_answer_correctness": exact,
                "retrieval": graph_row["retrieval"]["graph_ppr"],
                "selected_context": graph_row["context"],
                "judge": None,
                "errors": [],
            }
            result["results"].append(method_row)
            completed[case_id] = method_row
            save(result)
        method_row = completed[case_id]
        if method_row.get("judge") is not None:
            continue
        base_answers = {method: base_row["answers"][method]["text"] for method in METHODS[1:]}
        answers = {"graph_ppr": method_row["answer"]["text"], **base_answers}
        order = list(METHODS)
        random.Random(str(case_id) + "|graph-ppr-blind-judge-v1").shuffle(order)
        labels = {chr(65 + i): method for i, method in enumerate(order)}
        reverse = {method: label for label, method in labels.items()}
        payload = {"question": base_row["question"], "candidates": {
            label: {"retrieved_history": contexts[method], "answer": answers[method]}
            for label, method in labels.items()
        }}
        judged = controls.CLIENT.chat.completions.create(
            model=JUDGE_MODEL,
            reasoning_effort="low",
            max_completion_tokens=1200,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": (
                    "Blindly compare four candidate answers to a conversational-memory question. Use each candidate's retrieved history as its only evidence. "
                    "Score factual grounding, completeness, appropriate uncertainty, relevance, and natural/supportive tone from 1-5. "
                    "Prefer correct, concise, evidence-grounded answers; penalize unsupported claims. Return compact JSON only with ratings mapping A-D to five integers "
                    "and winner as A-D or 'tie'. Do not infer the retrieval method."
                )},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        )
        try:
            judgment = json.loads(judged.choices[0].message.content or "")
        except (TypeError, json.JSONDecodeError):
            judgment = {"invalid_json": judged.choices[0].message.content or ""}
        method_row["judge"] = {
            "blinding": labels,
            "method_to_label": reverse,
            "judgment": judgment,
            "usage": {"model": judged.model, "input_tokens": judged.usage.prompt_tokens,
                      "output_tokens": judged.usage.completion_tokens,
                      "latency_s": judged.response_metadata.get("latency_s") if getattr(judged, "response_metadata", None) else None},
        }
        save(result)
        print(case_id, method_row["exact_answer_correctness"], judgment.get("winner"), flush=True)
    if len(result["results"]) != 200:
        raise ValueError(f"Incomplete graph answer set: {len(result['results'])}/200")
    print(f"saved {len(result['results'])} graph PPR matched answer cases to {OUT}")


if __name__ == "__main__":
    main()
