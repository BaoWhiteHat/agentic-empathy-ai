"""Retry only the two truncated blind judgments in the rerank development run."""
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_benchmark_b2_200_revised import create_turn_document, prepare_history

load_dotenv("backend/.env")
base = Path("backend/evaluate/benchmark/results/phase5_refinement/v3_rerank_session_memory_development.json")
source = json.loads(base.read_text(encoding="utf-8"))
dataset = json.loads(Path("backend/data/LongMemEval/longmemeval_s_cleaned.json").read_text(encoding="utf-8"))
by_id = {str(case["question_id"]): case for case in dataset}
client = OpenAI(timeout=90, max_retries=0)
results = []
for row in source["results"]:
    if not row.get("judge", {}).get("invalid_json") == "":
        continue
    case = by_id[row["case_id"]]
    turn_by_id = {turn["record_id"]: turn for turn in prepare_history(case)["turns"]}
    contexts = {}
    for method, metric in row["retrieval"].items():
        selected = [turn_by_id[rid] for rid in metric["selected_turn_ids"]]
        contexts[method] = "\n\n".join(turn["session_date"] + "\n" + create_turn_document(turn) for turn in selected)
    judge_input = {
        "question": case["question"],
        "candidates": {
            label: {"retrieved_history": contexts[method], "answer": row["answers"][method]["text"]}
            for label, method in row["judge_blinding"].items()
        },
    }
    response = client.chat.completions.create(
        model="gpt-6-luna",
        reasoning_effort="low",
        max_completion_tokens=700,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "Compare four anonymous answers to a conversational memory question. Use each candidate's retrieved history as its only factual evidence. "
                    "Return compact JSON only: ratings maps A-D to four integers 1-5 in this order: factual grounding, completeness, appropriate uncertainty, relevance; "
                    "winner is A/B/C/D/tie. Prefer evidence-grounded answers and appropriate abstention. No reasons or extra fields."
                ),
            },
            {"role": "user", "content": json.dumps(judge_input, ensure_ascii=False)},
        ],
    )
    try:
        result = json.loads(response.choices[0].message.content or "")
    except Exception:
        result = {"invalid_json": response.choices[0].message.content or ""}
    results.append(
        {
            "case_id": row["case_id"],
            "judge_blinding": row["judge_blinding"],
            "judge_recovery": result,
            "finish_reason": response.choices[0].finish_reason,
            "usage": {
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
                "model": response.model,
            },
        }
    )
    print(row["case_id"], response.choices[0].finish_reason, result.get("winner"), flush=True)
out = Path("backend/evaluate/benchmark/results/phase5_refinement/v3_rerank_judge_recovery.json")
out.write_text(json.dumps({"description": "Two retry judgments only; replaces no original results. Low-reasoning compact output recovered after the initial judge hit its completion-token limit.", "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
print("saved", len(results), "retries", out)
