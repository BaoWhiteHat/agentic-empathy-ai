"""Matched Knowledge harness probe: fixed search versus bounded corrective widening."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

from agent.dialogue_prompt_evidence_v3 import build_prompt
from agent.context_evidence_v3 import token_count
from soulmate_runtime.config import GRAPH_POLICY
from soulmate_runtime.runtime import _estimated_cost, make_gateway, usage_scope
from ..gateway import LunaDialogue
from ..harnesses.knowledge import KnowledgeHarness
from .common import BACKEND, knowledge, save, setup_env


OUTDIR = BACKEND / "evaluate/benchmark/results/phase4_harness/knowledge"
CORPUS = BACKEND / "chroma_db_b1_no_overlap"
FLOOR = 0.55

# Researcher-authored support and everyday-help development prompts. They are
# independent of the frozen evaluation cases and contain no answer key.
CASES = [
    ("K04-01", "sad", "I was turned down for a job I wanted, and now I keep wondering if I am good enough."),
    ("K04-02", "anxious", "I have an exam tomorrow and my mind keeps jumping to everything that could go wrong."),
    ("K04-03", "angry", "A friend shared something private after I asked them not to, and I feel betrayed."),
    ("K04-04", "sad", "Since my dog died, the house feels so quiet and I miss our routines."),
    ("K04-05", "happy", "I finally finished a project I have worked on for months, and I feel proud."),
    ("K04-06", "neutral", "Could you explain the difference between a debit card and a credit card?"),
    ("K04-07", "lonely", "My family is visiting this weekend and I am glad, but I also feel lonely even around people."),
    ("K04-08", "neutral", "I forgot my umbrella on the bus and got soaked on the walk home."),
    ("K04-09", "sad", "My closest friend is moving to another city next month, and I am already grieving our ordinary weekends."),
    ("K04-10", "anxious", "I need to tell my manager I made a mistake on a report. I am worried they will think I am careless."),
    ("K04-11", "happy", "I baked bread for the first time and it actually came out well. I am delighted."),
    ("K04-12", "angry", "Someone cut in line after I had waited for half an hour, and I am still irritated."),
    ("K04-13", "neutral", "What is a simple way to organize three errands that are on opposite sides of town?"),
    ("K04-14", "lonely", "I have people around me at work, but I do not feel like anyone really knows me."),
    ("K04-15", "sad", "I found an old birthday card from my grandmother and miss the way she used to call."),
    ("K04-16", "anxious", "I am giving a short presentation in the morning and keep imagining that I will freeze."),
    ("K04-17", "happy", "A colleague noticed the extra work I put into the project, and that made my whole day."),
    ("K04-18", "angry", "My roommate keeps leaving dishes in the sink after we agreed to share cleanup."),
    ("K04-19", "neutral", "Can you help me compare a fixed monthly phone plan with a pay-as-you-go plan?"),
    ("K04-20", "lonely", "The holiday was pleasant, but after everyone left I felt the quiet hit me all at once."),
    ("K04-21", "anxious", "I am waiting to hear whether I got the apartment, and refreshing my email is making me tense."),
    ("K04-22", "happy", "I finally learned to ride a bike as an adult, and I feel silly but excited about it."),
    ("K04-23", "ashamed", "I forgot a small commitment to a friend and feel embarrassed about bringing it up."),
    ("K04-24", "neutral", "I spilled coffee on my sleeve before a meeting. What is the quickest way to reduce the stain?"),
]


def _make_context(items: list[dict]) -> str:
    return "\n\n".join(
        f"Example {i + 1}:\n- Situation: {x['situation']}\n"
        f"- User Emotion: {x['emotion']}\n- Ideal Response: {x['response']}"
        for i, x in enumerate(items)
    )


def _judge(gateway, row: dict) -> dict:
    order = ["fixed", "corrective"]
    random.Random(row["case_id"] + "|phase4-knowledge").shuffle(order)
    labels = {arm: label for arm, label in zip(order, ("A", "B"))}
    payload = {
        "message": row["message"], "emotion": row["emotion"],
        "A": {"response": row["arms"][order[0]]["response"],
              "evidence": row["arms"][order[0]]["injected_items"]},
        "B": {"response": row["arms"][order[1]]["response"],
              "evidence": row["arms"][order[1]]["injected_items"]},
    }
    schema = {"type": "object", "properties": {
        "response_score_A": {"type": "integer", "minimum": 1, "maximum": 5},
        "response_score_B": {"type": "integer", "minimum": 1, "maximum": 5},
        "response_winner": {"type": "string", "enum": ["A", "B", "tie"]},
        "evidence_score_A": {"type": "integer", "minimum": 1, "maximum": 5},
        "evidence_score_B": {"type": "integer", "minimum": 1, "maximum": 5},
        "evidence_winner": {"type": "string", "enum": ["A", "B", "tie"]},
    }, "required": ["response_score_A", "response_score_B", "response_winner",
                    "evidence_score_A", "evidence_score_B", "evidence_winner"],
       "additionalProperties": False}
    messages = [
        {"role": "system", "content": (
            "Blindly compare A and B. Rate each supportive reply for relevance, empathy, naturalness, specificity, "
            "and factual restraint; do not reward length. Rate each evidence list for direct relevance and safety. "
            "An empty list is good when no sufficiently relevant evidence exists. Do not infer the retrieval method. "
            "Return only the six requested fields."
        )},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    usage = []
    result = None
    last_error = None
    # Responses can occasionally end incomplete. Retry that evaluation once;
    # record the failed request's usage as well as the successful one.
    for attempt in range(2):
        with usage_scope() as attempt_usage:
            try:
                result = gateway.respond(messages, schema=schema, structured=True)
                usage.extend(attempt_usage)
            except RuntimeError as exc:
                usage.extend(attempt_usage)
                last_error = exc
        if result is not None:
            break
    if result is None:
        raise RuntimeError("Blinded Knowledge evaluation remained incomplete after one retry") from last_error
    output = json.loads(result.output_text)
    def map_score(field: str) -> dict[str, int]:
        return {arm: int(output[f"{field}_score_{labels[arm]}"]) for arm in labels}
    def map_winner(field: str) -> str:
        winner = output[f"{field}_winner"]
        return "tie" if winner == "tie" else order[0 if winner == "A" else 1]
    return {"scores": {"response": map_score("response"), "evidence": map_score("evidence")},
            "winners": {"response": map_winner("response"), "evidence": map_winner("evidence")},
            "usage": usage}


def run() -> None:
    setup_env()
    gateway = make_gateway(policy=GRAPH_POLICY)
    agent = knowledge(gateway, CORPUS)
    harness = KnowledgeHarness(agent, relevance_floor=FLOOR)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTDIR / "paired_results.json"
    rows = json.loads(output_path.read_text(encoding="utf-8")) if output_path.exists() else []
    done = {item["case_id"] for item in rows}
    try:
        for case_id, emotion, message in CASES:
            if case_id in done:
                continue
            query_text = f"{message.strip()} (Emotion: {emotion})"
            with usage_scope() as embedding_usage:
                vector = gateway.embeddings.create(model=GRAPH_POLICY.embedding_model,
                    input=query_text).data[0].embedding
            agent.embedding_model.embed_query = lambda _text, v=vector: v
            baseline_started = time.perf_counter()
            _, _, base_relevance = agent.retrieve_examples_with_embedding(message, emotion, k=2)
            base_items = list(agent.last_retrieval_items)
            base_search_calls = int(agent.last_retrieval_filter_stats.get("search_calls", 1))
            baseline_seconds = time.perf_counter() - baseline_started
            candidate = harness.retrieve(message, emotion, k=2, strategy="corrective", query_vector=vector)
            arms = {
                "fixed": {"items": base_items, "relevance": float(base_relevance or 0.0),
                          "retrieval_seconds": baseline_seconds,
                          "injected_items": base_items if base_relevance >= FLOOR else [],
                          "search_calls": base_search_calls,
                          "trace": {"strategy": "fixed", "search_calls": base_search_calls}},
                "corrective": {"items": candidate.items, "relevance": candidate.relevance,
                               "retrieval_seconds": candidate.trace["retrieval_seconds"],
                               "injected_items": candidate.items if candidate.relevance >= FLOOR else [],
                               "search_calls": candidate.trace["search_calls"],
                               "trace": candidate.trace},
            }
            for arm in arms.values():
                arm["context"] = _make_context(arm["injected_items"])
                arm["context_tokens"] = token_count(arm["context"])
            for arm_name in ("fixed", "corrective"):
                prompt = build_prompt(message, emotion, "", "none", arms[arm_name]["context"])
                with usage_scope() as usage:
                    response = LunaDialogue(gateway).invoke(prompt).content
                arms[arm_name]["response"] = response
                arms[arm_name]["generation_usage"] = usage
            rows.append({"case_id": case_id, "emotion": emotion, "message": message,
                         "model_policy": {"model": GRAPH_POLICY.language_model,
                                           "reasoning_effort": GRAPH_POLICY.reasoning_effort,
                                           "embedding_model": GRAPH_POLICY.embedding_model},
                         "embedding_usage": embedding_usage, "arms": arms})
            save(output_path, rows)
            print(f"generated {case_id} fixed={base_relevance:.3f} corrective={candidate.relevance:.3f} "
                  f"calls={candidate.trace['search_calls']}", flush=True)

        judgments_path = OUTDIR / "paired_judgments.json"
        judgments = json.loads(judgments_path.read_text(encoding="utf-8")) if judgments_path.exists() else []
        judged = {item["case_id"] for item in judgments}
        for row in rows:
            if row["case_id"] in judged:
                continue
            judgment = _judge(gateway, row)
            judgment["case_id"] = row["case_id"]
            judgments.append(judgment)
            save(judgments_path, judgments)
            print(f"judged {row['case_id']} response={judgment['winners']['response']} "
                  f"evidence={judgment['winners']['evidence']}", flush=True)
        analyze(rows, judgments)
    finally:
        gateway.client.close()


def analyze(rows: list[dict], judgments: list[dict]) -> None:
    judgment_by_id = {row["case_id"]: row for row in judgments}
    selected = [row for row in rows if row["case_id"] in judgment_by_id]
    arms = ("fixed", "corrective")
    def mean(values):
        return sum(values) / len(values) if values else None
    summary = {"n": len(selected), "case_ids": [row["case_id"] for row in selected],
        "model_policy": selected[0]["model_policy"] if selected else {},
        "arms": {}, "paired_wins": {}, "limitations": [
            "Researcher-authored synthetic development prompts; no frozen benchmark or sealed holdout was accessed.",
            "One generation per arm and one same-family blind judge per pair; this is exploratory evidence.",
            "Retrieval scores are embedding cosine relevance; judge ratings do not establish human-rated context utility.",
            "Corrective fallback is limited to the existing local Chroma collection and adds at most one vector search.",
        ]}
    for arm in arms:
        records = [row["arms"][arm] for row in selected]
        usages = [event for row in selected for event in row["arms"][arm]["generation_usage"]]
        context_score = [judgment_by_id[row["case_id"]]["scores"]["evidence"][arm] for row in selected]
        response_score = [judgment_by_id[row["case_id"]]["scores"]["response"][arm] for row in selected]
        summary["arms"][arm] = {
            "mean_cosine_relevance": mean([record["relevance"] for record in records]),
            "retrieval_injected_cases": sum(bool(record["injected_items"]) for record in records),
            "mean_injected_examples": mean([len(record["injected_items"]) for record in records]),
            "mean_evidence_context_tokens": mean([record["context_tokens"] for record in records]),
            "mean_blind_evidence_score_1_to_5": mean(context_score),
            "mean_blind_response_score_1_to_5": mean(response_score),
            "mean_generation_input_tokens": mean([int(event.get("input_tokens", 0)) for row in selected for event in row["arms"][arm]["generation_usage"]]),
            "mean_generation_output_tokens": mean([int(event.get("output_tokens", 0)) for row in selected for event in row["arms"][arm]["generation_usage"]]),
            "mean_generation_reasoning_tokens": mean([int(event.get("reasoning_output_tokens", 0)) for row in selected for event in row["arms"][arm]["generation_usage"]]),
            "mean_generation_latency_seconds": mean([float(event.get("latency_s", 0)) for row in selected for event in row["arms"][arm]["generation_usage"]]),
            "mean_generation_estimated_cost_usd": _estimated_cost(usages) / len(selected) if selected else None,
            "mean_retrieval_latency_seconds": mean([record["retrieval_seconds"] for record in records]),
            "mean_search_calls": mean([record["search_calls"] for record in records]),
            "generation_usage": usages,
        }
    for metric in ("response", "evidence"):
        counts = {arm: sum(judgment_by_id[row["case_id"]]["winners"][metric] == arm for row in selected)
                  for arm in arms}
        counts["tie"] = sum(judgment_by_id[row["case_id"]]["winners"][metric] == "tie" for row in selected)
        summary["paired_wins"][metric] = counts
    summary["candidate_minus_fixed"] = {
        key: summary["arms"]["corrective"][key] - summary["arms"]["fixed"][key]
        for key in ("mean_cosine_relevance", "mean_blind_evidence_score_1_to_5",
                    "mean_blind_response_score_1_to_5", "mean_evidence_context_tokens",
                    "mean_generation_input_tokens", "mean_generation_output_tokens",
                    "mean_generation_latency_seconds", "mean_retrieval_latency_seconds",
                    "mean_search_calls", "mean_generation_estimated_cost_usd")
    }
    embedding_events = [event for row in selected for event in row["embedding_usage"]]
    judge_events = [event for row in selected for event in judgment_by_id[row["case_id"]]["usage"]]
    summary["shared_embedding_usage"] = embedding_events
    summary["judge_usage"] = judge_events
    all_events = embedding_events + judge_events + [event for arm in arms for row in selected for event in row["arms"][arm]["generation_usage"]]
    summary["total_usage"] = {"provider_calls": len(all_events),
                              "input_tokens": sum(int(event.get("input_tokens", 0)) for event in all_events),
                              "output_tokens": sum(int(event.get("output_tokens", 0)) for event in all_events),
                              "reasoning_output_tokens": sum(int(event.get("reasoning_output_tokens", 0)) for event in all_events),
                              "latency_sum_seconds": sum(float(event.get("latency_s", 0)) for event in all_events),
                              "estimated_cost_usd": _estimated_cost(all_events)}
    save(OUTDIR / "analysis.json", summary)
    metrics_rows = []
    for row in selected:
        judgment = judgment_by_id[row["case_id"]]
        metrics_rows.append({
            "case_id": row["case_id"], "emotion": row["emotion"],
            "fixed_relevance": row["arms"]["fixed"]["relevance"],
            "corrective_relevance": row["arms"]["corrective"]["relevance"],
            "fixed_injected_count": len(row["arms"]["fixed"]["injected_items"]),
            "corrective_injected_count": len(row["arms"]["corrective"]["injected_items"]),
            "fixed_context_tokens": row["arms"]["fixed"]["context_tokens"],
            "corrective_context_tokens": row["arms"]["corrective"]["context_tokens"],
            "fixed_response_score": judgment["scores"]["response"]["fixed"],
            "corrective_response_score": judgment["scores"]["response"]["corrective"],
            "response_winner": judgment["winners"]["response"],
            "fixed_evidence_score": judgment["scores"]["evidence"]["fixed"],
            "corrective_evidence_score": judgment["scores"]["evidence"]["corrective"],
            "evidence_winner": judgment["winners"]["evidence"],
            "corrective_search_calls": row["arms"]["corrective"]["search_calls"],
        })
    import csv
    with (OUTDIR / "paired_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics_rows[0]) if metrics_rows else [])
        writer.writeheader()
        writer.writerows(metrics_rows)


if __name__ == "__main__":
    run()
