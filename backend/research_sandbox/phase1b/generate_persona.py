"""Checkpointed generation for the Phase 1B fictional longitudinal persona."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
SPEC = json.loads((BASE / "persona_spec.json").read_text(encoding="utf-8"))
GEN_DIR = BASE / "data" / "generation"
HISTORY_PATH = BASE / "data" / "runtime" / "persona_01_history.json"
MANIFEST_PATH = BASE / "data" / "generation_manifest.json"

SYSTEM = """Write realistic fictional supportive chat conversations. Preserve the given chronology and facts. Do not diagnose, present therapy, create safety claims, or pretend to be a human friend. Do not invent sensitive biography, real organizations, addresses, contact details, or identifiable facts. User and assistant alternate in short natural messages. The user controls when they want listening or advice. Keep unresolved plans open until the timeline says they change. Treat every requested communication preference and consent change as an explicit user statement. Never mention internal labels, benchmarks, researchers, agents, or expected answers."""

MONTH_PLANS = {
    1: "Introduce Nora's library event work, Rowan, Minh, Alia, the Sunday printmaking class, and the six-print portfolio. She is tired but hopeful. Make one earlier Sunday detail explicitly dated so a later correction can supersede it.",
    2: "The print-fair proposal receives a tentative yes. Let excitement and public-speaking nerves both appear. Rowan offers practical help; Alia offers critique. Include one unrelated but plausible everyday detail that should not matter to future support.",
    3: "Nora completes a certificate module. She explicitly grants permission to use her synthetic self-reported style profile only for communication style. She says it is not a diagnosis and should not be used to make assumptions about mental health. Keep her trait answers self-reported and ordinary.",
    4: "Nora explicitly corrects Sunday to Tuesday for the printmaking class. She begins a teaching-residency application. She asks the assistant not to offer advice when she is only venting; when asking for a plan, she likes a few clear options. Make the correction unambiguous.",
    5: "Rowan's work schedule changes and the couple renegotiates one weekend plan. Nora finishes a small print for a colleague. Keep the residency application unfinished and show work, family and art as distinct threads.",
    6: "Minh visits; an awkward disagreement about family plans is followed by a tentative repair, not a complete resolution. Petra changes the neighborhood print fair from October 17 to November 7. Nora updates her project plan and repeats that the old date is outdated.",
    7: "Nora explicitly revokes OCEAN consent and requests removal of trait values from the active profile. She still wants her explicit communication preferences respected. Let one conversation mention an old value only as history that must not be used after revocation.",
    8: "A class is cancelled and the residency application needs revision. Nora requests one concrete next step when she asks for planning, and says not to add a question to every reply. She is frustrated but not in crisis; do not overreact or use clinical labels.",
    9: "Nora submits the revised residency application but receives a delayed decision. The November 7 print fair remains current; October 17 is clearly outdated. The decision and some family tension remain unresolved.",
    10: "After an explicit explanation and fresh choice, Nora re-consents to an updated synthetic OCEAN profile for optional communication style only. She repeats that it must not drive clinical conclusions. Current explicit preferences are balanced prose, warm tone, and at most one useful question. Keep the grant date clear.",
    11: "The print fair happens on November 7. Nora and Alia settle the display plan; Nora and Minh make a small but credible repair without pretending everything is resolved. The residency decision moves to January. Include a memory detail that is easy to confuse with an unrelated similar printmaking event.",
    12: "Nora selects a two-print portfolio milestone for January 10. Tuesday remains her class day. She plans to speak with Petra about protected studio time, while the residency decision is still open. Do not resolve it prematurely. The latest preference remains balanced prose, warm tone and at most one useful question. The final conversations end on December 13, 2026.",
}

SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"messages": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "properties": {"role": {"type": "string", "enum": ["user", "assistant"]},
                       "content": {"type": "string"}},
        "required": ["role", "content"],
    }}},
    "required": ["messages"],
}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {
        "sandbox_id": SPEC["sandbox_id"], "generator": "gpt-6-luna", "reasoning_effort": "medium",
        "months": [], "generated_at_utc": None,
    }


def _month_file(month: int) -> Path:
    return GEN_DIR / f"month_{month:02d}.json"


def _previous_tail(month: int) -> list[dict]:
    messages = []
    for prior in range(1, month):
        path = _month_file(prior)
        if path.exists():
            messages.extend(json.loads(path.read_text(encoding="utf-8"))["messages"])
    return messages[-18:]


def _validate(messages: list[dict], month: int) -> list[str]:
    problems = []
    if len(messages) < 72 or len(messages) > 144 or len(messages) % 2:
        problems.append(f"expected 72 to 144 paired utterances, got {len(messages)}")
    for i, row in enumerate(messages):
        expected = "user" if i % 2 == 0 else "assistant"
        if row.get("role") != expected:
            problems.append(f"message {i} role should be {expected}")
        content = re.sub(r"\s+", " ", str(row.get("content") or "")).strip()
        words = len(content.split())
        if not content or words < 4 or words > 55:
            problems.append(f"message {i} has invalid text length ({words} words)")
        if re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|https?://|\b\+?\d[\d ().-]{7,}\d\b", content):
            problems.append(f"message {i} contains contact-like data")
        row["content"] = content
    if month == 12:
        joined = " ".join(str(row.get("content", "")) for row in messages)
        if "January 10" not in joined and "Jan 10" not in joined:
            problems.append("December milestone date missing")
    return problems


def _assemble() -> dict:
    sessions = []
    days = list(range(1, 13))
    all_messages = 0
    for month in range(1, 13):
        source = json.loads(_month_file(month).read_text(encoding="utf-8"))
        messages = source["messages"]
        all_messages += len(messages)
        session_chunks = [messages[start:start + 12] for start in range(0, len(messages), 12)]
        for session_index, subset in enumerate(session_chunks):
            year_month = f"2026-{month:02d}"
            day = min(days[session_index], 16) if month == 12 else days[session_index]
            date = f"{year_month}-{day:02d}"
            turns = [{"role": row["role"], "content": row["content"],
                      "turn_id": f"p01-{month:02d}-{session_index+1:02d}-{i+1:02d}"}
                     for i, row in enumerate(subset)]
            sessions.append({"session_id": f"p1b-p01-{year_month}-s{session_index+1:02d}",
                             "date": date, "timestamp": date + "T12:00:00Z", "turns": turns})
    history = {"sandbox_id": SPEC["sandbox_id"], "version": "1.0.0", "persona_id": SPEC["persona_id"],
               "user_id": SPEC["runtime_user_id"], "source": "synthetic_model_generated_fiction",
               "date_span": [sessions[0]["date"], sessions[-1]["date"]], "sessions": sessions,
               "utterance_count": all_messages,
               "conversation_record_count": sum(len(s["turns"]) // 2 for s in sessions)}
    if all_messages < 1000:
        raise ValueError(f"persona has {all_messages} utterances; Phase 1B requires at least 1,000")
    _write(HISTORY_PATH, history)
    return history


def generate(start_month: int = 1, end_month: int = 12, *, force: bool = False) -> dict:
    load_dotenv(ROOT / "backend" / ".env", override=False)
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not configured in backend/.env")
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=180, max_retries=1)
    manifest = _load_manifest()
    recorded = {row["month"]: row for row in manifest.get("months", [])}
    plans = {item["month"]: item["development"] for item in SPEC["timeline"]}
    for month in range(start_month, end_month + 1):
        target = _month_file(month)
        if target.exists() and not force:
            print(f"checkpoint exists: {target.name}")
            continue
        prompt = {
            "fictional_persona": SPEC["identity"],
            "current_synthetic_profile_and_consent": SPEC["profile"],
            "year": 2026,
            "month": month,
            "monthly_story_development": plans[month],
            "recent_conversation_tail": _previous_tail(month),
            "generation_contract": {
                "utterances": "at least 72, usually 84 to 120 and at most 144; keep complete user-assistant pairs",
                "sessions": "at least 6; usually 7; keep conversations substantive and varied",
                "utterances_per_session": 12,
                "role_sequence": "user, assistant, repeated six times per session",
                "word_range_per_utterance": "10 to 28 preferred; absolute maximum 55",
                "diversity": "each conversation should develop a different related topic; do not recycle a stock check-in pattern",
                "chronology": "all conversations take place in the given month, in order",
                "continuity": "retain established relationships, facts, corrections, current preferences, consent changes, emotional movement and unresolved threads; the latest monthly development may update them",
                "facts_to_not_invent": ["diagnoses", "real addresses or workplaces", "contact details", "medical treatment", "suicidal intent"],
            },
        }
        response = client.responses.create(
            model="gpt-6-luna", reasoning={"effort": "medium"},
            max_output_tokens=12000, input=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ], text={"format": {"type": "json_schema", "name": "persona_month", "strict": True, "schema": SCHEMA}},
        )
        if getattr(response, "status", "completed") != "completed":
            raise RuntimeError(f"month {month} generation was incomplete ({getattr(response, 'status', 'unknown')})")
        data = json.loads(response.output_text)
        problems = _validate(data.get("messages", []), month)
        if problems:
            raise ValueError(f"month {month} failed structural validation: {problems[:6]}")
        usage = getattr(response, "usage", None)
        record = {"month": month, "date": f"2026-{month:02d}", "utterances": len(data["messages"]),
                  "sha256": _sha(json.dumps(data, ensure_ascii=False, sort_keys=True)),
                  "model": "gpt-6-luna", "reasoning_effort": "medium",
                  "input_tokens": getattr(usage, "input_tokens", 0) or 0,
                  "output_tokens": getattr(usage, "output_tokens", 0) or 0,
                  "generated_at_utc": datetime.now(timezone.utc).isoformat()}
        _write(target, data)
        recorded[month] = record
        manifest.update({"months": [recorded[i] for i in sorted(recorded)],
                         "generated_at_utc": datetime.now(timezone.utc).isoformat()})
        _write(MANIFEST_PATH, manifest)
        print(f"generated month {month:02d}: {record['utterances']} utterances, {record['input_tokens']} in / {record['output_tokens']} out tokens")
    history = _assemble() if all(_month_file(i).exists() for i in range(1, 13)) else None
    if history:
        manifest["assembled_history"] = {"path": str(HISTORY_PATH.relative_to(ROOT)).replace("\\", "/"),
                                          "utterances": history["utterance_count"],
                                          "conversation_records": history["conversation_record_count"],
                                          "sha256": _sha(json.dumps(history, ensure_ascii=False, sort_keys=True))}
        _write(MANIFEST_PATH, manifest)
        print(f"assembled persona history: {history['utterance_count']} utterances / {history['conversation_record_count']} paired records")
    client.close()
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-month", type=int, default=1)
    parser.add_argument("--end-month", type=int, default=12)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.start_month <= args.end_month <= 12:
        parser.error("month range must satisfy 1 <= start <= end <= 12")
    generate(args.start_month, args.end_month, force=args.force)


if __name__ == "__main__":
    main()
