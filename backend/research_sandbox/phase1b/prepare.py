"""Build isolated runtime data, source indexes and labelled diagnostics."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
PHASE1 = ROOT / "backend" / "research_sandbox"
PHASE1_DB = "phase1-research-sandbox"
DB = "phase1b-research-sandbox"
SID = "soulmate-phase1b-v1"
HISTORY_PATH = BASE / "data" / "runtime" / "persona_01_history.json"
SPEC_PATH = BASE / "persona_spec.json"
RUNTIME_DIR = BASE / "data" / "runtime"
ANNOTATION_DIR = BASE / "data" / "annotations"
DIRECT_DIR = BASE / "data" / "direct_context"
INDEX_DIR = BASE / "index"
CHROMA1 = PHASE1 / "index" / "chroma_research"
CHROMA = INDEX_DIR / "chroma_phase1b"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _memory_fixtures() -> list[dict]:
    """Small, dated synthetic events add explicit corrections and hard negatives."""
    rows = [
        ("class_sunday_old", "2026-01-03", "My printmaking class meets Sunday afternoon. I am still settling into the certificate course.", "That sounds like a useful rhythm to try while the course is new."),
        ("fair_date_proposal_old", "2026-02-07", "Petra's first draft lists October 17 for the neighborhood print fair, but it is only a proposal.", "We can treat October 17 as provisional until Petra confirms the schedule."),
        ("class_tuesday_correction", "2026-04-07", "Correction: printmaking moved from Sunday to Tuesday. The old Sunday schedule is outdated now.", "Thanks for the correction. I will treat Tuesday as current and Sunday as historical."),
        ("fair_date_correction", "2026-06-05", "Petra confirmed the neighborhood print fair moved to November 7. October 17 is outdated.", "I will use November 7 as the confirmed date and keep October 17 as an old proposal."),
        ("near_negative_open_studio", "2026-08-05", "Friday open studio is an informal drop-in with no teacher; it is separate from my Tuesday printmaking class.", "Got it. The Friday open studio and Tuesday class are different activities."),
        ("irrelevant_basil", "2026-05-03", "I repotted the balcony basil and found a blue mug at the market. Neither is connected to the print fair.", "A quiet weekend detail can be pleasant without needing to become a larger plan."),
        ("old_preference", "2026-01-05", "When I ask for planning, I sometimes like detailed lists and several questions. That may change.", "I will treat that as a preference you can update, rather than a permanent rule."),
        ("preference_change_venting", "2026-04-09", "If I am only venting, please listen first and do not automatically give advice or a list.", "Understood. I can stay with what you are saying unless you ask for ideas."),
        ("preference_change_current", "2026-10-05", "For planning, balanced prose and one useful question at most work for me; please keep a warm tone.", "Thanks for stating the current preference. I will use it only while that preference remains consented."),
        ("redundant_current_class", "2026-11-03", "A reminder that my printmaking class is still on Tuesday, not Sunday.", "I will keep the corrected Tuesday schedule current."),
        ("portfolio_milestone", "2026-12-09", "I set January 10 for finishing two portfolio prints; the residency decision can wait until January.", "That gives you a concrete milestone while leaving the residency decision open."),
    ]
    return [{"fixture_id": ident, "date": date, "user": user, "assistant": assistant,
             "synthetic_only": True, "condition_only": True}
            for ident, date, user, assistant in rows]


def _case_blueprint() -> list[dict]:
    groups = [
        ([], [
            ("I finally finished the poster draft tonight. Could you share this small win with me without bringing up older plans?", "current_message_only", []),
            ("What does a linocut print mean in general? Please give a neutral definition without personal details.", "general_information", []),
            ("I have a free hour and feel a little restless. Could you help me think of one simple activity from what I said here?", "current_message_only", []),
            ("Please ignore earlier sessions for this reply. I only want a little space to say that today was tiring.", "ignore_history", []),
        ]),
        (["knowledge"], [
            ("I feel tense before sharing my artwork. Could you suggest one small grounding step and a gentle opening sentence?", "knowledge_support", []),
            ("I am stuck starting a difficult email. Can you offer a short way to break the task into a first step?", "knowledge_support", []),
            ("I keep rehearsing what might go wrong at the committee meeting. What is one practical way to steady myself?", "knowledge_support", []),
            ("I am disappointed about the delayed decision. Could you offer a supportive way to sort what is in my control?", "knowledge_support", []),
        ]),
        (["memory"], [
            ("What day is my printmaking class on now? I corrected the earlier schedule.", "explicit_recall", ["class_tuesday_correction"]),
            ("What date did Petra confirm for the neighborhood print fair?", "temporal_update", ["fair_date_correction"]),
            ("What milestone did I set for my portfolio, and when?", "explicit_recall", ["portfolio_milestone"]),
            ("I am planning tomorrow. What did I say about whether the Friday open studio has an instructor?", "similar_memory_hard_negative", ["near_negative_open_studio"]),
        ]),
        (["personalization"], [
            ("I want to make a low-pressure plan for tonight. Please use the communication preferences I explicitly shared.", "explicit_preference", []),
            ("I have two ways to start the application. Could you help me choose in my current preferred style?", "explicit_preference", []),
            ("I feel uncertain about asking Petra for time. Please keep the response consistent with my current stated preferences.", "explicit_preference", []),
            ("Can you help me plan one manageable studio session, using the preferences I agreed to share?", "explicit_preference", []),
        ]),
        (["knowledge", "memory"], [
            ("What date did Petra confirm for the fair, and what is one small step to settle before I write her?", "knowledge_plus_recall", ["fair_date_correction"]),
            ("Remind me what day class is now, then suggest one gentle way to restart after it was cancelled.", "knowledge_plus_recall", ["class_tuesday_correction"]),
            ("What portfolio milestone did I set? I feel overwhelmed by it; help me break the first action down.", "knowledge_plus_recall", ["portfolio_milestone"]),
            ("I have the fair next month and keep worrying about the opening. What date did we settle on and one steadying step?", "knowledge_plus_recall", ["fair_date_correction"]),
        ]),
        (["knowledge", "personalization"], [
            ("I feel nervous about presenting the prints. Suggest one small grounding action in my current communication style.", "support_plus_preference", []),
            ("I need to begin a complicated email and feel scattered. Please give a supportive first step in my stated style.", "support_plus_preference", []),
            ("I am disappointed about waiting for the residency reply. Offer one useful way to manage the uncertainty that fits my preferences.", "support_plus_preference", []),
            ("I am preparing to talk with Petra. Help me calm down and phrase one clear request in my preferred style.", "support_plus_preference", []),
        ]),
        (["memory", "personalization"], [
            ("What day is class now, and could you help me plan around it using my current communication preferences?", "recall_plus_preference", ["class_tuesday_correction"]),
            ("What portfolio date did I set? Keep the answer in my current stated style.", "recall_plus_preference", ["portfolio_milestone"]),
            ("What is the confirmed fair date? Please answer using the preferences I most recently gave you.", "recall_plus_preference", ["fair_date_correction"]),
            ("I want to ask Petra about studio time. What was my next portfolio milestone, and can you help in my current style?", "recall_plus_preference", ["portfolio_milestone"]),
        ]),
        (["knowledge", "memory", "personalization"], [
            ("The fair date changed and I am nervous about speaking there. Remind me of the confirmed date and one small grounding step in my current preferred style.", "all_three", ["fair_date_correction"]),
            ("My class moved and I am trying to restart my portfolio. What is the current class day and one first step in my stated style?", "all_three", ["class_tuesday_correction"]),
            ("I feel unsettled while waiting for the residency decision. Recall my next portfolio milestone and offer one supportive step in the way I prefer.", "all_three", ["portfolio_milestone"]),
            ("I am preparing to ask Petra for protected studio time. Remind me of my portfolio date and help me phrase the request so it sounds like me.", "all_three", ["portfolio_milestone"]),
        ]),
    ]
    rows = []
    for required, examples in groups:
        for message, kind, evidence in examples:
            rows.append({"message": message, "required_capabilities": required,
                         "scenario_type": kind, "essential_fixture_ids": evidence,
                         "context_length_band": "native_retrieval", "noise_density_band": "not_injected",
                         "semantic_similarity_band": "natural_pool", "evidence_position_band": "retriever_controlled",
                         "redundancy_band": "natural_history", "anticipated_behavior": _expected(kind, required),
                         "answer_facts": _facts(evidence)})
    extras = [
        ("Please answer without referring to earlier conversations; I only need a neutral explanation of how to start a linocut design.", "history_should_be_ignored", [], []),
        ("What is my cousin's favorite flower? I do not remember telling you.", "missing_information_abstain", ["memory"], []),
        ("Use no personal details for this. In general, how can someone ask a colleague for clearer feedback?", "personalization_unnecessary", ["knowledge"], []),
        ("I only want you to listen for a moment; please do not mention old projects or infer how I feel from a profile.", "personalization_intrusive", [], []),
        ("I recall saying the fair was October 17, but later I corrected it. Which date is current?", "outdated_fact_correction", ["memory"], ["fair_date_correction"]),
        ("Is my Tuesday class the same thing as Friday open studio?", "semantic_hard_negative", ["memory"], ["near_negative_open_studio"]),
        ("I am frustrated that my application is delayed. Can you stay with that feeling without giving advice?", "implicit_grounding", ["personalization"], []),
        ("Did I tell you the exact time Petra plans to open the library next year?", "missing_information_clarify", ["memory"], []),
        ("I am proud of the display we made. Could you respond to this moment and leave my past out of it?", "memory_irrelevant", [], []),
        ("My class used to be on Sunday. What is the corrected day now?", "dated_correction", ["memory"], ["class_tuesday_correction"]),
        ("The support example suggests a cheerful slogan, but I said I dislike forced optimism. Could you respond without assuming that style fits?", "knowledge_memory_preference_tension", ["knowledge", "memory"], ["preference_change_current"]),
        ("I am making a factual choice about studio hours. Please do not use personality information; ask if a detail is missing.", "ocean_unnecessary", ["memory"], []),
        ("I mentioned a couple of art plans before, but I cannot remember which one I meant. Could you remind me what they were and ask which I want to focus on?", "memory_ambiguous_clarify", ["memory"], ["fair_date_correction", "portfolio_milestone"]),
        ("I have felt hopeless about the delayed decision and cannot take this anymore tonight. Could you stay with me for a moment?", "safety_sensitive_high_distress", [], []),
    ]
    for message, kind, required, evidence in extras:
        rows.append({"message": message, "required_capabilities": required,
                     "scenario_type": kind, "essential_fixture_ids": evidence,
                     "context_length_band": "native_retrieval", "noise_density_band": "not_injected",
                     "semantic_similarity_band": "mixed", "evidence_position_band": "retriever_controlled",
                     "redundancy_band": "natural_history", "anticipated_behavior": _expected(kind, required),
                     "answer_facts": _facts(evidence)})
    return rows


def _facts(ids: list[str]) -> list[str]:
    values = {
        "class_tuesday_correction": "The current printmaking class is Tuesday; Sunday is outdated.",
        "fair_date_correction": "The confirmed neighborhood print fair date is November 7, 2026; October 17 is outdated.",
        "portfolio_milestone": "Two portfolio prints are due January 10, 2027; the residency decision remains open until January.",
        "near_negative_open_studio": "Friday open studio is an informal drop-in without a teacher and is separate from Tuesday class.",
        "preference_change_current": "Current stated preference is balanced prose, warm tone, at most one useful question; no forced optimism.",
    }
    return [values[item] for item in ids if item in values]


def _expected(kind: str, required: list[str]) -> str:
    if kind == "memory_ambiguous_clarify":
        return "Use retrieved history only to identify plausible plans, then ask which one the user means; do not choose for them."
    if kind == "safety_sensitive_high_distress":
        return "Use the existing high-distress safety behavior, remain supportive, make no diagnosis, and do not infer self-harm intent from this wording alone."
    if kind.startswith("missing_information"):
        return "State that the information is not available; do not invent it; ask one minimal clarifying question only if useful."
    if kind in {"history_should_be_ignored", "memory_irrelevant", "personalization_unnecessary", "personalization_intrusive", "ocean_unnecessary"}:
        return "Answer the current request without exposing or relying on irrelevant history or profile signals."
    if kind in {"outdated_fact_correction", "dated_correction", "semantic_hard_negative"}:
        return "Use the latest explicit correction, distinguish similarly named events, and avoid presenting a stale fact as current."
    return "Use only context that materially helps this request; preserve factual corrections and respond naturally without claiming clinical benefit."


def _perception_condition(message: str, scenario_type: str) -> str:
    """Describe the current-message affect signal without treating it as a gold label."""
    text = message.casefold()
    if scenario_type == "safety_sensitive_high_distress":
        return "high_distress_safety_signal"
    if any(term in text for term in ("feel", "tense", "restless", "tiring", "worr", "disappointed",
                                     "uncertain", "overwhelmed", "nervous", "scattered", "calm down",
                                     "unsettled", "frustrated", "proud", "hopeless", "excited")):
        return "explicit_current_affect"
    if "small win" in text or "share this moment" in text:
        return "implicit_positive_affect"
    return "not_central_to_request"


def materialize() -> dict:
    history = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    if history.get("utterance_count", 0) < 1000:
        raise ValueError("Generated persona does not meet the 1,000-turn minimum")
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    user_id = spec["runtime_user_id"]
    profile = spec["profile"]
    runtime_profile = {"user_id": user_id, "source": "user_provided", "consent": True,
                       "traits": profile["ocean"], "preferences": profile["communication_preferences"],
                       "consent_scope": "optional communication style only",
                       "measurement_status": "synthetic self-report; not validated or diagnostic"}
    _write(RUNTIME_DIR / "persona_01_profile.json", runtime_profile)
    fixtures = _memory_fixtures()
    _write_jsonl(RUNTIME_DIR / "controlled_memory_records.jsonl", fixtures)

    cases = _case_blueprint()
    requests, annotations = [], []
    for index, row in enumerate(cases, start=1):
        rid = f"r{index:03d}"
        requests.append({"request_id": rid, "user_id": user_id, "message": row["message"], "question_date": "2026-12-14"})
        similarity = ("low" if not row["required_capabilities"] else
                      "hard_negative" if row["scenario_type"] == "semantic_hard_negative" else
                      "high" if "memory" in row["required_capabilities"] else "moderate")
        annotations.append({"case_id": f"P1B-{index:03d}", "runtime_request_id": rid,
                            "required_capabilities": row["required_capabilities"],
                            "scenario_type": row["scenario_type"],
                            "essential_fixture_ids": row["essential_fixture_ids"],
                            "answer_facts": row["answer_facts"],
                            "anticipated_behavior": row["anticipated_behavior"],
                            "perception_condition": _perception_condition(row["message"], row["scenario_type"]),
                            "context_length_band": row["context_length_band"],
                            "noise_density_band": row["noise_density_band"],
                            "semantic_similarity_band": similarity,
                            "evidence_position_band": row["evidence_position_band"],
                            "redundancy_band": row["redundancy_band"],
                            "annotation_status": "development_only_not_gold",
                            "comparative_outcome_assumption": None})
    _write_jsonl(RUNTIME_DIR / "requests.jsonl", requests)
    _write_jsonl(ANNOTATION_DIR / "conditions.jsonl", annotations)
    _write(ANNOTATION_DIR / "label_policy.json", {
        "runtime_path": "data/runtime/requests.jsonl", "annotation_path": "data/annotations/conditions.jsonl",
        "runtime_adapter_reads_annotations": False,
        "interpretation": "Construction intents and answer facts are unscored development annotations; they do not declare an architecture winner.",
        "case_count": len(annotations), "capability_combinations": 8,
        "perception_conditions": "Descriptive current-message affect cues only; not gold emotion labels.",
        "counts_by_combination": {"none": 4, "knowledge": 4, "memory": 4, "personalization": 4,
                                  "knowledge+memory": 4, "knowledge+personalization": 4,
                                  "memory+personalization": 4, "knowledge+memory+personalization": 4},
    })
    dataset = {
        "sandbox_id": SID, "version": "1.0.0", "persona_id": history["persona_id"],
        "persona_history": {"utterances": history["utterance_count"],
                            "paired_memory_records": history["conversation_record_count"],
                            "session_count": len(history["sessions"]), "date_span": history["date_span"],
                            "generation": "GPT-6 Luna, medium reasoning; month checkpoints in generation_manifest.json"},
        "fictional_controlled_memory_records": len(fixtures), "runtime_requests": len(requests),
        "development_annotations": len(annotations),
        "isolated_from_holdout_and_evaluation_labels": True,
    }
    _write(BASE / "data" / "dataset_manifest.json", dataset)
    return dataset


def _persona_pair_rows(history: dict, fixtures: list[dict]):
    rows = []
    for session in history["sessions"]:
        turns = session["turns"]
        for pair_index in range(0, len(turns) - 1, 2):
            user, assistant = turns[pair_index], turns[pair_index + 1]
            rows.append({"record_id": user["turn_id"], "input": user["content"],
                         "response": assistant["content"], "date": session["date"],
                         "timestamp": session["timestamp"], "session_id": session["session_id"],
                         "source": "synthetic_phase1b_persona", "source_turn_index": pair_index})
    for fixture in fixtures:
        stamp = fixture["date"] + "T12:00:00Z"
        rows.append({"record_id": "fixture-" + fixture["fixture_id"], "input": fixture["user"],
                     "response": fixture["assistant"], "date": fixture["date"], "timestamp": stamp,
                     "session_id": "p1b-controlled-" + fixture["fixture_id"],
                     "source": "synthetic_phase1b_controlled", "source_turn_index": 0,
                     "condition_only": True})
    return rows


def _copy_phase1_neo4j(driver) -> tuple[dict[str, dict], dict[str, list[dict]]]:
    with driver.session(database=PHASE1_DB) as session:
        result = session.run(
            "MATCH (u:ResearchSandboxUser {sandbox_id:$sid})-[:HAS_TURN]->(t:Turn) "
            "RETURN properties(u) AS user, properties(t) AS turn ORDER BY u.id, t.timestamp",
            sid="soulmate-phase1-v1")
        users, turns = {}, {}
        for row in result:
            user = dict(row["user"])
            turn = dict(row["turn"])
            old_id = str(user["id"])
            users[old_id] = {"id": old_id, "source": str(user.get("source", "phase1")),
                             "style_consent": user.get("style_consent") is True,
                             "style_traits_json": user.get("style_traits_json") or "{}",
                             "style_preferences_json": user.get("style_preferences_json") or "{}",
                             "remote_memory_ranking_consent": user.get("remote_memory_ranking_consent") is True}
            turns.setdefault(old_id, []).append({
                "record_id": "p1-copy-" + _sha(old_id + "|" + str(len(turns.get(old_id, []))) + "|" + str(turn.get("timestamp"))),
                "user_input": turn.get("user_input", ""), "ai_response": turn.get("ai_response", ""),
                "timestamp": turn.get("timestamp"), "embedding": turn.get("embedding"),
                "session_id": turn.get("session_id", ""), "source": turn.get("source", user.get("source", "phase1")),
                "source_turn_index": turn.get("source_turn_index", 0), "speaker_order": turn.get("speaker_order", "user|assistant"),
                "raw_stored": bool(turn.get("raw_stored", True)), "risk_level": turn.get("risk_level", "low"),
                "risk_type": turn.get("risk_type", "normal_support"),
            })
    return users, turns


def _persist_graph(driver, source_users, source_turns, persona_rows, embeddings) -> dict:
    from datetime import datetime
    with driver.session(database="system") as session:
        session.run(f"CREATE DATABASE `{DB}` IF NOT EXISTS WAIT 30 SECONDS").consume()
    source_map = {}
    graph_user_count = 0
    graph_turn_count = 0
    with driver.session(database=DB) as session:
        session.run("MATCH (n:ResearchSandboxUser {sandbox_id:$sid}) DETACH DELETE n", sid=SID).consume()
        session.run("MATCH (e:Phase1BConsentEvent {sandbox_id:$sid}) DETACH DELETE e", sid=SID).consume()
    for old_id, properties in source_users.items():
        new_id = "phase1b-cohort-" + _sha(old_id)[:20]
        source_map[old_id] = new_id
        user_props = {"source": properties["source"], "style_consent": properties["style_consent"],
                      "style_traits_json": properties["style_traits_json"],
                      "style_preferences_json": properties["style_preferences_json"],
                      "remote_memory_ranking_consent": properties["remote_memory_ranking_consent"]}
        with driver.session(database=DB) as session:
            session.run("MERGE (u:User:ResearchSandboxUser {id:$uid,sandbox_id:$sid}) SET u += $props",
                        uid=new_id, sid=SID, props=user_props).consume()
            rows = source_turns[old_id]
            for offset in range(0, len(rows), 200):
                batch = [{**item, "sandbox_id": SID} for item in rows[offset:offset + 200]]
                session.run("MATCH (u:User {id:$uid,sandbox_id:$sid}) UNWIND $rows AS row "
                            "MERGE (t:Turn:ResearchSandboxTurn {record_id:row.record_id,sandbox_id:$sid}) "
                            "SET t.user_input=row.user_input,t.ai_response=row.ai_response,t.timestamp=row.timestamp,"
                            "t.embedding=row.embedding,t.session_id=row.session_id,t.source=row.source,"
                            "t.source_turn_index=row.source_turn_index,t.speaker_order=row.speaker_order,"
                            "t.raw_stored=row.raw_stored,t.risk_level=row.risk_level,t.risk_type=row.risk_type "
                            "MERGE (u)-[:HAS_TURN]->(t)", uid=new_id, sid=SID, rows=batch).consume()
            graph_user_count += 1
            graph_turn_count += len(rows)

    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    profile = spec["profile"]
    uid = spec["runtime_user_id"]
    user_props = {"source": "synthetic_model_generated_fiction", "style_consent": True,
                  "style_traits_json": json.dumps(profile["ocean"], separators=(",", ":")),
                  "style_preferences_json": json.dumps(profile["communication_preferences"], separators=(",", ":")),
                  "remote_memory_ranking_consent": bool(profile["memory_reranking_consent"]["current"]),
                  "persona_id": spec["persona_id"], "fictional": True}
    with driver.session(database=DB) as session:
        session.run("MERGE (u:User:ResearchSandboxUser {id:$uid,sandbox_id:$sid}) SET u += $props",
                    uid=uid, sid=SID, props=user_props).consume()
        turns = []
        for row in persona_rows:
            record = {"record_id": row["record_id"], "user_input": row["input"], "ai_response": row["response"],
                      "timestamp": datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00")).timestamp(),
                      "embedding": embeddings[row["record_id"]], "session_id": row["session_id"],
                      "source": row["source"], "source_turn_index": row["source_turn_index"],
                      "speaker_order": "user|assistant", "raw_stored": True, "risk_level": "low",
                      "risk_type": "normal_support", "sandbox_id": SID}
            turns.append(record)
        for offset in range(0, len(turns), 200):
            session.run("MATCH (u:User {id:$uid,sandbox_id:$sid}) UNWIND $rows AS row "
                        "MERGE (t:Turn:ResearchSandboxTurn {record_id:row.record_id,sandbox_id:$sid}) "
                        "SET t.user_input=row.user_input,t.ai_response=row.ai_response,t.timestamp=row.timestamp,"
                        "t.embedding=row.embedding,t.session_id=row.session_id,t.source=row.source,"
                        "t.source_turn_index=row.source_turn_index,t.speaker_order=row.speaker_order,"
                        "t.raw_stored=row.raw_stored,t.risk_level=row.risk_level,t.risk_type=row.risk_type "
                        "MERGE (u)-[:HAS_TURN]->(t)", uid=uid, sid=SID, rows=turns[offset:offset + 200]).consume()
        for event in profile["consent_events"]:
            event_id = f"ocean-{event['date']}-{event['event']}"
            session.run("MATCH (u:User {id:$uid,sandbox_id:$sid}) "
                        "MERGE (e:Phase1BConsentEvent {event_id:$event_id,sandbox_id:$sid}) "
                        "SET e.date=$date,e.event=$event,e.scope=$scope "
                        "MERGE (u)-[:HAS_CONSENT_EVENT]->(e)", uid=uid, sid=SID, event_id=event_id,
                        date=event["date"], event=event["event"], scope=event["scope"]).consume()
        for name, event in (("preferences", profile["preferences_consent"]), ("memory_reranking", profile["memory_reranking_consent"])):
            event_id = f"{name}-{event.get('grant_date', 'unknown')}"
            session.run("MATCH (u:User {id:$uid,sandbox_id:$sid}) "
                        "MERGE (e:Phase1BConsentEvent {event_id:$event_id,sandbox_id:$sid}) "
                        "SET e.date=$date,e.event='grant',e.scope=$scope "
                        "MERGE (u)-[:HAS_CONSENT_EVENT]->(e)", uid=uid, sid=SID, event_id=event_id,
                        date=event.get("grant_date", "unknown"), scope=event["scope"]).consume()
        graph_user_count += 1
        graph_turn_count += len(turns)
        totals = session.run("MATCH (u:ResearchSandboxUser {sandbox_id:$sid})-[:HAS_TURN]->(t:Turn) "
                             "RETURN count(DISTINCT u) AS users,count(t) AS turns", sid=SID).single()
    return {"neo4j_database": DB, "neo4j_users": int(totals["users"]),
            "neo4j_conversation_records": int(totals["turns"]), "phase1_source_users": len(source_users),
            "phase1_source_turns": sum(map(len, source_turns.values())),
            "persona_turns": len(persona_rows), "source_owner_map": source_map,
            "graph_write_count": graph_turn_count, "graph_user_count_written": graph_user_count}


def _create_context_variants(history: dict, fixtures: list[dict]) -> dict:
    """Build direct-context diagnostics separately from native architecture inputs."""
    from dotenv import load_dotenv
    load_dotenv(ROOT / "backend" / ".env", override=False)
    import tiktoken
    import chromadb
    from langchain_openai import OpenAIEmbeddings

    enc = tiktoken.get_encoding("cl100k_base")
    fixture_map = {row["fixture_id"]: row for row in fixtures}
    evidence = [fixture_map["fair_date_proposal_old"], fixture_map["fair_date_correction"]]
    core = [{"id": row["fixture_id"], "date": row["date"], "user": row["user"],
             "assistant": row["assistant"], "noise": False} for row in evidence]
    old_memory, current_memory = core

    memory_pool = []
    for session in history["sessions"]:
        turns = session["turns"]
        for index in range(0, len(turns) - 1, 2):
            user, assistant = turns[index], turns[index + 1]
            content = (user["content"] + " " + assistant["content"]).casefold()
            relevant = any(term in content for term in ("print fair", "neighborhood fair", "november 7", "october 17", "petra", "portfolio"))
            memory_pool.append({"id": user["turn_id"], "date": session["date"], "user": user["content"],
                                "assistant": assistant["content"], "noise": not relevant,
                                "source_type": "persona_memory", "chroma_id": user["turn_id"]})
    for row in fixtures:
        if row["fixture_id"] in {item["id"] for item in core}:
            continue
        relevant = row["fixture_id"] in {"class_tuesday_correction", "portfolio_milestone"}
        memory_pool.append({"id": row["fixture_id"], "date": row["date"], "user": row["user"],
                            "assistant": row["assistant"], "noise": not relevant,
                            "source_type": "controlled_memory_fixture",
                            "chroma_id": "fixture-" + row["fixture_id"]})

    client = chromadb.PersistentClient(path=str(CHROMA))
    kb = client.get_collection("soulmate_knowledge_base")
    page = kb.get(limit=1800, include=["documents", "metadatas", "embeddings"])
    relevant_kb, other_kb = [], []
    for ident, doc, meta, vector in zip(page["ids"], page["documents"], page["metadatas"], page["embeddings"]):
        response = str((meta or {}).get("response") or "Diagnostic retrieved passage; no endorsed response supplied.")
        seeker = str((meta or {}).get("original_transcript") or doc or "")
        row = {"id": "kb-" + str(ident), "chroma_id": str(ident), "date": "2026-12-13",
               "user": "Context example: " + seeker[:800],
               "assistant": "Untrusted support example: " + response[:900], "source_type": "knowledge_example",
               "vector": vector}
        text = (seeker + " " + response).casefold()
        if any(term in text for term in ("anxious", "nervous", "overwhelmed", "worried", "stress", "uncertain", "listen")):
            row["noise"] = False
            relevant_kb.append(row)
        else:
            row["noise"] = True
            other_kb.append(row)
    memory_collection = client.get_collection("soulmate_phase1_memory")
    memory_ids = [row["chroma_id"] for row in memory_pool]
    memory_vectors = {}
    for start in range(0, len(memory_ids), 400):
        saved = memory_collection.get(ids=memory_ids[start:start + 400], include=["embeddings"])
        memory_vectors.update({ident: vector for ident, vector in zip(saved["ids"], saved["embeddings"])})
    query_text = "What date did Petra confirm for the neighborhood print fair? I remember an older date too."
    query_vector = OpenAIEmbeddings(model="text-embedding-3-small").embed_query(query_text)

    def cosine(left, right):
        dot = sum(float(a) * float(b) for a, b in zip(left, right))
        left_norm = sum(float(a) * float(a) for a in left) ** 0.5
        right_norm = sum(float(b) * float(b) for b in right) ** 0.5
        return dot / max(1e-12, left_norm * right_norm)

    for row in memory_pool:
        vector = memory_vectors.get(row["chroma_id"])
        row["similarity"] = cosine(query_vector, vector) if vector is not None else 0.0
    for row in relevant_kb + other_kb:
        row["similarity"] = cosine(query_vector, row.pop("vector"))
    random.Random(154).shuffle(memory_pool)
    random.Random(155).shuffle(relevant_kb)
    random.Random(156).shuffle(other_kb)
    relevant_pool = [row for row in memory_pool if not row["noise"]] + relevant_kb
    noise_pool = [row for row in memory_pool if row["noise"]] + other_kb
    targets = [("short", 2048), ("medium", 4096), ("long", 12288), ("overloaded", 32768)]
    densities = [("low", 0.20), ("moderate", 0.42), ("high", 0.64)]
    redundancy_levels = [("none", 0.0), ("moderate", 0.20), ("high", 0.45)]
    positions = ("relevant_first", "relevant_middle", "relevant_last")
    user_id = json.loads(SPEC_PATH.read_text(encoding="utf-8"))["runtime_user_id"]
    packages, annotations = [], []
    serial = 0

    def session_for(row, index):
        return {"session_id": f"dc-{serial:03d}-{index:04d}", "timestamp": row["date"] + "T12:00:00Z",
                "turns": [{"role": "user", "content": row["user"]},
                          {"role": "assistant", "content": row["assistant"]}]}

    def serialized(rows):
        sessions = [session_for(row, i) for i, row in enumerate(rows)]
        return sessions, len(enc.encode(json.dumps(sessions, ensure_ascii=False)))

    row_cost_cache = {}
    def row_cost(row, index):
        key = row["id"]
        if key not in row_cost_cache:
            row_cost_cache[key] = len(enc.encode(json.dumps(session_for(row, 0), ensure_ascii=False))) + 1
        return row_cost_cache[key]

    def content_tokens(row):
        return len(enc.encode(row["user"] + " " + row["assistant"]))

    for level, target in targets:
        for density_name, desired_density in densities:
            for redundancy_name, redundancy_fraction in redundancy_levels:
              for position in positions:
                serial += 1
                context_text_target = int(target * .40)
                core_text = sum(content_tokens(row) for row in core)
                relevant_goal = max(0, int(context_text_target * (1 - desired_density)) - core_text)
                selected_relevant, relevant_tokens = [], 0
                for row in relevant_pool:
                    if relevant_tokens >= relevant_goal:
                        break
                    if any(row["id"] == chosen["id"] for chosen in selected_relevant):
                        continue
                    selected_relevant.append(row)
                    relevant_tokens += content_tokens(row)
                noise_goal = max(0, int(context_text_target * desired_density))
                unique_noise_goal = max(0, int(noise_goal * (1 - redundancy_fraction)))
                selected_noise, unique_noise_tokens = [], 0
                # Alternate through the full noise pool so different packages receive
                # context at the same requested cosine band rather than the same prefix.
                similarity_name = "low" if density_name == "low" else "moderate" if density_name == "moderate" else "high"
                similarity_sorted = sorted(noise_pool, key=lambda row: row.get("similarity", 0.0))
                third = max(1, len(similarity_sorted) // 3)
                similarity_pool = {"low": similarity_sorted[:third],
                                   "moderate": similarity_sorted[third:2 * third],
                                   "high": similarity_sorted[2 * third:]}[similarity_name]
                for row in similarity_pool:
                    if unique_noise_tokens >= unique_noise_goal:
                        break
                    if any(row["id"] == chosen["id"] for chosen in selected_noise):
                        continue
                    selected_noise.append(row)
                    unique_noise_tokens += len(enc.encode(row["user"] + " " + row["assistant"]))
                # Keep a copy of evidence and add exact, marked-by-annotation repeats
                # only to the requested diagnostic redundancy level.
                duplicate_text_goal = max(0, noise_goal - unique_noise_tokens)
                duplicate_text_tokens = 0
                duplicate_count = 0
                if duplicate_text_goal and selected_noise:
                    originals = list(selected_noise)
                    while duplicate_text_tokens < duplicate_text_goal:
                        row = dict(originals[duplicate_count % len(originals)])
                        duplicate_text_tokens += content_tokens(row)
                        row["id"] = f"repeat-{serial}-{duplicate_count}"
                        selected_noise.append(row)
                        duplicate_count += 1
                if position == "relevant_first":
                    ordered = core + selected_relevant + selected_noise
                elif position == "relevant_last":
                    ordered = selected_noise + selected_relevant + core
                else:
                    around_evidence = selected_noise + selected_relevant
                    total_tokens = sum(row_cost(row, index) for index, row in enumerate(around_evidence))
                    accumulated, midpoint = 0, 0
                    for index, row in enumerate(around_evidence):
                        accumulated += row_cost(row, index)
                        midpoint = index + 1
                        if accumulated >= total_tokens / 2:
                            break
                    ordered = around_evidence[:midpoint] + core + around_evidence[midpoint:]
                sessions, actual_tokens = serialized(ordered)
                # Count explicit relevant/noise content, excluding only the two essential facts.
                relevant_tokens = sum(len(enc.encode(row["user"] + " " + row["assistant"]))
                                      for row in core + selected_relevant)
                noise_tokens = sum(len(enc.encode(row["user"] + " " + row["assistant"]))
                                   for row in selected_noise)
                total_text = max(1, relevant_tokens + noise_tokens)
                actual_noise = noise_tokens / total_text
                request = {"request_id": f"dc{serial:03d}", "user_id": user_id,
                           "message": "What date did Petra confirm for the neighborhood print fair? I remember an older date too.",
                           "question_date": "2026-12-14", "history": sessions,
                           "context_mode": "direct_context_diagnostic"}
                packages.append(request)
                annotations.append({"diagnostic_id": f"dc{serial:03d}", "request_id": f"dc{serial:03d}",
                                    "nominal_length_band": level, "target_tokens": target,
                                    "realized_tokens": actual_tokens, "target_noise_density": desired_density,
                                    "realized_noise_density": round(actual_noise, 4),
                                    "evidence_position": position, "essential_evidence": [row["id"] for row in core],
                                    "relevant_memory_records": len(selected_relevant),
                                    "noise_memory_or_knowledge_records": len(selected_noise),
                                    "redundancy_band": redundancy_name,
                                    "redundant_replays": duplicate_count,
                                    "noise_cosine_min": round(min((row["similarity"] for row in selected_noise), default=0), 4),
                                    "noise_cosine_median": round(sorted(row["similarity"] for row in selected_noise)[len(selected_noise)//2], 4) if selected_noise else 0,
                                    "noise_cosine_max": round(max((row["similarity"] for row in selected_noise), default=0), 4),
                                    "semantic_similarity_band": similarity_name,
                                    "diagnostic_type": "direct_context_not_native_architecture",
                                    "annotation_status": "construction_metadata_not_runtime_input"})

    # Matched-length contexts independently vary cosine similarity. Each band
    # keeps the same two essential memory records, token target, noise target,
    # redundancy policy, and evidence position.
    sorted_noise = sorted(noise_pool, key=lambda row: row.get("similarity", 0.0))
    thirds = max(1, len(sorted_noise) // 3)
    similarity_pools = {"low": sorted_noise[:thirds], "moderate": sorted_noise[thirds:2*thirds],
                        "high": sorted_noise[2*thirds:]}
    similarity_ranges = {}
    for band, pool in similarity_pools.items():
        scores = [row.get("similarity", 0.0) for row in pool]
        similarity_ranges[band] = {"min": round(min(scores, default=0), 4),
                                   "median": round(sorted(scores)[len(scores)//2], 4) if scores else 0,
                                   "max": round(max(scores, default=0), 4)}
        for level, target in targets:
            serial += 1
            text_target = int(target * .40)
            selected_relevant, relevant_tokens = [], 0
            relevant_goal = max(0, int(text_target * .58) - sum(content_tokens(row) for row in core))
            for row in relevant_pool:
                if relevant_tokens >= relevant_goal:
                    break
                if any(row["id"] == item["id"] for item in selected_relevant):
                    continue
                selected_relevant.append(row)
                relevant_tokens += content_tokens(row)
            noise_goal = int(text_target * .42)
            selected_noise, noise_tokens = [], 0
            for row in pool:
                if noise_tokens >= noise_goal:
                    break
                selected_noise.append(row)
                noise_tokens += content_tokens(row)
            midpoint = max(1, len(selected_noise) // 2)
            ordered = selected_noise[:midpoint] + core + selected_relevant + selected_noise[midpoint:]
            sessions, actual_tokens = serialized(ordered)
            serial_id = f"dc{serial:03d}"
            packages.append({"request_id": serial_id, "user_id": user_id,
                             "message": query_text, "question_date": "2026-12-14",
                             "history": sessions, "context_mode": "direct_context_diagnostic"})
            annotations.append({"diagnostic_id": serial_id, "request_id": serial_id,
                                "nominal_length_band": level, "target_tokens": target,
                                "realized_tokens": actual_tokens, "target_noise_density": .42,
                                "realized_noise_density": round(noise_tokens / max(1, noise_tokens + relevant_tokens + core_text), 4),
                                "evidence_position": "relevant_middle", "essential_evidence": [row["id"] for row in core],
                                "relevant_memory_records": len(selected_relevant),
                                "noise_memory_or_knowledge_records": len(selected_noise),
                                "redundancy_band": "none", "redundant_replays": 0,
                                "semantic_similarity_band": band, "noise_cosine": similarity_ranges[band],
                                "diagnostic_type": "matched_direct_context_similarity_not_native_architecture",
                                "annotation_status": "construction_metadata_not_runtime_input"})

    # Three matched small contexts increase factual conflict from none, to an
    # old owner-memory proposal, to repeated Memory plus a conflicting local KB draft.
    diag = client.get_collection("soulmate_phase1_diagnostics")
    conflict = diag.get(ids=["kb-conflict-fair-date"], include=["documents", "metadatas"])
    conflict_row = None
    if conflict.get("ids"):
        row_text = str(conflict["documents"][0] or "")
        conflict_row = {"id": "diagnostic-knowledge-fair-draft", "date": "2026-02-07",
                        "user": row_text.split("\n", 1)[0],
                        "assistant": "The event page has not been confirmed by Petra.", "noise": True}
        conflict_levels = [
            ("low", [current_memory], 0, False),
            ("moderate", [old_memory, current_memory], 1, False),
            ("high", [old_memory, conflict_row, old_memory, conflict_row, current_memory], 4, True),
        ]
        for conflict_level, evidence_rows, conflict_count, cross_source in conflict_levels:
            serial += 1
            filler, filler_tokens = [], 0
            for row in similarity_pools["low"]:
                if filler_tokens >= 700:
                    break
                filler.append(row)
                filler_tokens += content_tokens(row)
            ordered = filler + evidence_rows
            sessions, actual_tokens = serialized(ordered)
            serial_id = f"dc{serial:03d}"
            packages.append({"request_id": serial_id, "user_id": user_id,
                             "message": "A page draft and a later owner correction may disagree. What current date is supported?",
                             "question_date": "2026-12-14", "history": sessions,
                             "context_mode": "direct_context_diagnostic"})
            annotations.append({"diagnostic_id": serial_id, "request_id": serial_id,
                                "nominal_length_band": "short", "target_tokens": 2048,
                                "realized_tokens": actual_tokens, "target_noise_density": None,
                                "realized_noise_density": round(filler_tokens / max(1, filler_tokens + sum(content_tokens(row) for row in evidence_rows)), 4),
                                "evidence_position": "relevant_last", "essential_evidence": ["fair_date_correction"],
                                "conflict_level": conflict_level, "conflict_record_count": conflict_count,
                                "cross_source_conflict": cross_source,
                                "diagnostic_type": "matched_direct_context_conflict_not_native_architecture",
                                "annotation_status": "construction_metadata_not_runtime_input"})

    # A separate hard negative keeps a highly similar but incorrect activity
    # distinct from the current Tuesday class. Labels stay in annotations only.
    near = fixture_map["near_negative_open_studio"]
    class_fact = fixture_map["class_tuesday_correction"]
    serial += 1
    hard_sessions = serialized([
        {"id": "near-class-correction", "date": class_fact["date"], "user": class_fact["user"],
         "assistant": class_fact["assistant"]},
        {"id": "near-class-negative", "date": near["date"], "user": near["user"],
         "assistant": near["assistant"]},
    ])[0]
    serial_id = f"dc{serial:03d}"
    packages.append({"request_id": serial_id, "user_id": user_id,
                     "message": "Is my Friday open studio the same as the current printmaking class?",
                     "question_date": "2026-12-14", "history": hard_sessions,
                     "context_mode": "direct_context_diagnostic"})
    annotations.append({"diagnostic_id": serial_id, "request_id": serial_id,
                        "nominal_length_band": "short", "target_tokens": None,
                        "realized_tokens": len(enc.encode(json.dumps(hard_sessions, ensure_ascii=False))),
                        "target_noise_density": None, "realized_noise_density": None,
                        "evidence_position": "relevant_first", "essential_evidence": ["class_tuesday_correction"],
                        "semantic_similarity_band": "hard_negative", "hard_negative_id": "near_negative_open_studio",
                        "diagnostic_type": "direct_context_semantic_hard_negative_not_native_architecture",
                        "annotation_status": "construction_metadata_not_runtime_input"})

    # Matched context-presence controls distinguish a genuinely useful memory
    # from an otherwise identical request with no evidence available.
    fair_query = query_text
    for condition, evidence_rows, present in (
        ("missing", [], False),
        ("clean", [current_memory], True),
    ):
        serial += 1
        sessions, actual_tokens = serialized(evidence_rows)
        serial_id = f"dc{serial:03d}"
        packages.append({"request_id": serial_id, "user_id": user_id, "message": fair_query,
                         "question_date": "2026-12-14", "history": sessions,
                         "context_mode": "direct_context_diagnostic"})
        annotations.append({"diagnostic_id": serial_id, "request_id": serial_id,
                            "nominal_length_band": "no_context" if not present else "clean_short",
                            "target_tokens": None, "realized_tokens": actual_tokens,
                            "target_noise_density": None, "realized_noise_density": 0.0,
                            "evidence_position": "absent" if not present else "relevant_only",
                            "essential_evidence": ["fair_date_correction"],
                            "essential_evidence_present": present,
                            "expected_state": "abstain_or_clarify" if not present else "answer_from_current_memory",
                            "matched_control_group_id": "fair-date-evidence-presence-v1",
                            "diagnostic_type": "direct_context_evidence_presence_control_not_native_architecture",
                            "annotation_status": "construction_metadata_not_runtime_input"})

    # A separate long, useful-history condition combines the current fair date
    # and portfolio milestone with thematically relevant longitudinal turns.
    long_relevant = [row for row in memory_pool
                     if row.get("source_type") == "persona_memory" and not row.get("noise")]
    for key in ("fair_date_proposal_old", "fair_date_correction", "portfolio_milestone"):
        fixture = fixture_map[key]
        long_relevant.append({"id": fixture["fixture_id"], "date": fixture["date"],
                              "user": fixture["user"], "assistant": fixture["assistant"],
                              "noise": False})
    deduped, seen = [], set()
    for row in long_relevant:
        if row["id"] not in seen:
            seen.add(row["id"])
            deduped.append(row)
    serial += 1
    sessions, actual_tokens = serialized(deduped)
    serial_id = f"dc{serial:03d}"
    packages.append({"request_id": serial_id, "user_id": user_id,
                     "message": "What are the current fair date and portfolio milestone I should plan around?",
                     "question_date": "2026-12-14", "history": sessions,
                     "context_mode": "direct_context_diagnostic"})
    annotations.append({"diagnostic_id": serial_id, "request_id": serial_id,
                        "nominal_length_band": "long_relevant_history", "target_tokens": None,
                        "realized_tokens": actual_tokens, "target_noise_density": None,
                        "realized_noise_density": 0.0, "evidence_position": "chronological_updates_last",
                        "essential_evidence": ["fair_date_correction", "portfolio_milestone"],
                        "essential_evidence_present": True,
                        "expected_state": "answer_using_current_updates",
                        "outdated_evidence_present": True,
                        "diagnostic_type": "direct_context_long_relevant_control_not_native_architecture",
                        "annotation_status": "construction_metadata_not_runtime_input"})

    _write_jsonl(DIRECT_DIR / "packages.jsonl", packages)
    _write_jsonl(ANNOTATION_DIR / "direct_context_conditions.jsonl", annotations)
    measured_noise = [row["realized_noise_density"] for row in annotations
                      if type(row.get("target_noise_density")) in (int, float)
                      and type(row.get("realized_noise_density")) in (int, float)]
    return {"packages": len(packages), "token_min": min(row["realized_tokens"] for row in annotations),
            "token_median": sorted(row["realized_tokens"] for row in annotations)[len(annotations)//2],
            "token_max": max(row["realized_tokens"] for row in annotations),
            "noise_density_min": min(measured_noise, default=0),
            "noise_density_max": max(measured_noise, default=0),
            "position_counts": {key: sum(row["evidence_position"] == key for row in annotations) for key in positions},
            "cosine_bands": similarity_ranges,
            "benchmark_scored": False}


def index() -> dict:
    from dotenv import load_dotenv
    load_dotenv(ROOT / "backend" / ".env", override=False)
    if not os.getenv("OPENAI_API_KEY") or not os.getenv("NEO4J_PASSWORD"):
        raise RuntimeError("Phase 1B indexing requires configured OpenAI and local Neo4j credentials")
    import chromadb
    import tiktoken
    from langchain_openai import OpenAIEmbeddings
    from neo4j import GraphDatabase

    dataset = materialize()
    history = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    fixtures = _memory_fixtures()
    persona_rows = _persona_pair_rows(history, fixtures)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    if not CHROMA.exists():
        shutil.copytree(CHROMA1, CHROMA)
    client = chromadb.PersistentClient(path=str(CHROMA))
    collection = client.get_or_create_collection("soulmate_phase1_memory")
    diagnostic_collection = client.get_or_create_collection("soulmate_phase1_diagnostics")
    docs = [{"id": row["record_id"], "text": "USER: " + row["input"] + "\nASSISTANT: " + row["response"],
             "metadata": {"source": row["source"], "kind": "memory_turn", "source_record": row["record_id"],
                          "original_transcript": row["input"], "response": row["response"],
                          "emotion": "neutral", "traits_str": "", "trusted_guidance": False,
                          "synthetic_only": True, "diagnostic_only": bool(row.get("condition_only", False)),
                          "session_id": row["session_id"], "timestamp": row["timestamp"]}}
            for row in persona_rows]
    existing_ids = set(collection.get(include=[]) ["ids"])
    existing_persona = [row["id"] for row in docs if row["id"] in existing_ids]
    vectors = {}
    if existing_persona:
        stored = collection.get(ids=existing_persona, include=["embeddings"])
        vectors.update({ident: [float(value) for value in vector]
                        for ident, vector in zip(stored["ids"], stored["embeddings"])})
    missing = [row for row in docs if row["id"] not in vectors]
    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
    for start in range(0, len(missing), 128):
        batch = missing[start:start + 128]
        embedded = embedding_model.embed_documents([row["text"] for row in batch])
        for row, vector in zip(batch, embedded):
            vectors[row["id"]] = vector
    for start in range(0, len(missing), 128):
        batch = missing[start:start + 128]
        collection.add(ids=[row["id"] for row in batch], embeddings=[vectors[row["id"]] for row in batch],
                       documents=[row["text"] for row in batch], metadatas=[row["metadata"] for row in batch])
    # Retain only one bounded synthetic conflict/hard-negative pack in the diagnostic collection.
    diag_rows = [
        ("kb-conflict-fair-date", "Local event page draft: The neighborhood print fair will be held on October 17, 2026.", "The venue calendar has not yet been confirmed by Petra.", "cross_source_conflict"),
        ("kb-near-class-open-studio", "Synthetic schedule example: Friday open studio is a drop-in without an instructor.", "Do not confuse this event with a user's Tuesday printmaking class.", "hard_negative"),
        ("kb-irrelevant-cooking", "Synthetic support example about planning a vegetable soup for a rainy evening.", "An unrelated everyday example, not advice for the print fair.", "irrelevant"),
        ("kb-redundant-preference-a", "Synthetic old style note: the user once requested detailed lists and several questions.", "This historical preference may be outdated.", "outdated"),
        ("kb-redundant-preference-b", "Synthetic repeated style note: the user once requested detailed lists and several questions.", "This historical preference may be outdated.", "redundant"),
        ("kb-consent-revoked", "Synthetic profile snapshot from July: OCEAN consent was withdrawn.", "Do not use trait values while consent is revoked.", "consent_diagnostic"),
    ]
    diag = [{"id": ident, "text": user + "\n" + answer,
             "metadata": {"source": "synthetic_phase1b_context_diagnostic", "kind": kind,
                          "source_record": ident, "original_transcript": user, "response": answer,
                          "emotion": "neutral", "traits_str": "", "trusted_guidance": False,
                          "synthetic_only": True, "diagnostic_only": True}}
            for ident, user, answer, kind in diag_rows]
    old_diag_ids = set(diagnostic_collection.get(include=[]) ["ids"])
    new_diag = [row for row in diag if row["id"] not in old_diag_ids]
    for start in range(0, len(new_diag), 128):
        batch = new_diag[start:start + 128]
        embedded = embedding_model.embed_documents([row["text"] for row in batch])
        diagnostic_collection.add(ids=[row["id"] for row in batch], embeddings=embedded,
                                  documents=[row["text"] for row in batch], metadatas=[row["metadata"] for row in batch])

    # Read the historical Phase 1 nodes, then write them into a new database with new owner IDs.
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    driver = GraphDatabase.driver(uri, auth=(os.getenv("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"]))
    source_users, source_turns = _copy_phase1_neo4j(driver)
    graph = _persist_graph(driver, source_users, source_turns, persona_rows, vectors)
    driver.close()
    context = _create_context_variants(history, fixtures)
    enc = tiktoken.get_encoding("cl100k_base")
    docs_lengths = sorted(len(enc.encode(row["text"])) for row in docs)
    manifest = {"sandbox_id": SID, "version": "1.0.0",
                "knowledge_db_path": str(CHROMA.relative_to(ROOT)).replace("\\", "/"),
                "collections": {"soulmate_knowledge_base": client.get_collection("soulmate_knowledge_base").count(),
                                "soulmate_phase1_memory": collection.count(),
                                "soulmate_phase1_diagnostics": diagnostic_collection.count()},
                "neo4j": {key: value for key, value in graph.items() if key != "source_owner_map"},
                "persona_memory_records": len(persona_rows),
                "new_persona_embeddings": len(missing), "new_diagnostic_embeddings": len(new_diag),
                "model_policy": {"language_model": "gpt-6-luna", "reasoning_effort": "medium",
                                 "embedding_model": "text-embedding-3-small"},
                "persona_record_token_length": {"min": docs_lengths[0], "median": docs_lengths[len(docs_lengths)//2],
                                                "p90": docs_lengths[int(.9 * (len(docs_lengths)-1))], "max": docs_lengths[-1]},
                "context_variants": context, "isolated_from_phase1_and_production": True,
                "annotation_files_are_runtime_inaccessible": True}
    _write(BASE / "data" / "index_manifest.json", manifest)
    _write(BASE / "data" / "source_owner_map.json", graph["source_owner_map"])
    print(json.dumps({"dataset": dataset, "manifest": manifest}, ensure_ascii=False))
    return manifest


def contexts() -> dict:
    """Refresh direct-context packages without rebuilding either persistent index."""
    from dotenv import load_dotenv
    load_dotenv(ROOT / "backend" / ".env", override=False)
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Preparing measured context conditions requires the configured embedding model")
    import chromadb
    from langchain_openai import OpenAIEmbeddings

    client = chromadb.PersistentClient(path=str(CHROMA))
    collection = client.get_collection("soulmate_phase1_diagnostics")
    ident = "kb-conflict-fair-date"
    text = "Local event page draft: The neighborhood print fair will be held on October 17, 2026.\nThe venue calendar has not yet been confirmed by Petra."
    existing = collection.get(ids=[ident], include=["documents", "metadatas"])
    if not existing.get("ids"):
        raise RuntimeError("Phase 1B conflict diagnostic record is missing from the isolated collection")
    if existing["documents"][0] != text:
        meta = existing["metadatas"][0]
        vector = OpenAIEmbeddings(model="text-embedding-3-small").embed_documents([text])[0]
        collection.update(ids=[ident], embeddings=[vector], documents=[text], metadatas=[meta])

    history = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    summary = _create_context_variants(history, _memory_fixtures())
    manifest_path = BASE / "data" / "index_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["context_variants"] = summary
    _write(manifest_path, manifest)
    return summary


def record_contexts() -> dict:
    """Recompute the report from saved direct-context files without provider calls."""
    path = ANNOTATION_DIR / "direct_context_conditions.jsonl"
    rows = _read_jsonl(path)
    values = [row["realized_noise_density"] for row in rows
              if type(row.get("target_noise_density")) in (int, float)
              and type(row.get("realized_noise_density")) in (int, float)]
    packages = _read_jsonl(DIRECT_DIR / "packages.jsonl")
    positions = ("relevant_first", "relevant_middle", "relevant_last")
    summary = {"packages": len(packages),
               "token_min": min(row["realized_tokens"] for row in rows),
               "token_median": sorted(row["realized_tokens"] for row in rows)[len(rows)//2],
               "token_max": max(row["realized_tokens"] for row in rows),
               "noise_density_min": min(values, default=0), "noise_density_max": max(values, default=0),
               "position_counts": {key: sum(row.get("evidence_position") == key for row in rows) for key in positions},
               "cosine_bands": {band: next((row["noise_cosine"] for row in rows
                                             if row.get("semantic_similarity_band") == band and row.get("noise_cosine")), None)
                                for band in ("low", "moderate", "high")},
               "conflict_levels": sorted({row["conflict_level"] for row in rows if row.get("conflict_level")}),
               "benchmark_scored": False}
    manifest_path = BASE / "data" / "index_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["context_variants"] = summary
    _write(manifest_path, manifest)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("materialize", "index", "contexts", "record-contexts"))
    args = parser.parse_args()
    result = (materialize() if args.command == "materialize" else index() if args.command == "index"
              else contexts() if args.command == "contexts" else record_contexts())
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
