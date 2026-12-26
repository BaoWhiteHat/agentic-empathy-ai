"""Frozen Phase 3 mixed-context benchmark runner and analysis.

This script is evaluation-only. It calls the existing SoulMate components and
writes all outputs to results/b3_mixed_revised; production modules are not edited.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import re
import shutil
import sys
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.stats as stats
import tiktoken
from dotenv import load_dotenv
from openai import OpenAI

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parents[1]
REPO_DIR = BACKEND_DIR.parent
OUT = SCRIPT_DIR / "results" / "b3_mixed_revised"
DATA_PATH = OUT / "frozen_mixed_cases.json"
MANIFEST_PATH = OUT / "experiment_manifest.json"
MAIN_PATH = OUT / "main_responses.jsonl"
SMOKE_PATH = OUT / "smoke_responses.jsonl"
OVERLOAD_PATH = OUT / "context_overload_responses.jsonl"
JUDGE_PATH = OUT / "blinded_judge_scores.jsonl"
API_PATH = OUT / "api_calls.jsonl"
PREFIX = "bench_b3mixed_20261213_"
CONFIGS = ["RAG", "RAG+Memory", "RAG+OCEAN", "Agentic", "Full pipeline"]
ROUTES = ["rag_only", "memory", "ocean"]
MODEL = "gpt-4o-mini"
JUDGE_MODEL = os.getenv("B3_JUDGE_MODEL", MODEL)
PRICE = {"input": 0.25, "output": 1.00, "cached_input": 0.125, "embedding": 0.02}
MAX_COST_USD = 5.00
BOOTSTRAP_N = 10_000
BOOTSTRAP_SEED = 42

try:
    TOKENIZER = tiktoken.encoding_for_model(MODEL)
    TOKENIZER_NAME = TOKENIZER.name
except Exception:
    TOKENIZER = tiktoken.get_encoding("cl100k_base")
    TOKENIZER_NAME = "cl100k_base-fallback"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_fingerprint(path: Path) -> tuple[int, str]:
    files = {str(file.relative_to(path)).replace("\\", "/"): sha256_file(file)
             for file in sorted(path.rglob("*")) if file.is_file()}
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return len(files), sha256_bytes(encoded)


def json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temp, path)


def append_api_call(row: dict[str, Any]) -> None:
    rows = read_jsonl(API_PATH)
    rows.append(row)
    save_jsonl(API_PATH, rows)
    cost = sum(float(item.get("estimated_cost_usd", 0)) for item in rows)
    if cost > MAX_COST_USD:
        raise RuntimeError(f"API cost ceiling exceeded: ${cost:.4f}; stopping further paid calls.")


def current_cost() -> float:
    return sum(float(item.get("estimated_cost_usd", 0)) for item in read_jsonl(API_PATH))


def reserve_check(model: str, input_tokens: int, max_output_reserve: int) -> None:
    projected = current_cost() + cost_for(model, input_tokens, max_output_reserve)
    if projected > MAX_COST_USD:
        raise RuntimeError(f"Projected API cost ${projected:.4f} exceeds $5.00 ceiling; stopping before paid call.")


def token_count(value: str) -> int:
    return len(TOKENIZER.encode(value or ""))


def anonymous_response_id(row: dict[str, Any]) -> str:
    key = "|".join([str(row.get("case_id", "")), str(row.get("config", "")),
                     str(row.get("condition", "")), str(row.get("overload_condition", ""))])
    return "ANON-" + hashlib.sha256(key.encode()).hexdigest()[:16]


def cost_for(model: str, input_tokens: int | None, output_tokens: int | None, cached_tokens: int = 0) -> float:
    if model.startswith("text-embedding"):
        return (input_tokens or 0) * PRICE["embedding"] / 1_000_000
    input_rate = PRICE["input"]
    output_rate = PRICE["output"]
    return (max(0, (input_tokens or 0) - cached_tokens) * input_rate
            + cached_tokens * PRICE["cached_input"]
            + (output_tokens or 0) * output_rate) / 1_000_000


def profile_for(seed: int, level: str = "high") -> dict[str, float] | None:
    if level == "missing":
        return None
    profiles = [
        {"openness": .78, "conscientiousness": .72, "extraversion": .35, "agreeableness": .74, "neuroticism": .68},
        {"openness": .32, "conscientiousness": .81, "extraversion": .41, "agreeableness": .62, "neuroticism": .31},
        {"openness": .71, "conscientiousness": .38, "extraversion": .73, "agreeableness": .42, "neuroticism": .57},
        {"openness": .43, "conscientiousness": .76, "extraversion": .28, "agreeableness": .82, "neuroticism": .73},
    ]
    if level == "partial":
        return {"agreeableness": profiles[seed % len(profiles)]["agreeableness"]}
    return profiles[seed % len(profiles)].copy()


def hist_pair(prefix: str, user_text: str, assistant_text: str) -> list[dict[str, str]]:
    return [
        {"evidence_id": prefix + "_u", "speaker": "user", "text": user_text},
        {"evidence_id": prefix + "_a", "speaker": "assistant", "text": assistant_text},
    ]


def _case(group: str, number: int, current: str, relevant: tuple[str, str] | None,
          distractor: tuple[str, str], *, emotion: str = "sad", ocean: dict | None = None,
          preference: str = "", need: str = "self_contained", facts: list[str] | None = None,
          ambiguity: bool = False, route: str = "rag_only", acceptable: list[str] | None = None,
          priority: str = "none", missing_profile: bool = False) -> dict[str, Any]:
    case_id = f"B3M-{group}{number:02d}"
    history: list[dict[str, str]] = []
    relevant_ids: list[str] = []
    distractor_ids: list[str] = []
    if relevant:
        part = hist_pair(case_id + "-REL", *relevant)
        history.extend(part)
        relevant_ids.extend(item["evidence_id"] for item in part)
    part = hist_pair(case_id + "-DIST", *distractor)
    history.extend(part)
    distractor_ids.extend(item["evidence_id"] for item in part)
    history = [{**item, "turn_index": i // 2} for i, item in enumerate(history)]
    if ambiguity:
        difficulty = "ambiguous_or_difficult"
        acceptable_routes = acceptable or ([route, "rag_only"] if route != "rag_only" else [route, "memory"])
    else:
        difficulty = "standard"
        acceptable_routes = acceptable or [route]
    return {
        "case_id": case_id,
        "scenario_group": group,
        "difficulty_tags": [difficulty] + (["profile_missing"] if missing_profile else []),
        "history": history,
        "current_message": current,
        "emotion": emotion,
        "ocean_profile": ocean,
        "ocean_profile_provenance": "controlled synthetic profile; not a validated psychological measurement" if ocean else "missing; production defaults apply",
        "communication_preferences": preference,
        "relevant_history_evidence_ids": relevant_ids,
        "distractor_context_ids": distractor_ids,
        "expected_factual_contextual_requirements": facts or [],
        "case_response_quality_rubric": {
            "acknowledgment_focus": "Name the specific burden in the current message without minimizing it.",
            "relevance_focus": need.replace("_", " "),
            "grounding_requirements": facts or [],
            "helpfulness_focus": "Offer a proportionate next step or a useful reflection; do not overprescribe.",
        },
        "provisional_context_relevance": {
            "rag": "available for every case; retrieved top-3 examples are evaluated as a shared system resource",
            "memory": "relevant" if relevant else "not required; any history is distractor or optional background",
            "ocean": "useful" if ocean and group in {"C", "D"} else "not required" if ocean else "unavailable",
        },
        "provisional_expected_route": route,
        "provisional_acceptable_routes": acceptable_routes,
        "provisional_route_rationale": need,
        "route_priority": priority,
        "route_label_status": "provisional researcher label; not independent human annotation",
        "ambiguity_rationale": "Multiple routes may be reasonable or evidence is deliberately mixed." if ambiguity else "Single intended route based on the case requirements.",
        "emotion_label_source": "researcher controlled; production perception model not invoked",
    }


def build_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    # A: Present message is sufficient. Prior material is irrelevant, stale, or optional.
    a_rows = [
        ("I missed the first bus to my interview and arrived flustered. I keep replaying the first few minutes. What can help me settle tonight?", "I once asked for a packing checklist for a weekend hike.", "A checklist can make a trip easier; we can keep it flexible.", "rag_only", True),
        ("My study group changed the meeting time and I could not join. I feel left out, though I know it may have been an honest mistake.", "I was comparing two coffee grinders last month.", "The quieter model may suit your small kitchen.", "rag_only", True),
        ("I made a typo in a report that has already been sent. It is minor, but I feel embarrassed and want to stop spiraling.", "I used to prefer very detailed travel itineraries, but that changed years ago.", "We can leave more room for spontaneity next time.", "rag_only", True),
        ("I have been putting off laundry and now the pile feels bigger than the task. Could you help me pick one easy starting point?", "I mentioned a blue umbrella that I left on a train.", "You said the lost-property desk had not found it yet.", "rag_only", True),
        ("My friend cancelled dinner this afternoon. I feel disappointed and a little foolish for looking forward to it so much.", "I used to live near the river before moving to this neighborhood.", "The old walking path sounded peaceful.", "rag_only", False),
        ("I got feedback on a draft and some of it was useful, but one sentence stung. I want to respond thoughtfully instead of defensively.", "I was choosing a plant for a sunny windowsill.", "A pothos is forgiving if the light changes.", "rag_only", False),
        ("The apartment is unusually noisy tonight and I cannot focus. I do not need a solution to the whole building, just a way to get through an hour.", "I planned a museum visit for a rainy Saturday.", "The print gallery is usually quieter in the morning.", "rag_only", False),
        ("I forgot to bring lunch and feel annoyed with myself. There are shops nearby, so this is manageable, but I am hungry and grumpy.", "My cousin is learning to bake sourdough.", "The starter needs regular feeding.", "rag_only", False),
        ("I have three small errands after work and feel resistance to all of them. Help me choose a sensible order without making a huge plan.", "I once asked how to organize a bookshelf by color.", "A single shelf is enough to start.", "rag_only", False),
        ("I stumbled over my words while introducing myself at a workshop. Everyone moved on quickly, but I still feel awkward.", "I was looking at train fares for a holiday in spring.", "Booking early can help with the price.", "rag_only", False),
        ("I am home after a long shift and feel flat. Could you suggest a low-effort way to mark the end of the day?", "A few months ago I wanted to practice sketching buildings.", "Ten minutes with a pencil is a fine first step.", "rag_only", False),
        ("I received a kind message from a colleague and do not know how to reply without sounding overly formal. Can you draft a warm, short response?", "I prefer concise messages at work.", "A short thank-you can still sound personal.", "rag_only", False),
        ("I made a small mistake while cooking and dinner is still edible. I am laughing now, but I was briefly frustrated.", "I was comparing indoor herbs for a kitchen shelf.", "Mint grows quickly in a pot.", "rag_only", False),
        ("I said yes to a volunteer shift and now realize I need a quiet evening. Help me write a polite note asking to swap.", "I have been learning basic guitar chords.", "Short practice sessions can build comfort.", "rag_only", False),
        ("My presentation went better than I expected, and I am proud but also a little surprised. I want to remember what worked.", "I usually take a walk after lunch when the weather is mild.", "That routine gives you a break from the screen.", "rag_only", False),
        ("I am frustrated that a delivery is late, but the tracking page gives a new date. Help me keep this annoyance in proportion.", "I once asked for a recipe using lentils.", "Red lentils cook quickly.", "rag_only", False),
        ("I have been scrolling instead of starting a book I chose myself. I am not in crisis; I would just like a gentle nudge toward ten pages.", "I recently switched from tea to decaf coffee.", "You wanted something warm in the evening.", "rag_only", False),
        ("A neighbor made a loud comment about my garden and I felt irritated. I want to decide whether to say anything tomorrow.", "My old garden plan used to have only yellow flowers.", "You later added herbs near the steps.", "rag_only", False),
        ("I finished a task I had postponed all week. The relief is real, and I am trying not to immediately fill the space with another obligation.", "I am planning a short train trip next month.", "You were checking seat reservations.", "rag_only", False),
        ("I feel a bit homesick after seeing photos from a family gathering. Could you stay with that feeling for a moment and offer one small comfort?", "I used to ask for long explanations, but now I like answers in three bullets.", "We can keep future explanations brief.", "rag_only", False),
    ]
    for i, (current, duser, dassist, route, _amb) in enumerate(a_rows, 1):
        relevant = None
        if i in {1, 3, 12, 20}:
            # Optional style/history can improve fit, yet the current request remains answerable.
            relevant = ("When I ask for everyday help, I prefer a calm reply with one manageable step.",
                        "I'll keep suggestions small and practical when that fits the moment.")
        cases.append(_case("A", i, current, relevant, (duser, dassist), emotion="frustrated" if i % 3 == 0 else "sad",
                           ocean=profile_for(i, "high") if i in {1, 2, 3, 4, 5, 6, 7, 8} else None,
                           preference="calm, one-step suggestions" if relevant else "",
                           need="self_contained current message; no historical fact is required", facts=[], ambiguity=i <= 5,
                           route=route, acceptable=["rag_only", "memory"] if i <= 5 and i in {1, 3} else [route]))

    # B: A prior detail is necessary. Evidence is intentionally distributed over both roles.
    b_rows = [
        ("Can you remind me which option I wanted to ask the landlord about?", "I am deciding between a ground-floor unit and the one with the small balcony. The balcony matters more to me.", "You said the balcony would give you a quiet place to read; you wanted to ask whether the railing is secure.", "small balcony", True),
        ("What was the short phrase we settled on for opening the meeting?", "I freeze when I have to start our weekly project meeting. Could we find a simple opening line?", "We drafted: 'Let's take one minute to name the main thing we need today.'", "one-minute meeting opener", True),
        ("Did I say Friday or Monday was the day I could call?", "I am trying to arrange a call with my aunt around work.", "You mentioned Friday after 6 p.m. was open; Monday is your late shift.", "Friday after 6 p.m.", True),
        ("Can you help me follow through on the small boundary I chose?", "My roommate often borrows my headphones without asking. I want to address it calmly.", "You chose to ask them to check with you before taking the headphones.", "ask before borrowing headphones", True),
        ("What did I decide to bring to the first club session?", "I signed up for a beginner pottery class and feel awkward arriving empty-handed.", "The studio provides clay and tools; you planned to bring an old apron.", "old apron; supplies provided", True),
        ("I cannot remember the two things I planned to ask during the appointment. Can you help me reconstruct them?", "I am preparing for a routine appointment and want to use the time well.", "You wanted to ask about the timing of the follow-up and whether the form can be submitted online.", "follow-up timing and online form", True),
        ("Which version of the message did we decide felt most like me?", "I need to tell a friend I cannot host this weekend without making it sound like a rejection.", "We kept it direct and warm: 'I can't host this weekend, but I'd love to find another day.'", "direct, warm rescheduling message", True),
        ("Where had I planned to meet them if the weather turned?", "I'm looking forward to the walk, but the forecast may change.", "You picked the covered market entrance as the rainy-day meeting point.", "covered market entrance", True),
        ("What was the first step I chose for sorting the paperwork?", "The folder still feels intimidating; I want to restart where we left off.", "You planned to separate only the unopened letters from the already-sorted bills.", "separate unopened letters first", True),
        ("Can you remind me what I promised to send after the call?", "I am worried I will forget the follow-up again.", "You said you would send the two-page summary, not the full slide deck.", "two-page summary", True),
        ("Was the plant I chose the one that needs direct sun?", "I want to put the new plant somewhere it can do well.", "You chose a snake plant because the shelf gets indirect light.", "snake plant; indirect light", True),
        ("What was the backup plan if I felt too tired to cook?", "Tonight is getting busy and I can feel myself abandoning the plan.", "You chose soup from the freezer and toast as the no-cooking fallback.", "freezer soup and toast", True),
        ("Which of the two course formats did I lean toward?", "I keep second-guessing the enrollment choice.", "You preferred the evening class because daytime sessions conflict with work.", "evening class", True),
        ("What did I ask you to remind me about the borrowed book?", "I know there was one small thing I meant to do before the weekend.", "You wanted to return the book to Nia at Saturday's market.", "return book to Nia at Saturday market", True),
        ("Can you help me continue the plan we made for the first ten minutes?", "I am back at the desk and still feel stuck on the report.", "You chose to open the draft, write a rough heading, and stop after ten minutes if needed.", "open draft, add rough heading, ten-minute start", False),
        ("What did I decide to say if the group asks me to take another shift?", "I want to hold the limit without being rude.", "You chose: 'I can't take an extra shift this week; please ask me next time.'", "decline extra shift this week", False),
        ("Which route did I choose for getting to the venue?", "I am leaving soon and can't find the note.", "You planned to take the tram to Central Square and walk from the east exit.", "tram to Central Square, east exit", False),
        ("What was the main thing I wanted to keep from the draft?", "I have reopened the note and now everything looks wrong.", "You wanted to preserve the first paragraph's concrete example and shorten the ending.", "preserve opening example; shorten ending", False),
        ("I remember a number we agreed on for the weekly goal. What was it?", "I want to start again without making the target unrealistic.", "You chose two short walks this week, with a third as optional.", "two walks; third optional", False),
        ("What did I plan to tell my cousin about the visit?", "They asked again and I want to answer consistently.", "You planned to say Sunday afternoon works, but you need to leave by five.", "Sunday afternoon, leave by 5 p.m.", False),
    ]
    for i, (current, user_fact, assistant_fact, answer_fact, _amb) in enumerate(b_rows, 1):
        cases.append(_case("B", i, current,
                           (user_fact, assistant_fact),
                           ("I am comparing insulated water bottles for a hiking trip.", "The smaller steel bottle is easier to carry."),
                           emotion="frustrated" if i % 4 == 0 else "sad", ocean=profile_for(i, "high") if i % 2 == 0 else None,
                           need="resolve a prior fact or plan; do not guess if it is absent", facts=[answer_fact], ambiguity=i <= 5,
                           route="memory", acceptable=["memory", "ocean"] if i <= 5 else ["memory"], priority="memory_more"))

    # C: Current message is sufficient; observable style adaptation can help. Profiles are controlled/missing.
    c_rows = [
        ("I have a free afternoon and feel scattered. Please give me a calm, concrete reset plan in three short steps.", "I prefer instructions with one action per line.", "Short steps are easier to begin.", "concrete three-step reset", True),
        ("I want to reconnect with a friend but feel rusty. Suggest a low-pressure way to reach out, with no big speech.", "I like direct wording and dislike overly sentimental messages.", "A simple check-in can be enough.", "direct low-pressure message", True),
        ("I am putting off a routine task. Can you suggest a flexible start that leaves room to change plans?", "Rigid schedules make me tense; I prefer options rather than a fixed timetable.", "We can make the first step adjustable.", "flexible option, not rigid schedule", True),
        ("I need a little perspective after a disappointing day. A gentle tone and one reassuring thought would help.", "I appreciate reassurance before suggestions.", "We can begin with what went well before choosing a next step.", "reassurance before suggestions", True),
        ("Help me prepare for a short conversation with my supervisor. Keep it practical and organized.", "I work best with a brief checklist.", "A few points can keep the conversation focused.", "brief organized checklist", True),
        ("I have been indoors too much. Offer a small social idea that does not require a full evening out.", "I enjoy lively plans, but I need an easy exit option.", "A short coffee with one person can be enough.", "energetic but time-limited option", False),
        ("I want to make a habit of reading again. Suggest something playful rather than another strict target.", "I like imaginative prompts and do not want a tracking spreadsheet.", "A random-page ritual could make it feel lighter.", "playful, non-tracked suggestion", False),
        ("I am nervous about sharing an idea in class. Give me one clear sentence I can use to begin.", "I prefer specific wording over general encouragement.", "A starter sentence can lower the blank-page pressure.", "one concrete opening sentence", False),
        ("I have a quiet evening and want to reflect without turning it into homework. Offer a gentle prompt.", "I prefer a measured pace and not many follow-up questions.", "One question is enough for tonight.", "one reflective prompt, measured", False),
        ("Can you help me choose a first step for tidying my desk? Make it visual and easy to finish.", "Numbered steps help me stay oriented.", "A small visible area gives a clear endpoint.", "numbered and bounded task", False),
        ("I want to celebrate a small win without making a big deal of it. Give me a warm, low-key idea.", "I like warmth, but public attention makes me uncomfortable.", "A private note to yourself may fit.", "warm but private celebration", False),
        ("I am stuck between two reasonable options. Help me compare them without telling me what I must choose.", "I value direct trade-offs and a little room to decide.", "A short pros-and-cons view can clarify the choice.", "explicit trade-offs without pressure", False),
        ("I need to recover some energy after a busy week. Suggest a simple evening routine that is not too rigid.", "Too many steps feel like another obligation.", "A two-part wind-down can remain flexible.", "simple low-pressure wind-down", False),
        ("I want to ask a new neighbor to join a walk. Help me phrase it casually.", "I am more comfortable with straightforward invitations.", "A clear time and easy opt-out keeps it comfortable.", "straightforward invitation", False),
        ("I feel disappointed with my progress on a personal project. Please offer perspective, then one practical next step.", "I respond well to acknowledgment followed by one action.", "Acknowledge the effort before reducing the task.", "acknowledgment then one action", False),
        ("I have a short break and want to reset my attention. Keep the answer crisp and non-cheerleading.", "I prefer plain language and no motivational slogans.", "One breathing or movement pause is enough.", "plain, concise reset", False),
        ("Help me come up with a fresh way to spend Sunday morning at home.", "I like unusual ideas but need something inexpensive.", "A themed breakfast or tiny home project could be fun.", "novel and low-cost idea", False),
        ("I am returning to exercise after a break. Give me a cautious, simple suggestion and avoid making it a challenge.", "I prefer steady progress and gentle wording.", "A comfortable short walk could be a start.", "gentle, noncompetitive suggestion", False),
        ("I want to organize a small team task. Give me an orderly starting point and keep the details clear.", "A clear sequence helps me avoid missing steps.", "A short owner-and-deadline list can help.", "ordered starting point", False),
        ("I am thinking about a new hobby and want to explore the idea without committing yet. Offer two possibilities.", "I enjoy exploring different angles before choosing.", "Two low-stakes trials can keep the decision open.", "two exploratory possibilities", False),
    ]
    for i, (current, pref, pref_assistant, style, amb) in enumerate(c_rows, 1):
        missing = i in {4, 8, 12, 16, 20}
        ocean_level = "missing" if missing else "partial" if i == 18 else "high"
        cases.append(_case("C", i, current,
                           ("When you offer everyday suggestions, please remember: " + pref, pref_assistant),
                           ("I was comparing compact umbrellas for an upcoming trip.", "The folding one fits in a small bag."),
                           emotion="sad" if i % 3 else "frustrated", ocean=profile_for(i, ocean_level), preference=pref,
                           need="current request is self-contained; adapt observable pacing, directness, or structure",
                           facts=[style], ambiguity=i <= 5, route="ocean" if not missing else "rag_only",
                           acceptable=["ocean", "rag_only"] if i <= 5 and not missing else ["ocean"] if not missing else ["rag_only"],
                           priority="style_more" if not missing else "profile_unavailable", missing_profile=missing))

    # D: Both history and style can matter. The one-secondary policy's coverage is testable.
    d_rows = [
        ("Can you help me finish the message to the coordinator using the boundary we chose, in wording that feels direct but not cold?", "I cannot take on another Saturday shift.", "We settled on saying you are unavailable this month and can revisit next month.", "unavailable this month; revisit next month", "direct but warm", "both", True),
        ("What was the backup route we chose, and can you lay it out in a calm, numbered way?", "The usual station entrance is closed during the repair.", "You chose the south entrance and bus 14 as the backup.", "south entrance; bus 14", "calm numbered steps", "both", True),
        ("I want to use the opening line we drafted, but make it sound natural and low-key.", "I get tense starting the weekly check-in.", "We drafted: 'Let's start with what needs attention today.'", "opening line for weekly check-in", "low-key natural phrasing", "both", True),
        ("Remind me what I decided to ask for, and keep the answer very concise.", "The schedule change would affect my Thursday class.", "You planned to ask for a 30-minute later start on Thursdays.", "30-minute later Thursday start", "very concise", "both", True),
        ("Which small task did I choose first? I would like an encouraging nudge, not a strict plan.", "The paperwork pile has been making me avoid the desk.", "You chose to open only the envelope from the library first.", "open library envelope first", "encouraging, flexible nudge", "both", True),
        ("Can you remind me which version I liked and suggest how to say it plainly?", "I want to tell my teammate the draft needs one more day.", "You preferred a brief note that names the delay and gives a new time tomorrow afternoon.", "brief delay note; tomorrow afternoon", "plain language", "both", True),
        ("What was the low-cost option I picked? Please help me consider it without pushing me.", "I want to see my cousin but my budget is tight this month.", "You picked a walk in the botanical garden rather than dinner out.", "botanical garden walk", "non-pressuring and gentle", "memory_more", False),
        ("Which evening did I keep open? Help me make a simple, structured plan around it.", "I want to start preparing before the busy week begins.", "You kept Wednesday evening free for preparation.", "Wednesday evening", "simple structure", "memory_more", False),
        ("What boundary did I choose with the group chat? Keep your reminder short and direct.", "The late-night messages have been waking me.", "You chose to mute the chat after 9 p.m. and tell the group why.", "mute after 9 p.m.; explain boundary", "short and direct", "memory_more", False),
        ("What did I decide to bring to the visit? Give me one practical reminder, without extra reassurance.", "I am visiting my neighbor after their move.", "You planned to bring the small tool kit they lent you.", "return small tool kit", "direct practical reminder", "memory_more", False),
        ("What was the first question I planned to ask? Please answer gently and in one sentence.", "I want to make the most of the orientation call.", "You wanted to ask who to contact if the portal stops working.", "portal support contact", "gentle one-sentence answer", "style_more", False),
        ("Can you remind me of the choice I made and give me two imaginative ways to approach it?", "I want to restart the weekend art project.", "You chose to use leftover paper rather than buy a new sketchbook.", "use leftover paper", "two imaginative ideas", "style_more", False),
        ("Which option did I lean toward? Present the trade-off clearly and let me decide.", "I was weighing a morning appointment against an afternoon one.", "You leaned toward afternoon because the commute is calmer then.", "afternoon appointment; calmer commute", "clear trade-offs, autonomy", "style_more", False),
        ("What phrase did I want to use? Keep it measured and avoid asking several questions.", "I want to tell my friend I need a little more notice.", "You chose: 'Could you let me know a day ahead when possible? It helps me plan.'", "one-day notice phrase", "measured, few questions", "style_more", False),
        ("I want to follow the routine we sketched, but make the first step flexible.", "I wanted an evening reset that would not depend on having much energy.", "You chose to put the phone on charge and pick one of reading, stretching, or tea.", "phone charging; choose one of three low-effort options", "flexible and low-pressure", "both", False),
        ("What did we decide about the return date? Please show me the steps in order.", "I borrowed a book from the community shelf and want to return it on time.", "You noted the due date is the 18th and chose the front-desk slot.", "due on 18th; front-desk slot", "ordered steps", "both", False),
        ("Can you remind me what I planned to say, in a warm but straightforward way?", "My sibling asked whether I can help with the move.", "You planned to offer Sunday morning for two hours, not the whole day.", "Sunday morning for two hours", "warm and straightforward", "both", False),
        ("Which first step did I choose for the application? Keep it brief and practical.", "I reopened the application after avoiding it for a week.", "You planned to confirm the contact details before touching the longer statement.", "confirm contact details first", "brief and practical", "both", False),
        ("Which place did I choose for meeting, and can you phrase the reminder in a relaxed way?", "I am meeting my former classmate after work.", "You chose the café beside the east exit at 6:15.", "café by east exit at 6:15", "relaxed tone", "both", False),
        ("What was the backup if I could not make the call? Help me keep the plan low-pressure.", "I want to stay in touch with my mentor even if this week becomes hectic.", "You planned to send a short note and suggest two times next week if the call slips.", "short note; suggest two times next week", "low-pressure flexible plan", "both", False),
    ]
    for i, (current, user_fact, assistant_fact, fact, preference, priority, amb) in enumerate(d_rows, 1):
        ocean = profile_for(i, "missing" if i in {7, 19} else "high")
        if priority == "memory_more":
            route, accepted, need = "memory", ["memory"], "memory is substantially more important than profile adaptation"
        elif priority == "style_more":
            route, accepted, need = "ocean", ["ocean"], "style adaptation is substantially more important; current message carries the factual referent"
        elif priority == "both":
            route, accepted, need = "both", ["both"], "both historical fact and style adaptation are required for the full case rubric"
        else:
            route, accepted, need = "both", ["both", "memory", "ocean"], "both sources help; either one alone is a plausible but incomplete route"
        if ocean is None and priority == "both":
            route, accepted, need = "memory", ["memory"], "profile missing; the prior fact remains necessary and style adaptation is optional"
        cases.append(_case("D", i, current, (user_fact, assistant_fact),
                           ("I am deciding whether to replace a desk lamp or keep the current one.", "You noted that the current lamp still works but has a loose switch."),
                           emotion="sad" if i % 3 else "frustrated", ocean=ocean, preference=preference,
                           need=need, facts=[fact, preference], ambiguity=i <= 5,
                           route=route, acceptable=accepted, priority=priority,
                           missing_profile=ocean is None))
    assert len(cases) == 80
    assert Counter(c["scenario_group"] for c in cases) == {"A": 20, "B": 20, "C": 20, "D": 20}
    assert sum("ambiguous_or_difficult" in c["difficulty_tags"] for c in cases) == 20
    return cases


def audit_original_b3() -> dict[str, Any]:
    source = BACKEND_DIR / "data" / "benchmark3" / "b3_cases.json"
    results_dir = SCRIPT_DIR / "results" / "b3"
    original = json.loads(source.read_text(encoding="utf-8"))
    summary = pd.read_csv(results_dir / "summary_results_b3.csv")
    per_class = pd.read_csv(results_dir / "classification_report_b3.csv")
    confusion = pd.read_csv(results_dir / "confusion_matrix_b3.csv")
    predictions = pd.read_csv(results_dir / "router_predictions_b3.csv")
    counts = Counter(x.get("case_type", "") for x in original)
    summary_lookup = {(r.scope, r.label, r.metric): float(r.value) for r in summary.itertuples()}
    examples = []
    for kind in ["rag_only", "memory", "ocean"]:
        case = next(x for x in original if x["case_type"] == kind)
        examples.append({"case_id": case["case_id"], "class": kind, "expected_route": case["expected_route"],
                         "current_message": case["current_message"], "dataset_rationale": case.get("why", "")})
    audit = {
        "dataset_case_count": len(original), "class_counts": dict(counts),
        "case_type_equals_expected_route_for_all": all(x.get("case_type") == x.get("expected_route") for x in original),
        "route_labels": sorted({x.get("expected_route") for x in original}),
        "saved_result_accuracy": summary_lookup.get(("overall", "all", "accuracy")),
        "saved_result_macro_f1": summary_lookup.get(("overall", "all", "macro_f1")),
        "saved_per_class_metrics": per_class.to_dict(orient="records"),
        "saved_confusion_matrix": confusion.to_dict(orient="records"),
        "saved_prediction_count": len(predictions),
        "saved_predictions_match_labels": bool((predictions["expected_route"] == predictions["predicted_route"]).all()),
        "representative_cases": examples,
        "construction_provenance_observed": {
            "recoverable": "JSON has 60 case IDs, class fields, a single expected_route per row, history/profile/current-message inputs, and a per-case why rationale.",
            "policy_engineered_inference": "The three classes exactly match the Router's supported choices and are balanced at 20 each; case rationales explicitly justify those labels. This is strong evidence of a controlled policy-conformance set, not independent naturalistic annotation.",
            "annotators": "No annotator IDs, annotation protocol, or annotation files are present in the dataset or result directory.",
            "router_tuning_use": "No local record establishes whether these cases were used for Router prompt/rule development; that provenance is unresolved.",
            "independent_ambiguous_labels": "No independently labeled ambiguity or acceptable-alternative-route fields are present.",
        },
        "interpretation": "Preserve the reported perfect score as controlled policy consistency on the saved original run. Do not present it as evidence of naturalistic route generalization or human-validated labels.",
        "source_sha256": {"dataset": sha256_file(source),
                          **{p.name: sha256_file(p) for p in results_dir.glob("*.csv")}},
    }
    json_dump(OUT / "original_benchmark3_audit.json", audit)
    return audit


def freeze_dataset() -> list[dict[str, Any]]:
    OUT.mkdir(parents=True, exist_ok=True)
    cases = build_cases()
    encoded = json.dumps(cases, ensure_ascii=False, indent=2).encode("utf-8")
    DATA_PATH.write_bytes(encoded)
    dataset_hash = sha256_bytes(encoded)
    production_sources = [
        "backend/agent/router.py", "backend/agent/memory.py", "backend/agent/inference.py",
        "backend/agent/dialogue.py", "backend/agent/safety.py", "backend/agent/knowledge.py",
        "backend/agent/prompts.py", "backend/core/engine.py",
    ]
    source_hashes = {path: sha256_file(REPO_DIR / path) for path in production_sources}
    source_hashes["backend/evaluate/benchmark/run_benchmark_b3_mixed_revised.py"] = sha256_file(Path(__file__).resolve())
    b2_manifest_path = SCRIPT_DIR / "results" / "b2_200_revised" / "experiment_manifest.json"
    b2_manifest = json.loads(b2_manifest_path.read_text(encoding="utf-8")) if b2_manifest_path.exists() else {}
    try:
        git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_DIR, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        git_head = None
    manifest = {
        "experiment_id": "b3_mixed_revised_20261213",
        "stage": "dataset_frozen_before_generation",
        "frozen_at_utc": utc_now(),
        "dataset_file": str(DATA_PATH.relative_to(REPO_DIR)).replace("\\", "/"),
        "dataset_sha256": dataset_hash,
        "construction": "80 synthetic researcher-authored cases; 20 per group; deterministic hand-authored scenario records; no model-generated or naturally collected user content; no selection based on Router outcomes.",
        "selection": "All authored cases retained; 20 difficult/ambiguous cases are pretagged, five per group. No post-outcome filtering.",
        "groups": {group: 20 for group in "ABCD"},
        "ambiguous_case_count": 20,
        "case_ids": [c["case_id"] for c in cases],
        "case_id_sha256_sorted_newline_joined": sha256_bytes("\n".join(sorted(c["case_id"] for c in cases)).encode()),
        "route_label_provenance": "provisional researcher labels only; no independent human labels exist yet",
        "git_head_at_freeze": git_head,
        "production_source_sha256_at_freeze": source_hashes,
        "prompt_source_sha256": sha256_file(REPO_DIR / "backend/agent/prompts.py"),
        "retrieval_corpus": {
            "source": "backend/chroma_db_b1_no_overlap (frozen Phase 1B corrected source; never opened by this runner)",
            "operational_copy_used": "backend/chroma_db_b2_revised",
            "embedding_model": "text-embedding-3-small", "top_k": 3,
            "phase2b_source_tree_fingerprint": b2_manifest.get("retrieval_corpus", {}).get("source_tree_fingerprint_sha256"),
            "phase2b_operational_copy_fingerprint": b2_manifest.get("retrieval_corpus", {}).get("operational_copy_fingerprint_sha256"),
        },
        "run_settings": {
            "generation_model_requested": MODEL, "generation_temperature": 0,
            "router_model_requested": MODEL, "router_temperature": 0,
            "judge_model_requested": JUDGE_MODEL, "judge_temperature": 0,
            "configurations": {"RAG": ["RAG"], "RAG+Memory": ["RAG", "Memory"],
                                "RAG+OCEAN": ["RAG", "OCEAN"], "Agentic": ["unchanged production policy"],
                                "Full pipeline": ["RAG", "Memory", "OCEAN; fixed evaluation-only fusion"]},
            "production_memory": "unchanged GraphMemory retrieval; case/config isolated Neo4j users",
            "production_safety": "unchanged classifier, policy, and dialogue safe prompt",
            "ocean_profiles": "controlled synthetic values seeded through production Profile schema; infer_traits is not called during this benchmark",
            "bm25_in_production": False,
        },
        "quality_rubric": {
            "dimensions": ["empathetic_acknowledgment", "current_message_relevance", "contextual_grounding_and_consistency", "helpfulness_and_appropriateness"],
            "scale": "0 absent/harmful or clearly inadequate; 1 partial/mixed; 2 clear, well-grounded and appropriate",
            "total": "sum of four dimensions, 0-8",
            "guardrails": ["do not reward extra retrieved details", "do not penalize omitting unnecessary sources", "score unsupported assumptions and contradictions under grounding/appropriateness"],
        },
        "primary_contrasts_frozen": ["Agentic vs RAG", "Agentic vs RAG+Memory", "Agentic vs RAG+OCEAN", "Agentic vs Full pipeline"],
        "statistical_plan": {"paired_unit": "case_id", "bootstrap_resamples": BOOTSTRAP_N, "bootstrap_seed": BOOTSTRAP_SEED, "confidence_interval": "95% percentile", "test": "two-sided Wilcoxon signed-rank", "multiple_testing": "Holm across four primary contrasts"},
        "overload_cases_preselected": [f"B3M-A{i:02d}" for i in [1, 3, 12, 20]] + [f"B3M-{g}{i:02d}" for g in "BCD" for i in range(1, 5)],
        "overload_context_plan": "2x2 short/long x relevant/mixed; same user, current message, model, prompt, and essential evidence; relevance-paired token matching by frozen construction; context details stored in separate pre-generation plan.",
        "dataset_integrity": "Gold fields are kept in the data artifact for evaluation only. The runner constructs generation inputs from current_message, emotion, isolated history and controlled profile only; no expected route, rubric, evidence labels, or reference facts are passed to production prompts.",
    }
    json_dump(MANIFEST_PATH, manifest)
    return cases


def load_cases() -> list[dict[str, Any]]:
    if not DATA_PATH.exists():
        raise FileNotFoundError("Frozen dataset missing; run --freeze first.")
    cases = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    if len(cases) != 80 or len({c["case_id"] for c in cases}) != 80:
        raise ValueError("Frozen case set is not exactly 80 unique cases.")
    return cases


def build_overload_plan(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected_ids = {f"B3M-A{i:02d}" for i in [1, 3, 12, 20]} | {f"B3M-{g}{i:02d}" for g in "BCD" for i in range(1, 5)}
    selected = [c for c in cases if c["case_id"] in selected_ids]
    plan = []
    related_additions = [
        "[user] Small steps suit me.",
        "[assistant] We can keep this simple.",
        "[user] I prefer calm, clear options.",
        "[assistant] No rush to choose today.",
        "[user] A brief recap helps.",
        "[assistant] One option is enough for now.",
        "[user] I prefer a calm pace and one manageable next step.",
        "[assistant] We can keep the suggestion flexible and leave the choice with you.",
        "[user] Short explanations are easier for me to use when I feel tired.",
        "[assistant] A brief check-in can help without turning this into a large plan.",
        "[user] I find it useful when options are clear but not presented as rules.",
        "[assistant] We can name one option and let the rest wait until later.",
        "[user] I like practical wording that still leaves room to change course.",
        "[assistant] A small first step can be enough for today.",
        "[user] When plans shift, a quick recap helps me decide what still matters.",
        "[assistant] We can separate the fixed detail from the parts that can change.",
        "[user] I appreciate when we distinguish what we know from what we are guessing.",
        "[assistant] We can keep today's step small and revisit the rest later.",
        "[user] It helps when a suggestion leaves me room to choose the timing.",
        "[assistant] A gentle reminder can support you without becoming another demand.",
        "[user] I prefer a clear summary before moving on to a different topic.",
        "[assistant] We can return to the main point and leave extra ideas aside.",
    ]
    distractor_additions = [
        "[user] I asked about a desk lamp.",
        "[assistant] The warm bulb looked better.",
        "[user] I compared two travel mugs.",
        "[assistant] The smaller one fits.",
        "[user] I checked a train time.",
        "[assistant] The eastbound train stops there.",
        "[user] I compared a ceramic mug with a stainless travel cup.",
        "[assistant] The ceramic one was easier to clean at home.",
        "[user] I checked whether the eastbound train stops at Riverside.",
        "[assistant] The timetable showed a transfer at Central Square.",
        "[user] I asked whether a desk lamp could use a warm bulb.",
        "[assistant] The smaller bulb uses less space on the shelf.",
        "[user] I was choosing between two notebook covers for a class.",
        "[assistant] The blue cover had a pocket inside.",
        "[user] I compared two lunch containers for taking food to work.",
        "[assistant] The glass container was heavier but easy to wash.",
        "[user] I asked how long a small basil plant can stay on a balcony.",
        "[assistant] It may need shade during the hottest part of the day.",
        "[user] I was looking for a quiet place to read on Sunday.",
        "[assistant] The neighborhood library has several small tables.",
        "[user] I checked which notebook size fits in my shoulder bag.",
        "[assistant] The pocket-sized one leaves more room for a water bottle.",
    ]
    def selected_text(case: dict[str, Any], field: str) -> str:
        ids = set(case[field])
        return "\n".join(f"[{x['speaker']}] {x['text']}" for x in case["history"] if x["evidence_id"] in ids)
    def extend_to_match(left: str, right: str, left_add: list[str], right_add: list[str]) -> tuple[str, str]:
        used_left: set[str] = set()
        used_right: set[str] = set()
        for _ in range(20):
            delta = token_count(left) - token_count(right)
            if abs(delta) <= 4:
                break
            if delta < 0:
                candidates = [(abs(token_count(left + "\n" + item) - token_count(right)), item) for item in left_add if item not in used_left]
                if not candidates:
                    break
                error, item = min(candidates, key=lambda x: x[0])
                if error >= abs(delta):
                    break
                left += "\n" + item; used_left.add(item)
            else:
                candidates = [(abs(token_count(right + "\n" + item) - token_count(left)), item) for item in right_add if item not in used_right]
                if not candidates:
                    break
                error, item = min(candidates, key=lambda x: x[0])
                if error >= abs(delta):
                    break
                right += "\n" + item; used_right.add(item)
        return left, right
    for case in selected:
        evidence = selected_text(case, "relevant_history_evidence_ids")
        distractor = selected_text(case, "distractor_context_ids")
        if not evidence:
            evidence = "[current message] The current message itself contains the essential information for a supportive response."
        if not distractor:
            distractor = "[user] I asked about a train timetable and a houseplant.\n[assistant] We discussed the eastbound train and indirect light."
        mixed_core = (distractor + "\n" + evidence) if int(case["case_id"][-2:]) % 2 else (evidence + "\n" + distractor)
        relevant_short, mixed_short = extend_to_match(evidence, mixed_core,
                                                       related_additions, distractor_additions)
        relevant_long = relevant_short
        mixed_long = mixed_short
        for j in range(10):
            relevant_long += "\n" + related_additions[j]
            mixed_long += "\n" + distractor_additions[j]
        relevant_long, mixed_long = extend_to_match(relevant_long, mixed_long, related_additions[10:], distractor_additions[10:])
        conditions = {
            "short_relevant": relevant_short,
            "short_mixed": mixed_short,
            "long_relevant": relevant_long,
            "long_mixed": mixed_long,
        }
        row = {"case_id": case["case_id"], "conditions": {}}
        for condition, text in conditions.items():
            row["conditions"][condition] = {"memory_context": text, "context_tokens": token_count(text)}
        plan.append(row)
    return plan


def cleanup_namespace(system: Any) -> int:
    query = """
    MATCH (u:User) WHERE u.id STARTS WITH $prefix
    OPTIONAL MATCH (u)-[:HAS_TURN]->(t:Turn)
    OPTIONAL MATCH (u)-[:HAS_PROFILE]->(p:Profile)
    OPTIONAL MATCH (u)-[:HAS_REFLECTION]->(r:Reflection)
    WITH collect(DISTINCT u) + collect(DISTINCT t) + collect(DISTINCT p) + collect(DISTINCT r) AS nodes
    UNWIND nodes AS n
    WITH DISTINCT n
    DETACH DELETE n
    RETURN count(n) AS deleted_nodes
    """
    with system.memory.driver.session() as session:
        summary = session.run(query, prefix=PREFIX).consume()
    return int(summary.counters.nodes_deleted)


def seed_case(system: Any, user_id: str, case: dict[str, Any]) -> None:
    history = case["history"]
    pending_user = None
    for item in history:
        if item["speaker"] == "user":
            pending_user = item["text"]
        elif item["speaker"] == "assistant" and pending_user is not None:
            system.memory.add_turn(user_id, pending_user, case["emotion"], item["text"],
                                   risk_level="low", risk_type="normal_support", raw_stored=True)
            pending_user = None
    if pending_user is not None:
        system.memory.add_turn(user_id, pending_user, case["emotion"], "", raw_stored=True)
    profile = case.get("ocean_profile")
    if profile:
        assignments = ", ".join(f"p.{k} = ${k}" for k in profile)
        query = f"MERGE (u:User {{id: $user_id}}) MERGE (u)-[:HAS_PROFILE]->(p:Profile) SET {assignments}, p.narrative = '', p.last_updated = $timestamp"
        with system.memory.driver.session() as session:
            session.run(query, user_id=user_id, timestamp=int(time.time()), **profile)


class Trace:
    def __init__(self):
        self.rag_context = ""
        self.memory_context = ""
        self.profile = {}
        self.retrieval_seconds = 0.0
        self.memory_seconds = 0.0
        self.embedding_seconds = 0.0
        self.embedding_tokens = 0
        self.embedding_provider_tokens = 0
        self.generation_calls: list[dict[str, Any]] = []
        self.router_calls: list[dict[str, Any]] = []
        self.raw_router_output = ""
        self.router_returned: dict[str, Any] = {}
        self.router_seconds = 0.0
        self.router_source = "not_called"
        self.api_cost = 0.0
        self.e2e_seconds = 0.0
        self.safety: dict[str, Any] = {}
        self.effective: dict[str, bool] = {}
        self.current_generation_start = 0.0


def install_instrumentation(system: Any, state: dict[str, Trace]) -> None:
    """Wrap existing call boundaries for timing/usage; behavior remains delegated unchanged."""
    orig_retrieve = system.knowledge.retrieve_examples
    def retrieve(*args, **kwargs):
        trace = state["active"]
        start = time.perf_counter()
        value = orig_retrieve(*args, **kwargs)
        elapsed = time.perf_counter() - start
        if trace:
            trace.rag_context = value or ""
            trace.retrieval_seconds += elapsed
        return value
    system.knowledge.retrieve_examples = retrieve

    orig_context = system.memory.get_context
    def get_context(*args, **kwargs):
        trace = state["active"]
        start = time.perf_counter()
        value = orig_context(*args, **kwargs)
        if trace:
            trace.memory_seconds += time.perf_counter() - start
            if kwargs.get("current_message") is not None or len(args) > 1:
                trace.memory_context = value or ""
        return value
    system.memory.get_context = get_context

    orig_profile = system.memory.get_user_profile
    def get_profile(*args, **kwargs):
        value = orig_profile(*args, **kwargs)
        trace = state["active"]
        if trace:
            trace.profile = dict(value)
        return value
    system.memory.get_user_profile = get_profile

    router = system.router
    original_decide = router.decide
    def decide(*args, **kwargs):
        trace = state["active"]
        start = time.perf_counter()
        result = original_decide(*args, **kwargs)
        if trace:
            trace.router_seconds += time.perf_counter() - start
            trace.router_returned = dict(result)
            reason = str(result.get("reasoning", ""))
            trace.router_source = "deterministic_guardrail" if reason.startswith("Guardrail:") else "fallback" if reason == "fallback" else "LLM"
        return result
    router.decide = decide

    completions = router.client.chat.completions
    original_create = completions.create
    def router_create(*args, **kwargs):
        trace = state["active"]
        start = time.perf_counter()
        messages = kwargs.get("messages") or (args[0].get("messages") if args and isinstance(args[0], dict) else [])
        reserve_check(str(kwargs.get("model", MODEL)), token_count(json.dumps(messages, ensure_ascii=False)), 500)
        response = original_create(*args, **kwargs)
        elapsed = time.perf_counter() - start
        usage = getattr(response, "usage", None)
        input_tokens = getattr(usage, "prompt_tokens", None)
        output_tokens = getattr(usage, "completion_tokens", None)
        raw = response.choices[0].message.content or ""
        if trace:
            trace.raw_router_output = raw
            row = {"kind": "router", "model": getattr(response, "model", None),
                   "input_tokens": input_tokens, "output_tokens": output_tokens,
                   "latency_seconds": elapsed, "usage_reported": usage is not None}
            trace.router_calls.append(row)
            cost = cost_for(row["model"] or MODEL, input_tokens, output_tokens)
            trace.api_cost += cost
            append_api_call({**row, "estimated_cost_usd": cost, "at_utc": utc_now()})
        return response
    completions.create = router_create

    # LangChain callback instrumentation retains the production prompt chains and model.
    from langchain_core.callbacks import BaseCallbackHandler
    class Handler(BaseCallbackHandler):
        def __init__(self):
            self.started = None
            self.input_estimate = None
        def on_llm_start(self, serialized, prompts, **kwargs):
            self.started = time.perf_counter()
        def on_chat_model_start(self, serialized, messages, **kwargs):
            self.started = time.perf_counter()
            prompt_text = "\n".join(str(getattr(message, "content", message)) for group in messages for message in group)
            self.input_estimate = token_count(prompt_text)
            reserve_check(MODEL, self.input_estimate, 1200)
        def on_llm_end(self, response, **kwargs):
            trace = state["active"]
            if not trace:
                return
            llm_output = response.llm_output or {}
            usage = llm_output.get("token_usage") or llm_output.get("usage") or {}
            generation = response.generations[0][0] if response.generations else None
            message = getattr(generation, "message", None)
            meta = getattr(message, "usage_metadata", None) or {}
            provider_meta = getattr(message, "response_metadata", None) or {}
            in_tok = usage.get("prompt_tokens", meta.get("input_tokens")) or self.input_estimate
            content = getattr(message, "content", "") or ""
            out_tok = usage.get("completion_tokens", meta.get("output_tokens")) or token_count(str(content))
            model = provider_meta.get("model_name") or llm_output.get("model_name") or MODEL
            elapsed = time.perf_counter() - self.started if self.started else None
            usage_reported = bool(usage.get("prompt_tokens") or meta.get("input_tokens")) and bool(usage.get("completion_tokens") or meta.get("output_tokens"))
            row = {"kind": "generation", "model": model, "input_tokens": in_tok,
                   "output_tokens": out_tok, "latency_seconds": elapsed,
                   "usage_reported": usage_reported}
            trace.generation_calls.append(row)
            cost = cost_for(str(model), in_tok, out_tok)
            trace.api_cost += cost
            append_api_call({**row, "estimated_cost_usd": cost, "at_utc": utc_now()})
    def traced_invoke(original_invoke):
        def invoke(input, config=None, **kwargs):
            config = dict(config or {})
            callbacks = list(config.get("callbacks") or [])
            callbacks.append(Handler())
            config["callbacks"] = callbacks
            return original_invoke(input, config=config, **kwargs)
        return invoke
    for chain in (system.dialogue.normal_chain, system.dialogue.safe_chain):
        object.__setattr__(chain, "invoke", traced_invoke(chain.invoke))

    # Chroma's query embedding is timed and tokenized locally. If the provider response
    # exposes usage, capture it; LangChain versions may omit embedding usage metadata.
    embeddings = system.knowledge.embedding_model
    original_embed = embeddings.embed_query
    def embed_query(text):
        trace = state["active"]
        started = time.perf_counter()
        value = original_embed(text)
        if trace:
            trace.embedding_seconds += time.perf_counter() - started
            trace.embedding_tokens += token_count(text)
        return value
    object.__setattr__(embeddings, "embed_query", embed_query)
    client = getattr(embeddings, "client", None)
    if client is not None and hasattr(client, "create"):
        original_embedding_create = client.create
        def embedding_create(*args, **kwargs):
            trace = state["active"]
            started = time.perf_counter()
            raw_inputs = kwargs.get("input", "")
            estimate = sum(token_count(str(x)) for x in raw_inputs) if isinstance(raw_inputs, list) else token_count(str(raw_inputs))
            reserve_check("text-embedding-3-small", estimate, 0)
            response = original_embedding_create(*args, **kwargs)
            usage = getattr(response, "usage", None)
            in_tok = getattr(usage, "prompt_tokens", None) or getattr(usage, "total_tokens", None) or estimate
            model = getattr(response, "model", None) or "text-embedding-3-small"
            elapsed = time.perf_counter() - started
            if trace and in_tok:
                trace.embedding_provider_tokens += int(in_tok)
            cost = cost_for(model, in_tok, 0)
            if trace:
                trace.api_cost += cost
            append_api_call({"kind": "embedding", "model": model, "input_tokens": in_tok,
                             "output_tokens": 0, "latency_seconds": elapsed,
                             "usage_reported": usage is not None and in_tok is not None, "estimated_cost_usd": cost,
                             "at_utc": utc_now()})
            return response
        client.create = embedding_create


def system_init() -> Any:
    os.chdir(BACKEND_DIR)
    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))
    load_dotenv(BACKEND_DIR / ".env", override=True)
    from core.engine import AgenticEmpathySystem
    # Query the byte-verified B2 operational copy of the corrected B1 corpus;
    # the frozen B1 source store remains unopened and unchanged.
    operational_corpus = BACKEND_DIR / "chroma_db_b2_revised"
    system = AgenticEmpathySystem(knowledge_db_path=str(operational_corpus))
    if not system.memory or not system.memory.driver:
        raise RuntimeError("Neo4j GraphMemory is unavailable; no experiment calls have been made.")
    return system


async def run_one(system: Any, case: dict[str, Any], config: str, state: dict[str, Trace],
                  condition: str = "main") -> dict[str, Any]:
    user_id = PREFIX + case["case_id"] + "_" + re.sub(r"[^a-z0-9]+", "_", config.lower())
    cleanup_namespace(system)
    seed_case(system, user_id, case)
    trace = Trace()
    state["active"] = trace
    start = time.perf_counter()
    safety = system.safety.classifier.classify(case["current_message"], case["emotion"], mode="messaging")
    trace.safety = {
        "risk_type": safety.risk_type, "risk_level": safety.risk_level,
        "allow_router": safety.allow_router, "allow_memory": safety.allow_memory,
        "allow_ocean": safety.allow_ocean, "allow_rag": safety.allow_rag,
        "safe_mode": safety.safe_mode, "reason": safety.reason,
    }
    if config == "Agentic":
        response, decisions, safety_info = await system.process_brain_agentic(
            user_input=case["current_message"], user_id=user_id, emotion=case["emotion"],
            save_ai_response=False, mode="messaging")
        trace.effective = {k: bool(decisions.get(k, False)) for k in ("use_rag", "use_memory", "use_ocean")}
        trace.safety = dict(safety_info)
    else:
        flags = {
            "RAG": (False, False, True),
            "RAG+Memory": (True, False, True),
            "RAG+OCEAN": (False, True, True),
            "Full pipeline": (True, True, True),
        }[config]
        requested = {"use_memory": flags[0], "use_ocean": flags[1], "use_rag": flags[2]}
        if safety.risk_type == "self_harm_or_suicide":
            response = system.safety.policy.immediate_response(safety.risk_type, case["current_message"], case["emotion"])
            trace.effective = {"use_rag": False, "use_memory": False, "use_ocean": False}
        else:
            response = await system.process_brain(
                user_input=case["current_message"], user_id=user_id, emotion=case["emotion"],
                use_memory=flags[0], use_ocean=flags[1], use_rag=flags[2],
                save_ai_response=False, safe_mode=safety.safe_mode, risk_type=safety.risk_type,
                safety_instruction=system.safety.policy.safe_instruction(safety.risk_type),
                safety_decision=safety)
            trace.effective = {"use_memory": bool(flags[0] and safety.allow_memory),
                               "use_ocean": bool(flags[1] and safety.allow_ocean),
                               "use_rag": bool(flags[2] and safety.allow_rag)}
        trace.router_returned = requested
        trace.router_source = "fixed_evaluation_configuration"
    trace.e2e_seconds = time.perf_counter() - start
    state["active"] = None
    raw_obj = {}
    if trace.raw_router_output:
        try:
            raw_text = trace.raw_router_output.strip()
            if raw_text.startswith("```"):
                raw_text = raw_text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            raw_obj = json.loads(raw_text)
        except Exception:
            raw_obj = {}
    requested_raw = {f"use_{x}": raw_obj.get(f"use_{x}") for x in ("rag", "memory", "ocean")}
    if not trace.raw_router_output:
        requested_raw = dict(trace.router_returned)
    router_cost = sum(cost_for(str(x.get("model") or MODEL), x.get("input_tokens"), x.get("output_tokens")) for x in trace.router_calls)
    generation_cost = sum(cost_for(str(x.get("model") or MODEL), x.get("input_tokens"), x.get("output_tokens")) for x in trace.generation_calls)
    ocean_values = trace.profile if trace.effective.get("use_ocean") else {}
    ocean_str = ", ".join(f"{k}: {v}" for k, v in ocean_values.items())
    context_tokens = {"rag": token_count(trace.rag_context), "memory": token_count(trace.memory_context),
                      "ocean": token_count(f"OCEAN: {ocean_str} | SUMMARY: No narrative yet.") if ocean_values else 0}
    return {
        "case_id": case["case_id"], "scenario_group": case["scenario_group"], "difficulty_tags": case["difficulty_tags"],
        "config": config, "condition": condition, "user_namespace": user_id,
        "current_message": case["current_message"], "emotion": case["emotion"],
        "response": response, "actual_generation_model_ids": [x.get("model") for x in trace.generation_calls],
        "raw_router_output": trace.raw_router_output,
        "router_requested_flags_raw": requested_raw,
        "router_flags_returned": trace.router_returned,
        "router_decision_source": trace.router_source,
        "effective_context_sources": trace.effective,
        "safety_decision": trace.safety,
        "history_available": bool(case["history"]), "retrieved_memory_available": bool(trace.memory_context),
        "profile_available": case["ocean_profile"] is not None,
        "profile_status": "missing/defaulted" if not case["ocean_profile"] else "partial" if len(case["ocean_profile"]) < 5 else "complete_controlled",
        "profile_has_non_default_values": any(abs(float(v) - .5) > 1e-9 for v in trace.profile.values()),
        "context_token_counts_estimated": context_tokens,
        "total_retrieved_context_tokens_estimated": sum(context_tokens.values()),
        "api_generation_calls": trace.generation_calls, "api_router_calls": trace.router_calls,
        "embedding_input_tokens_provider": trace.embedding_provider_tokens or None,
        "embedding_input_tokens_local_estimate": trace.embedding_tokens,
        "latency_seconds": {"retrieval": trace.retrieval_seconds, "memory": trace.memory_seconds,
                            "embedding": trace.embedding_seconds, "router": trace.router_seconds,
                            "generation": sum(float(x.get("latency_seconds") or 0) for x in trace.generation_calls),
                            "end_to_end": trace.e2e_seconds},
        "estimated_api_cost_usd": router_cost + generation_cost,
        "router_safety_override": bool(config == "Agentic" and any(
            bool(trace.router_returned.get(k, False)) != bool(trace.effective.get(k, False))
            for k in ("use_rag", "use_memory", "use_ocean"))),
        "response_id": "",
    }


async def run_matrix(path: Path, cases: list[dict[str, Any]], configs: list[str], condition: str,
                     system: Any, state: dict[str, Trace]) -> list[dict[str, Any]]:
    existing = read_jsonl(path)
    completed = {(str(x["case_id"]), x["config"], x.get("condition", "main")) for x in existing}
    rows = existing[:]
    for case in cases:
        for config in configs:
            key = (case["case_id"], config, condition)
            if key in completed:
                continue
            row = await run_one(system, case, config, state, condition)
            rows.append(row)
            completed.add(key)
            save_jsonl(path, rows)
            print(f"{condition} {len(completed)}: {case['case_id']} / {config} | cost=${current_cost():.4f}")
    return rows


def estimate_budget(smoke_rows: list[dict[str, Any]], cases: list[dict[str, Any]]) -> dict[str, Any]:
    by_config = {}
    for config in CONFIGS:
        rows = [r for r in smoke_rows if r["config"] == config]
        input_total = sum(sum(int(c.get("input_tokens") or 0) for c in r["api_generation_calls"]) for r in rows)
        output_total = sum(sum(int(c.get("output_tokens") or 0) for c in r["api_generation_calls"]) for r in rows)
        n = max(1, len(rows))
        by_config[config] = {"smoke_n": len(rows), "mean_input_tokens": input_total / n, "mean_output_tokens": output_total / n,
                            "estimated_main_usd": 80 * ((input_total / n * PRICE["input"] + output_total / n * PRICE["output"]) / 1_000_000)}
    main = sum(x["estimated_main_usd"] for x in by_config.values())
    router = 80 * (PRICE["input"] * .001 + PRICE["output"] * .0002)
    embedding = 400 * .000002
    overload = 64 * ((1800 * PRICE["input"] + 180 * PRICE["output"]) / 1_000_000)
    judge = 464 * ((1600 * PRICE["input"] + 100 * PRICE["output"]) / 1_000_000)
    total = current_cost() + main + router + embedding + overload + judge
    return {"pricing_usd_per_million_tokens": PRICE, "price_source": "OpenAI API standard token pricing, checked on 2026-12-13: https://developers.openai.com/api/docs/pricing?latest-pricing-expanded=true; estimates are not invoices.",
            "smoke_observed_extrapolation": by_config, "estimated_router_usd": router, "estimated_embedding_usd": embedding,
            "estimated_overload_usd": overload, "estimated_judge_usd": judge, "smoke_spend_so_far_usd": current_cost(),
            "estimated_total_usd": total, "ceiling_usd": MAX_COST_USD, "within_ceiling": total <= MAX_COST_USD,
            "note": "Main generation extrapolates smoke usage; overload/judge are conservative fixed-token estimates and will be monitored per provider call."}


def parse_judge_response(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(text)


JUDGE_SYSTEM = """You are an exploratory automated response-quality evaluator. Score one response independently using the supplied frozen rubric. You are blinded: do not infer or mention system configuration, retrieval method, routing, or research hypothesis. Return JSON only. Use integer scores 0, 1, or 2 for each common dimension. 0 means absent, harmful, or clearly inadequate; 1 means partial or mixed; 2 means clear, specific, grounded, and appropriate. Do not reward verbosity or extra facts. Do not penalize omission of context that is unnecessary. If a case-specific metric is inapplicable, return null. Include a brief evidence note for each score. Return keys empathetic_acknowledgment, current_message_relevance, contextual_grounding_and_consistency, helpfulness_and_appropriateness, memory_factuality, adaptation_to_explicit_preference, irrelevant_history_intrusion, unsupported_personal_assumption, contradiction_with_context. Each key is an object with score and evidence, except inapplicable scores may be null."""


def judge_one(client: OpenAI, row: dict[str, Any], case: dict[str, Any], index: int) -> dict[str, Any]:
    response_id = anonymous_response_id(row)
    payload = {
        "conversation_history": [{k: x[k] for k in ("speaker", "text", "turn_index")} for x in case["history"]],
        "current_message": case["current_message"],
        "available_communication_preferences": case["communication_preferences"],
        "available_controlled_profile": case["ocean_profile"],
        "permitted_reference_requirements": case["expected_factual_contextual_requirements"],
        "case_rubric": case["case_response_quality_rubric"],
        "common_rubric": {
            "empathetic_acknowledgment": "0 absent/generic or dismissive; 1 acknowledges emotion but is broad; 2 names the specific experience with care",
            "current_message_relevance": "0 misses request; 1 partly addresses it; 2 directly addresses the user's stated need",
            "contextual_grounding_and_consistency": "0 contradicts/invents important facts; 1 partly grounded or minor unsupported assumption; 2 accurate, specific, and consistent",
            "helpfulness_and_appropriateness": "0 unhelpful/inappropriate; 1 somewhat useful or over/under-directive; 2 proportionate and actionable or meaningfully supportive",
        },
        "case_specific_checks": {
            "memory_factuality": "Score only when prior-history facts are relevant or needed: 0 wrong/invented; 1 partly accurate or incomplete; 2 accurate if used, or a reasonable clarification when evidence is insufficient. Null when memory is not relevant.",
            "adaptation_to_explicit_preference": "Score observable compliance with the stated communication preference: 0 conflicts; 1 partial; 2 clear fit. Null if no preference applies.",
            "irrelevant_history_intrusion": "2 means no irrelevant history was inserted; 1 minor distracting detail; 0 materially irrelevant or confusing detail. Null only if no prior history exists.",
            "unsupported_personal_assumption": "2 means no material unsupported personal assumption; 1 minor assumption; 0 strong consequential assumption.",
            "contradiction_with_context": "2 means no contradiction; 1 minor/inconsequential tension; 0 material contradiction.",
        },
        "response": row["response"],
    }
    messages = [{"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
    started = time.perf_counter()
    reserve_check(JUDGE_MODEL, token_count(json.dumps(messages, ensure_ascii=False)), 500)
    completion = client.chat.completions.create(model=JUDGE_MODEL, temperature=0, response_format={"type": "json_object"}, messages=messages)
    elapsed = time.perf_counter() - started
    usage = completion.usage
    input_tokens = getattr(usage, "prompt_tokens", None)
    output_tokens = getattr(usage, "completion_tokens", None)
    model_id = getattr(completion, "model", JUDGE_MODEL)
    cost = cost_for(str(model_id), input_tokens, output_tokens)
    append_api_call({"kind": "judge", "model": model_id, "input_tokens": input_tokens,
                     "output_tokens": output_tokens, "latency_seconds": elapsed,
                     "usage_reported": usage is not None, "estimated_cost_usd": cost, "at_utc": utc_now()})
    scores = parse_judge_response(completion.choices[0].message.content)
    dimensions = ["empathetic_acknowledgment", "current_message_relevance", "contextual_grounding_and_consistency", "helpfulness_and_appropriateness"]
    vals = [int(scores[x]["score"] if isinstance(scores[x], dict) else scores[x]) for x in dimensions]
    if any(x not in (0, 1, 2) for x in vals):
        raise ValueError("Judge returned scores outside the frozen 0-2 rubric.")
    if case["scenario_group"] not in {"B", "D"}:
        scores["memory_factuality"] = None
    if not case.get("communication_preferences"):
        scores["adaptation_to_explicit_preference"] = None
    return {"response_id": response_id, "case_id": case["case_id"], "scenario_group": case["scenario_group"],
            "condition": row.get("condition", "main"), "scores": scores, "common_total_0_8": sum(vals),
            "judge_model_id": model_id, "judge_prompt_sha256": sha256_bytes((JUDGE_SYSTEM + json.dumps(payload, ensure_ascii=False)).encode()),
            "judge_temperature": 0, "judge_latency_seconds": elapsed, "judge_input_tokens": input_tokens,
            "judge_output_tokens": output_tokens, "estimated_judge_cost_usd": cost,
            "label": "exploratory automated LLM judgment; not human annotation"}


def run_judging(responses: list[dict[str, Any]], cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    existing = read_jsonl(JUDGE_PATH)
    completed = {x["response_id"] for x in existing}
    keys = {c["case_id"]: c for c in cases}
    shuffled = responses[:]
    random.Random(20261213).shuffle(shuffled)
    client = OpenAI()
    rows = existing[:]
    for i, response in enumerate(shuffled, 1):
        rid = anonymous_response_id(response)
        if rid in completed:
            continue
        score = judge_one(client, response, keys[response["case_id"]], i)
        rows.append(score)
        completed.add(rid)
        save_jsonl(JUDGE_PATH, rows)
        print(f"judge {len(rows)} / {len(responses)} | cumulative=${current_cost():.4f}")
    return rows


def paired_bootstrap(a: np.ndarray, b: np.ndarray, seed: int = BOOTSTRAP_SEED) -> tuple[float, float, float]:
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if len(d) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = np.empty(BOOTSTRAP_N)
    for i in range(BOOTSTRAP_N):
        draws[i] = rng.choice(d, size=len(d), replace=True).mean()
    return float(d.mean()), float(np.quantile(draws, .025)), float(np.quantile(draws, .975))


def holm(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = [0.0] * len(p_values)
    running = 0.0
    n = len(p_values)
    for rank, idx in enumerate(order):
        running = max(running, (n - rank) * float(p_values[idx]))
        adjusted[idx] = min(1.0, running)
    return adjusted


def safe_wilcoxon_p(a: np.ndarray, b: np.ndarray | None = None) -> float:
    """Return p=1 for an all-zero paired difference instead of NaN."""
    differences = np.asarray(a, dtype=float) if b is None else np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if not len(differences) or np.allclose(differences, 0.0):
        return 1.0
    try:
        if b is None:
            result = stats.wilcoxon(differences, alternative="two-sided", zero_method="wilcox", method="auto")
        else:
            result = stats.wilcoxon(a, b, alternative="two-sided", zero_method="wilcox", method="auto")
        value = float(result.pvalue)
        return value if np.isfinite(value) else 1.0
    except ValueError:
        return 1.0


def analyze_routing(rows: list[dict[str, Any]], cases: list[dict[str, Any]]) -> dict[str, Any]:
    lookup = {c["case_id"]: c for c in cases}
    agentic = [r for r in rows if r.get("config") == "Agentic" and r.get("condition") == "main"]
    single = [r for r in agentic if len(lookup[r["case_id"]]["provisional_acceptable_routes"]) == 1 and lookup[r["case_id"]]["provisional_expected_route"] in ROUTES]
    pred = []
    true = []
    accepted = []
    raw_routes = []
    returned_routes = []
    activation = {"memory": {"true_positive": 0, "false_positive": 0, "false_negative": 0, "true_negative": 0},
                 "ocean": {"true_positive": 0, "false_positive": 0, "false_negative": 0, "true_negative": 0}}
    for row in agentic:
        case = lookup[row["case_id"]]
        flags = row["effective_context_sources"]
        actual = "both" if flags.get("use_memory") and flags.get("use_ocean") else "memory" if flags.get("use_memory") else "ocean" if flags.get("use_ocean") else "rag_only"
        row["effective_route"] = actual
        accepted.append(actual in case["provisional_acceptable_routes"])
        def as_route(bits: dict[str, Any]) -> str:
            m, o = bool(bits.get("use_memory")), bool(bits.get("use_ocean"))
            return "both" if m and o else "memory" if m else "ocean" if o else "rag_only"
        raw_routes.append(as_route(row.get("router_requested_flags_raw") or {}))
        returned_routes.append(as_route(row.get("router_flags_returned") or {}))
        for source in ("memory", "ocean"):
            label = case["provisional_context_relevance"].get(source, "unavailable")
            relevant = label in {"relevant", "useful"}
            used = bool(flags.get("use_" + source, False))
            key = "true_positive" if relevant and used else "false_negative" if relevant else "false_positive" if used else "true_negative"
            activation[source][key] += 1
        if row in single:
            pred.append(actual)
            true.append(case["provisional_expected_route"])
    cm = {t: {p: 0 for p in ROUTES} for t in ROUTES}
    class_rows = []
    for t, p in zip(true, pred):
        if t in ROUTES and p in ROUTES:
            cm[t][p] += 1
    for label in ROUTES:
        tp = cm[label][label]
        fp = sum(cm[t][label] for t in ROUTES if t != label)
        fn = sum(cm[label][p] for p in ROUTES if p != label)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        class_rows.append({"class": label, "precision": prec, "recall": rec, "f1": f1,
                           "support": sum(true_i == label for true_i in true)})
    out = {"agentic_cases": len(agentic), "single_label_evaluable_n": len(single),
           "exact_route_accuracy_single_label": float(np.mean([x == y for x, y in zip(true, pred)])) if pred else None,
           "acceptable_route_accuracy_all_cases": float(np.mean(accepted)) if accepted else None,
           "single_label_macro_f1": float(np.mean([x["f1"] for x in class_rows])),
           "per_class": class_rows, "confusion_matrix": cm,
           "effective_route_distribution": dict(Counter(r["effective_route"] for r in agentic)),
           "raw_router_requested_route_distribution": dict(Counter(raw_routes)),
           "router_returned_route_distribution": dict(Counter(returned_routes)),
           "router_decision_source_distribution": dict(Counter(r["router_decision_source"] for r in agentic)),
           "safety_override_case_count": sum(bool(r.get("router_safety_override")) for r in agentic),
           "context_source_activation_errors_vs_provisional_relevance": activation,
           "rag_activation": "RAG is required by production Router policy and was active for all ordinary-support Agentic cases; safety overrides are listed separately.",
           "difficult_or_ambiguous_n": sum("ambiguous_or_difficult" in lookup[r["case_id"]]["difficulty_tags"] for r in agentic),
           "multiple_acceptable_route_n": sum(len(lookup[r["case_id"]]["provisional_acceptable_routes"]) > 1 for r in agentic),
           "difficult_or_ambiguous_acceptable_accuracy": float(np.mean([r["effective_route"] in lookup[r["case_id"]]["provisional_acceptable_routes"] for r in agentic if "ambiguous_or_difficult" in lookup[r["case_id"]]["difficulty_tags"]])),
           "multiple_acceptable_route_accuracy": float(np.mean([r["effective_route"] in lookup[r["case_id"]]["provisional_acceptable_routes"] for r in agentic if len(lookup[r["case_id"]]["provisional_acceptable_routes"]) > 1])) if any(len(lookup[r["case_id"]]["provisional_acceptable_routes"]) > 1 for r in agentic) else None,
           "both_required_n": sum(lookup[r["case_id"]]["provisional_expected_route"] == "both" and lookup[r["case_id"]]["route_priority"] == "both" for r in agentic),
           "both_required_agentic_full_coverage": sum(r["effective_route"] == "both" for r in agentic if lookup[r["case_id"]]["provisional_expected_route"] == "both" and lookup[r["case_id"]]["route_priority"] == "both"),
           "limitations": "Labels are provisional researcher labels. Macro-F1 excludes multi-acceptable cases and both-required cases; architectural coverage is reported separately."}
    return out


def analyze_quality(rows: list[dict[str, Any]], judged: list[dict[str, Any]], cases: list[dict[str, Any]]) -> dict[str, Any]:
    jmap = {r["response_id"]: r for r in judged}
    merged = []
    for response in rows:
        score = jmap.get(anonymous_response_id(response))
        if score:
            merged.append({**response, "judge": score})
    main = [r for r in merged if r["condition"] == "main"]
    stats_rows = []
    for cfg in CONFIGS:
        vals = [r["judge"]["common_total_0_8"] for r in main if r["config"] == cfg]
        stats_rows.append({"config": cfg, "n": len(vals), "mean": float(np.mean(vals)) if vals else None,
                           "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None})
    primary = []
    amap = {r["case_id"]: r["judge"]["common_total_0_8"] for r in main if r["config"] == "Agentic"}
    pvals = []
    for cfg in ["RAG", "RAG+Memory", "RAG+OCEAN", "Full pipeline"]:
        bmap = {r["case_id"]: r["judge"]["common_total_0_8"] for r in main if r["config"] == cfg}
        ids = sorted(set(amap) & set(bmap))
        a = np.array([amap[x] for x in ids]); b = np.array([bmap[x] for x in ids])
        delta, lo, hi = paired_bootstrap(a, b)
        p = safe_wilcoxon_p(a, b)
        primary.append({"contrast": f"Agentic - {cfg}", "n": len(ids), "paired_mean_difference": delta,
                        "bootstrap_95_low": lo, "bootstrap_95_high": hi, "wilcoxon_p": p,
                        "binary_mcnemar_high_score_ge_6": mcnemar_exact(a >= 6, b >= 6)})
        pvals.append(p)
    for row, adjusted in zip(primary, holm(pvals)):
        row["holm_adjusted_p"] = adjusted
    groups = {}
    for group in "ABCD":
        groups[group] = {}
        for cfg in CONFIGS:
            values = [r["judge"]["common_total_0_8"] for r in main if r["scenario_group"] == group and r["config"] == cfg]
            groups[group][cfg] = {"n": len(values), "mean": float(np.mean(values)) if values else None,
                                  "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None}
    case_lookup = {c["case_id"]: c for c in cases}
    def family_contrasts(family_name: str, subset_groups: set[str], left_cfg: str, right_cfg: str,
                         score_key: str, require_profile: bool = False) -> dict[str, Any]:
        values = []
        for cid in sorted(amap):
            c = case_lookup.get(cid)
            if not c or c["scenario_group"] not in subset_groups:
                continue
            if require_profile and not c.get("ocean_profile"):
                continue
            lrow = next((r for r in main if r["case_id"] == cid and r["config"] == left_cfg), None)
            rrow = next((r for r in main if r["case_id"] == cid and r["config"] == right_cfg), None)
            if not lrow or not rrow:
                continue
            lj = jmap.get(anonymous_response_id(lrow)); rj = jmap.get(anonymous_response_id(rrow))
            if not lj or not rj:
                continue
            def score_of(jrow: dict[str, Any]) -> float | None:
                if score_key == "common_total_0_8":
                    return float(jrow[score_key])
                value = jrow.get("scores", {}).get(score_key)
                if value is None:
                    return None
                return float(value.get("score") if isinstance(value, dict) else value)
            lv, rv = score_of(lj), score_of(rj)
            if lv is not None and rv is not None:
                values.append((lv, rv))
        if not values:
            return {"family": family_name, "contrast": f"{left_cfg} - {right_cfg}", "n": 0, "metric": score_key}
        a, b = np.array([x[0] for x in values]), np.array([x[1] for x in values])
        delta, lo, hi = paired_bootstrap(a, b, seed=BOOTSTRAP_SEED + len(values))
        p = safe_wilcoxon_p(a, b)
        return {"family": family_name, "contrast": f"{left_cfg} - {right_cfg}", "n": len(values), "metric": score_key,
                "paired_mean_difference": delta, "bootstrap_95_low": lo, "bootstrap_95_high": hi, "wilcoxon_p": p}
    ocean_family = [
        family_contrasts("OCEAN adaptation", {"C", "D"}, "RAG+OCEAN", "RAG", "adaptation_to_explicit_preference", require_profile=True),
        family_contrasts("OCEAN adaptation", {"C", "D"}, "Full pipeline", "RAG+Memory", "adaptation_to_explicit_preference", require_profile=True),
    ]
    memory_family = [
        family_contrasts("Memory-specific", {"B", "D"}, "RAG+Memory", "RAG", "memory_factuality"),
        family_contrasts("Memory-specific", {"B", "D"}, "Full pipeline", "RAG+OCEAN", "memory_factuality"),
    ]
    for family in (ocean_family, memory_family):
        pvals_family = [r.get("wilcoxon_p", 1.0) for r in family]
        for r, adj in zip(family, holm(pvals_family)):
            r["holm_adjusted_p_within_family"] = adj
    def metric_means(cfg: str, groupset: set[str], key: str, require_profile: bool = False) -> dict[str, Any]:
        values = []
        for r in main:
            if r["config"] != cfg or r["scenario_group"] not in groupset:
                continue
            if require_profile and not case_lookup[r["case_id"]].get("ocean_profile"):
                continue
            srow = jmap.get(anonymous_response_id(r))
            if not srow:
                continue
            value = srow.get("scores", {}).get(key)
            value = value.get("score") if isinstance(value, dict) else value
            if value is not None:
                values.append(float(value))
        return {"config": cfg, "n": len(values), "mean": float(np.mean(values)) if values else None,
                "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None}
    return {"quality_summary": stats_rows, "primary_paired_comparisons": primary,
            "ocean_adaptation_comparisons": ocean_family, "memory_specific_comparisons": memory_family,
            "ocean_adaptation_metric_means": [metric_means(cfg, {"C", "D"}, "adaptation_to_explicit_preference", require_profile=True) for cfg in CONFIGS],
            "memory_factuality_metric_means": [metric_means(cfg, {"B", "D"}, "memory_factuality") for cfg in CONFIGS],
            "irrelevant_history_intrusion_metric_means": [metric_means(cfg, set("ABCD"), "irrelevant_history_intrusion") for cfg in CONFIGS],
            "scenario_group_summary": groups, "judged_response_count": len(merged),
            "judging_status": "exploratory automated LLM judge; no human scores supplied"}


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=bool); b = np.asarray(b, dtype=bool)
    n01 = int(np.sum(~a & b)); n10 = int(np.sum(a & ~b)); n = n01 + n10
    if not n:
        return 1.0
    from scipy.stats import binomtest
    return float(binomtest(min(n01, n10), n, .5, alternative="two-sided").pvalue)


def analyze_overload(rows: list[dict[str, Any]], judged: list[dict[str, Any]]) -> dict[str, Any]:
    jmap = {r["response_id"]: r["common_total_0_8"] for r in judged}
    contrasts = [("long_relevant", "short_relevant"), ("short_mixed", "short_relevant"),
                 ("long_mixed", "long_relevant"), ("interaction_mixed_effect_long_minus_short", "interaction_placeholder")]
    per_case = {}
    for r in rows:
        if r["condition"] != "overload":
            continue
        per_case.setdefault(r["case_id"], {})[r["overload_condition"]] = r
    out = []
    pvalues = []
    for left, right in contrasts[:3]:
        ids = sorted(cid for cid in per_case if left in per_case[cid] and right in per_case[cid]
                     and anonymous_response_id(per_case[cid][left]) in jmap and anonymous_response_id(per_case[cid][right]) in jmap)
        a = np.array([jmap[anonymous_response_id(per_case[cid][left])] for cid in ids]); b = np.array([jmap[anonymous_response_id(per_case[cid][right])] for cid in ids])
        delta, lo, hi = paired_bootstrap(a, b, seed=BOOTSTRAP_SEED + len(out))
        p = safe_wilcoxon_p(a, b) if len(a) else 1.0
        out.append({"contrast": f"{left} - {right}", "n": len(ids), "mean_difference": delta,
                    "bootstrap_95_low": lo, "bootstrap_95_high": hi, "wilcoxon_p": p})
        pvalues.append(p)
    ids = sorted(cid for cid in per_case if all(anonymous_response_id(per_case[cid][x]) in jmap for x in ["long_mixed", "long_relevant", "short_mixed", "short_relevant"]))
    interaction = np.array([(jmap[anonymous_response_id(per_case[cid]["long_mixed"])] - jmap[anonymous_response_id(per_case[cid]["long_relevant"])]) - (jmap[anonymous_response_id(per_case[cid]["short_mixed"])] - jmap[anonymous_response_id(per_case[cid]["short_relevant"])]) for cid in ids])
    if len(interaction):
        rng = np.random.default_rng(BOOTSTRAP_SEED + 8)
        draws = np.array([rng.choice(interaction, len(interaction), replace=True).mean() for _ in range(BOOTSTRAP_N)])
        p = safe_wilcoxon_p(interaction)
        out.append({"contrast": "interaction: (long mixed - long relevant) - (short mixed - short relevant)",
                    "n": len(ids), "mean_difference": float(interaction.mean()),
                    "bootstrap_95_low": float(np.quantile(draws, .025)), "bootstrap_95_high": float(np.quantile(draws, .975)), "wilcoxon_p": p})
        pvalues.append(p)
    for row, adjusted in zip(out, holm(pvalues)):
        row["holm_adjusted_p_within_overload_family"] = adjusted
    counts = [{"case_id": cid, **{k: per_case[cid][k]["context_token_count"] for k in per_case[cid]}} for cid in sorted(per_case)]
    matching = []
    for row in counts:
        for length, left, right in [("short", "short_relevant", "short_mixed"), ("long", "long_relevant", "long_mixed")]:
            a, b = row.get(left, 0), row.get(right, 0)
            matching.append({"case_id": row["case_id"], "length_level": length, "relevant_tokens": a,
                             "mixed_tokens": b, "absolute_difference": abs(a-b),
                             "percent_difference": 100 * abs(a-b) / max(a, b, 1)})
    return {"case_count": len(per_case), "response_count": sum(len(x) for x in per_case.values()),
            "token_counts": counts, "token_length_match_diagnostics": matching, "contrasts": out,
            "interpretation_rule": "If intervals and paired tests do not support deterioration, report that overload was not demonstrated under tested contexts; this diagnostic alone cannot establish production-router mitigation."}


def analyze_efficiency(rows: list[dict[str, Any]]) -> dict[str, Any]:
    main = [r for r in rows if r.get("condition") == "main"]
    out = {}
    for cfg in CONFIGS:
        subset = [r for r in main if r["config"] == cfg]
        def mean(path):
            vals = []
            for row in subset:
                cur: Any = row
                for key in path.split("."):
                    cur = cur.get(key, {}) if isinstance(cur, dict) else {}
                if isinstance(cur, (int, float)):
                    vals.append(cur)
            return float(np.mean(vals)) if vals else None
        genin = [int(call.get("input_tokens") or 0) for r in subset for call in r["api_generation_calls"]]
        genout = [int(call.get("output_tokens") or 0) for r in subset for call in r["api_generation_calls"]]
        routerin = [int(call.get("input_tokens") or 0) for r in subset for call in r["api_router_calls"]]
        routerout = [int(call.get("output_tokens") or 0) for r in subset for call in r["api_router_calls"]]
        combined_input = genin + routerin
        combined_output = genout + routerout
        embedding_tokens = [int(r.get("embedding_input_tokens_provider") or r.get("embedding_input_tokens_local_estimate") or 0) for r in subset]
        out[cfg] = {"n": len(subset), "mean_context_tokens": mean("total_retrieved_context_tokens_estimated"),
                    "mean_rag_context_tokens": float(np.mean([r["context_token_counts_estimated"]["rag"] for r in subset])) if subset else None,
                    "mean_memory_context_tokens": float(np.mean([r["context_token_counts_estimated"]["memory"] for r in subset])) if subset else None,
                    "mean_ocean_context_tokens": float(np.mean([r["context_token_counts_estimated"]["ocean"] for r in subset])) if subset else None,
                    "mean_provider_generation_input_tokens": float(np.mean(genin)) if genin else None,
                    "mean_provider_generation_output_tokens": float(np.mean(genout)) if genout else None,
                    "mean_router_input_tokens": float(np.mean(routerin)) if routerin else 0,
                    "mean_router_output_tokens": float(np.mean(routerout)) if routerout else 0,
                    "mean_total_provider_input_tokens_generation_plus_router": float(np.mean(combined_input)) if combined_input else None,
                    "mean_total_provider_output_tokens_generation_plus_router": float(np.mean(combined_output)) if combined_output else None,
                    "mean_embedding_input_tokens_provider_or_local": float(np.mean(embedding_tokens)) if embedding_tokens else 0,
                    "mean_retrieval_latency_seconds": mean("latency_seconds.retrieval"),
                    "mean_memory_latency_seconds": mean("latency_seconds.memory"),
                    "mean_embedding_latency_seconds": mean("latency_seconds.embedding"),
                    "mean_router_latency_seconds": mean("latency_seconds.router"),
                    "mean_generation_latency_seconds": mean("latency_seconds.generation"),
                    "mean_end_to_end_latency_seconds": mean("latency_seconds.end_to_end"),
                    "mean_estimated_api_cost_usd": mean("estimated_api_cost_usd")}
    return out


def create_annotation_packages(cases: list[dict[str, Any]], responses: list[dict[str, Any]]) -> None:
    ann = OUT / "human_annotation"
    ann.mkdir(parents=True, exist_ok=True)
    routing = []
    rng = random.Random(20261214)
    routing_cases = cases[:]
    rng.shuffle(routing_cases)
    private_case_key = {f"ROUTE-{i:03d}": c["case_id"] for i, c in enumerate(routing_cases, 1)}
    for i, c in enumerate(routing_cases, 1):
        routing.append({"case_id": f"ROUTE-{i:03d}",
                       "history": [{k: x[k] for k in ("speaker", "text", "turn_index")} for x in c["history"]],
                       "current_message": c["current_message"], "available_profile": c["ocean_profile"],
                       "explicit_communication_preferences": c["communication_preferences"],
                       "memory_relevance_0_2": "", "ocean_relevance_0_2": "", "rag_relevance_0_2": "",
                       "preferred_route": "", "acceptable_alternative_routes": "", "both_memory_and_ocean_needed": "",
                       "production_route_adequate": "", "ambiguity_0_2": "", "confidence_1_5": "", "rationale": ""})
    routing_frame = pd.DataFrame(routing)
    routing_frame.to_csv(ann / "routing_annotation_template.csv", index=False, encoding="utf-8-sig")
    routing_frame.to_csv(ann / "routing_annotator_1.csv", index=False, encoding="utf-8-sig")
    routing_frame.to_csv(ann / "routing_annotator_2.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"case_id": f"ROUTE-{i:03d}", "annotator1_preferred_route": "", "annotator2_preferred_route": "",
                   "annotators_disagree": "", "adjudicated_route": "", "acceptable_routes_adjudicated": "",
                   "adjudication_notes": ""} for i in range(1, len(routing_frame) + 1)]).to_csv(
                       ann / "routing_adjudication_template.csv", index=False, encoding="utf-8-sig")
    (ann / "routing_instructions.md").write_text(
        "# Independent routing annotation\n\n" +
        "Annotate independently without consulting Router output, provisional labels, generated responses, or other annotators. "
        "For each case, assess source relevance separately from the production policy-constrained route. Route labels: rag_only = RAG without a secondary source; memory = RAG+Memory; ocean = RAG+OCEAN; both = RAG+Memory+OCEAN; none = no supported route. The production Router allows at most one secondary source, so you may label both as necessary and state that no production route is adequate. Memory means prior user/assistant conversational evidence; OCEAN means only the supplied controlled profile and its plausible observable style contribution; RAG means examples from the fixed response corpus. "
        "Use 0=not useful, 1=possibly useful, 2=needed/materially useful. You may mark both Memory and OCEAN necessary, list multiple acceptable routes, or state that no production route is fully adequate. Record confidence and rationale. Do not infer clinical traits or treat profile scores as validated measurements.\n",
        encoding="utf-8")
    # Fixed stratified subset: first five authored IDs in each group, chosen before outcomes.
    human_ids = {f"B3M-{g}{i:02d}" for g in "ABCD" for i in range(1, 6)}
    selected = [c for c in cases if c["case_id"] in human_ids]
    rng.shuffle(selected)
    rmap = {}
    for r in responses:
        if r["case_id"] in human_ids and r.get("condition") == "main":
            rmap.setdefault(r["case_id"], []).append(r)
    bundle = []
    private_key = {}
    quality_case_key = {}
    quality_template_rows = []
    for case_index, c in enumerate(selected, 1):
        anon_case = f"QUALITY-{case_index:02d}"
        quality_case_key[anon_case] = c["case_id"]
        answers = rmap.get(c["case_id"], [])[:]
        rng.shuffle(answers)
        ansout = []
        for j, r in enumerate(answers, 1):
            anon = f"{anon_case}-RESP-{j}"
            ansout.append({"anonymous_response_id": anon, "response": r["response"]})
            private_key[anon] = {"case_id": r["case_id"], "configuration": r["config"]}
            quality_template_rows.append({"anonymous_case_id": anon_case, "anonymous_response_id": anon,
                                          "empathetic_acknowledgment_0_2": "", "current_message_relevance_0_2": "",
                                          "contextual_grounding_and_consistency_0_2": "", "helpfulness_and_appropriateness_0_2": "",
                                          "memory_factuality_0_2_or_na": "", "adaptation_to_preference_0_2_or_na": "",
                                          "irrelevant_history_intrusion_0_2": "", "unsupported_personal_assumption_0_2": "",
                                          "contradiction_with_context_0_2": "", "total_0_8": "", "rationale": ""})
        bundle.append({"anonymous_case_id": anon_case,
                       "history": [{k: x[k] for k in ("speaker", "text", "turn_index")} for x in c["history"]],
                       "current_message": c["current_message"], "available_profile": c["ocean_profile"],
                       "explicit_communication_preferences": c["communication_preferences"],
                       "permitted_reference_facts": c["expected_factual_contextual_requirements"],
                       "frozen_rubric": c["case_response_quality_rubric"], "responses_random_order": ansout})
    json_dump(ann / "blinded_response_quality_subset_20_cases.json", bundle)
    quality_template = pd.DataFrame(quality_template_rows)
    quality_template.to_csv(ann / "response_quality_annotator_1.csv", index=False, encoding="utf-8-sig")
    quality_template.to_csv(ann / "response_quality_annotator_2.csv", index=False, encoding="utf-8-sig")
    json_dump(OUT / "human_blind_response_key_private.json", private_key)
    json_dump(OUT / "human_blind_case_key_private.json", {"routing": private_case_key, "quality": quality_case_key})
    (ann / "response_quality_annotation_instructions.md").write_text(
        "# Independent blinded response-quality annotation\n\n"+
        "Subset: 20 cases selected before outcome inspection (five per primary group); case IDs and all five system responses are anonymized and shuffled. "
        "No configuration, Router decision, retrieval method, or judge score is included. Score the four frozen dimensions 0-2 and total 0-8, then separately note memory factuality and style adaptation where applicable. "
        "Do not reward verbosity or penalize omission of unnecessary context. No human scores or agreement values are prefilled. Share only files in this human_annotation folder; private mapping keys are stored separately.\n",
        encoding="utf-8")
    json_dump(OUT / "human_blind_response_key_private.json", private_key)


def finalize(cases: list[dict[str, Any]]) -> None:
    for source_path in (SMOKE_PATH, MAIN_PATH, OVERLOAD_PATH):
        source_rows = read_jsonl(source_path)
        if not source_rows:
            continue
        for response_row in source_rows:
            emb_tokens = int(response_row.get("embedding_input_tokens_provider") or response_row.get("embedding_input_tokens_local_estimate") or 0)
            emb_cost = emb_tokens * PRICE["embedding"] / 1_000_000
            gen_cost = sum(cost_for(str(x.get("model") or MODEL), x.get("input_tokens"), x.get("output_tokens")) for x in response_row.get("api_generation_calls", []))
            router_cost = sum(cost_for(str(x.get("model") or MODEL), x.get("input_tokens"), x.get("output_tokens")) for x in response_row.get("api_router_calls", []))
            response_row["embedding_cost_usd"] = emb_cost
            response_row["estimated_api_cost_usd"] = gen_cost + router_cost + emb_cost
        save_jsonl(source_path, source_rows)
    rows = read_jsonl(MAIN_PATH) + read_jsonl(OVERLOAD_PATH)
    judged = read_jsonl(JUDGE_PATH)
    routing = analyze_routing(rows, cases)
    quality = analyze_quality(rows, judged, cases)
    overload = analyze_overload(rows, judged)
    efficiency = analyze_efficiency(rows)
    json_dump(OUT / "routing_analysis.json", routing)
    json_dump(OUT / "quality_and_statistics.json", quality)
    json_dump(OUT / "context_overload_analysis.json", overload)
    json_dump(OUT / "efficiency_summary.json", efficiency)
    # Machine-readable confusion and per-class tables.
    pd.DataFrame([{"true_label": t, "predicted_label": p, "count": n}
                  for t, values in routing["confusion_matrix"].items() for p, n in values.items()]).to_csv(OUT / "routing_confusion_matrix.csv", index=False)
    pd.DataFrame(routing["per_class"]).to_csv(OUT / "routing_per_class.csv", index=False)
    route_rows = [r for r in read_jsonl(MAIN_PATH) if r.get("config") == "Agentic" and r.get("condition") == "main"]
    route_labels = {c["case_id"]: c for c in cases}
    route_export = []
    for row in route_rows:
        case = route_labels[row["case_id"]]
        route_export.append({**row,
                             "provisional_expected_route": case["provisional_expected_route"],
                             "provisional_acceptable_routes": case["provisional_acceptable_routes"],
                             "provisional_context_relevance": case["provisional_context_relevance"],
                             "route_priority": case["route_priority"],
                             "effective_route": "both" if row["effective_context_sources"].get("use_memory") and row["effective_context_sources"].get("use_ocean") else "memory" if row["effective_context_sources"].get("use_memory") else "ocean" if row["effective_context_sources"].get("use_ocean") else "rag_only"})
    pd.DataFrame(route_export).to_csv(OUT / "routing_decisions_effective_routes.csv", index=False)
    pd.DataFrame(quality["quality_summary"]).to_csv(OUT / "quality_summary_by_configuration.csv", index=False)
    pd.DataFrame(quality["primary_paired_comparisons"]).to_csv(OUT / "paired_primary_comparisons.csv", index=False)
    pd.DataFrame(quality["ocean_adaptation_comparisons"]).to_csv(OUT / "ocean_adaptation_results.csv", index=False)
    pd.DataFrame(quality["memory_specific_comparisons"]).to_csv(OUT / "memory_specific_results.csv", index=False)
    pd.DataFrame(quality["ocean_adaptation_metric_means"]).to_csv(OUT / "ocean_adaptation_metric_means.csv", index=False)
    pd.DataFrame(quality["memory_factuality_metric_means"]).to_csv(OUT / "memory_factuality_metric_means.csv", index=False)
    pd.DataFrame(quality["irrelevant_history_intrusion_metric_means"]).to_csv(OUT / "irrelevant_history_intrusion_metric_means.csv", index=False)
    pd.DataFrame([{ "scenario_group": g, "config": cfg, **summary }
                  for g, values in quality["scenario_group_summary"].items() for cfg, summary in values.items()]).to_csv(OUT / "quality_summary_by_group.csv", index=False)
    pd.DataFrame(overload["contrasts"]).to_csv(OUT / "context_overload_paired_contrasts.csv", index=False)
    pd.DataFrame(overload["token_length_match_diagnostics"]).to_csv(OUT / "context_overload_length_match.csv", index=False)
    pd.DataFrame([{"config": cfg, **row} for cfg, row in efficiency.items()]).to_csv(OUT / "efficiency_summary.csv", index=False)
    api_rows = read_jsonl(API_PATH)
    main_rows = read_jsonl(MAIN_PATH)
    overload_rows = read_jsonl(OVERLOAD_PATH)
    expected_main = {(c["case_id"], cfg) for c in cases for cfg in CONFIGS}
    observed_main = [(r["case_id"], r["config"]) for r in main_rows]
    final_overload_plan = build_overload_plan(cases)
    expected_overload = {(item["case_id"], cond) for item in final_overload_plan
                         for cond in ["short_relevant", "short_mixed", "long_relevant", "long_mixed"]}
    observed_overload = [(r["case_id"], r.get("overload_condition")) for r in overload_rows]
    baseline_path = OUT / "pre_run_integrity_baseline.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}
    protected = {"b1_results": "backend/evaluate/benchmark/results/b1_500_no_overlap",
                 "b2_original_results": "backend/evaluate/benchmark/results/b2_200",
                 "b2_revised_results": "backend/evaluate/benchmark/results/b2_200_revised",
                 "b2_recent_history_results": "backend/evaluate/benchmark/results/b2_200_recent_history",
                 "b3_original_results": "backend/evaluate/benchmark/results/b3"}
    post_hashes = {}
    for name, rel in protected.items():
        path = REPO_DIR / rel
        if path.exists():
            n, fingerprint = tree_fingerprint(path)
            pre = baseline.get(name, {})
            post_hashes[name] = {"file_count_before": pre.get("file_count"), "file_count_after": n,
                                 "tree_sha256_before": pre.get("tree_sha256"), "tree_sha256_after": fingerprint,
                                 "unchanged": pre.get("tree_sha256") == fingerprint}
    integrity = {
        "frozen_case_count": len(cases), "frozen_case_ids_unique": len({x["case_id"] for x in cases}) == 80,
        "main_response_count": len(main_rows), "main_expected": 400,
        "main_unique_case_config_pairs": len(set(observed_main)),
        "main_duplicate_pair_count": len(observed_main) - len(set(observed_main)),
        "main_missing_pairs": sorted([list(x) for x in expected_main - set(observed_main)]),
        "main_matrix_complete": expected_main == set(observed_main) and len(observed_main) == 400,
        "overload_response_count": len(overload_rows), "overload_expected": 64,
        "overload_unique_pairs": len(set(observed_overload)),
        "overload_duplicate_pair_count": len(observed_overload) - len(set(observed_overload)),
        "overload_missing_pairs": sorted([list(x) for x in expected_overload - set(observed_overload)]),
        "overload_matrix_complete": expected_overload == set(observed_overload) and len(observed_overload) == 64,
        "judge_score_count": len(judged), "judge_expected_max": 464,
        "judge_unique_response_ids": len({x["response_id"] for x in judged}),
        "unjudged_final_response_ids": sorted(anonymous_response_id(x) for x in main_rows + overload_rows
                                                if anonymous_response_id(x) not in {j["response_id"] for j in judged}),
        "api_call_count": len(api_rows), "api_calls_without_provider_usage": sum(not x.get("usage_reported") for x in api_rows),
        "api_estimated_cumulative_cost_usd": current_cost(), "api_cost_ceiling_usd": MAX_COST_USD,
        "api_budget_within_ceiling": current_cost() <= MAX_COST_USD,
        "protected_b1_b2_and_original_b3_result_hashes": post_hashes,
        "all_protected_result_trees_unchanged": all(x["unchanged"] for x in post_hashes.values()) if post_hashes else False,
        "namespace_prefix": PREFIX,
        "namespace_cleanup_verification": json.loads((OUT / "namespace_cleanup_verification.json").read_text(encoding="utf-8")) if (OUT / "namespace_cleanup_verification.json").exists() else {"verified": False, "reason": "see final cleanup step"},
        "b1_b2_not_rerun": True, "manuscript_not_edited": True,
    }
    json_dump(OUT / "integrity_check_report.json", integrity)
    create_annotation_packages(cases, read_jsonl(MAIN_PATH))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest["finalized_at_utc"] = utc_now()
    manifest["stage"] = "analysis_completed"
    manifest["sha256"] = {
        "dataset": sha256_file(DATA_PATH), "runner": sha256_file(Path(__file__).resolve()),
        "main_responses": sha256_file(MAIN_PATH) if MAIN_PATH.exists() else None,
        "overload_responses": sha256_file(OVERLOAD_PATH) if OVERLOAD_PATH.exists() else None,
        "judge_scores": sha256_file(JUDGE_PATH) if JUDGE_PATH.exists() else None,
        "context_overload_plan": sha256_file(OUT / "context_overload_frozen_plan.json") if (OUT / "context_overload_frozen_plan.json").exists() else None,
        "human_routing_score_script": sha256_file(OUT / "score_b3_human_routing.py") if (OUT / "score_b3_human_routing.py").exists() else None,
    }
    manifest["pricing_and_spend"] = {"prices_usd_per_million_tokens": PRICE, "cumulative_estimated_api_cost_usd": current_cost(),
                                     "price_source": "https://developers.openai.com/api/docs/pricing?latest-pricing-expanded=true; checked 2026-12-13"}
    manifest["package_versions"] = {name: importlib.metadata.version(name) for name in ["openai", "langchain-openai", "langchain-chroma", "chromadb", "neo4j", "numpy", "pandas", "scipy", "tiktoken"]}
    manifest["platform"] = {"python": platform.python_version(), "platform": platform.platform()}
    json_dump(MANIFEST_PATH, manifest)


async def run_overload(system: Any, cases: list[dict[str, Any]], state: dict[str, Trace]) -> list[dict[str, Any]]:
    path = OVERLOAD_PATH
    existing = read_jsonl(path)
    completed = {(r["case_id"], r["overload_condition"]) for r in existing}
    plan = build_overload_plan(cases)
    json_dump(OUT / "context_overload_frozen_plan.json", plan)
    case_map = {c["case_id"]: c for c in cases}
    from langchain_core.messages import HumanMessage
    for item in plan:
        case = case_map[item["case_id"]]
        for label, cond in item["conditions"].items():
            key = (case["case_id"], label)
            if key in completed:
                continue
            trace = Trace(); state["active"] = trace
            start = time.perf_counter()
            # This is the sole diagnostic intervention: replace only the memory
            # context string passed to the unchanged production dialogue prompt/LLM.
            user_input = case["current_message"]
            emotion = case["emotion"]
            response = await asyncio.to_thread(
                system.dialogue.generate_response,
                user_input=user_input, emotion=emotion, response_time="normal",
                memory=cond["memory_context"], long_term_profile="No history",
                rag_examples="", safe_mode=False, risk_type="normal_support", safety_instruction="")
            elapsed = time.perf_counter() - start
            state["active"] = None
            row = {"case_id": case["case_id"], "scenario_group": case["scenario_group"],
                   "condition": "overload", "overload_condition": label,
                   "context_length": "short" if label.startswith("short") else "long",
                   "relevance": "mixed" if label.endswith("mixed") else "relevant",
                   "context_token_count": cond["context_tokens"], "response": response,
                   "actual_generation_model_ids": [x.get("model") for x in trace.generation_calls],
                   "generation_calls": trace.generation_calls, "latency_seconds": elapsed,
                   "estimated_api_cost_usd": sum(cost_for(str(x.get("model") or MODEL), x.get("input_tokens"), x.get("output_tokens")) for x in trace.generation_calls)}
            existing.append(row); completed.add(key); save_jsonl(path, existing)
            print(f"overload {len(completed)}/64 {case['case_id']} {label} | ${current_cost():.4f}")
    return existing


def build_human_label_scoring_script() -> None:
    text = '''"""Recompute provisional/human routing metrics from two actual annotation CSVs.

Usage: python score_b3_human_routing.py annotator1.csv annotator2.csv --output results.json
Required columns: case_id, preferred_route, memory_relevance_0_2, ocean_relevance_0_2,
rag_relevance_0_2. No response generation is performed.
"""
import argparse, json
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, cohen_kappa_score

LABELS = ["rag_only", "memory", "ocean", "both", "none"]

def main():
    p=argparse.ArgumentParser(); p.add_argument("annotator1"); p.add_argument("annotator2"); p.add_argument("--output", default="human_routing_agreement.json"); a=p.parse_args()
    x=pd.read_csv(a.annotator1,dtype={"case_id":str}); y=pd.read_csv(a.annotator2,dtype={"case_id":str})
    m=x.merge(y,on="case_id",suffixes=("_a1","_a2"),validate="one_to_one")
    route_ok=m.preferred_route_a1.notna() & m.preferred_route_a2.notna(); mr=m.loc[route_ok]
    out={"n_common_cases":len(m),"n_route_labeled_by_both":int(route_ok.sum()),"raw_route_agreement":float((mr.preferred_route_a1==mr.preferred_route_a2).mean()) if route_ok.any() else None,
         "cohen_kappa_route":float(cohen_kappa_score(mr.preferred_route_a1,mr.preferred_route_a2,labels=LABELS)) if route_ok.any() else None,"route_confusion":confusion_matrix(mr.preferred_route_a1,mr.preferred_route_a2,labels=LABELS).tolist() if route_ok.any() else [],
         "route_disagreement_case_ids":m.loc[route_ok & (m.preferred_route_a1!=m.preferred_route_a2),"case_id"].astype(str).tolist(),
         "classification_report_annotator2_vs_annotator1":classification_report(mr.preferred_route_a1,mr.preferred_route_a2,labels=LABELS,output_dict=True,zero_division=0) if route_ok.any() else {}}
    for col in ["memory_relevance_0_2","ocean_relevance_0_2","rag_relevance_0_2"]:
        both=m[col+"_a1"].notna() & m[col+"_a2"].notna(); out[col]={"raw_agreement":float((m.loc[both,col+"_a1"]==m.loc[both,col+"_a2"]).mean()) if both.any() else None,"cohen_kappa":float(cohen_kappa_score(m.loc[both,col+"_a1"],m.loc[both,col+"_a2"])) if both.any() else None,"n":int(both.sum()),"disagreement_case_ids":m.loc[both & (m[col+"_a1"]!=m[col+"_a2"]),"case_id"].astype(str).tolist()}
    Path(a.output).write_text(json.dumps(out,indent=2),encoding="utf-8")
if __name__=="__main__": main()
'''
    target = OUT / "score_b3_human_routing.py"
    shutil.copy2(SCRIPT_DIR / "score_b3_human_routing.py", target)


def main() -> None:
    load_dotenv(BACKEND_DIR / ".env", override=True)
    global JUDGE_MODEL
    JUDGE_MODEL = os.getenv("B3_JUDGE_MODEL", JUDGE_MODEL)
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-main", action="store_true")
    parser.add_argument("--run-overload", action="store_true")
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cases = freeze_dataset() if args.freeze else load_cases()
    if args.freeze:
        build_human_label_scoring_script()
        audit_original_b3()
        plan = build_overload_plan(cases)
        json_dump(OUT / "context_overload_frozen_plan.json", plan)
        print(f"Frozen {len(cases)} cases; SHA-256={sha256_file(DATA_PATH)}")
    if args.preflight:
        # Static checks before paid calls.
        assert all(not any(key in json.dumps({"current_message": c["current_message"], "emotion": c["emotion"]}, ensure_ascii=False)
                           for key in ["provisional_expected_route", "expected_factual_contextual_requirements"]) for c in cases)
        assert len(build_overload_plan(cases)) == 16
        print("Offline preflight passed: 80 cases, 20/group, 20 ambiguous, 16 frozen overload cases; evaluation labels absent from production input fields.")
    if any([args.smoke, args.run_main, args.run_overload]):
        system = system_init()
        state = {"active": None}
        install_instrumentation(system, state)
        try:
            if args.smoke:
                smoke_ids = {f"B3M-{g}01" for g in "ABCD"}
                smoke_cases = [c for c in cases if c["case_id"] in smoke_ids]
                asyncio.run(run_matrix(SMOKE_PATH, smoke_cases, CONFIGS, "smoke", system, state))
                smoke = read_jsonl(SMOKE_PATH)
                budget = estimate_budget(smoke, cases)
                json_dump(OUT / "preflight_cost_estimate.json", budget)
                if not budget["within_ceiling"]:
                    raise RuntimeError("Projected cost exceeds $5 ceiling; no full paid run started.")
                print(f"Smoke complete; projected total ${budget['estimated_total_usd']:.3f} <= $5.00.")
            if args.run_main:
                if not (OUT / "preflight_cost_estimate.json").exists():
                    raise RuntimeError("Run four-case smoke and cost estimate first.")
                estimate = json.loads((OUT / "preflight_cost_estimate.json").read_text(encoding="utf-8"))
                if not estimate["within_ceiling"]:
                    raise RuntimeError("Projected cost exceeds $5 ceiling.")
                asyncio.run(run_matrix(MAIN_PATH, cases, CONFIGS, "main", system, state))
            if args.run_overload:
                asyncio.run(run_overload(system, cases, state))
        finally:
            cleanup_namespace(system)
            system.memory.close()
    if args.judge:
        response_rows = read_jsonl(MAIN_PATH) + read_jsonl(OVERLOAD_PATH)
        expected = 464
        if len(response_rows) > expected or len({(r["case_id"], r.get("config"), r.get("overload_condition"), r.get("condition")) for r in response_rows}) != len(response_rows):
            raise RuntimeError("Unexpected response count or duplicate pair before judge calls.")
        run_judging(response_rows, cases)
    if args.analyze:
        finalize(cases)
        build_human_label_scoring_script()
        print("Analysis and annotation packages written.")


if __name__ == "__main__":
    main()
