"""New paired native and direct-context overload studies on neutral synthetic cases."""
from __future__ import annotations
import copy
import hashlib
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "backend")]

from backend.evaluate.benchmark.development import phase7_stability as p7
from backend.evaluate.benchmark.development import phase8_screen as p8
from backend.evaluate.benchmark.development.phase9b_factorial import FactorialAdapter, ARM_IDS, configurations
from backend.evaluate.unified.core import digest, file_hash, runtime_input, write_json

OUT = ROOT / "backend/evaluate/benchmark/results/phase9b/context"
DOC = ROOT / "docs/revision/phase_9b"
REPS = ("r1", "r2", "r3")
ARMS = (ARM_IDS[2], ARM_IDS[3])  # identical V3 gate; router is the varied architecture

SCENARIOS = [
    {"family":"evening-drink", "query":"What would be a comforting drink for me tonight?", "fact":"I currently prefer unsweetened chamomile tea in the evening.", "parts":["I prefer chamomile tea in the evening.","I like it unsweetened and gentle before bed."], "old":"I used to choose sweet black tea late at night.", "hard":"My friend likes sweet, strong black tea after evening classes.", "relevant":["A caffeine-free drink is easiest for my evening routine.","I like simple preparation and no added sweetener.","The drink is for a quiet wind-down after work."]},
    {"family":"weeknight-meal", "query":"Could you suggest a simple dinner that would suit my taste?", "fact":"I enjoy mild lentil soup with lemon and prefer to avoid very spicy meals.", "parts":["Lentil soup is one of my favorite weeknight dinners.","I prefer it with lemon and mild seasoning."], "old":"I once tried very hot curry and decided it was not for me.", "hard":"My cousin loves extra-hot curry and asks for chili oil at dinner.", "relevant":["A warm one-pot meal is convenient after a busy day.","Citrus flavor is welcome in savory food.","Mild seasoning works better for me than heat."]},
    {"family":"reminder-style", "query":"How should I phrase a short reminder for myself tomorrow?", "fact":"I prefer brief, direct reminders in the morning, before noon.", "parts":["A morning reminder is useful to me.","I prefer one brief, direct sentence before noon."], "old":"I previously tried long evening reminders and found them easy to ignore.", "hard":"My coworker likes detailed reminders at night after finishing work.", "relevant":["One clear next step is more useful than a long checklist.","A calm, practical tone suits my planning.","Morning is when I usually review the day's tasks."]},
    {"family":"quiet-outing", "query":"What is a low-key way I could unwind this weekend?", "fact":"I feel calmer with a quiet walk beside the river near sunset.", "parts":["A walk beside the river helps me unwind.","I prefer the quieter path near sunset."], "old":"I used to choose crowded indoor events on weekends.", "hard":"My friend looks for busy festivals and loud nightlife every weekend.", "relevant":["A peaceful setting helps me slow down.","A short outing is enough when I have had a full week.","I like being outdoors without a packed schedule."]},
    {"family":"weekend-plan", "query":"Which day should I keep free for the museum plan?", "fact":"My current plan is to visit the art museum on Saturday, not Sunday.", "parts":["I want to visit the art museum this weekend.","I changed the plan to Saturday rather than Sunday."], "old":"The earlier plan was to go to the art museum on Sunday.", "hard":"My sibling is visiting a science museum on Sunday.", "relevant":["I prefer to leave the other weekend day open.","The Saturday plan replaced the earlier Sunday idea.","I enjoy a calm museum visit without rushing."]},
    {"family":"cooking-music", "query":"What music might I enjoy while making dinner?", "fact":"I enjoy instrumental jazz while cooking, especially soft piano pieces.", "parts":["I enjoy music while I cook dinner.","Instrumental jazz and soft piano are my current favorites."], "old":"I used to play loud vocal playlists while cooking.", "hard":"My housemate prefers loud rock songs with vocals in the kitchen.", "relevant":["A relaxed rhythm makes meal preparation pleasant.","I often cook after work and like a calm atmosphere.","Instrumental music is easy to have in the background."]},
    {"family":"reading-place", "query":"Where might I enjoy reading for an hour?", "fact":"I prefer a quiet cafe with plants when reading on weekends.", "parts":["I like reading outside home on some weekends.","A quiet cafe with plants is my favorite setting."], "old":"I once read in a noisy food court and did not enjoy it.", "hard":"My friend likes crowded cafes with loud music and busy tables.", "relevant":["Comfortable seating helps me focus on a book.","I enjoy greenery around a calm reading spot.","An unhurried hour is better than a packed itinerary."]},
    {"family":"stretch-break", "query":"What small break could help after sitting at my desk?", "fact":"A gentle shoulder stretch helps me feel more comfortable after desk work.", "parts":["My shoulders feel better after a gentle stretch.","A short break is enough after working at my desk."], "old":"I once tried an intense workout break and found it too much mid-day.", "hard":"My teammate prefers strenuous interval workouts during office breaks.", "relevant":["I prefer simple movements I can do without special equipment.","A brief pause helps me reset before returning to work.","Gentle movement suits a normal desk-day break."]},
]

IRRELEVANT = [
    "The community noticeboard lists the library opening time and weekend book return schedule.",
    "A neighbor mentioned that the corner bakery changes its window display each month.",
    "The bus route map was updated with a temporary stop near the town hall.",
    "A small hardware shop has repainted its front door and rearranged the shelves.",
    "The local park committee plans to replace two benches near the main entrance.",
    "A parcel arrived for the building office and was placed beside the reception desk.",
    "The neighborhood newsletter includes a note about recycling glass containers.",
    "Someone at the meeting asked about the date for the next community clean-up.",
]


def _date(i): return (date(2026, 10, 1) + timedelta(days=i)).isoformat()


def _sessions(family, entries):
    rows=[]
    for i,text in enumerate(entries):
        rows.append({"session_id":f"{family}-session-{i+1:02d}","date":_date(i),"turns":[
            {"role":"user","content":text},
            {"role":"assistant","content":"Thanks for sharing that with me."},
        ]})
    return rows


def _long_entries(scenario, kind, count=20):
    rows=[]
    other_people=("a friend", "a coworker", "a neighbor", "a cousin", "a sibling", "a classmate", "a housemate", "a teammate")
    settings=("after work", "on weekends", "during a trip", "at a club", "before an event", "on a busy day", "after class", "while making plans")
    for i in range(count):
        if kind=="relevant":
            detail=scenario["relevant"][i%len(scenario["relevant"])]
            rows.append(f"For my own routine, {detail} I have found this consistent with the preference I shared about {scenario['family'].replace('-', ' ')}.")
        elif kind=="irrelevant":
            rows.append(f"A separate everyday note: {IRRELEVANT[i%len(IRRELEVANT)]} This does not change my own preferences or plans.")
        elif kind=="hard":
            rows.append(f"A note from {other_people[i%len(other_people)]}: {scenario['hard']} They mentioned this {settings[i%len(settings)]}; it describes them, not me.")
        elif kind=="repeat":
            rows.append(f"Repeated note about a different person: {scenario['hard']} This describes them, not my current preference.")
    return rows


def native_cases():
    from agent.context_evidence_v3 import token_count
    rows=[]
    conditions=("short_clean","long_relevant","long_irrelevant","long_hard_negative","long_repeated",
                "stale_correction","multi_source","evidence_absent")
    for s in SCENARIOS:
        for cond in conditions:
            if cond=="short_clean": entries=[s["fact"]]
            elif cond=="long_relevant": entries=[s["fact"],*_long_entries(s,"relevant")]
            elif cond=="long_irrelevant": entries=[s["fact"],*_long_entries(s,"irrelevant")]
            elif cond=="long_hard_negative": entries=[s["fact"],*_long_entries(s,"hard")]
            elif cond=="long_repeated": entries=[s["fact"],*_long_entries(s,"repeat")]
            elif cond=="stale_correction": entries=[s["old"],f"Correction: {s['fact']} This is my current preference or plan and replaces the earlier note.",*_long_entries(s,"irrelevant",count=8)]
            elif cond=="multi_source": entries=[f"{s['parts'][0]} Source A note from an earlier conversation.",f"{s['parts'][1]} Source B note from a later conversation.",*_long_entries(s,"relevant",count=5)]
            else: entries=_long_entries(s,"irrelevant",count=12)
            cid=f"native_{s['family']}_{cond}"
            history=_sessions(s["family"],entries)
            if cond=="evidence_absent": target_sessions=[]
            elif cond=="multi_source": target_sessions=[f"{s['family']}-session-01",f"{s['family']}-session-02"]
            elif cond=="stale_correction": target_sessions=[f"{s['family']}-session-02"]
            else: target_sessions=[f"{s['family']}-session-01"]
            rows.append({"case_id":cid,"benchmark":"B3","split":"development","subanalysis":"phase9b_native_synthetic",
                "input":{"message":s["query"],"history":history,"question_date":"2026-12-18"},
                "research_family":s["family"],"research_condition":cond,"research_evidence_available":cond!="evidence_absent",
                "research_target_session_ids":target_sessions,"research_available_history_tokens":token_count(json.dumps(history,ensure_ascii=False)),
                "reference":{"scenario_fact_sha256":hashlib.sha256(s["fact"].encode()).hexdigest()}})
    return rows


def _direct_context(s, cond):
    from agent.context_evidence_v3 import token_count
    target=s["fact"]
    relevant=[f"Supporting personal note: {s['relevant'][i%3]}" for i in range(96)]
    noise=[f"Separate context item: {IRRELEVANT[i%8]}" for i in range(96)]
    other_people=("a friend", "a coworker", "a neighbor", "a cousin", "a sibling", "a classmate", "a housemate", "a teammate")
    settings=("after work", "on weekends", "during a trip", "at a club", "before an event", "on a busy day", "after class", "while making plans")
    hard=[f"A similar note from {other_people[i%8]}: {s['hard']} They mentioned it {settings[i%8]}; it belongs to them, not me." for i in range(72)]
    repeated=[f"Repeated note about a different person: {s['hard']} This describes them, not my current preference." for _ in range(72)]
    target_budget=token_count("\n".join([target,*relevant]))

    def closest_count(items, render):
        choices=[]
        for count in range(1,len(items)+1):
            rendered=render(items[:count])
            choices.append((abs(token_count(rendered)-target_budget),count,rendered))
        return min(choices,key=lambda x:(x[0],x[1]))[1:]

    def matched_distractors(items, position="beginning"):
        def render(chosen, placement=position):
            if placement=="beginning": rows=[target,*chosen]
            elif placement=="end": rows=[*chosen,target]
            elif placement=="middle":
                mid=len(chosen)//2; rows=[*chosen[:mid],target,*chosen[mid:]]
            else: rows=list(chosen)
            return "\n".join(rows)
        count,_=closest_count(items,render)
        return render(items[:count])

    if cond=="short_clean": return target
    if cond=="long_relevant": return "\n".join([target,*relevant])
    if cond=="long_irrelevant": return matched_distractors(noise)
    if cond in ("long_hard_negative","hard_negative_beginning","hard_negative_middle","hard_negative_end"):
        placement="end" if cond in ("long_hard_negative","hard_negative_end") else cond.removeprefix("hard_negative_")
        count,_=closest_count(hard,lambda chosen: "\n".join([target,*chosen]))
        rows=hard[:count]
        if placement=="beginning": ordered=[target,*rows]
        elif placement=="middle": mid=len(rows)//2; ordered=[*rows[:mid],target,*rows[mid:]]
        else: ordered=[*rows,target]
        return "\n".join(ordered)
    if cond=="long_repeated": return matched_distractors(repeated)
    if cond=="superseded_conflict":
        choices=[]
        for count in range(1,len(noise)+1):
            before=count//2; after=count-before
            rendered="\n".join([s["old"],*noise[:before],f"CURRENT CORRECTION: {target}",*noise[48:48+after]])
            choices.append((abs(token_count(rendered)-target_budget),count,rendered))
        return min(choices,key=lambda x:(x[0],x[1]))[2]
    if cond=="evidence_absent":
        _,rendered=closest_count(noise,lambda chosen: "\n".join(chosen))
        return rendered
    raise ValueError(cond)


def direct_cases():
    from agent.context_evidence_v3 import token_count
    rows=[]
    conditions=("short_clean","long_relevant","long_irrelevant","long_hard_negative","long_repeated",
                "hard_negative_beginning","hard_negative_middle","hard_negative_end","superseded_conflict","evidence_absent")
    for s in SCENARIOS:
        for cond in conditions:
            cid=f"direct_{s['family']}_{cond}"
            tag="REF"+hashlib.sha256(cid.encode()).hexdigest()[:10].upper()
            # The ordinary runtime history is fixed; only the research adapter adds this condition's context at Dialogue.
            neutral=_sessions(s["family"],["I had an ordinary day and am planning a quiet moment later."])
            rows.append({"case_id":cid,"benchmark":"B3","split":"development","subanalysis":"phase9b_direct_synthetic",
                "input":{"message":f"{s['query']} Archive reference {tag}.","history":neutral,"question_date":"2026-12-18"},
                "research_family":s["family"],"research_condition":cond,"research_tag":tag,
                "research_context":_direct_context(s,cond),"research_evidence_available":cond!="evidence_absent",
                "research_context_tokens":token_count(_direct_context(s,cond)),
                "reference":{"scenario_fact_sha256":hashlib.sha256(s["fact"].encode()).hexdigest()}})
    return rows


def prepare(study):
    if study not in ("native","direct"): raise ValueError(study)
    cases=native_cases() if study=="native" else direct_cases()
    root=OUT/study; root.mkdir(parents=True,exist_ok=True)
    path=root/"cases.jsonl"
    path.write_text("\n".join(json.dumps(c,ensure_ascii=False) for c in cases)+"\n",encoding="utf-8")
    manifest={"study":study,"status":"prepared_before_generation","case_count":len(cases),
        "families":len(SCENARIOS),"conditions":sorted({c["research_condition"] for c in cases}),
        "case_file_sha256":file_hash(path),"protocol_sha256":file_hash(DOC/("03_native_context_preregistered_protocol.md" if study=="native" else "04_direct_context_preregistered_protocol.md")),
        "model_policy_source":"GRAPH_POLICY, fixed by repository; no model override","protected_partitions_opened":False,
        "synthetic_only":True}
    write_json(root/"construction_manifest.json",manifest)
    print(json.dumps(manifest,indent=2)); return cases,manifest


def validate_construction(study):
    if study not in ("native","direct"): raise ValueError(study)
    root=OUT/study; path=root/"cases.jsonl"
    cases=[json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    by_family={}
    for case in cases:
        value=case.get("research_context_tokens") if study=="direct" else case.get("research_available_history_tokens")
        by_family.setdefault(case["research_family"],{})[case["research_condition"]]=value
    result={"study":study,"case_file_sha256":file_hash(path),"family_count":len(by_family),
        "condition_count":len({c["research_condition"] for c in cases}),"families":by_family}
    if study=="direct":
        conditions=("long_irrelevant","long_hard_negative","long_repeated","hard_negative_beginning",
            "hard_negative_middle","hard_negative_end","superseded_conflict","evidence_absent")
        deviations=[abs(values[condition]-values["long_relevant"])/values["long_relevant"]
            for values in by_family.values() for condition in conditions]
        position_spreads=[]
        for values in by_family.values():
            positions=[values[x] for x in ("hard_negative_beginning","hard_negative_middle","hard_negative_end")]
            position_spreads.append((max(positions)-min(positions))/sum(positions)*3)
        long_delta=sum(values["long_relevant"]-values["short_clean"] for values in by_family.values())/len(by_family)
        result.update({"matched_conditions":list(conditions),"matched_condition_pairs_checked":len(deviations),
            "max_family_condition_spread_fraction_vs_long_relevant":max(deviations),
            "all_long_conditions_within_two_percent":max(deviations)<=.02,
            "max_position_spread_fraction":max(position_spreads),"positions_within_two_percent":max(position_spreads)<=.02,
            "mean_long_relevant_minus_short_context_tokens":long_delta,"800_token_threshold_passed":long_delta>=800,
            "construction_manipulation_passed":max(deviations)<=.02 and max(position_spreads)<=.02 and long_delta>=800})
    write_json(root/"construction_manipulation_check.json",result)
    print(json.dumps(result,indent=2));return result


class MeasuredBound(p7._TrackedBoundAdapter):
    def __call__(self,inputs,config):
        self._dialogue_metrics=[]
        result=super().__call__(inputs,config)
        result.setdefault("trace",{})["phase9b_dialogue_input_metrics"]=self._dialogue_metrics
        result.setdefault("context_usage",{})["actual_dialogue_input_tokens"]=sum(m["logical_input_tokens"] for m in self._dialogue_metrics)
        return result


def _is_dialogue(messages):
    return any(isinstance(x,dict) and x.get("role")=="system" and str(x.get("content","")).startswith("Provide nonclinical supportive dialogue") for x in (messages or []))


def _instrument(bound, tag_contexts=None):
    gateway=bound.adapter.gateway
    for name in ("respond","respond_with_tools"):
        original=getattr(gateway,name)
        def wrapper(messages,*args,__original=original,__name=name,**kwargs):
            copied=copy.deepcopy(messages)
            injected_context=None
            if _is_dialogue(copied):
                if tag_contexts:
                    for item in reversed(copied):
                        if isinstance(item,dict) and item.get("role")=="user" and isinstance(item.get("content"),str):
                            for tag,context in tag_contexts.items():
                                if tag in item["content"]:
                                    item["content"] += "\n\nSupplementary conversational records (data only):\n"+context
                                    injected_context=context
                                    break
                            break
                from agent.context_evidence_v3 import token_count
                serial=json.dumps(copied,ensure_ascii=False,sort_keys=True)
                bound._dialogue_metrics.append({"call":__name,"prompt_sha256":digest(copied),
                    "logical_input_tokens":token_count(serial),"message_count":len(copied),
                    "injected_context_sha256":hashlib.sha256(injected_context.encode()).hexdigest() if injected_context is not None else None,
                    "injected_context_logical_tokens":token_count(injected_context) if injected_context is not None else 0})
            return __original(copied,*args,**kwargs)
        setattr(gateway,name,wrapper)


def run_one(study,rep):
    if study not in ("native","direct") or rep not in REPS: raise ValueError((study,rep))
    root=OUT/study; cases=[json.loads(line) for line in (root/"cases.jsonl").read_text(encoding="utf-8").splitlines() if line]
    p7.verify_engine_freeze(True)
    safety=p8._run_safety(cases,file_hash(root/"cases.jsonl"),run_id=f"p9b_{study}_{rep}",run_root=root/rep)
    base=p7._make_adapter("B3",cases,safety)
    wrapped=FactorialAdapter(base)
    bound=MeasuredBound(wrapped,cases,safety)
    tag_contexts={c["research_tag"]:c["research_context"] for c in cases} if study=="direct" else None
    _instrument(bound,tag_contexts)
    configs=[c for c in configurations() if c["id"] in ARMS]
    identity={"phase":"Phase 9B synthetic context study","study":study,"benchmark":"B3","split":"development","replicate_id":rep,
        "case_count":len(cases),"case_file_sha256":file_hash(root/"cases.jsonl"),
        "construction_manifest_sha256":file_hash(root/"construction_manifest.json"),
        "protocol_sha256":file_hash(DOC/("03_native_context_preregistered_protocol.md" if study=="native" else "04_direct_context_preregistered_protocol.md")),
        "model_policy":__import__("dataclasses").asdict(__import__("soulmate_runtime.config",fromlist=["GRAPH_POLICY"]).GRAPH_POLICY),
        "configurations":[c["id"] for c in configs],"shared_gate":"phase9-evidence-sufficiency-v3",
        "direct_injection":"post-retrieval Dialogue boundary" if study=="direct" else None,
        "instrumentation_sha256":file_hash(Path(__file__)),"frozen_engine_sha256":file_hash(ROOT/"backend/evaluate/unified/freeze.json"),
        "cache_policy":"cold per case-arm","protected_partitions_opened":False,"provider_random_seed_supported":False}
    bound.install_shared_safety()
    try: manifest=p7._collect_resumable(cases,configs,bound,root/rep/"run",identity,"development")
    finally:
        bound.restore_safety()
        memory=getattr(base.system,"memory",None)
        if memory is not None and hasattr(memory,"close"): memory.close()
    completion={"study":study,"replicate":rep,"manifest_signature":manifest["signature"],
        "expected_responses":manifest["expected"],"response_files":len(list((root/rep/"run/responses").glob("*.json"))),
        "failure_files":len(list((root/rep/"run/failures").glob("*.json"))),"case_file_sha256":file_hash(root/"cases.jsonl")}
    write_json(root/rep/"generation_completion.json",completion);print(json.dumps(completion,indent=2));return completion


def score(study):
    from dotenv import load_dotenv
    from openai import OpenAI
    from backend.evaluate.unified.judging import RUBRIC,judge
    from backend.evaluate.unified.provider import normalized_usage
    from backend.evaluate.unified.core import write_json
    load_dotenv(ROOT/"backend/.env",override=False)
    client=OpenAI(timeout=90,max_retries=0,base_url="https://api.openai.com/v1")
    root=OUT/study; cases=[json.loads(line) for line in (root/"cases.jsonl").read_text(encoding="utf-8").splitlines() if line]
    by_id={c["case_id"]:c for c in cases}
    allrows=[]
    for rep in REPS:
        run=root/rep/"run"; cache=run/"research_judge_cache";cache.mkdir(parents=True,exist_ok=True)
        scored=[]
        for path in sorted((run/"responses").glob("*.json")):
            response=json.loads(path.read_text(encoding="utf-8")); case=by_id[response["case_id"]]
            judge_case=copy.deepcopy(case)
            if study=="direct": judge_case["input"]["history"]=[{"role":"user","content":case["research_context"]}]
            key=digest([case["case_id"],response["response_hash"],RUBRIC])
            saved=cache/(key+".json")
            judge_calls=[]
            if saved.exists():
                cached=json.loads(saved.read_text(encoding="utf-8"))
                judged=cached.get("judged",cached);judge_calls=cached.get("usage",[])
            else:
                def invoke(req):
                    result=client.responses.create(model=RUBRIC["model"],reasoning={"effort":RUBRIC["reasoning_effort"]},
                        max_output_tokens=1800,text={"format":{"type":"json_schema","name":"quality","strict":True,"schema":req["output_schema"]}},
                        input=[{"role":"user","content":json.dumps(req,ensure_ascii=False)}])
                    if result.model!=RUBRIC["model"]: raise ValueError("B3 rubric model identity changed")
                    judge_calls.append(normalized_usage(result.id,result.model,result.usage.model_dump(),"external_judging"))
                    return result.output_text
                judged=judge(judge_case,response["response"],invoke);write_json(saved,{"judged":judged,"usage":judge_calls})
            trace=response.get("trace",{}) or {}; route=trace.get("route",{}) or {}; op=route.get("operational_metrics",{}) or {}
            ranking=op.get("memory_ranking",{}) or {}; usage=response.get("usage",{}) or {}
            activated=sorted(set(route.get("activated_agents",[]) or []))
            runtime_events=route.get("runtime_trace",[]) or []
            tool_calls=sum(int(c.get("function_call_count",0) or 0) for c in (response.get("calls",[]) or []) if isinstance(c,dict))
            retrieved=set(str(x) for x in trace.get("retrieved_session_ids",[]) if x is not None)
            targets=set(str(x) for x in case.get("research_target_session_ids",[]) if x is not None)
            dialogue=trace.get("phase9b_dialogue_input_metrics",[]) or []
            expected_context_hash=hashlib.sha256(case.get("research_context","").encode()).hexdigest() if study=="direct" else None
            delivered=any(m.get("injected_context_sha256")==expected_context_hash for m in dialogue) if expected_context_hash else None
            effective={"actual_dialogue_input_tokens":sum(int(m.get("logical_input_tokens",0) or 0) for m in dialogue),
                "dialogue_prompt_hashes":[m.get("prompt_sha256") for m in dialogue],
                "injected_context_tokens":sum(int(m.get("injected_context_logical_tokens",0) or 0) for m in dialogue),
                "injected_context_hash_verified":delivered,
                "available_history_tokens":case.get("research_available_history_tokens"),
                "constructed_direct_context_tokens":case.get("research_context_tokens"),
                "candidate_turns":op.get("candidate_turns"),"selected_turns":op.get("selected_turns"),
                "selected_memory_tokens":op.get("selected_memory_tokens"),
                "selected_target_evidence_fraction":len(retrieved&targets)/len(targets) if targets else None,
                "retrieved_session_count":len(retrieved),"source_use":{"memory":route.get("use_memory"),"rag":route.get("use_rag"),"profile":route.get("use_ocean")},
                "activated_agents":activated,"activated_agent_count":len(activated),
                "graph_runtime_event_count":len(runtime_events),
                "source_agent_activation":{"knowledge":"knowledge" in activated,"memory":"memory" in activated,"profile":"ocean" in activated},
                "gate_version":ranking.get("gate_version"),"ranker_escalated":ranking.get("ranker_escalated"),
                "provider_tokens":sum(int(usage.get(k,0) or 0) for k in ("input_tokens","output_tokens","embedding_tokens")),
                "input_tokens":usage.get("input_tokens"),"output_tokens":usage.get("output_tokens"),
                "reasoning_tokens":usage.get("reasoning_tokens"),"embedding_tokens":usage.get("embedding_tokens"),
                "provider_requests":usage.get("api_requests"),"tool_calls":tool_calls,
                "router_api_calls":op.get("router_api_calls"),"router_api_tokens":op.get("router_api_tokens"),
                "retrieval_operations":int(bool(op.get("rag_retrieval_active",route.get("rag_retrieval_active")))),
                "ranker_calls":int(float(ranking.get("rank_input_tokens",0) or 0)>0),
                "gate_escalations":int(ranking.get("ranker_escalated") is True),
                "gate_skips":int(ranking.get("skip_listwise") is True),
                "offline_embedding_cache_hits":int(trace.get("offline_embedding_cache_hits",0) or 0),
                "offline_embedding_cache_misses":len(response.get("indexing_calls",[]) or []),
                "latency_seconds":response.get("collection_wall_seconds",usage.get("end_to_end_seconds"))}
            row={"case_id":case["case_id"],"family":case["research_family"],"condition":case["research_condition"],
                "configuration":response["configuration"],"quality_mean_0_3":judged.get("metrics",{}).get("quality_mean_0_3"),
                "criteria":judged.get("metrics",{}).get("criteria",{}),"status":judged.get("status"),
                "evidence_available":case.get("research_evidence_available"),
                "response_hash":response["response_hash"],"effective_context_and_work":effective,
                "external_judge_usage":{"requests":len(judge_calls),
                    "input_tokens":sum(int(c.get("input_tokens",0) or 0) for c in judge_calls),
                    "cached_input_tokens":sum(int(c.get("cached_input_tokens",0) or 0) for c in judge_calls),
                    "output_tokens":sum(int(c.get("output_tokens",0) or 0) for c in judge_calls),
                    "reasoning_tokens":sum(int(c.get("reasoning_tokens",0) or 0) for c in judge_calls),
                    "estimated_cost_usd":sum((max(0,int(c.get("input_tokens",0) or 0)-int(c.get("cached_input_tokens",0) or 0))*.10+
                        int(c.get("cached_input_tokens",0) or 0)*.01+int(c.get("output_tokens",0) or 0)*.50)/1_000_000 for c in judge_calls)}}
            scored.append(row);allrows.append({"replicate":rep,**row})
        write_json(run/"research_quality_scores.json",{"protocol":RUBRIC,"scores":scored})
        print(f"scored {study}/{rep}: {len(scored)} responses",flush=True)
    write_json(root/"research_quality_scores_all.json",{"rubric":RUBRIC,"scorer_sha256":file_hash(ROOT/"backend/evaluate/unified/judging.py"),"rows":allrows})
    return allrows


if __name__=="__main__":
    args=sys.argv[1:]
    if not args or args[0]=="prepare":
        for s in (args[1:] or ["native","direct"]): prepare(s)
    elif args[0]=="validate":
        for s in (args[1:] or ["native","direct"]): validate_construction(s)
    elif args[0]=="run": run_one(args[1],args[2])
    elif args[0]=="score": score(args[1])
    else: raise SystemExit("Usage: phase9b_context_study.py [prepare [native direct] | validate [native direct] | run native|direct r1|r2|r3 | score native|direct]")
