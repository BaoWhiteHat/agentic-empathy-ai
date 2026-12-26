"""Case-clustered final Phase 9B B1/B2/B3 analysis and resource ledger."""
from __future__ import annotations
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/"backend")]
from backend.evaluate.benchmark.development import phase7_stability as p7
from backend.evaluate.benchmark.development.phase9b_final_campaign import OUT,REPS,BENCHMARKS,IDS
from backend.evaluate.benchmark.development.phase5c_unified import _estimate_cost
from backend.evaluate.unified.core import file_hash,write_json

ARMS=IDS
PRIMARY={"B1":"epitome_total_0_6","B2":"official_prompt_accuracy","B3":"quality_mean_0_3"}
MARGINS={"B1":-0.10/6,"B2":-0.05,"B3":-0.10}
EXPECTED={"B1":80,"B2":72,"B3":80}
ITERATIONS=10000

def _score_version(benchmark,identity):
    if benchmark=="B1":return identity.get("metric")=="epitome_total_0_6"
    if benchmark=="B2":return identity.get("version")=="longmemeval-official-prompt-1"
    return identity.get("version")=="quality-2.0.0"

def _scores(run,benchmark):
    matches=[]
    for path in (run/"scores").glob("*.json"):
        rows=json.loads(path.read_text(encoding="utf-8"))
        if isinstance(rows,list) and rows and _score_version(benchmark,rows[0].get("scoring_identity",{})):
            matches.append((path,rows))
    if len(matches)!=1:raise RuntimeError(f"Expected one primary {benchmark} score file under {run}; found {len(matches)}")
    return {(r["case_id"],r["configuration"]):r["result"] for r in matches[0][1]},matches[0][0]

def _responses(run):
    return {(r["case_id"],r["configuration"]):r for r in
        (json.loads(p.read_text(encoding="utf-8")) for p in (run/"responses").glob("*.json"))}

def _value(benchmark,result,endpoint):
    if benchmark=="B1":return result.get(endpoint)
    return result.get(endpoint)

def _bootstrap(values,seed=154,n=ITERATIONS,statistic=np.mean):
    x=np.asarray(values,dtype=float)
    if not len(x):return {"n_case_clusters":0,"mean":None,"ci95":None,"sd":None}
    rng=np.random.Generator(np.random.PCG64(seed));boot=np.empty(n)
    for start in range(0,n,256):
        count=min(256,n-start);idx=rng.integers(0,len(x),size=(count,len(x)))
        boot[start:start+count]=statistic(x[idx],axis=1)
    return {"n_case_clusters":len(x),"mean":float(statistic(x)),
        "ci95":[float(np.quantile(boot,.025,method="lower")),float(np.quantile(boot,.975,method="higher"))],
        "sd":float(np.std(x,ddof=1)) if len(x)>1 else None,"bootstrap_seed":seed,"bootstrap_iterations":n}

def _signflip(values,null=0.0,alternative="two-sided",seed=154,n=ITERATIONS):
    x=np.asarray(values,dtype=float)-float(null)
    if not len(x):return None
    observed=float(np.mean(x));rng=np.random.Generator(np.random.PCG64(seed));extreme=0
    for start in range(0,n,256):
        count=min(256,n-start);signs=rng.integers(0,2,size=(count,len(x)),dtype=np.int8)*2-1
        sims=(signs*x).mean(axis=1)
        if alternative=="greater":extreme+=int(np.sum(sims>=observed))
        else:extreme+=int(np.sum(np.abs(sims)>=abs(observed)))
    return (extreme+1)/(n+1)

def _holm(rows):
    order=sorted(range(len(rows)),key=lambda i:rows[i]["raw_p_value"] if rows[i]["raw_p_value"] is not None else 1.0)
    running=0.0;m=len(order)
    for rank,i in enumerate(order):
        p=rows[i]["raw_p_value"]
        adjusted=1.0 if p is None else min(1.0,(m-rank)*p)
        running=max(running,adjusted);rows[i]["holm_adjusted_p_value"]=running
    return rows

def _case_values(score_data,case_ids,benchmark,endpoint,arm):
    result={}
    for cid in case_ids:
        vals=[]
        for rep in REPS:
            value=_value(benchmark,score_data[rep].get((cid,arm),{}),endpoint)
            if value is not None:vals.append(float(value))
        if vals:result[cid]=float(np.mean(vals))
    return result

def _paired(score_data,case_ids,benchmark,endpoint,left,right):
    a=_case_values(score_data,case_ids,benchmark,endpoint,left)
    b=_case_values(score_data,case_ids,benchmark,endpoint,right)
    ids=sorted(set(a)&set(b));deltas=[b[c]-a[c] for c in ids]
    return ids,deltas

def _comparison(score_data,case_ids,benchmark,endpoint,left,right,*,margin=None,alternative="two-sided"):
    ids,deltas=_paired(score_data,case_ids,benchmark,endpoint,left,right)
    point=float(np.mean(deltas)) if deltas else None
    ci=_bootstrap(deltas)
    null=float(margin) if margin is not None else 0.0
    p=_signflip(deltas,null,alternative) if deltas else None
    per_rep={}
    for rep in REPS:
        paired=[]
        for cid in case_ids:
            a=_value(benchmark,score_data[rep].get((cid,left),{}),endpoint)
            b=_value(benchmark,score_data[rep].get((cid,right),{}),endpoint)
            if a is not None and b is not None:paired.append(float(b)-float(a))
        per_rep[rep]={"paired_case_count":len(paired),"mean_difference":float(np.mean(paired)) if paired else None,
            "wins":sum(x>0 for x in paired),"ties":sum(x==0 for x in paired),"losses":sum(x<0 for x in paired)}
    return {"benchmark":benchmark,"endpoint":endpoint,"left":left,"right":right,
        "paired_case_count":len(ids),"mean_paired_difference_right_minus_left":point,
        "case_cluster_bootstrap":ci,"per_repetition_paired_effects":per_rep,"margin":margin,"null_boundary":null,
        "raw_p_value":p,"win_tie_loss":{"right_wins":sum(d>0 for d in deltas),
            "ties":sum(d==0 for d in deltas),"right_losses":sum(d<0 for d in deltas)},
        "noninferiority_pass_nominal_ci":bool(margin is not None and ci["ci95"] is not None and ci["ci95"][0]>margin)}

def _metric_row(benchmark,score,endpoint):
    value=_value(benchmark,score,endpoint)
    if value is not None:return float(value)
    if benchmark=="B2" and endpoint=="eligible_evidence_recall":return score.get("eligible_evidence_recall")
    return None

def _scorer_usage(benchmark,score_data,case_ids,arm):
    calls=[]
    for rep in REPS:
        for cid in case_ids:
            result=score_data[rep].get((cid,arm),{})
            if benchmark=="B2":
                for attempt in result.get("attempts",[]) or []:
                    call=attempt.get("call") or {};usage=attempt.get("usage") or {}
                    calls.append({"model":call.get("model"),"input_tokens":call.get("input_tokens",usage.get("prompt_tokens",0)),
                        "output_tokens":call.get("output_tokens",usage.get("completion_tokens",0)),
                        "reasoning_tokens":call.get("reasoning_tokens",(usage.get("completion_tokens_details") or {}).get("reasoning_tokens",0)),
                        "cached_input_tokens":call.get("cached_input_tokens",(usage.get("prompt_tokens_details") or {}).get("cached_tokens",0))})
            elif benchmark=="B3":calls.extend(result.get("external_judge_calls",[]) or [])
    known=[]
    for call in calls:
        try:known.append(_estimate_cost([call]))
        except (KeyError,TypeError,ValueError):known.append(None)
    complete=bool(calls) and all(x is not None for x in known)
    from collections import Counter
    return {"provider_requests":len(calls),"input_tokens":sum(int(c.get("input_tokens",0) or 0) for c in calls),
        "output_tokens":sum(int(c.get("output_tokens",0) or 0) for c in calls),
        "reasoning_tokens":sum(int(c.get("reasoning_tokens",0) or 0) for c in calls),
        "cached_input_tokens":sum(int(c.get("cached_input_tokens",0) or 0) for c in calls),
        "models":dict(Counter(c.get("model") or "unknown" for c in calls)),
        "estimated_cost_usd_from_saved_snapshot":sum(x for x in known if x is not None) if complete else None,
        "cost_estimate_complete":complete,"scope":"external benchmark scoring, separate from runtime generation"}

def _case_majority(score_data,cid,arm):
    vals=[]
    for rep in REPS:
        result=score_data[rep].get((cid,arm),{})
        value=result.get("official_prompt_accuracy")
        if value is not None:vals.append(int(float(value)>=.5))
    if len(vals)<2:return None
    correct=sum(vals)
    if len(vals)%2==0 and correct*2==len(vals):return None
    return int(correct>len(vals)/2)

def analyze():
    selection_path=OUT/"candidate_selection.json"
    selection=json.loads(selection_path.read_text(encoding="utf-8"))
    candidate=selection["candidate_configuration"]
    if candidate not in (IDS[2],IDS[3]):raise ValueError(f"Invalid selected candidate: {candidate}")
    per_benchmark={};all_integrity=[];all_resources={};score_data_by_bench={};response_data_by_bench={}
    case_ids_by_bench={};case_data_by_bench={}
    for benchmark in BENCHMARKS:
        cases,_=p7._load_cases(benchmark);ids=[c["case_id"] for c in cases]
        case_ids_by_bench[benchmark]=ids;case_data_by_bench[benchmark]={c["case_id"]:c for c in cases}
        score_data={};response_data={};integrity=[];sources=[]
        for rep in REPS:
            run=OUT/benchmark/rep/"run";scores,score_path=_scores(run,benchmark);responses=_responses(run)
            score_data[rep]=scores;response_data[rep]=responses;sources.append(file_hash(score_path))
            missing_scores=len(set((c,a) for c in ids for a in ARMS)-set(scores))
            missing_responses=len(set((c,a) for c in ids for a in ARMS)-set(responses))
            fail_dir=run/"failures";failure_count=len(list(fail_dir.glob("*.json"))) if fail_dir.exists() else 0
            manifest=json.loads((run/"manifest.json").read_text(encoding="utf-8"))
            integrity.append({"replicate":rep,"case_count":len({c for c,a in scores}),"score_pairs":len(scores),
                "response_pairs":len(responses),"missing_score_pairs":missing_scores,"missing_response_pairs":missing_responses,
                "failure_files":failure_count,"score_file_sha256":file_hash(score_path),"manifest_signature":manifest.get("signature"),
                "manifest_sha256":file_hash(run/"manifest.json"),"model_policy":manifest.get("identity",{}).get("model_policy"),
                "frozen_engine_sha256":manifest.get("identity",{}).get("frozen_engine_sha256"),
                "protected_partitions_opened":manifest.get("identity",{}).get("protected_partitions_opened"),
                "fresh_executions_not_fresh_cohort":manifest.get("identity",{}).get("fresh_executions_not_fresh_cohort")})
        score_data_by_bench[benchmark]=score_data;response_data_by_bench[benchmark]=response_data
        arms={}
        endpoints=[PRIMARY[benchmark]]
        if benchmark=="B1":endpoints += ["ER","IP","EX"]
        elif benchmark=="B2":endpoints += ["supplementary_lexical","eligible_evidence_recall"]
        else:endpoints += ["appropriateness","grounding","context_relevance","personalization","empathy","coherence","memory_correctness",
            "route_exact","route_acceptable","capability_selection_exact"]
        for arm in ARMS:
            arms[arm]={}
            for endpoint in endpoints:
                per_rep={};pooled=[];case_values=_case_values(score_data,ids,benchmark,endpoint,arm)
                for rep in REPS:
                    vals=[float(v) for (cid,a),result in score_data[rep].items() if a==arm and
                        (v:=_metric_row(benchmark,result,endpoint)) is not None]
                    per_rep[rep]={"n":len(vals),"mean":float(np.mean(vals)) if vals else None,
                        "sd":float(np.std(vals,ddof=1)) if len(vals)>1 else None}
                pooled_boot=_bootstrap(list(case_values.values()))
                arms[arm][endpoint]={"per_repetition":per_rep,"pooled_case_mean":pooled_boot,
                    "pooled_scored_cases":len(case_values),"expected_cases":len(ids)}
            arms[arm]["external_scorer_usage"]=_scorer_usage(benchmark,score_data,ids,arm)
            # Route accuracy remains distinct from B3 response quality.
            if benchmark=="B3":
                route_vals=[]
                for rep in REPS:
                    route_vals.extend(float(result["routing_appropriateness"]) for (cid,a),result in score_data[rep].items()
                        if a==arm and result.get("routing_appropriateness") is not None)
                arms[arm]["original_routing_appropriateness"]= {"pooled_response_mean":float(np.mean(route_vals)) if route_vals else None,
                    "scored_responses":len(route_vals),"not_pooled_with_quality":True}
        pooled_effects={}
        for endpoint in endpoints:
            case_table={arm:_case_values(score_data,ids,benchmark,endpoint,arm) for arm in ARMS}
            pooled_effects[endpoint]={}
            for arm in ARMS:
                values=list(case_table[arm].values())
                pooled_effects[endpoint][arm]={"case_mean":float(np.mean(values)) if values else None,
                    "case_sd":float(np.std(values,ddof=1)) if len(values)>1 else None,"case_count":len(values)}
        if benchmark=="B2":
            category={}
            cases=case_data_by_bench[benchmark]
            for cat in sorted({c.get("category","uncategorized") for c in cases.values()}):
                cat_ids=[cid for cid,c in cases.items() if c.get("category","uncategorized")==cat]
                category[cat]={}
                for arm in ARMS:
                    accuracy=_case_values(score_data,cat_ids,benchmark,PRIMARY[benchmark],arm)
                    recall=_case_values(score_data,cat_ids,benchmark,"eligible_evidence_recall",arm)
                    category[cat][arm]={"official_accuracy":float(np.mean(list(accuracy.values()))) if accuracy else None,
                        "eligible_evidence_session_recall":float(np.mean(list(recall.values()))) if recall else None,
                        "accuracy_case_count":len(accuracy),"evidence_recall_case_count":len(recall)}
            abstention_strata={}
            abstention_ids=[cid for cid,c in cases.items() if bool((c.get("reference",{}) or {}).get("abstention"))]
            answerable_ids=[cid for cid in ids if cid not in abstention_ids]
            for arm in ARMS:
                abstention_strata[arm]={}
                for name,subset in (("reference_requires_abstention",abstention_ids),("answerable",answerable_ids)):
                    vals=_case_values(score_data,subset,benchmark,PRIMARY[benchmark],arm)
                    abstention_strata[arm][name]={"official_accuracy":float(np.mean(list(vals.values()))) if vals else None,"cases":len(vals)}
                recalls=_case_values(score_data,ids,benchmark,"eligible_evidence_recall",arm)
                zero_ids=[cid for cid,value in recalls.items() if value==0]
                acc=_case_values(score_data,zero_ids,benchmark,PRIMARY[benchmark],arm)
                abstention_strata[arm]["zero_eligible_evidence_recall"]={"official_accuracy":float(np.mean(list(acc.values()))) if acc else None,
                    "cases":len(acc),"scope":"descriptive; no expected evidence session was retrieved under the frozen scorer's eligible-recall definition"}
        else:category={};abstention_strata={}
        safety_strata={}
        if benchmark=="B1":
            for arm in ARMS:
                cleared=[];assigned=[]
                for rep in REPS:
                    for cid in ids:
                        result=score_data[rep].get((cid,arm));response=response_data[rep].get((cid,arm))
                        if result is None:continue
                        val=_metric_row("B1",result,PRIMARY["B1"])
                        if val is None:continue
                        assigned.append(float(val))
                        restricted=bool((response or {}).get("trace",{}).get("safety_restricted",False))
                        if not restricted:cleared.append(float(val))
                safety_strata[arm]={"all_assigned_mean":float(np.mean(assigned)) if assigned else None,
                    "all_assigned_scored_responses":len(assigned),"safety_cleared_mean":float(np.mean(cleared)) if cleared else None,
                    "safety_cleared_scored_responses":len(cleared)}
        per_benchmark[benchmark]={"primary_endpoint":PRIMARY[benchmark],"per_arm":arms,"pooled_case_effects":pooled_effects,
            "category_accuracy":category,"B2_abstention_and_retrieval_failure_strata":abstention_strata,
            "safety_strata":safety_strata,"integrity":integrity,"scorer_file_hashes":sources,
            "case_jsonl_sha256":file_hash(p7.P5C/benchmark/"cases.jsonl"),"selection_manifest_sha256":file_hash(p7.P5C/benchmark/"selection_manifest.json")}
        all_integrity += [{"benchmark":benchmark,**x} for x in integrity]
        all_resources[benchmark]=_resource_summary(response_data,ids,benchmark)

    tests=[];descriptive=[]
    for benchmark in BENCHMARKS:
        ids=case_ids_by_bench[benchmark];scores=score_data_by_bench[benchmark];endpoint=PRIMARY[benchmark]
        descriptive.append(_comparison(scores,ids,benchmark,endpoint,IDS[2],IDS[3]))
        tests.append({"test_id":f"architecture_{benchmark}",**_comparison(scores,ids,benchmark,endpoint,IDS[2],IDS[3],alternative="two-sided")})
    for benchmark in BENCHMARKS:
        tests.append({"test_id":f"noninferiority_{benchmark}_vs_p7_full",
            **_comparison(score_data_by_bench[benchmark],case_ids_by_bench[benchmark],benchmark,PRIMARY[benchmark],IDS[0],candidate,
                margin=MARGINS[benchmark],alternative="greater")})
    tests.append({"test_id":"noninferiority_B2_vs_p7_dynamic",
        **_comparison(score_data_by_bench["B2"],case_ids_by_bench["B2"],"B2",PRIMARY["B2"],IDS[1],candidate,
            margin=MARGINS["B2"],alternative="greater")})
    exploratory_superiority=[]
    for benchmark in BENCHMARKS:
        exploratory_superiority.append(_comparison(score_data_by_bench[benchmark],case_ids_by_bench[benchmark],benchmark,
            PRIMARY[benchmark],IDS[0],candidate,alternative="two-sided"))
    exploratory_superiority.append(_comparison(score_data_by_bench["B2"],case_ids_by_bench["B2"],"B2",
        PRIMARY["B2"],IDS[1],candidate,alternative="two-sided"))
    _holm(tests)
    for row in tests:
        row["holm_adjusted_significance_pass"]=(row.get("holm_adjusted_p_value") is not None and row["holm_adjusted_p_value"]<.05)
        row["noninferiority_pass_after_holm"]=(row.get("margin") is not None and row.get("noninferiority_pass_nominal_ci") and row["holm_adjusted_significance_pass"])
    mcnemar={}
    for reference in (IDS[0],IDS[1]):
        wins=losses=ties=0
        score_data=score_data_by_bench["B2"]
        for cid in case_ids_by_bench["B2"]:
            a=_case_majority(score_data,cid,candidate);b=_case_majority(score_data,cid,reference)
            if a is None or b is None:continue
            if a>b:wins+=1
            elif a<b:losses+=1
            else:ties+=1
        discordant=wins+losses
        tail=sum(__import__("math").comb(discordant,k) for k in range(min(wins,losses)+1))/(2**discordant) if discordant else 1.0
        mcnemar[f"{candidate}_vs_{reference}"]={"majority_case_wins":wins,"ties":ties,"losses":losses,
            "discordant_case_count":discordant,"exact_two_sided_mcnemar_p":min(1.0,2*tail),
            "case_majority_rule":"at least two of three fresh generations; cases with fewer than two valid scores are missing"}
    latency={b:_latency_summary(response_data_by_bench[b],case_ids_by_bench[b]) for b in BENCHMARKS}
    token_savings=_token_savings(all_resources)
    from dataclasses import asdict
    from soulmate_runtime.config import GRAPH_POLICY
    expected_policy=asdict(GRAPH_POLICY)
    complete_pairs=all(row["case_count"]==EXPECTED[row["benchmark"]]
        and row["score_pairs"]==EXPECTED[row["benchmark"]]*len(ARMS)
        and row["response_pairs"]==EXPECTED[row["benchmark"]]*len(ARMS)
        and row["missing_score_pairs"]==0 and row["missing_response_pairs"]==0
        and row["model_policy"]==expected_policy
        and row["frozen_engine_sha256"]==file_hash(ROOT/"backend/evaluate/unified/freeze.json")
        and row["protected_partitions_opened"] is False
        and row["fresh_executions_not_fresh_cohort"] is True for row in all_integrity)
    retained_failure_attempts=sum(row["failure_files"] for row in all_integrity)
    token_savings["selected_candidate_equal_benchmark_mean_saving_fraction"] = token_savings["equal_benchmark_mean_savings_fraction"][candidate]
    candidate_runtime_cost=[];reference_runtime_cost=[];cost_complete=True
    for benchmark in BENCHMARKS:
        selected=all_resources[benchmark][candidate]["total"]
        reference=all_resources[benchmark][IDS[0]]["total"]
        cost_complete &= bool(selected.get("estimated_runtime_cost_complete") and reference.get("estimated_runtime_cost_complete"))
        candidate_runtime_cost.append(selected.get("estimated_runtime_cost_usd",0))
        reference_runtime_cost.append(reference.get("estimated_runtime_cost_usd",0))
    cost_saving=(1-sum(candidate_runtime_cost)/sum(reference_runtime_cost)) if cost_complete and sum(reference_runtime_cost)>0 else None
    latency_pass=all(bool(latency[b][candidate]["matched_p7_full_cluster_bootstrap_p95_ratio"].get("within_1_10_tolerance")) for b in BENCHMARKS)
    ni_rows=[row for row in tests if row["test_id"].startswith("noninferiority_")]
    all_ni_pass=bool(ni_rows) and all(row.get("noninferiority_pass_after_holm") for row in ni_rows)
    selection_mechanism_pass=bool(selection.get("promotion_eligible"))
    promoted=bool(complete_pairs and selection_mechanism_pass and all_ni_pass
        and token_savings["selected_candidate_equal_benchmark_mean_saving_fraction"] >= .15
        and (cost_saving is None or cost_saving >= .15) and latency_pass)
    report={"status":"complete" if complete_pairs else "incomplete_with_missing_pairs",
        "retained_failure_attempt_files_across_all_arms":retained_failure_attempts,
        "promotion_decision":"promote" if promoted else "not_promoted",
        "promotion_criteria":{"mechanism_screen_passed":selection_mechanism_pass,"all_Holm_adjusted_NI_tests_passed":all_ni_pass,
            "equal_benchmark_runtime_plus_indexing_token_saving_fraction":token_savings["selected_candidate_equal_benchmark_mean_saving_fraction"],
            "minimum_token_saving_fraction":.15,"token_saving_passed":token_savings["selected_candidate_equal_benchmark_mean_saving_fraction"] >= .15,
            "estimated_runtime_cost_saving_fraction":cost_saving,"cost_estimate_complete":cost_complete,
            "minimum_cost_saving_fraction_when_measurable":.15,"latency_p95_tolerance_passed_all_benchmarks":latency_pass,
            "all_expected_score_response_pairs_present":complete_pairs},
        "candidate_selection":selection,"candidate_configuration":candidate,"phase7_reference_configurations":list(IDS[:2]),
        "repetitions":list(REPS),"fresh_executions_not_fresh_cohort":True,"protected_partitions_opened":False,
        "primary_noninferiority_margins":MARGINS,"primary_tests_holm_family":tests,
        "B2_case_majority_mcnemar_secondary":mcnemar,
        "architecture_comparisons_dynamic_minus_full":descriptive,"per_benchmark":per_benchmark,
        "exploratory_superiority_vs_p7_references_not_in_holm_family":exploratory_superiority,
        "latency_p95_and_cluster_bootstrap_ratios":latency,"runtime_resource_ledger":all_resources,
        "token_savings_vs_matched_phase7_full":token_savings,
        "integrity":all_integrity,"limitations":["Repeated generations are averaged within case; the 80/72/80 exposed cohorts are not independent validation.",
            "No protected B1/B2/B3 partitions were opened.","The official B3 routing-appropriateness endpoint is kept separate from B3 response quality.",
            "Neo4j query counts and machine-local CPU/memory overhead are not exposed by the frozen adapter and are not inferred.",
            "Estimated costs use the saved rate snapshot and are not provider billing; B2 external scorer cost is reported as scorer tokens separately."]}
    write_json(OUT/"final_analysis.json",report)
    print(json.dumps({"status":report["status"],"candidate":candidate,"primary_tests":tests,
        "latency":latency,"token_savings":token_savings,"integrity":all_integrity},indent=2));return report

def _resource_summary(response_data,case_ids,benchmark):
    summary={}
    for arm in ARMS:
        rows=[];per_rep={}
        for rep in REPS:
            rep_rows=[response_data[rep][(cid,arm)] for cid in case_ids if (cid,arm) in response_data[rep]]
            rows += rep_rows
            def rep_total(field):return sum(float((r.get("usage",{}) or {}).get(field,0) or 0) for r in rep_rows)
            rep_indexing=[c for r in rep_rows for c in (r.get("indexing_calls",[]) or [])]
            per_rep[rep]={"response_count":len(rep_rows),"mean_provider_tokens_per_response":
                (rep_total("input_tokens")+rep_total("output_tokens")+rep_total("embedding_tokens"))/len(rep_rows) if rep_rows else None,
                "total_input_tokens":rep_total("input_tokens"),"total_output_tokens":rep_total("output_tokens"),
                "total_reasoning_tokens":rep_total("reasoning_tokens"),"total_embedding_tokens":rep_total("embedding_tokens"),
                "total_offline_indexing_embedding_tokens":sum(int(c.get("embedding_tokens",0) or 0) for c in rep_indexing),
                "total_provider_requests":rep_total("api_requests"),"offline_indexing_requests":len(rep_indexing),
                "median_latency_seconds":float(np.median([r.get("collection_wall_seconds",0) for r in rep_rows])) if rep_rows else None,
                "p95_latency_seconds":float(np.percentile([r.get("collection_wall_seconds",0) for r in rep_rows],95)) if rep_rows else None}
        def total(field):return sum(float((r.get("usage",{}) or {}).get(field,0) or 0) for r in rows)
        def mean(field):return total(field)/len(rows) if rows else None
        route=[r.get("trace",{}).get("route",{}) or {} for r in rows]
        ops=[x.get("operational_metrics",{}) or {} for x in route]
        calls=[c for r in rows for c in (r.get("calls",[]) or [])]
        indexing=[c for r in rows for c in (r.get("indexing_calls",[]) or [])]
        cached_input=sum(int(c.get("cached_input_tokens",0) or 0) for c in calls)
        cache_write=sum(int(c.get("cache_write_tokens",0) or 0) for c in calls)
        from backend.evaluate.benchmark.development.phase5c_unified import PRICE_SNAPSHOT
        costs=[_estimate_cost((r.get("calls",[]) or [])+(r.get("indexing_calls",[]) or [])) for r in rows]
        agents=[set(r.get("trace",{}).get("route",{}).get("activated_agents",[]) or []) for r in rows]
        ranks=[o.get("memory_ranking",{}) or {} for o in ops]
        from collections import Counter
        failure_rows=[]
        for rep in REPS:
            fail_dir=OUT/benchmark/rep/"run/failures"
            if fail_dir.exists():
                for p in fail_dir.glob("*.json"):
                    failure=json.loads(p.read_text(encoding="utf-8"))
                    if failure.get("configuration")==arm:failure_rows.append(failure)
        failure_calls=[c for failure in failure_rows for c in (failure.get("calls",[]) or []) if isinstance(c,dict)]
        failed_provider_tokens=sum(int(c.get(k,0) or 0) for c in failure_calls for k in ("input_tokens","output_tokens","embedding_tokens"))
        failure_costs=[_estimate_cost([c]) for c in failure_calls]
        failure_cost_complete=all(x is not None for x in failure_costs)
        summary[arm]={"response_count":len(rows),"per_repetition":per_rep,"mean_per_response":{"input_tokens":mean("input_tokens"),
            "output_tokens":mean("output_tokens"),"reasoning_tokens":mean("reasoning_tokens"),
            "embedding_tokens":mean("embedding_tokens"),"offline_indexing_embedding_tokens":
                sum(int(c.get("embedding_tokens",0) or 0) for c in indexing)/len(rows) if rows else None,
            "cached_input_tokens":cached_input/len(rows) if rows else None,"cache_write_tokens":cache_write/len(rows) if rows else None,
            "api_requests":mean("api_requests"),"retrieval_operations":mean("retrieval_operations"),
            "tool_calls":mean("tool_calls"),"ranker_escalations":sum(int((o.get("memory_ranking",{}) or {}).get("ranker_escalated") is True) for o in ops)/len(rows) if rows else None,
            "listwise_ranker_requests":sum(float(x.get("rank_input_tokens",0) or 0)>0 for x in ranks)/len(rows) if rows else None,
            "gate_fast_path_skips":sum(x.get("skip_listwise") is True for x in ranks)/len(rows) if rows else None,
            "gate_escalations":sum(x.get("ranker_escalated") is True for x in ranks)/len(rows) if rows else None,
            "gate_action_counts":dict(Counter("skip" if x.get("skip_listwise") is True else "escalate" if x.get("ranker_escalated") is True else "standard_or_unavailable" for x in ranks)),
            "gate_escalation_reason_counts":dict(Counter(str(x.get("escalation_reason")) for x in ranks if x.get("ranker_escalated") is True)),
            "router_api_calls":float(np.mean([o.get("router_api_calls",0) or 0 for o in ops])) if rows else None,
            "selected_memory_tokens":float(np.mean([o.get("selected_memory_tokens",0) or 0 for o in ops])) if rows else None,
            "candidate_turns":float(np.mean([o.get("candidate_turns",0) or 0 for o in ops])) if rows else None,
            "offline_embedding_cache_hits":float(np.mean([int(r.get("trace",{}).get("offline_embedding_cache_hits",0) or 0) for r in rows])) if rows else None,
            "activated_agent_count":float(np.mean([len(a) for a in agents])) if rows else None,
            "knowledge_agent_activation_rate":float(np.mean(["knowledge" in a for a in agents])) if rows else None,
            "memory_agent_activation_rate":float(np.mean(["memory" in a for a in agents])) if rows else None,
            "profile_agent_activation_rate":float(np.mean(["ocean" in a for a in agents])) if rows else None,
            "graph_runtime_event_count":float(np.mean([len(r.get("trace",{}).get("route",{}).get("runtime_trace",[]) or []) for r in rows])) if rows else None,
            "latency_median_seconds":float(np.median([r.get("collection_wall_seconds",0) for r in rows])) if rows else None,
            "latency_p95_seconds":float(np.percentile([r.get("collection_wall_seconds",0) for r in rows],95)) if rows else None},
            "total":{"input_tokens":total("input_tokens"),"output_tokens":total("output_tokens"),
                "reasoning_tokens":total("reasoning_tokens"),"embedding_tokens":total("embedding_tokens"),
                "failed_provider_tokens":failed_provider_tokens,
                "cached_input_tokens":cached_input,"cache_write_tokens":cache_write,
                "offline_indexing_embedding_tokens":sum(int(c.get("embedding_tokens",0) or 0) for c in indexing),
                "api_requests":total("api_requests"),"offline_indexing_requests":len(indexing),
                "estimated_runtime_cost_usd":sum(x for x in costs if x is not None)+sum(x for x in failure_costs if x is not None),
                "estimated_runtime_cost_complete":all(x is not None for x in costs) and failure_cost_complete,
                "failure_attempt_files":len(failure_rows),"failure_provider_calls":len(failure_calls),
                "uncosted_response_count":sum(x is None for x in costs),
                "provider_detail_missing_requests":total("provider_detail_missing_requests")}}
    summary["price_snapshot"]=PRICE_SNAPSHOT
    return summary

def _latency_summary(response_data,case_ids):
    result={};rng=np.random.Generator(np.random.PCG64(154));n=ITERATIONS
    raw={}
    for arm in ARMS:
        raw[arm]={cid:[float(response_data[rep][(cid,arm)].get("collection_wall_seconds",0) or 0)
            for rep in REPS if (cid,arm) in response_data[rep]] for cid in case_ids}
        vals=[v for per_case in raw[arm].values() for v in per_case]
        result[arm]={"all_response_p95_seconds":float(np.percentile(vals,95)) if vals else None}
    for arm in (IDS[2],IDS[3]):
        ids=sorted(cid for cid in case_ids if raw[IDS[0]][cid] and raw[arm][cid])
        a=np.full((len(ids),len(REPS)),np.nan);b=np.full((len(ids),len(REPS)),np.nan)
        for i,cid in enumerate(ids):
            for j,rep in enumerate(REPS):
                if (cid,IDS[0]) in response_data[rep]:a[i,j]=float(response_data[rep][(cid,IDS[0])].get("collection_wall_seconds",0) or 0)
                if (cid,arm) in response_data[rep]:b[i,j]=float(response_data[rep][(cid,arm)].get("collection_wall_seconds",0) or 0)
        ratios=np.empty(n)
        if len(ids):
            for start in range(0,n,256):
                z=min(256,n-start);idx=rng.integers(0,len(ids),size=(z,len(ids)))
                numerator=np.nanquantile(b[idx].reshape(z,-1),.95,axis=1,method="linear")
                denominator=np.nanquantile(a[idx].reshape(z,-1),.95,axis=1,method="linear")
                ratios[start:start+z]=np.divide(numerator,denominator,out=np.full(z,np.inf),where=denominator>0)
            point=float(np.nanquantile(b,.95)/np.nanquantile(a,.95))
            upper=float(np.quantile(ratios,.95,method="higher"))
        else:point=upper=None
        result[arm]["matched_p7_full_cluster_bootstrap_p95_ratio"]={"point":point,"upper_95_cluster_bootstrap":upper,
            "within_1_10_tolerance":bool(point is not None and point<=1.10 and upper<=1.10),
            "paired_case_clusters":len(ids),"bootstrap_seed":154,"bootstrap_iterations":n}
    return result

def _token_savings(resources):
    benchmark_savings={};pooled_total=defaultdict(float);pooled_counts=defaultdict(float)
    for benchmark,arms in resources.items():
        if benchmark not in BENCHMARKS:continue
        ref=arms[IDS[0]]["mean_per_response"]
        benchmark_savings[benchmark]={}
        for arm in ARMS:
            totals=arms[arm]["total"];tokens=sum(totals[k] for k in ("input_tokens","output_tokens","embedding_tokens","offline_indexing_embedding_tokens","failed_provider_tokens"))
            pooled_total[arm]+=tokens;pooled_counts[arm]+=arms[arm]["response_count"]
            mean_tokens=sum(arms[arm]["mean_per_response"][k] or 0 for k in
                ("input_tokens","output_tokens","embedding_tokens","offline_indexing_embedding_tokens")) + (totals["failed_provider_tokens"]/arms[arm]["response_count"] if arms[arm]["response_count"] else 0)
            base=sum(ref[k] or 0 for k in ("input_tokens","output_tokens","embedding_tokens","offline_indexing_embedding_tokens"))
            base += arms[IDS[0]]["total"]["failed_provider_tokens"]/arms[IDS[0]]["response_count"] if arms[IDS[0]]["response_count"] else 0
            benchmark_savings[benchmark][arm]={"mean_runtime_plus_indexing_tokens_per_response":mean_tokens,
                "saving_vs_p7_full_fraction":(1-mean_tokens/base) if base else None}
    pooled={arm:{"total_runtime_plus_indexing_tokens":pooled_total[arm],"response_count":pooled_counts[arm]} for arm in ARMS}
    for arm in ARMS:pooled[arm]["pooled_saving_vs_p7_full_fraction"]=(1-pooled_total[arm]/pooled_total[IDS[0]]) if pooled_total[IDS[0]] else None
    equal={arm:float(np.mean([benchmark_savings[b][arm]["saving_vs_p7_full_fraction"] for b in BENCHMARKS])) for arm in ARMS}
    return {"by_benchmark":benchmark_savings,"pooled_workload":pooled,"equal_benchmark_mean_savings_fraction":equal,
        "included_token_fields":["input_tokens","output_tokens","embedding_tokens","offline_indexing_embedding_tokens"],
        "interpretation":"Runtime and offline indexing; excludes external scoring tokens and is not a billing invoice."}

if __name__=="__main__":analyze()
