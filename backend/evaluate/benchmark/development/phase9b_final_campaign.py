"""Fresh matched Phase 9B B1/B2/B3 evaluation with P7 references."""
from __future__ import annotations
import copy,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/"backend")]
from backend.evaluate.benchmark.development import phase7_stability as p7
from backend.evaluate.benchmark.development import phase8_screen as p8
from backend.evaluate.benchmark.development.phase9b_factorial import FactorialAdapter
from backend.evaluate.unified import commands
from backend.evaluate.unified.core import file_hash,write_json
from backend.evaluate.benchmark.development import phase9_adaptive_ranker_v3 as gate

OUT=ROOT/"backend/evaluate/benchmark/results/phase9b/final"
DOC=ROOT/"docs/revision/phase_9b"
PROTOCOL=DOC/"05_final_evaluation_preregistered_protocol.md"
REPS=("p9b_final_r1_20261219","p9b_final_r2_20261219","p9b_final_r3_20261219")
BENCHMARKS=("B1","B2","B3")
IDS=("p7_full_reference","p7_dynamic_reference","p9b_optimized_full","p9b_optimized_dynamic")

def configurations():
    reg={x["id"]:x for x in p7._configurations()}
    rows=[]
    for id_,base,routing,adaptive in ((IDS[0],"full_pipeline","fixed",False),(IDS[1],"agentic","evidence",False),
        (IDS[2],"full_pipeline","fixed",True),(IDS[3],"agentic","evidence",True)):
        c=copy.deepcopy(reg[base]);c.update(id=id_,routing=routing)
        c["phase9b_gate"]="phase9-evidence-sufficiency-v3" if adaptive else "standard_adaptive_listwise"
        rows.append(c)
    return rows

class FinalAdapter(FactorialAdapter):
    def __call__(self,inputs,config):
        mapped=dict(config)
        mapped["id"]=("C_fixed_gate_v3" if config["id"]==IDS[2] else "D_dynamic_gate_v3") if config["id"] in IDS[2:] else config["id"]
        return super().__call__(inputs,mapped)

def _identity(benchmark,rep,cases,selection,safety):
    from dataclasses import asdict
    from soulmate_runtime.config import GRAPH_POLICY
    return {"phase":"Phase 9B fresh matched final evaluation","benchmark":benchmark,"split":"development",
        "replicate_id":rep,"case_count":len(cases),"selection_manifest_sha256":file_hash(p7.P5C/benchmark/"selection_manifest.json"),
        "case_jsonl_sha256":file_hash(p7.P5C/benchmark/"cases.jsonl"),"shared_safety_signature":safety[0]["signature"] if safety else None,
        "shared_safety_binding":"one fresh canonical decision per case/repetition shared across all four configurations",
        "model_policy":asdict(GRAPH_POLICY),"configurations":IDS,"selected_gate":gate.GATE_VERSION,
        "cache_policy":"cold offline query embedding per case/configuration; no cross-arm cache reuse",
        "protocol_sha256":file_hash(PROTOCOL),"runner_sha256":file_hash(Path(__file__)),
        "gate_sha256":file_hash(Path(gate.__file__)),"adapter_sha256":file_hash(ROOT/"backend/evaluate/unified/adapters.py"),
        "provider_sha256":file_hash(ROOT/"backend/evaluate/unified/provider.py"),
        "frozen_engine_sha256":file_hash(ROOT/"backend/evaluate/unified/freeze.json"),
        "protected_partitions_opened":False,"fresh_executions_not_fresh_cohort":True,"price_snapshot":p7.PRICE_SNAPSHOT,
        "provider_random_seed_supported":False,"raw_case_text_persisted_in_summary":False}

def run_one(benchmark,rep):
    if benchmark not in BENCHMARKS or rep not in REPS:raise ValueError((benchmark,rep))
    p7.verify_engine_freeze(True)
    cases,selection=p7._load_cases(benchmark)
    if len(cases)!={"B1":80,"B2":72,"B3":80}[benchmark]:raise ValueError("Frozen development cohort count changed")
    root=OUT/benchmark/rep
    safety=p8._run_safety(cases,file_hash(p7.P5C/benchmark/"selection_manifest.json"),run_id=f"p9b_{benchmark}_{rep}",run_root=root)
    base=p7._make_adapter(benchmark,cases,safety);bound=p7._TrackedBoundAdapter(FinalAdapter(base),cases,safety)
    ident=_identity(benchmark,rep,cases,selection,safety)
    bound.install_shared_safety()
    try:manifest=p7._collect_resumable(cases,configurations(),bound,root/"run",ident,"development")
    finally:
        bound.restore_safety()
        memory=getattr(base.system,"memory",None)
        if memory is not None and hasattr(memory,"close"):memory.close()
    if benchmark=="B2":
        from backend.evaluate.benchmark.development import phase7_b2_score_compat as compat
        compat.install()
    metrics=("primary","supplementary") if benchmark in ("B2","B3") else ("primary",)
    reports={}
    for metric in metrics:
        report=commands.score(benchmark,root/"run",metric=metric)
        write_json(root/"run/reports"/f"{metric}.json",report)
        reports[metric]={"metric":report.get("metric"),"configurations":report.get("configurations")}
    result={"benchmark":benchmark,"replicate":rep,"manifest_signature":manifest["signature"],
        "expected_responses":manifest["expected"],"response_files":len(list((root/"run/responses").glob("*.json"))),
        "failure_files":len(list((root/"run/failures").glob("*.json"))),"reports":reports}
    write_json(root/"generation_completion.json",result);print(json.dumps(result,indent=2),flush=True);return result

def run_all():
    for rep in REPS:
        for benchmark in BENCHMARKS:run_one(benchmark,rep)

if __name__=="__main__":
    args=sys.argv[1:]
    if not args or args==["all"]:run_all()
    elif len(args)==2:run_one(args[0],args[1])
    else:raise SystemExit("Usage: phase9b_final_campaign.py [all | B1|B2|B3 p9b_final_rN_20261219]")
