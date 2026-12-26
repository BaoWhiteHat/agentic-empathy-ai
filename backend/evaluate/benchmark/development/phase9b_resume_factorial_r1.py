"""Resume Phase 9B factorial r1 without altering its original failed checkpoints."""
from __future__ import annotations
import json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/"backend")]
from backend.evaluate.benchmark.development import phase7_stability as p7
from backend.evaluate.benchmark.development.phase9b_factorial import (
    OUT,REPS,ARM_IDS,FactorialAdapter,configurations,identity,
)
from backend.evaluate.benchmark.development.phase7_stability import _TrackedBoundAdapter
from backend.evaluate.unified import commands
from backend.evaluate.unified.core import file_hash,write_json

REP=REPS[0]
EXPECTED=72*len(ARM_IDS)

def _load_response_pairs(run):
    result={}
    for path in (run/"responses").glob("*.json"):
        row=json.loads(path.read_text(encoding="utf-8"))
        key=(row["case_id"],row["configuration"])
        if key in result:raise ValueError(f"Duplicate checkpoint pair: {key}")
        result[key]=path
    return result

def _merge_source(src,dst,expected_manifest):
    if not (src/"manifest.json").exists():return
    source_manifest=json.loads((src/"manifest.json").read_text(encoding="utf-8"))
    if source_manifest!=expected_manifest:raise ValueError(f"Manifest identity mismatch in {src}")
    (dst/"responses").mkdir(parents=True,exist_ok=True)
    for path in (src/"responses").glob("*.json"):
        target=dst/"responses"/path.name
        if target.exists():
            if target.read_bytes()!=path.read_bytes():raise ValueError(f"Conflicting preserved response checkpoint: {path.name}")
        else:shutil.copy2(path,target)

def _select_stage(rep_root,manifest):
    stages=sorted(rep_root.glob("run_continuation_*"))
    for stage in reversed(stages):
        run=stage/"run"
        if (run/"manifest.json").exists():
            saved=json.loads((run/"manifest.json").read_text(encoding="utf-8"))
            if saved!=manifest:raise ValueError(f"Continuation manifest changed: {run}")
            count=len(_load_response_pairs(run))
            if count==manifest["expected"]:return stage,run
    index=len(stages)+1
    stage=rep_root/f"run_continuation_{index:02d}";run=stage/"run"
    run.mkdir(parents=True,exist_ok=True)
    write_json(run/"manifest.json",manifest)
    sources=[rep_root/"run"]+[s/"run" for s in stages]
    for source in sources:_merge_source(source,run,manifest)
    return stage,run

def _merge_failures(run,original):
    # The original attempt log remains authoritative; continuation errors are separate.
    out=run/"continuation_failures";out.mkdir(exist_ok=True)
    for src in [original]+[p for p in run.parent.glob("run_continuation_*/run") if p!=run]:
        fail=src/"failures"
        if not fail.exists():continue
        for path in fail.glob("*.json"):
            target=out/(src.parent.name+"__"+path.name)
            if not target.exists():shutil.copy2(path,target)

def resume_and_score():
    p7.verify_engine_freeze(True)
    rep_root=OUT/REP;original=rep_root/"run"
    old_manifest=json.loads((original/"manifest.json").read_text(encoding="utf-8"))
    cases,selection=p7._load_cases("B2")
    if len(cases)!=72 or old_manifest["expected"]!=EXPECTED:raise ValueError("Frozen B2 cohort or factorial denominator changed")
    safety=json.loads((rep_root/"safety"/"safety.json").read_text(encoding="utf-8"))
    ident=identity(REP,cases,selection,safety)
    if ident!=old_manifest["identity"]:raise ValueError("Reconstructed identity differs from the original registered run")
    configs=configurations()
    if configs!=old_manifest["configurations"]:raise ValueError("Factorial arms differ from original manifest")
    manifest={"version":p7.VERSION,"signature":old_manifest["signature"],"identity":old_manifest["identity"],
        "split":old_manifest["split"],"expected":old_manifest["expected"],"case_ids":old_manifest["case_ids"],
        "case_hashes":old_manifest["case_hashes"],"input_hashes":old_manifest["input_hashes"],
        "configurations":old_manifest["configurations"],"execution_order":old_manifest["execution_order"]}
    stage,run=_select_stage(rep_root,manifest)
    base=p7._make_adapter("B2",cases,safety)
    bound=_TrackedBoundAdapter(FactorialAdapter(base),cases,safety)
    bound.install_shared_safety()
    try:
        collected=p7._collect_resumable(cases,configs,bound,run,ident,"development")
    finally:
        bound.restore_safety()
        memory=getattr(base.system,"memory",None)
        if memory is not None and hasattr(memory,"close"):memory.close()
    pairs=_load_response_pairs(run)
    missing=EXPECTED-len(pairs)
    status={"replicate":REP,"continuation_stage":stage.name,"manifest_signature":collected["signature"],
        "expected_pairs":EXPECTED,"response_pairs":len(pairs),"missing_pairs":missing,
        "failure_attempt_files":len(list((run/"failures").glob("*.json"))),
        "original_run_manifest_sha256":file_hash(original/"manifest.json"),
        "continuation_manifest_sha256":file_hash(run/"manifest.json"),
        "original_partial_run_preserved":True,"scoring_status":"not_started"}
    if missing:
        status["status"]="generation_incomplete"
        write_json(stage/"continuation_status.json",status);print(json.dumps(status,indent=2));return status
    from backend.evaluate.benchmark.development import phase7_b2_score_compat as compat
    compat.install()
    try:
        reports={}
        for metric in ("primary","supplementary"):
            report=commands.score("B2",run,metric=metric)
            write_json(run/"reports"/f"{metric}.json",report)
            reports[metric]={"metric":report.get("metric"),"configurations":report.get("configurations")}
        status.update({"status":"generation_and_scoring_complete","scoring_status":"complete","reports":reports,
            "score_file_count":len(list((run/"scores").glob("*.json")))})
    except Exception as error:
        status.update({"status":"scoring_incomplete","scoring_status":"incomplete","scoring_error_type":type(error).__name__,
            "provider_quota_error":type(error).__name__=="RateLimitError"})
        write_json(stage/"continuation_status.json",status);raise
    _merge_failures(run,original)
    status["combined_failure_attempt_archive_count"]=len(list((run/"continuation_failures").glob("*.json")))
    write_json(stage/"continuation_status.json",status)
    write_json(stage/"generation_completion.json",{"replicate":REP,"manifest_signature":collected["signature"],
        "expected_responses":EXPECTED,"response_files":len(pairs),"failure_files_in_collector":len(list((run/"failures").glob("*.json"))),
        "reports":reports})
    print(json.dumps(status,indent=2));return status

if __name__=="__main__":resume_and_score()
