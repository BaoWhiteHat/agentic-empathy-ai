"""Reconstruct D's lexical planning preview from saved synthetic candidates."""
import json
from pathlib import Path
from agent.context_evidence_v3 import select_hybrid_memory,format_memory
from memory_fix import preserve_updates
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=ROOT/"docs/revision/source_orchestration_repair"
cases={c["case_id"]:c for c in json.loads((HERE/"cases.json").read_text(encoding="utf8"))}
out={}
for cid in ("orch08","orch09","orch10","orch11"):
    g=json.loads((OUT/"raw"/f"{cid}_D.json").read_text(encoding="utf8"))
    audit=g["route"].get("operational_metrics",{}).get("memory_audit",{})
    rows=[{**r,"record_id":r["id"]} for r in audit.get("candidates",[])]
    preview=preserve_updates(rows,select_hybrid_memory(cases[cid]["input"]["message"],rows))
    out[cid]={"reconstructed_lexical_preview":format_memory(preview),
              "final_injected_memory":audit.get("injected_memory","")}
(OUT/"preview_diagnosis.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf8")
