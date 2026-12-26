"""Copy the measured graphs and the existing repair, adding observation only."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
REF=ROOT/"backend/research_sandbox/router_memory_repair"
OLD=ROOT/"backend/research_sandbox/source_orchestration"
for name,source in (("full_graph.py",REF/"full_graph.py"),
                    ("memory_first_graph.py",REF/"candidate_graph.py"),
                    ("repaired_graph.py",OLD/"orchestration_graph_semantic_repair.py")):
    s=source.read_text(encoding="utf8")
    s=s.replace("from agent.context_evidence_v3 import (",
        "from memory_audit import selection_audit\nfrom agent.context_evidence_v3 import (",1)
    marker="            selected = preserve_updates(records, selected,"
    assert s.count(marker)==1
    s=s.replace(marker,"            selected_before = list(selected)\n"+marker)
    marker="            operational = {"
    assert s.count(marker)==1
    s=s.replace(marker,'''            memory_audit = selection_audit(records, semantic, selected_before, selected,
                query_embedding, embedding_source)
            memory_audit["injected_memory"] = selected_memory
            operational = {
                "memory_audit": memory_audit,''')
    compile(s,name,"exec")
    (HERE/name).write_text(s,encoding="utf8")
