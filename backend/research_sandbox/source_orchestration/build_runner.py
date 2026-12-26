"""Create the isolated runner from the previously frozen study procedure."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
REF=ROOT/"backend/research_sandbox/router_memory_repair"
s=(REF/"run_pilot.py").read_text(encoding="utf8")
s=s.replace("sys.path[:0]=[str(HERE),str(ROOT),str(ROOT/'backend')]",
    "sys.path[:0]=[str(HERE),str(ROOT/'backend/research_sandbox/router_memory_repair'),str(ROOT),str(ROOT/'backend')]")
s=s.replace("from forced_graph import DiscoveryGraph as ForcedGraph",
    "from orchestration_graph import DiscoveryGraph as OrchestrationGraph")
s=s.replace("docs/revision/router_memory_repair","docs/revision/source_orchestration")
s=s.replace("ARMS=('A','B','C')","ARMS=('A','B','D')")
s=s.replace("lunaexp_memoryrepair_","lunaexp_orchestration_")
s=s.replace("runtime.graph=(FullGraph if arm=='A' else DiscoveryGraph if arm=='B' else ForcedGraph)",
    "runtime.graph=(FullGraph if arm=='A' else DiscoveryGraph if arm=='B' else OrchestrationGraph)")
s=s.replace("arm in ('B','C')","arm in ('B','D')")
s=s.replace("recent_history=json.dumps(inp['history_rows'],ensure_ascii=False)","recent_history=''")
start=s.index("def freeze():")
end=s.index("def scope(",start)
s=s[:start]+'''def freeze():
    reference=read(ROOT/'docs/revision/router_memory_repair/candidate_source_manifest.json')
    for name, digest in reference['sources'].items():
        if sha(ROOT/name)!=digest:raise RuntimeError('Frozen reference changed: '+name)
    paths={HERE/name for name in ('run_pilot.py','orchestrator.py','orchestration_graph.py',
        'build_graph.py','build_runner.py','prepare_cases.py','cases.json','check_knowledge.py','analyze.py','test_orchestrator.py')}
    paths.update(ROOT/name for name in reference['sources'])
    paths.update([OUT/'pilot_protocol.md',OUT/'knowledge_gate_check.json',
        ROOT/'docs/revision/source_orchestration/frozen_memory_first_reference.zip'])
    manifest={'model_policy':dataclasses.asdict(GRAPH_POLICY),
        'sources':{str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)},
        'arms':{'A':'Full + shared Memory fix','B':'Frozen Memory-first + shared fix',
                'D':'pre-acquisition planner + at most one supplementary source'},
        'safety':'shared per case','consent':'owner-scoped; no remote Memory preview without consent',
        'context':reference['context'],'price_scenario':ledger.PRICE,
        'max_assigned':72,'repeat':False,'split':'prospective synthetic development'}
    path=OUT/'candidate_source_manifest.json'
    if path.exists():
        if read(path)!=manifest:raise RuntimeError('Frozen source/protocol changed')
    else:save(path,manifest)

''' + s[end:]
start=s.index("def preflight():")
end=s.index("def generation():",start)
s=s[:start]+s[end:]
s=s.replace("{'freeze':freeze,'preflight':preflight,'generate':generation,'score':scoring}",
            "{'freeze':freeze,'generate':generation,'score':scoring}")
(HERE/"run_pilot.py").write_text(s,encoding="utf8")
