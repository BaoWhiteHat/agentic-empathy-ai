"""Build the regression runner from the frozen pilot without modifying it."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OLD=ROOT/"backend/research_sandbox/source_orchestration"
s=(OLD/"run_pilot.py").read_text(encoding="utf8")
s=s.replace("sys.path[:0]=[str(HERE),", "sys.path[:0]=[str(HERE),str(ROOT/'backend/research_sandbox/source_orchestration'),")
s=s.replace("from full_graph import SoulMateGraph as FullGraph","from full_graph import SoulMateGraph as FullGraph")
s=s.replace("from candidate_graph import DiscoveryGraph","from memory_first_graph import DiscoveryGraph")
s=s.replace("from orchestration_graph import DiscoveryGraph as OrchestrationGraph","from repaired_graph import DiscoveryGraph as OrchestrationGraph\nfrom memory_audit import track_embeddings, digest")
s=s.replace("docs/revision/source_orchestration'","docs/revision/source_orchestration_repair'")
s=s.replace("lunaexp_orchestration_","lunaexp_orchestrationrepair_")
start=s.index("def freeze():");end=s.index("def scope(",start)
s=s[:start]+'''def freeze():
    previous=ROOT/'docs/revision/source_orchestration'
    old=read(previous/'candidate_source_manifest.json')
    for name,digest_value in old['sources'].items():
        if sha(ROOT/name)!=digest_value:raise RuntimeError('Historical source changed: '+name)
    assert sha(HERE/'cases.json')==sha(ROOT/'backend/research_sandbox/source_orchestration/cases.json')
    paths={HERE/name for name in ('run_pilot.py','build_runner.py','build_graphs.py','full_graph.py',
        'memory_first_graph.py','repaired_graph.py','memory_audit.py','cases.json','analyze.py',
        'verify_graph.py','test_audit.py')}
    paths.update(ROOT/name for name in old['sources'])
    paths.update([OUT/'pilot_protocol.md',OUT/'graph_verification.json',previous/'candidate_source_manifest.json',
        ROOT/'backend/research_sandbox/source_orchestration/semantic_handoff.py',
        ROOT/'backend/research_sandbox/source_orchestration/orchestration_graph_semantic_repair.py'])
    paths.update(previous/'raw'/f"{c['case_id']}_{kind}.json"
        for c in read(HERE/'cases.json') for kind in ('safety','emotion'))
    manifest={'model_policy':dataclasses.asdict(GRAPH_POLICY),
        'sources':{str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)},
        'arms':{'A':'unchanged Full','B':'unchanged frozen Memory-first',
                'D':'existing semantic handoff repair; unchanged planner and supplement'},
        'safety':'reuse original shared decisions and emotion estimates',
        'context':old['context'],'price_scenario':ledger.PRICE,
        'max_assigned':72,'repeat':False,'split':'development regression after debugging'}
    path=OUT/'candidate_source_manifest.json'
    if path.exists():
        if read(path)!=manifest:raise RuntimeError('Frozen source/protocol changed')
    else:save(path,manifest)

''' + s[end:]
s=s.replace("gateway=make_gateway(GRAPH_POLICY);gateway.client=gateway.client.with_options(max_retries=0)",
    "gateway=make_gateway(GRAPH_POLICY);gateway.client=gateway.client.with_options(max_retries=0)\n    embedding_events=track_embeddings(gateway)")
start=s.index("            emotion_path=RAW/");end=s.index("            sd=read(safety_path)",start)
s=s[:start]+'''            previous_raw=ROOT/'docs/revision/source_orchestration/raw'
            emotion_path=RAW/f'{cid}_emotion.json'
            safety_path=RAW/f'{cid}_safety.json'
            if not emotion_path.exists():save(emotion_path,read(previous_raw/emotion_path.name))
            if not safety_path.exists():save(safety_path,read(previous_raw/safety_path.name))
            emotion=read(emotion_path)['emotion']
''' + s[end:]
s=s.replace("scope(cid,arm,'runtime');start=time.perf_counter()",
    "embedding_events.clear()\n                    scope(cid,arm,'runtime');start=time.perf_counter()")
marker="                    item={'case_id':cid"
s=s.replace(marker,'''                    audit=route.get('operational_metrics',{}).get('memory_audit',{})
                    if audit.get('candidates'):
                        matches=[e for e in embedding_events if any(v['sha256']==audit.get('embedding_sha256')
                            for v in e['vectors'])]
                        expected=digest(f"{inp['message'].strip() or 'User is silent'} (Emotion: {emotion.lower()})")
                        if not any(e['model']==GRAPH_POLICY.embedding_model and e['input_sha256']==expected
                                   and any(v['dimensions']==audit['embedding_dimensions'] for v in e['vectors'])
                                   for e in matches):
                            raise RuntimeError('Memory embedding provenance mismatch')
''' + marker)
s=s.replace("'response':response,'route':route,'safety':state,",
    "'response':response,'route':route,'safety':state,'embedding_events':list(embedding_events),")
s=s.replace("'split':'prospective synthetic development'","'split':'development regression'")
(HERE/"run_pilot.py").write_text(s,encoding="utf8")
