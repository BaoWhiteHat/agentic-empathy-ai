import json
from pathlib import Path
from statistics import mean
from soulmate_runtime.experiments.phase5_contribution_analysis import ci,q
from soulmate_runtime.experiments.phase5_analyze import metrics
OUT=Path(__file__).resolve().parents[2]/'evaluate/benchmark/results/phase5_router_research'
def main():
 p=OUT/'knowledge_headroom.jsonl'; rows=[json.loads(l) for l in p.read_text(encoding='utf8').splitlines()] if p.exists() else []
 d={(r['case_id'],r['mode']):r for r in rows if r['status']=='ok' and q(r) is not None}
 ids=sorted({r['case_id'] for r in rows}); pairs=[(d[(i,'factorial_k')],d[(i,'factorial_none')]) for i in ids if (i,'factorial_k') in d and (i,'factorial_none') in d]
 valid=[(a,b) for a,b in pairs if not a.get('route',{}).get('safety_restricted') and not b.get('route',{}).get('safety_restricted')]
 differences=[q(a)-q(b) for a,b in valid]
 out={'total_pairs':len(pairs),'permitted_pairs':len(valid),'knowledge_injected':sum(bool(a['route'].get('rag_examples_injected')) for a,b in valid),
      'quality_difference_knowledge_minus_none':mean(differences) if differences else None,'bootstrap_95_ci':ci(differences),
      'case_differences':differences,'arms':{},
      'caveats':['Cases were selected from previously used examples with prior Knowledge injection; not representative.',
                 'Three safety-permitted cases; no Memory or profile; one stochastic generation/judgment per arm.',
                 'The interventions use the B1 no-overlap corpus, unlike the B3 study.']}
 for mode in ['factorial_none','factorial_k']:
  v=[metrics(r) for r in rows if r.get('mode')==mode and r.get('status')=='ok' and not r.get('route',{}).get('safety_restricted')]
  out['arms'][mode]={k:mean(x[k] for x in v if x[k] is not None) for k in (v[0] if v else {}) if any(x[k] is not None for x in v)}
 (OUT/'knowledge_headroom_analysis.json').write_text(json.dumps(out,indent=2),encoding='utf8')
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
