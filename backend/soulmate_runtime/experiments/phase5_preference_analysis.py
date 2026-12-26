import json
from pathlib import Path
from statistics import mean
from soulmate_runtime.experiments.phase5_contribution_analysis import ci,q
from soulmate_runtime.experiments.phase5_analyze import metrics
OUT=Path(__file__).resolve().parents[2]/'evaluate/benchmark/results/phase5_router_research'
def main():
 p=OUT/'preference_headroom.jsonl'; rows=[json.loads(l) for l in p.read_text(encoding='utf8').splitlines()] if p.exists() else []
 d={(r['case_id'],r['mode']):r for r in rows if r['status']=='ok' and q(r) is not None}
 ids=sorted({r['case_id'] for r in rows}); pairs=[(d[(i,'full_pipeline')],d[(i,'factorial_none')]) for i in ids if (i,'full_pipeline') in d and (i,'factorial_none') in d]
 valid=[(a,b) for a,b in pairs if not a.get('route',{}).get('safety_restricted') and not b.get('route',{}).get('safety_restricted')]
 diff=[q(a)-q(b) for a,b in valid]
 def pers(r):return r.get('quality',{}).get('metrics',{}).get('criteria',{}).get('personalization')
 pdiff=[pers(a)-pers(b) for a,b in valid if pers(a) is not None and pers(b) is not None]
 out={'total_pairs':len(pairs),'permitted_pairs':len(valid),'preference_injected':sum(bool(a['route'].get('use_ocean')) for a,b in valid),
  'quality_difference_preference_minus_none':mean(diff) if diff else None,'bootstrap_95_ci':ci(diff),
  'personalization_difference_0_3':mean(pdiff) if pdiff else None,'personalization_bootstrap_95_ci':ci(pdiff),
  'case_differences':diff,'arms':{},'caveats':['Four previously used synthetic cases; no Knowledge or Memory and one stochastic response per arm.',
   'Measures consented explicit communication preferences, not validated OCEAN personality or interactions.']}
 for mode in ['factorial_none','full_pipeline']:
  v=[metrics(r) for r in rows if r.get('mode')==mode and r.get('status')=='ok' and not r.get('route',{}).get('safety_restricted')]
  out['arms'][mode]={k:mean(x[k] for x in v if x[k] is not None) for k in (v[0] if v else {}) if any(x[k] is not None for x in v)}
 (OUT/'preference_headroom_analysis.json').write_text(json.dumps(out,indent=2),encoding='utf8');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
