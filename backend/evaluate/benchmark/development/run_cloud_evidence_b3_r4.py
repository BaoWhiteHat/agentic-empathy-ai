"""Repair six unmatched ranking-failure pairs in the B3 development comparison."""
import json
from pathlib import Path

import run_cloud_evidence_b3_r3 as run
from cloud_rank_cache import CachedListwise
from local_v3_common import ROOT, RESULTS, append, rows, sha, write_json

OLD = run.OUT
OUT = RESULTS / 'cloud_evidence_b3_240_r4_20261215'


class StableCachedListwise(CachedListwise):
    def select(self, query, rows, **kwargs):
        key = json.dumps([query, rows, kwargs], sort_keys=True, ensure_ascii=False)
        if key not in self.cache:
            try: self.cache[key] = (True, super().select(query, rows, **kwargs))
            except Exception as exc: self.cache[key] = (False, (type(exc), str(exc)))
        ok, result = self.cache[key]
        if not ok: raise result[0](result[1])
        import copy
        return copy.deepcopy(result)


def main():
    assert json.loads((OLD / 'completion.json').read_text())['complete']
    old = rows(OLD / 'cases.jsonl')
    def status(row, arm):
        return row['arms'][arm]['route'].get('operational_metrics', {}).get('memory_ranking', {}).get('status')
    reusable = [r for r in old if status(r, 'Listwise fixed') == status(r, 'Listwise evidence')]
    OUT.mkdir(parents=True, exist_ok=True)
    provenance = {'source_sha256': sha(OLD / 'cases.jsonl'), 'reused_cases': [r['case_id'] for r in reusable],
                  'reason': 'Reused only pairs with matching ranking outcomes. Mismatched failure pairs are rerun with failures cached.',
                  'source_hashes': {str(p.relative_to(ROOT)): sha(p) for p in (Path(__file__), Path(run.__file__), Path(__file__).with_name('cloud_rank_cache.py'))}}
    pp = OUT / 'reuse_provenance.json'
    if pp.exists():
        if json.loads(pp.read_text()) != provenance: raise ValueError('Repair protocol changed')
    else:
        if (OUT / 'cases.jsonl').exists(): raise ValueError('Missing provenance')
        for row in reusable: append(OUT / 'cases.jsonl', row)
        write_json(pp, provenance)
    run.OUT, run.CachedListwise = OUT, StableCachedListwise
    run.main()


if __name__ == '__main__': main()
