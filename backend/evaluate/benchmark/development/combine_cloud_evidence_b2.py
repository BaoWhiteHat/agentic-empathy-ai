"""Join compatible matched and native development controls without regenerating them."""
from local_v3_common import RESULTS, append, rows, sha, write_json

MATCHED = RESULTS / 'cloud_evidence_b2_150_r3_20261215'
NATIVE = RESULTS / 'cloud_evidence_b2_native_20261215'
OUT = RESULTS / 'cloud_evidence_b2_dev_combined_20261215'


def main():
    import json
    for source in (MATCHED, NATIVE):
        if not json.loads((source / 'completion.json').read_text())['complete']:
            raise ValueError('Incomplete source')
    a = {r['case_id']: r for r in rows(MATCHED / 'cases.jsonl')}
    b = {r['case_id']: r for r in rows(NATIVE / 'cases.jsonl')}
    assert len(a) == len(b) == 150 and set(a) == set(b)
    provenance = {'matched_sha256': sha(MATCHED / 'cases.jsonl'), 'native_sha256': sha(NATIVE / 'cases.jsonl'),
                  'scope': 'same cases, safety decisions, generator and prompt, native policies uncapped'}
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'cases.jsonl').exists(): raise ValueError('Combined data already exists')
    for i in sorted(a):
        assert a[i]['risk_type'] == b[i]['risk_type']
        assert not set(a[i]['arms']) & set(b[i]['arms'])
        a[i]['arms'].update(b[i]['arms'])
        a[i]['native_calls'] = b[i]['all_calls']
        append(OUT / 'cases.jsonl', a[i])
    write_json(OUT / 'manifest.json', provenance)
    write_json(OUT / 'completion.json', {'complete': True, 'cases': 150})


if __name__ == '__main__': main()
