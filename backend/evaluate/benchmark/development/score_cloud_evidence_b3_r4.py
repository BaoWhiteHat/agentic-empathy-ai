"""Reuse compatible blind B3 judgments and score only changed response pairs."""
import runpy
import sys
from pathlib import Path

import run_cloud_evidence_b3_r3 as run
from local_v3_common import RESULTS, append, rows, sha, write_json
from run_cloud_evidence_b3_r4 import OUT, OLD

run.OUT = OUT
dest = OUT.with_name(OUT.name + '_judged_r2')
old = OLD.with_name(OLD.name + '_judged_r2')
dest.mkdir(parents=True, exist_ok=True)
if not (dest / 'judge.jsonl').exists():
    import hashlib
    generated = rows(OUT / 'cases.jsonl')
    keys = {(r['case_id'], hashlib.sha256(a['response'].encode()).hexdigest()) for r in generated for a in r['arms'].values()}
    saved = [r for r in rows(old / 'judge.jsonl') if (r['case_id'], r['response_sha256']) in keys]
    for row in saved: append(dest / 'judge.jsonl', row)
    write_json(dest / 'judge_reuse_provenance.json', {'source_sha256': sha(old / 'judge.jsonl'), 'reused': len(saved),
        'reason': 'Identical case and response hash, unchanged rubric and judge.'})
sys.argv = ['score_cloud_v3_b3_r2.py', '--evidence']
runpy.run_path(str(Path(__file__).with_name('score_cloud_v3_b3_r2.py')), run_name='__main__')
