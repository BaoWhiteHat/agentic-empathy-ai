"""Resume B3 judging with the documented frozen-case schema adapter."""
import json
import shutil
import sys
from pathlib import Path

import score_cloud_v3_b3 as scoring
from local_v3_common import RESULTS, sha, write_json
from run_b3_v3_matched_development_resume4 import judge_case_adapter

source = scoring.OUT
if '--evidence' in sys.argv:
    import run_cloud_evidence_b3_r3 as evidence
    source, scoring.CONFIGS = evidence.OUT, evidence.CONFIGS
destination = source.with_name(source.name + '_judged_r2')
destination.mkdir(parents=True, exist_ok=True)
if not (destination / 'cases.jsonl').exists():
    shutil.copyfile(source / 'cases.jsonl', destination / 'cases.jsonl')
assert sha(source / 'cases.jsonl') == sha(destination / 'cases.jsonl')
write_json(destination / 'source_provenance.json', {'source': str(source), 'source_sha256': sha(source / 'cases.jsonl'),
           'adapter_sha256': sha(Path(__file__)), 'reason': 'Initial judge lacked optional frozen-case schema fields; no failed score reused.'})
scoring.OUT = destination
original = scoring.legacy.judge_one
def adapted(client, row, case, index):
    return original(client, row, judge_case_adapter(case), index)
scoring.legacy.judge_one = adapted
scoring.main()
