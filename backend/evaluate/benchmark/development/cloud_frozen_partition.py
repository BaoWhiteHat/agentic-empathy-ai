"""Access the final partition only after verifying the architecture freeze."""
import json

from local_v3_common import ROOT, BACKEND, BENCH, RESULTS, sha
from run_v3_memory_controls_b2_additional150 import SPLIT_PATH, SOURCE_PATH, load_partition
from longmemeval_selected_case_loader import load_selected_cases

FREEZE = RESULTS / 'cloud_evidence_final_freeze_20261215.json'


def load(final=False):
    if not final:
        return load_partition()
    freeze = json.loads(FREEZE.read_text(encoding='utf8'))
    if freeze.get('status') != 'frozen' or freeze.get('split_sha256') != sha(SPLIT_PATH):
        raise ValueError('Final partition requires a valid architecture freeze')
    for path, expected in freeze['source_hashes'].items():
        if sha(ROOT / path) != expected:
            raise ValueError(f'Frozen source changed: {path}')
    from cloud_environment_fingerprint import fingerprint
    if fingerprint() != freeze['environment']:
        raise ValueError('Frozen dependency, emotion model or corpus fingerprint changed')
    split = json.loads(SPLIT_PATH.read_text(encoding='utf8'))
    if sha(SOURCE_PATH) != split['source_sha256']:
        raise ValueError('Source dataset hash changed')
    ids = sorted(map(str, split['independent_final_holdout']['case_ids']))
    dev = set(map(str, split['development_case_ids']['additional_150'])) | set(map(str, split['development_case_ids']['historical_200']))
    if len(set(ids)) != 150 or set(ids) & dev:
        raise ValueError('Invalid final partition')
    cases = load_selected_cases(SOURCE_PATH, ids)
    if set(cases) != set(ids): raise ValueError('Missing final case')
    return split, ids, cases
