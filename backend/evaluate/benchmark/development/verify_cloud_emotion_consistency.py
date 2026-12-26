"""Check the frozen local emotion pipeline against saved development predictions."""
import os
import sys

os.environ['HF_HUB_OFFLINE'] = '1'
from local_v3_common import BACKEND, RESULTS, rows, sha, write_json
sys.path.insert(0, str(BACKEND))
from agent.perception import PerceptionAgent
from run_v3_memory_controls_b2_additional150 import load_partition

_, _, cases = load_partition()
prior = {r['case_id']: r['query_emotion'] for r in rows(RESULTS / 'cloud_v3_b2_additional150_resume_20261215/case_results.jsonl')}
from pathlib import Path
import json
pilot = json.loads((RESULTS / 'cloud_embedding_cache_pilot_18_20261215/manifest.json').read_text())['case_ids']
model = PerceptionAgent()
if not model.use_model: raise ValueError('Frozen emotion model unavailable')
pred = {i: model.detect_emotion(str(cases[i]['question']))['emotion'] for i in pilot}
write_json(RESULTS / 'cloud_emotion_consistency_18_20261215.json', {'n': len(pilot),
    'matching_saved_predictions': sum(pred[i] == prior[i] for i in pilot),
    'mismatched_case_ids': [i for i in pilot if pred[i] != prior[i]],
    'note': 'Checks the local frozen inference path on development cases only.'})
