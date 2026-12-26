"""Apply the pre-frozen acceptance checks to completed independent B2 results."""
import json

from local_v3_common import RESULTS, sha, write_json

out = RESULTS / 'cloud_evidence_b2_final_20261215'
assert json.loads((out / 'completion.json').read_text())['complete']
assert json.loads((out / 'judged/completion.json').read_text())['complete']
analysis = json.loads((out / 'analysis.json').read_text())
contrast = analysis['listwise_minus']['hybrid']
lex, blind = contrast['lexical_correct'], contrast['blind_correct']
write_json(out / 'frozen_assessment.json', {'designation': 'independent frozen B2 assessment',
    'analysis_sha256': sha(out / 'analysis.json'), 'primary_lexical_contrast': lex,
    'secondary_blind_contrast': blind, 'primary_meaningful_gain': lex['difference'] >= .05 and lex['ci95'][0] > 0,
    'blind_noninferiority': blind['ci95'][0] >= -.05,
    'no_tuning': True, 'scope': 'Memory only. This does not validate clinical safety or general routing.'})
