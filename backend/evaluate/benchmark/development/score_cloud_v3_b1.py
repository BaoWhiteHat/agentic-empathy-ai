"""Score cloud B1 generations with the unchanged EPITOME classifiers."""
import json
import score_local_v3_b1 as scoring
from run_cloud_v3_b1 import OUT, GENERATOR, SAFETY
from local_v3_common import write_json

scoring.OUT = OUT
scoring.main()
path = OUT / 'analysis.json'
data = json.loads(path.read_text(encoding='utf8'))
data.update(designation='cloud-model inspected development regression', generation_model=GENERATOR, safety_model=SAFETY)
write_json(path, data)
