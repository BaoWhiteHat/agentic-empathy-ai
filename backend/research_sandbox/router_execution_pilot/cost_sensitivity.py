"""Price reported cache writes separately using the saved runtime rate snapshot."""
import json
from pathlib import Path
root=Path(__file__).resolve().parents[3]
out=root/'docs/revision/router_execution_pilot'
rows=[json.loads(line) for line in (out/'raw/provider_ledger.jsonl').read_text().splitlines()]
def cost(r):
    i,c,w,o,e=(r.get(k) or 0 for k in ('input_tokens','cached_input_tokens','cache_write_tokens','output_tokens','embedding_tokens'))
    assert i>=c+w
    return ((i-c-w)*.10+c*.01+w*.125+o*.50+e*.02)/1e6
groups={}
for scope in ('runtime','indexing','safety','evaluation'):
    groups[scope]={a:sum(cost(r) for r in rows if r['scope']==scope and r['arm']==a) for a in ('A','B','C','shared')}
result={'scope_cost_usd':groups,'basis':'Historical repository rate snapshot, cache writes at 0.125 per million when reported; absent writes treated as zero for this scenario only. No invoice claim.',
        'original_protocol_cost_preserved':'analysis.json uses common saved ledger rates without separate write pricing',
        'reference':'https://developers.openai.com/api/docs/guides/prompt-caching'}
(out/'cost_sensitivity.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
