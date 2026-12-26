"""Record construction-protocol cohorts without exposing sealed cases or new model calls."""
import json
from collections import Counter
from pathlib import Path
from .core import digest,write_json,file_hash
from .sealing import unprotect
from .build_b3_holdout import PROMPT,PROMPT_V1,ANNOTATE,ANNOTATE_V1


def main():
    from .release import assert_editable
    assert_editable()
    root=Path(__file__).resolve().parents[3]/'backend/evaluate/sealed_b3_400'
    public=json.loads((root/'registry_public.json').read_text());selected=set(public['case_ids'])
    counts=Counter();difficulty=Counter();tags=Counter();requests=set()
    for filename in public['sealed_files']:
        payload=json.loads(unprotect((root/filename).read_bytes(),purpose='construction_resume'))
        rows=[r for r in payload['records'] if r['case_id'] in selected]
        if not rows:continue
        for r in rows:
            counts['explicit_preferences_v2' if 'preferences' in r['input']['profile'] else 'trait_profile_v1']+=1
            difficulty.update([{'moderate':'medium','challenging':'hard'}.get(r['difficulty'],r['difficulty'])])
            tags.update(t.casefold().replace('-','_').replace(' ','_') for t in r['tags'])
        requests.update(c['id'] for c in payload['calls'])
    record={'selected_case_protocol_counts':dict(counts),'construction_request_count_in_selected_batches':len(requests),
        'difficulty_counts':dict(difficulty),'construction_tags':dict(tags),
        'tag_limitations':'Authoring metadata, not independently validated clinical or population labels',
        'model':'gpt-6-luna','reasoning_effort':'medium','max_output_tokens':14000,
        'generation_prompt_hashes':{'trait_profile_v1':digest(PROMPT_V1),'explicit_preferences_v2':digest(PROMPT)},
        'annotation_prompt_hashes':{'trait_profile_v1':digest(ANNOTATE_V1),'explicit_preferences_v2':digest(ANNOTATE)},
        'schema_modes':{'trait_profile_v1':'JSON object; validated after generation',
                        'explicit_preferences_v2':'strict JSON schema; exact ten-case batches'},
        'selection':'Forty per adjudicated category, before candidate evaluation; drafts preserved encrypted',
        'nondeterminism':'Reproduce the frozen data hashes, not newly generated substitutes under the same IDs',
        'source_hash':file_hash(__file__),'metadata_basis':'Saved encrypted batch records and construction source; no candidate outputs'}
    write_json(root/'construction_public.json',record)
    print('Construction provenance recorded for',sum(counts.values()),'selected cases')


if __name__=='__main__':main()
