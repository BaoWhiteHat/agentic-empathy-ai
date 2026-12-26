"""Development-post diversity audit, without selecting cases or inventing gold labels."""
from collections import Counter
from pathlib import Path
import json
import re
from .core import file_hash,write_json
from .suites import load


def main():
    from .release import assert_editable
    assert_editable()
    root=Path(__file__).resolve().parents[3];cases,_=load('B1')
    source=root/'backend/evaluate/benchmark/results/phase5_refinement/cloud_v3_b1_500_20261215/cases.jsonl'
    emotion={r['case_id']:r['emotion'] for r in (json.loads(s) for s in source.read_text().splitlines() if s.strip())}
    themes={
        'social_connection':['alone','lonely','friend','isolated'],
        'relationships':['partner','relationship','family','parent','breakup'],
        'work_or_study':['work','job','school','exam','college'],
        'sleep_or_fatigue':['sleep','tired','exhausted','insomnia'],
        'anxiety_or_uncertainty':['anxious','anxiety','worried','afraid','uncertain'],
        'self_worth':['worthless','failure','hate myself','useless'],
        'loss':['grief','died','death','loss'],
    }
    counts=Counter();unmatched=0
    for case in cases:
        text=case['input']['message'].casefold()
        hits=[theme for theme,terms in themes.items() if any(re.search(r'\b'+re.escape(term)+r'\b',text) for term in terms)]
        counts.update(hits);unmatched+=not bool(hits)
    write_json(root/'backend/evaluate/unified_validation/b1_diversity.json',{
        'count':len(cases),'historical_machine_emotions':dict(Counter(emotion.get(c['case_id'],'unavailable') for c in cases)),
        'emotion_source_sha256':file_hash(source),'theme_keyword_coverage':dict(counts),'no_keyword_match':unmatched,
        'theme_lexicon':themes,'method':'Nonexclusive whole-word keyword indicators; descriptive only',
        'limitations':['Machine emotions are not gold labels.','Keyword themes do not establish exhaustive thematic diversity.',
                       'No outcome-dependent selection, exclusion or relabeling was performed.']})
    print('B1 descriptive emotion/theme audit completed')


if __name__=='__main__':main()
