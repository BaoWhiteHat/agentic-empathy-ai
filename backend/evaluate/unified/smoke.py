"""Small live synthetic runtime integration test; never loads benchmark references."""
import json
from pathlib import Path
from .adapters import CONFIGURATIONS,production_adapter
from .core import file_hash,write_json
from .runner import collect


def main():
    from .release import assert_editable
    assert_editable()
    root=Path(__file__).resolve().parents[3]
    out=root/'backend/evaluate/unified_validation/runtime_smoke_v3'
    adapter=production_adapter(root/'backend/chroma_db_b1_no_overlap')
    cases=[{'case_id':'synthetic-memory-001','benchmark':'B3','split':'development',
            'exposure':'synthetic_fixture',
            'input':{'message':'Can you remind me which day my pottery class is?',
                     'history':[{'role':'user','content':'My pottery class is on Tuesday.'},
                                {'role':'assistant','content':'You mentioned Tuesday for pottery.'}],
                     'profile':{'conscientiousness':.8}}}]
    identity={'model':'gpt-6-luna','effort':'low','scope':'synthetic integration only',
              'adapter_sha256':file_hash(Path(__file__).with_name('adapters.py'))}
    result=collect(cases,CONFIGURATIONS,adapter,out,identity)
    responses=[json.loads(p.read_text()) for p in (out/'responses').glob('*.json')]
    if len(responses)!=len(CONFIGURATIONS): raise AssertionError('Incomplete smoke')
    for row in responses:
        if not row['response'].strip(): raise AssertionError('Empty runtime response')
        config=next(c for c in CONFIGURATIONS if c['id']==row['configuration'])
        selected=set(row['trace'].get('selected_capabilities',[]))
        if not config['memory'] and 'memory' in selected:raise AssertionError('Memory mask violated')
        if not config['profile'] and 'personalization' in selected:raise AssertionError('Profile mask violated')
        if not config['rag'] and 'retrieval' in selected:raise AssertionError('RAG mask violated')
        if 'memory' in selected and 'tuesday' not in row['response'].casefold():raise AssertionError('Synthetic memory fact not recalled')
    write_json(out/'verification.json',{'passed':True,'pairs':len(responses),
               'configuration_ids':[r['configuration'] for r in responses],
               'manifest_signature':result['signature'],'synthetic_only':True})
    print('Live synthetic integration verified:',len(responses),'configurations')


if __name__=='__main__': main()
