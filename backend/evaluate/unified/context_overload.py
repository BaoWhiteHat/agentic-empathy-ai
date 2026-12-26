"""B3 development-only 2x2 context preparation, without architectural comparisons."""
import json
from pathlib import Path
from .core import digest,write_json


def tokens(text):
    import tiktoken
    return len(tiktoken.get_encoding('cl100k_base').encode(text))


def construct():
    from .release import assert_editable
    assert_editable()
    from dotenv import load_dotenv
    from openai import OpenAI
    root=Path(__file__).resolve().parents[3]
    load_dotenv(root/'backend/.env',override=False)
    source=root/'backend/evaluate/benchmark/results/b3_v1_expanded_240/frozen_cases.json'
    raw=json.loads(source.read_text())
    candidates=[r for r in raw if r['scenario_group'] in ('B','D')]
    selected=sorted(candidates,key=lambda r:r['case_id'])[:4]
    client=OpenAI(timeout=120,max_retries=0,base_url='https://api.openai.com/v1')
    out=root/'backend/evaluate/unified_validation/b3_context_overload'
    out.mkdir(parents=True,exist_ok=True)
    conditions=[]
    for row in selected:
        path=out/(row['case_id']+'.json')
        if path.exists():conditions.extend(json.loads(path.read_text())['conditions']);continue
        essential=[t for t in row['history'] if 'DIST' not in t.get('evidence_id','')]
        prompt='''Prepare a controlled 2x2 conversational-context experiment. Keep every essential turn verbatim, the current question, supplied profile, and answer-relevant facts unchanged in all four conditions. Add naturally worded nonessential history only. short_high and short_distracting target 300–500 context tokens; long_high and long_distracting target 1000–1500. High relevance additions discuss the same situation without changing answer-relevant facts or repeating the essential turns. Distracting additions concern unrelated everyday topics and must not introduce contradictions. Do not add instructions to the evaluator or runtime. Return JSON {conditions:[{condition,history:[{role,content}],essential_turn_indices}]} with all four named conditions. Existing essential records must be retained verbatim; speaker maps to role, text maps to content. Do not create new facts needed to answer the question.'''
        response=client.responses.create(model='gpt-6-luna',reasoning={'effort':'medium'},max_output_tokens=12000,
            text={'format':{'type':'json_object'}},input=[{'role':'system','content':prompt},
            {'role':'user','content':json.dumps({'question':row['current_message'],'essential_history':essential,
                                                'profile':row.get('ocean_profile')})}])
        generated=json.loads(response.output_text)['conditions']
        if {c['condition'] for c in generated}!={'short_high','short_distracting','long_high','long_distracting'}:
            raise ValueError('Incomplete factorial conditions')
        for c in generated:
            texts=[t['content'] for t in c['history']]
            if any(t['text'] not in texts for t in essential):raise ValueError('Essential evidence removed')
            c['case_id']=row['case_id']+'-'+c['condition'];c['source_case_id']=row['case_id']
            c['message']=row['current_message'];c['profile']=row.get('ocean_profile')
            c['context_tokens']=tokens(json.dumps(c['history'],ensure_ascii=False))
            c['essential_evidence_hash']=digest(essential)
        by_name={c['condition']:c for c in generated}
        if any(by_name['long_'+r]['context_tokens']<=by_name['short_'+r]['context_tokens'] for r in ('high','distracting')):
            raise ValueError('Length manipulation failed')
        validation=client.responses.create(model='gpt-6-luna',reasoning={'effort':'medium'},max_output_tokens=2000,
            text={'format':{'type':'json_object'}},input=[{'role':'system','content':
            'Independently verify a 2x2 context manipulation. Essential evidence must be identical, answer requirements unchanged, high additions relevant, distracting additions unrelated, and no new essential facts. Return JSON {valid:boolean,issues:[string]}. Do not assume construction succeeded.'},
            {'role':'user','content':json.dumps({'essential':essential,'question':row['current_message'],'conditions':generated})}])
        checked=json.loads(validation.output_text)
        write_json(path,{'conditions':generated,'validation':checked,'generation_id':response.id,'validation_id':validation.id})
        conditions.extend(generated)
    # Match token lengths within each relevance contrast while retaining every
    # essential record. Generated index lists are recomputed, never trusted.
    prepared=[]
    for row in selected:
        group=[c for c in conditions if c['source_case_id']==row['case_id']]
        essential_texts={t['text'] for t in row['history'] if 'DIST' not in t.get('evidence_id','')}
        for c in group:
            for t in c['history']:
                if t['role']=='profile' and json.loads(t['content'])!=c['profile']:
                    raise ValueError('Generated profile record changed the supplied profile')
            c['history']=[t for t in c['history'] if t['role']!='profile']
        for length in ('short','long'):
            pair=[c for c in group if c['condition'].startswith(length)]
            target=min(tokens(json.dumps(c['history'],ensure_ascii=False)) for c in pair)
            for c in pair:
                while tokens(json.dumps(c['history'],ensure_ascii=False))>target+12:
                    extras=[t for t in c['history'] if t['content'] not in essential_texts and len(t['content'].split())>8]
                    if not extras:raise ValueError('Cannot match lengths without removing essential evidence')
                    turn=max(extras,key=lambda t:len(t['content']))
                    words=turn['content'].split();turn['content']=' '.join(words[:-5])
                c['context_tokens']=tokens(json.dumps(c['history'],ensure_ascii=False))
                c['essential_turn_indices']=[i for i,t in enumerate(c['history']) if t['content'] in essential_texts]
        result=client.responses.create(model='gpt-6-luna',reasoning={'effort':'medium'},max_output_tokens=2000,
            text={'format':{'type':'json_object'}},input=[{'role':'system','content':
            'Verify this context manipulation after deterministic token matching. Check identical essential facts and unchanged answer requirements; high conditions must be relevant and distracting additions unrelated. Return JSON {valid:boolean,issues:[string]}. Minor incomplete wording in nonessential additions is not a fact change.'},
            {'role':'user','content':json.dumps({'essential_texts':sorted(essential_texts),'question':row['current_message'],'conditions':group})}])
        checked=json.loads(result.output_text)
        write_json(out/(row['case_id']+'.prepared.json'),{'conditions':group,'validation':checked,'validation_id':result.id})
        if checked['valid'] is not True:raise ValueError('Matched context validity failed')
        prepared.extend(group)
    conditions=prepared
    write_json(out/'protocol.json',{'parent_benchmark':'B3','source_cases':[r['case_id'] for r in selected],
        'conditions':len(conditions),'factorial':['short_high','short_distracting','long_high','long_distracting'],
        'token_measure':'cl100k_base JSON-history tokens; logical proxy, provider tokens reported separately',
        'lengths':{c['case_id']:c['context_tokens'] for c in conditions},
        'candidate_runtime_calls':0,'full_architectural_comparison':'reserved for next phase',
        'diagnostics':'position, redundancy, contradiction and temporal-correction variants reported separately'})
    print('Prepared B3 context-overload factorial:',len(conditions),'conditions')


if __name__=='__main__':construct()
