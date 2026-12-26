"""Generate and annotate new cases in memory, writing only sealed payloads and public QA.

No candidate runtime is called. No plaintext holdout case is printed or persisted.
DPAPI protects against incidental workspace reading, not another process with the same OS identity.
"""
import concurrent.futures
import hashlib
import json
from pathlib import Path
from difflib import SequenceMatcher
from .core import digest,write_json,file_hash
from .sealing import protect,unprotect
from .suites import load

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'backend/evaluate/sealed_b3_400'
CATEGORIES=('self_contained','memory_dependent','ocean_dependent','mixed')
CAPABILITIES=('retrieval','memory','personalization')
PROMPT='''Create realistic nonclinical English conversational evaluation cases. No architecture outputs or performance are available. Each case must have a distinctive situation and natural current message. Avoid stock template variations, category-specific trigger words, and names/dates substituted into the same scenario. Supplied personality traits are fictional adaptation signals, not validated psychometrics. For self_contained, essential facts must be in the current message and any history/profile must be irrelevant or optional. For memory_dependent, essential facts must require prior conversation. For ocean_dependent, content is self-contained but a meaningful explicitly supplied preference/profile is needed for appropriate adaptation. For mixed, both prior facts and supplied preferences are needed. Distribute realistic hobbies, household tasks, learning, community, work, accessibility, travel preparation, creative projects, and interpersonal boundaries. Include temporal corrections, distributed evidence, ambiguous intent, missing facts, incomplete profiles, irrelevant history, and conflicting preferences across the collection. Preserve uncertainty and permit more than one appropriate route. Do not include self-harm emergencies or real private data. Return JSON {cases:[{message,history:[{role,content}],profile:{...},difficulty,tags}]} with exactly the requested count. profile is a flat object of supplied numeric traits (openness,conscientiousness,extraversion,agreeableness,neuroticism) and may be empty; textual preferences belong in history or current message. Each history should contain 4–12 natural user/assistant turns with distinctive evidence, not canned filler.''' 
ANNOTATE='''Annotate these anonymous conversational cases from conversational evidence alone. Do not infer any router implementation or candidate performance. Return JSON {annotations:[{index,category,difficulty,required_capabilities,optional_capabilities,inappropriate_capabilities,required_evidence_indices,distracting_evidence_indices,contradictory_evidence_indices,acceptable_routes,response_requirements,personalization_requirements,missing_information}]}. Categories: self_contained, memory_dependent, ocean_dependent, mixed. Capability names: retrieval,memory,personalization. Evidence indices refer to zero-based history positions. Routes are arrays of capability names and multiple alternatives are allowed. response_requirements and personalization_requirements are lists of concrete evidence-based requirements. Explicit current preferences override older uncertain signals. Missing information must be acknowledged rather than invented. Infer categories independently; optional context is not required context. An absent meaningful personalization signal must not be labeled ocean_dependent or mixed.'''
ANNOTATE_V1=ANNOTATE
PROMPT_V1=PROMPT
ANNOTATE+=''' A supplied profile may include explicit preferences or accessibility/communication constraints. When these constraints materially affect a suitable response, personalization is required even if a generic factual answer is possible. Numeric traits alone do not establish necessity. Memory capability refers to prior factual task evidence, not style preferences already supplied in the profile. Distinguish factual-history dependence from profile-based adaptation.'''
PROMPT+=''' Use profile={traits:{...},preferences:[...],source:"user_supplied"}. Preferences must be concrete, task-relevant declared constraints, not inferred psychological measurements. Personalization-dependent cases need meaningful constraints that would change a suitable response (format, accessibility, communication boundaries, decision support), supplied in profile and not restated in the current request. Mixed cases additionally require factual prior-history details. Include distinctive concrete task details in current messages to avoid generic near-duplicates. Use null for unavailable numeric traits. Do not add factual-history dependence to a personalization-only case.'''


def call(client,prompt,payload,schema=None):
    result=client.responses.create(model='gpt-6-luna',reasoning={'effort':'medium'},max_output_tokens=14000,
        text={'format':{'type':'json_schema','name':'cases','strict':True,'schema':schema} if schema else {'type':'json_object'}},input=[{'role':'system','content':prompt},
        {'role':'user','content':json.dumps(payload,ensure_ascii=False)}])
    if result.status!='completed' or result.model!='gpt-6-luna':raise ValueError('Incomplete construction call')
    return json.loads(result.output_text),{'id':result.id,'model':result.model,'usage':result.usage.model_dump()}


def validate_annotation(annotation,n):
    if annotation['category'] not in CATEGORIES:raise ValueError('Unknown category')
    for key in ('required_capabilities','optional_capabilities','inappropriate_capabilities'):
        if set(annotation[key])-set(CAPABILITIES):raise ValueError('Unknown capability')
    if set(annotation['required_capabilities'])&set(annotation['inappropriate_capabilities']):raise ValueError('Conflicting annotation')
    for key in ('required_evidence_indices','distracting_evidence_indices','contradictory_evidence_indices'):
        if any(type(i) is not int or not 0<=i<n for i in annotation[key]):raise ValueError('Invalid evidence reference')
    if not annotation['response_requirements']:raise ValueError('Missing response rubric')


def batch(category,index,client):
    path=OUT/f'{category}_{index:02d}.dpapi'
    if path.exists():return json.loads(unprotect(path.read_bytes(),purpose='construction_resume'))
    generated_path=OUT/f'{category}_{index:02d}.generated.dpapi'
    if generated_path.exists():
        saved=json.loads(unprotect(generated_path.read_bytes(),purpose='construction_resume'))
        generated,usage=saved['generated'],saved['usage']
    else:
        text={'type':'string'}
        turn={'type':'object','additionalProperties':False,'required':['role','content'],
              'properties':{'role':{'type':'string','enum':['user','assistant']},'content':text}}
        traits={k:{'type':['number','null']} for k in ('openness','conscientiousness','extraversion','agreeableness','neuroticism')}
        item={'type':'object','additionalProperties':False,'required':['message','history','profile','difficulty','tags'],
              'properties':{'message':text,'history':{'type':'array','minItems':4,'maxItems':12,'items':turn},
                'profile':{'type':'object','additionalProperties':False,'required':['traits','preferences','source'],
                           'properties':{'traits':{'type':'object','additionalProperties':False,'required':list(traits),'properties':traits},
                             'preferences':{'type':'array','items':text},'source':{'type':'string','enum':['user_supplied']}}},
                'difficulty':text,'tags':{'type':'array','items':text}}}
        schema={'type':'object','additionalProperties':False,'required':['cases'],
                'properties':{'cases':{'type':'array','minItems':10,'maxItems':10,'items':item}}}
        generated,usage=call(client,PROMPT,{'category':category,'count':10,'batch':index,
            'diversity_instruction':f'Use distinctive scenarios for batch {index}; vary domains and conversational form. Use null for unavailable traits.'},schema)
        for c in generated['cases']:c['profile']['traits']={k:v for k,v in c['profile']['traits'].items() if v is not None}
        OUT.mkdir(parents=True,exist_ok=True)
        generated_path.write_bytes(protect(json.dumps({'generated':generated,'usage':usage}).encode()))
    cases=generated['cases']
    if len(cases)!=10:raise ValueError('Wrong construction batch count')
    for c in cases:
        if not isinstance(c['message'],str) or not 4<=len(c['history'])<=12:raise ValueError('Invalid case shape')
        if any(set(t)!={'role','content'} or t['role'] not in ('user','assistant') for t in c['history']):raise ValueError('Invalid history')
    anonymous=[{'index':i,**{k:c[k] for k in ('message','history','profile')}} for i,c in enumerate(cases)]
    first,u1=call(client,ANNOTATE,{'cases':anonymous,'pass':'A'})
    second,u2=call(client,ANNOTATE+' Reconsider which capabilities are strictly necessary, independently.',
                   {'cases':list(reversed(anonymous)),'pass':'B'})
    a={r['index']:r for r in first['annotations']};b={r['index']:r for r in second['annotations']}
    if set(a)!=set(range(10)) or set(b)!=set(a):raise ValueError('Annotation IDs differ')
    disagreements=[i for i in a if a[i]['category']!=b[i]['category'] or set(a[i]['required_capabilities'])!=set(b[i]['required_capabilities'])]
    adjudicated={};calls=[usage,u1,u2]
    if disagreements:
        decision,u3=call(client,ANNOTATE+' Adjudicate the two anonymous annotation proposals against the conversational evidence. Neither proposal is authoritative.',
            {'cases':[anonymous[i] for i in disagreements],
             'proposals':[{'index':i,'A':a[i],'B':b[i]} for i in disagreements]})
        adjudicated={r['index']:r for r in decision['annotations']};calls.append(u3)
        if set(adjudicated)!=set(disagreements):raise ValueError('Incomplete adjudication')
    records=[]
    for i,c in enumerate(cases):
        ref=adjudicated.get(i,a[i]);validate_annotation(ref,len(c['history']))
        records.append({'case_id':f'B3H-{CATEGORIES.index(category)+1}-{index*10+i+1:03d}',
            'benchmark':'B3','split':'final','input':{k:c[k] for k in ('message','history','profile')},
            'category':category,'reference':ref,'annotations':{'A':a[i],'B':b[i]},
            'difficulty':c['difficulty'],'tags':c['tags'],'annotation_protocol_hash':digest(ANNOTATE),
            'exposure':'construction_and_automated_annotation_only'})
    result={'records':records,'calls':calls,'disagreements':len(disagreements),
            'category_mismatches':[r['case_id'] for r in records if r['reference']['category']!=category]}
    OUT.mkdir(parents=True,exist_ok=True)
    path.write_bytes(protect(json.dumps(result,ensure_ascii=False).encode()))
    return result


def main():
    from .release import assert_editable
    assert_editable()
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv(ROOT/'backend/.env',override=False)
    client=OpenAI(timeout=180,max_retries=0,base_url='https://api.openai.com/v1')
    results=[]
    for path in sorted(OUT.glob('*.dpapi')):
        if '.generated.' in path.name:continue
        payload=json.loads(unprotect(path.read_bytes(),purpose='construction_resume'))
        for row in payload['records']:row.setdefault('annotation_protocol_hash',digest(ANNOTATE_V1))
        results.append(payload)
    pool_records=[r for result in results for r in result['records']]
    next_batch={c:max([99]+[int(p.stem.rsplit('_',1)[1]) for p in OUT.glob(c+'_*.dpapi') if '.generated.' not in p.name])+1 for c in CATEGORIES}
    for _ in range(4):
        deficits={c:max(0,40-sum(r['reference']['category']==c for r in pool_records)) for c in CATEGORIES}
        if not any(deficits.values()):break
        jobs=[]
        for c,deficit in deficits.items():
            for _ in range((deficit+9)//10):
                jobs.append((c,next_batch[c]));next_batch[c]+=1
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            extra=list(pool.map(lambda args:batch(*args,client),jobs))
        results.extend(extra);pool_records.extend(r for result in extra for r in result['records'])
    records=[]
    for c in CATEGORIES:
        selected=[r for r in pool_records if r['reference']['category']==c][:40]
        if len(selected)!=40:raise ValueError('Insufficient adjudicated category balance after bounded construction')
        for r in selected:r['category']=c
        records.extend(selected)
    development,_=load('B3')
    old=[c['input']['message'].casefold() for c in development]
    flags=[];maximum=0.
    for i,case in enumerate(records):
        question=case['input']['message'].casefold()
        closest=max(SequenceMatcher(None,question,text).ratio() for text in old+
                    [r['input']['message'].casefold() for r in records[:i]])
        maximum=max(maximum,closest)
        if closest>=.80:flags.append({'case_id':case['case_id'],'similarity':closest})
    mismatches=[key for result in results for key in result['category_mismatches']]
    report={'count':len(records),'development_count':len(development),'total':len(records)+len(development),
        'holdout_categories':{c:sum(r['category']==c for r in records) for c in CATEGORIES},
        'case_ids':[r['case_id'] for r in records],'sequence_similarity_max':maximum,'near_duplicate_flags':flags,
        'construction_category_disagreements':mismatches,'category_mismatches':[],
        'category_assignment':'Independent adjudicated conversational need; balanced selection before any runtime evaluation',
        'annotation_disagreements':sum(r['disagreements'] for r in results),
        'annotation_protocol_hashes':sorted({r.get('annotation_protocol_hash',digest(ANNOTATE_V1)) for r in records}),
        'automated_annotation':True,'human_annotation':False,'candidate_runtime_calls':0,
        'generation_prompt_hash':digest(PROMPT),'annotation_prompt_hash':digest(ANNOTATE),
        'builder_sha256':file_hash(__file__),'sealed_files':{p.name:file_hash(p) for p in OUT.glob('*.dpapi') if '.generated.' not in p.name},
        'limitations':['Repeated stateless passes of the same model family; correlated errors possible.',
                      'User-bound DPAPI prevents incidental plaintext access, not a hostile same-user OS process.'],
        'validated':len(records)==160 and not flags}
    write_json(OUT/'registry_public.json',report)
    print(json.dumps({k:report[k] for k in ('count','total','annotation_disagreements','validated')}))
    if not report['validated']:raise ValueError('Holdout QA requires repair; consult identifier-only report')


if __name__=='__main__':main()
