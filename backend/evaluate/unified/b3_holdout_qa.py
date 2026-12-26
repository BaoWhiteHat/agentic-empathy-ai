"""Isolated content QA; publishes only hashes, identifiers and aggregate annotation/overlap metrics."""
import json
from pathlib import Path
from .sealing import unprotect
from .suites import load
from .annotation import report
from .core import write_json,file_hash


def main():
    from .release import assert_editable
    assert_editable()
    import numpy as np
    from dotenv import load_dotenv
    from openai import OpenAI
    root=Path(__file__).resolve().parents[3];folder=root/'backend/evaluate/sealed_b3_400'
    registry=json.loads((folder/'registry_public.json').read_text())
    ids=set(registry['case_ids']);records=[]
    for filename,expected in registry['sealed_files'].items():
        path=folder/filename
        if file_hash(path)!=expected:raise ValueError('Sealed construction file changed')
        records.extend(r for r in json.loads(unprotect(path.read_bytes(),purpose='construction_resume'))['records'] if r['case_id'] in ids)
    if len(records)!=160 or len({r['case_id'] for r in records})!=160:raise ValueError('Invalid selected holdout registry')
    development,_=load('B3')
    load_dotenv(root/'backend/.env',override=False)
    client=OpenAI(timeout=90,max_retries=0,base_url='https://api.openai.com/v1')
    texts=[r['input']['message'] for r in development+records]
    vectors=[];calls=[]
    for start in range(0,len(texts),100):
        response=client.embeddings.create(model='text-embedding-3-small',input=texts[start:start+100])
        vectors.extend(r.embedding for r in sorted(response.data,key=lambda r:r.index))
        calls.append({'request_id':response._request_id,'input_tokens':response.usage.prompt_tokens})
    vectors=np.asarray(vectors);vectors/=np.linalg.norm(vectors,axis=1,keepdims=True)
    flags=[];maximum=-1.
    for i,case in enumerate(records):
        similarities=vectors[240+i]@vectors[:240+i].T
        closest=float(similarities.max());maximum=max(maximum,closest)
        if closest>=.93:flags.append({'case_id':case['case_id'],'cosine_similarity':closest})
    qa={'selected_holdout_count':160,'annotation_agreement':report(records),'semantic_similarity_max':maximum,
        'semantic_flags':flags,'threshold':.93,'embedding_model':'text-embedding-3-small','calls':calls,
        'scope':'current-message semantic near-duplication screen; no claim of population independence',
        'no_runtime_evaluation':True,'passed':not flags}
    write_json(folder/'quality_public.json',qa)
    print('B3 semantic and annotation QA:',qa['passed'])
    if flags:raise ValueError('Semantic near-duplication flags require review inside construction boundary')


if __name__=='__main__':main()
