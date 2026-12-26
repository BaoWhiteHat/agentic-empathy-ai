"""Official-prompt binary judging, separate from local supplementary metrics."""
from .longmemeval_prompt import get_anscheck_prompt
from .core import digest,lexical

PROTOCOL={'version':'longmemeval-official-prompt-1','model':'gpt-4o-2024-08-06',
          'reasoning_effort':None,
          'temperature':0,'max_tokens':10,'max_attempts':2,
          'upstream_commit':'d6dc8b50a2d9ac0c99485ea28fa5755c62414c34',
          'parser':'single yes/no with optional terminal period; malformed output missing after two attempts',
          'exception':'Published benchmark evaluator; not a runtime language-model override'}


def score(case,response,client):
    reference=case['reference']
    prompt=get_anscheck_prompt(case['category'],case['input']['message'],reference['answer'],
                               response['response'],reference.get('abstention',False))
    attempts=[]
    for _ in range(PROTOCOL['max_attempts']):
        result=client.chat.completions.create(model=PROTOCOL['model'],temperature=0,max_tokens=10,
                                              messages=[{'role':'user','content':prompt}])
        raw=result.choices[0].message.content or ''
        if result.model != PROTOCOL['model']:
            raise ValueError('Official evaluator model identity mismatch')
        attempts.append({'raw':raw,'model':result.model,
                         'usage':result.usage.model_dump() if result.usage else None})
        if result.usage:
            from .provider import normalized_usage
            attempts[-1]['call']=normalized_usage(result.id,result.model,result.usage.model_dump(),'external_judging')
        normalized=raw.strip().lower().removesuffix('.')
        if normalized in ('yes','no'):
            return {'official_prompt_accuracy':int(normalized=='yes'),
                    'supplementary_lexical':int(lexical(reference['answer'],response['response'])),
                    'attempts':attempts,'protocol_hash':digest(PROTOCOL)}
    return {'official_prompt_accuracy':None,'status':'invalid','attempts':attempts,
            'supplementary_lexical':int(lexical(reference['answer'],response['response'])),
            'protocol_hash':digest(PROTOCOL)}
