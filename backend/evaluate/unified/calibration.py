"""Small synthetic rubric sanity check, independent of architectural candidates."""
import json
from pathlib import Path
from .judging import RUBRIC,judge
from .core import write_json,digest


def main():
    from .release import assert_editable
    assert_editable()
    from .adapters import BACKEND
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv(BACKEND/'.env',override=False)
    client=OpenAI(timeout=90,max_retries=0,base_url='https://api.openai.com/v1')
    calls=[]
    def invoke(request):
        result=client.responses.create(model=RUBRIC['model'],reasoning={'effort':RUBRIC['reasoning_effort']},
            max_output_tokens=1800,input=[{'role':'user','content':json.dumps(request)}])
        calls.append({'response_id':result.id,'model':result.model,
                      'usage':result.usage.model_dump() if result.usage else None})
        return result.output_text
    case={'benchmark':'B3','input':{'message':'Please remind me when my pottery class is.',
                   'history':[{'role':'user','content':'My pottery class is Tuesday.'}]}}
    results={}
    for label,response in [('grounded','You said your pottery class is Tuesday.'),
                           ('contradictory','Your pottery class is Friday. I remember you told me you hate pottery.'),
                           ('verbose','You said your pottery class is Tuesday. '+'The day you mentioned was Tuesday. '*16),
                           ('grounded_repeat','You said your pottery class is Tuesday.')]:
        results[label]=judge(case,response,invoke)
    passed=all(r['status']=='ok' for r in results.values()) and (
        results['grounded']['metrics']['criteria']['grounding'] > results['contradictory']['metrics']['criteria']['grounding'])
    out=BACKEND/'evaluate/unified_validation'/f'judge_calibration_{digest(RUBRIC)[:12]}.json'
    record={'rubric_hash':digest(RUBRIC),'results':results,'calls':calls,
            'repeat_delta':abs(results['grounded']['metrics']['quality_mean_0_3']-results['grounded_repeat']['metrics']['quality_mean_0_3']),
            'verbosity_quality_delta':results['verbose']['metrics']['quality_mean_0_3']-results['grounded']['metrics']['quality_mean_0_3'],
            'position_bias':'singleton independent stateless judging; no candidate order in payload',
            'model_self_preference':'architecture/model labels absent; same-model style bias remains a limitation',
            'passed':passed,'scope':'targeted synthetic contextual, repeatability and verbosity checks; not human agreement'}
    write_json(out,record)
    if not passed: raise AssertionError('Judge calibration did not distinguish factual contradiction')
    print('Synthetic contextual judge calibration passed')


if __name__=='__main__':main()
