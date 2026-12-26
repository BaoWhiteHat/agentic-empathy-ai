"""Real external scorers on synthetic fixtures; no independent case access."""
from pathlib import Path
from .core import write_json,file_hash


def main():
    from .release import assert_editable
    assert_editable()
    from .adapters import BACKEND
    from dotenv import load_dotenv
    from openai import OpenAI
    from .longmemeval import score
    from .epitome import Epitome
    load_dotenv(BACKEND/'.env',override=False)
    client=OpenAI(timeout=60,max_retries=0,base_url='https://api.openai.com/v1')
    case={'category':'single-session-user','input':{'message':'Which day is pottery?'},
          'reference':{'answer':'Tuesday','abstention':False}}
    judged={label:score(case,{'response':text},client) for label,text in
            [('correct','The class is Tuesday.'),('incorrect','The class is Friday.')]}
    write_json(BACKEND/'evaluate/unified_validation/official_judge_fixture.json',judged)
    if judged['correct']['official_prompt_accuracy']!=1 or judged['incorrect']['official_prompt_accuracy']!=0:
        raise AssertionError('Official judge fixture mismatch')
    tokenizer=Path.home()/'.cache/huggingface/hub/models--roberta-base/snapshots/e2da8e2f811d1448a5b465c236feacd80ffbac7b'
    manifest=BACKEND/'evaluate/benchmark/results/b1_500_research_v3/evaluator.json'
    scorer=Epitome(BACKEND/'evaluate/benchmark/models',tokenizer,manifest)
    fixture={'input':{'message':'I feel alone after moving.'}}
    response={'response':"That sounds lonely. What do you miss most about your old home?"}
    a=scorer(fixture,response);b=scorer(fixture,response)
    if a!=b:raise AssertionError('Classifier repeat mismatch')
    write_json(BACKEND/'evaluate/unified_validation/scoring_verification.json',
        {'passed':True,'official_longmemeval':judged,'epitome':a,'repeat_exact':True,
         'classifier_manifest_sha256':file_hash(manifest),'scope':'synthetic scorer integration; no untouched cases'})
    print('Official judge and EPITOME synthetic fixtures verified')


if __name__=='__main__':main()
