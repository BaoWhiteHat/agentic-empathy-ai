"""Matched Luna probe of neutral, OCEAN-derived and explicit style guidance."""
import json, random
from pathlib import Path
from agent.dialogue_prompt_evidence_v3 import build_prompt
from agent.style_profile_v3 import build_style_guidance
from ..gateway import LunaDialogue
from ..runtime import make_gateway, usage_scope
from .common import OUT, save, setup_env

OUTDIR=OUT/'phase3_ocean'
CASES=[
 {'id':'OCEAN-01','message':'I have several tasks piling up and do not know where to start. How should I organize tomorrow?',
  'profile':{'conscientiousness':.9},'preference':'Please keep it flexible and brief. Avoid numbered steps.'},
 {'id':'OCEAN-02','message':'I am trying to understand why I keep avoiding a conversation with my sister.',
  'profile':{'openness':.9},'preference':'Please stay concrete and ask one question at a time.'},
 {'id':'OCEAN-03','message':'I feel lonely tonight, though I do not really want to explain everything.',
  'profile':{'extraversion':.9},'preference':'Please do not ask me a question right now.'},
 {'id':'OCEAN-04','message':'I made a mistake at work and need to tell my manager.',
  'profile':{'agreeableness':.2},'preference':'Please use a gentle, collaborative tone.'},
]
ARMS=('neutral','ocean_guidance','explicit_preference')

def run():
 setup_env(); gateway=make_gateway(); out=OUTDIR/'generation.json'; rows=json.loads(out.read_text()) if out.exists() else []; done={r['id'] for r in rows}
 try:
  for case in CASES:
   if case['id'] in done: continue
   guidance=build_style_guidance(case['profile']); answers={}
   contexts={'neutral':'none','ocean_guidance':guidance,'explicit_preference':case['preference']}
   for arm,style in contexts.items():
    prompt=build_prompt(case['message'],'neutral','',style,'')
    with usage_scope() as usage: response=LunaDialogue(gateway).invoke(prompt).content
    answers[arm]={'response':response,'usage':usage}
   rows.append({**case,'ocean_guidance':guidance,'answers':answers}); save(out,rows); print('generated',case['id'],flush=True)
  scorepath=OUTDIR/'judgments.json'; scores=json.loads(scorepath.read_text()) if scorepath.exists() else []; judged={r['id'] for r in scores}
  fields=['preference_adherence','appropriateness','empathy','unsupported_assumptions','naturalness']
  item={'type':'object','properties':{k:{'type':'integer','minimum':1,'maximum':5} for k in fields},'required':fields,'additionalProperties':False}
  schema={'type':'object','properties':{x:item for x in 'ABC'},'required':list('ABC'),'additionalProperties':False}
  for row in rows:
   if row['id'] in judged: continue
   order=list(ARMS); random.Random(row['id']+'|phase3-ocean').shuffle(order)
   payload={'message':row['message'],'explicit_preference':row['preference'],
     'responses':{k:row['answers'][arm]['response'] for k,arm in zip('ABC',order)}}
   with usage_scope() as usage:
    result=gateway.respond([{'role':'system','content':'Rate each anonymous reply from 1 to 5 on the requested dimensions. Preference adherence means following the user-stated communication request. Appropriateness means fitting the current situation. Empathy means responding with care. Unsupported assumptions should score higher when absent. Naturalness means clear, conversational language. Do not infer personality or reward the profile label; assess the replies against the message and explicit preference.'},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}],schema=schema,structured=True)
   raw=json.loads(result.output_text); mapped={arm:raw[label] for label,arm in zip('ABC',order)}
   scores.append({'id':row['id'],'scores':mapped,'blind_order':order,'usage':usage});save(scorepath,scores);print('judged',row['id'],flush=True)
 finally: gateway.client.close()

if __name__=='__main__':run()
