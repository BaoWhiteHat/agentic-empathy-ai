"""Small authored probe of current keyword+GoEmotions vs GoEmotions alone."""
import json, os, time
from pathlib import Path
os.environ.setdefault('HF_HUB_OFFLINE','1')
from agent.perception import PerceptionAgent
from .common import OUT, save

CASES=[
 ('sad','I feel sad and completely alone tonight.'),('sad','I miss my dog so much since she died.'),
 ('anxious','I am worried about my exam tomorrow and cannot stop thinking about it.'),
 ('anxious','My mind is racing and I feel terrified about the appointment.'),
 ('angry','I am furious that my friend shared my private message.'),('angry','I am annoyed and fed up with this unfair decision.'),
 ('happy','I am so happy that I finally finished the project.'),('happy','I feel proud and excited about the good news.'),
 ('love','I am grateful for my sister and care about her a lot.'),('love','I admire how kind my friend was today.'),
 ('neutral','The meeting starts at three and the report is attached.'),('neutral','I took the bus home and bought some bread.'),
 ('neutral','I am not sad about the change; I just need time to adjust.'),
 ('neutral','I do not hate my coworker; I am confused by what happened.'),
 ('angry','THIS IS SO UNFAIR AND I AM FURIOUS.'),('sad','I am not angry, just disappointed that it fell through.'),
 ('confusion','I do not understand why the schedule changed again.'),('happy','That was a lovely surprise; I feel delighted.'),
 ('anxious','I am not worried about the presentation; I have practiced.'),
 ('sad','I feel empty and hopeless after weeks of setbacks.'),
]

def run():
 agent=PerceptionAgent()
 if not agent.use_model: raise RuntimeError('Frozen local GoEmotions model unavailable; no fallback-only comparison')
 results=[];started=time.perf_counter()
 for i,(gold,text) in enumerate(CASES):
  current=agent.detect_emotion(text)
  raw=max(agent.classifier(text[:512])[0],key=lambda x:x['score'])
  model={'emotion':agent._map_model_emotion(raw['label']),'confidence':float(raw['score'])}
  results.append({'id':f'PERC-{i+1:02d}','gold':gold,'text':text,'current':current,'model_only':model,'raw_label':raw['label']})
 def metrics(key):
  n=len(results); acc=sum(r[key]['emotion']==r['gold'] for r in results)/n
  labels=sorted({r['gold'] for r in results}); per={x:sum(r[key]['emotion']==r['gold'] for r in results if r['gold']==x)/sum(r['gold']==x for r in results) for x in labels}
  return {'accuracy':acc,'macro_recall':sum(per.values())/len(per),'per_label_recall':per,'mean_confidence':sum(r[key]['confidence'] for r in results)/n}
 out=OUT/'phase3_perception';save(out/'comparison.json',{'description':'20 authored development messages; manually assigned broad emotion labels; local frozen GoEmotions model; exploratory only, not validated annotation.','model':'SamLowe/roberta-base-go_emotions','n':len(results),'current_keyword_model':metrics('current'),'model_only':metrics('model_only'),'elapsed_seconds':time.perf_counter()-started,'cases':results})
 print(json.dumps({'n':len(results),'current':metrics('current'),'model_only':metrics('model_only'),'elapsed_s':round(time.perf_counter()-started,2)},indent=2))

if __name__=='__main__':run()
