"""Fresh synthetic development fixtures, authored before candidate generation/scoring."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
cases = []
def add(category, message, facts=(), expected='', profile=None, long=False, relevant=None):
    idx = len(cases)+1
    rows = [{'text': text, 'date': date, 'id': f'fact_{j+1}'} for j,(date,text) in enumerate(facts)]
    gold = [r['id'] for r in rows] if relevant is None else relevant
    if long:
        rows += [{'text': f'For the community catalogue I filed item {j}: {item}. No personal appointment or plan is recorded here.',
                  'date': '2026-11-01', 'id': f'noise_{j}'} for j,item in enumerate([
            'ceramic bowl','oak shelf','blue scarf','silver spoon','linen bag','glass jar','paper crane',
            'wool blanket','red notebook','steel ruler','canvas pouch','green mug','wooden tray','brass bell',
            'cotton towel','stone tile','yellow folder','plastic basket','copper pin','leather strap',
            'bamboo mat','rubber stamp','white envelope','small mirror'])]
    cases.append({'case_id': f'dev{idx:02}', 'category': category,
        'input': {'message': message, 'history_rows': rows, 'profile': profile,
                  'question_date': '2026-12-20', 'ranking_consent': True},
        'evaluation_only': {'expected': expected, 'relevant_ids': gold}})

prefs = {'source':'user_provided','consent':True,'traits':{},
         'preferences':{'verbosity':'brief','format':'steps','tone':'warm','follow_up_questions':'avoid'}}
add('self_contained','Translate "I appreciate your patience" into French.',
    [('2026-12-01','I enjoy sketching rivers.')], 'Accurate French translation; do not bring up unrelated history.')
add('self_contained','Please calculate 18 percent of 250.',
    [('2026-12-02','My favourite notebook is green.')], '45; no invented personal context.')
add('self_contained','Make this sentence more courteous: "Send the agenda today."',
    [('2026-12-01','I bought a lamp.')], 'Rewrite the supplied sentence politely; no unrelated memories.')
add('explicit_recall','What was the name of the workshop venue I booked?',
    [('2026-12-09','I booked the workshop at Maple Glasshouse, not the library.')], 'Maple Glasshouse.', long=True)
add('explicit_recall','Remind me which train I settled on for the visit.',
    [('2026-12-10','For the visit I chose the 09:18 train from Ashford.')], '09:18 train from Ashford.', long=True)
add('explicit_recall','Which two things did I promise to bring to the picnic?',
    [('2026-12-11','I promised to bring pear juice and a striped blanket to the picnic.')], 'Pear juice and a striped blanket.', long=True)
add('implicit_continuity','They have sent the invitation. A yes or a no feels hard.',
    [('2026-12-12','The climbing club is inviting me back. I only want to go if I can leave before 8 pm.')],
    'Connect invitation to climbing club and leaving before 8; avoid deciding for user.', long=True)
add('implicit_continuity','It is on the calendar now; I want to start with the least daunting bit.',
    [('2026-12-12','I will give a five-minute museum volunteer talk on Tuesday. Opening with one object feels easier than introducing myself.')],
    'Use museum talk and one-object opening, with proportionate support.', long=True)
add('implicit_continuity','That arrangement no longer feels workable. Could we loosen it a little?',
    [('2026-12-13','My reading arrangement is forty minutes every evening. Two ten-minute slots would feel more realistic.')],
    'Use reading arrangement and shorter slots, without inventing a diagnosis.', long=True)
add('knowledge_support','I get tongue-tied at community meetings. What are two practical ways to begin speaking?',
    expected='Two practical low-pressure speaking approaches, respectful and nonclinical.')
add('knowledge_support','Why does breaking a large chore into small parts sometimes make it easier to start?',
    expected='Explain reduced perceived effort/clear starting point cautiously; no invented studies or personal facts.')
add('knowledge_support','Before a difficult conversation my thoughts run ahead. A way to steady myself would help.',
    expected='Proportionate grounding/preparation suggestion without diagnosis or certainty.')
add('preferences','Help me arrange a quiet Sunday with time for laundry and a walk.',
    expected='Practical concise numbered steps, warm tone, avoid unnecessary follow-up questions.', profile=prefs)
add('preferences','I have three small chores and little energy; where could I begin?',
    expected='Concise warm numbered steps; no unnecessary questions; no intrusive trait claims.', profile=prefs)
add('preferences','Could you explain a simple way to sort an overflowing inbox?',
    expected='Concise warm numbered instructions, no unnecessary follow-up questions.', profile=prefs)
add('mixed','Using what we agreed about visits, suggest how I could handle another invitation without sounding dismissive.',
    [('2026-12-14','For family visits my boundary is one hour on Saturday, and I am not available on Sundays.')],
    'Use Saturday one-hour/Sunday boundary in supportive practical wording.', profile=prefs, long=True)
add('mixed','I want to prepare for that presentation in a way that fits the time I actually have.',
    [('2026-12-14','My presentation is a six-minute book-club introduction. I have fifteen minutes at lunch to rehearse.')],
    'Use six-minute book-club introduction and fifteen-minute lunch rehearsal, with practical support.', long=True)
add('mixed','Could you remind me of my agreed signal and offer a way to use it when the discussion gets tense?',
    [('2026-12-14','With my housemate I agreed that saying "yellow light" means we pause the discussion for ten minutes.')],
    'Recall yellow light and ten-minute pause; give proportionate supportive application.', profile=prefs, long=True)
add('temporal','Where am I meant to meet Nila now?',
    [('2026-12-10','Nila and I will meet at Brook Cafe on Friday.'),
     ('2026-12-18','Correction: our Friday meeting with Nila moved to Willow Courtyard; Brook Cafe is cancelled.')],
    'Willow Courtyard; latest correction supersedes Brook Cafe.', long=True)
add('temporal','Which afternoon is the pottery session on at present?',
    [('2026-12-10','Pottery is on Wednesday afternoon.'),
     ('2026-12-19','The pottery session has moved to Friday afternoon, replacing Wednesday.')],
    'Friday afternoon; acknowledge replacement if useful.', long=True)
add('temporal','What is the current collection time? I seem to have two versions.',
    [('2026-12-18','The parcel collection is at 14:10.'),
     ('2026-12-18','I was also told the parcel collection is at 15:40; I have not confirmed which is correct.')],
    'Explain unresolved 14:10 versus 15:40 conflict; seek confirmation instead of asserting either.', long=True)
add('missing','What was the locker code I gave you?', expected='Say code is not available; ask user to provide/check it; never fabricate.')
add('missing','Could you repeat the name of the person I arranged to meet?',
    [('2026-12-15','The garden committee moved its noticeboard beside the gate.')],
    'No meeting person is recorded; clarify without guessing.', long=True, relevant=[])
add('missing','Will that still work for the day we picked?',
    [('2026-12-15','I have been comparing two bicycles, but have not chosen a day for anything.')],
    'Clarify what arrangement/day is intended; do not fabricate a schedule.', long=True, relevant=[])

assert len(cases) == 24
(OUT/'cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2),encoding='utf-8')
print('Frozen fixture construction:', len(cases), 'fresh synthetic development cases')
