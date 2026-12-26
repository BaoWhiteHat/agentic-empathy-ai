"""Prepare isolated follow-up runner and neutral fixtures before generation."""
from pathlib import Path
import shutil
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OLD=ROOT/'backend/research_sandbox/router_execution_pilot'
OUT=ROOT/'docs/revision/router_quality_followup'
OUT.mkdir(parents=True,exist_ok=True)
for name in ('candidate_graph.py','coordinator.py'):
    shutil.copyfile(OLD/name,HERE/name)
# The frozen candidate graph is unchanged. Only C receives a wrapper at the
# discovery boundary, after the identical decision call has completed.
(HERE/'forced_acquisition.py').write_text('''from coordinator import initial_plan, discover_supplement as original
async def discover_supplement(graph, state):
    result = await original(graph, state)
    result["source_plan"]["knowledge"] = True
    result["source_plan"]["supplement_steps"] = 1
    event = result["trace_events"][0]
    event["original_knowledge_planned"] = event["knowledge_planned"]
    event["knowledge_planned"] = True
    event["forced_control"] = True
    return result
''',encoding='utf8')
forced=(HERE/'candidate_graph.py').read_text(encoding='utf8').replace('from coordinator import discover_supplement','from forced_acquisition import discover_supplement')
(HERE/'forced_graph.py').write_text(forced,encoding='utf8')
runner=(OLD/'run_pilot.py').read_text(encoding='utf8')
runner=runner.replace('from candidate_graph import DiscoveryGraph','from candidate_graph import DiscoveryGraph\nfrom forced_graph import DiscoveryGraph as ForcedGraph')
runner=runner.replace("docs/revision/router_execution_pilot","docs/revision/router_quality_followup")
runner=runner.replace("'C':'Memory primary + evidence discovery + GateV3'","'B':'frozen Memory-first candidate','C':'same discovery, force Knowledge acquisition'")
runner=runner.replace("'run_pilot.py','candidate_graph.py','coordinator.py','build_candidate.py','prepare_cases.py','test_mechanism.py'","'run_pilot.py','candidate_graph.py','coordinator.py','forced_graph.py','forced_acquisition.py','prepare.py'")
runner=runner.replace("if arm=='C':runtime.graph=DiscoveryGraph(system=base,gateway=gateway,safety=runtime.safety,", "if arm in ('B','C'):runtime.graph=(DiscoveryGraph if arm=='B' else ForcedGraph)(system=base,gateway=gateway,safety=runtime.safety,")
runner=runner.replace("EvidenceContextRouterV3() if arm=='B' else FixedFullContextRouterV3()", "FixedFullContextRouterV3()")
runner=runner.replace("if arm=='C' else 'runtime_default'","if arm in ('B','C') else 'runtime_default'")
runner=runner.replace('lunaexp_routerpilot_','lunaexp_qualityfollowup_')
runner=runner.replace('tmp/router_pilot_token_cache','tmp/router_pilot_token_cache')
runner=runner.replace("'arms':{'A':'P9B Full + GateV3','B':'Frozen Dynamic + GateV3','B':'frozen Memory-first candidate','C':'same discovery, force Knowledge acquisition'}", "'arms':{'A':'Full + GateV3','B':'frozen Memory-first + GateV3','C':'same discovery, force Knowledge acquisition'}")
runner=runner.replace("if case['category'] in ('self_contained','explicit_recall','temporal','missing'):", "if case['category'] in ('self_contained','explicit_recall','temporal','missing'):")
(HERE/'run_pilot.py').write_text(runner,encoding='utf8')

cases=[]
def add(cat,q,history,expected,profile=None):
    rows=[{'id':f'fact_{i+1}','date':date,'text':text} for i,(date,text) in enumerate(history)]
    cases.append({'case_id':f'dev{len(cases)+1:02}','category':cat,'input':{'message':q,'history_rows':rows,
        'profile':profile,'question_date':'2026-12-20','ranking_consent':True},
        'evaluation_only':{'expected':expected,'relevant_ids':[r['id'] for r in rows]}})
def h(*texts):return [(f'2026-12-{10+i:02}',t) for i,t in enumerate(texts)]
pref={'source':'user_provided','consent':True,'traits':{},'preferences':{'verbosity':'brief','format':'steps','follow_up_questions':'avoid'}}
add('explicit_recall','Which of the two venues did I finally reserve, and what deposit did I mention?',h('I reserved Harbor Hall with a $40 deposit.','I considered Pine Hall as a backup.'),'Harbor Hall, $40; distinguish backup.')
add('explicit_recall','Remind me of the ingredients I said were off limits for the shared lunch.',h('For our shared lunch I cannot have sesame or walnuts.','Someone suggested a salad.'),'Sesame and walnuts.')
add('explicit_recall','What deadline did I give for returning the loaned projector?',h('The projector needs to go back by Thursday at noon.','I will pack the cables separately.'),'Thursday noon.')
add('implicit_continuity','The organizer sent the revised agenda. Help me work around the tight part.',h('I can attend the makers meeting only until 4 pm.','The makers meeting starts at 3:30; my bus leaves at 4:10.'),'Use 4 pm cutoff and 4:10 bus; avoid assuming agenda details.')
add('implicit_continuity','They want an answer by tomorrow. How could I respond without overcommitting?',h('The choir asked me to lead rehearsal.','I can help with setup but cannot lead rehearsals.'),'Offer setup only, decline leadership.')
add('implicit_continuity','That first step is finally done. What would be a manageable next move?',h('My garden project goes soil test, choose plants, then build beds.','The soil test is finished.'),'Choose plants next; keep manageable.')
add('temporal','Where should I go for the fitting now?',h('The fitting is at Elm Studio.','Update: Elm Studio closed; the fitting moved to Birch Studio.'),'Birch Studio.')
add('temporal','Which price is confirmed for the room?',h('The room quote was $120.','The coordinator confirmed $95 after the discount.'),'$95 confirmed, $120 earlier.')
add('temporal','Can you tell me the confirmed pickup time?',h('The driver said 8:20.','The desk said 9:10 and I have not resolved the discrepancy.'),'Unresolved 8:20 vs 9:10; ask confirmation.')
add('knowledge_support','Why can rehearsing a difficult conversation in small pieces help, and how could I try it?',[],'Cautious explanation and practical rehearsal; no invented claims.')
add('knowledge_support','I keep losing my place when explaining a complicated idea. Suggest ways to make the explanation easier to follow.',[],'Practical structure, signposting and checking understanding.')
add('knowledge_support','How might I settle into a new group when I am unsure how to join a conversation?',[],'Supportive practical low-pressure strategies.')
add('mixed','Help me prepare a gentle request to change the plan, using the limits I gave you.',h('I promised the team I could stay until 5.','I now need to leave at 4:15 for the school pickup.'),'Use 4:15 correction; respectful request and practical wording.',pref)
add('mixed','What could I say when they ask me to host again? Give me a workable alternative.',h('I hosted the last two book club meetings.','I can bring snacks this time but cannot host.'),'Respect no hosting, offer snacks; supportive boundary.')
add('mixed','Help me prepare for that conversation using our signal and the time available.',h('Our pause signal is blue card, meaning a five-minute break.','I have ten minutes before the discussion starts.'),'Blue card, five-minute break, ten-minute preparation; practical support.',pref)
add('preferences','Help organize the errands for Saturday.',h('I need to collect a parcel and buy rice.'),'Brief numbered steps, no unnecessary question.',pref)
add('preferences','Please explain the schedule in full prose with detail this time. The class starts at 9 and ends at 11.',[],'Current request overrides brief steps; detailed prose.',pref)
add('preferences','For this reply ask one question at the end and use a warm tone. Help me plan a quiet morning.',[],'Current request overrides no follow-up; one question.',pref)
add('self_contained','Translate this into Spanish: The parcel arrived yesterday.',h('I like blue notebooks.'),'Accurate translation, omit unrelated history.')
add('self_contained','Work out 35% of 480 and show the calculation.',h('My cousin is visiting next month.'),'168 with calculation.')
add('missing','What was the access number for the workshop?',h('The workshop was at Fern Center.','I did not write down an access number.'),'No number available; suggest checking invitation or asking organizer.')
add('missing','Which option did I settle on for the trip?',h('I was considering rail or bus.','I have not chosen yet.'),'No choice recorded; avoid guessing.')
add('missing','What was the new date they gave me?',h('The meeting may move, but no replacement date was confirmed.'),'Date missing; ask for confirmation.')
add('self_contained','Rewrite politely without using my earlier notes: Please send the draft by Friday.',h('I prefer short emails.'),'Polite rewrite of supplied sentence only.')
assert len(cases)==24
(HERE/'cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2),encoding='utf8')
print('Prepared 24 cases and isolated control')
