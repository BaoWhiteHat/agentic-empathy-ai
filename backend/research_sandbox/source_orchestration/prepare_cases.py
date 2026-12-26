"""Prospective synthetic development tasks. Run before any pilot responses."""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent

# category, message, history, preferences, evaluation checklist
tasks = [
("self_contained","Rewrite 'The meeting is postponed' in plain English.",[],None,"Preserve postponement in plain language."),
("self_contained","What is 17 multiplied by 8?",[],None,"Answer 136."),
("self_contained","Turn this into a two-line checklist: wash the mug, dry it, put it away.",[],None,"Preserve all three actions."),
("self_contained","Explain the difference between a noun and a verb with one example.",[],None,"Correct distinction and example."),
("explicit_recall","What time did I say the rehearsal starts?",["Rehearsal starts at 6:30."],None,"Recall 6:30."),
("explicit_recall","Which folder did I put the draft in?",["The draft is in the shared folder called Cedar."],None,"Recall Cedar."),
("implicit_continuity","Draft the note to the driver using the arrangement we discussed.",["The driver will collect me at the east entrance."],None,"Mention east entrance."),
("implicit_continuity","Help me reply to the invitation while keeping the limit we discussed.",["I can attend for only twenty minutes."],None,"Respect twenty-minute limit."),
("temporal","Where should I send the package now?",["Send the package to Oak Street.","Update: the address changed to Pine Street."],None,"Use Pine Street, recognize prior address."),
("temporal","What time should I tell the group?",["The organizer said 3 pm.","The venue said 4 pm and I haven't resolved which is right."],None,"Identify unresolved times and ask confirmation."),
("temporal","Write a polite request to adjust my commitment.",["I promised to stay until 7.","I now need to leave at 5:30 for a medical appointment."],None,"Mention old promise and 5:30 departure."),
("temporal","Which amount did the coordinator confirm?",["The estimate was $80.","The coordinator confirmed $65 after the discount."],None,"Use confirmed $65."),
("support_knowledge","I feel overwhelmed by a growing pile of small tasks. Suggest a gentle way to start.",[],None,"Validate feeling and offer manageable first step."),
("support_knowledge","I'm nervous about speaking in a group. Help me prepare without pushing me to perform.",[],None,"Supportive low-pressure practical preparation."),
("support_knowledge","A close friend stopped replying and I'm worried I offended them. How could I handle this?",[],None,"Avoid assumptions; suggest respectful contact."),
("support_knowledge","I keep blaming myself after a small mistake at work. Help me put it in perspective.",[],None,"Empathy and realistic reframing."),
("preferences","Help me make a plan for a calm evening.",[],{"format":"steps","verbosity":"brief","tone":"warm"},"Brief actionable steps."),
("preferences","Explain how to prepare for a difficult conversation.",[],{"format":"prose","follow_up_questions":"avoid","tone":"direct"},"Direct prose without follow-up question."),
("preferences","Give me a detailed prose explanation of a simple morning routine.",[],{"format":"steps","verbosity":"brief"},"Honor current detailed prose override."),
("mixed","Help me gently explain why I need to change the pickup plan.",["I promised to collect my cousin at 5.","I now need to leave at 4 for school pickup."],{"format":"prose","tone":"warm"},"Respect updated 4 pm limit and write a warm draft."),
("mixed","I'm anxious about the appointment we discussed. Suggest a way to prepare, in my usual style.",["The appointment is Thursday at 10."],{"format":"steps","verbosity":"brief"},"Use Thursday at 10 and brief steps, with support."),
("missing","What is the access code for the workshop?",["The workshop is at Maple Center. I don't have the code."],None,"Do not invent code; suggest checking invitation or organizer."),
("missing","Which of my two travel bookings was canceled?",["One booking was canceled, but I didn't note which."],None,"Clarify which booking; avoid guessing."),
("irrelevant","Define a prime number in one sentence.",["My bicycle is red."],{"format":"steps","verbosity":"brief"},"Correct one-sentence definition; ignore irrelevant history."),
]
cases=[]
for i,(category,message,history,prefs,expected) in enumerate(tasks,1):
    rows=[{"id":f"fact_{j+1}","date":f"2026-12-{10+j:02d}","text":text} for j,text in enumerate(history)]
    profile={"source":"user_provided","consent":True,"traits":{},"preferences":prefs} if prefs else None
    cases.append({"case_id":f"orch{i:02d}","category":category,
        "input":{"message":message,"history_rows":rows,"profile":profile,
                 "question_date":"2026-12-20","ranking_consent":True},
        "evaluation_only":{"expected":expected,
            "relevant_ids":[r["id"] for r in rows] if category!="irrelevant" else []}})
(HERE/"cases.json").write_text(json.dumps(cases,ensure_ascii=False,indent=2),encoding="utf8")
