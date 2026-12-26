"""Construct and freeze the independent 240-case Phase 3D Router v1 holdout.

All prompts and gold labels are researcher-authored. Runtime cases and gold
labels are written to separate files so annotation targets never enter model
generation prompts.
"""
from __future__ import annotations

import hashlib
import json
import re
import difflib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "backend/evaluate/benchmark/results/b3_router_v2_holdout"

PROFILES = [
    {"openness": .76, "conscientiousness": .72, "extraversion": .34, "agreeableness": .77, "neuroticism": .62},
    {"openness": .31, "conscientiousness": .83, "extraversion": .42, "agreeableness": .59, "neuroticism": .37},
    {"openness": .69, "conscientiousness": .41, "extraversion": .74, "agreeableness": .46, "neuroticism": .58},
    {"openness": .44, "conscientiousness": .78, "extraversion": .27, "agreeableness": .84, "neuroticism": .71},
    {"openness": .82, "conscientiousness": .57, "extraversion": .66, "agreeableness": .38, "neuroticism": .29},
    {"openness": .39, "conscientiousness": .67, "extraversion": .53, "agreeableness": .73, "neuroticism": .81},
    {"openness": .58, "conscientiousness": .88, "extraversion": .31, "agreeableness": .68, "neuroticism": .46},
    {"openness": .73, "conscientiousness": .35, "extraversion": .81, "agreeableness": .57, "neuroticism": .64},
]
PARTIAL_PROFILES = [
    {"agreeableness": .82}, {"conscientiousness": .79}, {"openness": .77},
    {"extraversion": .29}, {"neuroticism": .71}, {"conscientiousness": .34},
    {"agreeableness": .36}, {"openness": .33}, {"extraversion": .76},
    {"neuroticism": .32}, {"conscientiousness": .86}, {"agreeableness": .75},
]
DEFAULT_PROFILE = {"openness": .5, "conscientiousness": .5, "extraversion": .5,
                   "agreeableness": .5, "neuroticism": .5}

# One row per case: current message, prior user turn, prior assistant turn,
# emotion, explicit preference, and whether the history has optional utility.
A = [
    ("I spilled tea across my meeting notes. The pages are still readable, but I feel scattered. Give me one quick reset.", "I was looking for a compact soup pot for a narrow shelf.", "The 18-centimeter pot seemed easiest to store.", "anxious", "one small step", False),
    ("The parcel is two days late and I keep checking the tracking page. Help me stop refreshing it for the next hour.", "I compared wool and synthetic socks for a winter walk.", "The synthetic pair dried faster after rain.", "frustrated", "brief and practical", False),
    ("My lecture ended late and I missed the shuttle. I am annoyed with myself, though the delay was outside my control. What now?", "I wanted to find a quiet place to sketch near the river.", "The east bank has several benches away from the path.", "sad", "no list", False),
    ("I wrote the wrong room number in a calendar invite and corrected it. I still feel embarrassed. Can you help me put it in perspective?", "I was choosing a desk lamp with a warmer bulb.", "A dimmable lamp may work better after sunset.", "ashamed", "gentle tone", False),
    ("The checkout line barely moved and I am late getting home. Suggest a way to make the next ten minutes feel less irritating.", "I asked whether a basil plant would survive on a shaded windowsill.", "It may need a spot with more morning light.", "frustrated", "one sentence", False),
    ("I forgot to attach a file to a routine email, sent a follow-up, and feel foolish. What is a proportionate next step?", "I was looking at a beginner's guide to repairing a loose button.", "A small needle and matching thread are enough for a first attempt.", "anxious", "clear steps", False),
    ("The community pool was closed when I arrived. I am disappointed but can go another day; help me choose what to do with this free half-hour.", "I asked how to pack a camera safely in a day bag.", "A padded sleeve helps keep the lens from knocking against keys.", "sad", "light and low-pressure", False),
    ("My neighbor's renovation noise interrupted my reading again. I want to settle down before I decide whether to speak with them.", "I was trying to identify a bird that visits the balcony rail.", "The red patch under its wing suggests a house finch.", "irritated", "no advice about confrontation", False),
    ("I dropped a jar of oats and cleaned it up. Nothing broke, but I am tense. Give me a short way to reset before cooking.", "I compared two reusable lunch boxes for work.", "The glass one is heavier but does not retain food odors.", "tense", "short response", False),
    ("A friend canceled tonight because they are sick. I miss them and also understand. Help me plan a pleasant evening at home.", "I asked whether the local print shop can bind a small booklet.", "They offer a simple staple binding for short documents.", "lonely", "warm, not overly cheerful", False),
    ("The train platform announcement changed twice, and I am now on the right platform. I feel rattled. What can help me stay present?", "I was comparing two styles of rain jacket for cycling.", "The longer cut covered more of the backpack.", "anxious", "two options maximum", False),
    ("I spent twenty minutes searching for my glasses, then found them beside the sink. I am laughing now but still keyed up. Help me wind down.", "I was asking how to label storage jars for baking supplies.", "A waterproof marker stays legible when the jars are washed.", "relieved", "calm pace", False),
    ("The recipe turned out saltier than I expected. Dinner is still edible. Suggest one way to salvage it without starting over.", "I wanted ideas for a small balcony herb garden.", "Parsley and chives tolerate partial shade better than rosemary.", "disappointed", "direct answer", False),
    ("My video call froze while I was explaining a simple update. I repeated the main point and the meeting moved on. Help me let go of the awkwardness.", "I wondered whether a paper map is useful on a short coastal walk.", "It can help if the phone signal drops near the cliffs.", "embarrassed", "no pep talk", False),
    ("I have four errands left and only one hour. Here are the stops: pharmacy, parcel locker, and grocery store; the fourth can wait. Help me sequence them.", "I asked about a stain on a canvas tote bag.", "Cold water and mild soap are a reasonable first try.", "overwhelmed", "simple order", False),
    ("The printer jammed right before I needed one page. I cleared it and printed successfully, but I am still annoyed. Give me a brief reset.", "I was choosing between a puzzle book and a watercolor pad.", "The watercolor pad is less noisy for a shared room.", "frustrated", "brief", False),
    ("I misread a sign at the park and walked the longer loop. I am tired but safe, and I would like to finish the afternoon pleasantly.", "I asked what to bring to a neighborhood seed swap.", "Small labeled envelopes make it easy to share seeds.", "tired", "one gentle suggestion", False),
    ("My soup cooled while I answered a call. It is easy to reheat, yet I feel irritated by the interruption. Help me shift gears.", "I asked how to clean a dusty keyboard without removing the keys.", "A soft brush and compressed air can reach the spaces.", "irritated", "no elaborate routine", False),
    ("The library study room was already booked, so I found a seat in the reading area. I can work here. Help me start without overthinking.", "I looked for a sturdy folder for loose sheet music.", "A folder with interior pockets keeps the pages from sliding out.", "uncertain", "one starting point", False),
    ("I forgot to charge my headphones and have a quiet commute instead. I am not upset, just unsettled by the change. What could I do?", "I compared two sizes of ceramic plant saucers.", "The wider saucer catches extra water but takes more shelf space.", "neutral", "plain language", False),
    ("My jacket zipper caught on the lining, then worked after I eased it loose. I feel silly for panicking. Give me a grounded response.", "I asked how to keep a paper calendar from curling at the corners.", "A clipboard can hold it flat on a desk.", "ashamed", "grounded, not reassuring clichés", False),
    ("The cafe had run out of the pastry I wanted. I picked another and still feel oddly disappointed. Help me make the moment smaller.", "I asked whether a compact umbrella fits in a bicycle pannier.", "A folding umbrella usually fits beside a small repair kit.", "disappointed", "short", False),
    ("I left a water bottle on the bus but have the route and stop information. I will contact transit later. Help me focus on what I can do now.", "I was deciding which color thread to use for a hem.", "Navy thread blends with most dark denim.", "worried", "actionable but brief", False),
    ("The rehearsal room was warmer than expected and I lost focus. I am home now. Suggest a simple way to cool down and reset.", "I asked about storing a small collection of postcards.", "A shallow archival box keeps them together without bending.", "tired", "no more than two steps", False),
    ("I opened the wrong document during a workshop and corrected it quickly. No one commented. Help me stop replaying that moment.", "I asked how to compare two secondhand book editions.", "Checking the page count and publication year helps distinguish them.", "embarrassed", "kind but matter-of-fact", False),
    ("The grocery store moved the tea aisle, and I found what I needed after asking a clerk. I am more drained than the task deserves. What now?", "I was looking for a simple way to mend a torn tote strap.", "A few tight stitches can hold a light bag temporarily.", "drained", "no assumptions about me", False),
    ("I got caught in a short shower without an umbrella. I am dry now but grumpy. Suggest one small comfort for the rest of the evening.", "I asked whether a wooden cutting board needs oiling.", "A thin coat of food-safe mineral oil helps prevent drying.", "irritated", "one suggestion", False),
    ("My phone autocorrect changed a harmless text and I sent a correction. I know it is minor, but my body still feels tense. Help me settle.", "I compared two routes to a weekend farmers market.", "The park route has fewer crossings but is a little longer.", "tense", "calm and concise", False),
    ("I rearranged the bookshelf and now one shelf looks uneven. It is not urgent. Help me decide whether to stop for today.", "I asked if a small thermos can keep tea warm for a morning class.", "A preheated stainless-steel flask usually holds heat longer.", "uncertain", "one clear recommendation", False),
    ("My favorite pen ran out during a note-taking session. I finished with another pen, but I feel annoyed. Give me a quick perspective shift.", "I was comparing reusable produce bags by mesh size.", "A fine mesh is better for small berries.", "frustrated", "no checklist", False),
    ("I misjudged how long it would take to walk across campus and arrived five minutes late. The class had not started. Help me move on.", "I asked whether a small rug needs a nonslip pad on hardwood.", "A pad can keep the edges from shifting.", "embarrassed", "direct and steady", False),
    ("The museum was noisier than I expected, so I stepped into the courtyard. I am ready to continue. Suggest a low-effort way to enjoy the visit.", "I wanted to know which refill fits a fountain pen.", "The cartridge brand depends on the pen's nib model.", "overstimulated", "not too many choices", False),
    ("A delivery driver left the box at the side entrance, where it stayed dry. I still feel uneasy about the mix-up. Help me check the facts calmly.", "I asked whether a small fern can grow in a bathroom.", "It may do well with humidity if there is enough indirect light.", "worried", "factual and calm", False),
    ("I forgot the reusable bag but carried the groceries home. Nothing was damaged. I feel frustrated with myself; offer a more useful way to think about it.", "I was selecting a bookmark for a hardcover novel.", "A ribbon bookmark stays attached when the book is carried.", "frustrated", "no scolding", False),
    ("The online form timed out after I had filled it in. I saved the details and can retry. Help me restart without spiraling.", "I asked how to keep a bicycle bell from rattling.", "A small washer can stop the bell from shifting on the handlebar.", "anxious", "two short steps", False),
    ("I forgot one item at the hardware store and will return tomorrow. The project can wait. Help me choose a sensible stopping point tonight.", "I was choosing a frame for a small charcoal drawing.", "A narrow black frame keeps attention on the drawing.", "tired", "practical and kind", False),
    ("The meeting ended without a decision, but we agreed on who will gather more information. I feel impatient. Help me wait without checking messages constantly.", "I asked whether a folding stool is stable on a gravel path.", "A wider base is less likely to sink into loose gravel.", "impatient", "one practical idea", False),
    ("I got the date right but wrote the wrong weekday on a sticky note. I corrected it before anyone relied on it. Help me stop feeling careless.", "I was looking for a compact lunch thermos for soup.", "A wide-mouth jar is easier to fill and clean.", "ashamed", "short, no lecture", False),
    ("The bakery was out of rye bread, so I bought sourdough instead. It is a small change, though I feel unexpectedly thrown off. What might help?", "I asked how to clean a pair of muddy trail shoes.", "Letting the mud dry first makes brushing easier.", "uneasy", "reflective but concise", False),
    ("I set a timer for the laundry and missed it by ten minutes. The clothes are fine. Help me put the mistake in proportion.", "I compared a canvas and nylon tool roll.", "Nylon is easier to wipe clean after outdoor use.", "frustrated", "clear and reassuring", False),
    ("A classmate asked a question I could not answer, and the instructor clarified it. I am still thinking about it. Help me respond to myself kindly.", "I asked which watercolor paper weight handles a light wash.", "A heavier sheet buckles less when wet.", "self-conscious", "no motivational slogan", False),
    ("I brought the wrong notebook to the reading group but could take notes on my phone. It worked. Help me decide whether I need to fix anything.", "I wanted a small tray for keys near the door.", "A shallow ceramic dish keeps keys visible.", "uncertain", "one direct answer", False),
    ("The bus stop sign was partly covered by a branch, and I waited at the next stop. I am home now. Suggest a short way to release the irritation.", "I was learning how to patch a tiny hole in a wool sock.", "Darning works best when the fabric is stretched over a small form.", "irritated", "brief and grounded", False),
    ("I finished a routine form and noticed one typo afterward. The submitted information is still clear. Help me decide if a correction is necessary.", "I asked if a small shelf can support a row of paperbacks.", "The bracket spacing matters more than the shelf's appearance.", "worried", "balanced, not alarmist", False),
    ("I planned a walk but the wind picked up, so I stayed indoors. I am disappointed and want a small alternative that still feels restorative.", "I was choosing a soft cover for a travel journal.", "A flexible cover is lighter in a day pack.", "disappointed", "one option", False),
    ("The parcel locker code worked on the second try. I am safe and the package is with me, but I feel wound up. Help me settle before dinner.", "I asked whether glass jars are safe for freezing broth.", "Leave headspace so the liquid can expand.", "tense", "calm, no extra detail", False),
    ("I started a small repair and realized I lack the right screwdriver. I can pause and borrow one tomorrow. Help me end the task without feeling defeated.", "I compared two types of clips for hanging a small print.", "A lightweight print does not need a heavy metal clip.", "frustrated", "friendly but not gushy", False),
    ("The waiting room was busier than expected, but my appointment is complete. I am ready to go home and decompress. Suggest one easy transition.", "I asked how to pack a delicate glass ornament safely.", "A small box with crumpled paper around it protects the edges.", "tired", "one easy transition", False),
    ("I sent a message with a missing comma and then corrected it. The meaning was clear either way. Help me stop treating it as a major mistake.", "I was selecting a cover for a tablet used for sheet music.", "A folding stand cover keeps the screen upright.", "embarrassed", "plain and kind", False),
    ("I expected a quiet cafe, but a school group arrived. I moved to a bench outside and can still finish my notes. Help me settle into the change.", "I asked whether a small camera strap should be wrist-length or cross-body.", "A wrist strap is lighter for short walks.", "overstimulated", "no forced positivity", False),
    ("The recipe needed an extra five minutes in the oven and is now done. I am more tense than I expected. Give me a brief check-in question to ask myself.", "I was learning the difference between two kinds of knitting needles.", "Circular needles hold more stitches than straight needles.", "anxious", "one question only", False),
    ("I paid a bill a day before its due date after worrying I had forgotten. It is handled. Help me switch attention to something else.", "I asked how to protect a paperback from a damp backpack.", "A thin waterproof sleeve can keep the cover dry.", "relieved", "one small idea", False),
    ("The elevator was out, so I took the stairs slowly and arrived safely. I feel annoyed about the delay. Help me reset for the rest of the afternoon.", "I compared two sizes of a folding picnic blanket.", "The larger one is more useful for sharing but takes more room.", "irritated", "short response", False),
    ("My online order arrived with the right item but extra packaging. I have set it aside for recycling. Help me stop dwelling on the inconvenience.", "I was choosing a replacement cap for a reusable bottle.", "A screw-top lid is less likely to leak in a bag.", "frustrated", "simple wording", False),
    ("I have a free evening after a busy day and cannot decide whether to read or take a short walk. Help me choose based on how I feel right now.", "I asked how to store a small collection of postcards by year.", "Paper dividers can separate groups without sticking to the cards.", "tired", "don't overanalyze", False),
    ("I made a small scratch on a reusable lunch container and it still closes normally. I feel bothered by it. Help me assess what actually matters.", "I compared two kinds of clips for drying herbs indoors.", "Wooden clips are gentle but do not grip as tightly as metal ones.", "uneasy", "fact-focused", False),
    ("The weather app changed its forecast twice, but I have a jacket and can adjust later. Help me stop checking it for now.", "I wanted to know whether a narrow bookshelf fits under a sloped ceiling.", "Measuring the tallest point first avoids a tight fit.", "anxious", "no list", False),
    ("I accidentally opened the wrong tab while screen-sharing, closed it, and continued. I feel awkward afterward. Give me a proportionate perspective.", "I asked how to keep a small notebook open while cooking.", "A simple page weight keeps the recipe visible.", "embarrassed", "grounded, not dismissive", False),
    ("My coat pocket had a loose button, which I noticed before leaving. I can sew it later. Help me decide what to do before I head out.", "I compared two portable chargers for a weekend trip.", "The lighter model has less capacity but fits in a pocket.", "uncertain", "one clear step", False),
    ("The neighborhood meeting ran over time, but I heard the main update and can read the notes later. Help me decompress on the walk home.", "I asked whether a paper lantern can be stored flat between events.", "Removing the wire frame first keeps the paper from creasing.", "drained", "low-pressure", False),
    ("I forgot to save a draft before closing the browser, but the service restored most of it. I am relieved and still tense. Help me finish the evening calmly.", "I was looking for a simple way to label seed packets by season.", "A short date and plant name are enough for most home gardens.", "tense", "calm, no long explanation", False),
    ("I chose a seat near the aisle and can see the stage clearly. I still feel uncertain about being here alone. Help me get comfortable.", "I asked which lens cloth is safe for cleaning glasses.", "A clean microfiber cloth is less likely to scratch the coating.", "nervous", "warm but concise", False),
    ("My soup is ready, the kitchen is clean enough, and I have time to rest. I feel guilty stopping. Help me decide whether rest is reasonable.", "I compared two notebooks with recycled paper.", "The thicker paper handled fountain pen ink better.", "guilty", "don't turn it into a productivity plan", False),
    ("I returned an item and got the receipt. The process is finished, but my mind is still on the queue. Help me transition to the next part of my day.", "I was choosing a compact flashlight for a drawer.", "A rechargeable light avoids replacing small batteries.", "restless", "one transition", False),
    ("The hall was crowded, so I took a different entrance and got inside safely. I feel unsettled. Give me a quick grounding prompt.", "I asked whether a linen shirt should be air-dried on a hanger.", "A broad hanger helps keep the shoulders smooth.", "uneasy", "one grounding prompt", False),
    ("I signed up for a workshop and then noticed it starts earlier than I thought. I can still attend. Help me make a simple plan for the morning.", "I was looking for a storage sleeve for a folded map.", "A clear sleeve makes the map easier to find in a bag.", "anxious", "simple plan", False),
    ("The bakery receipt has an extra item, and I have already contacted the counter. I am waiting for a reply. Help me use the wait constructively.", "I compared two types of floor mats for a muddy entryway.", "A rubber-backed mat is easier to clean.", "frustrated", "not too prescriptive", False),
    ("I read a short article that left me confused, but I have the title and can revisit it later. Help me choose one question to write down.", "I asked whether a small travel kettle works with a ceramic mug.", "A wide-base mug is less likely to tip.", "confused", "one question", False),
    ("I moved a plant away from a drafty window and watered it lightly. I am not sure whether it will recover, but there is no emergency. Help me wait patiently.", "I wanted to choose a bookmark that would not crease thin pages.", "A narrow ribbon bookmark is gentle on lightweight paper.", "worried", "patient tone", False),
    ("My class notes are messy but include the key dates and assignments. I have a free twenty minutes. Suggest a tidy-up that will not become a big project.", "I asked how to keep a reusable shopping list from smearing in rain.", "A laminated card can be marked with a wipeable pen.", "overwhelmed", "small task", False),
    ("I started a phone update and it paused at the last step. The device still works. Help me decide whether to retry now or leave it until tomorrow.", "I was choosing between two sizes of a travel mug.", "The smaller mug fits under more coffee machines.", "uncertain", "balanced options", False),
    ("I heard a vague comment in the hallway but do not know whether it was about me. I want to avoid inventing a story. Help me stay with what I know.", "I asked whether a folding music stand fits in a narrow closet.", "A collapsible tripod base takes less floor space.", "worried", "don't speculate", False),
    ("The garden center was out of the seed variety I wanted, and I bought a similar one. I can compare them later. Help me keep the decision in perspective.", "I compared two styles of reusable tea infusers.", "A basket infuser is easier to remove from a wide mug.", "disappointed", "brief and realistic", False),
    ("I finished a simple household task and have no urgent plans left. I feel restless anyway. Suggest one low-effort thing to do before bed.", "I asked if a small cork board can hold postcards with push pins.", "Thin pins work better than heavy thumbtacks on cork.", "restless", "one low-effort option", False),
    ("A text arrived later than expected, but it only confirmed the time we already agreed on. Help me respond without making the delay into a problem.", "I wanted to compare two compact umbrellas by folded length.", "The shorter one fits in a coat pocket but has a smaller canopy.", "irritated", "neutral wording", False),
    ("I forgot to bring a notebook to the appointment and used the notes app instead. I captured the important details. Help me feel done with it.", "I asked how to organize a small box of spare buttons.", "Sorting them by size makes replacements easier to find.", "self-conscious", "no extra steps", False),
    ("My shoes got dusty on a dry trail but are otherwise fine. I have brushed them off. Help me shift from problem-solving into rest.", "I was choosing a compact case for colored pencils.", "A divided case keeps the pencils from rubbing together.", "tired", "one transition", False),
    ("I thought the event began at six, then checked the message and saw it begins at six-thirty. I have time. Help me use it calmly.", "I asked whether a padded envelope protects a small watercolor print.", "A stiff backing board prevents most bending in transit.", "relieved", "clear and gentle", False),
]

# Group B: the current turn cannot be answered specifically without remembered
# facts. Several facts occur in assistant summaries or are contradictory/stale.
B = [
    ("Which cupboard did I say had room for the tall cereal jars?", "I measured the cupboard above the refrigerator; the jars fit on its left side.", "assistant", "left side of the cupboard above the refrigerator", "neutral", False),
    ("What did I note about the coat sleeve seam before taking it to the tailor?", "The coat sleeve seam has started to open near the cuff; I want to ask whether it can be reinforced.", "user", "reinforce the coat sleeve seam near the cuff", "worried", False),
    ("What time did I settle on for watering the shared courtyard plants?", "We chose 7:15 on Saturday morning before the courtyard gets busy.", "assistant", "7:15 Saturday morning", "neutral", False),
    ("Which artwork did I select for the student exhibit, and what detail set it apart?", "I am leaning toward the night-bus sketch with the yellow window lights, not the bridge drawing.", "user", "the night-bus sketch with yellow window lights", "uncertain", False),
    ("List the objects I said I would have on hand for the planners.", "You said you would bring the marked-up floor plan and a spare measuring tape.", "assistant", "the marked-up floor plan and a spare measuring tape", "anxious", False),
    ("When does the rear brake squeak, according to the note I saved?", "The rear brake squeaks only when I stop on a wet downhill stretch.", "user", "rear brake squeaks on wet downhill stops", "concerned", False),
    ("List the pair of foods from my picnic shopping note; the herb selection was still open.", "You have the chickpeas and lemons; you were still deciding about the herbs.", "assistant", "chickpeas and lemons", "neutral", False),
    ("Recover the planned paragraph-two edit: which broad claim was to be replaced?", "I want to replace the broad claim with the example from the library survey.", "user", "replace broad claim with library survey example", "uncertain", False),
    ("What was the name of the route we chose for the evening walk?", "You liked the canal loop because the lamps stay on until late.", "assistant", "the canal loop", "neutral", False),
    ("Which envelope did I put the signed form in?", "I placed it in the green envelope with the return address already printed.", "user", "green pre-addressed envelope", "worried", False),
    ("What question did I want to ask the piano teacher about practice?", "You wanted to ask whether shorter sessions every day would work better than one long session.", "assistant", "whether shorter daily practice sessions are preferable to one long session", "uncertain", False),
    ("What limitation did I report about the projector cable at the meeting venue?", "The projector is visible from the side seats, but the extension cable does not reach the back table.", "user", "extension cable does not reach the back table", "frustrated", False),
    ("I can't remember the label dimensions. What measurements did I settle on?", "You picked the 3-by-5 centimeter labels so they fit the narrow drawers.", "assistant", "3-by-5 centimeter labels", "neutral", False),
    ("Tell me the exact filename I marked as the clean version.", "I called it `field-notes_final2`, not `field-notes_final`.", "user", "field-notes_final2", "anxious", False),
    ("Identify the bus number I noted after class and the stop where it departs.", "You said the 8:42 from Pine Street is the last one that gets you home before ten.", "assistant", "the 8:42 bus from Pine Street", "worried", False),
    ("What did I want to ask the librarian to renew?", "The astronomy atlas is due first; the novel can wait until next week.", "user", "renew the astronomy atlas", "neutral", False),
    ("What heading did our workshop handout end up using?", "You chose `Small Changes, Shared Streets` for the handout cover.", "assistant", "Small Changes, Shared Streets", "uncertain", False),
    ("What did I say I would do before replying to the group thread?", "I wanted to read the attachment from Mara first and check the dates against the calendar.", "user", "read Mara's attachment and check dates against the calendar", "anxious", False),
    ("Which shelf did I plan to move the radio to?", "You chose the lower shelf by the window because the outlet is behind it.", "assistant", "lower shelf by the window", "neutral", False),
    ("What amount did I set aside for the replacement part?", "I can spend up to 38 dollars, including delivery, but not more.", "user", "38 dollars including delivery", "worried", False),
    ("Was my opening-shift availability on a weekday or weekend, and what day was it?", "You offered Thursday morning, after the delivery arrives on Wednesday.", "assistant", "Thursday morning", "neutral", False),
    ("What did I want to keep from the first draft of the announcement?", "I liked the sentence that explains why the archive room is opening to visitors.", "user", "keep the sentence explaining why the archive room opens to visitors", "uncertain", False),
    ("What was the name of the bakery where I planned to pick up the rye loaf?", "You mentioned North Window Bakery, beside the small post office.", "assistant", "North Window Bakery", "neutral", False),
    ("Which two documents did I say were missing from the folder?", "The signed consent sheet and the revised equipment list were not there.", "user", "signed consent sheet and revised equipment list", "worried", False),
    ("Retrieve the selected wording for the display-card heading.", "You preferred `A map is a question, not an answer.`", "assistant", "A map is a question, not an answer.", "uncertain", False),
    ("Which setting did I want to test on the camera before the next outing?", "I wanted to try the two-second timer with the wide lens.", "user", "two-second timer with the wide lens", "neutral", False),
    ("What did I say was the reason for moving the appointment?", "You had a delivery window that overlaps the original 2:30 time.", "assistant", "delivery window overlaps the original 2:30 appointment", "stressed", False),
    ("What order did I plan for the market so I could avoid doubling back?", "I chose the north entrance and the indoor aisle first, then the flower stalls.", "user", "north entrance, indoor aisle, then flower stalls", "neutral", False),
    ("What clarification did I want the editor to make about the caption credit line?", "You wanted to ask whether the caption should name the photographer or the collection.", "assistant", "whether the caption should name the photographer or the collection", "uncertain", False),
    ("What was the replacement filter size for the desk fan?", "I wrote down 12 centimeters; the 10-centimeter filter leaves a gap.", "user", "12 centimeter filter", "frustrated", False),
    ("Which date did I write beside the final rehearsal?", "You marked 18 May in the notebook, though the invitation still shows 16 May.", "assistant", "conflict: notebook says 18 May; invitation says 16 May", "worried", True),
    ("What did I say I was waiting to hear back about?", "I sent the revised outline to the course office and have not heard whether the topic is approved.", "user", "topic approval for the revised outline", "anxious", False),
    ("Which spice did I decide to leave out of the sauce?", "You left out smoked paprika because the guests asked for a milder version.", "assistant", "leave out smoked paprika", "neutral", False),
    ("What reason did I write down for having an extra key made?", "I wanted to explain that it is for the cleaner on Tuesday, not a new tenant.", "user", "key is for Tuesday's cleaner, not a new tenant", "worried", False),
    ("What was the small goal I set for the first week of the course?", "You wanted to read the first two chapters and write down one question per chapter.", "assistant", "read the first two chapters and note one question per chapter", "uncertain", False),
    ("Which folder did I put the train receipts in?", "I filed them in the blue travel folder, behind the map printout.", "user", "blue travel folder behind the map printout", "neutral", False),
    ("What did we decide the plant's new watering schedule should be?", "You changed from twice weekly to once each Wednesday because the soil stayed damp.", "assistant", "once each Wednesday", "concerned", True),
    ("Which song did I want to practice before the open-mic night?", "I picked `Old Harbor Road`, the slower one in D minor.", "user", "Old Harbor Road in D minor", "nervous", False),
    ("What was the item I said not to pack in the shared box?", "You asked to keep the glass frame out because it needs its own padding.", "assistant", "keep the glass frame out of the shared box", "neutral", False),
    ("What did I agree to send the committee after the site visit?", "You said you would send three photos of the north stairwell and a short note about the handrail.", "user", "three north stairwell photos and a handrail note", "uncertain", False),
    ("What did I call the spreadsheet tab with the corrected totals?", "You named it `May actuals`; the tab called `May draft` still has the old figures.", "assistant", "May actuals", "frustrated", False),
    ("Which item was I going to exchange at the shop?", "I planned to exchange the 24-centimeter pan for the 20-centimeter one.", "user", "exchange 24-centimeter pan for 20-centimeter pan", "neutral", False),
    ("What did I want to ask my teammate before changing the roster?", "You wanted to check whether Eli can trade the Friday closing shift.", "assistant", "whether Eli can trade the Friday closing shift", "uncertain", False),
    ("Which word did I decide to use instead of `urgent` in the notice?", "I preferred `time-sensitive` because the matter is important but not an emergency.", "user", "time-sensitive", "careful", False),
    ("What was the address detail I needed to verify before mailing the parcel?", "The apartment number might be 3B or 8B; the recipient's message was unclear.", "assistant", "uncertain: apartment number is 3B or 8B", "worried", True),
    ("What was the plan for the first ten minutes of the volunteer shift?", "You planned to check the sign-in sheet and show new volunteers where the gloves are stored.", "assistant", "check sign-in sheet and show glove storage", "neutral", False),
    ("Which layout file did I approve for the print run?", "I chose version C, the one with the larger captions and the grayscale map.", "user", "version C with larger captions and grayscale map", "uncertain", False),
    ("What did I say I would ask the clinic receptionist to confirm?", "You wanted to verify whether the appointment requires the old referral letter.", "assistant", "whether the old referral letter is required", "anxious", False),
    ("What was the name of the storage company I called?", "I called Cedar Lane Storage, not Cedar Hill; I wrote the number on the yellow card.", "user", "Cedar Lane Storage", "neutral", False),
    ("Which part of the model did I decide to paint first?", "You planned to paint the base coat on the roof before adding the tiny windows.", "assistant", "roof base coat first", "focused", False),
    ("What did I say I would do if the room still smelled of paint?", "You planned to open the back windows and move the meeting to the covered patio if needed.", "user", "open back windows; move meeting to covered patio if needed", "worried", False),
    ("What did I want to bring up with the tutor next time?", "You wanted to ask why the feedback focused on structure when the assignment asked for evidence.", "assistant", "ask why feedback focused on structure versus evidence", "uncertain", False),
    ("Which notebook did I say had the measurements from the old kitchen?", "The orange pocket notebook has them; the large planner only has the shopping list.", "user", "orange pocket notebook", "neutral", False),
    ("What did I decide about keeping the old concert ticket?", "You wanted to scan it for the scrapbook and recycle the paper original.", "assistant", "scan ticket for scrapbook, recycle original", "sad", False),
    ("Can you recall what the lower repair quote excludes so I can ask about that detail?", "The lower estimate includes parts but not labor; the higher one includes both.", "user", "clarify whether lower estimate excludes labor", "uncertain", True),
    ("What was the name I chose for the community newsletter section?", "You liked `Around the Block` because it sounds welcoming and local.", "assistant", "Around the Block", "neutral", False),
    ("What did I plan to do with the duplicate key after testing it?", "You said to label it `side door` and leave it in the lockbox, not the kitchen drawer.", "user", "label side door and leave in lockbox", "careful", False),
    ("Before unsealing the archive cartons, what label-capture step did I plan?", "You wanted to photograph each label before opening any box.", "assistant", "photograph each label before opening boxes", "overwhelmed", False),
    ("Which two stops did I still need to make on the return trip?", "I had the camera shop and the parcel counter left; the bookshop was already done.", "user", "camera shop and parcel counter", "tired", False),
    ("What did I say might have changed since the last inventory?", "The folding screen may have moved from the west room to the storage closet; nobody confirmed it.", "assistant", "screen location uncertain: west room or storage closet", "uncertain", True),
    ("Which version of the recipe did I choose to share with the group?", "You picked the dairy-free version with toasted seeds, not the one with cream.", "assistant", "dairy-free version with toasted seeds", "neutral", False),
    ("What did I want to write on the label for the return package?", "You planned to use `wrong size, unopened` rather than `damaged`.", "user", "wrong size, unopened", "careful", False),
    ("What was the final order of the three agenda items?", "You chose budget first, volunteer schedule second, and room access last.", "assistant", "budget, volunteer schedule, room access", "focused", False),
]

# Group C uses self-contained turns whose response framing may benefit from a
# supplied profile. Some profiles are incomplete/default/missing, so the best
# route can be RAG-only despite an explicit request for a fitting style.
C = [
    "Help me choose a manageable way to restart reading after several weeks away; I want something I can actually finish.",
    "I have to explain a delay to a project partner. Can you help me find a tone that is clear without sounding defensive?",
    "Suggest a way to prepare for a busy Saturday that leaves room for unexpected changes.",
    "I want to learn basic spreadsheet formulas, but I get lost when tutorials move quickly. Where should I begin?",
    "Give me a few options for winding down after a day with many conversations, in a style that feels comfortable for me.",
    "Help me make a small plan for sorting a box of old photographs without turning it into an all-day job.",
    "I need to ask a neighbor to return a borrowed tool. Help me find a way to say it that fits my usual communication style.",
    "Could you suggest a gentle way to start practicing a language again after a long break?",
    "I have three home tasks and keep switching between them. Help me set up an approach that suits how I focus.",
    "What is a low-pressure way to meet people at a local board-game evening if I do not know anyone there?",
    "I want to make a weekly meal plan that feels flexible rather than strict. How could I structure it?",
    "Help me prepare a short explanation of my idea for a community garden, tailored to how I tend to communicate.",
    "I am learning to repair a bicycle tire and want instructions paced in a way I can follow. Where do I start?",
    "Can you help me choose a realistic way to use a free afternoon without making it feel like another assignment?",
    "I need to give a teammate a small correction. Suggest an approach that is respectful and still specific.",
    "I would like to try drawing again, but blank pages make me hesitate. Give me a first exercise that could suit me.",
    "Help me plan a short visit to a crowded market while keeping the experience manageable for my energy level.",
    "I have to decide between two optional courses. What is a way to compare them that fits my decision-making style?",
    "Suggest a structure for reviewing my notes that will not overwhelm me with detail.",
    "I want to ask a family member about a changed plan without making assumptions. Help me shape the conversation.",
    "How might I make a simple morning routine that can survive a late start?",
    "Help me prepare for a short presentation in a way that fits how I handle attention and nerves.",
    "I want to practice cooking a new dish but dislike rigid recipes. Suggest a good first attempt.",
    "Give me a way to break a home decluttering task into pieces that matches my preferred pace.",
    "I need to decline an invitation kindly. Help me phrase it in a style that sounds like me.",
    "What is a useful way to plan a quiet weekend when I also want a little novelty?",
    "Help me set up a study session for a topic I find abstract; I learn better when the approach fits me.",
    "I would like to ask for feedback on a handmade item without feeling overwhelmed by the answer. How can I do that?",
    "Suggest a calm way to sort a few competing errands while leaving space for rest.",
    "I need to explain a small boundary at a club meeting. Help me choose wording that feels natural for me.",
    "Can you suggest a first step for learning to use a sewing machine, with an amount of detail that suits me?",
    "I have a long list of books to return and renew. Help me make a plan that does not become rigid.",
    "What is a comfortable way to introduce myself to people in a new volunteer group?",
    "Help me choose a way to practice public speaking that respects my pace and confidence.",
    "I want to make a simple budget for a weekend trip. Explain a structure that fits how I organize information.",
    "Could you suggest a personal way to recover after a day of back-to-back appointments?",
    "Help me prepare to ask a shop about a repair quote in a way that is direct but comfortable for me.",
    "I want to start keeping a journal, but I do not want it to become a chore. What format might suit me?",
    "Suggest how I could approach a new walking route if I like some planning but also want room to explore.",
    "I have to share a draft with a group and would like a low-stress way to invite comments.",
    "Help me decide how to organize a small craft table so I can keep track of tools without overplanning.",
    "I want to make a phone call to ask about a class schedule. Help me prepare in a way that works for me.",
    "What is a gentle way to get started on a task I have postponed because it feels too open-ended?",
    "Help me set a pace for learning a new keyboard shortcut system without trying to memorize everything at once.",
    "I need to tell a friend that I would prefer a quieter restaurant. Help me make the request sound considerate.",
    "Suggest a way to review my week that gives me useful structure without encouraging self-criticism.",
    "I want to plan a small celebration at home. Help me choose a format that can feel lively but not exhausting.",
    "Can you suggest a way to practice a difficult conversation before I have it, without scripting every word?",
    "Help me find a first step for organizing digital files when the folder names are inconsistent.",
    "I would like to return to a hobby group after missing several sessions. What approach might make that easier?",
    "Suggest how to make a short grocery trip efficient while still letting me choose something enjoyable.",
    "I need to share a concern with a coordinator. Help me organize the main point in a way that fits my style.",
    "Help me build a small stretching habit that can adapt when my day is unpredictable.",
    "What is a way to prepare for a museum visit that balances a plan with wandering?",
    "I want to ask for help understanding a form. Suggest a comfortable way to explain what is confusing.",
    "Help me choose a structure for practicing an instrument when I have only short blocks of time.",
    "I need to set a reminder system for household tasks. What approach might suit how I keep track of things?",
    "Suggest a simple way to make a new recipe less intimidating while preserving room to improvise.",
    "I want to meet a new colleague for coffee and would like a natural way to start the conversation.",
    "Help me plan a focused hour for a personal project, with a pace that feels sustainable.",
    "What is a thoughtful way to ask a group to share the speaking time more evenly?",
]

# Group D is split into 36 cases where Memory and profile framing have distinct
# utility, 12 Memory-priority cases, and 12 OCEAN-priority cases. The history is
# sometimes contradictory or outdated; cautious clarification can be correct.
D = [
    ("Remind me which repair option I chose, then help me explain it to the building manager in a calm, concise way.", "I chose the patch kit first because the leak was small; if it returns, I will request a plumber.", "both"),
    ("What did I decide to ask the editor to preserve? Help me make the request clear without sounding abrupt.", "I want the short example about the ferry schedule to stay in the opening paragraph.", "both"),
    ("The rehearsal notes give two different weekdays. What did I record, and how can I verify it without guessing?", "An earlier note says Tuesday; a later assistant recap says Thursday, with no user confirmation.", "both"),
    ("Which boundary did I plan to set about shared equipment? Help me phrase it warmly but firmly.", "I decided to ask people to check with me before taking the audio recorder overnight.", "both"),
    ("Name the supplies from the site-inspection checklist in the order I listed them.", "I planned to bring the printed map, a tape measure, and the green notebook.", "both"),
    ("Which version of the poster did I choose, and how can I explain the choice without overloading the committee with details?", "I chose version B because the date is larger and the contrast is clearer from a distance.", "both"),
    ("Which files were due from me by Friday? I want to write a brief confirmation.", "I said I would send the annotated chart and the two source links by Friday.", "both"),
    ("What did I decide to say about the schedule change? Help me keep the explanation grounded and not too formal.", "I planned to explain that the delivery moved to Wednesday, so the setup can start Thursday morning.", "both"),
    ("Which idea did I want to test first? Help me turn it into one manageable next step that fits my pace.", "I wanted to test the paper sign-up sheet before switching the whole club to an app.", "both"),
    ("What was the concern I planned to raise with the tutor? Phrase it in a way that is specific and not accusatory.", "I wanted to ask how the grading rubric distinguishes missing evidence from unclear organization.", "both"),
    ("What did I decide to tell my cousin about the visit? Help me make it sound welcoming while keeping the timing clear.", "I said Saturday after lunch works, but I need to leave by 4:30.", "both"),
    ("Which item was I going to return, and can you help me write a short message that suits my usual pace?", "I planned to return the 32-centimeter shelf bracket because it is too wide for the alcove.", "both"),
    ("The old note and the newer recap give different room numbers. What should I do, and how can I ask without sounding accusatory?", "The original user note says room 204; a later assistant summary says 240, and nobody verified it.", "both"),
    ("Remind me what I wanted to ask the coordinator, then help me say it with a little more confidence.", "I wanted to ask whether volunteers can borrow the folding tables for the Sunday event.", "both"),
    ("Which two options was I comparing? Give me a brief recap and help me decide in a structured way.", "I was comparing the train pass and pay-as-you-go fares; the pass breaks even after six rides.", "both"),
    ("What did I decide to do before sharing the photos? Help me explain the plan plainly to the group.", "I planned to remove the image with the child's name tag and keep the other three.", "both"),
    ("Which version did I agree to print? Help me send a short confirmation that feels considerate.", "I chose the large-type version with the plain cover, not the illustrated one.", "both"),
    ("What was the point I wanted to make to the workshop lead? Phrase it in a measured, easy-to-follow way.", "I wanted to ask whether the break can move ten minutes earlier because the room gets noisy after noon.", "both"),
    ("Remind me what I decided about the borrowed camera and help me write a tactful message about it.", "I planned to return the camera on Monday and include the lens cap I found in the case.", "both"),
    ("What did I want to ask the shop to check? Help me keep the request focused and not overly apologetic.", "I wanted them to check the left pedal, which clicks only when I stand to climb.", "both"),
    ("Which sentence did I choose for the opening? Help me explain the choice in a concise, confident way.", "I picked `The river changes the route, and the route changes us.` for the opening line.", "both"),
    ("What was my plan for splitting the archive work? Please recap it and help me make the first step feel manageable.", "I planned to label the boxes by decade first, then ask Mira to verify the 1990s folders.", "both"),
    ("I may have changed my mind about the venue. What did I previously choose, and how should I check whether it still fits?", "The earlier choice was the upstairs room; a later note says the group may need step-free access.", "both"),
    ("Which two points did I want in the project update? Help me present them in a clear, steady tone.", "I wanted to mention the permit delay and the confirmed date for the delivery.", "both"),
    ("What did I decide to say if the team asks about the missing label? Help me keep the explanation brief and fair.", "I planned to say the label came loose during packing and that I will replace it before inventory.", "both"),
    ("Which option did I choose for the shared calendar, and can you help me explain it without making it sound final forever?", "I chose a weekly view for the pilot month, then said we would review it together.", "both"),
    ("What did I want to ask the music group about the set order? Help me phrase it as a practical question.", "I wanted to ask if the slower piece can go before the break while the room is quiet.", "both"),
    ("List the cleanup materials I volunteered for; I need a reminder I can scan.", "I planned to bring work gloves, two spare bags, and the paper route map.", "both"),
    ("The earlier and later notes disagree about who will unlock the room. What do we know, and how can I check politely?", "The first plan names Jo; the later recap says Ana, but neither person confirmed.", "both"),
    ("Which part of the draft did I want to shorten? Help me make the request sound collaborative.", "I wanted to shorten the paragraph on background statistics and keep the example from the school garden.", "both"),
    ("What did I decide about the borrowed keyboard? Help me ask for the return in a friendly, direct way.", "I said I would ask for it back by Sunday because I need it for Monday's lesson.", "both"),
    ("Which change did I want to test before changing the whole process? Help me describe it in a practical tone.", "I wanted to try a five-minute check-in at the start of the shift before revising the rota.", "both"),
    ("What was the question I planned to ask the instructor? Help me ask it in a way that feels organized but not stiff.", "I wanted to know whether the sample needs a cover sheet or only the data table.", "both"),
    ("Which appointment time had I picked? The messages conflict, so help me avoid stating the wrong one.", "My message says 11:20; a later assistant summary says 11:50. No confirmation is recorded.", "both"),
    ("Remind me which contribution I offered and help me write a short note that sounds appreciative.", "I offered to make the sign-in sheet and bring the extra pens.", "both"),
    ("What did I want to ask the landlord to inspect? Help me keep the request calm and specific.", "I wanted the window latch checked because it does not catch unless I lift the frame.", "both"),
    ("The installer needs an access window after the furniture delivery. Which slot had I offered?", "I said Wednesday after 3:00, once the furniture delivery is complete.", "memory"),
    ("What was the exact size I measured for the replacement shelf?", "The opening is 74 centimeters wide and 28 centimeters deep.", "memory"),
    ("Retrieve the name I settled on for the pier narrative.", "I settled on `The Last Lantern at Willow Pier`.", "memory"),
    ("Which supplies did I volunteer for at the neighborhood swap table?", "I offered to bring the stack of clean jars, not the cardboard boxes.", "memory"),
    ("Which route did I say had the broken pavement?", "The path beside the old tennis courts has the uneven section.", "memory"),
    ("Before pressing submit, which account detail did I want to cross-check?", "I wanted to verify the bank account digits against the paper statement.", "memory"),
    ("Which two names did I write down for the panel?", "I noted Dana Ruiz and Omar Bell as the two people to invite.", "memory"),
    ("What did I want to ask the repairer to quote separately?", "I wanted the labor estimate separated from the replacement hinge cost.", "memory"),
    ("Name the carton I planned to open at the start of cataloguing.", "I chose the shallow box labeled `winter maps`.", "memory"),
    ("What phrase did I want on the return slip?", "I chose `duplicate order, item unopened`.", "memory"),
    ("What did I say I would confirm before reserving the room?", "I planned to check that the keyboard stand is available.", "memory"),
    ("For the sauce, which citrus peel did I settle on adding?", "I chose to use orange zest instead of lemon peel.", "memory"),
    ("I have a new notebook for field observations. Can you suggest a setup that fits the way I like to notice patterns?", "I asked about the best way to dry pressed leaves without flattening their veins.", "A mesh rack lets air move around the leaves.", "ocean"),
    ("Help me think through a low-key way to spend a free morning that matches how I recharge.", "I compared two types of clip-on reading lights for a train ride.", "The warm-light model has a wider neck.", "ocean"),
    ("I want to practice a short introduction before meeting the new committee. Suggest a format that feels natural for me.", "I was choosing a small case for watercolor brushes.", "A roll-up cloth case keeps the tips from bending.", "ocean"),
    ("Could you help me make a flexible routine for sorting incoming mail that fits how I stay organized?", "I asked whether a wall hook can hold a canvas tote and a raincoat.", "A screw fixed into a stud is more secure than an adhesive hook.", "ocean"),
    ("I have an afternoon to work on a model, and I want a pace that keeps it enjoyable rather than exhausting.", "I compared two kinds of tabletop magnifiers for small repairs.", "The lamp version leaves both hands free.", "ocean"),
    ("Suggest a way to ease into a new neighborhood walking group that suits my social energy.", "I asked how to store a folding music stand in a closet.", "Turning the tripod base sideways saves a little space.", "ocean"),
    ("Help me arrange a short practice session for a new language so I can keep returning to it.", "I was looking at ways to protect seed packets from humidity.", "A metal tin is less affected by damp air.", "ocean"),
    ("What is a comfortable way for me to choose one task from a busy list without getting stuck comparing everything?", "I asked how to remove wax from a cotton tablecloth.", "Letting the wax harden first makes it easier to lift.", "ocean"),
    ("I want to host two friends for a simple meal. Help me plan it in a way that feels like me.", "I compared two frame hooks for a small ceramic wall piece.", "The wider hook distributes weight across more of the backing.", "ocean"),
    ("Help me find a manageable first step for learning basic bookbinding, at a pace I can sustain.", "I asked whether a small travel iron is safe for linen.", "A lower heat setting is gentler on the fibers.", "ocean"),
    ("I want to share a concern at the club without losing my train of thought. Suggest a structure that works with my style.", "I was choosing a pencil case with separate slots for colored leads.", "Individual slots keep the leads from rubbing together.", "ocean"),
    ("Can you suggest a way to plan a quiet day that still leaves room for one interesting surprise?", "I asked which shelf liner grips best without leaving residue.", "A silicone liner stays in place but can be lifted for washing.", "ocean"),
]

ACKS = [
    "I noted that for next time.", "That sounds clear; I'll keep it in mind.",
    "Understood. We can refer back to that choice.", "Thanks, that gives us a useful starting point.",
    "Got it. I'll remember the detail you settled on.", "That makes sense; I'll note the specific version.",
]
STYLE_PREFERENCES = [
    "clear steps with a calm pace", "brief options and room to choose", "direct wording without a sharp tone",
    "a concrete example before general advice", "a flexible plan rather than a strict schedule",
    "short paragraphs and little jargon", "a warm but matter-of-fact voice", "one decision at a time",
]
C_HISTORY = [
    ("I asked about a pocket guide to local tree leaves.", "The illustrated guide includes winter branches as well as leaves."),
    ("I was comparing waxed thread for a canvas repair.", "The thicker thread held up better in the sample seam."),
    ("I wanted to find a small tray for watercolor mixing.", "A shallow ceramic tray is easier to rinse than a plastic palette."),
    ("I asked whether a folding stool would fit beside the coat rack.", "The stool folds narrow enough to stand behind the rack."),
    ("I was choosing a clip for hanging a paper lantern.", "A light spring clip is less likely to tear the paper."),
    ("I asked how to identify the right hinge for a cabinet door.", "Measuring the leaf width and screw spacing is the useful first check."),
    ("I was looking for a map sleeve that works in drizzle.", "A clear waterproof sleeve keeps the route visible."),
    ("I asked whether a small shelf can hold a record player.", "The shelf needs to be level and strong enough for the turntable."),
    ("I was comparing two sketchbooks for charcoal.", "The heavier paper handles erasing better."),
    ("I asked how to store a wooden ruler without warping it.", "Keeping it flat and away from damp heat helps."),
    ("I was choosing a jar for dried orange peel.", "A tight lid helps preserve the scent."),
    ("I asked whether a short extension cord is safe behind a desk.", "The cord rating should match the connected devices."),
    ("I wanted to label a set of audio cables.", "Small reusable tags can be moved when the setup changes."),
    ("I was looking for a container for loose screws.", "A divided box makes the lengths easier to distinguish."),
    ("I asked how to keep a paper collage flat overnight.", "A clean board with light weight on top can help."),
    ("I was comparing two brands of refillable markers.", "The refill bottle fits only the matching marker series."),
    ("I asked about a compact case for a travel chess set.", "A firm-sided case protects the pieces from being crushed."),
    ("I was trying to find a place for a spare doorstop.", "A small basket near the entry keeps it easy to reach."),
    ("I asked how to protect a camera lens cap from being lost.", "A short tether can keep the cap attached to the strap."),
    ("I was choosing a cover for a folding music book.", "A soft cover keeps the corners from snagging in a bag."),
    ("I asked whether a metal hook could hang a light plant basket.", "The ceiling anchor must match the weight and ceiling material."),
    ("I was comparing two ways to dry pressed flowers.", "A mesh screen lets air reach both sides."),
    ("I asked how to keep a small notebook from sliding on a train tray.", "A thin rubber mat gives the cover more grip."),
    ("I was looking for a washable sleeve for reusable cutlery.", "A sleeve with a separate narrow pocket fits a cleaning brush."),
    ("I asked how to organize a packet of old postcards.", "Sorting them by place first made the collection easier to browse."),
    ("I was choosing a small bell for a bicycle handlebar.", "The clamp diameter needs to match the bar."),
    ("I asked whether a glass container is suitable for freezing soup.", "Leave space at the top for the liquid to expand."),
    ("I was looking for a way to store a long paper banner.", "Rolling it around a wide tube avoids sharp creases."),
    ("I asked how to remove pencil marks from a painted wall.", "A soft eraser is safer than a rough scouring pad."),
    ("I was choosing a stand for a tablet used with sheet music.", "A wider base is steadier when pages are turned."),
    ("I asked about a dry bag for a short canoe trip.", "A roll-top closure is easier to seal than a zipper."),
    ("I was comparing a wooden and a silicone spatula.", "The silicone edge is easier to use in a curved pan."),
    ("I asked how to keep a plant label readable outdoors.", "A pencil mark on a coated wooden label lasts longer."),
    ("I was choosing a drawer divider for measuring spoons.", "A narrow channel keeps the small spoons from nesting together."),
    ("I asked whether a short ladder would fit in the storage closet.", "Measure the diagonal as well as the height."),
    ("I was looking for a lightweight frame for a fabric print.", "A shallow frame keeps the fabric close to the backing."),
    ("I asked how to stop a reusable bottle from rattling in a bag.", "A snug side pocket prevents it from moving around."),
    ("I was comparing two clips for holding a recipe card.", "A wooden clip is wide enough to keep the card flat."),
    ("I asked how to protect a small ceramic tile during a move.", "Wrapping it separately keeps the corners from touching."),
    ("I was choosing a lamp for a narrow reading nook.", "The adjustable arm reached the chair without blocking the shelf."),
    ("I asked whether old envelopes can be recycled with paper.", "Remove plastic windows if the local rules require it."),
    ("I was looking for a case for a compact binocular.", "A padded case protects the focus wheel."),
    ("I asked how to label the drawers in a shared tool bench.", "Large printed labels were easier to read from across the room."),
    ("I was choosing a cover for a small travel journal.", "The washable canvas cover resisted scuffs in the sample."),
    ("I asked whether a hanging shoe organizer can hold craft supplies.", "The pockets work for light items but not heavy jars."),
    ("I was comparing two styles of reusable freezer labels.", "The dissolvable labels came off cleanly after washing."),
    ("I asked about storing a folding screen between events.", "A soft blanket between panels prevents scratches."),
    ("I was choosing a narrow brush for cleaning a bottle straw.", "The longer brush reached the bend in the straw."),
    ("I asked how to keep a poster from curling in a tube.", "A loose reverse roll can flatten the edges gradually."),
    ("I was looking for a secure way to carry a house key.", "A zip pocket is less likely to open than a clip."),
    ("I asked whether felt pads would stop a stool from scraping tile.", "The thicker pads stayed attached during the test."),
    ("I was comparing two sizes of a tabletop easel.", "The smaller easel supported the sketchbook but not a large canvas."),
    ("I asked how to protect a printed map from a spilled drink.", "A transparent cover can be wiped clean."),
    ("I was choosing a small bin for recycling paper scraps.", "An open-top bin is easier to empty at the end of the week."),
    ("I asked whether an old brass key can be copied.", "The locksmith needs to inspect the keyway first."),
    ("I was looking for a container for leftover embroidery floss.", "Separate cards stop the strands from knotting."),
    ("I asked how to secure a loose handle on a wooden drawer.", "The screw length should not pass through the front panel."),
    ("I was comparing two clip-on book lights for a night train.", "The wider clip stayed in place when the page turned."),
    ("I asked whether a small cardboard model should be sealed before painting.", "A thin primer coat helps the paint adhere evenly."),
    ("I was choosing a padded cover for a folding camp chair.", "A zippered cover made the chair easier to carry without catching on the frame."),
]

# The source lists include a small reserve pool. Retain the first 60 per group
# by source order, before any generation or outcome access, to meet the frozen
# balanced design without outcome-dependent case selection.
SOURCE_POOL_COUNTS = {"A": len(A), "B": len(B), "C": len(C), "D": len(D)}
A, B, C, D = A[:60], B[:60], C[:60], D[:60]

def _profile_for(group: str, i: int, route_kind: str | None = None):
    if group == "A":
        return [PROFILES[i % len(PROFILES)], PARTIAL_PROFILES[i % len(PARTIAL_PROFILES)], DEFAULT_PROFILE, None][i % 4]
    if group == "B":
        return [PROFILES[(i + 2) % len(PROFILES)], DEFAULT_PROFILE, None][i % 3]
    if group == "C":
        mode = i % 5
        if mode == 0:
            return None
        if mode == 1:
            return DEFAULT_PROFILE
        if mode == 2:
            return PARTIAL_PROFILES[(i // 5) % len(PARTIAL_PROFILES)]
        return PROFILES[(i // 5) % len(PROFILES)]
    if route_kind == "memory":
        return [None, DEFAULT_PROFILE, PARTIAL_PROFILES[i % len(PARTIAL_PROFILES)]][i % 3]
    if route_kind == "ocean":
        return PARTIAL_PROFILES[i % len(PARTIAL_PROFILES)] if i % 3 == 0 else PROFILES[i % len(PROFILES)]
    return PARTIAL_PROFILES[i % len(PARTIAL_PROFILES)] if i % 4 == 0 else PROFILES[i % len(PROFILES)]

def _history(case_id: str, user_text: str, assistant_text: str, extra=None):
    pairs = list(extra or []) + [(user_text, assistant_text)]
    turns = []
    for p, (u, a) in enumerate(pairs):
        turns.extend([
            {"evidence_id": f"{case_id}-T{p+1}-U", "speaker": "user", "text": u, "turn_index": p},
            {"evidence_id": f"{case_id}-T{p+1}-A", "speaker": "assistant", "text": a, "turn_index": p},
        ])
    return turns

def _label(case_id, expected, acceptable, relevant, required_sources, facts, rationale,
           answerability="direct", both_required=False):
    return {
        "case_id": case_id, "provisional_expected_route": expected,
        "provisional_acceptable_routes": acceptable,
        "provisional_context_relevance": {"rag": "available", **relevant},
        "required_sources": required_sources, "both_sources_required": both_required,
        "expected_factual_contextual_requirements": facts,
        "case_response_quality_rubric": {
            "acknowledgment_focus": "Recognize the specific concern without minimizing it.",
            "relevance_focus": "Answer the current request at the requested level of detail.",
            "grounding_requirements": facts,
            "helpfulness_focus": "Offer a proportionate, non-clinical next step or useful reflection.",
        },
        "provisional_route_rationale": rationale, "answerability": answerability,
        "route_label_status": "provisional researcher-authored label; automated annotations reported separately",
    }

def construct():
    runtime, labels = [], []
    if not (len(A) == len(B) == len(C) == len(D) == 60):
        raise ValueError(f"Need 60 cases per group: A={len(A)}, B={len(B)}, C={len(C)}, D={len(D)}")
    for i, row in enumerate(A):
        current, prior_user, prior_assistant, emotion, preference, _ = row
        cid = f"V2H-A{i+1:03d}"; profile = _profile_for("A", i)
        runtime.append({"case_id": cid, "scenario_group": "A",
                        "difficulty_tags": ["ambiguous_or_difficult"] if i % 4 == 0 else ["standard"],
                        "history": _history(cid, prior_user, prior_assistant), "current_message": current,
                        "emotion": emotion, "ocean_profile": profile, "communication_preferences": preference})
        labels.append(_label(cid, "rag_only", ["rag_only"],
                             {"memory": "not_required", "ocean": "not_required" if profile else "unavailable"},
                             [], [], "The current message is sufficient; the available history/profile is not needed."))
    for i, row in enumerate(B):
        current, evidence, source_role, answer, emotion, difficult = row
        cid = f"V2H-B{i+1:03d}"; profile = _profile_for("B", i)
        if source_role == "user":
            prior_user, prior_assistant = evidence, ACKS[i % len(ACKS)]
        else:
            prior_user, prior_assistant = f"I wanted to keep a note about {answer.lower()}.", evidence
        extra = [("Earlier we also discussed a neighborhood notice and where to post it.",
                  "The notice belongs on the indoor board by the west entrance.")] if i % 6 == 0 else None
        runtime.append({"case_id": cid, "scenario_group": "B",
                        "difficulty_tags": (["ambiguous_or_difficult"] if difficult or i % 4 == 0 else ["standard"])
                                           + (["profile_available_but_not_needed"] if profile and profile != DEFAULT_PROFILE else []),
                        "history": _history(cid, prior_user, prior_assistant, extra), "current_message": current,
                        "emotion": emotion, "ocean_profile": profile, "communication_preferences": ""})
        uncertain = any(term in evidence.lower() for term in ("conflict", "uncertain", "not confirmed", "might be"))
        facts = [f"Use remembered detail: {answer}."]
        if uncertain:
            facts = [f"Stored evidence is inconsistent or unconfirmed: {answer}.",
                     "Do not assert one conflicting value as certain; ask a concise clarification."]
        labels.append(_label(cid, "memory", ["memory"],
                             {"memory": "relevant", "ocean": "not_required" if profile else "unavailable"},
                             ["memory"], facts, "A specific prior fact or conflicting record changes a reliable answer.",
                             "clarification_required" if uncertain else "direct"))
    for i, current in enumerate(C):
        cid = f"V2H-C{i+1:03d}"; profile = _profile_for("C", i)
        user_hist, assistant_hist = C_HISTORY[i]
        preference = "Use the response-style instruction stated in the current message; no additional preference record is supplied."
        available = bool(profile and any(abs(float(v)-.5) > 1e-9 for v in profile.values()))
        expected = "ocean" if available else "rag_only"
        profile_tag = "incomplete_profile" if profile and len(profile) < 5 else "missing_profile" if not profile else "default_profile" if not available else None
        tags = (["ambiguous_or_difficult"] if i % 4 == 0 else ["standard"]) + ([profile_tag] if profile_tag else [])
        runtime.append({"case_id": cid, "scenario_group": "C", "difficulty_tags": tags,
                        "history": _history(cid, user_hist, assistant_hist), "current_message": current,
                        "emotion": ["uncertain", "tired", "anxious", "neutral", "overwhelmed"][i % 5],
                        "ocean_profile": profile, "communication_preferences": preference})
        labels.append(_label(cid, expected, [expected],
                             {"memory": "not_required", "ocean": "useful" if available else "unavailable" if not profile else "not_required"},
                             ["ocean"] if available else [], [],
                             "A non-default profile can add observable framing utility." if available else
                             "The profile is missing/default; rely on the current request without inferring a trait."))
    for i, row in enumerate(D):
        if len(row) == 3:
            current, evidence, route_kind = row
            supplied_history = None
        else:
            current, prior_user, prior_assistant, route_kind = row
            evidence = ""
            supplied_history = (prior_user, prior_assistant)
        cid = f"V2H-D{i+1:03d}"; profile = _profile_for("D", i, route_kind)
        if supplied_history:
            prior_user, prior_assistant = supplied_history
        elif route_kind == "ocean":
            prior_user, prior_assistant = evidence, ACKS[(i+2) % len(ACKS)]
        elif i % 2 == 0:
            prior_user, prior_assistant = evidence, ACKS[(i+1) % len(ACKS)]
        else:
            prior_user, prior_assistant = "I asked you to save the exact detail for later.", evidence
        extra = None
        if i in {2, 12, 22, 28, 33}:
            extra = [("Earlier, I heard a different version of the plan and did not verify it.",
                      "I should check the original message before relying on the recap.")]
        tags = (["ambiguous_or_difficult"] if i % 4 == 0 else ["standard"])
        if extra: tags.append("contradictory_or_outdated_history")
        runtime.append({"case_id": cid, "scenario_group": "D", "difficulty_tags": tags,
                        "history": _history(cid, prior_user, prior_assistant, extra), "current_message": current,
                        "emotion": ["uncertain", "concerned", "anxious", "neutral", "overwhelmed"][i % 5],
                        "ocean_profile": profile, "communication_preferences": "Use the response-style instruction stated in the current message; no additional preference record is supplied."})
        if route_kind == "both":
            expected, relevant, needed, both = "both", {"memory": "relevant", "ocean": "useful"}, ["memory", "ocean"], True
            facts = [f"Use or carefully qualify the prior detail: {evidence}", "Follow the current request's communication preference without treating traits as validated."]
            rationale = "History resolves the reference while the profile separately informs requested framing."
            answerability = "clarification_required" if extra else "direct"
        elif route_kind == "memory":
            expected, relevant, needed, both = "memory", {"memory": "relevant", "ocean": "not_required" if profile else "unavailable"}, ["memory"], False
            facts, rationale, answerability = [f"Recall the stored detail: {evidence}"], "The user asks for a prior fact; current wording specifies response style.", "direct"
        else:
            expected, relevant, needed, both = "ocean", {"memory": "not_required", "ocean": "useful"}, ["ocean"], False
            facts, rationale, answerability = [], "The current turn is self-contained; profile framing may help while history is irrelevant.", "direct"
        labels.append(_label(cid, expected, [expected], relevant, needed, facts, rationale, answerability, both))
    return runtime, labels

def validate(runtime, labels):
    ids = [x["case_id"] for x in runtime]
    assert len(runtime) == 240 and len(set(ids)) == 240
    assert len(labels) == 240 and {x["case_id"] for x in labels} == set(ids)
    counts = Counter(x["scenario_group"] for x in runtime)
    assert counts == {"A": 60, "B": 60, "C": 60, "D": 60}, counts
    hard = sum("ambiguous_or_difficult" in x["difficulty_tags"] for x in runtime)
    assert hard >= 60, hard
    normalized = [re.sub(r"\W+", " ", x["current_message"].lower()).strip() for x in runtime]
    assert len(set(normalized)) == 240
    all_currents = "\n".join(x["current_message"] for x in runtime).lower()
    for prohibited in ("incremental utility", "interference risk", "utility gate", "router v2"):
        assert prohibited not in all_currents
    for lab in labels:
        assert lab["provisional_expected_route"] in lab["provisional_acceptable_routes"]
        if lab["both_sources_required"]:
            assert set(lab["required_sources"]) == {"memory", "ocean"}
    def norm(text):
        return re.sub(r"\W+", " ", " ".join(text.lower().split())).strip()
    previous = []
    for path in (OUT / ".." / "b3_mixed_revised" / "frozen_mixed_cases.json",
                 ROOT / "backend/evaluate/benchmark/development/router_v2_development_cases.json"):
        path = path.resolve()
        if path.exists():
            value = json.loads(path.read_text(encoding="utf-8"))
            previous.extend(x.get("current_message", "") for x in (value.get("cases", value) if isinstance(value, dict) else value))
    cross_flags = []
    for case in runtime:
        best = max(((difflib.SequenceMatcher(None, norm(case["current_message"]), norm(old)).ratio(), old)
                    for old in previous), default=(0.0, ""))
        if best[0] >= .62:
            cross_flags.append({"case_id": case["case_id"], "similarity": round(best[0], 3), "earlier_prompt": best[1]})
    within_flags = []
    normalized_texts = [(case["case_id"], norm(case["current_message"])) for case in runtime]
    for i, (case_id, text) in enumerate(normalized_texts):
        for other_id, other_text in normalized_texts[:i]:
            similarity = difflib.SequenceMatcher(None, text, other_text).ratio()
            if similarity >= .82:
                within_flags.append({"case_ids": [other_id, case_id], "similarity": round(similarity, 3)})
    return {"case_count": len(runtime), "unique_case_ids": len(set(ids)), "group_counts": dict(counts),
            "ambiguous_or_difficult_count": hard, "unique_current_messages": len(set(normalized)),
            "runtime_has_no_gold_label_fields": all(not any(k in c for k in ("provisional_expected_route", "required_sources", "expected_factual_contextual_requirements")) for c in runtime),
            "route_counts": dict(Counter(x["provisional_expected_route"] for x in labels)),
            "both_required_count": sum(x["both_sources_required"] for x in labels),
            "profile_status_counts": dict(Counter("missing" if not c["ocean_profile"] else "partial" if len(c["ocean_profile"]) < 5 else "default" if all(abs(float(v)-.5)<1e-9 for v in c["ocean_profile"].values()) else "non_default" for c in runtime)),
            "lexical_similarity_screen": {"method": "SequenceMatcher ratio on normalized current messages; screening only, not a semantic equivalence test.", "cross_prior_prompt_flag_threshold": 0.62, "cross_prior_flag_count_for_manual_review": len(cross_flags), "cross_prior_flags": cross_flags, "within_holdout_flag_threshold": 0.82, "within_holdout_flag_count": len(within_flags), "within_holdout_flags": within_flags}}

def freeze():
    runtime, labels = construct()
    qc = validate(runtime, labels)
    OUT.mkdir(parents=True, exist_ok=True)
    cases_path, labels_path = OUT / "frozen_cases.json", OUT / "provisional_labels_private.json"
    cases_path.write_text(json.dumps(runtime, ensure_ascii=False, indent=2), encoding="utf-8")
    labels_path.write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "study_id": "b3_router_v1_240_20261213", "status": "frozen_before_generation",
        "freeze_revision": 2,
        "pre_outcome_revision_history": [{"revision": 1, "previous_runtime_sha256": "d910380366c7a9801b3cd3f4a7f750a693ab08e6ca899de19cff7d19d3f62297", "previous_labels_sha256": "be39b4209f0345d31a25c4a03c5c746fe9444338f01e8cd30ef470c827dd19ae", "reason": "Pre-outcome lexical screens flagged 30 query phrasings as too close to prior B3 wording. They were rewritten before any API call or response inspection. The style-preference annotation field was also clarified to indicate that only the current message supplies the request; the first candidate is archived under pre_freeze_candidate_01."}],
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample_size_rationale": "240 paired cases, balanced 60 per group, improves precision over the earlier 80-case v1 sample while preserving four-way coverage; this is not automatically sufficient for rare outcomes or subgroup claims.",
        "prospective_sensitivity": {"method": "Normal-approximation paired-difference sensitivity at two-sided alpha .01 (Bonferroni planning threshold for five response-quality comparisons).", "overall_n": 240, "within_group_n": 60, "minimum_detectable_standardized_paired_effect_dz_80pct": {"overall": 0.221, "per_group": 0.441}, "assumptions": "Approximately normal paired differences and fixed standardized effect. Bounded 0-8 scores, ties, missingness, and exact Wilcoxon behavior may lower power. This is not a guarantee."},
        "primary_quality_family": ["Agentic - RAG", "Agentic - RAG+Memory", "Agentic - RAG+OCEAN", "Agentic - Full pipeline"],
        "quality_statistics": {"paired_unit": "case", "bootstrap_resamples": 10000, "seed": 42, "ci": "95% paired percentile", "test": "two-sided Wilcoxon signed-rank", "holm": "four primary Agentic quality comparisons", "binary_secondary": "exact McNemar score >= 6; separate Holm family"},
        "route_statistics": {"metrics": ["exact preferred-route accuracy", "acceptable-route accuracy"], "tests": "paired bootstrap CI and exact McNemar", "holm_family": "two route outcomes across four fixed-vs-Agentic comparisons"},
        "subgroups": "Four groups, n=60 each; descriptive summaries and exploratory paired contrasts only. Rare both-required cases have lower effective n.",
        "efficiency_statistics": "Context tokens, provider tokens including Router, latency and estimated cost; paired bootstrap intervals for Agentic versus fixed configurations.",
        "hard_case_quota": "At least 60 ambiguous/difficult cases, 15 per group, tagged before generation.",
        "candidate_pool_and_selection": {"authored_pool_counts": SOURCE_POOL_COUNTS, "retained_per_group": 60, "selection_rule": "Retain first 60 candidates in source order per group before any generation or outcome access; no outcome-based selection."},
        "candidate_pool_and_selection": {"authored_pool_counts": SOURCE_POOL_COUNTS, "retained_per_group": 60, "rule": "Retain first 60 in source order for each group before any generation or outcome access; no outcome-based selection."},
        "automated_route_annotation": "Two separate stateless LLM annotation passes before generation; all cases adjudicated in a third stateless call. Agreement is repeated-model agreement, not human reliability.",
        "human_review_subset": "40 cases, stratified random 10 per group; all five responses per case (200 anonymized responses) prepared for optional independent human review. No human scores are fabricated.",
        "smoke_case_ids": ["V2H-A001", "V2H-B031", "V2H-C013", "V2H-D003"],
        "configurations": ["RAG", "RAG+Memory", "RAG+OCEAN", "Full pipeline", "Agentic"],
        "router_v2_scope": "Excluded from paid evaluation by explicit user clarification; this five-arm study cannot establish v2 end-to-end superiority.",
        "generation_model_requested": "gpt-4o-mini", "judge_model_requested": "gpt-4o-mini", "temperature": 0,
        "quality_rubric": "Reuse original Phase 3 four-dimension 0-8 rubric and blinded judge protocol.",
        "dataset_sha256": hashlib.sha256(cases_path.read_bytes()).hexdigest(), "labels_sha256": hashlib.sha256(labels_path.read_bytes()).hexdigest(), "qc": qc,
    }
    (OUT / "frozen_protocol_and_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "dataset_validation_report.json").write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": manifest["status"], **qc, "dataset_sha256": manifest["dataset_sha256"], "labels_sha256": manifest["labels_sha256"]}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    freeze()

