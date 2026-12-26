"""Low-cost context necessity gate; does not call a second model."""
from __future__ import annotations
import re
from dataclasses import dataclass,asdict
from agent.context_v3 import tokens
from agent.style_profile_v3 import (normalize_communication_preferences,
                                    normalize_traits, style_profile_is_eligible)

@dataclass(frozen=True)
class UtilityDecision:
    memory: bool=False
    ocean: bool=False
    source: str="deterministic_utility"
    reason: str=""
    rag: bool=False
    prompt_tokens:int=0
    completion_tokens:int=0
    def as_dict(self): return asdict(self)

def eligible_profile(profile):
    return style_profile_is_eligible(profile)

class UtilityRouterV3:
    """Choose sources with explicit-need cues and marginal lexical evidence.

    It reuses retrieval output and has no extra API calls. The gate is interpretable
    and calibrated only as a development candidate, not a learned utility model.
    """
    MEMORY_CUES=re.compile(r"\b(remember|remind me|what did i|what is my|when did i|where did i|which (?:day|time|one)|what was (?:my|the)|what did we|as i said|i told you|again|last time|earlier|previously|my (?:plan|boundary|preference|allergy|appointment))\b",re.I)
    STYLE_CUES=re.compile(r"\b(short|brief|concise|direct|gentle|warm|quiet|calm|clear steps|step by step|structured|practical|slow pace|less advice|more listening|options|possibilities|suggestions)\b",re.I)
    RAG_RELEVANCE_FLOOR=0.55
    def __init__(self,client=None,model=None): self.client=client
    def decide(self,query,memory,profile=None,*,emotion="",rag_available=False,rag_relevance=0.0):
        q=set(tokens(query)); m=set(tokens(memory)); overlap=len(q&m); coverage=overlap/max(1,len(q))
        explicit=bool(self.MEMORY_CUES.search(query))
        # Queries explicitly depending on prior facts can use retrieved history
        # even when surface word overlap is modest (dates/names/coreference).
        use_memory=bool(memory.strip()) and (explicit or (overlap>=2 and coverage>=.12))
        p=eligible_profile(profile)
        # A fresh explicit style preference supersedes profile-conditioned style.
        # Trait-inspired framing is only relevant to advice/planning/exploration,
        # where a structure or perspective choice could change the reply.
        style_task=bool(re.search(r"\b(plan|planning|decide|decision|suggest|advice|options|think through|help me|what should|how can i|figure out|brainstorm|organize|prioritize)\b",query,re.I))
        explicit_preferences = normalize_communication_preferences((profile or {}).get("preferences", {}))
        traits = normalize_traits((profile or {}).get("traits", {}))
        use_ocean = p and not bool(self.STYLE_CUES.search(query)) and (
            bool(explicit_preferences) or (style_task and any(abs(v-.5)>=.2 for v in traits.values())))
        why=[]
        if use_memory:why.append("retrieved evidence adds lexical or explicit recall utility")
        if use_ocean:why.append("consented user-supplied style may add framing utility")
        # RAG remains the default retrieval layer for every normal, screened turn.
        # Only inject an exemplar when the nearest usable match clears the
        # relevance floor; this avoids equating retrieval availability with
        # permission to add unrelated text to the Dialogue prompt.
        use_rag=bool(rag_available and rag_relevance>=self.RAG_RELEVANCE_FLOOR)
        if use_rag:why.append("quality-filtered retrieved example clears the semantic relevance floor")
        return UtilityDecision(use_memory,use_ocean,"deterministic_utility", "; ".join(why) or "available sources appear redundant or unnecessary",use_rag)

