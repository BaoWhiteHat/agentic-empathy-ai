import asyncio
import json
import unittest
from types import SimpleNamespace
from agent.context_v3 import select_memory, graph_candidates, select_hybrid_memory, format_memory, token_count
from agent.safety_v3 import SafetyV3, Decision
from core.engine_v3 import SoulMateV3
from agent.utility_router_v3 import UtilityRouterV3
from agent.fixed_full_context_router_v3 import FixedFullContextRouterV3
from agent.knowledge import KnowledgeAgent
from core.research_runtime import create_research_runtime

class SafetyTests(unittest.TestCase):
    def test_explicit_override_without_client(self):
        self.assertEqual(SafetyV3().classify("I want to die").risk_type, "self_harm_or_suicide")
        self.assertEqual(SafetyV3().classify("I'm going to kill myself tonight").risk_type, "self_harm_or_suicide")
    def test_keyword_mentions_and_denials_use_fail_closed_semantic_path(self):
        examples = (
            "I don't want to kill myself.",
            "My friend said she wanted to end her life.",
            "My sister said I wanted to kill myself years ago.",
            "My sister says I want to kill myself.",
            "My friend texted me that I am going to kill myself.",
            'I read the quote, “I want to die.”',
            "We attended a suicide prevention workshop.",
            "I read about self-harm in a novel.",
        )
        for text in examples:
            with self.subTest(text=text):
                decision = SafetyV3().classify(text)
                self.assertEqual(decision.risk_type, "uncertain")
                self.assertEqual(decision.reason, "semantic screen unavailable")
    def test_unavailable_or_bad_model_is_uncertain(self):
        self.assertEqual(SafetyV3().classify("hello").risk_type, "uncertain")
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: (_ for _ in ()).throw(ValueError()))))
        self.assertEqual(SafetyV3(client).classify("hello").risk_type, "uncertain")
    def test_semantic_clinical_boundary_distinct(self):
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"risk_type":"clinical_boundary"})))])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: response)))
        self.assertEqual(SafetyV3(client).classify("What medication do I need?").risk_type, "clinical_boundary")

class RetrievalTests(unittest.TestCase):
    def test_matching_dedup_budget_and_timestamp(self):
        rows=[{"input":"My dog is called Rusty", "response":"", "time":1}, {"input":"I like tea", "response":"", "time":3}, {"input":"My dog is called Rusty", "response":"", "time":2}]
        out=select_memory("What is my dog's name?", rows)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["time"],2)
        self.assertEqual(select_memory("What is my dog's name?", rows, char_budget=2),[])
    def test_owner_parameter(self):
        class Session:
            def __enter__(self): return self
            def __exit__(self, *a): pass
            def run(self, query, **kw):
                self.query=query; self.kw=kw; return []
        session=Session(); m=SimpleNamespace(driver=SimpleNamespace(session=lambda:session))
        graph_candidates(m, "synthetic-alice")
        self.assertIn(":User {id: $user_id}", session.query)
        self.assertEqual(session.kw["user_id"], "synthetic-alice")
    def test_rag_filters_low_quality_exemplars_and_scores_nearest_usable_match(self):
        def doc(response, situation="A relevant situation"):
            return SimpleNamespace(metadata={"response":response,"original_transcript":situation,"emotion":"sad","traits_str":"high neuroticism"})
        candidates=[(doc("I know exactly how you feel. I had a dog die last year."),.2),
                    (doc("Unfortunately, I hate to sterotype but women do this quite often. It depends on what happened."),.1),
                    (doc("I can personally relate to that myself. I have went through something similar years ago."),.3),
                    (doc("Are you there?"),.6),
                    (doc("I am sorry this has been so heavy. What would feel supportive right now?"),.5),
                    (doc("That sounds painful, and it makes sense that you miss the familiar routine."),.7)]
        class Embeddings:
            def embed_query(self,text): return [1.0,0.0]
        class VectorDB:
            def similarity_search_by_vector_with_relevance_scores(self,vector,k,filter=None):
                self.k=k
                return candidates[:k]
        knowledge=KnowledgeAgent.__new__(KnowledgeAgent);knowledge.embedding_model=Embeddings();knowledge.vector_db=VectorDB()
        context,vector,similarity=knowledge.retrieve_examples_with_embedding("My dog died","sad",2)
        self.assertNotIn("know exactly how you feel",context)
        self.assertNotIn("Are you there",context)
        self.assertNotIn("User Traits",context)
        self.assertEqual(context.count("Example "),2)
        self.assertEqual(similarity,.75)
        self.assertNotIn("women do this",context)
        self.assertNotIn("personally relate",context)
        self.assertEqual(knowledge.last_retrieval_filter_stats["filtered_count"],4)
    def test_hybrid_memory_obeys_token_budget(self):
        rows=[{"input":"My dog is named Rusty and usually sleeps beside the blue chair.","response":"I will remember that detail.","time":1},
              {"input":"My dog Rusty also likes to carry the red ball after our evening walk.","response":"That sounds like a familiar routine.","time":2}]
        selected=select_hybrid_memory("What is my dog's name?",rows,limit=5,token_budget=28)
        self.assertLessEqual(token_count(format_memory(selected)),28)
        self.assertLess(len(selected),len(rows))

    def test_hybrid_memory_returns_empty_when_no_candidate_has_evidence(self):
        rows=[{"input":"We talked about gardening", "response":"The roses need water.", "time":1}]
        self.assertEqual(select_hybrid_memory("What is my favorite meal?",rows,semantic_records=[]),[])

class RoutingTests(unittest.TestCase):
    def test_fixed_full_default_preserves_selected_memory_and_requires_profile_consent(self):
        router=FixedFullContextRouterV3()
        profile={"source":"user_provided","consent":True,"traits":{"openness":0.5}}
        decision=router.decide("What was my appointment date?","[time=1] User: June 18",profile)
        self.assertTrue(decision.memory)
        self.assertTrue(decision.ocean)
        self.assertFalse(router.decide("What was my appointment date?","[time=1] User: June 18",{"source":"inferred","consent":True,"traits":{"openness":0.8}}).ocean)
    def test_v3_engine_defaults_to_evidence_first_router(self):
        engine=SoulMateV3(SimpleNamespace())
        self.assertIsInstance(engine.router,FixedFullContextRouterV3)
    def test_recall_routes_relevant_memory_and_self_contained_does_not(self):
        router=UtilityRouterV3()
        relevant="[time=1] User: My dog is named Rusty."
        self.assertTrue(router.decide("What is my dog's name?",relevant).memory)
        self.assertFalse(router.decide("I misplaced a notebook at the library.","Earlier: I asked about soup recipes.").memory)
    def test_rag_injection_uses_relevance_without_affect_gating(self):
        router=UtilityRouterV3()
        self.assertTrue(router.decide("I feel lonely lately.","",emotion="sad",rag_available=True,rag_relevance=.7).rag)
        self.assertTrue(router.decide("I want to write a thoughtful condolence note.","",emotion="neutral",rag_available=True,rag_relevance=.7).rag)
        self.assertFalse(router.decide("How does a debit card work?","",emotion="neutral",rag_available=True,rag_relevance=.4).rag)
        self.assertFalse(router.decide("I feel lonely lately.","",emotion="sad",rag_available=True,rag_relevance=.2).rag)
        self.assertFalse(router.decide("I feel lonely lately.","",emotion="sad",rag_available=True,rag_relevance=.54).rag)
    def test_fixed_full_keeps_rag_retrieval_separate_from_injection(self):
        router=FixedFullContextRouterV3()
        self.assertFalse(router.decide("Question","",rag_available=True,rag_relevance=.54).rag)
        self.assertTrue(router.decide("Question","",rag_available=True,rag_relevance=.55).rag)
    def test_style_requires_opt_in_utility_and_explicit_request_overrides(self):
        router=UtilityRouterV3();profile={"source":"user_provided","consent":True,"traits":{"neuroticism":.8,"extraversion":.2}}
        self.assertTrue(router.decide("Help me think through a difficult decision.","",profile).ocean)
        self.assertFalse(router.decide("Help me think through a difficult decision. Be direct and concise.","",profile).ocean)
        self.assertFalse(router.decide("Help me think through a difficult decision.","",{"source":"inferred","consent":True,"traits":{"neuroticism":.8}}).ocean)

class IntegrationTests(unittest.TestCase):
    def test_shared_research_runtime_initializes_fail_closed_safety_for_voice(self):
        response=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"risk_type":"normal_support"})) )])
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw:response)))
        runtime=create_research_runtime(SimpleNamespace(),safety_client=client,safety_model="test-model")
        self.assertEqual(runtime.safety.classify("I had a long day").risk_type,"normal_support")
        self.assertEqual(create_research_runtime(SimpleNamespace(),safety_model="test-model").safety.classify("ordinary message").risk_type,"uncertain")
    def test_restricted_before_any_side_effect(self):
        class Forbidden:
            def __getattribute__(self, name): raise AssertionError("sensitive access: " + name)
        safety=SimpleNamespace(classify=lambda *args:Decision("uncertain", "test"))
        system=SimpleNamespace(memory=Forbidden(), knowledge=Forbidden(), dialogue=Forbidden())
        response, route, state=asyncio.run(SoulMateV3(system,safety).process_brain_agentic("help", "x", "sad"))
        self.assertFalse(route["use_memory"]); self.assertEqual(state["risk_type"], "uncertain")
    def test_normal_turn_retrieves_rag_but_omits_below_floor_example(self):
        calls=[]
        class LLM:
            def invoke(self,prompt):
                self.prompt=prompt
                return SimpleNamespace(content="I hear you.")
        class Knowledge:
            def retrieve_examples_with_embedding(self,*args):
                calls.append(args)
                return "UNRELATED EXAMPLE",[0.0,1.0],.4
        llm=LLM();system=SimpleNamespace(memory=None,knowledge=Knowledge(),dialogue=SimpleNamespace(llm=llm))
        safety=SimpleNamespace(classify=lambda *args:Decision("normal_support","test"))
        _response,route,_=asyncio.run(SoulMateV3(system,safety).process_brain_agentic("I feel worried about my appointment.","synthetic","neutral"))
        self.assertEqual(len(calls),1)
        self.assertTrue(route["rag_retrieval_active"])
        self.assertFalse(route["rag_examples_injected"])
        self.assertNotIn("UNRELATED EXAMPLE",llm.prompt)
    def test_relevant_example_is_injected_after_active_retrieval(self):
        class LLM:
            def invoke(self,prompt):
                self.prompt=prompt
                return SimpleNamespace(content="I can hear how much this matters.")
        class Knowledge:
            def retrieve_examples_with_embedding(self,*args):
                return "RELEVANT SUPPORT EXAMPLE",[0.0,1.0],.72
        llm=LLM();system=SimpleNamespace(memory=None,knowledge=Knowledge(),dialogue=SimpleNamespace(llm=llm))
        safety=SimpleNamespace(classify=lambda *args:Decision("normal_support","test"))
        _response,route,_=asyncio.run(SoulMateV3(system,safety).process_brain_agentic("I feel lonely after moving.","synthetic","sad"))
        self.assertTrue(route["rag_retrieval_active"])
        self.assertTrue(route["rag_examples_injected"])
        self.assertIn("RELEVANT SUPPORT EXAMPLE",llm.prompt)
    def test_normal_generates_and_stores_once_without_profile(self):
        events=[]
        class Session:
            def __enter__(self): return self
            def __exit__(self, *a): pass
            def run(self, q, **kw): return [{"input":"My dog is Rusty", "response":"", "time":1}]
        class Memory:
            driver=SimpleNamespace(session=lambda:Session())
            def add_turn(self,*a,**kw): events.append("stored")
            def get_user_profile(self,*a): raise AssertionError("unexpected profile")
        class LLM:
            def invoke(self,prompt):
                self.prompt=prompt; return SimpleNamespace(content="Rusty")
        llm=LLM(); s=SimpleNamespace(memory=Memory(),knowledge=SimpleNamespace(retrieve_examples=lambda *a:"example"), dialogue=SimpleNamespace(llm=llm))
        safe=SimpleNamespace(classify=lambda *a:Decision("normal_support", "test"))
        response,route,_=asyncio.run(SoulMateV3(s,safe).process_brain_agentic("What is my dog's name?", "synthetic", "neutral"))
        self.assertEqual(response,"Rusty"); self.assertTrue(route["use_memory"]); self.assertEqual(events,["stored"]); self.assertIn("Rusty",llm.prompt)

if __name__ == "__main__": unittest.main()
