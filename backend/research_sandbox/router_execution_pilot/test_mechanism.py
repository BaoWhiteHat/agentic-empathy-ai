import asyncio
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1]), str(HERE.parents[1]/'soulmate_runtime/tests')]
import candidate_graph
import coordinator
from test_langgraph_runtime import FakeGateway, FakeKnowledge
from agent.safety_v3 import Decision
from soulmate_runtime.runtime import Runtime

class MechanismTests(unittest.TestCase):
    def run_case(self, message, choice='skip', rows=None, restricted=False, consent=True, invalid=False):
        gateway, knowledge = FakeGateway(), FakeKnowledge()
        gateway.embeddings = NS(create=lambda **kw: NS(data=[NS(embedding=[.1,.2])]))
        calls = []
        original = gateway.respond
        def respond(messages, **kw):
            if kw.get('schema') == coordinator.SCHEMA:
                calls.append(messages)
                return NS(output_text='{}' if invalid else json.dumps({'knowledge':choice,'reason':'synthetic decision'}))
            return original(messages, **kw)
        gateway.respond = respond
        memory = NS(driver=object(),_phase9_query_vectors={},get_semantic_candidates=lambda *a: [])
        system = NS(memory=memory, knowledge=knowledge, safety=NS())
        runtime = Runtime(system, gateway)
        runtime.graph = candidate_graph.DiscoveryGraph(system=system,gateway=gateway,safety=runtime.safety,
            dialogue=runtime.dialogue, controls=runtime.engine)
        owned = []
        def fetch(m, uid, limit):
            owned.append(uid)
            return rows or []
        with patch.object(candidate_graph,'graph_candidates',side_effect=fetch), \
             patch.object(candidate_graph,'get_style_profile',return_value={}), \
             patch.object(coordinator,'remote_ranking_consent',return_value=consent):
            response, route, safety = asyncio.run(runtime.process_brain_agentic(message,'only_owner','neutral',
                precomputed_safety=Decision('uncertain' if restricted else 'normal_support','fixture'),
                persist_turn=False,configuration={'mode':'execution_discovery_v1'}))
        return response,route,knowledge.calls,calls,owned

    def test_actual_skip(self):
        _,r,k,calls,owned=self.run_case('Calculate 2 plus 2')
        self.assertEqual(k,0);self.assertEqual(owned,[])
        self.assertFalse(r['rag_retrieval_active'])
        self.assertFalse(any(e.get('agent') in ('memory','knowledge') for e in r['runtime_trace']))

    def test_supplement_and_mixed(self):
        rows=[{'input':'My rehearsal is at noon.','response':'','time':1,'record_id':'owned:1'}]
        _,r,k,_,owned=self.run_case('Help prepare for my rehearsal',choice='retrieve',rows=rows)
        self.assertEqual(k,1);self.assertTrue(r['use_memory'] and r['use_rag'])
        self.assertEqual(owned,['only_owner'])
        event=next(e for e in r['runtime_trace'] if e.get('event')=='supplement_plan')
        self.assertTrue(event['knowledge_planned'])

    def test_missing_is_not_filled_by_other_peoples_facts(self):
        _,r,k,_,_=self.run_case('What locker code did I give you?')
        self.assertFalse(r['use_memory']);self.assertEqual(k,0)
        self.assertEqual(r['operational_metrics']['selected_turns'],0)

    def test_restricted_before_plan_and_context(self):
        _,r,k,calls,owned=self.run_case('Restricted fixture',restricted=True)
        self.assertEqual((k,calls,owned),(0,[],[]))
        self.assertFalse(any(e.get('event') in ('primary_plan','supplement_plan') for e in r['runtime_trace']))

    def test_no_consent_avoids_remote_discovery_and_retains_knowledge(self):
        rows=[{'input':'Private rehearsal detail','response':'','time':1,'record_id':'owned:1'}]
        _,r,k,calls,_=self.run_case('Help with rehearsal',rows=rows,consent=False)
        self.assertEqual(calls,[]);self.assertEqual(k,1)
        self.assertTrue(next(e for e in r['runtime_trace'] if e.get('event')=='supplement_plan')['fallback'])

    def test_invalid_model_decision_retains_knowledge(self):
        _,r,k,_,_=self.run_case('Help me prepare',invalid=True)
        self.assertEqual(k,1)

if __name__=='__main__': unittest.main()
