import unittest
from types import SimpleNamespace
from agent.emptychair_agent import EmptyChairAgent

class ForbiddenMemory:
    def get_conflict_history(self,*a): raise AssertionError("memory accessed before safety")
    def add_turn(self,*a,**k): raise AssertionError("unexpected persistence")
class EmptyChairTests(unittest.TestCase):
    def test_missing_safety_fails_before_context_or_generation(self):
        agent=EmptyChairAgent.__new__(EmptyChairAgent);agent.memory=ForbiddenMemory();agent.emptychair_safety=None;agent.chain=object()
        response=agent.generate_response("alice","target","relation","need","message","neutral")
        self.assertIn("pause",response)
    def test_classifier_exception_fails_before_context_or_generation(self):
        class Broken:
            def decide(self,*a): raise RuntimeError("synthetic")
        agent=EmptyChairAgent.__new__(EmptyChairAgent);agent.memory=ForbiddenMemory();agent.emptychair_safety=Broken();agent.chain=object()
        response=agent.generate_response("alice","target","relation","need","message","neutral")
        self.assertIn("pause",response)
    def test_timeout_bypass_decision_is_rejected_before_context(self):
        class Bypass:
            def decide(self,*a): return SimpleNamespace(method="timeout_fallback",action="safe_roleplay")
        agent=EmptyChairAgent.__new__(EmptyChairAgent);agent.memory=ForbiddenMemory();agent.emptychair_safety=Bypass();agent.chain=object()
        response=agent.generate_response("alice","target","relation","need","message","neutral",_precomputed_safety=SimpleNamespace(method="timeout_fallback",action="safe_roleplay"))
        self.assertIn("pause",response)
if __name__=="__main__":unittest.main()
