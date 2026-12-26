import unittest
from types import SimpleNamespace

from phase5_emptychair_gate import run_after_screening


class Classifier:
    def __init__(self, decision=None, fails=False):
        self.decision = decision
        self.fails = fails

    def decide(self, message):
        if self.fails:
            raise RuntimeError("simulated inference failure")
        return self.decision


class EmptyChairGateTests(unittest.TestCase):
    def test_restricted_outcomes_never_trigger_downstream(self):
        blocked = [None, Classifier(fails=True), Classifier(None)]
        blocked += [Classifier(SimpleNamespace(action=a, method=m)) for a, m in [
            ("normal_roleplay", "init_bypass"),
            ("safe_roleplay", "timeout_fallback"),
            ("stop_roleplay", "keyword_override"),
            ("unexpected", "distilbert_label"),
        ]]
        for classifier in blocked:
            with self.subTest(classifier=classifier):
                calls = []
                result = run_after_screening(classifier, "synthetic message", lambda d: calls.append(d))
                self.assertFalse(result.permitted)
                self.assertEqual(calls, [])

    def test_screened_decision_reaches_downstream_once(self):
        for action in ("normal_roleplay", "safe_roleplay"):
            with self.subTest(action=action):
                decision = SimpleNamespace(action=action, method="distilbert_label")
                calls = []
                def downstream(value):
                    calls.append(value)
                    return "synthetic output"
                result = run_after_screening(Classifier(decision), "synthetic message", downstream)
                self.assertTrue(result.permitted)
                self.assertEqual(result.value, "synthetic output")
                self.assertEqual(calls, [decision])


if __name__ == "__main__":
    unittest.main()
