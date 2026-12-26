from __future__ import annotations

import unittest

from agent.style_profile_v3 import (normalize_communication_preferences,
                                    get_style_profile, set_style_profile,
                                    style_profile_is_eligible)
from soulmate_runtime.harnesses.ocean import OCEANHarness
from soulmate_runtime.experiments.phase4_ocean_fallback import CASES as FALLBACK_CASES, ocean_profile


class OceanHarnessTests(unittest.TestCase):
    def setUp(self):
        self.harness = OCEANHarness(allow_ocean_fallback=True)

    def test_explicit_preferences_work_without_traits(self):
        profile = {"source": "user_provided", "consent": True,
                   "traits": {}, "preferences": {"verbosity": "brief", "format": "steps"}}
        selection = self.harness.select("Help me plan a study routine", profile)
        self.assertTrue(selection.used)
        self.assertEqual("explicit_preference", selection.source)
        self.assertIn("concise", selection.guidance)
        self.assertIn("numbered steps", selection.guidance)
        self.assertNotIn("conscientiousness", selection.guidance)

    def test_explicit_preferences_win_over_conflicting_ocean_hint(self):
        profile = {"source": "user_provided", "consent": True,
                   "traits": {"agreeableness": .95},
                   "preferences": {"tone": "direct"}}
        selection = self.harness.select("Suggest a way to address a disagreement", profile)
        self.assertEqual("explicit_preference", selection.source)
        self.assertIn("direct, practical", selection.guidance)
        self.assertNotIn("warm", selection.guidance)

    def test_current_style_instruction_overrides_all_stored_style(self):
        profile = {"source": "user_provided", "consent": True,
                   "traits": {"agreeableness": .95},
                   "preferences": {"tone": "warm", "verbosity": "brief"}}
        selection = self.harness.select("Please give me a detailed answer about this plan", profile)
        self.assertFalse(selection.used)
        self.assertEqual("current_request", selection.source)

    def test_ocean_is_only_a_relevant_task_fallback(self):
        profile = {"source": "user_provided", "consent": True,
                   "traits": {"conscientiousness": .9}, "preferences": {}}
        self.assertTrue(self.harness.select("Help me plan a routine", profile).used)
        self.assertFalse(self.harness.select("What is the capital of Peru?", profile).used)

    def test_canonical_default_disables_unproven_ocean_fallback(self):
        profile = {"source": "user_provided", "consent": True,
                   "traits": {"conscientiousness": .9}, "preferences": {}}
        selection = OCEANHarness().select("Help me plan a routine", profile)
        self.assertFalse(selection.used)
        self.assertIn("disabled", selection.reason)

    def test_consent_provenance_and_allowlist_are_enforced(self):
        profile = {"source": "user_provided", "consent": False,
                   "traits": {"openness": .9}, "preferences": {"verbosity": "brief"}}
        self.assertFalse(style_profile_is_eligible(profile))
        self.assertFalse(self.harness.select("Help me plan", profile).used)
        self.assertEqual({"verbosity": "brief"}, normalize_communication_preferences({
            "verbosity": "brief", "diagnosis": "anxious", "tone": "coercive"}))

    def test_explicit_profile_persistence_and_revocation(self):
        class Result:
            def __init__(self, value=None): self.value = value
            def single(self): return self.value
            def consume(self): return None

        class Session:
            def __init__(self, store): self.store = store
            def __enter__(self): return self
            def __exit__(self, *_): return False
            def run(self, query, **params):
                if "RETURN u.style_consent" in query:
                    return Result(self.store.get(params["user_id"]))
                if "SET u.style_consent=true" in query:
                    self.store[params["user_id"]] = {
                        "consent": True, "traits": params["traits"],
                        "preferences": params["preferences"]}
                elif "REMOVE u.style_consent" in query:
                    self.store.pop(params["user_id"], None)
                return Result()

        class Driver:
            def __init__(self): self.store = {}
            def session(self): return Session(self.store)

        memory = type("Memory", (), {"driver": Driver()})()
        set_style_profile(memory, "synthetic-owner", {}, True, {"verbosity": "brief"})
        self.assertEqual({"verbosity": "brief"}, get_style_profile(memory, "synthetic-owner")["preferences"])
        set_style_profile(memory, "synthetic-owner", {}, False)
        self.assertEqual({}, get_style_profile(memory, "synthetic-owner"))

    def test_invalid_consent_flag_is_rejected(self):
        memory = type("Memory", (), {"driver": object()})()
        with self.assertRaisesRegex(ValueError, "boolean"):
            set_style_profile(memory, "synthetic-owner", {}, 1, {"verbosity": "brief"})

    def test_focused_followup_cases_all_exercise_the_ocean_gate(self):
        for case in FALLBACK_CASES:
            with self.subTest(case=case["id"]):
                selection = self.harness.select(case["message"], ocean_profile(case))
                self.assertTrue(selection.used, selection.reason)
                self.assertEqual("user_supplied_ocean_fallback", selection.source)


if __name__ == "__main__":
    unittest.main()
