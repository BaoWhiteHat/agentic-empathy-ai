"""Compose bounded, action-specific skills with the existing research harness."""
import asyncio

from agent.safety_v3 import SafetyV3
from agent.support_coordination_v4 import support_plan
from core.engine_harness_v5 import SoulMateHarnessV5


class SoulMateRefinementV6:
    def __init__(self, system, policy, *, safety=None, memory_selector=None, planner=None):
        self.system, self.policy = system, policy
        self.safety, self.memory_selector, self.planner = safety or SafetyV3(), memory_selector, planner

    async def process_brain_agentic(self, user_input, *args, **kwargs):
        decision = kwargs.get('precomputed_safety')
        if decision is None:
            decision = await asyncio.to_thread(self.safety.classify, user_input, kwargs.get('recent_history', ''))
            kwargs['precomputed_safety'] = decision
        plan = kwargs.get('precomputed_plan')
        if not decision.restricted and plan is None:
            plan = await asyncio.to_thread(self.planner.plan, user_input) if self.planner else support_plan(user_input)
            kwargs['precomputed_plan'] = plan
        policy = self.policy.for_plan(plan)
        engine = SoulMateHarnessV5(self.system, policy, safety=self.safety, memory_selector=self.memory_selector)
        return await engine.process_brain_agentic(user_input, *args, **kwargs)
