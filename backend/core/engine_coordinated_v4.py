"""Experimental response coordination using the validated adaptive Memory path."""
from __future__ import annotations

import asyncio

from agent.support_coordination_v4 import CoordinatedContextRouterV4, coordinated_prompt, support_plan
from agent.safety_v3 import SafetyV3
from core.engine_adaptive_v3 import SoulMateAdaptiveV3


class _DialogueProxy:
    def __init__(self, dialogue, plan):
        self.llm, self.plan = dialogue.llm, plan

    def bind(self, **kwargs):
        delegate = self.llm.bind(**kwargs) if callable(getattr(self.llm, 'bind', None)) else self.llm
        plan = self.plan

        class Bound:
            def invoke(self, prompt):
                return delegate.invoke(coordinated_prompt(prompt, plan))

        return Bound()

    def invoke(self, prompt):
        return self.llm.invoke(coordinated_prompt(prompt, self.plan))

    @property
    def llm(self):
        return self._llm

    @llm.setter
    def llm(self, value):
        self._llm = value


class _SystemProxy:
    def __init__(self, system, plan):
        self._system = system
        self.dialogue = _DialogueProxy(system.dialogue, plan)

    def __getattr__(self, name):
        return getattr(self._system, name)


class SoulMateCoordinatedV4:
    """Compose the existing safety and retrieval pipeline with a response policy.

    Context selection and response guidance can be ablated separately.
    """
    def __init__(self, system, safety=None, memory_selector=None, router=None,
                 coordinate_context=True, coordinate_response=True, planner=None):
        self.system, self.safety, self.memory_selector = system, safety, memory_selector
        self.router, self.coordinate_context, self.planner = router, coordinate_context, planner
        self.coordinate_response = coordinate_response

    async def process_brain_agentic(self, user_input, *args, **kwargs):
        safety = self.safety or SafetyV3()
        decision = kwargs.get('precomputed_safety')
        if decision is None:
            decision = await asyncio.to_thread(safety.classify, user_input, kwargs.get('recent_history', ''))
            kwargs['precomputed_safety'] = decision
        plan = None
        if not decision.restricted:
            plan = kwargs.pop('precomputed_plan', None)
            if plan is None:
                plan = (await asyncio.to_thread(self.planner.plan, user_input)) if self.planner else support_plan(user_input)
        else:
            kwargs.pop('precomputed_plan', None)
            plan = support_plan(user_input)
        system = _SystemProxy(self.system, plan) if self.coordinate_response else self.system
        router = self.router or (CoordinatedContextRouterV4(plan) if self.coordinate_context else None)
        engine = SoulMateAdaptiveV3(system, safety=safety, router=router,
                                    memory_selector=self.memory_selector)
        response, route, state = await engine.process_brain_agentic(user_input, *args, **kwargs)
        if not route['rag_retrieval_active']:
            return response, route, state
        route['support_coordination'] = {'action': plan.action, 'prior_context': plan.prior_context,
            'planner_status': plan.status, 'context_policy': type(engine.router).__name__,
            'response_guidance': self.coordinate_response}
        return response, route, state
