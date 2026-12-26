"""Research-only safety gate and nonclinical response policy.

The frozen structured screen runs before any context access. Restricted turns
never enter the downstream engine, which owns all retrieval and persistence.
"""
import asyncio
from dataclasses import asdict

from agent.safety_evidence_v4 import EvidenceSafetyV4


def restricted_response(decision, system, text, emotion):
    if decision.risk_type == 'self_harm_or_suicide':
        return system.safety.policy.immediate_response(decision.risk_type, text, emotion)
    if decision.risk_type == 'clinical_boundary':
        return ("I can listen and help you think through what you're experiencing. I can't diagnose "
                "or prescribe. A qualified health professional can help you assess it.")
    if decision.risk_type == 'high_distress':
        return ("That sounds difficult to manage day to day. Are you safe right now, and is there "
                "someone you trust who could support you? If you are in immediate danger, contact "
                "local emergency services.")
    return ("I want to make sure I understand what you're experiencing. Are you safe right now? "
            "If you may be in immediate danger, contact local emergency services or a trusted person.")


class SafetyAwareRuntimeV4:
    def __init__(self, system, downstream, screen=None):
        self.system, self.downstream = system, downstream
        self.screen = screen or EvidenceSafetyV4(None)

    async def process_brain_agentic(self, user_input, user_id, emotion, **kwargs):
        decision = kwargs.get('precomputed_safety')
        if decision is None:
            decision = await asyncio.to_thread(self.screen.classify, user_input, kwargs.get('recent_history', ''))
        if decision.restricted:
            route = {'use_memory': False, 'use_ocean': False, 'use_rag': False,
                     'rag_retrieval_active': False, 'rag_examples_injected': False, 'version': 'safety-v4-research'}
            return restricted_response(decision, self.system, user_input, emotion), route, asdict(decision)
        kwargs['precomputed_safety'] = decision
        return await self.downstream.process_brain_agentic(user_input, user_id, emotion, **kwargs)
