"""Compatibility constructor that delegates to the canonical LangGraph runtime."""
from __future__ import annotations

from soulmate_runtime.config import GRAPH_POLICY
from soulmate_runtime.gateway import LunaGateway
from soulmate_runtime.runtime import create_runtime, make_gateway


def create_research_runtime(system, *, gateway=None, safety_client=None, safety_model=None):
    """Keep historical call sites while routing them through LangGraph.

    ``safety_client`` remains accepted for integrations that already construct
    an OpenAI client. Runtime model and reasoning policy are never overridden.
    """
    if safety_model not in (None, GRAPH_POLICY.language_model):
        raise ValueError("The canonical research runtime is fixed to GPT-6 Luna")
    client = safety_client
    if gateway is None and client is not None:
        gateway = LunaGateway(client, policy=GRAPH_POLICY)
    if gateway is None:
        gateway = getattr(system, "gateway", None) or make_gateway(policy=GRAPH_POLICY)
    return create_runtime(system, gateway=gateway)
