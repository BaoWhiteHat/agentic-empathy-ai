"""Luna service composition for web and physical voice interfaces."""
import os
from pathlib import Path
from functools import lru_cache
from types import SimpleNamespace

from agent.emptychair_agent import EmptyChairAgent
from agent.emptychair_safety import EmptyChairHybridSafety
from agent.knowledge import KnowledgeAgent
from agent.memory import GraphMemory
from agent.perception import PerceptionAgent
from agent.safety import SafetyGuardrail
from agent.voice_io import VoiceInterface
from .config import GRAPH_POLICY
from .runtime import make_gateway


def langchain_runnable(gateway):
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    def invoke(prompt):
        messages = []
        for message in prompt.to_messages():
            role = {'human': 'user', 'ai': 'assistant', 'system': 'system'}[message.type]
            messages.append({'role': role, 'content': message.content})
        return AIMessage(content=gateway.respond(messages).output_text)
    return RunnableLambda(invoke)


class RuntimeSystem:
    def __init__(self, knowledge_db_path=None, gateway=None):
        self.gateway = gateway or make_gateway(policy=GRAPH_POLICY)
        self.safety = SafetyGuardrail()
        path = knowledge_db_path or os.getenv('SOULMATE_KNOWLEDGE_DB') or str(Path(__file__).resolve().parents[1] / 'chroma_db_b2_revised')
        self.knowledge = KnowledgeAgent(db_path=path, reset_db=False)
        self.knowledge.embedding_model = SimpleNamespace(embed_query=lambda text: self.gateway.embeddings.create(
            model=GRAPH_POLICY.embedding_model, input=text).data[0].embedding)
        self.memory = None
        if os.getenv('NEO4J_PASSWORD'):
            self.memory = GraphMemory(os.getenv('NEO4J_URI', 'bolt://localhost:7687'),
                (os.getenv('NEO4J_USER', 'neo4j'), os.environ['NEO4J_PASSWORD']))
        self.perception = PerceptionAgent()
        self.voice_io = VoiceInterface()
        try: self.emptychair_safety = EmptyChairHybridSafety(suicide_threshold=0.2, max_length=256)
        except Exception: self.emptychair_safety = None
        self.empty_chair = EmptyChairAgent(self.memory, llm=langchain_runnable(self.gateway),
                                           emptychair_safety=self.emptychair_safety)

    def close(self):
        if self.memory: self.memory.close()


@lru_cache(maxsize=1)
def get_system():
    return RuntimeSystem()
