"""Unscored mechanical repair for the missing Memory embedding handoff."""
import asyncio
from soulmate_runtime.config import GRAPH_POLICY

async def memory_query_embedding(gateway, message, emotion):
    reply=await asyncio.to_thread(gateway.embeddings.create,
        model=GRAPH_POLICY.embedding_model,
        input=f"{message.strip() or 'User is silent'} (Emotion: {emotion.lower()})")
    return reply.data[0].embedding
