"""Reuse owner-scoped full-turn embeddings for the consented listwise selector.

The cache is an optimization of the V3b ranking policy. Long turns are embedded
in chunks by V3b and bypass this cache. The query embedding is never persisted.
"""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

from agent.listwise_memory_v3b import EMBED_LIMIT, ListwiseMemorySelectorV3, document

MODEL = 'text-embedding-3-small'


def digest(text):
    return hashlib.sha256(text.encode('utf8')).hexdigest()


class OwnerEmbeddingCache:
    def __init__(self, client, memory, user_id, records, encoding):
        self.client, self.memory, self.user_id = client, memory, user_id
        self.by_text, self.cached = {}, {}
        self.hits = self.misses = 0
        for row in records:
            text = document(row)
            if text and len(encoding.encode(text, disallowed_special=())) <= EMBED_LIMIT:
                self.by_text.setdefault(text, []).append(row['record_id'])
        ids = [i for group in self.by_text.values() for i in group]
        if ids:
            with memory.driver.session() as session:
                for row in session.run('''MATCH (:User {id:$user_id})-[:HAS_TURN]->(t:Turn)
                    WHERE elementId(t) IN $ids AND t.rank_embedding_model=$model
                    RETURN elementId(t) AS id, t.rank_embedding_sha256 AS hash,
                           t.rank_embedding_v3 AS vector''', user_id=user_id, ids=ids, model=MODEL):
                    if row['vector'] is not None:
                        self.cached[(row['id'], row['hash'])] = row['vector']
        self.embeddings = SimpleNamespace(create=self.embed)
        self.chat = client.chat

    def embed(self, *, model, input):
        if model != MODEL or not isinstance(input, list):
            return self.client.embeddings.create(model=model, input=input)
        vectors, missing = {}, []
        for index, text in enumerate(input):
            ids = self.by_text.get(text, ())
            vector = next((self.cached[(i, digest(text))] for i in ids if (i, digest(text)) in self.cached), None)
            if vector is None:
                missing.append(index); self.misses += 1
            else:
                vectors[index] = vector; self.hits += 1
        tokens = 0
        if missing:
            response = self.client.embeddings.create(model=model, input=[input[i] for i in missing])
            tokens = int(response.usage.prompt_tokens)
            fetched = sorted(response.data, key=lambda item: item.index)
            if len(fetched) != len(missing): raise ValueError('Incomplete embedding response')
            updates = []
            for index, item in zip(missing, fetched):
                vector = item.embedding; vectors[index] = vector
                text = input[index]; h = digest(text)
                for turn_id in self.by_text.get(text, ()):
                    updates.append({'id': turn_id, 'hash': h, 'vector': vector})
                    self.cached[(turn_id, h)] = vector
            if updates:
                with self.memory.driver.session() as session:
                    session.run('''MATCH (u:User {id:$user_id})
                        WHERE u.remote_memory_ranking_consent=true
                        UNWIND $updates AS row
                        MATCH (u)-[:HAS_TURN]->(t:Turn) WHERE elementId(t)=row.id
                        SET t.rank_embedding_v3=row.vector, t.rank_embedding_sha256=row.hash,
                            t.rank_embedding_model=$model''', user_id=self.user_id, updates=updates, model=MODEL).consume()
        return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=vectors[i]) for i in range(len(input))],
                               usage=SimpleNamespace(prompt_tokens=tokens))


class CachedOwnerListwiseV3:
    def __init__(self, client):
        self.client = client

    def for_user(self, memory, user_id):
        parent = self

        class Scoped:
            def select(self, query, rows, **kwargs):
                selector = ListwiseMemorySelectorV3(parent.client)
                cache = OwnerEmbeddingCache(parent.client, memory, user_id, rows, selector.encoding)
                selector.client = cache
                selected, metrics = selector.select(query, rows, **kwargs)
                return selected, {**metrics, 'embedding_cache_hits': cache.hits, 'embedding_cache_misses': cache.misses}

        return Scoped()
