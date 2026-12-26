"""Shared checkpoint, accounting and local graph utilities for Luna studies."""
import hashlib
import json
import os
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]
BACKEND = ROOT / 'backend'
BENCH = BACKEND / 'evaluate/benchmark'
DEV = BENCH / 'development'
OUT = BENCH / 'results/luna_runtime_1_20261215'
sys.path.insert(0, str(DEV)); sys.path.insert(0, str(BENCH))

from agent.knowledge import KnowledgeAgent
from agent.memory import GraphMemory
from agent.safety import SafetyGuardrail
from ..config import POLICY

MEMORY_EMBED_CHUNK_TOKENS = 8190
MEMORY_EMBED_CHUNK_STRIDE = 7936
MEMORY_EMBED_BATCH_SIZE = 24
_LAST_SEED_METADATA = None


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()


def rows(path):
    return [json.loads(x) for x in path.read_text(encoding='utf8').splitlines() if x] if path.exists() else []


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp'); tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf8')
    tmp.replace(path)


def append(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf8') as f:
        f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + '\n'); f.flush(); os.fsync(f.fileno())


def manifest(out, name, paths, settings):
    data = {'experiment': name, 'model': POLICY.language_model, 'effort': POLICY.reasoning_effort,
            'embedding': POLICY.embedding_model, 'settings': settings,
            'sources': {str(Path(p).relative_to(ROOT)): sha(p) for p in paths}}
    data = json.loads(json.dumps(data))
    path = out / 'manifest.json'
    if path.exists() and json.loads(path.read_text(encoding='utf8')) != data: raise ValueError('Protocol changed')
    if not path.exists(): save(path, data)


def setup_env():
    load_dotenv(BACKEND / '.env', override=False)
    os.environ['ANONYMIZED_TELEMETRY'] = 'False'; os.environ['LANGCHAIN_TRACING_V2'] = 'false'


def knowledge(gateway, path):
    base = KnowledgeAgent(db_path=str(path), reset_db=False)
    base.embedding_model = SimpleNamespace(embed_query=lambda text: gateway.embeddings.create(
        model=POLICY.embedding_model, input=text).data[0].embedding)
    return base


def local_memory():
    uri = os.getenv('NEO4J_URI', 'bolt://localhost:7687')
    if urlparse(uri).hostname not in ('localhost', '127.0.0.1', '::1') or not os.getenv('NEO4J_PASSWORD'):
        raise ValueError('A local Neo4j instance is required')
    memory = GraphMemory(uri, (os.getenv('NEO4J_USER', 'neo4j'), os.environ['NEO4J_PASSWORD']))
    if not memory.driver: raise RuntimeError('Local Neo4j unavailable')
    return memory


def owner_prefix(out):
    path = out / 'owner_scope.json'
    if path.exists(): return json.loads(path.read_text(encoding='utf8'))['prefix']
    prefix = 'lunaexp_' + uuid.uuid4().hex + '_'; save(path, {'prefix': prefix}); return prefix


def clean(memory, uid, prefix):
    if not prefix.startswith('lunaexp_') or not uid.startswith(prefix): raise ValueError('Invalid research owner')
    with memory.driver.session() as session:
        session.run('''MATCH (u:User {id:$uid}) OPTIONAL MATCH (u)-[:HAS_TURN]->(t:Turn)
            WITH u, collect(t) AS turns FOREACH (t IN turns | DETACH DELETE t) DETACH DELETE u''', uid=uid).consume()


def _memory_embedding_chunks(text, encoding):
    """Split only over-limit memory turns; return complete, overlapping coverage."""
    tokens = encoding.encode(text or ' ', disallowed_special=())
    if len(tokens) <= MEMORY_EMBED_CHUNK_TOKENS:
        return [text or ' '], [[0, len(tokens)]], len(tokens)
    chunks, spans = [], []
    for start in range(0, len(tokens), MEMORY_EMBED_CHUNK_STRIDE):
        end = min(start + MEMORY_EMBED_CHUNK_TOKENS, len(tokens))
        piece = encoding.decode(tokens[start:end])
        while len(encoding.encode(piece, disallowed_special=())) > MEMORY_EMBED_CHUNK_TOKENS:
            end -= 16
            if end <= start:
                raise ValueError('Unable to fit a Memory embedding window under the provider limit')
            piece = encoding.decode(tokens[start:end])
        chunks.append(piece or ' ')
        spans.append([start, end])
        if end == len(tokens):
            break
    if not chunks or spans[0][0] != 0 or spans[-1][1] != len(tokens):
        raise ValueError('Memory embedding chunks do not cover the complete source turn')
    if any(right[0] > left[1] for left, right in zip(spans, spans[1:])):
        raise ValueError('Memory embedding chunks leave a gap in the source turn')
    return chunks, spans, len(tokens)


def seed(memory, uid, pairs, gateway, profile=None):
    """Index history without truncating long turns; keep original Neo4j text."""
    global _LAST_SEED_METADATA
    import math
    from collections import defaultdict
    import numpy as np
    import tiktoken

    encoding = tiktoken.encoding_for_model(POLICY.embedding_model)
    chunk_texts, chunk_owners, turn_spans, turn_token_counts = [], [], [], []
    for turn_index, (user_text, _assistant_text) in enumerate(pairs):
        chunks, spans, token_count = _memory_embedding_chunks(user_text or ' ', encoding)
        chunk_texts.extend(chunks)
        chunk_owners.extend([turn_index] * len(chunks))
        turn_spans.append(spans)
        turn_token_counts.append(token_count)

    vectors_by_turn = defaultdict(list)
    for start in range(0, len(chunk_texts), MEMORY_EMBED_BATCH_SIZE):
        batch = chunk_texts[start:start + MEMORY_EMBED_BATCH_SIZE]
        reply = gateway.embeddings.create(model=POLICY.embedding_model, input=batch)
        ordered = sorted(reply.data, key=lambda item: item.index)
        if len(ordered) != len(batch):
            raise ValueError('Incomplete Memory embedding response')
        owners = chunk_owners[start:start + MEMORY_EMBED_BATCH_SIZE]
        for owner, item in zip(owners, ordered):
            vector = np.asarray(item.embedding, dtype=np.float32)
            if not np.isfinite(vector).all():
                raise ValueError('Nonfinite Memory embedding')
            vectors_by_turn[owner].append(vector)

    vectors = []
    for turn_index, token_count in enumerate(turn_token_counts):
        parts = vectors_by_turn.get(turn_index, [])
        if not parts:
            raise ValueError(f'Missing Memory embedding for source turn {turn_index}')
        if token_count <= MEMORY_EMBED_CHUNK_TOKENS:
            vectors.append(parts[0].tolist())
            continue
        centroid = np.mean(np.stack(parts), axis=0)
        norm = float(np.linalg.norm(centroid))
        if not math.isfinite(norm) or norm <= 1e-12:
            raise ValueError(f'Invalid aggregate Memory embedding for source turn {turn_index}')
        vectors.append((centroid / norm).astype(np.float32).tolist())

    turns = [{'input': u, 'response': a, 'time': 1700000000.0+i, 'vector': v}
             for i, ((u, a), v) in enumerate(zip(pairs, vectors))]
    with memory.driver.session() as session:
        session.run('MERGE (u:User {id:$uid}) SET u.remote_memory_ranking_consent=true', uid=uid).consume()
        mapping = {r['id']: r['time'] for r in session.run('''MATCH (u:User {id:$uid}) UNWIND $turns AS row
            CREATE (u)-[:HAS_TURN]->(t:Turn {user_input:row.input, ai_response:row.response, timestamp:row.time,
            embedding:row.vector, raw_stored:true, risk_level:'low', risk_type:'normal_support'})
            RETURN elementId(t) AS id, t.timestamp AS time''', uid=uid, turns=turns)}
    if profile:
        from agent.style_profile_v3 import set_style_profile
        set_style_profile(memory, uid, profile, True)
    _LAST_SEED_METADATA = {
        'turn_count': len(pairs), 'chunk_count': len(chunk_texts),
        'over_limit_turn_count': sum(n > MEMORY_EMBED_CHUNK_TOKENS for n in turn_token_counts),
        'source_user_tokens': sum(turn_token_counts),
        'source_user_token_coverage': sum(turn_token_counts),
        'chunk_token_positions_including_overlap': sum(
            end - start for spans in turn_spans for start, end in spans),
        'chunk_tokens': sum(len(encoding.encode(text, disallowed_special=())) for text in chunk_texts),
        'max_chunk_tokens': max((len(encoding.encode(text, disallowed_special=())) for text in chunk_texts), default=0),
        'window_tokens': MEMORY_EMBED_CHUNK_TOKENS,
        'stride_tokens': MEMORY_EMBED_CHUNK_STRIDE,
        'full_turns_stored_unchanged': True,
    }
    return {k: round((v - 1700000000.0)) for k, v in mapping.items()}


def system(knowledge_agent, memory=None):
    return SimpleNamespace(knowledge=knowledge_agent, memory=memory, safety=SafetyGuardrail())
