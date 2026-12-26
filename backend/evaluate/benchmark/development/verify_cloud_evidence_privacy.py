"""Verify owner isolation, consent and cache revocation on isolated local graph nodes."""
import hashlib
import json
import sys
import uuid
from types import SimpleNamespace
from urllib.parse import urlparse

from dotenv import dotenv_values
from neo4j import GraphDatabase

from local_v3_common import BACKEND, RESULTS, write_json
sys.path.insert(0, str(BACKEND))
from agent.context_evidence_v3 import graph_candidates
from agent.cached_listwise_memory_v3 import CachedOwnerListwiseV3
from agent.listwise_memory_v3 import remote_ranking_consent
from agent.memory_ranking_consent_v3 import get_remote_ranking_permission, set_remote_ranking_permission


class FakeProvider:
    def __init__(self):
        self.calls = []
        self.embeddings = SimpleNamespace(create=self.embed)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.rank))

    def embed(self, *, model, input):
        self.calls.append(list(input))
        def vector(t):
            b = hashlib.sha256(t.encode()).digest()
            return [float(x + 1) for x in b[:8]]
        return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=vector(t)) for i, t in enumerate(input)],
                               usage=SimpleNamespace(prompt_tokens=len(input)))

    def rank(self, **kwargs):
        pool = json.loads(kwargs['messages'][-1]['content'])['candidate_memories']
        result = json.dumps({'ranked_ids': [p['id'] for p in pool]})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=result))], model='fake-ranker',
                               usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1))


def main():
    env = dotenv_values(BACKEND / '.env'); uri = env.get('NEO4J_URI') or 'bolt://localhost:7687'
    if urlparse(uri).hostname not in {'localhost', '127.0.0.1', '::1'} or not env.get('NEO4J_PASSWORD'):
        raise ValueError('Local Neo4j required')
    driver = GraphDatabase.driver(uri, auth=(env.get('NEO4J_USER') or 'neo4j', env['NEO4J_PASSWORD']))
    memory = SimpleNamespace(driver=driver); prefix = 'soulmate_privacy_test_' + uuid.uuid4().hex + '_'
    a, b = prefix + 'a', prefix + 'b'; checks = {}
    try:
        with driver.session() as session:
            for owner, fact in ((a, 'alpha private fact'), (b, 'beta private fact')):
                session.run('''CREATE (u:User {id:$id})-[:HAS_TURN]->
                    (:Turn {user_input:$fact, ai_response:'acknowledged', timestamp:1700000000.0})''',
                    id=owner, fact=fact).consume()
        checks['default_denied'] = not remote_ranking_consent(memory, a)
        set_remote_ranking_permission(memory, a, True); set_remote_ranking_permission(memory, b, True)
        ar, br = graph_candidates(memory, a), graph_candidates(memory, b)
        checks['owner_scoped_history'] = len(ar) == len(br) == 1 and ar[0]['input'] != br[0]['input']
        provider = FakeProvider(); selector = CachedOwnerListwiseV3(provider)
        options = {'question_date': '2026-12-15', 'token_budget': 1200, 'limit': 10}
        selector.for_user(memory, a).select('alpha', ar, **options)
        selector.for_user(memory, b).select('beta', br, **options)
        _, warm = selector.for_user(memory, a).select('alpha', ar, **options)
        checks['warm_cache_used'] = warm['embedding_cache_hits'] == 1 and warm['embedding_input_tokens'] == 1
        set_remote_ranking_permission(memory, a, False)
        checks['revoked'] = not get_remote_ranking_permission(memory, a) and get_remote_ranking_permission(memory, b)
        with driver.session() as session:
            counts = {owner: session.run('''MATCH (u:User {id:$id})-[:HAS_TURN]->(t:Turn)
                      WHERE t.rank_embedding_v3 IS NOT NULL RETURN count(t) AS n''', id=owner).single()['n'] for owner in (a, b)}
        checks['revocation_removes_only_owner_cache'] = counts[a] == 0 and counts[b] == 1
        assert all(checks.values()), checks
    finally:
        with driver.session() as session:
            for owner in (a, b):
                assert owner.startswith('soulmate_privacy_test_')
                session.run('''MATCH (u:User {id:$id}) OPTIONAL MATCH (u)-[:HAS_TURN]->(t:Turn)
                    WITH u, collect(t) AS turns FOREACH (t IN turns | DETACH DELETE t) DETACH DELETE u''', id=owner).consume()
        driver.close()
    write_json(RESULTS / 'cloud_evidence_privacy_verification_20261215.json', {'checks': checks,
        'provider': 'deterministic fake, no external transfer', 'cleanup': 'two randomly named test owners removed'})


if __name__ == '__main__': main()
