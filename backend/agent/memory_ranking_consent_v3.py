"""Explicit, revocable permission to send a user's memory to a ranking provider."""


def get_remote_ranking_permission(memory, user_id):
    with memory.driver.session() as session:
        row = session.run(
            'MATCH (u:User {id:$user_id}) RETURN u.remote_memory_ranking_consent AS consent',
            user_id=user_id,
        ).single()
    return bool(row and row['consent'] is True)


def set_remote_ranking_permission(memory, user_id, consent):
    if type(consent) is not bool:
        raise ValueError('Consent must be an explicit boolean')
    with memory.driver.session() as session:
        if consent:
            session.run('MERGE (u:User {id:$user_id}) SET u.remote_memory_ranking_consent=true',
                        user_id=user_id).consume()
        else:
            session.run('''MERGE (u:User {id:$user_id}) SET u.remote_memory_ranking_consent=false
                WITH u OPTIONAL MATCH (u)-[:HAS_TURN]->(t:Turn)
                REMOVE t.rank_embedding_v3, t.rank_embedding_sha256, t.rank_embedding_model''',
                        user_id=user_id).consume()
