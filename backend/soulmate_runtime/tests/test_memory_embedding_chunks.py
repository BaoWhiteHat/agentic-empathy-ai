import unittest
from types import SimpleNamespace

import tiktoken

from soulmate_runtime.experiments import common


class _Session:
    def __init__(self):
        self.turns = []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def run(self, query, **parameters):
        if 'CREATE (u)-[:HAS_TURN]' not in query:
            return SimpleNamespace(consume=lambda: None)
        self.turns = parameters['turns']
        return [
            {'id': f'turn-{index}', 'time': turn['time']}
            for index, turn in enumerate(self.turns)
        ]


class _Driver:
    def __init__(self):
        self.session_value = _Session()

    def session(self):
        return self.session_value


class _Gateway:
    def __init__(self):
        self.calls = []
        self.embeddings = SimpleNamespace(create=self.create_embeddings)

    def create_embeddings(self, *, model, input):
        encoding = tiktoken.encoding_for_model(model)
        self.calls.append(list(input))
        for text in input:
            if len(encoding.encode(text, disallowed_special=())) > common.MEMORY_EMBED_CHUNK_TOKENS:
                raise AssertionError('Provider input limit would be exceeded')
        return SimpleNamespace(data=[
            SimpleNamespace(index=index, embedding=[1.0, float(index + 1), 0.5])
            for index, _text in enumerate(input)
        ])


class MemoryEmbeddingChunkTests(unittest.TestCase):
    def setUp(self):
        self.encoding = tiktoken.encoding_for_model(common.POLICY.embedding_model)

    def test_short_turn_keeps_one_unchanged_embedding_window(self):
        text = 'My appointment moved to Tuesday.'
        chunks, spans, token_count = common._memory_embedding_chunks(text, self.encoding)
        self.assertEqual(chunks, [text])
        self.assertEqual(spans, [[0, token_count]])

    def test_long_turn_is_covered_and_original_history_is_stored(self):
        long_text = 'A dated fact about my work and family. ' * 3500
        gateway = _Gateway()
        memory = SimpleNamespace(driver=_Driver())

        common.seed(memory, 'phase7_chunk_test', [(long_text, 'Acknowledged.')], gateway)

        token_count = len(self.encoding.encode(long_text, disallowed_special=()))
        chunks, spans, count = common._memory_embedding_chunks(long_text, self.encoding)
        self.assertGreater(token_count, common.MEMORY_EMBED_CHUNK_TOKENS)
        self.assertEqual(count, token_count)
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], token_count)
        self.assertTrue(all(right[0] <= left[1] for left, right in zip(spans, spans[1:])))
        self.assertTrue(all(
            len(self.encoding.encode(chunk, disallowed_special=())) <= common.MEMORY_EMBED_CHUNK_TOKENS
            for chunk in chunks
        ))
        self.assertEqual(memory.driver.session_value.turns[0]['input'], long_text)
        self.assertTrue(common._LAST_SEED_METADATA['full_turns_stored_unchanged'])
        self.assertEqual(common._LAST_SEED_METADATA['source_user_token_coverage'], token_count)
        self.assertGreater(common._LAST_SEED_METADATA['over_limit_turn_count'], 0)
        self.assertTrue(gateway.calls)


if __name__ == '__main__':
    unittest.main()
