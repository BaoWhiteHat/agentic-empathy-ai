import asyncio
import unittest
from types import SimpleNamespace as NS
from semantic_handoff import memory_query_embedding

class HandoffTest(unittest.TestCase):
    def test_shared_embedding_request(self):
        calls=[]
        def create(**kwargs):
            calls.append(kwargs)
            return NS(data=[NS(embedding=[0.2,0.8])])
        gateway=NS(embeddings=NS(create=create))
        vector=asyncio.run(memory_query_embedding(gateway,"  Where is it?  ","Neutral"))
        self.assertEqual(vector,[0.2,0.8])
        self.assertEqual(len(calls),1)
        self.assertEqual(calls[0]["input"],"Where is it? (Emotion: neutral)")

if __name__=="__main__":unittest.main()
