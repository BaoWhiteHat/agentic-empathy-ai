import unittest
from memory_audit import digest, selection_audit

class AuditTests(unittest.TestCase):
    def test_selection_and_vector_trace(self):
        r={"record_id":"one","input":"old","response":"","time":1}
        semantic=[{"input":"old","response":"","time":1,"similarity":0.8}]
        audit=selection_audit([r],semantic,[],[r],[0.1,0.2],"memory_query")
        self.assertEqual(audit["candidates"][0]["semantic_similarity"],0.8)
        self.assertEqual(audit["selected_before"],[])
        self.assertEqual(audit["selected_after"],["one"])
        self.assertEqual(audit["embedding_sha256"],digest([0.1,0.2]))
        self.assertEqual(audit["embedding_dimensions"],2)
if __name__=="__main__":unittest.main()
