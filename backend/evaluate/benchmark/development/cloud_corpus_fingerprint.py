"""Fingerprint the logical Chroma corpus and vectors without hashing mutable DB files."""
import hashlib
import json

import numpy as np


def fingerprint_collection(collection):
    count = collection.count(); records = []
    for offset in range(0, count, 256):
        batch = collection.get(limit=256, offset=offset, include=['documents', 'metadatas', 'embeddings'])
        for i, identity in enumerate(batch['ids']):
            h = hashlib.sha256()
            h.update(json.dumps([identity, batch['documents'][i], batch['metadatas'][i]],
                                sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf8'))
            h.update(np.asarray(batch['embeddings'][i], dtype='<f4').tobytes())
            records.append((identity, h.hexdigest()))
    if len(records) != count or len({i for i, _ in records}) != count:
        raise ValueError('Corpus changed during fingerprint')
    digest = hashlib.sha256(json.dumps(sorted(records), separators=(',', ':')).encode()).hexdigest()
    return {'count': count, 'sha256': digest, 'metadata': collection.metadata}
