"""Logical corpus fingerprints and overlap checks independent of storage file churn."""
import hashlib
import unicodedata
from .core import digest


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC',text).casefold().split())


def corpus_fingerprint(knowledge,cases=()):
    collection=knowledge.vector_db._collection
    seekers={normalized(c['input']['message']) for c in cases if c['benchmark']=='B1'}
    rows=[];overlap=[]
    for offset in range(0,collection.count(),500):
        result=collection.get(offset=offset,limit=500,include=['documents','metadatas','embeddings'])
        for key,doc,metadata,embedding in zip(result['ids'],result['documents'],result['metadatas'],result['embeddings'],strict=True):
            vector_hash=hashlib.sha256(embedding.astype('<f4').tobytes()).hexdigest()
            rows.append((key,digest([doc,metadata,vector_hash])))
            if metadata and normalized(metadata.get('original_transcript','')) in seekers:overlap.append(key)
    if overlap:raise ValueError('B1 corpus overlaps selected seekers')
    return {'count':len(rows),'logical_sha256':digest(sorted(rows)),
            'selected_seeker_overlap':len(overlap),'normalization':'NFKC casefold whitespace',
            'embedding_content_included':True}
