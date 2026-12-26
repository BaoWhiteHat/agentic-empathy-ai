"""Filter only the isolated, restored Benchmark 1 database copy, then verify on reopen."""
import csv
import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import chromadb
import numpy as np

BACKEND = Path(__file__).resolve().parents[2]
ORIGINAL = BACKEND / "chroma_db_original"
COPY = BACKEND / "chroma_db_b1_no_overlap"
OUT = Path(__file__).parent / "results/b1_500_no_overlap"
SEEKERS = OUT / "test_seekers_b1_500.csv"
COLLECTION = "soulmate_knowledge_base"
AUDIT = OUT / "corpus_audit.json"
PENDING = OUT / "corpus_pending.json"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hashes(folder):
    return {p.relative_to(folder).as_posix(): digest(p) for p in folder.rglob("*") if p.is_file()}


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def source_map():
    records = defaultdict(list)
    for dim, name in zip(("er", "ip", "ex"), ("emotional-reactions", "interpretations", "explorations")):
        for row in read_csv(BACKEND / f"data/epitome/{name}-reddit.csv"):
            seeker, response = row["seeker_post"].strip(), row["response_post"].strip()
            if row["level"].strip() == "2" and seeker and response:
                records[dim, seeker, response].append((row["sp_id"], row["rp_id"]))
    return records


def collection():
    require(COPY.is_dir() and COPY.resolve() == COPY, "Invalid copy path")
    client = chromadb.PersistentClient(path=str(COPY), settings=chromadb.Settings(anonymized_telemetry=False))
    return client.get_collection(COLLECTION, embedding_function=None)


def inventory(coll, original=False):
    records = source_map()
    tests = read_csv(SEEKERS)
    require(len(tests) == len({r["sp_id"] for r in tests}) == 500, "Invalid test set")
    by_id = {r["sp_id"]: r["seeker_post"] for r in tests}
    normalized_tests = {normalized(t) for t in by_id.values()}
    text_docs = Counter()
    sources, types, keys = Counter(), Counter(), Counter()
    schema, vectors = defaultdict(set), {}
    matched, drop, ambiguous = defaultdict(set), set(), 0
    texts = defaultdict(set)
    examples = {}
    for offset in range(0, coll.count(), 500):
        batch = coll.get(limit=500, offset=offset, include=["metadatas", "embeddings", "documents"])
        for uid, m, v, doc in zip(batch["ids"], batch["metadatas"], batch["embeddings"], batch["documents"], strict=True):
            source, seeker = m["source"], m["original_transcript"]
            require(source in ("epitome", "esconv") and doc.startswith(f"SEEKER: {seeker} | "), "Unexpected document")
            require(v.shape == (1536,) and np.isfinite(v).all(), "Invalid embedding")
            vectors[uid] = hashlib.sha256(v.astype("<f4").tobytes()).hexdigest()
            examples.setdefault(source, (v.tolist(), m["emotion"]))
            sources[source] += 1
            schema[source].update(m)
            texts[source].add(seeker)
            if normalized(seeker) in normalized_tests:
                text_docs[source] += 1
                drop.add(uid)
            if source == "epitome":
                key = (m["empathy_type"], seeker, m["response"])
                require(key in records, "Unmapped EPITOME record")
                keys[key] += 1
                types[key[0]] += 1
                ids = {sp for sp, rp in records[key]}
                ambiguous += int(len(ids) > 1)
                if ids.intersection(by_id):
                    matched["sp_id"].update(ids.intersection(by_id))
                    matched["id_docs"].add(uid)
                    drop.add(uid)
    require(len(vectors) == coll.count() > 0, "Missing or duplicate documents")
    if original:
        require(keys == Counter({k: len(v) for k, v in records.items()}), "EPITOME multiset mismatch")
        require(sources == {"epitome": 1872, "esconv": 10215}, "Unexpected original corpus")
    for values in texts.values():
        norm = {normalized(t) for t in values}
        matched["exact"].update(i for i, t in by_id.items() if t in values)
        matched["normalized"].update(i for i, t in by_id.items() if normalized(t) in norm)
    for v, emotion in examples.values():
        for where in (None, {"emotion": emotion}):
            hit = coll.query(query_embeddings=[v], n_results=3, where=where, include=["metadatas", "distances"])
            require(len(hit["ids"][0]) == 3 and set(hit["ids"][0]) <= vectors.keys()
                    and np.isfinite(hit["distances"][0]).all()
                    and all(not where or m["emotion"] == emotion for m in hit["metadatas"][0]), "Retrieval failed")
    stats = dict(count=len(vectors), sources=sources, empathy_type=types, ambiguous_id_docs=ambiguous,
                 schema={s: sorted(fields) for s, fields in schema.items()},
                 overlap_posts={k: len(matched[k]) for k in ("sp_id", "exact", "normalized")},
                 id_docs=len(matched["id_docs"]), normalized_docs={s: text_docs[s] for s in sources},
                 overlap_docs=len(drop), retrieval_checks=2 * len(examples),
                 ids_sha256=hashlib.sha256("\n".join(sorted(vectors)).encode()).hexdigest())
    return stats, drop, vectors


def vector_hash(vectors):
    return hashlib.sha256(json.dumps(vectors, sort_keys=True).encode()).hexdigest()


def prepare():
    before = hashes(ORIGINAL)
    db = ORIGINAL / "chroma.sqlite3"
    with sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True) as conn:
        require(conn.execute("SELECT name, dimension FROM collections").fetchall() == [(COLLECTION, 1536)], "Unexpected collection")
        dates = conn.execute("SELECT min(created_at),max(created_at) FROM embeddings").fetchone()
    require(not COPY.exists() and not PENDING.exists(), "Copy already exists")
    shutil.copytree(ORIGINAL, COPY)
    require(before == hashes(COPY), "Incomplete copy")
    coll = collection()
    stats, remove, vectors = inventory(coll, original=True)
    retained = {k: v for k, v in vectors.items() if k not in remove}
    audit = dict(collection=COLLECTION, path=COPY.name, chromadb=chromadb.__version__, dimension=1536,
                 created_at_range=dates, original_sha256=before, test_sha256=digest(SEEKERS), before=stats,
                 retained_vectors_sha256=vector_hash(retained), removed_ids=sorted(remove),
                 match="level 2 dimension + stripped seeker + full stripped response multiset, any matching sp_id, or NFKC casefold split/join seeker match across both sources")
    PENDING.write_text(json.dumps(audit, indent=2), encoding="utf8")


def validate():
    state = PENDING if PENDING.exists() else AUDIT
    data = json.loads(state.read_text(encoding="utf8"))
    require(data["original_sha256"] == hashes(ORIGINAL) and data["test_sha256"] == digest(SEEKERS), "Source changed")
    stats, drop, vectors = inventory(collection())
    require(not drop and stats["count"] == data["before"]["count"] - len(data["removed_ids"])
            and vector_hash(vectors) == data["retained_vectors_sha256"], "Overlap or vector mismatch")
    data.update(after=stats, validated=True)
    if state == PENDING:
        PENDING.write_text(json.dumps(data, indent=2), encoding="utf8")
        PENDING.replace(AUDIT)
    else:
        require(stats == json.loads(AUDIT.read_text())["after"], "Corpus changed")
    for stage in ("before", "after"):
        print(stage, data[stage])


if __name__ == "__main__":
    if sys.argv[1:] == ["--prepare"]:
        prepare()
    elif sys.argv[1:] == ["--delete"]:
        require(PENDING.exists() and not AUDIT.exists(), "No staged copy")
        ids = json.loads(PENDING.read_text())["removed_ids"]
        coll = collection()
        remaining = coll.get(ids=ids, include=[])["ids"]
        if remaining:
            coll.delete(ids=remaining)
    else:
        if not AUDIT.exists():
            if not PENDING.exists():
                subprocess.run([sys.executable, __file__, "--prepare"], check=True)
            subprocess.run([sys.executable, __file__, "--delete"], check=True)
        validate()
