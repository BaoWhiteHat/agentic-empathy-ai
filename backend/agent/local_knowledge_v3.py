"""Local research adapter for the v3 Knowledge Agent.

The original Chroma collection remains read-only. The E5 index is a separate
artifact, built from the same documents and metadata. No provider credentials
or remote model calls are used by this adapter.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from agent.knowledge import KnowledgeAgent

E5_ID = "intfloat/e5-small-v2"
E5_REVISION = "ffb93f3bd4047442299a41ebb6fa998a38507c52"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class LocalE5Encoder:
    """Pinned, normalized mean-pooled E5 embeddings on CPU."""

    def __init__(self):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(E5_ID, revision=E5_REVISION, local_files_only=True)
        self.model = AutoModel.from_pretrained(E5_ID, revision=E5_REVISION, local_files_only=True).eval()

    def encode(self, texts, prefix):
        vectors = []
        token_total = 0
        torch = self.torch
        with torch.inference_mode():
            for start in range(0, len(texts), 32):
                batch = self.tokenizer([prefix + t for t in texts[start:start + 32]], padding=True,
                                       truncation=True, max_length=512, return_tensors="pt")
                token_total += int(batch["attention_mask"].sum())
                hidden = self.model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
                vectors.append(torch.nn.functional.normalize(pooled.float(), dim=1).numpy())
        return (np.concatenate(vectors) if vectors else np.empty((0, 384), dtype=np.float32)), token_total

    def embed_query(self, text):
        return self.encode([text], "query: ")[0][0]


def build_index(collection_path, index_dir, encoder):
    """Create an immutable, content-addressed index from the existing corpus."""
    os.environ["ANONYMIZED_TELEMETRY"] = "False"
    import chromadb

    target = Path(index_dir)
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"Index directory is not empty: {target}")
    target.mkdir(parents=True, exist_ok=True)
    collection = chromadb.PersistentClient(path=str(collection_path)).get_collection("soulmate_knowledge_base")
    count = collection.count()
    ids, metadata, arrays = [], [], []
    started = time.perf_counter()
    for offset in range(0, count, 256):
        page = collection.get(limit=256, offset=offset, include=["metadatas"])
        for identity, meta in zip(page["ids"], page["metadatas"]):
            ids.append(identity)
            metadata.append(meta)
        texts = [str(meta.get("original_transcript") or "") for meta in page["metadatas"]]
        vectors, _ = encoder.encode(texts, "passage: ")
        arrays.append(vectors)
    if len(ids) != count or len(set(ids)) != count:
        raise ValueError("Corpus pagination did not return unique expected records")
    np.save(target / "vectors.npy", np.concatenate(arrays), allow_pickle=False)
    (target / "records.json").write_text(json.dumps(list(zip(ids, metadata)), ensure_ascii=False), encoding="utf-8")
    manifest = {"encoder": E5_ID, "revision": E5_REVISION, "count": count,
                "representation": "original_transcript, E5 passage prefix, normalized mean pooling, 512 token cap",
                "source_collection": str(collection_path), "build_seconds": time.perf_counter() - started,
                "files": {name: file_sha256(target / name) for name in ("vectors.npy", "records.json")}}
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


class LocalKnowledgeAgentV3:
    """Exact cosine search with the v3 quality filter and emotion preference."""

    def __init__(self, index_dir, encoder):
        path = Path(index_dir)
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if manifest["encoder"] != E5_ID or manifest["revision"] != E5_REVISION:
            raise ValueError("Unexpected index encoder")
        for name, expected in manifest["files"].items():
            if file_sha256(path / name) != expected:
                raise ValueError(f"Index hash mismatch for {name}")
        self.records = json.loads((path / "records.json").read_text(encoding="utf-8"))
        self.vectors = np.load(path / "vectors.npy", mmap_mode="r", allow_pickle=False)
        if len(self.records) != len(self.vectors) or len(self.records) != manifest["count"]:
            raise ValueError("Index size mismatch")
        self.encoder = encoder

    def retrieve_examples_with_embedding(self, query_transcript, current_emotion, k=3):
        emotion = (current_emotion or "neutral").lower()
        search = f"{(query_transcript or '').strip() or 'User is silent'} (Emotion: {emotion})"
        query = self.encoder.embed_query(search)
        similarities = self.vectors @ query
        preferred = [i for i, (_, meta) in enumerate(self.records) if str(meta.get("emotion", "")).lower() == emotion]
        pool = preferred if preferred else range(len(self.records))
        ranked = sorted(pool, key=lambda i: (-float(similarities[i]), self.records[i][0]))[:max(k * 3, 6)]
        examples, best = [], 0.0
        for i in ranked:
            meta = self.records[i][1]
            response = (meta.get("response") or "").strip()
            if not KnowledgeAgent._usable_support_example(response):
                continue
            best = max(best, max(0.0, min(1.0, float(similarities[i]))))
            examples.append(f"Example {len(examples)+1}:\n- Situation: {meta.get('original_transcript')}\n"
                            f"- User Emotion: {meta.get('emotion')}\n- Ideal Response: {response}")
            if len(examples) >= k:
                break
        return "\n\n".join(examples), query.tolist(), best
