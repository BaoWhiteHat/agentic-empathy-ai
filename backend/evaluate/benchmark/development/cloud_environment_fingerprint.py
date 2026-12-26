"""Fingerprint local dependencies, emotion model and logical RAG corpus for freeze."""
import importlib.metadata
import platform
from pathlib import Path
from urllib.parse import urlparse

from local_v3_common import BACKEND, sha
from cloud_corpus_fingerprint import fingerprint_collection

PACKAGES = ('openai', 'langchain-openai', 'langchain-chroma', 'chromadb', 'neo4j', 'tiktoken',
            'numpy', 'torch', 'transformers', 'huggingface-hub', 'fastapi', 'pydantic')


def fingerprint():
    from huggingface_hub import hf_hub_download
    from chromadb import PersistentClient
    from chromadb.config import Settings
    from dotenv import dotenv_values
    from neo4j import GraphDatabase
    import torch
    config = Path(hf_hub_download('SamLowe/roberta-base-go_emotions', 'config.json', local_files_only=True))
    model_files = ('config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json',
                   'special_tokens_map.json', 'vocab.json', 'merges.txt')
    weights = {name: sha(config.parent / name) for name in model_files}
    client = PersistentClient(path=str(BACKEND / 'chroma_db_b2_revised'), settings=Settings(anonymized_telemetry=False))
    collection = client.get_collection('soulmate_knowledge_base', embedding_function=None)
    env = dotenv_values(BACKEND / '.env'); uri = env.get('NEO4J_URI') or 'bolt://localhost:7687'
    if urlparse(uri).hostname not in {'localhost', '127.0.0.1', '::1'} or not env.get('NEO4J_PASSWORD'):
        raise ValueError('Local Neo4j required for environment verification')
    with GraphDatabase.driver(uri, auth=(env.get('NEO4J_USER') or 'neo4j', env['NEO4J_PASSWORD'])) as driver:
        server = driver.get_server_info().agent
    return {'python': platform.python_version(), 'packages': {p: importlib.metadata.version(p) for p in PACKAGES},
            'neo4j_server': server, 'torch_device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
            'emotion_model_revision': config.parent.name, 'emotion_model_files': weights,
            'corpus': fingerprint_collection(collection)}
