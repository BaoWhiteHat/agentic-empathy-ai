"""Explicit research registry. Historical exceptions cannot configure the runtime."""
from .config import GRAPH_POLICY, LEGACY_POLICY, LEGACY_VERSION, VERSION

REGISTRY = {
    'runtime': {'version': VERSION, 'model': GRAPH_POLICY.language_model,
                'effort': GRAPH_POLICY.reasoning_effort,
                'embedding': GRAPH_POLICY.embedding_model, 'entrypoint': 'soulmate_runtime.app:app'},
    'legacy_snapshot': {'version': LEGACY_VERSION, 'model': LEGACY_POLICY.language_model,
                'effort': LEGACY_POLICY.reasoning_effort,
                'entrypoint': 'soulmate_runtime.runtime:create_legacy_runtime'},
    'historical': {
        'frozen_b2': {'manifest': 'cloud_evidence_final_freeze_20261215.json',
            'exception': 'Preserve historical GPT-4o-mini generation and Astra benchmark judge for comparability.',
            'scope': 'historical only, no runtime or new sweep'},
        'safety_astra': {'manifest': 'cloud_safety_evidence_v4_240_20261215/manifest.json',
            'exception': 'Previously completed controlled model comparison.',
            'scope': 'historical only, re-evaluate with Luna'},
    },
    'benchmark_evaluators': {
        'epitome': 'Local published EPITOME classifiers, unchanged ER/IP/EX definitions.',
        'luna_blind': 'Luna automated development judge, a proxy with same-model bias.',
    },
}
