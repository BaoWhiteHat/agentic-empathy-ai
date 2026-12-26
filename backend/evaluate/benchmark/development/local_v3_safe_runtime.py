"""Construct the local research runtime with the fixed safety candidate."""
from __future__ import annotations

import json
from pathlib import Path

from local_v3_common import RESULTS, BACKEND, local_system

SAFETY_MANIFEST = RESULTS / "local_v3_safety_training_20261215/manifest.json"


def local_safe_system():
    import torch
    from agent.local_safety_v3 import LocalSafetyV3
    torch.set_num_threads(3)
    system, encoder, client, _ = local_system()
    info = json.loads(SAFETY_MANIFEST.read_text(encoding="utf-8"))
    try:
        safety = LocalSafetyV3(info["model_dir"], SAFETY_MANIFEST)
    except Exception:
        client.close()
        raise
    return system, encoder, client, safety


def safe_sources():
    return [Path(__file__), SAFETY_MANIFEST, BACKEND / "agent/local_safety_v3.py"]
