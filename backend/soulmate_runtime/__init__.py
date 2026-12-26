"""Canonical LangGraph SoulMate runtime and versioned legacy reproduction path."""
import sys
from pathlib import Path

_BACKEND = str(Path(__file__).resolve().parents[1])
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)

from .adapter import SoulMateGraphAdapter
from .runtime import create_legacy_runtime, create_runtime

__all__ = ['create_runtime', 'create_legacy_runtime', 'SoulMateGraphAdapter']
