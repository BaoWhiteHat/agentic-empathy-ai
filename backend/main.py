"""Compatibility entry point for the canonical Luna runtime."""
import asyncio
import io
import sys

# Retain the Windows console/event-loop behavior used by the documented command.
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Keep `uvicorn main:app` and existing local launch scripts working while
# directing every supported app surface through the Luna-only runtime.
from soulmate_runtime.app import app

__all__ = ["app"]
