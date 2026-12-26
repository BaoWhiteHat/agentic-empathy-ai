"""Compare direct in-process skill loading with an official MCP stdio tool call."""
from __future__ import annotations

import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend"))

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from soulmate_runtime.harnesses.skills import DialogueSkillRegistry


async def main():
    registry = DialogueSkillRegistry()
    skill_id = "active_listening"
    expected = registry.load(skill_id)
    direct = []
    direct_ok = True
    for _ in range(40):
        started = time.perf_counter()
        direct_ok &= registry.load(skill_id) == expected
        direct.append((time.perf_counter() - started) * 1000)
    params = StdioServerParameters(command=sys.executable,
        args=["-m", "soulmate_runtime.experiments.phase4b_mcp_server"],
        env={**os.environ, "PYTHONPATH": str(ROOT / "backend")})
    startup_started = time.perf_counter()
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            startup_ms = (time.perf_counter() - startup_started) * 1000
            listed = await session.list_tools()
            names = [tool.name for tool in listed.tools]
            mcp_latencies = []
            matching = True
            for _ in range(40):
                started = time.perf_counter()
                result = await session.call_tool("load_dialogue_skill", {"skill_id": skill_id})
                mcp_latencies.append((time.perf_counter() - started) * 1000)
                text_blocks = [item.text for item in result.content if getattr(item, "type", None) == "text"]
                matching &= bool(text_blocks) and text_blocks[0] == expected
    def stats(values):
        return {"median_ms": round(statistics.median(values), 3),
                "p95_ms": round(sorted(values)[int(len(values)*.95)-1], 3),
                "mean_ms": round(statistics.mean(values), 3)}
    summary = {
        "experiment": "P4B-MCP-001", "transport": "local stdio subprocess", "n_calls_each": 40,
        "direct": stats(direct), "mcp_call": stats(mcp_latencies),
        "mcp_process_startup_ms": round(startup_ms, 3),
        "direct_output_matches_expected": direct_ok, "mcp_output_matches_expected": matching,
        "exposed_tools": names, "input_fields": ["skill_id"],
        "sensitive_user_data_sent": False,
        "limitations": ["One local read-only operation and one warm server process; latency is machine-specific.",
                        "This measures protocol overhead and surface, not a production multi-server deployment."]}
    out = ROOT / "backend" / "evaluate" / "benchmark" / "results" / "phase4b" / "mcp"
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__": asyncio.run(main())
