"""Create an isolated graph fork with a reviewable diff; never edit runtime defaults."""
from pathlib import Path
import difflib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
source = ROOT / 'backend/soulmate_runtime/graph.py'
original = source.read_text(encoding='utf-8')
code = original
for name in ('config', 'preactivation', 'contracts', 'safety'):
    code = code.replace(f'from .{name} import', f'from soulmate_runtime.{name} import')
code = code.replace('from .harnesses.', 'from soulmate_runtime.harnesses.')
code = code.replace('class SoulMateGraph:', 'class DiscoveryGraph:')
start = code.index('        async def preactivate(')
end = code.index('        def dispatch_sources(', start)
code = code[:start] + '''        async def preactivate(state: RuntimeState) -> dict[str, Any]:
            from coordinator import initial_plan
            started = time.perf_counter()
            plan = initial_plan(state.get("message", ""))
            return {"source_plan": plan, "trace_events": [{"event": "primary_plan",
                **plan, "latency_ms": (time.perf_counter()-started)*1000}]}

        async def discover(state: RuntimeState) -> dict[str, Any]:
            from coordinator import discover_supplement
            return await discover_supplement(self, state)

        def dispatch_supplement(state: RuntimeState):
            if (state.get("source_plan") or {}).get("knowledge", True):
                return "supplement_worker"
            return "route_context"

        async def supplement_worker(state: RuntimeState):
            return await source_worker({"source_task": {"source": "knowledge",
                "message": state.get("message", ""), "emotion": state.get("emotion", "neutral")}})

''' + code[end:]
# Candidate Knowledge is deferred; primary dispatch may contain Memory/profile.
code = code.replace('if plan.get("knowledge", True) and getattr(self.system, "knowledge", None) is not None:',
                    'if False:  # Knowledge is dispatched only after evidence discovery')
code = code.replace('return "route_context"\n            return jobs', 'return "discover"\n            return jobs')
code = code.replace('query_embedding = knowledge.get("query_embedding")',
                    'query_embedding = knowledge.get("query_embedding")\n            if query_embedding is None:\n                query_embedding = retrieval.get("memory", {}).get("query_embedding")')
code = code.replace('embedding_source = "knowledge" if query_embedding is not None else "unavailable"',
                    'embedding_source = ("knowledge" if knowledge.get("query_embedding") is not None else\n                                "memory_discovery" if query_embedding is not None else "unavailable")')
# Do not fetch semantic records for a Memory worker that was explicitly skipped.
code = code.replace('if memory is not None and getattr(memory, "driver", None) is not None and query_embedding is not None:',
                    'if records and memory is not None and getattr(memory, "driver", None) is not None and query_embedding is not None:')
code = code.replace('inner.add_node("source_worker", source_worker)',
                    'inner.add_node("source_worker", source_worker)\n        inner.add_node("discover", discover)\n        inner.add_node("supplement_worker", supplement_worker)')
code = code.replace('{"route_context": "route_context", "source_worker": "source_worker"})',
                    '{"discover": "discover", "source_worker": "source_worker"})')
code = code.replace('inner.add_edge("source_worker", "route_context")',
                    'inner.add_edge("source_worker", "discover")\n        inner.add_conditional_edges("discover", dispatch_supplement)\n        inner.add_edge("supplement_worker", "route_context")')
code = code.replace('return SoulMateGraph(system=system', 'return DiscoveryGraph(system=system')
(HERE / 'candidate_graph.py').write_text(code, encoding='utf-8')
(HERE / 'candidate_graph.diff').write_text(''.join(difflib.unified_diff(
    original.splitlines(True), code.splitlines(True), fromfile=str(source), tofile='candidate_graph.py')), encoding='utf-8')
print('Isolated candidate graph created; production source unchanged.')
