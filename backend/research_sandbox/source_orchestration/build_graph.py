"""Build the isolated orchestration graph from the frozen study graph."""
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
source = (ROOT / "backend/research_sandbox/router_memory_repair/candidate_graph.py").read_text(encoding="utf8")
start = source.index("        async def preactivate(")
end = source.index("        async def source_worker(", start)
source = source[:start] + '''        async def preactivate(state: RuntimeState):
            from orchestrator import plan
            return await plan(self, state)

        async def discover(state: RuntimeState):
            from orchestrator import supplement
            return await supplement(self, state)

        def dispatch_supplement(state: RuntimeState):
            if (state.get("source_plan") or {}).get("supplement_source") in ("knowledge", "memory", "profile"):
                return "supplement_worker"
            return "route_context"

        async def supplement_worker(state: RuntimeState):
            source = state["source_plan"]["supplement_source"]
            return await source_worker({"source_task": {
                "source": "ocean" if source == "profile" else source,
                "user_id": state.get("user_id", ""), "message": state.get("message", ""),
                "emotion": state.get("emotion", "neutral")}})

        def dispatch_sources(state: RuntimeState):
            plan = state.get("source_plan") or {}
            jobs = []
            for key, worker in (("knowledge", "knowledge"), ("memory", "memory"), ("profile", "ocean")):
                if plan.get(key):
                    jobs.append(Send("source_worker", {"source_task": {
                        "source": worker, "user_id": state.get("user_id", ""),
                        "message": state.get("message", ""), "emotion": state.get("emotion", "neutral")}}))
            return jobs or "discover"

''' + source[end:]
(HERE / "orchestration_graph.py").write_text(source, encoding="utf8")
