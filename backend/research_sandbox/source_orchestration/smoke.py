"""Unscored graph integration checks on isolated owner fixtures."""
import asyncio
import json
import os
import sys
import uuid
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE),str(ROOT/"backend/research_sandbox/router_memory_repair"),str(ROOT),str(ROOT/"backend")]
os.environ.setdefault("TIKTOKEN_CACHE_DIR",str(ROOT/"tmp/router_pilot_token_cache"))
from soulmate_runtime.experiments.common import setup_env,local_memory,knowledge,system,seed,clean
from soulmate_runtime.runtime import Runtime,make_gateway
from soulmate_runtime.config import GRAPH_POLICY
from agent.safety_v3 import Decision
from agent.style_profile_v3 import set_style_profile
from orchestration_graph import DiscoveryGraph
setup_env()
gateway=make_gateway(GRAPH_POLICY)
gateway.client=gateway.client.with_options(max_retries=0)
memory=local_memory()
base=system(knowledge(gateway,ROOT/"backend/chroma_db_b2_revised"),memory)
prefix="lunaexp_orchsmoke_"+uuid.uuid4().hex+"_"
results=[]
try:
    for i,message in enumerate(("What is 6 times 7?","Draft a brief note using my pickup arrangement and preferred format.")):
        uid=prefix+str(i)
        try:
            if i:
                seed(memory,uid,[("Pickup is at the east entrance.","")],gateway)
                set_style_profile(memory,uid,{},True,{"format":"steps"})
            runtime=Runtime(base,gateway)
            runtime.graph=DiscoveryGraph(system=base,gateway=gateway,safety=runtime.safety,
                dialogue=runtime.dialogue,controls=runtime.engine)
            response,route,state=asyncio.run(runtime.process_brain_agentic(message,uid,"neutral",
                precomputed_safety=Decision("normal_support","benign integration fixture"),
                persist_turn=False,save_ai_response=False,capture_evaluation_context=True,
                configuration={"mode":"execution_discovery_v1"}))
            events=route["runtime_trace"]
            plan=next(e for e in events if e.get("event")=="orchestration_plan")
            extra=next(e for e in events if e.get("event")=="orchestration_supplement")
            workers=[e["agent"] for e in events if e.get("event")=="agent" and e.get("agent") in ("memory","knowledge","ocean")]
            expected=set(plan["sources"])
            if extra["source"]!="none":expected.add(extra["source"])
            assert set(workers)=={"ocean" if s=="profile" else s for s in expected}
            results.append({"plan":plan["sources"],"supplement":extra["source"],"workers":workers,
                            "response_present":bool(response),"errors":route["errors_and_fallbacks"]})
        finally:clean(memory,uid,prefix)
finally:memory.close()
(ROOT/"docs/revision/source_orchestration/graph_smoke.json").write_text(json.dumps(results,indent=2),encoding="utf8")
print(json.dumps(results,indent=2))
