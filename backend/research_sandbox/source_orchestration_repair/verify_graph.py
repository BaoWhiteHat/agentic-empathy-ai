"""Unscored integration verification against real owner-scoped stores and embeddings."""
import asyncio
import itertools
import json
import uuid
from types import SimpleNamespace
from unittest.mock import patch
import run_pilot as study
import orchestrator
from memory_audit import track_embeddings, digest
from agent.safety_v3 import Decision

def main():
    study.setup_env()
    gateway=study.make_gateway(study.GRAPH_POLICY)
    gateway.client=gateway.client.with_options(max_retries=0)
    events=track_embeddings(gateway)
    memory=study.local_memory()
    base=study.system(study.knowledge(gateway,study.ROOT/"backend/chroma_db_b2_revised"),memory)
    prefix="lunaexp_orchverify_"+uuid.uuid4().hex+"_"
    uid=prefix+"owner";foreign=prefix+"foreign";conflict=prefix+"conflict"
    results=[]
    def execute(graph,user,message,initial=None,extra="none",restricted=False):
        async def decisions(g,prompt,payload,schema):
            if prompt==orchestrator.INITIAL_PROMPT:
                return {"sources":list(initial or []),"reason":"controlled functional fixture"}
            return {"source":extra,"reason":"controlled functional fixture"}
        runtime=study.Runtime(base,gateway)
        runtime.engine.memory_selector=study.AdaptiveRankerGateV3(gateway)
        runtime.engine.router=study.FixedFullContextRouterV3()
        runtime.dialogue.invoke=lambda prompt: SimpleNamespace(content="Functional fixture response.")
        runtime.graph=graph(system=base,gateway=gateway,safety=runtime.safety,
                            dialogue=runtime.dialogue,controls=runtime.engine)
        events.clear()
        with patch.object(orchestrator,"ask",side_effect=decisions):
            response,route,state=asyncio.run(runtime.process_brain_agentic(message,user,"neutral",
                precomputed_safety=Decision("high_distress" if restricted else "normal_support","fixture"),
                persist_turn=False,save_ai_response=False,capture_evaluation_context=True,
                configuration={"mode":"execution_discovery_v1" if graph!=study.FullGraph else "runtime_default"}))
        audit=route.get("operational_metrics",{}).get("memory_audit",{})
        workers=[e["agent"] for e in route["runtime_trace"] if e.get("event")=="agent"
                 and e.get("agent") in ("memory","knowledge","ocean")]
        if audit.get("candidates"):
            expected=digest(f"{message.strip() or 'User is silent'} (Emotion: neutral)")
            assert any(e["input_sha256"]==expected and e["model"]==study.GRAPH_POLICY.embedding_model
                and any(v["sha256"]==audit["embedding_sha256"] and
                        v["dimensions"]==audit["embedding_dimensions"] for v in e["vectors"]) for e in events)
        return {"workers":workers,"audit":audit,"embedding_events":list(events),
                "errors":route.get("errors_and_fallbacks",[]),
                "trace":[e for e in route["runtime_trace"] if e.get("event") in
                         ("orchestration_plan","orchestration_supplement","primary_plan","supplement_plan")]}
    try:
        study.seed(memory,uid,[("The pickup is at the west entrance.",""),
            ("I now need to use the east entrance for pickup.","")],gateway)
        study.seed(memory,foreign,[("The private code is violet.","")],gateway)
        study.seed(memory,conflict,[("The pickup is at 3 pm.",""),
            ("The desk also said 4 pm; I haven't resolved which is correct.","")],gateway)
        study.set_style_profile(memory,uid,{},True,{"format":"steps"})
        with memory.driver.session() as session:
            session.run("MATCH (u:User {id:$uid}) SET u.remote_memory_ranking_consent=false",uid=foreign).consume()
        message="What pickup arrangement should I use?"
        for n in range(4):
            for subset in itertools.combinations(orchestrator.SOURCES,n):
                r=execute(study.OrchestrationGraph,uid,message,subset)
                expected={"ocean" if x=="profile" else x for x in subset}
                assert set(r["workers"])==expected,(subset,r["workers"])
                if "memory" in subset:
                    assert r["audit"]["semantic_count"]==2
                    assert r["audit"]["embedding_source"]==("knowledge" if "knowledge" in subset else "memory_query")
                    assert len(r["embedding_events"])==1,subset
                results.append({"subset":list(subset),**r})
        extra=execute(study.OrchestrationGraph,uid,message,["knowledge"],"memory")
        assert set(extra["workers"])=={"knowledge","memory"}
        assert extra["audit"]["embedding_source"]=="knowledge" and len(extra["embedding_events"])==1
        extra_only=execute(study.OrchestrationGraph,uid,message,[],"memory")
        assert extra_only["workers"]==["memory"] and extra_only["audit"]["embedding_source"]=="memory_query"
        assert extra_only["audit"]["semantic_count"]==2
        results.extend([{"supplement":"memory after knowledge",**extra},{"supplement":"memory alone",**extra_only}])
        comparisons={}
        for label,owner in (("correction",uid),("conflict",conflict)):
            runs={}
            for arm,graph in (("A",study.FullGraph),("B",study.DiscoveryGraph),("D",study.OrchestrationGraph)):
                runs[arm]=execute(graph,owner,message,["memory"])
            ids=lambda x:set(x["audit"]["selected_after"])
            assert ids(runs["A"])==ids(runs["B"])==ids(runs["D"]),(label,runs)
            assert len(ids(runs["D"]))==2,(label,runs["D"])
            comparisons[label]=runs
        denied=execute(study.OrchestrationGraph,foreign,message,["memory","profile"])
        assert denied["workers"]==["memory"]
        assert all("west entrance" not in str(r) for r in denied["audit"]["candidates"])
        denied_metadata=orchestrator.metadata(SimpleNamespace(system=base),foreign,{})
        assert not denied_metadata["remote_memory"] and not denied_metadata["profile"]
        stranger=execute(study.OrchestrationGraph,prefix+"unknown",message,["memory","profile"])
        assert not stranger["workers"]
        restricted=execute(study.OrchestrationGraph,uid,message,["memory"],restricted=True)
        assert not restricted["workers"] and not restricted["trace"] and not restricted["embedding_events"]
        output={"subsets_and_supplements":results,"comparisons":comparisons,
                "unconsented":denied,"unknown_owner":stranger,"restricted":restricted,"passed":True}
        study.save(study.OUT/"graph_verification.json",output)
        print("PASS: 8 subsets, 2 supplementary paths, A/B/D correction and conflict, ownership, consent, Safety")
    finally:
        for owner in (uid,foreign,conflict,prefix+"unknown"):
            study.clean(memory,owner,prefix)
        memory.close()
if __name__=="__main__":main()
