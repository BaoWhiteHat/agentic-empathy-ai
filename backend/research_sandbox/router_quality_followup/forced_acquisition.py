from coordinator import initial_plan, discover_supplement as original
async def discover_supplement(graph, state):
    result = await original(graph, state)
    result["source_plan"]["knowledge"] = True
    result["source_plan"]["supplement_steps"] = 1
    event = result["trace_events"][0]
    event["original_knowledge_planned"] = event["knowledge_planned"]
    event["knowledge_planned"] = True
    event["forced_control"] = True
    return result
