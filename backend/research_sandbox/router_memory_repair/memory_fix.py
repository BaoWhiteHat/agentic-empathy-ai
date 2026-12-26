"""Bounded preservation of adjacent explicit updates in owner-scoped Memory."""
import re
from agent.context_evidence_v3 import format_memory, token_count

_UPDATE = re.compile(
    r"\b(?:correction|correcting|actually|instead|no longer|"
    r"now (?:need|have|must|can|will|should|prefer|leave|start|finish)|"
    r"changed (?:my|the|our)|updated? (?:my|the|our))\b", re.I)
_CONFLICT = re.compile(
    r"\b(?:conflicting|unresolved|not (?:yet )?confirmed|"
    r"also (?:told|said|heard)|not sure which|unclear which)\b", re.I)


def preserve_updates(records, selected, *, limit=10, token_budget=1200):
    """Keep selected evidence; add adjacent marked updates when space permits.

    Records must already be owner scoped. A marker is not proof of replacement.
    Keep the earlier turn and any conflicting turn for the dialogue model to assess.
    """
    result = list(selected)
    if not result:
        return result
    ordered = sorted(records, key=lambda r: float(r.get("time") or 0))
    ids = {r.get("record_id") for r in result}
    anchors = set(ids)
    for previous, row in zip(ordered, ordered[1:]):
        if previous.get("record_id") not in anchors or row.get("record_id") in ids:
            continue
        text = row.get("input") or ""
        if not (_UPDATE.search(text) or _CONFLICT.search(text)):
            continue
        proposed = result + [dict(row)]
        if len(proposed) <= limit and token_count(format_memory(proposed)) <= token_budget:
            result = proposed
            ids.add(row.get("record_id"))
    return result
