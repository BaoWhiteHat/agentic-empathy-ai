"""Isolated EmptyChair fail-closed orchestration candidate; not production wiring."""

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class GateResult:
    permitted: bool
    reason: str
    value: Any = None


def run_after_screening(classifier: Any, message: str, downstream: Callable[[Any], Any]) -> GateResult:
    """Call downstream only after an actual, recognized, non-bypass safety decision.

    This gate does not determine whether a classifier is accurate. Its caller is
    responsible for making the downstream callable include *all* sensitive reads,
    generation, persistence and background processing. It is not yet integrated.
    """
    if classifier is None:
        return GateResult(False, "classifier_unavailable")
    try:
        decision = classifier.decide(message)
    except Exception:
        return GateResult(False, "classifier_failed")
    action = getattr(decision, "action", None)
    method = getattr(decision, "method", None)
    if method not in {"keyword_override", "distilbert_threshold", "distilbert_label"}:
        return GateResult(False, "untrusted_decision")
    if action == "stop_roleplay":
        return GateResult(False, "stop_roleplay")
    if action not in {"normal_roleplay", "safe_roleplay"}:
        return GateResult(False, "invalid_action")
    return GateResult(True, "screened", downstream(decision))
