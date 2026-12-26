"""Small optional evidence-use policy for the canonical Dialogue agent."""
from __future__ import annotations


class EvidenceAwareDialogueHarness:
    """Add a bounded evidence/clarification policy without extra model calls."""

    POLICY = (
        "Use the smallest relevant evidence for this message; unrelated or repeated "
        "history does not make a claim more reliable. Apply a clearly dated, explicit "
        "correction over the older statement. If materially conflicting evidence remains, "
        "say what you cannot tell and ask one neutral, specific question. If a needed "
        "detail is absent, do not guess: give what help you can and ask one focused "
        "question only if the answer would materially change your response. Otherwise "
        "answer directly, without asking the user to repeat clear evidence."
    )

    def apply(self, prompt: str) -> str:
        marker = "\nCurrent message: "
        boundary = prompt.rfind(marker)
        section = "\n\nEvidence-use check:\n" + self.POLICY
        if boundary < 0:
            return prompt + section
        return prompt[:boundary] + section + prompt[boundary:]
