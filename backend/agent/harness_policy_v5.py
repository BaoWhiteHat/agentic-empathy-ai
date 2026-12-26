"""Bounded, declarative SoulMate harness policies for research.

The policy surface cannot edit safety, privacy, model credentials or Memory.
"""
from dataclasses import dataclass

SKILLS = {
    'grounding': 'Check that the response acknowledges the specific situation and avoids unsupported personal assumptions.',
    'temporal': 'When prior facts matter, use their dates and the latest explicit correction. State uncertainty about unresolved conflicts.',
    'preference': 'Follow the user’s current communication request. Offer advice only when it fits their request.',
}


@dataclass(frozen=True)
class HarnessPolicy:
    name: str
    plan: bool = False
    coordinated_context: bool = False
    review: str = 'none'
    skills: tuple[str, ...] = ()

    def __post_init__(self):
        if self.review not in ('none', 'always', 'conditional') or not set(self.skills) <= set(SKILLS):
            raise ValueError('Unsupported harness policy')
        if self.coordinated_context and not self.plan:
            raise ValueError('Semantic context selection requires a plan')
        if self.review == 'conditional' and not self.plan:
            raise ValueError('Conditional review requires a plan')


ALL_SKILLS = ('grounding', 'temporal', 'preference')
POLICIES = (
    HarnessPolicy('fixed_full'),
    HarnessPolicy('fixed_review', review='always', skills=ALL_SKILLS),
    HarnessPolicy('action_fixed_review', plan=True, review='always', skills=ALL_SKILLS),
    HarnessPolicy('coordinated_no_review', plan=True, coordinated_context=True, skills=ALL_SKILLS),
    HarnessPolicy('coordinated_review', plan=True, coordinated_context=True, review='always', skills=ALL_SKILLS),
    HarnessPolicy('coordinated_conditional', plan=True, coordinated_context=True, review='conditional', skills=ALL_SKILLS),
)


def should_review(policy, plan):
    if policy.review == 'always': return True
    if policy.review == 'none': return False
    return bool(plan and (plan.action in ('plan', 'recall', 'clarify') or plan.prior_context == 'needed'))


def skill_guidance(names):
    return '\n'.join(SKILLS[name] for name in names)
