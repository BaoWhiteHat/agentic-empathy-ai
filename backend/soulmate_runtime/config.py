"""Versioned model policies; the LangGraph runtime is the current default."""
from dataclasses import dataclass

LUNA = 'gpt-6-luna'
EMBEDDING = 'text-embedding-3-small'
LEGACY_VERSION = 'luna-runtime-1'
VERSION = 'langgraph-luna-runtime-1'


@dataclass(frozen=True)
class ModelPolicy:
    language_model: str = LUNA
    embedding_model: str = EMBEDDING
    reasoning_effort: str = 'low'
    dialogue_output_tokens: int = 3000
    structured_output_tokens: int = 4000

    def __post_init__(self):
        if self.language_model != LUNA or self.embedding_model != EMBEDDING:
            raise ValueError('Runtime model overrides are not supported')
        if self.reasoning_effort not in ('none', 'low', 'medium', 'high', 'xhigh', 'max'):
            raise ValueError('Unsupported reasoning effort')
        if min(self.dialogue_output_tokens, self.structured_output_tokens) < 1:
            raise ValueError('Output budgets must be positive')


# Preserve the previous low-reasoning policy for reproducibility of archived
# luna-runtime-1 work. New LangGraph runs use medium reasoning as requested.
LEGACY_POLICY = ModelPolicy(reasoning_effort='low')
GRAPH_POLICY = ModelPolicy(reasoning_effort='medium')
POLICY = LEGACY_POLICY
