"""Cross-benchmark cost and processing ledger; prices are explicit versioned inputs."""
from .core import usage


def estimate(call,rates):
    required=('currency','effective_date','source','input_per_million','cached_per_million',
              'output_per_million','embedding_per_million')
    if any(key not in rates for key in required):raise ValueError('Incomplete price provenance')
    cached=call.get('cached_input_tokens',0)
    if cached>call.get('input_tokens',0):raise ValueError('Invalid cached subset')
    return ((call.get('input_tokens',0)-cached)*rates['input_per_million']+
            cached*rates['cached_per_million']+call.get('output_tokens',0)*rates['output_per_million']+
            call.get('embedding_tokens',0)*rates['embedding_per_million'])/1_000_000


def analyze(runtime_calls,judge_calls,indexing_calls,elapsed_seconds):
    return {'runtime':usage(runtime_calls,elapsed_seconds),
            'external_judging':usage(judge_calls,0),'offline_indexing':usage(indexing_calls,0),
            'judging_and_indexing_latency':'separate job durations; not part of runtime end-to-end latency',
            'logical_processing_tokens':sum(c.get('input_tokens',0)+c.get('output_tokens',0)+c.get('embedding_tokens',0) for c in runtime_calls),
            'billed_usage':'provider leaf requests; cached input and reasoning output remain subsets',
            'missing_cost_policy':'null when price snapshot or provider billing data unavailable'}
