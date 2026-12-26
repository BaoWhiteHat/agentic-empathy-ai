"""Use the stronger ranker for histories larger than its shortlist."""
from agent.cached_listwise_memory_v3 import CachedOwnerListwiseV3


class AdaptiveMemorySelectorV3(CachedOwnerListwiseV3):
    SHORTLIST_SIZE = 20

    def should_rank(self, records):
        return len(records) > self.SHORTLIST_SIZE
