"""Reuse identical per-case rankings across paired routing arms."""
import copy
import json

from agent.listwise_memory_v3 import ListwiseMemorySelectorV3


class CachedListwise(ListwiseMemorySelectorV3):
    def __init__(self, client):
        super().__init__(client)
        self.cache = {}

    def select(self, query, rows, **kwargs):
        key = json.dumps([query, rows, kwargs], sort_keys=True, ensure_ascii=False)
        if key not in self.cache:
            self.cache[key] = super().select(query, rows, **kwargs)
        return copy.deepcopy(self.cache[key])
