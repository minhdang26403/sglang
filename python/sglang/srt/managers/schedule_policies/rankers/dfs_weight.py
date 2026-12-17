"""Depth-first search weighting over the prefix tree."""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Set

from sglang.srt.managers.schedule_policies.rankers.base import BaseRanker, QueueMatch

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache


class DfsWeightRanker(BaseRanker):
    match_plan = QueueMatch()

    def __init__(self, tree_cache: BasePrefixCache):
        self.tree_cache = tree_cache

    def sort(
        self,
        waiting_queue: List[Req],
        temporary_deprioritized: Set[int],
        *,
        processed_tokens: int = 0,
        running_reqs: Optional[List[Req]] = None,
    ) -> None:
        # `DFS_WEIGHT` is designed to solve a fundamental flaw of greedy prefix matching
        # (LPM): cache thrashing caused by branch ping-ponging. Instead of sorting
        # requests strictly by the number of matched tokens in isolation, `DFS_WEIGHT`
        # schedules requests by traversing the Radix tree depth-first, always choosing
        # the branch that serves the largest cluster of waiting requests.
        order = self.tree_cache.dfs_weight_order(
            [req.last_node for req in waiting_queue]
        )
        waiting_queue[:] = [waiting_queue[index] for index in order]
