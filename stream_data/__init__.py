"""流式数据包。

提供严格因果的 CausalStream 数据划分、轮次重组，以及 IID / Label Shift /
Covariate Shift 分布变化场景。
"""
from .causal_stream import CausalStream, RoundBatch, regroup_stream_rounds
from .stream_scenarios import (allocate_round_counts, apply_covariate_shift,
                               covariate_levels, label_shift_blocks,
                               round_weights)

__all__ = [
    "CausalStream",
    "RoundBatch",
    "regroup_stream_rounds",
    "label_shift_blocks",
    "round_weights",
    "allocate_round_counts",
    "covariate_levels",
    "apply_covariate_shift",
]
