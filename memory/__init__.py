"""记忆包。

提供固定预算代表集、类平衡 Reservoir Replay、按类配额分配与版本锁定流式统计量。
"""
from .quotas import allocate_quotas
from .replay_buffer import ClassBalancedReservoir, FeatureReservoir
from .representative_memory import (RepresentativeMemory,
                                    initialize_representatives)
from .running_statistics import StreamingStatistics

__all__ = [
    "allocate_quotas",
    "ClassBalancedReservoir",
    "FeatureReservoir",
    "RepresentativeMemory",
    "initialize_representatives",
    "StreamingStatistics",
]
