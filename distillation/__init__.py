"""蒸馏与代表集构建包。

包含流式分布匹配（StreamingDM）、KIP 核岭回归代表集、ExStream/KMeans/GCR
代表集、Margin Matching 与 Moment Calibration 等实现。
"""
from .kip import KIPDistiller, krr_scores, median_sqdist
from .margin_matching import MarginQuantileMatcher
from .moment_calibration import (moment_calibration,
                                 streaming_moment_calibrate)
from .online_coreset import (ExStreamCoreset, GCRCoreset, OnlineKMeans,
                             build_coreset, coreset_from_state_dict)
from .streaming_dm import StreamingDM

__all__ = [
    "StreamingDM",
    "KIPDistiller",
    "krr_scores",
    "median_sqdist",
    "ExStreamCoreset",
    "OnlineKMeans",
    "GCRCoreset",
    "build_coreset",
    "coreset_from_state_dict",
    "MarginQuantileMatcher",
    "moment_calibration",
    "streaming_moment_calibrate",
]
