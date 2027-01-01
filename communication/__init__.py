"""通信包。

提供 INT8 非对称量化/反量化、Full/Patch 同步消息构造、消息字节统计与通信账本。
"""
from .payload_accounting import (CommunicationLedger, build_sync_message,
                                 message_size, select_patch_indices)
from .quantization import Quantizer, decode_features, encode_features, roundtrip_error

__all__ = [
    "Quantizer",
    "encode_features",
    "decode_features",
    "roundtrip_error",
    "select_patch_indices",
    "build_sync_message",
    "message_size",
    "CommunicationLedger",
]
