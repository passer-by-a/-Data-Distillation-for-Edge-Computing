"""云端训练包。

提供云端分类头（线性 / MLP / 小 ResNet）、增量云端学习器、多分支云端学习器，
以及用于 Full/Patch 同步消息的状态同步工具。
"""
from .heads import (LinearCloud, MLPCloud, SmallResNet, build_cloud,
                    evaluate_cloud_classifier)
from .incremental_trainer import IncrementalCloudLearner
from .multi_branch import MultiBranchCloudLearner
from .state_sync import CloudState, apply_sync_message

__all__ = [
    "LinearCloud",
    "MLPCloud",
    "SmallResNet",
    "build_cloud",
    "evaluate_cloud_classifier",
    "IncrementalCloudLearner",
    "MultiBranchCloudLearner",
    "CloudState",
    "apply_sync_message",
]
