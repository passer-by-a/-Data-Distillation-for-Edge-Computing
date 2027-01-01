"""IID 数据流实验入口。

默认使用 80 轮主配置与主线三方法（DM-Multi / KIP / ExStream）：

    python -m experiments.run_iid \
        --config configs/cifar10_supervised_multi80_u2.yaml \
        --methods dm_multi,kip,exstream --seeds 42,43,44 \
        --rounds 80 --no-init-fit --tag hist490ep10_noinit

不传 --methods 时默认运行 dm_multi,kip,exstream；不传 --config 时默认使用
cifar10_supervised_multi80_u2.yaml。
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments.cli import run_cli  # noqa: E402


if __name__ == "__main__":
    run_cli("iid", ["dm_multi", "kip", "exstream"])
