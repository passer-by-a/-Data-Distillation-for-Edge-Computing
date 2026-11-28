"""IID 数据流实验入口

python -m vae_streaming.experiments.run_iid \
    --config vae_streaming/configs/cifar100_supervised_multi80_u2.yaml \
    --methods dm,exstream,online_reservoir --seeds 42,43,44 \
    --rounds 80 --tag sup80v2

不传 --methods 时，VAE 默认跑 online_kmeans,online_moment,dm；
pixel 默认只跑 dm,exstream,online_reservoir。
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vae_streaming.experiments.cli import run_cli  # noqa: E402


if __name__ == "__main__":
    run_cli("iid", ["online_kmeans", "online_moment", "dm"])
