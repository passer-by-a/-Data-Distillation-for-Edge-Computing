#!/usr/bin/env bash
# 复现论文新增实验。已有同协议结果（DM-Multi/KIP 主结果）不重跑。
set -euo pipefail
cd "$(dirname "$0")/../.."

for ds in cifar10 cifar100; do
  cfg="vae_streaming/configs/${ds}_supervised_multi80_u2.yaml"

  # 主结果：ExStream 修复 r0 重复计数后重跑（其余两方法复用旧结果）
  python -m vae_streaming.experiments.run_iid --config "$cfg" \
    --methods exstream --seeds 42,43,44 --rounds 80 --no-init-fit \
    --tag hist490ep10_noinit_exfix

  # 机制消融（full 复用主结果）
  python -m vae_streaming.experiments.run_iid --config "$cfg" \
    --methods dm_multi --seeds 42,43,44 --rounds 80 --no-init-fit \
    --freeze-vae --tag ablate_frozen
  python -m vae_streaming.experiments.run_iid --config "$cfg" \
    --methods dm_multi --seeds 42,43,44 --rounds 80 --no-init-fit \
    --no-alignment --tag ablate_noalign
  python -m vae_streaming.experiments.run_iid --config "$cfg" \
    --methods dm_multi --seeds 42,43,44 --rounds 80 --no-init-fit \
    --rep-history current --tag ablate_current

  # 代表预算（M=490 复用主结果）
  python -m vae_streaming.experiments.run_iid --config "$cfg" \
    --methods dm_multi --seeds 42,43,44 --rounds 80 --no-init-fit \
    --budget 245 --tag budget245
  python -m vae_streaming.experiments.run_iid --config "$cfg" \
    --methods dm_multi --seeds 42,43,44 --rounds 80 --no-init-fit \
    --budget 980 --tag budget980

  # 原图直传：无 Base 与带 Base（Base 训练 30 epoch，为 VAE Base 的 epoch 数）
  python -m vae_streaming.experiments.run_raw_upload --config "$cfg" \
    --seeds 42,43,44 --rounds 80 --no-init-fit --tag direct_upload_no_base --quiet
  python -m vae_streaming.experiments.run_raw_upload --config "$cfg" \
    --seeds 42,43,44 --rounds 80 --base-epochs 30 --tag direct_upload_base --quiet
done
