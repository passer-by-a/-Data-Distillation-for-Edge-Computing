# 边缘 VAE 流式蒸馏

严格因果数据流下的 Online VAE + 双层记忆 + 跨版本特征对齐 + 代表集蒸馏。
主线方法为 **DM-Multi / KIP / ExStream**，外加原图直传基线 **Raw upload**。

- **80 轮**流式协议（代表预算 490、每 2 轮一次在线更新、云端 MLP 每轮 10 epoch）。
- Base 只用于离线训练初始 VAE；边缘记忆彻底空初始化，r0 用首轮流式数据重建。
- 协议细节、结果表与复现命令见 `vae_streaming/README.md`。

## 目录

| 路径 | 用途 |
| --- | --- |
| `vae_streaming/` | 全部代码：数据流、Online VAE、记忆、蒸馏、云端与实验脚本 |
| `vae_streaming/models/edge_vae.py` | EdgeVAE（16×8×8 = 1024 维潜空间）模型定义 |
| `data.py` | CIFAR-10/100 固定划分 |
| `common.py` | 设备、随机种子、指标 |
| `random_feature.py` | DM 随机特征映射 |

## 快速开始

```bash
# 单元测试
python -m pytest vae_streaming/tests -q

# CIFAR-10：80 轮监督流式，主线三方法 × 3 种子（彻底空初始化）
python -m vae_streaming.experiments.run_iid \
  --config vae_streaming/configs/cifar10_supervised_multi80_u2.yaml \
  --methods dm_multi,kip,exstream \
  --seeds 42,43,44 --rounds 80 --no-init-fit --tag hist490ep10_noinit

# 原图直传基线（小 ResNet，每轮 10 epoch）
python -m vae_streaming.experiments.run_raw_upload \
  --config vae_streaming/configs/cifar10_supervised_multi80_u2.yaml \
  --seeds 42,43,44 --rounds 80 --no-init-fit --tag raw_resnet_ep10_noinit

# CIFAR-100 使用 cifar100_supervised_multi80_u2.yaml（其余参数相同）
```

## 文档

- `vae_streaming/README.md`：流式协议、模块、复现命令、结果与已知限制
- 主表：`vae_streaming/results/{cifar10,cifar100}/main_table_multi_seed.md`
- 图：`vae_streaming/figures/`

## 不入库内容

`data/`、`checkpoints/`、`pt/`、`logs/`、`results/`、`figures/`
及各类 `__pycache__` 均通过 `.gitignore` 排除。
