# Feature-Aligned Streaming Data Distillation for Edge--Cloud Learning

严格因果数据流下的在线 VAE、双层记忆、跨版本特征对齐与代表集蒸馏实验代码。

本仓库主要说明**如何运行代码**、**主要参数**以及**每个 Python 文件的作用**。
`paper_results/` 是本地实验归档目录，不纳入 Git 版本控制。

---

## 1. 环境与数据

### 环境依赖

- Python 3.10+（实验环境 Python 3.12）
- PyTorch（训练建议 CUDA，CPU 可运行单元测试）
- NumPy、SciPy、scikit-learn、threadpoolctl、Matplotlib、PyYAML、torchvision

### 数据准备

CIFAR-10 / CIFAR-100 默认从 `data/` 读取，首次运行 `data.py` 时会通过
`torchvision.datasets` 自动下载到 `data/`。

固定划分规则（见 `data.py`）：

- 50,000 张训练图按 `RandomState(42).permutation` 打乱；
- 前 2% 作为验证集（1,000 张），其余 49,000 张作为训练池；
- 测试集 10,000 张；
- 图像以 uint8 保存，模型输入前转换到 `[-1, 1]`。

---

## 2. 快速开始

### 运行单元测试

```bash
python -m pytest -q tests
```

如果机器 CPU 核心很多、PyTorch/OpenMP 线程抢占明显，可临时限制线程数：
`OMP_NUM_THREADS=4 python -m pytest -q tests`（只是运行环境变量，不是必须）。

### 运行 IID 主实验

CIFAR-10：

```bash
python -m experiments.run_iid \
  --config configs/cifar10_supervised_multi80_u2.yaml \
  --methods dm_multi,kip,exstream \
  --seeds 42,43,44 --rounds 80 --no-init-fit \
  --tag hist490ep10_noinit
```

CIFAR-100：

```bash
python -m experiments.run_iid \
  --config configs/cifar100_supervised_multi80_u2.yaml \
  --methods dm_multi,kip,exstream \
  --seeds 42,43,44 --rounds 80 --no-init-fit \
  --tag hist490ep10_noinit
```

不传 `--methods` 时默认运行 `dm_multi,kip,exstream`；不传 `--config` 时默认使用
`configs/cifar10_supervised_multi80_u2.yaml`。

### 运行图像直传基线

```bash
python -m experiments.run_raw_upload \
  --config configs/cifar10_supervised_multi80_u2.yaml \
  --seeds 42,43,44 --rounds 80 \
  --head resnet --epochs-per-round 10 --base-epochs 30 \
  --no-init-fit --tag direct_upload_base
```

### 运行分布变化场景

```bash
# Label Shift
python -m experiments.run_label_shift \
  --config configs/cifar100_supervised_multi80_u2.yaml \
  --seeds 42 --rounds 80 --no-init-fit

# Covariate Shift
python -m experiments.run_covariate_shift \
  --config configs/cifar100_supervised_multi80_u2.yaml \
  --seeds 42 --rounds 80 --no-init-fit
```

### 断点续跑

```bash
# 跑 2 轮后保存断点并退出
python -m experiments.run_iid ... --stop-after 2

# 从断点继续
python -m experiments.run_iid ... --resume
```

### 快速汇总结果

```bash
python -m experiments.make_report \
  --dataset cifar10 --rounds 80 --tag _hist490ep10_noinit \
  --out results/cifar10/main_table.md
```

### Python API 调用

```python
from config_utils import load_config
from experiments.engine import run_method

cfg = load_config("configs/cifar10_supervised_multi80_u2.yaml")
result = run_method(cfg, "dm_multi", seed=42, verbose=True)
```

---

## 3. 主要参数

### 3.1 配置文件参数

主配置：

- `configs/cifar10_supervised_multi80_u2.yaml`
- `configs/cifar100_supervised_multi80_u2.yaml`

`configs/` 仅保留 CIFAR-10 / CIFAR-100 两个主配置；消融与预算差异通过命令行参数覆盖，或使用独立配置另行管理。

| 配置段 | 参数 | 默认/主配置值 | 作用 |
|---|---|---|---|
| 顶层 | `dataset` | `cifar10` / `cifar100` | 数据集名称 |
| 顶层 | `num_classes` | 10 / 100 | 类别数 |
| 顶层 | `val_ratio` | 0.02 | 验证集比例（1,000 张） |
| 顶层 | `feature_dim` | 1024 | VAE 特征维度（16×8×8） |
| 顶层 | `latent_dim` | 16 | VAE 隐变量维度 |
| `stream` | `scenario` | `iid` | 数据流场景：`iid` / `label_shift` / `covariate_shift` |
| `stream` | `initial_fraction` | 0.20 | Initial Base 占训练池比例 |
| `stream` | `num_rounds` | 80 | 流式轮数 |
| `stream` | `shuffle_seed` | 42 | 数据流固定打乱种子 |
| `stream` | `class_quota` | 未设置 | IID 每类每轮固定样本数（可选） |
| `stream` | `history_mode` | 默认 full | `full`=累计全部历史；`replay`=固定预算 replay+current |
| `stream` | `rep_history` | 默认 full | `full`=跨轮保留代表；`current`=每轮仅当前批次重建代表 |
| `vae` | `online_update` | `true` | 是否做在线 VAE 更新 |
| `vae` | `initial_epochs` | 30 | Base 初始 VAE 训练 epoch |
| `vae` | `steps_per_round` | 150 | 每次在线 VAE 更新步数 |
| `vae` | `update_every_rounds` | 2 | 每多少轮流式数据更新一次 VAE（80 轮→40 次） |
| `vae` | `batch_size` | 128 | VAE 训练 batch |
| `vae` | `lr` / `online_lr` | 1e-3 / 1e-3 | Base / 在线 VAE 学习率 |
| `vae` | `beta` | 1e-4 | KL 权重 |
| `vae` | `cls_lambda` / `online_cls_lambda` | 0.1 / 0.1 | VAE 分类辅助损失权重 |
| `vae` | `replay_enabled` | `true` | 是否启用类平衡 Replay |
| `vae` | `replay_ratio` | 0.25 | 每次更新中 Replay 样本比例 |
| `vae` | `stability_enabled` | `false` | 是否启用稳定性约束 |
| `vae` | `augment` | `true` | 在线训练是否使用数据增强 |
| `memory` | `replay_strategy` | `class_balanced` | Replay 采样策略 |
| `memory` | `raw_replay_capacity` | 1000 | Replay 容量 |
| `memory` | `representative_budget` | 490 | 代表集固定预算 M |
| `memory` | `representative_init` | `kmeans` | r0 代表初始化方式 |
| `alignment` | `method` | `diagonal_affine` | 跨版本对齐方式；`none` 关闭 |
| `alignment` | `anchor_count` | 200 | 对齐锚点数量 |
| `alignment` | `max_scale` | 3.0 | 对角仿射尺度截断上限 |
| `distillation` | `method` | `dm` | 蒸馏器类型（通常由方法预设覆盖） |
| `distillation` | `feature_hidden` | 2048 | 随机 MLP 隐藏维度 |
| `distillation` | `feature_out` | 1024 | 随机 MLP 输出维度 |
| `distillation` | `exact_target` | `true` | 是否使用精确目标集合 |
| `distillation` | `updates_per_class` | 20 | 每类代表优化步数 |
| `distillation` | `lr` | 0.01 | 代表优化学习率 |
| `distillation` | `lambda_mean` | 1.0 | 均值匹配损失权重 |
| `distillation` | `lambda_anchor` | 0.01 | 锚点正则权重 |
| `communication` | `mode` | `full_sync` | 同步模式：`full_sync` / `patch` |
| `communication` | `quantization` | `int8` | 量化模式：`int8` / `fp16` / `fp32` |
| `communication` | `patch_fraction` | 0.10 | Patch 模式上传比例 |
| `cloud` | `head` | `mlp` | 云端分类头：`mlp` / `linear`（直传支持 `resnet`） |
| `cloud` | `incremental_training` | `true` | 跨轮保留权重与优化器状态 |
| `cloud` | `epochs_per_round` | 10 | 每轮云端训练 epoch |
| `cloud` | `lr` / `wd` | 1e-3 / 1e-4 | 云端学习率 / 权重衰减 |
| `cloud` | `batch` | 256 | 云端 batch size |
| `cloud` | `select_best_on_val` | `false` | 是否按验证集选最佳轮（主协议为否，取末轮） |
| `cloud` | `init_fit` | 由 CLI `--no-init-fit` 控制 | Base 阶段是否预训练云端 |
| `evaluation` | `per_round` | `true` | 是否逐轮评估 |
| `evaluation` | `test_int8` | `true` | 是否在 INT8 量化特征上评估测试集 |
| 输出 | `results_dir` | `results` | 实验结果 JSON 目录 |
| 输出 | `checkpoints_dir` | `checkpoints` | 断点与 VAE 缓存目录 |
| 输出 | `figures_dir` | `paper_results/figures/experiments` | 实验图输出目录 |

### 3.2 命令行参数（`experiments/cli.py`）

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--config` | `configs/cifar10_supervised_multi80_u2.yaml` | 配置文件路径 |
| `--scenario` | 入口脚本默认 | 数据流场景：`iid` / `label_shift` / `covariate_shift` |
| `--methods` | 入口脚本默认 | 逗号分隔方法名；`run_iid` 默认 `dm_multi,kip,exstream` |
| `--seeds` | `42` | 逗号分隔随机种子，如 `42,43,44` |
| `--rounds` | 配置值 | 覆盖流式轮数 |
| `--budget` | 配置值 | 覆盖代表预算 M |
| `--initial-fraction` | 配置值 | 覆盖 Base 比例 |
| `--class-quota` | 无 | IID 每类每轮固定样本数 |
| `--group-rounds` | 无 | 先按该轮数构造流再等分到 `--rounds` 轮 |
| `--update-every` | 配置值 | 每多少轮更新一次在线 VAE |
| `--history-mode` | 配置值 | `full` / `replay` 历史预算口径 |
| `--rep-history` | 配置值 | `full` / `current` 代表集历史口径 |
| `--initial-epochs` | 配置值 | 覆盖 Base VAE 训练 epoch |
| `--vae-steps` | 配置值 | 覆盖每次在线 VAE 更新步数 |
| `--cloud-steps` | 配置值 | 覆盖每轮云端优化步数（同时关闭 epoch 推导） |
| `--cloud-epochs` | 配置值 | 覆盖每轮云端 epoch 数 |
| `--no-init-fit` | `false` | Base 阶段不训练云端、不上传数据，首轮才开始 |
| `--freeze-vae` | `false` | 消融：Base 后冻结 VAE，不做在线更新 |
| `--no-alignment` | `false` | 消融：关闭跨版本对齐（恒等映射） |
| `--patch-fraction` | 配置值 | 覆盖 Patch 上传比例 |
| `--quant` | 配置值 | 量化模式：`fp32` / `fp16` / `int8` |
| `--sync` | 配置值 | 同步模式：`full_sync` / `patch` |
| `--head` | 配置值 | 云端头：`linear` / `mlp` |
| `--tag` | 无 | 方法名后缀，避免不同设置覆盖结果文件 |
| `--resume` | `false` | 从 `stream_state.pt` 断点续跑 |
| `--stop-after` | 无 | 完成指定轮后保存断点并退出 |
| `--kip-transfer-diag` | `false` | KIP 只读诊断：记录更新前后验证图 A/B/C 核分类 |
| `--kip-cross-weight` | 预设 1.0 | `kip_cross_version` 跨版本项权重 |
| `--quiet` | `false` | 关闭训练日志输出 |

### 3.3 图像直传参数（`experiments/run_raw_upload.py`）

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--config` | 必填 | 配置文件 |
| `--seeds` | `42,43,44` | 随机种子列表 |
| `--tag` | `raw_resnet_ep10` | 结果文件名 tag |
| `--head` | `resnet` | 云端分类头：`resnet` / `mlp` |
| `--epochs-per-round` | `10` | 每轮流式云端 epoch |
| `--base-epochs` | `vae.initial_epochs`（30） | Base 预训练 epoch |
| `--lr-schedule` | `per_round` | 学习率调度：`per_round` / `global` |
| `--rounds` | 配置值 | 流式轮数 |
| `--no-init-fit` | `false` | Base 阶段不训练云端 |
| `--quiet` | `false` | 关闭训练日志 |

### 3.4 支持的方法名

主方法：

- `dm_multi`：DM-Multi，3 个独立随机 MLP 映射
- `kip`：KIP 核岭回归代表集
- `exstream`：ExStream 代表集更新

其他已保留方法与消融预设（见 `experiments/engine.py` 的 `METHOD_OVERRIDES`）：

- `dm` / `dm_residual` / `dm_margin`
- `online_kmeans` / `online_moment` / `online_reservoir` / `online_reservoir_latent`
- `gcr`
- `kip_cross_version`
- `dm_freeze` / `dm_freeze_nodistill` / `dm_nodistill`
- `g0_res_lr1e3` / `g1_res_lr3e4` / `g2_res_lr1e4` / `g3_res_lr3e4_cls2x` /
  `g4_res_lr3e4_lat` / `g5_res_lr3e4_cls2x_lat` / `kmeans_g5` / `moment_g5`

---

## 4. 输出目录

默认写入项目根目录（均可通过配置文件修改）：

| 目录 | 内容 |
|---|---|
| `results/` | 训练结果 JSON、`stream_state.pt` 断点、快速汇总表 |
| `checkpoints/` | 初始 Base VAE 缓存与训练断点 |
| `paper_results/figures/experiments/` | 实验运行产生的图 |
| `paper_results/` | 本地论文结果归档，**不纳入 Git** |

单个实验完成后，结果默认保存为类似：

```text
results/<dataset>/iid/<method>_<tag>_seed<seed>.json
```

---

## 5. 每个 Python 文件的作用

### 5.1 根目录

| 文件 | 作用 |
|---|---|
| `common.py` | 共享指标 `macro_f1`；设置 cuBLAS 可复现性环境变量 |
| `config_utils.py` | 加载 YAML 配置、解析相对路径、创建结果/断点路径 |
| `data.py` | CIFAR-10/100 数据加载与固定 train/val/test 划分 |
| `random_feature.py` | 固定随机 MLP、残差 MLP、多映射随机特征（DM 特征空间） |

### 5.2 `models/`

| 文件 | 作用 |
|---|---|
| `models/__init__.py` | 模型包导出接口 |
| `models/edge_vae.py` | 边缘端 VAE：`ResBlock`、`EdgeEncoder`、`EdgeDecoder`、`EdgeVAE` |
| `models/online_vae.py` | 在线 VAE 构建、特征协议、编码、VAE 损失、Base 预训练、在线更新与评估 |
| `models/feature_alignment.py` | 跨版本对角仿射特征对齐 `FeatureAlignment` 与估计函数 |
| `models/raw_protocol.py` | 图像直传协议的像素特征协议 `RawFeatureProtocol` |

### 5.3 `memory/`

| 文件 | 作用 |
|---|---|
| `memory/__init__.py` | 记忆包导出接口 |
| `memory/quotas.py` | 按当前类计数分配代表配额 `allocate_quotas` |
| `memory/replay_buffer.py` | 类平衡 Reservoir Replay 与特征 Replay 缓存 |
| `memory/representative_memory.py` | 固定预算代表集：初始化、更新、跨版本重编码与稳定 ID 管理 |
| `memory/running_statistics.py` | 按类维护 count/mean/M2，版本锁定与跨版本 `align_to` |

### 5.4 `distillation/`

| 文件 | 作用 |
|---|---|
| `distillation/__init__.py` | 蒸馏包导出接口 |
| `distillation/streaming_dm.py` | 流式分布匹配 `StreamingDM`（单/多随机映射、均值/锚点/潜空间损失） |
| `distillation/kip.py` | KIP 核岭回归分数与 `KIPDistiller` 代表优化 |
| `distillation/online_coreset.py` | ExStream、OnlineKMeans、GCR 代表集实现与状态恢复 |
| `distillation/margin_matching.py` | Margin Quantile Matcher 早期对照方法 |
| `distillation/moment_calibration.py` | Moment Calibration 早期对照方法 |

### 5.5 `communication/`

| 文件 | 作用 |
|---|---|
| `communication/__init__.py` | 通信包导出接口 |
| `communication/quantization.py` | INT8 非对称量化/反量化、特征编码与误差计算 |
| `communication/payload_accounting.py` | Full/Patch 同步消息构造、消息字节统计、`CommunicationLedger` 账本 |

### 5.6 `cloud/`

| 文件 | 作用 |
|---|---|
| `cloud/__init__.py` | 云端包导出接口 |
| `cloud/heads.py` | 云端分类头：`LinearCloud`、`MLPCloud`、`SmallResNet`、构建与评估函数 |
| `cloud/incremental_trainer.py` | 云端增量/从头训练器 `IncrementalCloudLearner`（保留权重与优化器状态） |
| `cloud/multi_branch.py` | 多分支云端学习器 `MultiBranchCloudLearner` |
| `cloud/state_sync.py` | 云端状态 `CloudState` 与同步消息应用 `apply_sync_message` |

### 5.7 `stream_data/`

| 文件 | 作用 |
|---|---|
| `stream_data/__init__.py` | 流式数据包导出接口 |
| `stream_data/causal_stream.py` | 严格因果数据流 `CausalStream`、`RoundBatch`、轮次重组与隔离审计 |
| `stream_data/stream_scenarios.py` | Label Shift、Covariate Shift 场景构造与轮次配额分配 |

### 5.8 `experiments/`

| 文件 | 作用 |
|---|---|
| `experiments/__init__.py` | 实验包导出接口（`build_parser`、`run_cli`、`run_method`） |
| `experiments/cli.py` | 共用命令行参数解析与配置覆盖逻辑 |
| `experiments/engine.py` | 因果流训练主引擎：方法预设、数据流构建、训练循环、对齐、同步、断点与评估 |
| `experiments/run_iid.py` | IID 主实验入口（默认 `dm_multi,kip,exstream`） |
| `experiments/run_raw_upload.py` | 图像直传基线入口（小 ResNet / MLP，真实消息字节统计） |
| `experiments/run_label_shift.py` | Label Shift 实验入口 |
| `experiments/run_covariate_shift.py` | Covariate Shift 实验入口 |
| `experiments/make_report.py` | 扫描 `results/` 生成 Markdown 汇总表 |

### 5.9 `tests/`

| 文件 | 作用 |
|---|---|
| `tests/test_streaming_protocol.py` | 因果流、在线 VAE、Replay、统计隔离、对齐、KIP/ExStream、恢复与断点测试 |
| `tests/test_raw_protocol.py` | 图像直传协议、量化/消息构造与训练测试 |
| `tests/test_paper_results_audit.py` | 论文结果表与审计口径测试 |

---

## 6. 关键行为说明

- **Base 与流式隔离**：Base 只用于离线训练初始 VAE；代表集、Replay、统计量均从 r0 流式数据开始建立。
- **因果性**：每轮只使用当前轮及之前已见数据；测试集不参与任何选择，主协议 `select_best_on_val=false`，取末轮结果。
- **种子**：三个 seed 共用同一条数据流（`shuffle_seed=42`），seed 只改变模型初始化与训练随机性。
- **断点续跑**：`--stop-after N` 保存 `stream_state.pt`；`--resume` 从该状态恢复 VAE、Replay、统计、代表集与云端状态。
- **量化评估**：默认 `evaluation.test_int8=true`，在 INT8 量化特征上评估测试集。
- **通信统计**：`theoretical_bytes` 为 application-message content bytes；另保留 features-only 与 NPZ file_bytes 字段。
- **配置覆盖优先级**：方法预设提供默认值，配置文件中显式参数优先；方法身份键（如 `dm_multi` 的多映射、`dm_freeze` 的冻结 VAE）始终以预设为准。
- **数据路径**：所有相对路径由 `config_utils.resolve()` 解析到项目根目录。
