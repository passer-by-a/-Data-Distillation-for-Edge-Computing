# 第二阶段：Memory-aware Streaming Latent Dataset Distillation

> 严格因果数据流下的 **Online VAE + 双层记忆 + 跨版本特征对齐 + 代表集蒸馏**。
> 当前主口径（唯一主线）：**80 轮、Base 只离线训练初始 VAE、边缘记忆彻底空初始化、
> 代表预算 490（保留历史）、云端 MLP 每轮 10 epoch**；主线方法为
> **DM-Multi / KIP / ExStream**，外加原图直传基线 **Raw upload**
>（小 ResNet，每轮 10 epoch）。

---

## 1. 范围与第一阶段的关系

第一阶段（`vae_bdm/`）在**冻结**的 49k 全量训练 VAE 上做静态潜空间蒸馏。
本阶段（`vae_streaming/`）研究：当数据逐轮到达、VAE Encoder 持续更新时，
如何维护一个可增量同步的 1024 维代表集，并保证历史特征不被错误地混用。

- 不覆盖 `vae_bdm/`、`checkpoints/`、`vae_bdm/results/` 的任何产物。
- 本阶段所有产物写入 `vae_streaming/{results,checkpoints,figures}`。
- 单图/组级特征仍为 `16×8×8 = 1024` 维。

---

## 2. 因果数据流协议

从 `data.load_split` 的 49,000 / 1,000 / 10,000 划分出发：

```yaml
stream:
  initial_fraction: 0.20          # Initial Base = 约 20%
  num_rounds: 80                  # 每轮 490（C100 490/489 混合）
  scenario: iid
  class_balanced_initial: true
```

- **Base 配额按类独立取整**：每类 `round(20%)`，类间不严格相等。
  CIFAR-10 每类 977–983、合计 **9,800**，每轮 490（80 × 490 = 39,200）；
  CIFAR-100 每类 97–99、合计 **9,801**，每轮 490/489 混合（合计 39,199）。
  两数据集累计均覆盖 49,000 张训练图。论文若写“每类 20%”，需注明实际配额。
- **Base 不参与流式初始化（`init_fit=False`，主口径）**：Base 仅用于离线训练
  初始 VAE；代表集、统计记忆、Replay 均为空，第 0 轮用首轮流式数据（490 张）
  重建特征协议、配额与代表集。云端第一次训练发生在 r0，Base 不产生同步、
  不做初始拟合（`initial_acc=None`、`initial_upload_bytes=0`）。
  原图直传基线同口径：像素标准化统计量取首轮，Base 不上传。
- IID 流：剩余样本用固定种子整体打乱一次后等分各轮。
- 云端每次更新固定 **10 个 epoch**（490 代表、batch 256 → 2 步/epoch，
  共 **20 步/轮**），学习率按轮重置；且 `select_best_on_val=false`。
- 在线 VAE 每 **2 轮**更新一次：40 次 × 150 步 = 6,000 步，batch 128。
- `CausalStream.round(t)` 有访问守卫：访问 `t+1` 及以后直接抛错。
- Base 与所有轮次索引互斥；`assert_no_leakage(t, idx)` 可审计。
- 测试集只用于评估；不进入 VAE 训练、统计记忆、代表集或 DM。
- Label Shift：所有类在 Base 中均出现；每轮强调一个类别块（权重 3:1），只改变比例。
  历史类分组显式排除当前块（`np.setdiff1d`），避免轮数超过块数后退化为全测试集。
- Covariate Shift：亮度 / 对比度 / 高斯模糊 / 颜色风格按轮次增强；测试域用同一确定性变换，
  但测试图像不参与任何更新。两种场景当前没有保留最新结果（见第 8 节）。

### 2.1 冻结特征归一化

逐通道 z-score 统计量只在初始化数据源上拟合一次并冻结（当前口径取 r0 首轮
490 张，Base 不参与）。
边缘与云端共享同一个固定线性变换，编码器更新不会破坏两侧一致性，
也避免用未来数据重估归一化。所有版本的特征、统计量、代表集都在该空间内。

---

## 3. 模块与方法

### 3.1 核心模块

| 模块 | 文件 | 说明 |
|---|---|---|
| A. Online VAE | `models/online_vae.py` | 只更新 Encoder/Decoder/分类头；固定 steps；可选 replay + stability |
| B. Raw Replay | `memory/replay_buffer.py` | 类平衡 Reservoir，容量 1,000；不上传 |
| C. Streaming Stats | `memory/running_statistics.py` | 每类 count / mean / M2；版本锁定 |
| D. Feature Alignment | `models/feature_alignment.py` | 对角仿射 `z_new ≈ a⊙z_old+b`，锚点拟合/留出检验 |
| E. Representative Memory | `memory/representative_memory.py` | 固定预算 490，稳定 ID / 版本 / 轮次 |
| F. Cloud Incremental | `cloud/incremental_trainer.py` | 保留模型与优化器状态；可切换每轮 scratch |

### 3.2 Online VAE

```
L = MSE(recon, x) + β·KL + λ_c·CE + λ_s·||E_t(x_R) − sg(E_{t−1}(x_R))||²
```

- 每次更新固定 `steps_per_round=150`、batch 128；replay 样本占 batch 的 25%。
- `E_{t−1}` 为 eval 模式深拷贝快照，不接收梯度。
- 不同方法使用相同的图像访问预算；无 replay 方法仍跑同样步数，只改变采样来源。

### 3.3 Streaming Statistics

Chan 并行合并：

```
n = n_a + n_b,  δ = μ_b − μ_a
μ = μ_a + δ·n_b/n
M2 = M2_a + M2_b + δ²·n_a·n_b/n
```

- `update()` 要求传入版本等于当前统计版本，否则抛错；
  跨版本必须先 `align_to(version, alignment)`。
- 对齐后 `estimated=True`，表示这是版本转换估计值，不是真实历史图像的重编码结果。
- 只接收当前轮新特征；Replay 回放不会重复计数（接口层面隔离）。

### 3.4 跨版本对齐

- 锚点来自 Replay Memory（历史图像），类内交替切分后拟合/留出检验。
- 逐维 `a = Cov(z_old, z_new)/Var(z_old)`，`b = μ_new − a⊙μ_old`。
- `a` 截断到 `[1/3, 3]`；记录 fit / held-out MSE、相对误差、类别中心误差。
- 统计量转换：`μ ← a⊙μ+b`，`v ← a²⊙v`（近似，明确标记 estimated）。
- 对齐不可靠时，正确性回退是整集完整同步；成本计入累计通信。

### 3.5 Streaming DM

```
f = RandomMLP(1024 → 2048 → 1024)   # 固定随机初始化，参数冻结
L_SDM = ||mean(f(real_z)) − mean(f(syn_z))||² + λ_a·||S − S_aligned_prev||²
```

- 与第一阶段 `BatchDM` 使用同一个目标，只是真实特征来自**当前版本**的统计/回放数据。
- 逐类独立 `nn.Parameter` + 独立 AdamW；每类固定 `updates_per_class=20`。
- 主口径 `exact_target=True`：每轮都用当前 Encoder 精确重编码 Replay + 当前轮作为目标，
  更新轮与非更新轮的目标集合一致。
- 主线使用 `feature_type=multi_mlp`（3 个不同种子的冻结随机 MLP 取平均，`dm_multi`）；
  单 MLP 的 `dm` 仅作为早期对照。

### 3.6 其他代表集方法

主线只使用 **KIP** 与 **ExStream**；下表其余实现为早期对照，代码保留但不再进入主表。

| 方法 | 机制 |
|---|---|
| `exstream` | （主线）类缓冲满时合并类内最近的两个旧代表，新样本占独立槽位 |
| `kip` | （主线）潜空间 RBF 核岭回归（闭式解 + 对 support 特征反传，20 步） |
| `online_kmeans` | 固定预算的流式类内质心，跨版本经对角仿射继承 |
| `online_moment` | 质心 + 解析式类均值/方差校准 |
| `online_reservoir` | 类平衡原始图像缓冲，每轮用当前 Encoder 精确重编码 |
| `online_reservoir_latent` | 只保存潜变量、不重编码的诊断变体 |
| `gcr` | 真实潜特征候选池（4× 预算）+ 梯度内积 facility-location 选择 |

GCR 实现说明：facility-location 增益初值从 0 开始（旧实现误用 `-inf`，会让首点退化为
行内积和）；候选池相似度矩阵按 1024 行分块计算，避免全池 n×n 矩阵显存溢出。
GCR 已在早期批次中评估，主线改为 KIP。

### 3.7 通信

- INT8 使用第一阶段的非对称 uint8 协议（`vae_bdm.quant.Quantizer`）。
- **Full Sync（主口径）**：每轮上传全部 490×1024 特征；无 Base 共 80 次同步，
  累计 **39,200 KiB（C100 39,199 KiB）**，约为原图直传（114.8 MiB）的 33%。
- **Patch Sync**：每轮上传 `Q = round(fraction×M)` 个特征；
  10% 时 Q≈49，位置按类别均衡确定性轮换。主表未使用。
- Patch 消息附带 1024 维 `scale` / `bias` 全局映射；云端先转换全部旧特征，再替换补丁。
- 消息含 `sync_id`，云端重复应用同一消息不会修改状态。
- Patch 同步时逐槽版本号按消息实际版本写入，不再把全部槽位标成最新。

---

## 4. 运行

```bash
# 单元测试（当前 57 passed）
python -m pytest vae_streaming/tests -q

# 当前主表批次为 hist490ep10_noinit 与 raw_resnet_ep10_noinit（彻底空初始化）；
# 旧的 hist490ep10 / raw_resnet_ep10 批次文件仍在磁盘上，不参与主表。

# CIFAR-10：80 轮监督流式，主线三方法 × 3 种子
# 配置已固定 representative_budget=490、epochs_per_round=10（学习率按轮重置）
python -m vae_streaming.experiments.run_iid \
  --config vae_streaming/configs/cifar10_supervised_multi80_u2.yaml \
  --methods dm_multi,kip,exstream \
  --seeds 42,43,44 --rounds 80 --no-init-fit --tag hist490ep10_noinit

# CIFAR-100：同协议，只换配置
python -m vae_streaming.experiments.run_iid \
  --config vae_streaming/configs/cifar100_supervised_multi80_u2.yaml \
  --methods dm_multi,kip,exstream \
  --seeds 42,43,44 --rounds 80 --no-init-fit --tag hist490ep10_noinit

# 生成汇总表（tag 会从方法名中去掉）
python -m vae_streaming.experiments.make_report --dataset cifar10 \
  --rounds 80 --tag _hist490ep10_noinit --out vae_streaming/results/cifar10/main_table_multi_seed.md
python -m vae_streaming.experiments.make_report --dataset cifar100 \
  --rounds 80 --tag _hist490ep10_noinit --out vae_streaming/results/cifar100/main_table_multi_seed.md

# 分布变化场景（当前无保留结果）
python -m vae_streaming.experiments.run_label_shift \
  --config vae_streaming/configs/cifar100_supervised_multi80_u2.yaml --seeds 42
python -m vae_streaming.experiments.run_covariate_shift \
  --config vae_streaming/configs/cifar100_supervised_multi80_u2.yaml --seeds 42

# 原图直传基线：跳过 VAE 与代表选择/蒸馏，每轮上传该轮全部原图
# （3×32×32=3072 维标准化像素），云端用小号 CIFAR ResNet（--head resnet）。
# 云端每轮训练 10 个 epoch（--epochs-per-round 10，默认），每轮重置余弦退火。
python -m vae_streaming.experiments.run_raw_upload \
  --config vae_streaming/configs/cifar10_supervised_multi80_u2.yaml \
  --seeds 42,43,44 --rounds 80 --no-init-fit --tag raw_resnet_ep10_noinit

# 断点续跑
python -m vae_streaming.experiments.run_iid ... --stop-after 2
python -m vae_streaming.experiments.run_iid ... --resume

# 非因果离线参考
python -m vae_streaming.experiments.run_offline_reference \
  --config vae_streaming/configs/cifar100_supervised_multi80_u2.yaml \
  --vae-ckpt <ckpt> --protocol-from <result.json> --method bdm
```

---

## 5. 结果

> 主线批次：`hist490ep10_noinit`（代表预算 490、保留历史、云端 MLP 每轮
> 10 epoch、学习率按轮重置、彻底空初始化）；原图直传为
> `raw_resnet_ep10_noinit`（小 ResNet，每轮 10 epoch，同口径）。
> 两条协议使用同一 CausalStream 与同一 Base，所有方法共享同一 Initial Base VAE；
> 但 Base 只用于离线训练该 VAE，不进入代表集/统计/Replay，也不参与云端初始拟合。
> 逐种子明细：`results/<dataset>/iid/*_hist490ep10_noinit_seed*.json`、
> `results/<dataset>/raw/iid/raw_upload_raw_resnet_ep10_noinit_seed*.json`。
> 旧批次（`sup80v*` / `nohist*` / `ep80v*` 等）的结果与 checkpoint 已删除；
> 含 Base 初始化的旧批次 `hist490ep10` / `raw_resnet_ep10` 仍在磁盘上，
> 不参与主表。

### 5.1 CIFAR-10，IID，80 轮，预算 490（最终 20:1）

| 方法 | 种子 | 初始 | 最终 | 在线平均 | 累计通信 |
|---|---|---|---|---|---|
| DM-Multi | 3 | — | 79.31±1.34 | 77.03±0.42 | 39,768 KiB |
| KIP | 3 | — | 79.56±0.53 | **77.34±0.35** | 39,768 KiB |
| ExStream | 3 | — | **80.33±0.27** | 76.87±0.33 | 39,768 KiB |
| Raw upload | 3 | — | 70.29±1.51 | 61.47±0.03 | 115.4 MiB |

> 彻底空初始化：Base 不参与云端初始拟合，因此没有“初始精度”，横向从第 1 轮开始；
> 所有数值均为 seed42/43/44 的均值±标准差。

### 5.2 CIFAR-100，IID，80 轮，预算 490（最终 20:1）

| 方法 | 种子 | 初始 | 最终 | 在线平均 | 累计通信 |
|---|---|---|---|---|---|
| DM-Multi | 3 | — | 37.27±1.05 | 33.83±0.36 | 39,768 KiB |
| KIP | 3 | — | 34.00±0.55 | 31.48±0.04 | 39,768 KiB |
| ExStream | 3 | — | **39.76±0.80** | **35.18±0.33** | 39,768 KiB |
| Raw upload | 3 | — | 32.37±0.89 | 23.60±0.10 | 115.4 MiB |

> 同 5.1，全部为 seed42/43/44 的均值±标准差；无 Base 拟合，初始列不适用。

### 5.3 观察

1. **ExStream 最终精度最好**：C10 80.33、C100 39.76；KIP 在 C10 接近
   （79.56）且在线平均最高（77.34），但在 C100 明显偏弱（34.00）。
2. **490 + 保留历史才使方法出现差异**：同一预算下 DM-Multi 在两个数据集都低于
   ExStream（C10 −1.0、C100 −2.5）；若改为不回放历史，三方法几乎完全重合，
   说明压缩历史是方法差异的来源。
3. **Raw 基线不占优**：小 ResNet 每轮 10 epoch 在 C10 最终 70.29、C100 32.37；
   累计完整消息约 121.0 MB（115.4 MiB），约为 VAE 主线（40.7 MB）的 3.0 倍。
4. **通信完全一致**：VAE 主线 full sync 为每轮 490×1024 INT8，无 Base 共 80 次，
   累计 **39,768 KiB**（完整消息约 40.7 MB；纯特征载荷 39,200 KiB），
   因此方法差异不来自通信预算。

---

## 6. 测试覆盖

当前测试：`python -m pytest vae_streaming/tests -q` → **57 passed**。

| # | 检查 | 测试 |
|---|---|---|
| 1 | 当前 Encoder 更新 | `test_encoder_updates` |
| 2 | 上一轮快照不接收梯度 | `test_previous_encoder_frozen` |
| 3 | 不能访问未来轮次 | `test_no_future_access` |
| 4 | Replay 不超容量 | `test_replay_capacity` |
| 5 | 回放不重复计数 | `test_replay_not_double_counted` |
| 6 | 冻结 Encoder 下统计一致 | `test_streaming_stats_match_offline` |
| 7 | 禁止跨版本直接混用 | `test_no_mixed_versions` |
| 8 | 对齐只用历史锚点 | `test_alignment_uses_history_only` |
| 9 | 边缘/云端版本一致 | `test_sync_versions_match` |
| 10 | 代表数不超预算 | `test_budget` |
| 11 | 维度 1024 | `test_dim_1024` |
| 12 | INT8 可正确解码 | `test_int8_roundtrip` |
| 13 | 字节可复核 | `test_bytes_recount` |
| 14 | 固定补丁预算一致 | `test_patch_consistency` |
| 15 | 重复消息幂等 | `test_duplicate_sync_idempotent` |
| 16 | 保留云端模型/优化器状态 | `test_cloud_state_preserved` |
| 17 | 测试集隔离 | `test_test_set_isolated` |
| 18 | 完整训练 = 断点恢复 | `test_full_pipeline_resume` |
| 19 | 第一阶段不受影响 | `test_stage1_intact` |
| 20 | 对齐在 Normalized 空间拟合/应用 | `test_alignment_normalized_space` |
| 21 | Base 缓存签名覆盖划分与架构 | `test_base_cache_signature_changes` |
| 22 | 断点签名覆盖主要实验参数 | `test_resume_signature_covers_config` |
| 23 | DM 目标集合统一为 replay+current | `test_dm_target_scope_unified` |
| 24 | 更新预算与上传预算分离 | `test_update_upload_budget_separation` |
| 25 | 空初始化时未出现类留零槽位 | `test_missing_class_init_leaves_zero_slots` |

---

## 7. 审计修复记录

> 历史审计记录保留在此；旧批次（`ep80v1`/`loss80v1`/`ep80v2`/`sup80v3`/
> `pix80v3` 等）的结果与 checkpoint 已按主线收敛删除；当前唯一主表批次为
> `hist490ep10_noinit`，原图基线为 `raw_resnet_ep10_noinit`。

### 2026-11-16 第一轮审计

| 编号 | 问题 | 结论 | 修复 |
|---|---|---|---|
| P0-1 | Raw / Normalized 特征空间混用 | **真 bug** | `estimate_feature_alignment(..., protocol=...)` 在归一化空间拟合；新增测试 20 |
| P0-2 | `online_replay_dm` 不调用 `StreamingDM` | **真 bug** | 重编码后调用 `StreamingDM.update`；新增测试 23 |
| P0-3 | Patch 同时限制优化位置和上传位置 | **变量混淆** | 新增 `distillation.update_fraction`，与 `patch_fraction` 独立 |
| P0-4 | Base VAE 缓存键不完整 | **真风险** | 缓存签名包含数据集、划分种子、比例、架构与超参；新增测试 21 |
| P1-5 | `reencode` 清空累计统计量 | **已移除** | `reencode` 分支与预设已删除，现仅用 `diagonal_affine` 对齐 |
| P1-6 | Encoder 变化后云端没有显式补偿 | **非 bug** | 每轮在新特征空间上重训即是补偿 |
| P1-7 | 断点签名未覆盖主要参数 | **真风险** | 改为完整配置哈希；新增测试 22 |
| P1-8 | Alignment 训练/测试误差未分离 | **部分成立** | 分别报告 fit 与 held-out 类中心误差 |
| P2-9 | 计时、INT8、恢复统计 | **部分成立** | 拆分 eval / test_int8 / wall 计时；恢复累计 wall |

### 2026-11-17 第二轮审计（长流协议）

| 编号 | 问题 | 结论 | 修复 |
|---|---|---|---|
| P0-a | `update_every_rounds` 末轮处理 | **权衡后改为 flush** | 末轮用余数样本补一次更新（`vae.final_flush=True`） |
| P0-b | DM 代表集重初始化与目标跳变 | **真问题** | DM 改用 `diagonal_affine` 继承；`exact_target=True` |
| P0-c | 三方法历史信息量不一致 | **真问题** | 新增 `stream.history_mode=full|replay` 消融口径 |
| P1-1 | 方法间 VAE 随机轨迹可能不同 | **风险** | 更新包在 `fork_rng` 内独立播种；逐轮记录 `encoder_sha1` |
| P1-2 | Base 缓存签名不含 base 索引 | **加固** | 签名加入 base 索引 SHA1 与样本数 |
| P1-3 | `stats_scope` 日志误标 | **真问题** | 跨轮维护 `stats_origin` |
| P1-4 | `n_train_used` 用 `stats.n_seen` | **真问题** | 改为实际累计已见并独立记录 `effective_stats_samples` |
| P1-5 | resume 仍做 Base 初始化 | **真问题** | 先探测断点，命中则跳过初始化 |
| P1-6 | 锚点抽样非严格分层 | **真问题** | `_stratified_anchor_indices` 按类配额抽样 |
| P1-7 | `test_domain()` 标签未使用 | **加固** | 评估显式使用返回的 `dom_y` |
| P2-1 | `partial` 判定 | **真问题** | `completed_rounds < num_rounds` |
| P2-2 | VAE checkpoint 覆盖 | **真问题** | 只在 `do_update` 时写版本文件；按 `partial` 命名 |
| P2-3 | `anchor_count=0` 边界 | **真问题** | 显式跳过对齐，使用 identity |
| P2-4 | `expected_seen_final` 忽略提前停止 | **真问题** | 按实际完成轮次计算 |

### 2026-11-17 第三轮审计（Replay 去重与统计口径）

| 编号 | 问题 | 结论 | 修复 |
|---|---|---|---|
| A1 | Pending 与 Replay 重复 | **真问题** | Replay 条目记录轮次；VAE 更新用 `exclude_rounds=pending_rounds` |
| A2 | 末轮余数未训练 | **真问题** | 末轮强制 flush |
| A3 | 分层锚点配额不回补 | **真问题**（主实验不触发） | water-filling 重新分配剩余名额 |
| A4 | 三方法历史信息不同 | **设计差异** | 保留 `--history-mode replay` 消融 |
| A5 | DM 未用累计统计 | **属实** | DM 定义为 Replay+Current 均值匹配；统计记忆只归属 Moment |
| A6 | 随机特征 DM 实现 | **不成立** | 固定 seed、`requires_grad=False`、`eval()` |
| A7 | NumPy / Python RNG 未隔离 | **不成立** | VAE 路径只用 torch RNG，全程在 `fork_rng` 内 |
| A8 | Patch 优化/上传比例耦合 | **潜在问题** | 两者各自调用 `select_patch_indices` |
| A9 | 部分运行写 `vae_final.pt` | **真问题** | 按 `partial` 命名 `vae_partial.pt` |
| A10 | `edge_total_sec` 混入非边缘耗时 | **真问题** | 拆分 edge/eval/cloud/wall 计时 |

### 2026-11-26 第四轮审计（主口径 80 轮）

| 编号 | 问题 | 修复 |
|---|---|---|
| A1 | GCR facility-location `cov` 初值为 `-inf` | 改为 0；首点按标准增益选取。gcr 已按 `sup80v2` 整体重跑 |
| A2 | label_shift 历史类分组包含当前块 | 历史组显式 `setdiff1d` 排除当前块 |
| A3 | 有监督流写入 Replay 未标 `source="stream"` | 写入时标记 `source/label_source`；`ReplayBuffer` 增加 `allow_stream_ground_truth` 区分协议 |
| A4 | GCR 全池 n×n 相似度矩阵 | 按 1024 行分块计算；budget=9800 时不再一次性构造 6.1GB 矩阵 |
| A5 | class-balanced 每类独立取整 | 代码不变（改动会改变 Base 集合）；文档明确实际配额（C10 977–983，C100 97–99） |
| B6 | Patch 同步把全部槽位版本标成最新 | 按消息携带的逐槽 `versions` 写入；未改动槽位仅在版本变化时更新 |
| B7 | streaming_dm margin 权重无上界、分子/分母位置集不一致 | `margin_max_weight` 默认 10；mask 与分母统一为当前训练位置 |
| B8 | `evaluate_vae` 用 sum 后除样本数、mu/z 口径不一致 | 改为确定性 `mu` 评估；rec/kl 按样本均值口径统计 |
| B9 | `prev_encoder.module` 假设、单锚点顺序对半切 | 用 `getattr(prev_encoder, "module", prev_encoder)`；回退按类内交替 `[::2]` |
| B10 | 每步 H2D、multi_branch 重复建模、state_dict 冗余 | 小同步集整体驻留 GPU；初始一致性校验只做一次；去掉重复的 `images/labels` 字段 |
| B11 | reencode + patch 组合语义不清 | 随 `reencode` 分支删除而消失；alignment 仅支持 `diagonal_affine` |

---

### 2026-11-26 第五轮审计（表示隔离与配对校验）

| 编号 | 问题 | 修复 |
|---|---|---|
| C1 | 旧监督断点缺 `allow_stream_ground_truth`，恢复后拒绝合法监督样本 | `from_state_dict` 缺字段时按 `True` 兼容；公共 Replay 与独立 Reservoir 都处理 |
| C2 | 流指纹只哈希拼接索引，不同轮切分可由同一指纹 | 指纹纳入每轮长度并写 `stream_sha1_version=2`；旧断点/旧 JSON 按 legacy（v1）兼容校验，验证脚本只在同一代内比较 |
| C3 | INT8“所有方法 ≤0.3 点”与主表矛盾 | 改为核心三方法 seed 平均最大 0.04 pp（逐 seed 最大 0.08 pp） |
| C4 | `edge_total_sec` 在 Base 命中缓存时不计 Base 训练 | 新增 `edge_base_build_sec`（续跑从断点恢复）与 `edge_online_sec`，论文分开报告 |
| C5 | 验证 KL 沿通道求和，与训练差 16 倍 | 验证改为 `kl.mean()` |

---

## 8. 已知限制

1. **20% Base 是共同瓶颈**：初始 VAE 只见过约 9,800 张图，特征质量明显弱于
   第一阶段 49k 全量 VAE。增加轮数只能改善增量维护，不能补齐编码器上限。
2. **初始代表集使用首轮流式数据的标签**：r0 的 490 张标签在因果协议内可访问，
   Base 不参与；这仍不是无监督方法。
3. **对角仿射是近似**：held-out 相对误差 C10 约 0.16 / C100 约 0.20
   （3 seed 轮均）；不能把对齐后的历史统计量宣称为真实历史图像在
   新 Encoder 下的精确分布。
4. **主口径是 full sync**：patch 10% 仅保留实现，未进入主表；
   固定预算 patch 需要覆盖全部位置后才适合部署。
5. **云端验证集**：使用 1,000 张真实验证图像特征，不参与 VAE/DM/Memory 更新，
   也不使用测试集调参。
6. **归一化冻结在首轮**：统计量取自 r0 首轮 490 张后冻结，Base 不参与；
   编码器漂移后特征尺度会变化，但边缘与云端保持一致；这是有意的因果选择。
7. **离线参考非因果**：`run_offline_reference.py` 使用全量 49k，只能估计在线差距，
   不能当作同等数据可访问条件的可部署方法。
8. **种子覆盖**：当前 IID 主表的 VAE 三方法与 Raw 基线均为 3 seed（42/43/44）；
   但仍只有 3 个种子，小于约 1 点的差距不宜当作定论。
9. **GCR 显存随候选池平方增长**：当前池为 4×490=1,960，分块计算后可用；
   若把预算扩到 9,800，全池矩阵需约 6.1GB，仍属扩展性瓶颈。
10. **类平衡配额不严格相等**：C10 每类 977–983、C100 每类 97–99；
    报告“每类 20%”时需注明实际取整。
11. **Label Shift / Covariate Shift 无最新结果**：代码与分组修复已合入，
    但当前只保留 IID 主表；引用这两个场景前需重新运行。
12. **alignment 仅支持 `diagonal_affine`**：其它取值在 engine 入口直接报错，
    `reencode` / `none` 分支与预设已删除。
13. **旧结果/断点兼容**：VAE 继续读旧路径；旧断点没有 `representation`
    字段时按 `protocol_mean` 维度推断；旧断点/旧 JSON 的流指纹按 legacy（v1）
    兼容校验，新结果写 `stream_sha1_version=2`；验证脚本只在同一代内比较指纹。
14. **KL 曲线断代**：旧 JSON 的验证 KL 是沿通道求和口径（约为训练口径的
    16 倍，对应 16 个潜通道），不能与新结果直接比较；分类准确率不受影响。
