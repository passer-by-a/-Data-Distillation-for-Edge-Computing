# Paper results: streaming latent distillation for edge–cloud classification

本目录是论文 “Performance Evaluation and Results” 部分的可复现实验包。
所有表格、图与结论都由 `paper_results/raw_runs` 的原始 run JSON 重新导出；
不覆盖、不删除历史结果。

## 0. 本次审查修正（v2）

| 问题 | 修正 | 是否影响 accuracy | 证据/产物 |
|---|---|---|---|
| manifest 指向的原始 JSON 未上传 | 60 个原始 run 以 `.json.gz` 放入 `raw_runs/`，保留原目录结构；`index.csv` 记录 sha256 与字节数 | 否 | `raw_runs/index.csv`、`manifest.csv` |
| 只有逐 seed 汇总 | 新增逐轮长表（5760 行）：指标、编码器指纹、实际编码数、云端步数/样本数、三种通信字节 | 否 | `main/rounds_long.csv` |
| 实验版本与导出版本混用当前提交 | manifest 分列 `experiment_*` 与 `export_*`；历史 run 标 `legacy_unknown`；dirty 实验附可恢复 patch | 否 | `manifest.csv`、`patches/*.patch` |
| 缺 run/seed/轮次/字段时静默跳过 | load/validate/plot 全部改为缺一即抛错；曲线不再截断到最短长度 | 否 | `_audit.py`、`verify_consistency.py` |
| DM FLOPs 重复加 `dm_fwd` | `dm_in_fb` 已含 forward + input backward，累计只用 `dm_in_fb` | 否（仅资源） | `resources/flops_audit.csv` |
| DM 用 budget 代替执行行数 | 按每轮实际 `C × qmax` 填充形状统计，另存有效代表数 | 否（仅资源） | `flops_details.csv` |
| Replay 编码用 `n_replay − n_current` | 用 `_audit.stream_facts` 重建的轮前 replay 长度 | 否（仅资源） | `rounds_long.csv`、`flops_audit.csv` |
| C10/C100 VAE 混用 | 两数据集分别测量 VAE/云端单元 | 否（仅资源） | `flops_audit.csv` |
| ExStream 首轮重复计数、类配额取分数 | r0 初始化不再计常规插入；按真实整数配额与 `n_inserted/n_merged` 统计；KMeans 构建单列 | ExStream r0 修复影响 accuracy（已用 `exfix` 批次重跑）；FLOPs 部分仅资源 | `flops_audit.csv`、`flops_details.csv` |
| KIP solve/带宽未计 | 补闭式 solve、solve 反传、核矩阵、带宽估计；未覆盖算子标注 | 否（仅资源） | `flops_validation.csv` |
| 通信口径混用 features/theoretical/file | 主表/Fig.4/Fig.6 统一 `theoretical_bytes`（application-message content bytes）；features-only 与 NPZ `file_bytes` 分列；MB=10^6 | 否（仅资源） | `resource_costs.csv`、`captions.md` |
| `current_only` q>n 时对全部 q 重抽样 | 先保留全部 n 个索引，再固定 RNG 有放回补 q−n；新增 489→490 测试 | **是**（CIFAR-100 末轮）；旧结果保留并标记 | `engine.py`、`test_streaming_protocol.py`、`current_only_quotas.csv` |
| 六图版式/统计口径不一致 | 重画 PDF+300 dpi PNG，统一色盲配色/线型/稀疏 marker/(a)-(b)、样本标准差、真实 round 对齐 | 否（仅展示） | `figures/*.pdf|png`、`figures/captions.md` |

**哪些修正会影响准确率：** 只有 `current_only` 的 q>n 选样修复（CIFAR-100
末轮）会改变 accuracy；ExStream r0 重复计数修复在 v1 已通过 `exfix`
批次重跑，并进入本轮主表。其余 FLOPs、通信字节、版本记录与绘图修正
只影响资源统计或展示，不改变已有 run 的 accuracy/F1/NLL。

## 1. 代码、版本与环境

- 实验执行版本按 run 分列记录在 `manifest.csv`：
  - 新批次（ExStream `exfix`、消融、预算、Direct 直传）：
    `experiment_version=paper_run_2026-12-07`，基准 commit `6f622bf`，
    dirty 补丁 `patches/experiment_code_6f622bf_to_e696d96.patch`。
  - 历史批次（DM-Multi / KIP 主结果、full、M=490）：
    `experiment_version=legacy_unknown`，commit/patch 为空，并明确注明
    “精确工作区状态未记录”；**不用当前提交冒充**。
- 结果导出版本：`export_version=paper_export_v2`，
  `export_commit` / `export_worktree_dirty` / `export_scripts_sha1`
  逐 run 记录导出时的提交、工作区状态与脚本指纹。
- `patches/current_only_fix.patch` 是本次 q>n 选样修复的可恢复补丁；
  它不用于旧 run，只用于复现修复后的 current_only 行为。恢复实验代码：

  ```bash
  git checkout 6f622bf
  git apply paper_results/patches/experiment_code_6f622bf_to_e696d96.patch
  # 如需修复后的 current_only（新 tag，不覆盖旧 run）：
  git apply paper_results/patches/current_only_fix.patch
  ```
- 环境：Python 3.12，PyTorch（CUDA），单卡 RTX 4090 D 24 GB；
  数据与划分由 `vae_streaming/data/causal_stream.py` 固定。
- 原始 run：`raw_runs/cifar10/iid/*.json.gz` 与
  `raw_runs/cifar100/{iid,raw/iid}/*.json.gz`，共 60 个唯一 run
  （约 15 MB）；`raw_runs/index.csv` 记录 run_id、seed、路径、压缩文件
  `sha256/size_bytes` 与解压后 JSON 的 `json_sha256/json_size_bytes`。
- 绘图只读 `raw_runs` 与 `_flops.measure_units()` 的 CPU 小规模测量，
  **不需要 checkpoint，也不需要 GPU**。

## 2. 数据划分与协议

- CIFAR-10 / CIFAR-100，固定 split：49,000 train / 1,000 val / 10,000 test。
- `Initial Base` 20%（C10 9,800；C100 9,801），80 个 IID 流式轮次，
  C10 每轮 490，C100 490/489 混合；`shuffle_seed=42` 固定，三个 seed 共用
  同一条数据流（seed 只改变 Base VAE 初始训练与在线训练随机性）。
- 主口径：代表预算 M=490，Replay=1,000，VAE 每 2 轮更新（40×150 步），
  云端 MLP 每轮 10 epoch（490 代表 → 20 步/轮），跨轮保留权重与 AdamW
  状态，每轮重置学习率余弦退火；每轮 full-sync 上传 490×1024 INT8。
- Base 只用于离线训练初始 VAE；代表集/统计/Replay 空初始化，r0 用首轮
  流式数据建立。云端不做 Base 初始拟合（`init_fit=false`）。
- 不使用 test 做任何选择；`select_best_on_val=false`，主结果取末轮。
- 指标：80 轮 online average accuracy、末轮 accuracy、末轮 Macro-F1、
  末轮 test NLL（交叉熵）。跨 3 seeds 报 mean ± sample std（ddof=1）；
  配对差先逐 seed 相减再求 mean/std。
- 每个 VAE run 的逐轮记录含 `encoder_version` 与 `encoder_sha1`
  （state_dict 全量，包括 BatchNorm 的 running buffers）；`manifest` 与
  `verification_report.json` 用它对主方法、消融与预算 run 做完整轮次集合
  的共享轨迹核对。
- 数据隔离核查不止 `init_fit=False`：`verify_consistency.py` 重建
  CausalStream，检查 Base/stream 两两不相交且并集恰好覆盖 49,000 个
  train 索引，并核对 train/val 原始索引不相交、val/test 张量与 split 一致。
- 实际冻结归一化的 mean/std 见 `resources/normalization_stats.csv` 与
  `resources/normalization/*.npz`（由对应 Base VAE 与 r0 重建）。
- 代表集本身没有单独的 held-out accuracy；报告的是 DM/KIP 的训练损失、
  cloud train loss 与逐轮 val/test 指标。

## 3. 复用、修复与重跑

| 内容 | 处理 |
|---|---|
| DM-Multi / KIP 主结果（`hist490ep10_noinit`） | 复用已有 3-seed 结果；标记 `legacy_unknown` |
| ExStream 主结果 | 重跑为 `hist490ep10_noinit_exfix`：修复空初始化 r0 批次被初始化与常规插入重复计数（旧结果 counts_sum 首轮 980、末轮 39690） |
| Direct upload 无 Base（旧 `raw_resnet_ep10_noinit`） | 保留；由于旧结果缺逐轮 val，按新 tag `direct_upload_no_base` 重跑 3 seeds，用于主表 |
| Direct upload + Base | 新增 `direct_upload_base`：与 VAE 相同 Base 图像、Base 训练 30 epoch、小 ResNet、随后同一 80 轮增量协议；Base 像素上传单独计入初始化通信 |
| 机制消融 | 新增 `ablate_frozen` / `ablate_noalign` / `ablate_current`；full 复用 DM-Multi 主结果 |
| 预算 M=245 / 980 | 新增 `budget245` / `budget980`；M=490 复用主结果 |
| 旧 tag（`hist490ep10`、`raw_resnet_ep10`、`raw_resnet_ep10_noinit`） | 保留在磁盘，不进入论文表 |

`m980` 的 r0 只有 490 张可用样本：按类比例放大配额到 980，每个类的全部
真实样本先放入，再以固定种子确定性重复补齐；重复槽位计数为 0（空槽语义），
因此 ExStream 的总计数仍等于已处理样本数。K-means 只在 `q < n_c` 时调用。

`current_only` 的规则：每轮用当前批次重建 M=490 个槽位；配额按本轮实际
类别计数分配，缺失类配额为 0（不制造带该类标签的虚假特征）；若本轮样本
少于 M，先保留全部 n 个索引，再按固定 RNG 有放回补 q−n 个
（CIFAR-100 末轮 489 → 1 个重复）。随机数由 `seed + 7919·(t+1)` 固定。
DM 的真实目标仅当前批次，不读取 Replay；VAE 的 Replay 与在线更新轨迹与
full 完全相同。

**current_only 仍保留 VAE Replay**；图中正式名称为
“Current-batch representatives”（不是 “no replay”）。

run JSON 不记录逐代表位移；`alignment/current_only_quotas.csv` 保存逐轮
配额、与 Full 固定配额/当前类计数的 L1 差以及 DM 的 mean/anchor 损失项。
受控测试 `test_current_only_dm_zero_loss_and_no_movement_when_m_equal_batch`
在 M=当前批次、配额=当前类计数时验证：初始匹配损失≈0，优化前后代表
位移<1e-7。真实 C100 r79 的 q=n+1 正是旧代码重抽样的触发点
（`quota_l1_vs_current_counts=1`）。

### CIFAR-100 current_only 末轮的已知问题与重跑范围

旧 `ablate_current` 的 C100 末轮（r79，489 个样本）使用了修复前的
“对全部 q=490 个位置重新有放回抽样”，可能丢掉原始样本并重复另一个样本，
因此 r79 的 accuracy/F1/NLL 受影响。旧结果保留，`manifest.csv` 与
`per_seed_metrics.csv` 的 `known_issue` 明确标记；`current_only_quotas.csv`
给出逐轮配额与 `q−n` 差异。

- 检查点目录中只有 r79 训练后的 `stream_state.pt` 与 VAE 快照，没有
  精确的 r78 stream/cloud 状态，无法只续跑 r79。
- 必要重跑范围：**CIFAR-100、current_only、seeds 42/43/44，各完整
  80 轮**（新 tag 即可，不覆盖旧结果）。本轮未自动启动该训练。
- 作为初步证据，r78 的 current_only − full 配对差为
  C10 +0.81±0.75、C100 +4.23±0.79 pp；这不能替代末轮结论。

## 4. 输出与图表映射

| 文件 | 内容 | 原始 run |
|---|---|---|
| `manifest.csv` / `.json` | 逐 run：实验/导出版本、配置哈希、stream id、起止轮、状态、known issue、raw 路径 | 全部 60 个 |
| `raw_runs/index.csv` | 原始 JSON.gz 的 sha256、字节数、路径 | 全部 |
| `configs/main/*.yaml` | 主协议配置 | — |
| `configs/effective/*.json` | 每个 run 的实际完整配置 | 全部 |
| `main/main_results.*`, `tables/main.csv` | 主表：3 VAE 方法 + 两种 Direct upload；通信为 application-message content bytes | `hist490ep10_noinit`、`hist490ep10_noinit_exfix`、`direct_upload_no_base`、`direct_upload_base` |
| `main/rounds_long.csv` | 逐轮长表（dataset/method/variant/seed/round/acc/f1/test_nll/val_acc/encoder_sha1/n_current/n_replay/实际编码数/云端 epoch/step/sample/三种通信字节） | 12 个角色 × 2 数据集 × 3 seeds × 80 轮 |
| `main/per_seed_metrics.csv` | 逐 seed 指标（含曲线外全部字段、通信分列） | 全部 |
| `ablations/ablation_results.*` | 4 组消融 + 相对 full 的配对差 | `ablate_*` + full |
| `budgets/budget_results.*` | M=245/490/980 精度与资源 | `budget245/980` + M=490 |
| `resources/resource_costs.*` | 初始化/在线分项 TFLOPs、通信三口径、耗时、峰值显存 | 主表 run |
| `resources/flops_audit.csv` | old vs new 分阶段 FLOPs、counting method、coverage、correction reason、有效代表/填充行数 | 主表 run |
| `resources/flops_details.csv` | 逐 run 的 DM 填充行数/有效代表、ExStream 插入/合并、KIP support/target | 全部 |
| `resources/flops_validation.csv` | 小规模解析 vs 算子计数（DM/KIP/ExStream cdist+matmul） | 无 |
| `resources/resource_costs_v1.csv` | v1 资源表归档（old_flops 来源） | 主表 run |
| `alignment/alignment_diagnostics.csv` | 每次 encoder 更新的锚点数、fit/heldout、前后误差、截断比例、类中心误差 | full DM-Multi 3 seeds |
| `alignment/anchor_coverage*.csv` | 逐更新轮、逐类锚点覆盖（重放数据流与 replay 种子重建） | full DM-Multi 3 seeds |
| `alignment/paired_accuracy_diff.csv` | 逐 seed、逐轮 full − no_alignment 准确率差 | full / no_alignment |
| `alignment/current_only_quotas.csv` | current_only 逐轮配额、与 Full 固定配额/当前类计数的 L1 差、DM 损失项 | current_only / full |
| `verification_report.json` | 严格核查：seeds/轮次、指纹全轮集合、ExStream 逐轮计数、索引隔离、字节守恒、长表/审计完整性（当前 7,620 项、0 失败） | 全部 |
| `resources/normalization_stats.csv` + `normalization/*.npz` | 实际冻结归一化的 mean/std（由 Base VAE + r0 重建，未参与训练） | 主表 DM-Multi 3 seeds |
| `figures/fig1_main_online_accuracy.*` | 主实验 round-end test accuracy（3 latent + Direct+Base） | 主表 tags |
| `figures/fig2_ablation_curves.*` | full / frozen / no_alignment / Current-batch representatives | `ablate_*` + full |
| `figures/fig3_alignment.*` | heldout 前后误差（线性轴）+ full−no_alignment 配对差 | full / no_alignment |
| `figures/fig4_cumulative_communication.*` | 累计 application-message content bytes（含 Base 起点） | 主表 tags |
| `figures/fig5_staged_compute.*` | 修正后分阶段计算量（完整 / 排除 VAE 训练的在线分解） | 主表 tags |
| `figures/fig6_budget_tradeoff.*` | M=245/490/980 通信—online acc 权衡（逐 seed 散点） | `budget245/980` + M=490 |
| `figures/captions.md` | 六张图的完整图注 | — |
| `tables/*.tex` | 可直接复制的 LaTeX（booktabs） | 以上聚合 |

## 5. 成本统计口径

### 5.1 FLOPs

- 1 次乘加 = 2 FLOPs；模型算子由 `torch.utils.flop_counter` 在 CPU 上实测，
  再按 run JSON 中实际执行的样本/步数换算。
- 分阶段：`base_model`、`init_encode`、`init_rep_build`、`cloud_init_fit`、
  `online_vae_train`、`online_encode`、`alignment`、`rep_update`、
  `online_cloud`。`flops_audit.csv` 给出每阶段 old/new、计数方法、
  覆盖范围与修正原因。
- **DM**：`dm_in_fb` 已包含 forward + input-grad backward，累计时不再加
  `dm_fwd`；代表网络按每轮实际 `C × qmax` 填充形状计，同时保留有效代表数
  （`flops_audit.csv` 的 `effective_reps_per_round` /
  `padded_rows_per_round`：C10 为 490 / 630，C100 为 489.99 / 1000）。
  目标集合前向按 `n_target × num_mappings` 计。
- **Replay 编码**：使用 `_audit.stream_facts` 重建的轮前 replay 长度，
  仅对实际执行精确重编码的 DM/KIP 分支计入；不使用
  `n_replay − n_current`。
- **VAE**：CIFAR-10 与 CIFAR-100 分别测量（分类头类别数不同）。
- **ExStream**：按真实整数类配额重建逐类插入/合并事件，并与日志
  `n_inserted/n_merged` 逐轮对账；r0 已用于初始化，不再计一次常规插入；
  KMeans 初始代表构建单列为 `init_rep_build`，实际迭代次数未记录时按
  `max_iter=100` 给上界。
- **KIP**：计入核矩阵、闭式 solve、solve/核矩阵反传、带宽估计；
  `torch.flop_counter` 不统计 `linalg.solve`，解析补项在 `coverage` 中标注；
  exp/median sort 等未覆盖算子明确列出。小规模对比见
  `resources/flops_validation.csv`。
- **Raw**：原图直传没有编码器；只计云端小 ResNet 训练。像素量化/打包
  不计入模型 FLOPs。
- 缺阶段数据直接报错，不画成零；raw 路线的结构性零在 `flops_details.csv`
  与图注中明确说明。

### 5.2 通信

- 主表、Fig.4、Fig.6 统一使用 `theoretical_bytes`，正式名称为
  **application-message content bytes**。
- `features-only bytes`（仅特征 payload）与真实 NPZ `file_bytes`
  在 `resource_costs.csv` / `rounds_long.csv` 中分列保存；
  `theoretical_bytes` 不是实际序列化文件大小。
- MB = 10^6 bytes。主表与 Fig.4 的累计量包含 Base 初始化上传
  （Direct + Base 的起点即 30.2 MB）；无 Base 路线从 (0,0) 开始。
- 每条曲线的末端都断言等于对应 run 的 `cumulative_upload_bytes`；
  `verify_consistency.py` 进一步断言主表 `comm_mb` 与逐 seed 累计完全一致。
- 统计只覆盖训练阶段的上行特征/像素消息，不含模型部署、下行更新或推理通信。

### 5.3 时间与显存

- 耗时来自 run 自身的阶段计时（CUDA 阶段边界同步）；test/val 编码、
  checkpoint I/O 与绘图单列，不计入部署学习成本。主实验复用初始 VAE
  缓存时 `Base s=0`（只发生缓存读取）；FLOPs 仍按 30 epoch 计入 Base 训练，
  wall-clock 不包含首次 Base 训练。
- 主表 VAE run 为独立运行；新增消融/预算/直传 run 与另一组实验并行执行，
  其 wall-clock 会受 GPU 竞争影响，资源表中标注为 indicative；FLOPs 与
  通信不受并发影响。
- 峰值显存是整进程 `torch.cuda.max_memory_allocated`，当前实现未把
  边缘/云端阶段拆成独立读数；不报告“边缘峰值/云端峰值”的拆分值。
- 未单独剔除首轮 CUDA 预热；wall-clock 随环境和并发变化，FLOPs 与
  消息字节是可复核的主量。
- **未测量能耗**；不从 FLOPs 直接声称能耗降低。

## 6. 复现

```bash
# 新增实验（已有 DM-Multi/KIP 主结果不重跑）
bash paper_results/scripts/run_paper_experiments.sh

# 导出（只读原始 JSON，不训练）
python paper_results/scripts/export_metrics.py
python paper_results/scripts/export_anchor_coverage.py
python paper_results/scripts/export_normalization.py   # 仅此步需要 Base checkpoint
python paper_results/scripts/export_figures.py         # 不需要 checkpoint/GPU
python paper_results/scripts/verify_consistency.py   # 失败时非零退出

# 反例测试
python -m pytest -q vae_streaming/tests/test_paper_results_audit.py
python -m pytest -q vae_streaming/tests/test_streaming_protocol.py \
  -k 'current_only'
```

## 7. 结果支持的结论

完整报告见 `conclusions.md`；每条结论都能指到具体表/图/日志：

- 主结果（表 `main`、图 1）：**ExStream 是三个潜空间方法中末轮均值最高**
  （C10 80.22±0.15，C100 39.62±0.82）；**CIFAR-10 online 均值最高的是 KIP**
  （77.34±0.35）。三者通信相同（40.72 MB）。
- Direct + Base（表 `main`、图 4/6）：Base 30 epoch 提升 online
  +8.91/+10.00 pp（C10/C100）与末轮 +3.96/+6.45 pp，但上传 151.25 MB；
  ExStream 在 27% 通信下末轮高 5.97/0.80 pp。**不能声称全部潜空间方法在
  CIFAR-100 优于 Direct + Base**：DM 37.27、KIP 34.00 均低于 38.82，
  只有 ExStream 更高。
- 机制消融（表 `ablation`、图 2/3）：frozen 末轮 −3.66/−4.63；
  no_alignment −0.64±0.59 / −2.66±0.60；current_only **+1.63/+4.36**。
  在 IID 80 轮下，历史代表压缩没有收益；current_only 是最强基线。
  **完整 DM 不优于 current_only 的结果必须保留**。C100 current_only 的
  末轮受 q>n 旧选样 bug 影响（见 §3），需要完整重跑；r78 配对差仍为正。
- 对齐（`alignment/*`、图 3）：held-out 相对误差 C10 0.213→0.174、
  C100 0.274→0.227；下游收益 C10 很弱、C100 明显，不能把误差下降
  直接当作 accuracy 提升。
- 预算（表 `budget`、图 6）：M=245/490/980 在 C10 几乎重合；
  C100 M=245 低 1.32 pp，M=980 无收益。固定 10 epoch 下各预算更新步数
  不同（800/1600/3200），不是固定计算量对比；不能只凭测试均值宣称
  最优预算。M=980 在 2× 通信/步数下不推荐。
- 资源（表 `resource`、图 5）：修正后 VAE 总计算 1.82–1.92 PFLOPs，
  仍高于 Direct + Base 的 1.731 PFLOPs；可以声称通信降低
  （40.72 vs 151.25 MB），不能声称总计算或能耗降低。峰值显存未做
  边缘/云拆分。
