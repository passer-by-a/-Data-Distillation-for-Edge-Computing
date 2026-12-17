# Paper results: streaming latent distillation for edge–cloud classification

本目录是论文 “Performance Evaluation and Results” 部分的可复现实验包。
所有表格、图与结论都由 `paper_results/raw_runs` 的原始 run JSON 重新导出；
不覆盖、不删除历史结果。

## 0. 本次审查修正（v2）

| 问题 | 修正 | 是否影响 accuracy | 证据/产物 |
|---|---|---|---|
| manifest 指向的原始 JSON 未上传 | 63 个原始 run 以 `.json.gz` 放入 `raw_runs/`，保留原目录结构；`index.csv` 记录压缩文件与解压 JSON 的 sha256/字节数 | 否 | `raw_runs/index.csv`、`manifest.csv` |
| 只有逐 seed 汇总 | 新增逐轮长表（6000 行）：指标、编码器指纹、实际编码数、云端步数/样本数、三种通信字节、current_only 选样诊断 | 否 | `main/rounds_long.csv` |
| 实验版本与导出版本混用当前提交 | manifest 分列 `experiment_*` 与 `export_*`；历史 run 标 `legacy_unknown`；dirty 实验附可恢复 patch；C100 qfix 单独标版本 | 否 | `manifest.csv`、`patches/*.patch` |
| 缺 run/seed/轮次/字段时静默跳过 | load/validate/plot 全部改为缺一即抛错；曲线不再截断到最短长度 | 否 | `_audit.py`、`verify_consistency.py` |
| DM-Multi FLOPs 重复加 `dm_fwd` | `dm_in_fb` 已含 forward + input backward，累计只用 `dm_in_fb` | 否（仅资源） | `resources/flops_audit.csv` |
| DM-Multi 用 budget 代替执行行数 | 按每轮实际 `C × qmax` 填充形状统计，另存有效代表数 | 否（仅资源） | `flops_details.csv` |
| Replay 编码用 `n_replay − n_current` | 用 `_audit.stream_facts` 重建的轮前 replay 长度 | 否（仅资源） | `rounds_long.csv`、`flops_audit.csv` |
| C10/C100 VAE 混用 | 两数据集分别测量 VAE/云端单元 | 否（仅资源） | `flops_audit.csv` |
| ExStream 首轮重复计数、类配额取分数 | r0 初始化不再计常规插入；按真实整数配额与 `n_inserted/n_merged` 统计；KMeans 构建单列 | ExStream r0 修复影响 accuracy（已用 `exfix` 批次重跑）；FLOPs 部分仅资源 | `flops_audit.csv`、`flops_details.csv` |
| ExStream 插入把内存拷贝当 FLOPs | 插入的拷贝/索引/比较单列，不计 FLOPs；合并只计 cdist 矩阵乘、平方与加权平均算术 | 否（仅资源） | `flops_details.csv` |
| KIP 只计 kernel forward、带宽用 min(n,512) | 按实际路径分列优化前评估、每步、优化后评估；pre/post 都含 solve；步数用实际 `n_done`；带宽用配置上限与 `_stride_sample` 实际行数 | 否（仅资源） | `flops_audit.csv`、`flops_validation.csv` |
| 通信口径混用 features/theoretical/file | 主表/Fig.4/Fig.6 统一 `theoretical_bytes`（application-message content bytes）；features-only 与 NPZ `file_bytes` 分列；MB=10^6 | 否（仅资源） | `resource_costs.csv`、`captions.md` |
| `current_only` q>n 时对全部 q 重抽样 | 先保留全部 n 个索引，再固定 RNG 有放回补 q−n；C100 用新 tag 重跑 3 seeds×80 轮；旧结果归档 | **是**（CIFAR-100）；新结果进入消融表 | `engine.py`、`test_streaming_protocol.py`、`current_only_quotas.csv`、`current_only_legacy_c100.csv` |
| 图表版式/统计口径不一致 | 重画 PDF+300 dpi PNG，统一方法名称/色盲配色/线型/稀疏 marker/(a)-(d)、样本标准差、真实 round 对齐；Fig.3 短刻度、Fig.4 合并单面板、Fig.5 四组计算、Fig.7 新增训练/测试 loss | 否（仅展示） | `figures/*.pdf|png`、`figures/data/*.csv`、`figures/captions.md` |

**哪些修正会影响准确率：** 只有 `current_only` 的 q>n 选样修复
（CIFAR-100）会改变 accuracy；本轮已用新 tag `ablate_current_qfix`
重跑 3 seeds×80 轮并进入消融表，旧结果保留在
`ablations/current_only_legacy_c100.csv` 与 manifest 的 `known_issue`。
ExStream r0 重复计数修复在 v1 已通过 `exfix` 批次重跑，并进入主表。
其余 FLOPs、通信字节、版本记录与绘图修正只影响资源统计或展示，
不改变已有 run 的 accuracy/F1/NLL。

## 1. 代码、版本与环境

- 实验执行版本按 run 分列记录在 `manifest.csv`：
  - 新批次（ExStream `exfix`、消融、预算、Image upload 直传；
    无 Base 直传仅作历史归档）：
    `experiment_version=paper_run_2026-12-07`，基准 commit `6f622bf`，
    dirty 补丁 `patches/experiment_code_6f622bf_to_e696d96.patch`。
  - 历史批次（DM-Multi / KIP 主结果、full、M=490）：
    `experiment_version=legacy_unknown`，commit/patch 为空，并明确注明
    “精确工作区状态未记录”；**不用当前提交冒充**。
  - CIFAR-100 current_only 修正批次：`experiment_version=paper_run_2026-12-08_qfix`，
    commit `40ab2de`，补丁 `patches/current_only_selection_diagnostics.patch`
    （仅选样诊断，不改变训练目标）；旧结果标 `paper_run_2026-12-07_pre_qfix`。
- 结果导出版本：`export_version=paper_export_v2`，
  `export_commit` / `export_worktree_dirty` / `export_scripts_sha1`
  逐 run 记录导出时的提交、工作区状态与脚本指纹。
- `patches/current_only_fix.patch` 是 q>n 选样修复的可恢复补丁；
  `patches/current_only_selection_diagnostics.patch` 是 qfix run 使用的
  只读选样诊断补丁。恢复实验代码：

  ```bash
  git checkout 6f622bf
  git apply paper_results/patches/experiment_code_6f622bf_to_e696d96.patch
  # 如需修复后的 current_only（新 tag，不覆盖旧 run）：
  git apply paper_results/patches/current_only_fix.patch
  ```
- 环境：Python 3.12，PyTorch（CUDA），单卡 RTX 4090 D 24 GB；
  数据与划分由 `vae_streaming/data/causal_stream.py` 固定。
- 原始 run：`raw_runs/cifar10/iid/*.json.gz` 与
  `raw_runs/cifar100/{iid,raw/iid}/*.json.gz`，共 63 个唯一 run
  （约 17 MB）；`raw_runs/index.csv` 记录 run_id、seed、路径、压缩文件
  `sha256/size_bytes` 与解压后 JSON 的 `json_sha256/json_size_bytes`。
- 资源统计（`export_metrics.py`）读取 `raw_runs`，在 CPU 上做单元测量并
  生成 `resources/*.csv`；绘图（`export_figures.py`）只读这些审计后的
  CSV 与逐轮 run JSON，不重新测量 FLOPs、不加载 CIFAR、不读取 checkpoint。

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
- 代表集本身没有单独的 held-out accuracy；报告的是 DM-Multi/KIP 的训练损失、
  cloud train loss 与逐轮 val/test 指标。

## 3. 复用、修复与重跑

| 内容 | 处理 |
|---|---|
| DM-Multi / KIP 主结果（`hist490ep10_noinit`） | 复用已有 3-seed 结果；标记 `legacy_unknown` |
| ExStream 主结果 | 重跑为 `hist490ep10_noinit_exfix`：修复空初始化 r0 批次被初始化与常规插入重复计数（旧结果 counts_sum 首轮 980、末轮 39690） |
| Direct upload 无 Base（旧 `raw_resnet_ep10_noinit`） | 保留为历史资源；数据仍在 `raw_runs/` 与逐 seed 指标中，但不进入主表/主文图 |
| Image upload | 新增 `direct_upload_base`：与 VAE 相同 Base 图像、Base 训练 30 epoch、小 ResNet、随后同一 80 轮增量协议；Base 像素上传单独计入初始化通信 |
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
DM-Multi 的真实目标仅当前批次，不读取 Replay；VAE 的 Replay 与在线更新轨迹与
full 完全相同。

**current_only 仍保留 VAE Replay**；消融表中的正式名称为
“Current-batch representatives”（不是 “no replay”）。

run JSON 不记录逐代表位移；`alignment/current_only_quotas.csv` 保存逐轮
配额、与 Full 固定配额/当前类计数的 L1 差以及 DM-Multi 的 mean/anchor 损失项。
受控测试 `test_current_only_dm_zero_loss_and_no_movement_when_m_equal_batch`
在 M=当前批次、配额=当前类计数时验证：初始匹配损失≈0，优化前后代表
位移<1e-7。真实 C100 r79 的 q=n+1 正是旧代码重抽样的触发点
（`quota_l1_vs_current_counts=1`）。

### CIFAR-100 current_only 的 q>n 修复与重跑

旧 `ablate_current` 的 C100 末轮（r79，489 个样本）使用了修复前的
“对全部 q=490 个位置重新有放回抽样”，可能丢掉原始样本并重复另一个样本。
旧结果已归档到 `ablations/current_only_legacy_c100.csv`，并在
`manifest.csv` / `per_seed_metrics.csv` 的 `known_issue` 中标记，不再进入
修正后的消融表/Fig.2。

- 新 tag：`ablate_current_qfix`，仅 CIFAR-100，seeds 42/43/44，各完整
  80 轮；使用修复后的 `_pick_current_indices()`，不覆盖旧 run。
- 每轮 `distill.selection` 记录 `n_slots/n_available/n_extra/
  n_unique_selected/ok`。r79 为 `n_slots=490, n_available=489,
  n_extra=1, n_unique_selected=489, ok=True`，即全部原始索引保留，
  只补 1 个重复位置；其他轮 `n_extra=0`。
- 新 run 与配对 Full 使用同一 stream sha1/base sha1；逐轮
  `encoder_sha1` 与 Full 完全一致，已在 `verification_report.json` 核查。
- qfix 结果：online 36.92±0.20、末轮 41.70±0.33（旧 pre-fix 为
  online 36.92±0.21、末轮 41.63±0.24）；配对 full 的末轮差为
  +4.43±1.38 pp。

## 4. 输出与图表映射

| 文件 | 内容 | 原始 run |
|---|---|---|
| `manifest.csv` / `.json` | 逐 run：实验/导出版本、配置哈希、stream id、起止轮、状态、known issue、raw 路径 | 全部 63 个 |
| `raw_runs/index.csv` | 原始 JSON.gz 的 sha256、字节数、路径 | 全部 |
| `configs/main/*.yaml` | 主协议配置 | — |
| `configs/effective/*.json` | 每个 run 的实际完整配置 | 全部 |
| `main/main_results.*`, `tables/main.csv` | 主表：3 个潜空间方法 + Image upload；通信为 application-message content bytes。无 Base 直传仅保留为历史资源，不进入主表 | `hist490ep10_noinit`、`hist490ep10_noinit_exfix`、`direct_upload_base` |
| `main/rounds_long.csv` | 逐轮长表（dataset/method/variant/seed/round/acc/f1/test_nll/val_acc/encoder_sha1/n_current/n_replay/实际编码数/云端 epoch/step/sample/三种通信字节） | 12 个角色 × 2 数据集 × 3 seeds × 80 轮 |
| `main/per_seed_metrics.csv` | 逐 seed 指标（含曲线外全部字段、通信分列） | 全部 |
| `ablations/ablation_results.*` | 4 组消融 + 相对 full 的配对差（C100 current_only 用 qfix） | `ablate_*` + `ablate_current_qfix` + full |
| `ablations/current_only_legacy_c100.*` | q>n 修复前 C100 current_only 的逐 seed 归档与 known issue | `ablate_current` |
| `budgets/budget_results.*` | M=245/490/980 精度与资源 | `budget245/980` + M=490 |
| `resources/resource_costs.*` | 初始化/在线分项 TFLOPs、通信三口径、耗时、峰值显存 | 主表 run |
| `resources/flops_audit.csv` | old vs new 分阶段 FLOPs、counting method、coverage、correction reason、有效代表/填充行数 | 主表 run |
| `resources/flops_stages.csv` | 审计后按 dataset/route/stage 聚合的 9 阶段 TFLOPs | 主表 run |
| `resources/grouped_compute.csv` | 9 阶段合并为 4 组（Initialization / Online representation / Representative update / Cloud training）的均值与样本标准差；逐 run 守恒 | 主表 run |
| `resources/flops_details.csv` | 逐 run：DM-Multi 填充/有效代表、ExStream 插入/合并/拷贝/索引/比较、KIP pre/step/post/带宽/solve 分项 | 全部 |
| `resources/flops_validation.csv` | 小规模解析 vs 算子计数；共同覆盖项与 solve/cdist 补项分列 | 无 |
| `resources/kip_flops_breakdown.csv` | KIP 优化前评估、每步、优化后评估、带宽、solve 分项 | KIP 主表 run |
| `resources/exstream_memory_ops.csv` | ExStream 插入/合并、拷贝/索引/比较操作与合并 FLOPs 分列 | ExStream 主表 run |
| `resources/resource_costs_v1.csv` | v1 资源表归档（old_flops 来源） | 主表 run |
| `alignment/alignment_diagnostics.csv` | 每次 encoder 更新的锚点数、fit/heldout、前后误差、截断比例、类中心误差 | full DM-Multi 3 seeds |
| `alignment/anchor_coverage*.csv` | 逐更新轮、逐类锚点覆盖（重放数据流与 replay 种子重建） | full DM-Multi 3 seeds |
| `alignment/paired_accuracy_diff.csv` | 逐 seed、逐轮 full − no_alignment 准确率差 | full / no_alignment |
| `alignment/current_only_quotas.csv` | current_only 逐轮配额、与 Full 固定配额/当前类计数的 L1 差、DM-Multi 损失项 | current_only / full |
| `verification_report.json` | 严格核查：seeds/轮次、指纹全轮集合、ExStream 逐轮计数、索引隔离、字节守恒、长表/审计完整性、PDF 宽度/字体嵌入（当前 11,933 项、0 失败） | 全部 |
| `resources/normalization_stats.csv` + `normalization/*.npz` | 实际冻结归一化的 mean/std（由 Base VAE + r0 重建，未参与训练） | 主表 DM-Multi 3 seeds |
| `figures/fig1_main_online_accuracy.*` | 主实验 round-end test accuracy（DM / ExStream / KIP / Image upload） | 主表 tags |
| `figures/fig2_ablation_curves.*` | full / frozen / no_alignment（Fig.2 仅展示三条曲线；current_only 结果保留在消融表与资源中） | `ablate_*` + `ablate_current_qfix` + full |
| `figures/fig3_alignment.*` | 双栏 1×3 横向布局：CIFAR-10/CIFAR-100 held-out feature MSE（Before/After，共用图例）+ 合并的两个数据集逐 seed 配对 Accuracy gain；短刻度为 encoder 更新，逐轮阴影为配对差样本标准差 |
| `figures/fig4_cumulative_communication.*` | 单栏 3.5 in 正方形面板：Latent upload + Image upload 两条累计曲线；C10/C100 在显示精度内重合，Image upload 在 0 轮含一次 Base 上传 |
| `figures/fig5_staged_compute.*` | 单栏 1×2、仅 CIFAR-10：左 Complete pipeline（4 方法），右 Other online stages（3 个潜空间方法，排除初始化与在线 VAE 训练）；C100 数值保留在数据 CSV/资源表 | 主表 tags |
| `figures/fig6_budget_tradeoff.*` | DM 的 M=245/490/980 通信—online acc 权衡（逐 seed 散点） | `budget245/980` + M=490 |
| `figures/fig7_training_generalization.*` | 单栏 1×2：每轮最后 epoch 训练 CE（主文不再展示 test NLL；NLL 日志与数据 CSV 保留） | 主表 tags |
| `figures/data/*.csv` | 每张图对应的绘图数据（mean/std、逐 seed 点、逐轮值） | 主表 tags |
| `figures/captions.md` | 七张图的英文图注 | — |
| `figures/fig7_ieeetran.tex` | Fig.7 的 IEEEtran 单栏插入片段（`width=\columnwidth`；PDF 3.5 in，不缩放字体） | — |
| `tables/*.tex` | 可直接复制的 LaTeX（booktabs） | 以上聚合 |

全部图按单栏 3.5 in、每个子图 1:1 导出矢量 PDF（300 dpi PNG 仅用于预览），
数值轴约 8 个主刻度；统一使用实际安装的 Times New Roman（缺失时
STIXGeneral）；刻度 8 pt、图例 6.8 pt（图内，默认右上角，放不进则换角落）、
坐标与子图标题 9 pt。
`verify_consistency.py` 检查 PDF 页面宽度、字体嵌入与 Times/STIX 名称，
缺少字体时绘图脚本直接报错，不回退到其他字体。

## 5. 成本统计口径

### 5.1 FLOPs

- 1 次乘加 = 2 FLOPs；模型算子由 `torch.utils.flop_counter` 在 CPU 上实测，
  再按 run JSON 中实际执行的样本/步数换算。
- 分阶段：`base_model`、`init_encode`、`init_rep_build`、`cloud_init_fit`、
  `online_vae_train`、`online_encode`、`alignment`、`rep_update`、
  `online_cloud`。`flops_audit.csv` 给出每阶段 old/new、计数方法、
  覆盖范围与修正原因。
- **DM-Multi**：`dm_in_fb` 已包含 forward + input-grad backward，累计时不再加
  `dm_fwd`；代表网络按每轮实际 `C × qmax` 填充形状计，同时保留有效代表数
  （`flops_audit.csv` 的 `effective_reps_per_round` /
  `padded_rows_per_round`：C10 为 490 / 630，C100 为 489.99 / 1000）。
  目标集合前向按 `n_target × num_mappings` 计。
- **Replay 编码**：使用 `_audit.stream_facts` 重建的轮前 replay 长度，
  仅对实际执行精确重编码的 DM-Multi/KIP 分支计入；不使用
  `n_replay − n_current`。
- **VAE**：CIFAR-10 与 CIFAR-100 分别测量（分类头类别数不同）。
- **ExStream**：按真实整数类配额重建逐类插入/合并事件，并与日志
  `n_inserted/n_merged` 逐轮对账；r0 已用于初始化，不再计一次常规插入；
  KMeans 初始代表构建单列为 `init_rep_build`，实际迭代次数未记录时按
  `max_iter=100` 给上界。插入的数据拷贝、索引/gather 与比较操作在
  `flops_details.csv` 单列，**不计为 FLOPs**；合并只计 cdist 矩阵乘、
  平方与加权平均算术。
- **KIP**：按实际执行路径分列优化前 `_terms`、每个优化步和优化后
  `_terms`；pre/post 都包含 `linalg.solve`，步数使用日志中的实际
  `n_done`（零步/提前退出按实际调用次数处理）。带宽估计使用配置
  `kip_bandwidth_samples` 与 `_stride_sample` 的实际输出行数（例如
  target=1490、cap=512 时为 497 行，而不是 512）。`torch.flop_counter`
  不统计 `linalg.solve`，该部分单列为 analytic supplement；
  exp/median sort 等未覆盖算子明确列出。小规模校验先比较双方共同覆盖
  的矩阵乘，再单列 solve/cdist 补项，见 `resources/flops_validation.csv`。
- **Raw**：原图直传没有编码器；只计云端小 ResNet 训练。像素量化/打包
  不计入模型 FLOPs。
- Fig.5 把 9 个计算阶段合并为 4 个展示组：Initialization、
  Online representation、Representative update、Cloud training。
  逐 run 断言“9 项之和 = 4 组之和 = 原 total”后再跨 seed 求均值/标准差；
  原始 9 项仍保留在 `resource_costs.csv` / `flops_stages.csv`，
  合并结果在 `grouped_compute.csv`。这是 estimated compute，
  不据此声称实测能耗下降。
- 本轮定点修正的资源差异：KIP `rep_update` C10 10.024→7.671 TFLOPs、
  C100 10.661→8.531 TFLOPs（pre/step/post/solve/带宽分项见
  `resources/kip_flops_breakdown.csv`）；ExStream `rep_update`
  C10 0.19472→0.19482、C100 0.002124→0.002364 TFLOPs（拷贝/索引/比较
  与浮点算术分列见 `resources/exstream_memory_ops.csv`）。
- 缺阶段数据直接报错，不画成零；raw 路线的结构性零在 `flops_details.csv`
  与图注中明确说明。

### 5.2 通信

- 主表、Fig.4、Fig.6 统一使用 `theoretical_bytes`，正式名称为
  **application-message content bytes**。
- `features-only bytes`（仅特征 payload）与真实 NPZ `file_bytes`
  在 `resource_costs.csv` / `rounds_long.csv` 中分列保存；
  `theoretical_bytes` 不是实际序列化文件大小。
- MB = 10^6 bytes。主表与 Fig.4 的累计量包含 Base 初始化上传
  （Image upload 在 0 轮已含一次 30.2 MB 的 Base 上传）；Latent upload
  从 (0,0) 开始。
- 每条曲线的末端都断言等于对应 run 的 `cumulative_upload_bytes`；
  `verify_consistency.py` 进一步断言主表 `comm_mb` 与逐 seed 累计完全一致。
- Fig.4 将 CIFAR-10/CIFAR-100 合并为一个面板：两者在当前显示精度
  （<0.01 MB）内重合，未修改任何原始字节；Latent upload 包含
  DM-Multi/ExStream/KIP，三者同样重合。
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
# 资源统计：读取 raw_runs，做 CPU 单元测量，生成 resources/*.csv
python paper_results/scripts/export_metrics.py
python paper_results/scripts/export_anchor_coverage.py
python paper_results/scripts/export_normalization.py   # 仅此步需要 Base checkpoint

# 绘图：只读 resources/*.csv 与逐轮 run JSON；不测 FLOPs/不加载 CIFAR
python paper_results/scripts/export_figures.py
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
- Image upload（表 `main`、图 4/6）：Base 30 epoch 提升 online
  +8.91/+10.00 pp（C10/C100）与末轮 +3.96/+6.45 pp，但上传 151.25 MB；
  ExStream 在 27% 通信下末轮高 5.97/0.80 pp。**不能声称全部潜空间方法在
  CIFAR-100 优于 Image upload**：DM-Multi 37.27、KIP 34.00 均低于 38.82，
  只有 ExStream 更高。
- 机制消融（表 `ablation`、图 2/3）：frozen 末轮 −3.66/−4.63；
  no_alignment −0.64±0.59 / −2.66±0.60；current_only **+1.63/+4.43**。
  在 IID 80 轮下，历史代表压缩没有收益；current_only 是最强基线。
  **完整 DM-Multi 不优于 current_only 的结果必须保留**。C100 current_only 已用
  修复后的 `ablate_current_qfix` 重跑（3 seeds×80 轮），旧 q>n 结果归档在
  `current_only_legacy_c100.csv`，不进入主消融表/Fig.2。
- 对齐（`alignment/*`、图 3）：held-out 相对误差 C10 0.213→0.174、
  C100 0.274→0.227；下游收益 C10 很弱、C100 明显，不能把误差下降
  直接当作 accuracy 提升。
- 预算（表 `budget`、图 6）：M=245/490/980 在 C10 几乎重合；
  C100 M=245 低 1.32 pp，M=980 无收益。固定 10 epoch 下各预算更新步数
  不同（800/1600/3200），不是固定计算量对比；不能只凭测试均值宣称
  最优预算。M=980 在 2× 通信/步数下不推荐。
- 资源（表 `resource`、图 5）：修正后 VAE 总计算 1.82–1.93 PFLOPs，
  仍高于 Image upload 的 1.731 PFLOPs；可以声称通信降低
  （40.72 vs 151.25 MB），不能声称总计算或能耗降低。峰值显存未做
  边缘/云拆分。
