# 结果支持哪些结论

范围：CIFAR-10 / CIFAR-100，IID，80 轮，3 seeds（42/43/44），
均值 ± 样本标准差（ddof=1）。所有数字来自 `main/`、`ablations/`、
`budgets/`、`resources/`、`alignment/` 与 `figures/` 的逐 seed 记录；
`verify_consistency.py` 的 11,903 项严格核查全部通过（数据流唯一、
seeds/轮次完整、编码器指纹全轮集合、ExStream 逐轮计数、Base/stream/
val/test 索引隔离、通信字节守恒、长表/FLOPs 审计完整性）。
绘图只读 `raw_runs`，不需要 checkpoint 或 GPU。

## 0. 结论速览

1. **ExStream 是三个潜空间方法中末轮均值最高**（C10 80.22±0.15，
   C100 39.62±0.82）。
2. **CIFAR-10 在线均值最高的是 KIP**（77.34±0.35），不是 ExStream。
3. **不能声称全部潜空间方法在 CIFAR-100 优于 Direct + Base**：
   DM-Multi 37.27、KIP 34.00 低于 Direct + Base 的 38.82；只有 ExStream
   的 39.62 更高，且通信只有 40.72 MB（Direct + Base 为 151.25 MB）。
4. **完整 DM-Multi 不优于 current-only 的结果必须保留**：C10 current_only
   末轮 +1.63±0.67、C100 +4.43±1.38（已用 qfix 重跑）。
5. **未测量能耗**；不从 FLOPs 直接声称能耗降低。

## 1. 主结果：ExStream 末轮最好，KIP 只在 C10 online 最好

`main/main_results.*`、`figures/fig1_main_online_accuracy.*`

| 数据集 | 路线 | Online avg | 末轮 acc | 末轮 F1 | 末轮 NLL | 上传量 |
|---|---|---|---|---|---|---|
| C10 | DM-Multi | 77.03±0.42 | 79.31±1.34 | 79.34±1.37 | 1.42±0.18 | 40.72 MB |
| C10 | ExStream | 76.86±0.29 | **80.22±0.15** | **80.25±0.12** | **1.03±0.04** | 40.72 MB |
| C10 | KIP | **77.34±0.35** | 79.56±0.53 | 79.40±0.55 | 2.33±0.20 | 40.72 MB |
| C10 | Direct, no Base | 61.47±0.03 | 70.29±1.51 | 70.37±1.40 | 1.01±0.07 | 121.00 MB |
| C10 | Direct + Base | 70.38±0.11 | 74.25±1.59 | 74.26±1.60 | 0.92±0.07 | 151.25 MB |
| C100 | DM-Multi | 33.83±0.36 | 37.27±1.05 | 37.01±1.13 | 5.48±0.19 | 40.72 MB |
| C100 | ExStream | **35.22±0.28** | **39.62±0.82** | **39.07±0.87** | 4.37±0.12 | 40.72 MB |
| C100 | KIP | 31.48±0.04 | 34.00±0.55 | 32.79±0.74 | 7.37±0.25 | 40.72 MB |
| C100 | Direct, no Base | 23.60±0.10 | 32.37±0.89 | 31.53±0.73 | 2.80±0.07 | 121.00 MB |
| C100 | Direct + Base | 33.60±0.19 | 38.82±0.77 | 38.22±0.62 | **2.54±0.07** | 151.25 MB |

支持的结论：

- **ExStream 末轮 accuracy/F1 在 C10、C100 都高于 DM-Multi 与 KIP**，
  是三个潜空间方法中末轮均值最高的。
- **C10 的 online average 最高是 KIP（77.34）**，比 DM-Multi 高 0.31 pp；
  KIP 在 C100 明显最弱（31.48 online / 34.00 末轮）。
- 三条 latent 路线的上传量相同（40.72 MB），因此上述差异不是通信预算
  造成的。
- Direct + Base 相对 Direct 无 Base 明显提升（C10 online +8.91、
  final +3.96；C100 online +10.00、final +6.45），但仍低于 ExStream：
  C10 低 5.97 pp，C100 低 0.80 pp，同时上传量高 3.71 倍
  （151.25 vs 40.72 MB）。
- **Direct + Base 在 C100 末轮高于 DM-Multi（38.82 vs 37.27），也高于
  KIP（34.00）**；因此不能笼统声称“latent 路线在所有设置都优于直传”。
  能支持的是：**ExStream 在更低通信下优于直传；DM-Multi/KIP 在 C100 不优于
  直传。**
- NLL 与 accuracy 不一致：Direct 路线的 NLL 更低（尤其 C100 2.54），
  但 accuracy 更低。NLL 说明校准差异，不能替代 accuracy 结论。
- 通信口径：表中上传量是 application-message content bytes
  （`theoretical_bytes`，MB=10^6），包含 Base 初始化上传（Direct + Base
  的 30.2 MB 计入）。features-only 与 NPZ `file_bytes` 见
  `resources/resource_costs.csv`；不能把 theoretical 当作真实文件大小。

## 2. 机制消融：在线 VAE 更新是关键；历史代表压缩没有收益

`ablations/ablation_results.*`、`figures/fig2_ablation_curves.*`、
`figures/fig3_alignment.*`

| 数据集 | 组 | Online Δ（配对） | 末轮 acc Δ（配对） |
|---|---|---|---|
| C10 | frozen_encoder | −1.61±0.43 | −3.66±1.35 |
| C10 | no_alignment | −0.82±0.20 | −0.64±0.59 |
| C10 | current_only | **+1.23±0.16** | **+1.63±0.67** |
| C100 | frozen_encoder | −3.02±0.64 | −4.63±0.91 |
| C100 | no_alignment | −2.36±0.10 | −2.66±0.60 |
| C100 | current_only | **+3.09±0.22** | **+4.43±1.38** |

- **冻结 VAE 显著变差**：C10 −3.66、C100 −4.63 末轮；在线 VAE 更新是
  两条数据集上的主要收益来源。
- **对齐有收益但幅度依数据集**：去掉对齐后 C10 末轮只低 0.64±0.59
  （一个 seed 为 −0.05），C100 低 2.66±0.60。对齐确实降低 held-out 误差
  （见下），但不能仅凭误差下降宣称准确率提升；C10 的下游收益很小且不稳。
- **完整 DM-Multi 不优于 current_only，该负结果保留**：C10 current_only
  末轮 80.95±0.71、C100 41.70±0.33，比完整 DM-Multi 分别高
  1.63 / 4.43 pp。在 IID、80 轮、云端保留权重的设置下，
  **保留历史代表并压缩没有带来收益；每轮只用当前批次的代表是更强、
  更简单的基线**。这是对“历史代表压缩”的负结果，不能反过来宣称
  历史记忆有效；也不能把 DM-Multi 的该负结果推广为所有历史摘要方法
  都无效。
- **C100 current_only 的 q>n 修复**：旧 `ablate_current` 的 r79
  （489 个样本）使用了修复前的“对全部 q=490 个位置重新有放回抽样”。
  本轮已用 `ablate_current_qfix` 重跑 CIFAR-100 的 3 个 seed × 80 轮；
  每轮 `distill.selection` 验证 `n_unique_selected = n_available`，
  r79 仅 `n_extra=1`，其他轮 `n_extra=0`。旧结果与问题记录保留在
  `ablations/current_only_legacy_c100.csv` 和 manifest 的 `known_issue`，
  但不进入修正后的消融表/Fig.2。新 run 与配对 Full 的 stream/base sha1
  和逐轮 `encoder_sha1` 完全一致。
- current_only 仍保留 VAE Replay；图中正式名称为
  **Current-batch representatives**。`alignment/current_only_quotas.csv`
  给出逐轮配额与 Full 固定配额的差异；C10 的 current_only 配额来自当前
  类计数（如 r1 max=59、r2 max=58），Full 固定为 max=63。受控测试
  `test_current_only_dm_zero_loss_and_no_movement_when_m_equal_batch`
  验证 M=当前批次时 DM-Multi 初始匹配损失≈0 且代表不移动。
- 该负结果只覆盖 IID；本次没有保留 label shift / covariate shift 结果，
  不能外推到非 IID 漂移场景。

## 3. 对齐诊断：误差下降是真实的，但下游收益不等价

`alignment/alignment_diagnostics.csv`、`alignment/anchor_coverage*.csv`、
`figures/fig3_alignment.*`

- 每次 encoder 更新使用 200 个历史锚点，C10 留出约 100、C100 留出约 99；
  C10 覆盖全部 10 类，C100 平均覆盖 98.75 类（含 r0 未见类的轮次除外）。
- held-out MSE：C10 0.231→0.189（相对误差 0.213→0.174）；
  C100 0.302→0.251（相对误差 0.274→0.227）。类中心误差 C10
  0.158→0.084，C100 0.281→0.232；scale 截断比例为 0。
- 与 no_alignment 的逐 seed 配对差：C10 online +0.82±0.20 / final
  +0.64±0.59；C100 online +2.36±0.10 / final +2.66±0.60。
  因此“对齐误差下降”与“下游 accuracy 提升”在 C100 同向、在 C10 很弱；
  只能报告诊断与配对结果，不能声称因果机制已被单独证明。
- Fig.3 上排线性纵轴、Before/After 图例与跨 seed 标准差；下排是
  seed 配对的 “Full minus without-alignment accuracy (pp)”，保留零线，
  按真实 round 对齐（不按数组位置截断）。

## 4. 预算：M=490 是合理拐点，M=980 没有收益

`budgets/budget_results.*`、`figures/fig6_budget_tradeoff.*`

| 数据集 | M | Online avg | 末轮 acc | 上传量 | optimizer steps | 总计算 |
|---|---|---|---|---|---|---|
| C10 | 245 | 76.83±0.43 | 79.12±1.13 | 20.38 MB | 800 | 1869 TFLOPs |
| C10 | 490 | 77.03±0.42 | 79.31±1.34 | 40.72 MB | 1600 | 1895 TFLOPs |
| C10 | 980 | 76.98±0.52 | 79.16±1.48 | 81.41 MB | 3200 | 1946 TFLOPs |
| C100 | 245 | 32.93±0.41 | 35.95±0.86 | 20.38 MB | 800 | 1884 TFLOPs |
| C100 | 490 | 33.83±0.36 | 37.27±1.05 | 40.72 MB | 1600 | 1925 TFLOPs |
| C100 | 980 | 33.81±0.46 | 36.90±0.80 | 81.41 MB | 3200 | 1998 TFLOPs |

- C10 三个预算几乎重合（末轮差 <0.2 pp），M=245 已足够。
- C100 M=245 比 M=490 低 1.32 pp；M=980 在 2× 通信、2× 云端步数下
  末轮反而低 0.37 pp（在 3 seed 波动内）。没有证据支持 980。
- 固定 10 epochs/轮时，三个预算的云端更新步数不同（800/1600/3200），
  因此这不是固定计算量对比；不能只凭测试均值宣称某个预算最优。
  若只追求 C10 通信最小，M=245 可接受；M=490 是两端数据集较稳的选择。
- Fig.6 同时画 3 个 seed 的小散点与 mean±sample std；直传参考点是
  small ResNet，潜空间路线是 VAE + MLP head。

## 5. 资源：latent 路线省通信，不省计算

`resources/resource_costs.*`、`resources/flops_audit.csv`、
`figures/fig4/5.*`

- 修正后 VAE 主路线总计算约 **1.82–1.93 PFLOPs**（ExStream 1.821，
  KIP 1.850，DM-Multi 1.895–1.925）；其中 Base VAE 0.499、在线 VAE 更新
  1.303、在线编码约 0.03、对齐 0.008、代表更新 0.0002–0.083、
  云端训练 <0.001 PFLOPs。主要成本在边缘的 VAE 训练与编码。
- Direct 无 Base 约 0.989 PFLOPs，Direct + Base 约 1.731 PFLOPs。
  ExStream 总计算比 Direct + Base 高约 5%（1.821 vs 1.731），
  并不更省计算；不能声称总计算降低。
- 上传量（application-message content bytes，MB=10^6，含 Base 初始化）：
  latent 40.72 MB；Direct 无 Base 121.00 MB；Direct + Base 151.25 MB
  （含 30.2 MB Base 像素）。latent 约为直传的 27%。
  features-only 为 40.14 / 120.42 / 150.53 MB；NPZ `file_bytes` 为
  40.94 / 121.22 / 151.47 MB，分列保存，不把 theoretical 当文件大小。
- Fig.5 上排是含 Base 与在线阶段的完整计算；下排是
  **online stages excluding VAE training** 的分解，明确排除在线 VAE
  训练，不称作在线总成本。阶段颜色统一、柱顶标总量；缺数据不画成零。
- 可以支持的结论：**在更低上行通信下获得更高 accuracy（ExStream）**；
  不能支持“总计算更少”或“能耗更低”。
- 峰值显存约 1.15–1.41 GB（整进程），当前没有边缘/云端分相读数。
- 未测量能耗；不从 FLOPs 直接声称能耗降低。

## 6. 不能声称的内容

- 不能声称历史代表保留/历史压缩提高 accuracy：current_only 在两条数据集
  都更好（C100 已用 qfix 重跑，旧结果仅归档）。
- 不能声称全部潜空间方法在 CIFAR-100 优于 Direct + Base：DM-Multi/KIP 更低，
  只有 ExStream 更高。
- 不能声称对齐误差下降直接导致 accuracy 提升：C10 下游差很小。
- 不能声称总计算或能耗降低：VAE 总计算高于 Direct + Base，且未测能耗。
- 不能外推到 label shift / covariate shift：本轮只保留 IID。
- 只有 3 个种子；<1 pp 的差异不应作为定论。
- 训练 CE 是最后 epoch 参数更新过程中的样本加权平均，不是固定轮末
  模型对训练集的重评；各方法训练数据不同，不能单独用于方法排名
  （Fig.7 仅描述拟合与测试表现）。
- 未测量推理阶段通信、模型部署/下行通信与能耗。
