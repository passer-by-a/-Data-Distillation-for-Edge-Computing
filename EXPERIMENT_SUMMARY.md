# 实验结果总结

> 更新：2026-11-26。当前主结果只保留最新一轮 **80 轮、9 方法 × 3 种子**
> 的 CIFAR-10 / CIFAR-100 IID 流式实验（主体批次 `sup80v2`，
> CIFAR-10 的 `dm_multi`/`gcr` 为 `sup80v3`）；
> 更早的 5 轮 / 40 轮 / 392 轮、u2 无标签、label-shift 旧分组等实验产物已删除；
> 无标签协议（`unlabeled_after_base` / 伪标签 Teacher）的代码、配置与测试也已移除。

---

## 1. 两阶段概览

| 阶段 | 数据访问 | Encoder | 代表预算 | 代表方法 |
|---|---|---|---|---|
| 第一阶段 `vae_bdm/` | 49k 全量离线 | 冻结 | 490 / 980 / 2450 / 4900 | Random、K-means、Moment、Batch DM |
| 第二阶段 `vae_streaming/` | 严格因果：Base 20% + 80 轮流式 | 每 2 轮在线更新 | 980 | 9 种（见第 4 节） |

两阶段特征均为 `16×8×8 = 1024` 维；云端口径一致（MLP + AdamW + 余弦退火）。

---

## 2. 第一阶段结果（冻结 49k VAE，10:1）

结果文件：`vae_bdm/results/*_baselines_r10.json`、
`*_sweep.json`、`*_quant.json`；图片：`vae_bdm/figures/v2/`。

| 方法 | CIFAR-10 Top-1 | CIFAR-100 Top-1 |
|---|---:|---:|
| Full（49k） | **90.19±0.19** | **61.56±0.15** |
| Random | 89.90±0.03 | 58.30±0.13 |
| K-means | 90.09±0.05 | 59.23±0.20 |
| K-means + Moment | 90.05±0.09 | 60.85±0.07 |
| Batch DM（原版 DM） | 90.06±0.06 | 59.61±0.25 |

压缩比扫描（3 云端种子，Top-1）：

| 数据集 | 压缩比 | M | Random | K-means | K-means+Moment | Full |
|---|---|---:|---:|---:|---:|---:|
| C10 | 50:1 | 980 | 89.53 | **89.66** | 89.22 | 90.19 |
| C10 | 100:1 | 490 | 89.27 | **89.58** | 89.26 | 90.19 |
| C100 | 20:1 | 2450 | 55.49 | 59.13 | **59.68** | 61.56 |
| C100 | 50:1 | 980 | 48.72 | 58.36 | **58.72** | 61.56 |

结论：冻结 VAE 下，固定随机特征 DM 已接近质心方法；CIFAR-100 上 Moment 校准收益最大。

---

## 3. 第二阶段协议（`sup80v2`）

从 `data.load_split` 的 49,000 / 1,000 / 10,000 划分出发：

- Initial Base = 20%，**按类独立 `round(20%)`**：
  - CIFAR-10 每类 977–983，合计 **9,800**；流式 80 × 490 = 39,200。
  - CIFAR-100 每类 97–99，合计 **9,801**；流式 490/489 混合，合计 39,199。
  - 两数据集累计覆盖均 49,000；类间配额不严格相等（A5，见第 8 节）。
- 在线 VAE 每 2 轮更新一次：40 次 × 150 步，batch 128，Replay 占 batch 25%。
- 云端每次更新固定 5 epoch（980 代表约 20 步），不做逐轮验证集选优。
- 代表预算 980（最终 49,000/980 ≈ 50:1）；通信主口径 `full_sync` + INT8，
  每轮 993.8 KiB，80 轮累计 **80,498 KiB**（约 82.4 MB）。
- 跨版本对齐：类内交替划分锚点的对角仿射 `z_new ≈ a⊙z_old+b`；
  held-out 相对误差 C10 0.152 / C100 0.220。
- 测试集只做评估；不进入 VAE、统计记忆、代表集或蒸馏。

协议细节与实现说明见 `vae_streaming/README.md`。

---

## 4. 第二阶段方法（9 种）

| 方法 | 代表集机制 |
|---|---|
| `dm` | 冻结随机 MLP 特征空间中的逐类均值匹配（Replay+Current 精确目标） |
| `dm_multi` | 3 个不同随机 MLP 的 DM 损失平均 |
| `online_kmeans` | 固定预算流式类内质心 |
| `online_moment` | 质心 + 解析式类均值/方差校准 |
| `online_reservoir` | 类平衡原始图像缓冲，每轮用当前 Encoder 重编码 |
| `online_reservoir_latent` | 只保存潜变量、不重编码的诊断变体 |
| `kip` | 潜空间 RBF 核岭回归（闭式解 + 对 support 反传） |
| `exstream` | 类缓冲满时合并类内最近的两个旧代表 |
| `gcr` | 真实潜特征候选池（4× 预算）+ 梯度内积 facility-location 选择 |

所有方法共享同一 Initial Base VAE、同一数据流、同一代表预算与同一云端训练预算；
方法间差异只来自代表集构建与蒸馏目标。

---

## 5. 第二阶段结果（80 轮，3 seeds，IID）

> 逐种子明细：`vae_streaming/results/<dataset>/iid/*_sup80v{2,3}_seed{42,43,44}.json`。
> 批次：CIFAR-10 的 `dm_multi`/`gcr` 为 `sup80v3`，其余为 `sup80v2`；
> Pixel 配对固定取 `sup80v3`（见 5.3）。
> 汇总表：`results/cifar10/main_table_multi_seed_v2.md`、
> `results/cifar100/main_table_multi_seed_v2.md`。

### 5.1 CIFAR-10

| 方法 | 初始 | 最终 | 在线平均 | 最终 F1 | INT8 | 方差比 | 对齐误差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| dm | 76.25±0.42 | 79.51±0.42 | 76.72±0.77 | 79.64±0.43 | 79.53±0.47 | 2.164±0.156 | 0.152±0.006 |
| dm_multi | 76.25±0.42 | 79.64±0.31 | 76.73±0.83 | 79.78±0.32 | 79.66±0.29 | 4.111±0.240 | 0.152±0.006 |
| online_kmeans | 76.25±0.42 | 78.55±0.40 | 75.94±0.16 | 78.27±0.49 | 78.32±0.37 | 0.075±0.015 | 0.152±0.006 |
| online_moment | 76.25±0.42 | 77.23±1.14 | 75.67±1.11 | 77.14±1.09 | 77.21±1.11 | 1.000±0.000 | 0.152±0.006 |
| online_reservoir | 76.25±0.42 | 78.81±0.13 | 76.56±0.43 | 78.67±0.19 | 78.76±0.10 | 7.056±0.434 | 0.152±0.006 |
| online_reservoir_latent | 76.25±0.42 | 79.66±0.98 | 76.86±0.49 | 79.53±1.08 | 79.66±0.99 | 0.976±0.032 | 0.152±0.006 |
| kip | 76.25±0.42 | 79.37±0.69 | 77.13±0.39 | 79.19±0.65 | 78.93±0.41 | 0.201±0.002 | 0.152±0.006 |
| exstream | 76.25±0.42 | **81.07±0.38** | **77.83±0.46** | **81.13±0.32** | **81.07±0.34** | 6.932±0.228 | 0.152±0.006 |
| gcr | 76.25±0.42 | 80.08±0.65 | 76.49±0.41 | 80.01±0.67 | 80.07±0.65 | 2.518±0.169 | 0.152±0.006 |

### 5.2 CIFAR-100

| 方法 | 初始 | 最终 | 在线平均 | 最终 F1 | INT8 | 方差比 | 对齐误差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| dm | 28.38±0.24 | 37.07±0.80 | 36.01±0.68 | 36.65±1.21 | 37.07±0.78 | 2.478±0.068 | 0.220±0.015 |
| dm_multi | 28.38±0.24 | 37.36±0.88 | 36.26±0.79 | 37.32±1.21 | 37.38±0.90 | 4.791±0.140 | 0.220±0.015 |
| online_kmeans | 28.38±0.24 | 32.08±0.60 | 33.03±0.56 | 31.29±0.83 | 31.43±0.20 | 0.057±0.003 | 0.220±0.015 |
| online_moment | 28.38±0.24 | 33.44±0.11 | 34.55±0.37 | 31.47±0.11 | 33.14±0.10 | 1.000±0.000 | 0.220±0.015 |
| online_reservoir | 28.38±0.24 | 32.73±0.59 | 32.62±0.66 | 32.14±0.53 | 32.69±0.59 | 9.162±0.278 | 0.220±0.015 |
| online_reservoir_latent | 28.38±0.24 | 29.52±0.85 | 30.47±0.65 | 28.09±0.80 | 29.54±0.81 | 0.929±0.053 | 0.220±0.015 |
| kip | 28.38±0.24 | 35.23±0.20 | 34.84±0.61 | 34.29±0.18 | 34.75±0.46 | 0.418±0.038 | 0.220±0.015 |
| exstream | 28.38±0.24 | **41.39±0.25** | **38.54±0.30** | **41.31±0.46** | **41.37±0.28** | 7.882±0.206 | 0.220±0.015 |
| gcr | 28.38±0.24 | 35.10±0.52 | 34.32±0.49 | 34.51±0.56 | 35.12±0.55 | 2.626±0.032 | 0.220±0.015 |

---

## 6. 结论

1. **ExStream 在两个数据集上均为最优**：C10 81.07（+4.8）、C100 41.39（+13.0）。
2. **CIFAR-10 第二梯队接近**：gcr、reservoir_latent、dm_multi、dm、kip 在 0.8 点内；
   CIFAR-100 上 DM 系（37.36 / 37.07）明显优于质心类方法（32–33）。
3. **INT8 列的口径**：云端模型在 INT8 回传特征上训练，表内“INT8”是只把
   测试输入再量化后的末轮结果。按 seed 平均，三种核心方法
   （dm / exstream / online_reservoir）在两个数据集、两种表示上的末轮差
   最大 0.04 pp（逐 seed 最大 0.08 pp）；其余方法差异更大
   （C10 KIP 0.44、C100 KIP 0.48、
   C100 K-means 0.65），不能概括为“所有方法 ≤0.3 点”。
4. **通信完全相同**：full sync 980×1024×INT8，80 轮累计 80,498 KiB（约 82.4 MB），
   方法比较不掺杂通信预算差异。
5. **初始点已统一**：所有方法共享同一 Initial Base VAE，
   初始精度 C10 76.25±0.42、C100 28.38±0.24。
6. **方差比与对齐误差是方法特征**：K-means 强烈收缩，ExStream/Reservoir 扩张，
   DM 系居中；对齐误差由协议决定，方法间共享。

---

## 7. 产物与复现

- 结果：`vae_streaming/results/{cifar10,cifar100}/iid/<method>_sup80v2_seed{42,43,44}.json`
  （CIFAR-10 的 `dm_multi`/`gcr` 为 `sup80v3`；像素对照见第 9 节）
- 汇总：`vae_streaming/results/{cifar10,cifar100}/main_table_multi_seed_v2.md`
- checkpoint：`vae_streaming/checkpoints/<dataset>/iid/seed<seed>/<method>_sup80v2/`
  （同样，CIFAR-10 的 `dm_multi`/`gcr` 为 `sup80v3`）
- 复现命令：

```bash
python -m vae_streaming.experiments.run_iid \
  --config vae_streaming/configs/cifar10_supervised_multi80_u2.yaml \
  --methods dm,dm_multi,online_kmeans,online_moment,online_reservoir,online_reservoir_latent,kip,exstream,gcr \
  --seeds 42,43,44 --rounds 80 --tag sup80v2

python -m vae_streaming.experiments.run_iid \
  --config vae_streaming/configs/cifar100_supervised_multi80_u2.yaml \
  --methods dm,dm_multi,online_kmeans,online_moment,online_reservoir,online_reservoir_latent,kip,exstream,gcr \
  --seeds 42,43,44 --rounds 80 --tag sup80v2
```

---

## 8. 注意与限制

1. **类平衡取整**：C10 每类 977–983、C100 每类 97–99，类间不严格相等；
   引用“每类 20%”时必须注明实际配额。
2. **20% Base 是共同瓶颈**：初始 VAE 只见约 9,800 张图，增加轮数不能补齐编码器上限。
3. **3 个种子共享同一数据流与 Base 索引**：种子方差只覆盖 VAE 初始化、
   DM 随机特征与云端训练。方法差距小于约 1 点时不宜下强结论。
4. **对角仿射是近似**：C10 held-out 相对误差 0.152、C100 0.220；
   对齐后的统计量标记为 `estimated=True`，不代表真实历史图像的重编码结果。
5. **主口径是 full sync**：patch 10% 仅保留实现，未进入主表；
   `reencode + patch` 组合已被显式拒绝。
6. **GCR 显存随候选池平方增长**：当前 4×980 池分块计算可用；
   若预算扩到 9,800，全池矩阵约需 6.1 GB。
7. **Shift 场景无最新结果**：label_shift 的历史类分组已修复（排除当前块），
   covariate_shift 代码保留，但当前只报告 IID；引用前需重新运行。
8. **GCR 数值已按修复后实现重跑**（`cov` 初值 0、分块相似度），
   与旧版结果不可直接混用。
9. **边缘耗时不能直接作为冷启动横比**：`edge_total_sec` 在 Base 命中缓存时把
   Base 训练记为 0，也不含 Base 特征生成与初始 K-Means；论文请分别报告
   `edge_base_build_sec`（一次性 Base 构建）与 `edge_online_sec`（80 轮在线更新）。
10. **KL 日志口径已修正**：旧版验证先沿通道求和再平均，与训练的全元素均值
    相差 16 倍（16 个潜通道）；现已统一为 `.mean()`。旧 JSON 的 KL 曲线不能
    直接与新结果比较，分类准确率不受影响。
11. **重新运行时的路径**：pixel 结果写入 `results/<dataset>/pixel/...`，断点写入
    `checkpoints/<dataset>/pixel/...`；VAE 保留旧路径以兼容历史结果。写入前会
    检查已有文件/断点的表示，不一致时直接报错而不是静默覆盖。

---

## 9. 补充：VAE 潜空间 vs 原始像素空间（`representation=pixel`）

同一协议下把表示换成标准化原始像素（3×32×32=3072 维，云端 MLP 3072→512），
DM（Plain）、DM（Multi-MLP）、ExStream、GCR、Reservoir 五方法各 3 seeds；
像素轨迹 tag `pix80v3`，VAE 轨迹 CIFAR-100 用 `sup80v2`、CIFAR-10 用 `sup80v3`。
完整表格、自检与配对差见
`vae_streaming/results/pixel_vs_vae_comparison.md`，逐 seed 配对表见
`vae_streaming/results/pixel_vs_vae_per_seed.md`。

- 像素 Base 准确率 C10 33.95±0.23、C100 10.56±0.42，显著低于 VAE 的
  76.25±0.42 / 28.38±0.24；80 轮内五种方法平均只提升约 2.3–2.6 pp。
- Pixel − VAE 的末轮差：C10 −41.8 至 −46.8 pp、C100 −21.6 至 −28.0 pp，
  全部未达到“末轮差与在线平均差均 ≥ −1.0 pp”的工程判据；差距主要在 Base 阶段形成。
- 去掉 VAE 后策略相对收益（末轮，相对 Reservoir）：C10 为
  DM −1.46、DM-Multi −0.24、ExStream −2.84、GCR +0.77 pp（Reservoir 反超
  DM/ExStream，仅 GCR 仍略高）；C100 为 DM +3.94、DM-Multi +4.28、
  ExStream +2.32、GCR −0.01 pp（ExStream 优势由 8.66 收窄到 2.32，GCR 基本归零）。
- DM-Multi 与 Plain DM 在两个表示下差异均在约 1 pp 内。
- 预算口径：固定 980 代表时像素每轮上传 3,010,560 B，为 VAE 1,003,520 B 的 3 倍；
  80 轮累计约 245 MB vs 82.4 MB（含标签与量化元数据）。
- 逐 seed 配对（两侧 tag、末轮准确率、在线平均、配对差）由
  `python -m vae_streaming.experiments.verify_pixel_vs_vae` 从本地 JSON 生成：
  `vae_streaming/results/pixel_vs_vae_per_seed.md`。脚本同时校验
  (dataset, method, representation, seed) 唯一性、Base 指纹、流指纹、
  `round_sizes`、完成轮数与云端预算；三种核心方法在 42/43/44 上均完整配对。
- 论文结论限定为：“在 980 个代表、每轮 5 个 epoch、当前云端 MLP 下，
  监督 VAE 潜表示比固定标准化的展平 RGB 获得更高准确率。”该比较中两组
  代表数量相同，但像素的特征载荷（3×32×32=3072）是 VAE（1024）的 3 倍。
