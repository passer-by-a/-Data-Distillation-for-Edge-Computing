# Paper results: streaming latent distillation for edge–cloud classification

本目录是论文 “Performance Evaluation and Results” 部分的可复现实验包。
所有表格、图与结论都由原始 run JSON 重新导出；不覆盖、不删除历史结果。

## 1. 代码与环境

- 代码版本：`6f622bf` + 本轮未提交修复（ExStream r0 计数、消融开关、
  Raw Base/val 字段、预算超采样）。`manifest.csv` 的
  `git_commit / git_dirty / git_diff_sha1` 逐 run 记录这一点。
- 环境：Python 3.12，PyTorch（CUDA），单卡 RTX 4090 D 24 GB；
  数据与划分由 `vae_streaming/data/causal_stream.py` 固定。
- 不删除任何旧 checkpoint 或旧结果；旧批次仅通过 tag 区分。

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
  `verification_report.json` 用它对消融/预算 run 做共享轨迹核对。
- 实际冻结归一化的 mean/std 见 `resources/normalization_stats.csv` 与
  `resources/normalization/*.npz`（由对应 Base VAE 与 r0 重建）。
- 代表集本身没有单独的 held-out accuracy；报告的是 DM/KIP 的训练损失、
  cloud train loss 与逐轮 val/test 指标。

## 3. 复用、修复与重跑

| 内容 | 处理 |
|---|---|
| DM-Multi / KIP 主结果（`hist490ep10_noinit`） | 复用已有 3-seed 结果 |
| ExStream 主结果 | **重跑**为 `hist490ep10_noinit_exfix`：修复空初始化 r0 批次被初始化与常规插入重复计数（旧结果 counts_sum 首轮 980、末轮 39690） |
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
少于 M，只在最大类上确定性重复补齐（CIFAR-100 末轮 489 → 1 个重复），
随机数由 `seed + 7919·(t+1)` 固定。DM 的真实目标仅当前批次，不读取
Replay；VAE 的 Replay 与在线更新轨迹与 full 完全相同。

## 4. 输出与图表映射

| 文件 | 内容 | 原始 run |
|---|---|---|
| `manifest.csv` / `.json` | 逐 run：commit、配置哈希、stream id、起止轮、状态、路径 | 全部 |
| `configs/main/*.yaml` | 主协议配置 | — |
| `configs/effective/*.json` | 每个 run 的实际完整配置 | 全部 |
| `main/main_results.*`, `tables/main.csv` | 主表：3 VAE 方法 + 两种 Direct upload | `hist490ep10_noinit`、`hist490ep10_noinit_exfix`、`direct_upload_no_base`、`direct_upload_base` |
| `main/per_seed_metrics.csv` | 逐 seed 指标（含曲线外全部字段） | 全部 |
| `ablations/ablation_results.*` | 4 组消融 + 相对 full 的配对差 | `ablate_*` + full |
| `budgets/budget_results.*` | M=245/490/980 精度与资源 | `budget245/980` + M=490 |
| `resources/resource_costs.*` | 初始化/在线分项 TFLOPs、通信、耗时、峰值显存 | 主表 run |
| `alignment/alignment_diagnostics.csv` | 每次 encoder 更新的锚点数、fit/heldout、前后误差、截断比例、类中心误差 | full DM-Multi 3 seeds |
| `alignment/anchor_coverage*.csv` | 逐更新轮、逐类锚点覆盖（重放数据流与 replay 种子重建） | full DM-Multi 3 seeds |
| `alignment/paired_accuracy_diff.csv` | 逐 seed、逐轮 full − no_alignment 准确率差 | full / no_alignment |
| `verification_report.json` | 数据流唯一、计数守恒、共享编码器轨迹、Base/验证集隔离等逐项核查 | 全部 |
| `resources/normalization_stats.csv` + `normalization/*.npz` | 实际冻结归一化的 mean/std（由 Base VAE + r0 重建，未参与训练） | 主表 DM-Multi 3 seeds |
| `figures/fig1_main_online_accuracy.*` | 主实验 online accuracy 曲线（4 路线） | 主表 tags |
| `figures/fig2_ablation_curves.*` | full / frozen / no_alignment / current_only 曲线 | `ablate_*` + full |
| `figures/fig3_alignment.*` | heldout 前后误差 + full−no_alignment 配对差 | full / no_alignment |
| `figures/fig4_cumulative_communication.*` | 实际累计通信（online 与含 Base 口径） | 主表 tags |
| `figures/fig5_staged_compute.*` | 分阶段计算量（完整 / 仅在线） | 主表 tags |
| `figures/fig6_budget_tradeoff.*` | M=245/490/980 上传量—online acc 权衡 | `budget245/980` + M=490 |
| `tables/*.tex` | 可直接复制的 LaTeX（booktabs） | 以上聚合 |

## 5. 成本统计口径

- 1 次乘加 = 2 FLOPs；模型算子由 `torch.utils.flop_counter` 在 CPU 上实测，
  再按 run JSON 中实际步数/样本数换算。训练按“前向+反向”统计。
- 分项：Base 模型训练、云端初始拟合（若有）、在线 VAE 更新、当前/Replay
  编码、锚点编码与对齐拟合、代表更新、云端每轮训练。
- DM 的随机 MLP 参数冻结，但代表输入需要梯度，单独测量 input-grad
  backward；DM-Multi 按实际 3 个映射计。
- KIP 的核矩阵、闭式解、反向与 ExStream 的类内距离均计入；不使用
  profiler 不支持时记 0 的做法。
- 通信使用真实序列化消息长度（`theoretical_bytes`）；MB=10^6 bytes。
  初始化通信与在线流式通信分开记录。统计只覆盖训练阶段的上行特征消息，
  不含模型部署、下行更新或推理阶段通信。
- 未单独剔除首轮 CUDA 预热；wall-clock 随环境和并发变化，FLOPs 与
  消息字节是可复核的主量。
- 耗时来自 run 自身的阶段计时（CUDA 阶段边界同步）；test/val 编码、
  checkpoint I/O 与绘图单列，不计入部署学习成本。主实验复用初始 VAE
  缓存时 `Base s=0`（只发生缓存读取）；FLOPs 仍按 30 epoch 计入 Base
  训练，wall-clock 不包含首次 Base 训练。
- 主表 VAE run 为独立运行；新增消融/预算/直传 run 与另一组实验并行执行，
  其 wall-clock 会受 GPU 竞争影响，资源表中标注为 indicative；FLOPs 与
  通信不受并发影响。
- 峰值显存是整进程 `torch.cuda.max_memory_allocated`，当前实现未把
  边缘/云端阶段拆成独立读数；模型参数与激活的分别占用未单独测量，
  因此不报告“边缘峰值/云端峰值”的拆分值。
- Direct upload + Base 的 Base 图像在边缘标准化为 INT8 像素特征后上传
  （C10/C100 约 30.24 MB），云端训练 30 epoch；这与 VAE Base 在边缘训练
  的位置不同，资源表把它计入初始化通信与云端 Base 训练 FLOPs。
- 不报告能耗结论；未测量推理阶段通信。

## 6. 复现

```bash
# 新增实验（已有 DM-Multi/KIP 主结果不重跑）
bash paper_results/scripts/run_paper_experiments.sh

# 导出
python paper_results/scripts/export_metrics.py
python paper_results/scripts/export_anchor_coverage.py
python paper_results/scripts/export_normalization.py
python paper_results/scripts/export_figures.py
python paper_results/scripts/verify_consistency.py
```

## 7. 结果支持的结论

完整报告见 `conclusions.md`；每条结论都能指到具体表/图/日志：

- 主结果（表 `main`、图 1）：ExStream 末轮最好（C10 80.22±0.15，
  C100 39.62±0.82），KIP 仅 C10 online average 略高；三者通信相同
  （40.72 MB）。
- Direct + Base（表 `main`、图 4/6）：Base 30 epoch 提升 online
  +8.91/+10.00 pp（C10/C100）与末轮 +3.96/+6.45 pp，但上传 151.25 MB；
  ExStream 在 27% 通信下末轮高 5.97/0.80 pp。Direct + Base 在 C100
  末轮高于 DM/KIP，不能笼统说 latent 全胜。
- 机制消融（表 `ablation`、图 2/3）：frozen 末轮 −3.66/−4.63；
  no_alignment −0.64±0.59 / −2.66±0.60；current_only **+1.63/+4.36**。
  在 IID 80 轮下，历史代表压缩没有收益；current_only 是最强基线。
  这是负结果，不能宣称历史记忆提高 accuracy。
- 对齐（`alignment/*`、图 3）：held-out 相对误差 C10 0.213→0.174、
  C100 0.274→0.227；下游收益 C10 很弱、C100 明显，不能把误差下降
  直接当作 accuracy 提升。
- 预算（表 `budget`、图 6）：M=245/490/980 在 C10 几乎重合；
  C100 M=245 低 1.32 pp，M=980 无收益。M=980 在 2× 通信/步数下不推荐。
- 资源（表 `resource`、图 5）：VAE 总计算 1.82–1.89 PFLOPs，略高于
  Direct + Base 的 1.73 PFLOPs；可以声称通信降低（40.72 vs 151.25 MB），
  不能声称总计算或能耗降低。峰值显存未做边缘/云拆分。
