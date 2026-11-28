"""IEEE 双栏正文组合图: (a) 累计上行特征载荷 + (b) 云端 MLP 训练计算量

只重绘图形，不重跑实验:
  (a) 逐轮累加结果 JSON 中 communication.entries[*].breakdown.features
  (b) 读取 figures/compute_budget.json 的 cloud_init + cloud_train

两项统计都再用闭式公式独立核对:
  payload_MB(r) = (r + 1) * 980 * D / 1e6
  cloud_TFLOPs  = 81 * 5 * 980 * (4 D H + 6 H C) / 1e12,  H = 512

输出 fig_resource_costs.pdf（矢量、字体嵌入）与 600 dpi PNG 预览。
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

RESULTS = Path("vae_streaming/results")
FIGURES = Path("vae_streaming/figures")

DATASETS = ["cifar10", "cifar100"]
DS_LABELS = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}
METHODS = ["dm", "exstream", "online_reservoir"]
REPS = ["vae", "pixel"]
DIM = {"vae": 1024, "pixel": 3072}
NCLASS = {"cifar10": 10, "cifar100": 100}
REP_LABEL = {"vae": "VAE latent", "pixel": "Pixel"}
COLOR = {"vae": "#0072B2", "pixel": "#D55E00"}
NUM_ROUNDS = 80
N_REPS_ROUND = 980
HIDDEN = 512


def setup_style():
    plt.rcParams.update({
        "font.family": "Liberation Sans",   # Arial 度量兼容
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "hatch.linewidth": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
    })


def _result_path(ds, rep, method, tag, seed):
    """像素结果可能写在 results/<ds>/pixel/ 或旧路径 results/<ds>/iid/。"""
    name = f"{method}_{tag}_seed{seed}.json"
    sub = "" if rep == "vae" else "pixel/"
    p = RESULTS / ds / sub / "iid" / name
    if p.exists():
        return p
    alt = RESULTS / ds / "iid" / name
    return alt if alt.exists() else p


def _representation(d):
    return ((d.get("summary") or {}).get("representation")
            or (d.get("config") or {}).get("representation") or "vae")


def _load_result(ds, rep, method, tag, seed):
    """读结果并核对表示，避免把旧布局的 pixel 文件当成 VAE。"""
    p = _result_path(ds, rep, method, tag, seed)
    d = json.loads(p.read_text())
    actual = _representation(d)
    assert actual == rep, f"{p} 属于 {actual}，请求 {rep}"
    return d


def feature_payload(tag, seed):
    """逐次累加上行 features 字节（以 MB 计）"""
    payload = {}
    for rep in REPS:
        entries = _load_result("cifar10", rep, "dm", tag, seed)[
            "communication"]["entries"]
        cum, total = [], 0.0
        for e in entries:
            total += e["breakdown"]["features"] / 1e6
            cum.append(total)
        assert len(cum) == NUM_ROUNDS + 1, f"{rep} 条目数不符: {len(cum)}"
        payload[rep] = np.asarray(cum)
        # 闭式核对: (r + 1) * 980 * D / 1e6
        expect = (np.arange(NUM_ROUNDS + 1) + 1) * N_REPS_ROUND * DIM[rep] / 1e6
        assert np.allclose(payload[rep], expect, atol=1e-6), f"{rep} 载荷与公式不符"
    # 表示只由特征维度决定，与数据集 / 方法无关
    for ds in DATASETS:
        for rep in REPS:
            for m in METHODS:
                if not _result_path(ds, rep, m, tag, seed).exists():
                    continue
                entries = _load_result(ds, rep, m, tag, seed)[
                    "communication"]["entries"]
                tot = sum(e["breakdown"]["features"] for e in entries) / 1e6
                assert abs(tot - payload[rep][-1]) < 1e-6, f"{ds}/{rep} 载荷不一致"
    return payload


def cloud_costs(budget_json):
    """云端 MLP 训练计算量（Base 初始拟合 + 80 轮在线训练）"""
    rows = json.loads(budget_json.read_text())
    costs = {}
    for ds in DATASETS:
        for rep in REPS:
            vals = [r["cloud_init"] + r["cloud_train"] for r in rows
                    if r["dataset"] == ds and r["representation"] == rep]
            assert len(vals) == len(METHODS), f"{ds}/{rep} 记录数不符"
            spread = max(vals) - min(vals)
            assert spread < 1e-9, f"{ds}/{rep} 云端预算随方法变化: {spread}"
            closed = (81 * 5 * N_REPS_ROUND
                      * (4 * DIM[rep] * HIDDEN
                         + 6 * HIDDEN * NCLASS[ds]) / 1e12)
            assert abs(vals[0] - closed) < 1e-3, (
                f"{ds}/{rep} 统计值 {vals[0]:.4f} 与闭式 {closed:.4f} 不符")
            costs[(ds, rep)] = float(np.mean(vals))
    return costs


def plot(payload, costs, out_dir):
    fig = plt.figure(figsize=(7.16, 2.92))
    axa = fig.add_axes([0.083, 0.30, 0.392, 0.565])
    axb = fig.add_axes([0.588, 0.30, 0.385, 0.565])

    # ---------------- (a) 累计上行特征载荷 ----------------
    rounds = np.arange(NUM_ROUNDS + 1)
    axa.plot(rounds, payload["pixel"], ls=(0, (3.6, 1.8)), lw=1.2,
             color=COLOR["pixel"], marker="s", ms=3.6, markevery=20,
             label=REP_LABEL["pixel"], zorder=3)
    axa.plot(rounds, payload["vae"], ls="-", lw=1.2, color=COLOR["vae"],
             marker="o", ms=3.4, markevery=20, label=REP_LABEL["vae"],
             zorder=3)
    for rep in REPS:
        y = payload[rep][-1]
        axa.annotate(f"{y:.1f}", (NUM_ROUNDS, y), xytext=(6, 0),
                     textcoords="offset points", ha="left", va="center",
                     fontsize=8.5, color=COLOR[rep])
    axa.set_xlim(-1, 91)
    axa.set_xticks([0, 20, 40, 60, 80])
    axa.set_ylim(0, 265)
    axa.set_yticks([0, 50, 100, 150, 200, 250])
    axa.set_xlabel("Completed streaming rounds")
    axa.set_ylabel("Cumulative feature payload (MB)")

    # ---------------- (b) 云端 MLP 训练计算量 ----------------
    pos = np.arange(len(DATASETS))
    width = 0.30
    for k, rep in enumerate(REPS):
        vals = [costs[(ds, rep)] for ds in DATASETS]
        bars = axb.bar(pos + (k - 0.5) * width, vals, width,
                       color=COLOR[rep],
                       alpha=1.0 if rep == "vae" else 0.55,
                       edgecolor=COLOR[rep], linewidth=0.7,
                       hatch=None if rep == "vae" else "//", zorder=3)
        for b, v in zip(bars, vals):
            axb.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v),
                         xytext=(0, 2.5), textcoords="offset points",
                         ha="center", va="bottom", fontsize=8.5)
    top = max(costs.values())
    axb.set_ylim(0, top * 1.12)
    axb.set_xticks(pos)
    axb.set_xticklabels([DS_LABELS[ds] for ds in DATASETS])
    axb.set_xlim(-0.55, 1.55)
    axb.set_yticks([0, 1, 2])
    axb.set_ylabel("Cloud MLP training cost (TFLOPs)")

    for ax, tag in ((axa, "(a)"), (axb, "(b)")):
        ax.grid(axis="y", color="0.85", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.text(0.0, 1.03, tag, transform=ax.transAxes, fontsize=9,
                fontweight="bold", ha="left", va="bottom")

    # ---------------- 共用图例 ----------------
    handles = [
        Line2D([], [], color=COLOR["vae"], lw=1.2, marker="o", ms=3.4,
               label=REP_LABEL["vae"]),
        Line2D([], [], color=COLOR["pixel"], lw=1.2, marker="s", ms=3.6,
               ls=(0, (3.6, 1.8)), label=REP_LABEL["pixel"]),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.005), handlelength=2.6,
               columnspacing=3.0)

    pdf = out_dir / "fig_resource_costs.pdf"
    png = out_dir / "fig_resource_costs.png"
    fig.savefig(pdf, format="pdf")
    fig.savefig(png, dpi=600)
    plt.close(fig)
    print(f"写出 {pdf}")
    print(f"写出 {png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="ep80v2")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budget-json", default=str(FIGURES / "compute_budget.json"))
    ap.add_argument("--out", default=str(FIGURES))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_style()

    payload = feature_payload(args.tag, args.seed)
    costs = cloud_costs(Path(args.budget_json))

    print("核对: 累计上行特征载荷 (MB)")
    for rep in REPS:
        print(f"  {REP_LABEL[rep]:<10} r=0 {payload[rep][0]:.5f}  "
              f"r=80 {payload[rep][-1]:.2f}  "
              f"节省 {1 - payload['vae'][-1] / payload['pixel'][-1]:.1%}")
    print("核对: 云端 MLP 训练计算量 (TFLOPs)")
    for ds in DATASETS:
        print(f"  {DS_LABELS[ds]:<9} "
              + "  ".join(f"{REP_LABEL[r]} {costs[(ds, r)]:.4f}" for r in REPS))

    plot(payload, costs, out_dir)


if __name__ == "__main__":
    main()
