"""IEEE 单栏资源对比图（拆分版）

五张独立的 1:1 方图:
  fig_resource_payload.pdf          : 累计上行特征载荷（VAE vs 原图直传）
  fig_resource_compute_cifar10.pdf  : CIFAR-10 计算量（不含 VAE 训练）
  fig_resource_compute_cifar100.pdf : CIFAR-100 计算量（不含 VAE 训练）
  fig_resource_method_cifar10.pdf   : CIFAR-10 累计计算量（不含在线 VAE 重训）
  fig_resource_method_cifar100.pdf  : CIFAR-100 累计计算量（不含在线 VAE 重训）
  后两张额外含原图直传基线（Raw upload，斜线填充，云端为小 ResNet）

计算量口径（TFLOPs，堆叠）:
  Base 初始化 + 在线表示维护 + 代表更新 + 云端训练。
  两套对照口径: 不含 VAE 训练；纯方法口径再扣除编码器（含查询/代表重编码）。

上行载荷按结果 JSON 的真实逐次 features 字节累计:
  VAE 每次 490 × 1024 INT8；原图直传 Base 9800 × 3072，之后每轮 490 × 3072。
  载荷图从 Base 上传（x=0）开始，累计 Base + 80 轮的全部上行载荷；
  init_fit=False 时没有 Base 段，从第 1 轮开始累计。

只重绘图形，不重跑实验；数据来自结果 JSON 与 figures/compute_budget.json。
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path("vae_streaming/results")
FIGURES = Path("vae_streaming/figures")

DATASETS = ["cifar10", "cifar100"]
DS_LABELS = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}
# 主线方法：DM-Multi / KIP / ExStream
COMPARE_METHODS = ["dm_multi", "kip", "exstream"]
# 纯方法图额外加入原图直传基线作为参照
METHOD_ONLY_GROUPS = COMPARE_METHODS + ["raw_upload"]
METHOD_LABELS = {"dm_multi": "DM-Multi", "kip": "KIP",
                 "exstream": "ExStream", "raw_upload": "Raw upload"}
ALL_METHODS = COMPARE_METHODS
VAE_TAG = {"cifar10": "hist490ep10_noinit", "cifar100": "hist490ep10_noinit"}
RAW_TAG = "raw_resnet_ep10_noinit"
DIM = {"vae": 1024, "raw": 3072}
NCLASS = {"cifar10": 10, "cifar100": 100}
NUM_ROUNDS = 80
VAE_PER_SYNC = 490
HIDDEN = 512

COMPONENTS = ["base", "online_repr", "rep_update", "cloud_train"]
COMP_LABELS = {"base": "Base init", "online_repr": "Online repr",
               "rep_update": "Rep update", "cloud_train": "Cloud train"}
COMP_COLORS = {"base": "#DEEBF7", "online_repr": "#9ECAE1",
               "rep_update": "#4292C6", "cloud_train": "#08519C"}
REP_LABEL = {"vae": "VAE latent", "raw": "Raw upload"}
COLOR = {"vae": "#0072B2", "raw": "#D55E00"}


def setup_style():
    plt.rcParams.update({
        "font.family": "Liberation Sans",   # Arial 度量兼容
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
    })


def _representation(d):
    return ((d.get("summary") or {}).get("representation")
            or (d.get("config") or {}).get("representation") or "vae")


def load_vae_run(ds, method, seed):
    """按数据集的 VAE tag 读取结果。"""
    p = RESULTS / ds / "iid" / f"{method}_{VAE_TAG[ds]}_seed{seed}.json"
    if p.exists():
        d = json.loads(p.read_text())
        if _representation(d) == "vae":
            return d
    raise SystemExit(f"缺少 {ds}/vae/{method}")


def load_raw_run(ds, seed):
    p = (RESULTS / ds / "raw" / "iid"
         / f"raw_upload_{RAW_TAG}_seed{seed}.json")
    if not p.exists():
        raise SystemExit(f"缺少 {p}")
    d = json.loads(p.read_text())
    assert _representation(d) == "raw", f"{p} 表示不符"
    return d


def _init_fit(d):
    return bool((d.get("config") or {}).get("cloud", {})
                .get("init_fit", True))


def _cum_payload(d):
    cum, total = [], 0.0
    for e in d["communication"]["entries"]:
        total += e["breakdown"]["features"] / 1e6
        cum.append(total)
    assert len(cum) in (NUM_ROUNDS, NUM_ROUNDS + 1), \
        f"条目数不符: {len(cum)}"
    return np.asarray(cum)


def feature_payload(seed):
    """逐次累加上行 features 字节（以 MB 计），并做闭式与一致性核对。"""
    payload = {}
    for ds in DATASETS:
        vae_run = load_vae_run(ds, "dm_multi", seed)
        raw_run = load_raw_run(ds, seed)
        hb_vae = _init_fit(vae_run)
        hb_raw = _init_fit(raw_run)
        n_vae = NUM_ROUNDS + (1 if hb_vae else 0)
        vae_expect = (np.arange(n_vae) + 1) * VAE_PER_SYNC * \
            DIM["vae"] / 1e6
        sizes = np.asarray(raw_run["stream"]["round_sizes"], dtype=float)
        n_base = float(raw_run["stream"]["n_base"])
        raw_cum = np.cumsum(sizes)
        if hb_raw:
            raw_cum = n_base + np.concatenate(([0.0], raw_cum))
        raw_expect = raw_cum * DIM["raw"] / 1e6
        payload[("vae", ds)] = _cum_payload(vae_run)
        payload[("raw", ds)] = _cum_payload(raw_run)
        assert np.allclose(payload[("vae", ds)], vae_expect, atol=1e-6), ds
        assert np.allclose(payload[("raw", ds)], raw_expect, atol=1e-6), ds
        # 载荷只由表示维度决定，与数据集 / 方法无关
        for m in ALL_METHODS:
            got = _cum_payload(load_vae_run(ds, m, seed))
            assert abs(got[-1] - payload[("vae", ds)][-1]) < 1e-6, (ds, m)
    return payload


def compute_breakdown(budget_json):
    """读取各方法的总计算量分项（TFLOPs），返回四套口径。

    full       : 完整累计计算量（含 VAE 训练与编码器）
    no_online  : 不含在线 VAE 重训（保留 Base 训练与编码器）
    data       : 不含 VAE 训练（Base 30 epoch 与在线重训）
    pure       : 再扣除编码器（含查询 / 代表的重复编码），只剩纯方法开销
    四者都核对云端成本与闭式公式。
    """
    rows = json.loads(Path(budget_json).read_text())
    full, no_online, data, pure = {}, {}, {}, {}
    for ds in DATASETS:
        for m in COMPARE_METHODS:
            rec = [r for r in rows if r["dataset"] == ds
                   and r["representation"] == "vae" and r["method"] == m]
            assert len(rec) == 1, f"{ds}/vae/{m} 预算记录缺失"
            rec = rec[0]
            full[(ds, m)] = {k: float(rec[k]) for k in COMPONENTS}
            # 云端初始拟合发生在流式开始前，但归入 Cloud train 更贴近其
            # 语义：Base init 只保留 VAE 训练与编码器。总量不变。
            ci = float(rec["cloud_init"])
            full[(ds, m)]["base"] -= ci
            full[(ds, m)]["cloud_train"] += ci
            assert full[(ds, m)]["base"] > -1e-9, f"{ds}/{m} Base 扣除后为负"
            no_online[(ds, m)] = dict(full[(ds, m)])
            no_online[(ds, m)]["online_repr"] -= float(rec["train_online"])
            assert no_online[(ds, m)]["online_repr"] > -1e-9, \
                f"{ds}/{m} 扣除在线重训后为负"
            comp = dict(full[(ds, m)])
            comp["base"] -= float(rec["train_base"])
            comp["online_repr"] -= float(rec["train_online"])
            assert comp["base"] > -1e-9 and comp["online_repr"] > -1e-9
            data[(ds, m)] = comp
            method = dict(comp)
            method["base"] -= float(rec["enc_base"])
            method["online_repr"] -= float(rec["enc_online"])
            assert method["base"] > -1e-9, f"{ds}/{m} 扣除后为负"
            assert method["online_repr"] > -1e-9, f"{ds}/{m} 扣除后为负"
            pure[(ds, m)] = method
        # 原图直传基线：没有编码器与 VAE 训练，三套口径相同。
        # Base init 含 9800 张像素标准化与云端初始拟合，Cloud train 为
        # 80 轮 × 10 epoch 的小 ResNet 训练。
        raw_rec = [r for r in rows if r["dataset"] == ds
                   and r["representation"] == "raw"]
        assert len(raw_rec) == 1, f"{ds}/raw 预算记录缺失"
        raw_comp = {k: float(raw_rec[0][k]) for k in COMPONENTS}
        ci = float(raw_rec[0]["cloud_init"])
        raw_comp["base"] -= ci
        raw_comp["cloud_train"] += ci
        assert raw_comp["base"] > -1e-9, f"{ds}/raw Base 扣除后为负"
        full[(ds, "raw_upload")] = dict(raw_comp)
        no_online[(ds, "raw_upload")] = dict(raw_comp)
        data[(ds, "raw_upload")] = raw_comp
        pure[(ds, "raw_upload")] = dict(raw_comp)
        # 云端预算与方法无关（Base 初始拟合 + 80 轮训练 = 81 次），
        # 且与闭式公式一致
        cloud = [float(r["cloud_init"]) + float(r["cloud_train"])
                 for r in rows if r["dataset"] == ds
                 and r["representation"] == "vae"
                 and r["method"] in COMPARE_METHODS]
        assert len(cloud) == len(COMPARE_METHODS)
        assert max(cloud) - min(cloud) < 1e-9, f"{ds} 云端成本随方法变化"
        vae_recs = [r for r in rows if r["dataset"] == ds
                    and r["representation"] == "vae"]
        init_fit = bool(vae_recs[0].get("init_fit", True))
        closed = ((NUM_ROUNDS + (1 if init_fit else 0)) * 10 * VAE_PER_SYNC
                  * (4 * DIM["vae"] * HIDDEN
                     + 6 * HIDDEN * NCLASS[ds]) / 1e12)
        gap = abs(cloud[0] - closed)
        assert gap < 1e-3, (
            f"{ds} 云端统计 {cloud[0]:.4f} 与闭式 {closed:.4f} 不符")
    return full, no_online, data, pure


def plot_payload(payload, out_dir):
    """累计下行载荷：含 Base 时 x=0 为 Base 上传，否则从第 1 轮起。"""
    fig = plt.figure(figsize=(3.5, 3.5))
    ax = fig.add_axes([0.165, 0.13, 0.815, 0.82])

    cum = {rep: {ds: payload[(rep, ds)] for ds in DATASETS}
           for rep in ("raw", "vae")}
    n_raw = len(cum["raw"]["cifar10"])
    n_vae = len(cum["vae"]["cifar10"])
    assert n_raw == n_vae, "VAE 与 Raw 的同步次数不一致"
    has_base = n_raw == NUM_ROUNDS + 1
    rounds = np.arange(n_raw) + (0 if has_base else 1)
    ax.plot(rounds, cum["raw"]["cifar10"], ls="-", lw=1.2,
            color=COLOR["raw"], marker="s", ms=3.4, markevery=20,
            label=REP_LABEL["raw"], zorder=3)
    ax.plot(rounds, cum["vae"]["cifar10"], ls="-", lw=1.2,
            color=COLOR["vae"], marker="o", ms=3.2, markevery=20,
            label=REP_LABEL["vae"], zorder=3)
    ymax = 0.0
    for rep in ("raw", "vae"):
        for ds in DATASETS:
            ymax = max(ymax, float(cum[rep][ds][-1]))
    for rep in ("raw", "vae"):
        y = cum[rep]["cifar10"][-1]
        ax.annotate(f"{y:.1f}", (rounds[-1], y), xytext=(5, 0),
                    textcoords="offset points", ha="left", va="center",
                    fontsize=7.5, color=COLOR[rep])
    ax.set_xlim(-1 if has_base else 0, 92)
    ax.set_xticks([0, 20, 40, 60, 80] if has_base
                  else [1, 20, 40, 60, 80])
    ax.set_ylim(0, ymax * 1.15)
    ax.set_xlabel("Completed rounds"
                  + (" (0 = base uploaded)" if has_base else ""))
    ax.set_ylabel("Cumulative uplink payload (MB)")
    ax.legend(loc="upper left", frameon=False, handlelength=2.4,
              columnspacing=1.4, handletextpad=0.5, borderaxespad=0.3)
    ax.grid(axis="y", color="0.85", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    pdf = out_dir / "fig_resource_payload.pdf"
    png = out_dir / "fig_resource_payload.png"
    fig.savefig(pdf, format="pdf")
    fig.savefig(png, dpi=600)
    plt.close(fig)
    print(f"写出 {pdf}")
    print(f"写出 {png}")


def _plot_bars(data, ds, out_dir, stem, ylabel, groups=None,
               legend_loc="upper right"):
    """1:1 方图: 方法为柱子，堆叠各计算分项（VAE 单色阶，原图加斜线）。"""
    groups = groups or COMPARE_METHODS
    fig = plt.figure(figsize=(3.5, 3.5))
    ax = fig.add_axes([0.185, 0.155, 0.795, 0.775])

    pos = np.arange(len(groups))
    width = 0.62
    # 空初始化后 Base init 分项恒为 0，不画零高度柱、也不进图例
    comps = [c for c in COMPONENTS
             if any(abs(data[(ds, m)][c]) > 1e-12 for m in groups)]
    tops = []
    for i, m in enumerate(groups):
        bottom = 0.0
        for comp in comps:
            v = data[(ds, m)][comp]
            ax.bar(pos[i], v, width, bottom=bottom,
                   color=COMP_COLORS[comp], edgecolor="0.45",
                   linewidth=0.3, zorder=3,
                   hatch="//" if m == "raw_upload" else None)
            bottom += v
        tops.append(bottom)
        ax.annotate(f"{bottom:.1f}", (pos[i], bottom), xytext=(0, 2.0),
                    textcoords="offset points", ha="center",
                    va="bottom", fontsize=6.8)
    ax.set_ylim(0, max(tops) * 1.30)
    ax.set_xlim(-0.55, len(groups) - 0.45)
    ax.set_xticks(pos)
    ax.set_xticklabels([METHOD_LABELS[m] for m in groups],
                       fontsize=7.5)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="0.85", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=COMP_COLORS[c],
                             edgecolor="0.45", linewidth=0.3)
               for c in comps]
    ax.legend(handles, [COMP_LABELS[c] for c in comps],
              loc=legend_loc, ncol=1, frameon=False, handlelength=1.8,
              handleheight=0.9, labelspacing=0.35, borderaxespad=0.25,
              fontsize=6.8)

    pdf = out_dir / f"{stem}.pdf"
    png = out_dir / f"{stem}.png"
    fig.savefig(pdf, format="pdf")
    fig.savefig(png, dpi=600)
    plt.close(fig)
    print(f"写出 {pdf}")
    print(f"写出 {png}")


def plot_compute(data, ds, out_dir):
    """不含 VAE 训练的版本。"""
    _plot_bars(data, ds, out_dir, f"fig_resource_compute_{ds}",
               "Cumulative compute, w/o VAE training (TFLOPs)")


def plot_method(data, ds, out_dir):
    """含 Base VAE 训练、编码器与云端训练，不计在线 VAE 重训。

    额外加入原图直传基线（无编码器 / 无代表更新，云端为小 ResNet）。
    """
    _plot_bars(data, ds, out_dir, f"fig_resource_method_{ds}",
               "Cumulative compute (TFLOPs)",
               groups=METHOD_ONLY_GROUPS, legend_loc="upper left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budget-json",
                    default=str(FIGURES / "compute_budget.json"))
    ap.add_argument("--out", default=str(FIGURES))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_style()

    payload = feature_payload(args.seed)
    full, no_online, data, pure = compute_breakdown(args.budget_json)

    print("核对: 累计上行特征载荷 (MB, 含 Base)")
    for ds in DATASETS:
        v = payload[("vae", ds)][-1]
        r = payload[("raw", ds)][-1]
        print(f"  {DS_LABELS[ds]:<9} VAE {v:.1f}  Raw {r:.1f}  "
              f"节省 {1 - v / r:.1%}")

    plot_payload(payload, out_dir)
    for ds in DATASETS:
        print(f"核对: {DS_LABELS[ds]} 完整 / 不含在线VAE重训 / "
              f"不含VAE训练 / 纯方法 (TFLOPs)")
        for m in METHOD_ONLY_GROUPS:
            print(f"  {METHOD_LABELS[m]:<11} "
                  f"{sum(full[(ds, m)].values()):7.1f} / "
                  f"{sum(no_online[(ds, m)].values()):7.1f} / "
                  f"{sum(data[(ds, m)].values()):5.1f} / "
                  f"{sum(pure[(ds, m)].values()):5.1f}")
        plot_compute(data, ds, out_dir)
        plot_method(no_online, ds, out_dir)


if __name__ == "__main__":
    main()
