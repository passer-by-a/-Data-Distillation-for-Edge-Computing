"""绘制 2x3 双栏合并图 fig_streaming_results。

数据来源：仅读取 paper_results/raw_runs 中的原始 run JSON 日志，
不读取 PDF/PNG，不重新训练，不修改原始数据或统计口径。

统计口径：
- 每轮结束后的测试准确率（rounds 0..79）。
- 每轮最后一个 epoch 的 training CE：round["per_epoch"][-1]["train_loss"]。
  该值由 IncrementalCloudLearner 按 mini-batch 内样本数加权累计
  （ep_sum += loss * len(xb), ep_sum / ep_n），包含最后一个不完整
  mini-batch 的实际样本数；不是整轮平均 train_loss，也不是 DM 的
  distribution matching loss 或 VAE training loss。
- 每个位置先按 seed 与 round 对齐，再计算 3 个 seed 的均值与样本
  标准差（ddof=1）。阴影为 mean ± 1 SD，不做平滑或插值。
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.ticker import MaxNLocator

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import _common as C  # noqa: E402
import _audit  # noqa: E402


def _resolve_font():
    """优先实际安装的 Times New Roman，缺失时使用 STIXGeneral。"""
    last = None
    for family in ("Times New Roman", "STIXGeneral"):
        try:
            path = fm.findfont(
                fm.FontProperties(family=family), fallback_to_default=False)
        except ValueError as exc:
            last = exc
            continue
        actual = fm.FontProperties(fname=path).get_name()
        if actual == family:
            return family, path
    raise RuntimeError(
        f"未找到 Times New Roman 或 STIXGeneral；最后错误: {last}")


FONT_FAMILY, FONT_PATH = _resolve_font()

FIG_WIDTH = 7.14
FIG_HEIGHT = 3.95
NUM_ROUNDS = C.NUM_ROUNDS
MARK_EVERY = 9

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": [FONT_FAMILY],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.65,
    "axes.edgecolor": "#444444",
    "axes.labelcolor": "#222222",
    "text.color": "#222222",
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.grid": True,
    "grid.color": "#D0D0D0",
    "grid.linewidth": 0.5,
    "grid.alpha": 1.0,
    "axes.axisbelow": True,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "xtick.labelcolor": "#222222",
    "ytick.labelcolor": "#222222",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#D0D0D0",
    "legend.framealpha": 1.0,
})

STYLE = {
    "dm_multi": dict(color="#1F77B4", ls="-", marker="o", label="DM"),
    "full": dict(color="#1F77B4", ls="-", marker="o", label="Full (DM)"),
    "exstream": dict(color="#2CA02C", ls="--", marker="s", label="ExStream"),
    "kip": dict(color="#FF7F0E", ls="-.", marker="^", label="KIP"),
    "direct_upload_base": dict(color="#333333", ls=":", marker="D",
                               label="Image upload"),
    "frozen_encoder": dict(color="#D62728", ls="--", marker="s",
                           label="Frozen encoder"),
    "no_alignment": dict(color="#8C564B", ls="-.", marker="^",
                         label="Without alignment"),
}

MAIN_ROUTES = ["dm_multi", "exstream", "kip", "direct_upload_base"]
ABL_ROUTES = ["full", "frozen_encoder", "no_alignment"]

# 论文主表 / 正文核对值（Online / Final，%）。
EXPECTED_ACC = {
    "cifar10": {
        "dm_multi": (77.03, 79.31),
        "exstream": (76.86, 80.22),
        "kip": (77.34, 79.56),
        "direct_upload_base": (70.38, 74.25),
        "frozen_encoder": (75.42, 75.66),
        "no_alignment": (76.22, 78.68),
    },
    "cifar100": {
        "dm_multi": (33.83, 37.27),
        "exstream": (35.22, 39.62),
        "kip": (31.48, 34.00),
        "direct_upload_base": (33.60, 38.82),
        "frozen_encoder": (30.81, 32.64),
        "no_alignment": (31.48, 34.61),
    },
}


def _runs(ds, route):
    runs = C.load_route(ds, route)
    seeds = sorted(s for s, _ in runs)
    if seeds != list(C.SEEDS):
        raise ValueError(f"{ds}/{route}: 需要 seeds {C.SEEDS}，实际 {seeds}")
    for seed, o in runs:
        _audit.validate_run(o, ds, route, seed)
    return runs


def _rounds(o, ds, route, seed):
    rs = sorted([r for r in o["rounds"] if int(r.get("round", -1)) >= 0],
                key=lambda r: int(r["round"]))
    if [int(r["round"]) for r in rs] != list(range(NUM_ROUNDS)):
        raise ValueError(f"{ds}/{route}/seed{seed}: 轮次不是完整 0..79")
    return rs


def _accuracy_curves(ds, route):
    """返回每个 seed 的逐轮 test accuracy（seed x 80）。"""
    runs = _runs(ds, route)
    out = []
    for seed, o in runs:
        rs = _rounds(o, ds, route, seed)
        vals = [float(r["acc"]) for r in rs]
        if not all(np.isfinite(vals)):
            raise ValueError(f"{ds}/{route}/seed{seed}: accuracy 非有限")
        out.append(vals)
    return np.asarray(out, dtype=float)


def _training_ce_curves(ds, route):
    """返回每个 seed 的逐轮最后 epoch training CE（seed x 80）。"""
    runs = _runs(ds, route)
    out = []
    for seed, o in runs:
        rs = _rounds(o, ds, route, seed)
        vals = []
        for r in rs:
            pe = r.get("per_epoch")
            if not isinstance(pe, list) or len(pe) != 10:
                raise ValueError(
                    f"{ds}/{route}/seed{seed} r{r['round']}: "
                    f"per_epoch 不是 10 个 epoch")
            v = pe[-1].get("train_loss")
            if v is None or not np.isfinite(float(v)):
                raise ValueError(
                    f"{ds}/{route}/seed{seed} r{r['round']}: "
                    "最后 epoch train_loss 缺失/非有限")
            vals.append(float(v))
        out.append(vals)
    return np.asarray(out, dtype=float)


def _mean_std(per_seed):
    """逐位置均值与样本标准差（ddof=1）。"""
    return per_seed.mean(0), per_seed.std(0, ddof=1)


def _style_axes(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#444444")
        spine.set_linewidth(0.65)
    ax.tick_params(axis="both", which="major", direction="out",
                   length=3, width=0.6, color="#444444",
                   labelcolor="#222222", labelsize=8)
    ax.grid(True, axis="both", color="#D0D0D0", linewidth=0.5, alpha=1.0)
    ax.set_axisbelow(True)


def _plot_curve(ax, x, mean, std, route):
    st = STYLE[route]
    ax.fill_between(x, mean - std, mean + std, color=st["color"],
                    alpha=0.13, linewidth=0, zorder=2)
    ax.plot(x, mean, color=st["color"], ls=st["ls"], lw=1.2,
            marker=st["marker"], markevery=MARK_EVERY, ms=3.0,
            label=st["label"], zorder=3)


def _add_legend(ax, loc):
    leg = ax.legend(loc=loc, ncol=1, frameon=True, facecolor="white",
                    edgecolor="#D0D0D0", framealpha=1.0, fontsize=7.5,
                    borderpad=0.25, labelspacing=0.18, handlelength=1.5,
                    handletextpad=0.4, borderaxespad=0.35)
    leg.get_frame().set_linewidth(0.6)
    return leg


def _ylim_from_data(ax, lo, hi, floor_zero=False):
    lo, hi = float(lo), float(hi)
    if floor_zero:
        lo = 0.0
    span = max(1e-9, hi - lo)
    pad = 0.04 * span
    lo = lo - (0 if floor_zero else pad)
    ax.set_ylim(lo, hi + pad)


def _collect():
    """计算六个面板的逐轮均值/标准差并返回绘图数据行。"""
    x = np.arange(NUM_ROUNDS)
    panels = []
    rows = []
    # 每行：(dataset, [(panel_id, column, title, metric, routes, legend_loc)], row_label)
    spec = [
        ("cifar10", [
            ("a", "main_accuracy", "(a) Test accuracy (%)",
             "test_accuracy_pct", MAIN_ROUTES, None),
            ("b", "dm_variants", "(b) Test accuracy of DM variants (%)",
             "test_accuracy_pct", ABL_ROUTES, None),
            ("c", "training_ce", "(c) Training cross-entropy",
             "training_ce", MAIN_ROUTES, None),
        ]),
        ("cifar100", [
            ("d", "main_accuracy", "(d) Test accuracy (%)",
             "test_accuracy_pct", MAIN_ROUTES, "lower right"),
            ("e", "dm_variants", "(e) Test accuracy of DM variants (%)",
             "test_accuracy_pct", ABL_ROUTES, "lower right"),
            ("f", "training_ce", "(f) Training cross-entropy",
             "training_ce", MAIN_ROUTES, "upper right"),
        ]),
    ]
    for ds, col_specs in spec:
        row_panels = []
        for pid, column, title, metric, routes, leg_loc in col_specs:
            curves = []
            for route in routes:
                if metric == "test_accuracy_pct":
                    per_seed = _accuracy_curves(ds, route)
                else:
                    per_seed = _training_ce_curves(ds, route)
                mean, std = _mean_std(per_seed)
                curves.append({
                    "route": route,
                    "label": STYLE[route]["label"],
                    "mean": mean,
                    "std": std,
                    "per_seed": per_seed,
                })
                for t in x:
                    rows.append({
                        "dataset": ds,
                        "panel": pid,
                        "column": column,
                        "method": STYLE[route]["label"],
                        "metric": metric,
                        "round": int(t),
                        "mean": float(mean[t]),
                        "std": float(std[t]),
                        "n_seeds": len(C.SEEDS),
                    })
            row_panels.append({
                "panel": pid,
                "title": title,
                "metric": metric,
                "routes": routes,
                "legend_loc": leg_loc,
                "curves": curves,
            })
        panels.append((ds, row_panels))
    return panels, rows


def _check_consistency(panels):
    """将原始日志统计量与论文主表及正文参考值核对。"""
    problems = []
    messages = []
    acc_by = {}
    ce_by = {}
    for ds, row_panels in panels:
        for p in row_panels:
            for c in p["curves"]:
                route = c["route"]
                if p["metric"] == "test_accuracy_pct":
                    acc_by[(ds, route)] = c["per_seed"]
                else:
                    ce_by[(ds, route)] = c["per_seed"]

    # 1) Full (DM) 与第一列 DM 必须完全一致。
    for ds in C.DATASETS:
        if not np.array_equal(acc_by[(ds, "full")], acc_by[(ds, "dm_multi")]):
            problems.append(f"{ds}: Full (DM) 与 DM 数据不一致")

    # 2) Online / Final 与论文主表核对（保留 2 位小数）。
    for ds in C.DATASETS:
        for route, (exp_online, exp_final) in EXPECTED_ACC[ds].items():
            a = acc_by[(ds, route)]
            online = float(a.mean(1).mean())   # 先每个 seed 对 80 轮求均值
            final = float(a[:, -1].mean())
            if round(online, 2) != round(exp_online, 2):
                problems.append(
                    f"{ds}/{route}: online {online:.4f} != {exp_online:.2f}")
            if round(final, 2) != round(exp_final, 2):
                problems.append(
                    f"{ds}/{route}: final {final:.4f} != {exp_final:.2f}")
            messages.append(
                f"{ds:8s} {STYLE[route]['label']:15s} "
                f"online={online:6.2f} final={final:6.2f}")

    # 3) CIFAR-100 rounds 60..79 的平均训练 CE 核对。
    for route, lo, hi in (("dm_multi", 0.0, 0.001),
                          ("kip", 0.008, 0.011),
                          ("exstream", 0.26, 0.29)):
        ce = ce_by[("cifar100", route)]
        late = float(ce[:, 60:80].mean())
        messages.append(f"cifar100 {STYLE[route]['label']:8s} "
                        f"CE[60:80]={late:.5f}")
        if not (lo <= late <= hi):
            problems.append(
                f"cifar100/{route}: CE[60:80]={late:.5f} 超出参考范围 "
                f"[{lo}, {hi}]")

    if problems:
        raise AssertionError("数据一致性检查失败:\n" + "\n".join(problems))
    return messages


def _write_csv(rows):
    path = os.path.join(C.OUT, "figures", "fig_streaming_results_data.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields = ["dataset", "panel", "column", "method", "metric",
              "round", "mean", "std", "n_seeds"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})
    print("data", path)
    return path


def _draw(panels):
    fig, axes = plt.subplots(2, 3, figsize=(FIG_WIDTH, FIG_HEIGHT))
    fig.subplots_adjust(left=0.070, right=0.992, top=0.925, bottom=0.135,
                        wspace=0.18, hspace=0.29)
    x = np.arange(NUM_ROUNDS)
    for i, (ds, row_panels) in enumerate(panels):
        for j, p in enumerate(row_panels):
            ax = axes[i, j]
            lo, hi = np.inf, -np.inf
            for c in p["curves"]:
                _plot_curve(ax, x, c["mean"], c["std"], c["route"])
                lo = min(lo, float((c["mean"] - c["std"]).min()))
                hi = max(hi, float((c["mean"] + c["std"]).max()))
            floor_zero = (p["metric"] == "training_ce")
            _ylim_from_data(ax, lo, hi, floor_zero=floor_zero)
            ax.set_xlim(0, NUM_ROUNDS - 1)
            ax.set_xticks([0, 20, 40, 60, 79])
            ax.set_title(p["title"], fontsize=8.2, pad=3.5)
            if i == 1:
                ax.set_xlabel("Streaming round", fontsize=9)
            _style_axes(ax)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
            if p["legend_loc"]:
                _add_legend(ax, p["legend_loc"])

        # 行标签：加粗、纵向，置于该行最左侧。
        pos = axes[i, 0].get_position()
        fig.text(0.018, 0.5 * (pos.y0 + pos.y1),
                 ds.replace("cifar", "CIFAR-"),
                 rotation=90, va="center", ha="center",
                 fontsize=9.5, fontweight="bold")

    out_dir = os.path.join(C.OUT, "figures")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, "fig_streaming_results")
    # 按实际内容紧裁白边，只保留极小边距；不缩放内容，字体尺寸不变。
    fig.savefig(base + ".pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(base + ".png", dpi=600, bbox_inches="tight",
                pad_inches=0.01)
    plt.close(fig)
    print("figure", base)
    return base


def main():
    panels, rows = _collect()
    messages = _check_consistency(panels)
    _write_csv(rows)
    base = _draw(panels)
    print("font", FONT_FAMILY, FONT_PATH)
    print("consistency OK")
    for line in messages:
        print(" ", line)
    return base


if __name__ == "__main__":
    main()
