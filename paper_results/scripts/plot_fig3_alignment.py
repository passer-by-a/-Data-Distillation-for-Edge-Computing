"""绘制 Fig.3 alignment（1x3 横向双栏布局）。

数据来源：仅读取 paper_results/raw_runs 的原始 run JSON 日志，
不读取 PDF/PNG，不重新训练，不修改原始结果或统计口径。

- (a)/(b): CIFAR-10 / CIFAR-100 上 held-out anchors 的特征 MSE，
  仅在实际发生 encoder 更新的轮次（40 次）绘制。
  Before alignment = 恒等映射在 held-out anchors 上的 MSE；
  After alignment  = 拟合的对角仿射映射在相同 held-out anchors 上的 MSE。
- (c): Full (DM) - Without alignment 的逐 seed 配对准确率差（pp），
  先按相同数据集/seed/round 配对相减，再对 3 个 seed 求均值与样本标准差
  （ddof=1）。保留全部 80 轮、负增益与完整标准差范围。
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm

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

FIG_WIDTH = 7.27
FIG_HEIGHT = 2.28
NUM_ROUNDS = C.NUM_ROUNDS
MARK_EVERY_UPDATES = 5
MARK_EVERY_ROUNDS = 9
N_UPDATES = 40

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


def _add_legend(ax, loc, handles=None, labels=None):
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    leg = ax.legend(handles, labels, loc=loc, ncol=1, frameon=True,
                    facecolor="white", edgecolor="#D0D0D0",
                    framealpha=1.0, fontsize=7.5, borderpad=0.25,
                    labelspacing=0.18, handlelength=1.5,
                    handletextpad=0.4, borderaxespad=0.35)
    leg.get_frame().set_linewidth(0.6)
    return leg


def _align_series(ds):
    """按真实 round 对齐 3 个 seed 的 before/after held-out 锚点 MSE。"""
    per_seed = {}
    anchors = {}
    for seed in C.SEEDS:
        o = C.load_run(ds, "full", seed)
        if o is None:
            raise FileNotFoundError(f"缺少 full/{ds}/seed{seed}")
        _audit.validate_run(o, ds, "full", seed)
        d = {}
        for r in o["rounds"]:
            t = int(r.get("round", -1))
            if t < 0 or not r.get("vae_updated"):
                continue
            al = r.get("alignment") or {}
            if al.get("method") != "diagonal_affine":
                continue
            b = float(al["no_align_heldout_mse"])
            a = float(al["heldout_mse"])
            if not (np.isfinite(b) and np.isfinite(a)):
                raise ValueError(f"{ds}/seed{seed}/r{t}: MSE 非有限")
            n_held = int(al.get("n_heldout", -1))
            if n_held <= 0 or int(al.get("n_anchors", -1)) <= 0:
                raise ValueError(f"{ds}/seed{seed}/r{t}: held-out 锚点缺失")
            d[t] = (b, a)
            anchors.setdefault(seed, {})[t] = n_held
        if len(d) != N_UPDATES:
            raise ValueError(
                f"{ds}/seed{seed}: encoder 更新 {len(d)} 次，期望 {N_UPDATES}")
        per_seed[seed] = d
    sets = [set(v) for v in per_seed.values()]
    if not (sets[0] == sets[1] == sets[2]):
        raise ValueError(f"{ds}: 三个 seed 的 encoder 更新轮不一致")
    for t in sets[0]:
        if len({anchors[s][t] for s in C.SEEDS}) != 1:
            raise ValueError(f"{ds}/r{t}: held-out 锚点数量跨 seed 不一致")
    rounds = sorted(sets[0])
    b = np.asarray([[per_seed[s][t][0] for t in rounds] for s in C.SEEDS])
    a = np.asarray([[per_seed[s][t][1] for t in rounds] for s in C.SEEDS])
    return np.asarray(rounds), b, a


def _paired_curve(ds):
    """逐 seed 配对差 Full - Without alignment；按真实 round 对齐。"""
    full, noal, up = {}, {}, {}
    for seed in C.SEEDS:
        of = C.load_run(ds, "full", seed)
        on = C.load_run(ds, "no_alignment", seed)
        if of is None or on is None:
            raise FileNotFoundError(f"缺少 full/no_alignment {ds}/{seed}")
        _audit.validate_run(of, ds, "full", seed)
        _audit.validate_run(on, ds, "no_alignment", seed)
        full[seed] = {int(r["round"]): float(r["acc"])
                      for r in of["rounds"] if int(r["round"]) >= 0}
        noal[seed] = {int(r["round"]): float(r["acc"])
                      for r in on["rounds"] if int(r["round"]) >= 0}
        up[seed] = {int(r["round"]) for r in of["rounds"]
                    if int(r.get("round", -1)) >= 0 and r.get("vae_updated")}
    for seed in C.SEEDS:
        if set(full[seed]) != set(noal[seed]):
            raise ValueError(f"{ds}/seed{seed}: full 与 no_alignment 轮次不同")
    rounds = sorted(full[C.SEEDS[0]])
    if rounds != list(range(NUM_ROUNDS)):
        raise ValueError(f"{ds}: 轮次不是完整的 0..79")
    if not (up[C.SEEDS[0]] == up[C.SEEDS[1]] == up[C.SEEDS[2]]):
        raise ValueError(f"{ds}: 三个 seed 的 encoder 更新轮不一致")
    d = np.asarray([[full[s][t] - noal[s][t] for t in rounds]
                    for s in C.SEEDS], dtype=float)
    return (np.asarray(rounds), d.mean(0), d.std(0, ddof=1),
            up[C.SEEDS[0]], d)


def _check_consistency(mse_stats, gain_stats):
    """与论文口径核对：平均 MSE、相对降低、平均 Accuracy gain。"""
    expected = {
        "cifar10": dict(before=0.231, after=0.189, rel=0.18, gain=0.82),
        "cifar100": dict(before=0.302, after=0.251, rel=0.17, gain=2.36),
    }
    msgs, problems = [], []
    for ds in C.DATASETS:
        b, a = mse_stats[ds]
        before = float(b.mean())
        after = float(a.mean())
        rel = 1.0 - after / before
        gain = float(gain_stats[ds][1].mean())
        exp = expected[ds]
        msgs.append(
            f"{ds}: before MSE={before:.4f} (round {before:.3f}), "
            f"after MSE={after:.4f} (round {after:.3f}), "
            f"rel reduction={rel * 100:.1f}%, mean gain={gain:.3f} pp")
        if round(before, 3) != exp["before"]:
            problems.append(f"{ds}: before {before:.4f} != {exp['before']}")
        if round(after, 3) != exp["after"]:
            problems.append(f"{ds}: after {after:.4f} != {exp['after']}")
        if abs(rel - exp["rel"]) > 0.01:
            problems.append(f"{ds}: rel reduction {rel:.4f} 偏离")
        if abs(gain - exp["gain"]) > 0.01:
            problems.append(f"{ds}: mean gain {gain:.4f} != {exp['gain']}")
    if problems:
        raise AssertionError("Fig.3 数据一致性检查失败:\n" + "\n".join(problems))
    return msgs


def _write_csv(rows):
    path = os.path.join(C.OUT, "figures", "fig3_alignment_data.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields = ["dataset", "panel", "metric", "round", "curve",
              "mean", "std", "n_seeds", "encoder_updated"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})
    print("data", path)
    return path


def main():
    fig, axes = plt.subplots(1, 3, figsize=(FIG_WIDTH, FIG_HEIGHT))
    fig.subplots_adjust(left=0.068, right=0.992, top=0.865, bottom=0.205,
                        wspace=0.34)
    rows = []
    mse_stats = {}
    gain_stats = {}

    # (a)/(b): held-out feature MSE on encoder-update rounds.
    for j, ds in enumerate(C.DATASETS):
        ax = axes[j]
        rounds, b, a = _align_series(ds)
        mb, sb = b.mean(0), b.std(0, ddof=1)
        ma, sa = a.mean(0), a.std(0, ddof=1)
        mse_stats[ds] = (b, a)
        # 误差带先画，曲线后画。
        ax.fill_between(rounds, mb - sb, mb + sb, color="#FF7F0E",
                        alpha=0.13, linewidth=0, zorder=2)
        ax.plot(rounds, mb, color="#FF7F0E", ls="--", marker="s",
                markevery=MARK_EVERY_UPDATES, ms=2.8, lw=1.2,
                label="Before alignment", zorder=3)
        ax.fill_between(rounds, ma - sa, ma + sa, color="#1F77B4",
                        alpha=0.13, linewidth=0, zorder=2)
        ax.plot(rounds, ma, color="#1F77B4", ls="-", marker="o",
                markevery=MARK_EVERY_UPDATES, ms=2.8, lw=1.2,
                label="After alignment", zorder=3)
        # (a)/(b) 使用相同纵坐标范围和刻度间隔，便于直接比较。
        ax.set_ylim(0.10, 0.52)
        ax.set_yticks([0.10, 0.20, 0.30, 0.40, 0.50])
        ax.set_xlim(-1, NUM_ROUNDS)
        ax.set_xticks([0, 20, 40, 60, 79])
        ax.set_xlabel("Streaming round", fontsize=9)
        ax.set_ylabel("Held-out feature MSE", fontsize=9, labelpad=2)
        ax.set_title(f"({chr(97 + j)}) {ds.replace('cifar', 'CIFAR-')}",
                     fontsize=9, pad=4)
        _style_axes(ax)
        for k, t in enumerate(rounds):
            rows.append({
                "dataset": ds, "panel": chr(97 + j),
                "metric": "heldout_feature_mse", "round": int(t),
                "curve": "before_alignment",
                "mean": float(mb[k]), "std": float(sb[k]),
                "n_seeds": len(C.SEEDS), "encoder_updated": True,
            })
            rows.append({
                "dataset": ds, "panel": chr(97 + j),
                "metric": "heldout_feature_mse", "round": int(t),
                "curve": "after_alignment",
                "mean": float(ma[k]), "std": float(sa[k]),
                "n_seeds": len(C.SEEDS), "encoder_updated": True,
            })

    # (a)/(b) 共用一套图例，放在 (b) 内部右上角。
    h, l = axes[0].get_legend_handles_labels()
    _add_legend(axes[1], "upper right", handles=h, labels=l)

    # (c): 合并 CIFAR-10 / CIFAR-100 的配对 Accuracy gain。
    ax = axes[2]
    gain_styles = [
        ("cifar10", "CIFAR-10", "#2CA02C", "-", "o"),
        ("cifar100", "CIFAR-100", "#9467BD", "--", "^"),
    ]
    up_all = set()
    for ds, label, color, ls, marker in gain_styles:
        xr, md, sd, up, d = _paired_curve(ds)
        gain_stats[ds] = (xr, md, sd, d)
        up_all |= up
        # 误差带先画，曲线后画。
        ax.fill_between(xr, md - sd, md + sd, color=color,
                        alpha=0.13, linewidth=0, zorder=2)
        ax.plot(xr, md, color=color, ls=ls, lw=1.2, marker=marker,
                markevery=MARK_EVERY_ROUNDS, ms=2.8, label=label, zorder=3)
        for t in xr:
            t = int(t)
            rows.append({
                "dataset": ds, "panel": "c", "metric": "accuracy_gain_pp",
                "round": t, "curve": "accuracy_gain",
                "mean": float(md[t]), "std": float(sd[t]),
                "n_seeds": len(C.SEEDS),
                "encoder_updated": bool(t in up),
            })

    ax.axhline(0, color="#666666", lw=0.6, zorder=1)
    ax.set_ylim(-1.3, 6.3)
    ax.set_yticks([-1, 0, 1, 2, 3, 4, 5, 6])
    # 图内底部短竖线：encoder 更新轮次。
    tick_y = -1.3 + 0.035 * (6.3 - (-1.3))
    upd = sorted(up_all)
    ax.plot(upd, [tick_y] * len(upd), linestyle="none", marker="|",
            color="#FF7F0E", ms=4, mew=0.8, zorder=2)
    ax.set_xlim(-1, NUM_ROUNDS)
    ax.set_xticks([0, 20, 40, 60, 79])
    ax.set_xlabel("Streaming round", fontsize=9)
    ax.set_ylabel("Accuracy gain (pp)", fontsize=9, labelpad=2)
    ax.set_title("(c) Accuracy gain from alignment", fontsize=9, pad=4)
    _style_axes(ax)
    _add_legend(ax, "upper right")

    # 与上一张合并图一致：按内容紧裁白边，保留 0.01 in 边距。
    out_dir = os.path.join(C.OUT, "figures")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, "fig3_alignment")
    fig.savefig(base + ".pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(base + ".png", dpi=600, bbox_inches="tight",
                pad_inches=0.01)
    plt.close(fig)
    print("figure", base)

    msgs = _check_consistency(mse_stats, gain_stats)
    _write_csv(rows)
    print("font", FONT_FAMILY, FONT_PATH)
    print("consistency OK")
    for m in msgs:
        print(" ", m)
    return base


if __name__ == "__main__":
    main()
