"""生成论文 Figure 1–6：矢量 PDF + 300 dpi PNG。

所有曲线只从 ``paper_results/raw_runs`` 的原始 run JSON 重建，不读取
checkpoint，也不需要 GPU。缺少 run/seed/轮次时直接抛错；不截断曲线、
不挑选 seed、不删除不利结果。阴影与误差条均为 3 个 seed 的样本标准差
（ddof=1）。
"""
import os
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle

import _common as C
import _audit

# 论文图统一使用实际安装的 Arial；找不到时直接报错，禁止静默回退。
FONT_FAMILY = "Arial"
FONT_PATH = fm.findfont(
    fm.FontProperties(family=FONT_FAMILY), fallback_to_default=False)
if fm.FontProperties(fname=FONT_PATH).get_name() != FONT_FAMILY:
    raise RuntimeError(
        f"未找到实际安装的 {FONT_FAMILY}，当前解析到 {FONT_PATH}")
FIG_WIDTH = 7.16

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [FONT_FAMILY],
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# 色盲友好配色 + 线型 + 稀疏 marker；同一路线在所有图中保持一致。
STYLE = {
    "dm_multi": dict(color="#0072B2", ls="-", marker="o"),
    "exstream": dict(color="#009E73", ls="--", marker="s"),
    "kip": dict(color="#D55E00", ls="-.", marker="^"),
    "direct_upload_base": dict(color="#000000", ls=(0, (5, 1)), marker="D"),
    "full": dict(color="#0072B2", ls="-", marker="o"),
    "frozen_encoder": dict(color="#E69F00", ls="--", marker="s"),
    "no_alignment": dict(color="#009E73", ls="-.", marker="^"),
    "current_only": dict(color="#CC79A7", ls=":", marker="v"),
}
LABEL = {
    "dm_multi": "DM-Multi",
    "exstream": "ExStream",
    "kip": "KIP",
    "direct_upload_base": "Direct + Base",
    "full": "Full (DM-Multi)",
    "frozen_encoder": "Frozen encoder",
    "no_alignment": "Without alignment",
    "current_only": "Current-batch representatives",
}
MARK_EVERY = 10


def _runs(ds, route):
    runs = C.load_route(ds, route)
    seeds = sorted(s for s, _ in runs)
    if seeds != list(C.SEEDS):
        raise ValueError(f"{ds}/{route}: 需要 seeds {C.SEEDS}，实际 {seeds}")
    for seed, o in runs:
        _audit.validate_run(o, ds, route, seed)
    return runs


def _curves(ds, route, key="acc"):
    runs = _runs(ds, route)
    out = []
    for _, o in runs:
        m = C.run_metrics(o)
        arr = {"acc": m["acc_curve"], "nll": m["nll_curve"],
               "f1": m["f1_curve"]}[key]
        if len(arr) != C.NUM_ROUNDS:
            raise ValueError(f"{ds}/{route}: 曲线长度 {len(arr)} != 80")
        out.append(np.asarray(arr, dtype=float))
    a = np.asarray(out)
    return a.mean(0), a.std(0, ddof=1), a


def _save(fig, name):
    os.makedirs(os.path.join(C.OUT, "figures"), exist_ok=True)
    base = os.path.join(C.OUT, "figures", name)
    # 不做 tight bbox 裁剪：输出宽度固定为 FIG_WIDTH，插入 \textwidth 时不缩放字体。
    fig.savefig(base + ".pdf")
    fig.savefig(base + ".png", dpi=300)
    plt.close(fig)
    print("figure", base)


def _write_fig_data(name, rows):
    """保存对应绘图数据；字段取所有行并集。"""
    path = os.path.join(C.OUT, "figures", "data", name + ".csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        raise ValueError(f"{name}: 绘图数据为空")
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})
    print("data", path)


def _ylim(ax, lo, hi, floor_zero=False):
    lo, hi = float(lo), float(hi)
    pad = max(1e-6, 0.05 * (hi - lo))
    lo, hi = lo - pad, hi + pad
    if floor_zero:
        lo = min(0.0, lo)
    ax.set_ylim(lo, hi)


def _plot_curve(ax, x, m, s, route, label=None, lw=1.35):
    st = STYLE[route]
    ax.plot(x, m, color=st["color"], ls=st["ls"], lw=lw,
            marker=st["marker"], markevery=MARK_EVERY, ms=3.0,
            label=label or LABEL[route])
    ax.fill_between(x, m - s, m + s, color=st["color"], alpha=0.15,
                    linewidth=0)


def fig_main():
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH, 3.0), sharey=False)
    routes = ["dm_multi", "exstream", "kip", "direct_upload_base"]
    data_rows = []
    for j, ds in enumerate(C.DATASETS):
        ax = axes[j]
        vals = []
        x = np.arange(C.NUM_ROUNDS)
        for route in routes:
            m, s, _ = _curves(ds, route)
            _plot_curve(ax, x, m, s, route)
            vals += [float((m - s).min()), float((m + s).max())]
            for t in x:
                data_rows.append({
                    "dataset": ds, "method": LABEL[route],
                    "round": int(t), "mean": float(m[t]),
                    "std": float(s[t]), "n_seeds": len(C.SEEDS)})
        _ylim(ax, min(vals), max(vals))
        ax.set_xlim(0, C.NUM_ROUNDS - 1)
        ax.set_xticks([0, 20, 40, 60, 79])
        ax.set_xlabel("Streaming round")
        ax.set_title(f"({chr(97 + j)}) {ds.replace('cifar', 'CIFAR-')}")
        ax.grid(axis="both", alpha=0.22)
    axes[0].set_ylabel("Round-end test accuracy (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    _write_fig_data("fig1_main_online_accuracy", data_rows)
    _save(fig, "fig1_main_online_accuracy")


def fig_ablation():
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH, 3.0), sharey=False)
    routes = ["full", "frozen_encoder", "no_alignment", "current_only"]
    data_rows = []
    for j, ds in enumerate(C.DATASETS):
        ax = axes[j]
        vals = []
        x = np.arange(C.NUM_ROUNDS)
        for route in routes:
            m, s, _ = _curves(ds, route)
            _plot_curve(ax, x, m, s, route)
            vals += [float((m - s).min()), float((m + s).max())]
            for t in x:
                data_rows.append({
                    "dataset": ds, "method": LABEL[route],
                    "round": int(t), "mean": float(m[t]),
                    "std": float(s[t]), "n_seeds": len(C.SEEDS)})
        _ylim(ax, min(vals), max(vals))
        ax.set_xlim(0, C.NUM_ROUNDS - 1)
        ax.set_xticks([0, 20, 40, 60, 79])
        ax.set_xlabel("Streaming round")
        ax.set_title(f"({chr(97 + j)}) {ds.replace('cifar', 'CIFAR-')}")
    axes[0].set_ylabel("Round-end test accuracy (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=(0, 0.21, 1, 1))
    _write_fig_data("fig2_ablation_curves", data_rows)
    _save(fig, "fig2_ablation_curves")


def _align_series(ds):
    """按真实 round 对齐 3 个 seed 的 before/after 锚点误差。"""
    per_seed = {}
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
            d[t] = (float(al["no_align_heldout_mse"]),
                    float(al["heldout_mse"]))
        if not d:
            raise ValueError(f"{ds}/seed{seed}: 没有对齐诊断")
        per_seed[seed] = d
    sets = [set(v) for v in per_seed.values()]
    if not (sets[0] == sets[1] == sets[2]):
        raise ValueError(f"{ds}: 三个 seed 的 encoder 更新轮不一致")
    rounds = sorted(sets[0])
    b = np.asarray([[per_seed[s][t][0] for t in rounds] for s in C.SEEDS])
    a = np.asarray([[per_seed[s][t][1] for t in rounds] for s in C.SEEDS])
    return np.asarray(rounds), b, a


def _paired_curve(ds):
    """逐 seed 配对差 full - no_alignment；按真实 round 对齐。"""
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
    if rounds != list(range(C.NUM_ROUNDS)):
        raise ValueError(f"{ds}: 轮次不是完整的 0..79")
    if not (up[C.SEEDS[0]] == up[C.SEEDS[1]] == up[C.SEEDS[2]]):
        raise ValueError(f"{ds}: 三个 seed 的 encoder 更新轮不一致")
    d = np.asarray([[full[s][t] - noal[s][t] for t in rounds]
                    for s in C.SEEDS])
    return (np.asarray(rounds), d.mean(0), d.std(0, ddof=1),
            up[C.SEEDS[0]])


def fig_alignment():
    fig, axes = plt.subplots(2, 2, figsize=(FIG_WIDTH, 4.8), sharex="col")
    data_rows = []
    for j, ds in enumerate(C.DATASETS):
        rounds, b, a = _align_series(ds)
        x = rounds
        ax = axes[0, j]
        mb, sb = b.mean(0), b.std(0, ddof=1)
        ma, sa = a.mean(0), a.std(0, ddof=1)
        ax.plot(x, mb, color="#D55E00", ls="--", marker="o",
                markevery=MARK_EVERY, ms=2.8, lw=1.2,
                label="Before alignment")
        ax.fill_between(x, mb - sb, mb + sb, color="#D55E00", alpha=0.13,
                        linewidth=0)
        ax.plot(x, ma, color="#0072B2", ls="-", marker="s",
                markevery=MARK_EVERY, ms=2.8, lw=1.2,
                label="After alignment")
        ax.fill_between(x, ma - sa, ma + sa, color="#0072B2", alpha=0.15,
                        linewidth=0)
        _ylim(ax, min((mb - sb).min(), (ma - sa).min()),
              max((mb + sb).max(), (ma + sa).max()), floor_zero=True)
        ax.set_title(f"({chr(97 + j)}) {ds.replace('cifar', 'CIFAR-')}")
        ax.set_ylabel("Held-out feature MSE")
        ax.tick_params(axis="x", labelbottom=False)
        if j == 0:
            ax.legend(frameon=False, loc="upper right", fontsize=9)
        for k, t in enumerate(x):
            data_rows.append({
                "dataset": ds, "panel": "heldout_mse", "round": int(t),
                "before_mean": float(mb[k]), "before_std": float(sb[k]),
                "after_mean": float(ma[k]), "after_std": float(sa[k]),
                "n_seeds": len(C.SEEDS)})
        ax = axes[1, j]
        xr, md, sd, up = _paired_curve(ds)
        ax.axhline(0, color="0.45", lw=0.8)
        ax.plot(xr, md, color="#0072B2", ls="-", lw=1.1,
                marker="o", markevery=MARK_EVERY, ms=2.6)
        ax.fill_between(xr, md - sd, md + sd, color="#0072B2", alpha=0.15,
                        linewidth=0)
        _ylim(ax, min(0.0, (md - sd).min()), max(0.0, (md + sd).max()),
              floor_zero=False)
        ymin, ymax = ax.get_ylim()
        tick_y = ymin + 0.035 * (ymax - ymin)
        upd = sorted(up)
        # 只画靠近横轴的短刻度，避免与准确率曲线/误差条混淆
        ax.plot(upd, [tick_y] * len(upd), linestyle="none",
                marker="|", color="#D55E00", ms=5, mew=1.0)
        ax.set_xlim(0, C.NUM_ROUNDS - 1)
        ax.set_xticks([0, 20, 40, 60, 79])
        ax.tick_params(axis="x", labelbottom=True)
        ax.set_xlabel("Streaming round")
        ax.set_ylabel("Accuracy gain (pp)", fontsize=9.5)
        ax.set_title(f"({chr(99 + j)}) {ds.replace('cifar', 'CIFAR-')}")
        for t in xr:
            data_rows.append({
                "dataset": ds, "panel": "paired_gain", "round": int(t),
                "diff_mean": float(md[int(t)]),
                "diff_std": float(sd[int(t)]),
                "n_seeds": len(C.SEEDS)})
    fig.tight_layout()
    _write_fig_data("fig3_alignment", data_rows)
    _save(fig, "fig3_alignment")


def _cum_comm(o):
    """累加 application-message content bytes；返回 (round, MB, total)。"""
    ent = sorted(o["communication"]["entries"], key=lambda e: int(e["round"]))
    total = 0
    pts = {}
    has_initial = False
    for e in ent:
        r = int(e["round"])
        total += int(e["theoretical_bytes"])
        x = 0 if r < 0 else r + 1
        has_initial = has_initial or r < 0
        pts[x] = total / 1e6
    if not has_initial:
        pts[0] = 0.0
    xs = sorted(pts)
    ys = [pts[x] for x in xs]
    if total != int(o["summary"]["cumulative_upload_bytes"]):
        raise ValueError("Fig.4 末端与 summary 累计通信不一致")
    return np.asarray(xs, dtype=float), np.asarray(ys), total / 1e6


def _comm_series(ds, route):
    out = []
    for seed, o in _runs(ds, route):
        x, y, end = _cum_comm(o)
        out.append((seed, x, y, end))
    return out


def fig_comm():
    """合并两个数据集：在当前显示精度下通信曲线重合。"""
    categories = [
        ("Latent upload", ["dm_multi", "exstream", "kip"],
         "Latent upload", "#0072B2", "-", "o"),
        ("Direct + Base", ["direct_upload_base"],
         "Direct + Base", "#000000", (0, (5, 1)), "D"),
    ]
    data_rows = []
    category_curves = {}
    for name, routes, _, _, _, _ in categories:
        per_ds = {}
        for ds in C.DATASETS:
            curves = []
            for route in routes:
                for seed, x, y, end in _comm_series(ds, route):
                    curves.append((seed, x, y, end))
                    for t, v in zip(x, y):
                        data_rows.append({
                            "dataset": ds, "category": name,
                            "method": LABEL[route], "seed": seed,
                            "completed_rounds": int(t),
                            "cumulative_mb": float(v)})
            if not curves:
                raise ValueError(f"{ds}/{name}: 没有通信曲线")
            xs = curves[0][1]
            for c in curves:
                if not np.array_equal(c[1], xs):
                    raise ValueError(f"{ds}/{name}: completed-round 网格不一致")
            per_ds[ds] = (xs, np.asarray([c[2] for c in curves]))
        # 两个数据集的均值曲线需在当前显示精度内一致 (<0.01 MB)
        x10, y10 = per_ds["cifar10"]
        x100, y100 = per_ds["cifar100"]
        if not np.array_equal(x10, x100):
            raise ValueError(f"{name}: C10/C100 横轴网格不一致")
        diff = float(np.max(np.abs(y10.mean(0) - y100.mean(0))))
        if diff > 0.01:
            raise ValueError(
                f"{name}: C10/C100 通信差 {diff} MB 超过显示精度，不能合并")
        category_curves[name] = per_ds

    fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.0))
    for name, routes, label, color, ls, marker in categories:
        first = True
        for ds in C.DATASETS:
            xs, ys = category_curves[name][ds]
            ax.plot(xs, ys.mean(0), color=color, ls=ls, lw=1.35,
                    marker=marker, markevery=MARK_EVERY, ms=3.0,
                    label=label if first else None)
            first = False
        # 末端标注：类别内所有 dataset/seed 端点四舍五入到 0.1 MB 一致
        ends = []
        for ds in C.DATASETS:
            _, ys = category_curves[name][ds]
            ends += list(ys[:, -1])
        vals = np.asarray(ends)
        if len({round(float(v), 1) for v in vals}) != 1:
            raise ValueError(f"{name}: 末端 MB 在 0.1 MB 精度下不一致")
        ax.annotate(f"{vals.mean():.1f} MB", xy=(80, vals.mean()),
                    xytext=(-4, 6), textcoords="offset points",
                    ha="right", fontsize=9)
    ax.set_xlim(0, 80)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xlabel("Completed streaming rounds")
    ax.set_ylabel("Cumulative upload (MB)")
    ax.set_ylim(0, 170)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    _write_fig_data("fig4_cumulative_communication", data_rows)
    _save(fig, "fig4_cumulative_communication")


GROUP_ORDER = ["A", "B", "C", "D"]
GROUP_LABEL = {
    "A": "Initialization",
    "B": "Online representation",
    "C": "Representative update",
    "D": "Cloud training",
}
GROUP_COLOR = {
    "A": "#BDBDBD",
    "B": "#0072B2",
    "C": "#009E73",
    "D": "#E69F00",
}
ROUTE_SHORT = {
    "dm_multi": "DM-Multi", "exstream": "ExStream", "kip": "KIP",
    "direct_upload_base": "Direct + Base",
}


def _load_grouped_compute():
    path = os.path.join(C.OUT, "resources", "grouped_compute.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"缺少 {path}；请先运行 export_metrics.py")
    data = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["dataset"], r["route"], r["scope"])
            data.setdefault(key, {})[r["group_key"]] = {
                "mean": float(r["tflops_mean"]),
                "std": float(r["tflops_std"]),
                "group": r["group"],
            }
    return data


def _stacked_groups(ax, x, data, routes, keys, scope):
    bottom = np.zeros(len(routes))
    for k in keys:
        vals = np.asarray([data[(r, scope)][k]["mean"] for r in routes])
        ax.bar(x, vals, 0.62, bottom=bottom, color=GROUP_COLOR[k],
               label=GROUP_LABEL[k], edgecolor="white", linewidth=0.4)
        bottom += vals
    for i, v in enumerate(bottom):
        txt = f"{v:.1f}" if v < 100 else f"{v:.0f}"
        ax.text(x[i], v, txt, ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([ROUTE_SHORT[r] for r in routes],
                       rotation=18, ha="right")
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    return bottom


def _latent_zoom(ax, data, routes):
    """下排插图中放大三个潜空间方法的非 VAE 在线成本。"""
    x = np.arange(len(routes))
    # 灰色卡片把刻度标签一起框住，避免插图标签落在主图中显得悬空。
    card = Rectangle((0.17, 0.455), 0.59, 0.475, transform=ax.transAxes,
                     facecolor="#F2F2F2", edgecolor="0.45", linewidth=0.8,
                     zorder=4)
    ax.add_patch(card)
    ins = ax.inset_axes([0.22, 0.47, 0.47, 0.40], zorder=5)
    ins.set_facecolor("none")
    ins.set_zorder(5)
    bottom = np.zeros(len(routes))
    for k in ("B", "C", "D"):
        vals = np.asarray([
            data[(r, "online_excl_vae")][k]["mean"] for r in routes])
        ins.bar(x, vals, 0.62, bottom=bottom, color=GROUP_COLOR[k],
                edgecolor="white", linewidth=0.4)
        bottom += vals
    for i, v in enumerate(bottom):
        ins.text(x[i], v, f"{v:.1f}", ha="center", va="bottom",
                 fontsize=9)
    ins.set_xticks([])
    ins.tick_params(axis="y", labelsize=9)
    ins.set_ylim(0, float(bottom.max()) * 1.22)
    ins.set_title("Latent methods (zoom)", fontsize=9, pad=1)
    ins.grid(axis="y", alpha=0.22)
    ins.set_axisbelow(True)
    for name, s in ins.spines.items():
        s.set_color("0.65")
        s.set_linewidth(0.5)
        if name in ("top", "right"):
            s.set_visible(False)


def fig_compute():
    routes = ["dm_multi", "exstream", "kip", "direct_upload_base"]
    grouped = _load_grouped_compute()
    data_rows = []
    for ds in C.DATASETS:
        for route in routes:
            for scope, keys in (("full", GROUP_ORDER),
                                ("online_excl_vae", ["B", "C", "D"])):
                got = grouped.get((ds, route, scope))
                if got is None:
                    raise KeyError(f"grouped_compute 缺少 {ds}/{route}/{scope}")
                for k in keys + ["T"]:
                    if k not in got:
                        raise KeyError(
                            f"grouped_compute 缺少 {ds}/{route}/{scope}/{k}")
                    if k != "T":
                        data_rows.append({
                            "dataset": ds, "scope": scope,
                            "method": ROUTE_SHORT[route],
                            "group_key": k, "group": got[k]["group"],
                            "mean_tflops": got[k]["mean"],
                            "std_tflops": got[k]["std"],
                            "n_seeds": 3})
                    else:
                        data_rows.append({
                            "dataset": ds, "scope": scope,
                            "method": ROUTE_SHORT[route],
                            "group_key": "T", "group": "Total",
                            "mean_tflops": got["T"]["mean"],
                            "std_tflops": got["T"]["std"],
                            "n_seeds": 3})
                # 逐组和 = Total
                ssum = sum(got[k]["mean"] for k in keys)
                if not np.isclose(ssum, got["T"]["mean"],
                                  rtol=1e-9, atol=1e-9):
                    raise ValueError(
                        f"Fig.5 {ds}/{route}/{scope}: {ssum} != "
                        f"{got['T']['mean']}")

    fig, axes = plt.subplots(2, 2, figsize=(FIG_WIDTH, 5.6),
                             gridspec_kw={"height_ratios": [1.3, 1]})
    x = np.arange(len(routes))
    for j, ds in enumerate(C.DATASETS):
        data = {(r, scope): grouped[(ds, r, scope)]
                for r in routes
                for scope in ("full", "online_excl_vae")}
        ax = axes[0, j]
        tot = _stacked_groups(ax, x, data, routes, GROUP_ORDER, "full")
        ax.set_ylabel("Estimated compute (TFLOPs)")
        ax.set_title(f"({chr(97 + j)}) {ds.replace('cifar', 'CIFAR-')}",
                     fontsize=9.5)
        ax.set_ylim(0, float(tot.max()) * 1.16)
        ax = axes[1, j]
        tot2 = _stacked_groups(ax, x, data, routes, ["B", "C", "D"],
                               "online_excl_vae")
        _latent_zoom(ax, data, ["dm_multi", "exstream", "kip"])
        ax.set_ylabel("Estimated compute (TFLOPs)")
        ax.set_title(f"({chr(99 + j)}) {ds.replace('cifar', 'CIFAR-')}\n"
                     "Online stages excluding VAE training", fontsize=9.5)
        ax.set_ylim(0, float(tot2.max()) * 1.18)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.012))
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    _write_fig_data("fig5_staged_compute", data_rows)
    _save(fig, "fig5_staged_compute")


def fig_budget():
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH, 3.2))
    markers = {"245": "o", "490": "s", "980": "^"}
    offsets = {"245": (7, 8), "490": (7, -14), "980": (8, 9)}
    halign = {"245": "left", "490": "left", "980": "left"}
    data_rows = []
    for j, ds in enumerate(C.DATASETS):
        ax = axes[j]
        for label, route in (("245", "m245"), ("490", "m490"),
                             ("980", "m980")):
            runs = _runs(ds, route)
            xs = [C.run_metrics(o)["comm_total_bytes"] / 1e6
                  for _, o in runs]
            ys = [C.run_metrics(o)["online_avg"] for _, o in runs]
            xm, xsd = C.mean_std(xs)
            ym, ysd = C.mean_std(ys)
            ax.errorbar(xm, ym, xerr=xsd, yerr=ysd, fmt=markers[label],
                        color="#0072B2", ms=5, capsize=2, lw=1,
                        label=f"M={label} (DM-Multi + MLP)")
            ax.scatter(xs, ys, s=11, color="#0072B2", alpha=0.65,
                       edgecolors="white", linewidths=0.4, zorder=3)
            ax.annotate(f"M={label}", (xm, ym), textcoords="offset points",
                        xytext=offsets[label], fontsize=8.5,
                        ha=halign[label])
            for seed, x, y in zip(C.SEEDS, xs, ys):
                data_rows.append({
                    "dataset": ds, "method": "DM-Multi",
                    "budget": int(label), "seed": seed,
                    "comm_mb": float(x), "online_acc": float(y),
                    "mean_comm_mb": float(xm), "std_comm_mb": float(xsd),
                    "mean_online_acc": float(ym),
                    "std_online_acc": float(ysd), "n_seeds": len(C.SEEDS)})
        runs = _runs(ds, "direct_upload_base")
        xs = [C.run_metrics(o)["comm_total_bytes"] / 1e6 for _, o in runs]
        ys = [C.run_metrics(o)["online_avg"] for _, o in runs]
        xm, xsd = C.mean_std(xs)
        ym, ysd = C.mean_std(ys)
        ax.errorbar(xm, ym, xerr=xsd, yerr=ysd, fmt="*", color="#4D4D4D",
                    ms=10, capsize=2, lw=1, label="Direct + Base")
        ax.scatter(xs, ys, s=14, color="#4D4D4D", alpha=0.7,
                   edgecolors="white", linewidths=0.4, zorder=3)
        ax.annotate("Direct + Base\n(small ResNet)", (xm, ym),
                    textcoords="offset points", xytext=(-8, 10),
                    ha="right", fontsize=8.5)
        for seed, x, y in zip(C.SEEDS, xs, ys):
            data_rows.append({
                "dataset": ds, "method": "Direct + Base",
                "budget": None, "seed": seed,
                "comm_mb": float(x), "online_acc": float(y),
                "mean_comm_mb": float(xm), "std_comm_mb": float(xsd),
                "mean_online_acc": float(ym),
                "std_online_acc": float(ysd), "n_seeds": len(C.SEEDS)})
        ax.set_xlabel("Cumulative upload (MB)")
        ax.set_ylabel("Online average accuracy (%)")
        ax.set_title(f"({chr(97 + j)}) "
                     f"{ds.replace('cifar', 'CIFAR-')} — DM-Multi budget")
        ax.grid(alpha=0.22)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=(0, 0.20, 1, 1))
    _write_fig_data("fig6_budget_tradeoff", data_rows)
    _save(fig, "fig6_budget_tradeoff")


def _loss_curves(ds, route):
    """逐轮最后 epoch 训练 CE 与轮末 test NLL。"""
    runs = _runs(ds, route)
    tr, te = [], []
    for seed, o in runs:
        rs = sorted([r for r in o["rounds"] if int(r.get("round", -1)) >= 0],
                    key=lambda r: int(r["round"]))
        if [int(r["round"]) for r in rs] != list(range(C.NUM_ROUNDS)):
            raise ValueError(f"{ds}/{route}/seed{seed}: 轮次不完整")
        a, b = [], []
        for r in rs:
            pe = r.get("per_epoch")
            if not isinstance(pe, list) or len(pe) != 10:
                raise ValueError(
                    f"{ds}/{route}/seed{seed} r{r['round']}: "
                    f"per_epoch 不是 10 个 epoch")
            v = pe[-1].get("train_loss")
            t = r.get("test_loss")
            if v is None or t is None or not np.isfinite(v) or not np.isfinite(t):
                raise ValueError(
                    f"{ds}/{route}/seed{seed} r{r['round']}: loss 缺失/非有限")
            a.append(float(v))
            b.append(float(t))
        tr.append(a)
        te.append(b)
    tr = np.asarray(tr, dtype=float)
    te = np.asarray(te, dtype=float)
    return tr.mean(0), tr.std(0, ddof=1), te.mean(0), te.std(0, ddof=1)


def fig_training():
    routes = ["dm_multi", "exstream", "kip", "direct_upload_base"]
    fig, axes = plt.subplots(2, 2, figsize=(FIG_WIDTH, 4.8), sharex="col")
    data_rows = []
    x = np.arange(C.NUM_ROUNDS)
    for j, ds in enumerate(C.DATASETS):
        for row, key in ((0, "train"), (1, "test")):
            ax = axes[row, j]
            vals = []
            for route in routes:
                trm, trs, tem, tes = _loss_curves(ds, route)
                m, s = (trm, trs) if key == "train" else (tem, tes)
                _plot_curve(ax, x, m, s, route)
                vals += [float((m - s).min()), float((m + s).max())]
                if key == "train":
                    for t in x:
                        data_rows.append({
                            "dataset": ds, "method": LABEL[route],
                            "round": int(t),
                            "train_ce_mean": float(trm[t]),
                            "train_ce_std": float(trs[t]),
                            "test_nll_mean": float(tem[t]),
                            "test_nll_std": float(tes[t]),
                            "n_seeds": len(C.SEEDS)})
            _ylim(ax, min(vals), max(vals), floor_zero=True)
            ax.set_xlim(0, C.NUM_ROUNDS - 1)
            ax.set_xticks([0, 20, 40, 60, 79])
            if row == 1:
                ax.set_xlabel("Streaming round")
            ax.set_ylabel("Training CE" if key == "train"
                          else "Test NLL")
            ax.set_title(f"({chr(97 + row * 2 + j)}) "
                         f"{ds.replace('cifar', 'CIFAR-')}")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=(0.02, 0.09, 1, 1))
    _write_fig_data("fig7_training_generalization", data_rows)
    _save(fig, "fig7_training_generalization")


def main():
    fig_main()
    fig_ablation()
    fig_alignment()
    fig_comm()
    fig_compute()
    fig_budget()
    fig_training()


if __name__ == "__main__":
    main()
