"""生成论文 Figure 1–7：矢量 PDF + 300 dpi PNG。

所有曲线只从 ``paper_results/raw_runs`` 的原始 run JSON 重建，不读取
checkpoint，也不需要 GPU。缺少 run/seed/轮次时直接抛错；不截断曲线、
不挑选 seed、不删除不利结果。阴影与误差条均为 3 个 seed 的样本标准差
（ddof=1）。

绘图样式：Times New Roman（缺失时 STIXGeneral）、白色背景、四边细边框、
浅灰主网格、细线、小标记、图内图例。全部图为单栏 3.5 in、子图 1:1；
不做 bbox_inches 裁剪，保证 PDF 页面宽度固定。
"""
import os
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.ticker import MaxNLocator

import _common as C
import _audit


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
        "未找到 Times New Roman 或 STIXGeneral；"
        f"最后错误: {last}")


FONT_FAMILY, FONT_PATH = _resolve_font()
FIG_WIDTH = 3.5
FIG_SINGLE = 3.5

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

# 主方法统一配色/线型/标记；同一路线在所有图中保持一致。
STYLE = {
    "dm_multi": dict(color="#1F77B4", ls="-", marker="o"),
    "exstream": dict(color="#2CA02C", ls="--", marker="s"),
    "kip": dict(color="#FF7F0E", ls="-.", marker="^"),
    "direct_upload_base": dict(color="#333333", ls=":", marker="D"),
    "full": dict(color="#1F77B4", ls="-", marker="o"),
    "frozen_encoder": dict(color="#D62728", ls="--", marker="s"),
    "no_alignment": dict(color="#8C564B", ls="-.", marker="^"),
    "current_only": dict(color="#9467BD", ls=":", marker="D"),
}
LABEL = {
    "dm_multi": "DM",
    "exstream": "ExStream",
    "kip": "KIP",
    "direct_upload_base": "Image upload",
    "full": "Full (DM)",
    "frozen_encoder": "Frozen encoder",
    "no_alignment": "Without alignment",
    "current_only": "Current-batch representatives",
}
MARK_EVERY = 9


def _style_axes(ax, grid_axis="both"):
    """四边细边框、向外短刻度、浅灰主网格。"""
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#444444")
        spine.set_linewidth(0.65)
    ax.tick_params(axis="both", which="major", direction="out",
                   length=3, width=0.6, color="#444444",
                   labelcolor="#222222", labelsize=8)
    if grid_axis == "y":
        ax.grid(False, axis="x")
        ax.grid(True, axis="y", color="#D0D0D0", linewidth=0.5, alpha=1.0)
    else:
        ax.grid(True, axis="both", color="#D0D0D0", linewidth=0.5, alpha=1.0)
    ax.set_axisbelow(True)


def _ax_legend(ax, loc, ncol=1, handles=None, labels=None):
    """图内紧凑图例；放不进时由调用方换角落。"""
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    leg = ax.legend(handles, labels, loc=loc, ncol=ncol, frameon=True,
                    facecolor="white", edgecolor="#D0D0D0",
                    framealpha=1.0, fontsize=6.8, borderpad=0.2,
                    labelspacing=0.15, handlelength=1.2,
                    handletextpad=0.3, borderaxespad=0.3)
    leg.get_frame().set_linewidth(0.6)
    return leg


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


def _save(fig, name, pad=0.03):
    """固定 3.5 in 宽度不变，仅纵向裁掉多余白边后保存。

    横向保留完整 figsize（避免缩放字体）；纵向按实际内容 bbox 裁剪，
    只留 pad 英寸边距。图内坐标轴、字体与数据均不受影响。
    """
    from matplotlib.transforms import Bbox
    os.makedirs(os.path.join(C.OUT, "figures"), exist_ok=True)
    base = os.path.join(C.OUT, "figures", name)
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    fw, fh = fig.get_size_inches()
    y0 = max(0.0, bb.y0 - pad)
    y1 = min(fh, bb.y1 + pad)
    crop = Bbox.from_extents(0.0, y0, fw, y1)
    fig.savefig(base + ".pdf", bbox_inches=crop)
    fig.savefig(base + ".png", dpi=300, bbox_inches=crop)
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
        lo = 0.0
    ax.set_ylim(lo, hi)


def _dense_ticks(ax, x=True, y=True, nbins=8):
    """约 8 个主刻度；由 MaxNLocator 选择易读的整齐数值。"""
    if x:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=nbins))
    if y:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=nbins))


def _plot_curve(ax, x, m, s, route, label=None, lw=1.25, ms=2.5):
    st = STYLE[route]
    # 误差带先画，曲线后画，保证曲线在带上方。
    ax.fill_between(x, m - s, m + s, color=st["color"], alpha=0.12,
                    linewidth=0, zorder=2)
    ax.plot(x, m, color=st["color"], ls=st["ls"], lw=lw,
            marker=st["marker"], markevery=MARK_EVERY, ms=ms,
            label=label or LABEL[route], zorder=3)


def fig_main():
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH, 2.45),
                             sharey=False)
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
        ax.set_xlabel("Streaming round")
        ax.set_ylabel("Test accuracy (%)")
        ax.set_title(f"({chr(97 + j)}) {ds.replace('cifar', 'CIFAR-')}")
        _style_axes(ax, "both")
        _dense_ticks(ax)
        ax.set_box_aspect(1)
    _ax_legend(axes[1], "lower right", ncol=1)
    fig.tight_layout(pad=0.2)
    _write_fig_data("fig1_main_online_accuracy", data_rows)
    _save(fig, "fig1_main_online_accuracy")


def fig_ablation():
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH, 2.45),
                             sharey=False)
    routes = ["full", "frozen_encoder", "no_alignment"]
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
        ax.set_xlabel("Streaming round")
        ax.set_ylabel("Test accuracy (%)")
        ax.set_title(f"({chr(97 + j)}) {ds.replace('cifar', 'CIFAR-')}")
        _style_axes(ax, "both")
        _dense_ticks(ax)
        ax.set_box_aspect(1)
    _ax_legend(axes[1], "lower right", ncol=1)
    fig.tight_layout(pad=0.2)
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
    """Fig.3 由独立脚本生成（1x3 横向布局，600 dpi 预览）。"""
    import plot_fig3_alignment
    plot_fig3_alignment.main()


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
    """单栏：合并两个数据集，只保留 Latent upload 与 Image upload。"""
    categories = [
        ("Latent upload", ["dm_multi", "exstream", "kip"],
         "Latent upload", "#1F77B4", "-", "o"),
        ("Image upload", ["direct_upload_base"],
         "Image upload", "#333333", "--", "D"),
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

    fig, ax = plt.subplots(figsize=(FIG_SINGLE, FIG_SINGLE))
    for name, routes, label, color, ls, marker in categories:
        first = True
        for ds in C.DATASETS:
            xs, ys = category_curves[name][ds]
            ax.plot(xs, ys.mean(0), color=color, ls=ls, lw=1.3,
                    marker=marker, markevery=MARK_EVERY, ms=2.6,
                    label=label if first else None, zorder=3)
            first = False
        ends = []
        for ds in C.DATASETS:
            _, ys = category_curves[name][ds]
            ends += list(ys[:, -1])
        vals = np.asarray(ends)
        if len({round(float(v), 1) for v in vals}) != 1:
            raise ValueError(f"{name}: 末端 MB 在 0.1 MB 精度下不一致")
        ax.annotate(f"{vals.mean():.1f} MB", xy=(80, vals.mean()),
                    xytext=(-3, 5), textcoords="offset points",
                    ha="right", fontsize=8)
    ax.set_xlim(0, 80)
    ax.set_xlabel("Completed streaming rounds")
    ax.set_ylabel("Cumulative upload (MB)")
    ax.set_ylim(0, 165)
    _style_axes(ax, "both")
    _dense_ticks(ax)
    ax.set_box_aspect(1)
    _ax_legend(ax, "lower right", ncol=2)
    fig.tight_layout(pad=0.2)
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
    "B": "#1F77B4",
    "C": "#2CA02C",
    "D": "#FF7F0E",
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


def _stacked_groups(ax, x, data, routes, keys, scope, label_fmt,
                    rotation=15):
    bottom = np.zeros(len(routes))
    for k in keys:
        vals = np.asarray([data[(r, scope)][k]["mean"] for r in routes])
        ax.bar(x, vals, 0.6, bottom=bottom, color=GROUP_COLOR[k],
               label=GROUP_LABEL[k], edgecolor="white", linewidth=0.5,
               zorder=2)
        bottom += vals
    for i, v in enumerate(bottom):
        txt = f"{v:.0f}" if label_fmt == "int" else f"{v:.1f}"
        ax.text(x[i], v, txt, ha="center", va="bottom", fontsize=8,
                color="#222222")
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL[r] for r in routes], rotation=rotation,
                       ha="right")
    ax.set_ylim(0, float(bottom.max()) * 1.16)
    _style_axes(ax, "y")
    return bottom


def fig_compute():
    routes = ["dm_multi", "exstream", "kip", "direct_upload_base"]
    latent = ["dm_multi", "exstream", "kip"]
    grouped = _load_grouped_compute()
    data_rows = []
    # CIFAR-100 数值继续写入绘图数据 CSV 与资源表，只是不进入本图。
    for ds in C.DATASETS:
        for route in routes:
            for scope, keys in (("full", GROUP_ORDER),
                                ("online_excl_vae", ["B", "C", "D"])):
                # 右图只展示三个潜空间方法；C100 数值仍写入 CSV。
                if scope == "online_excl_vae" and route not in latent:
                    continue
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
                            "method": LABEL[route],
                            "group_key": k, "group": got[k]["group"],
                            "mean_tflops": got[k]["mean"],
                            "std_tflops": got[k]["std"],
                            "n_seeds": 3})
                    else:
                        data_rows.append({
                            "dataset": ds, "scope": scope,
                            "method": LABEL[route],
                            "group_key": "T", "group": "Total",
                            "mean_tflops": got["T"]["mean"],
                            "std_tflops": got["T"]["std"],
                            "n_seeds": 3})
                ssum = sum(got[k]["mean"] for k in keys)
                if not np.isclose(ssum, got["T"]["mean"],
                                  rtol=1e-9, atol=1e-9):
                    raise ValueError(
                        f"Fig.5 {ds}/{route}/{scope}: {ssum} != "
                        f"{got['T']['mean']}")

    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH, 3.1))
    ds = "cifar10"
    x4 = np.arange(len(routes))
    data = {(r, scope): grouped[(ds, r, scope)]
            for r in routes
            for scope in ("full", "online_excl_vae")}
    ax = axes[0]
    _stacked_groups(ax, x4, data, routes, GROUP_ORDER, "full", "int",
                    rotation=40)
    ax.set_ylabel("Estimated compute (TFLOPs)")
    ax.set_title("(a) Complete pipeline")
    _dense_ticks(ax, x=False)
    ax.set_box_aspect(1)

    x3 = np.arange(len(latent))
    ax = axes[1]
    _stacked_groups(ax, x3, data, latent, ["B", "C", "D"],
                    "online_excl_vae", "one", rotation=40)
    ax.set_ylim(0, 160)
    ax.set_ylabel("Estimated compute (TFLOPs)")
    ax.set_title("(b) Other online stages")
    _dense_ticks(ax, x=False)
    ax.set_box_aspect(1)

    h, l = axes[0].get_legend_handles_labels()
    _ax_legend(axes[1], "upper right", ncol=1, handles=h, labels=l)
    fig.tight_layout(pad=0.2)
    _write_fig_data("fig5_staged_compute", data_rows)
    _save(fig, "fig5_staged_compute")


def fig_budget():
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH, 2.6))
    markers = {"245": "o", "490": "s", "980": "^"}
    data_rows = []
    for j, ds in enumerate(C.DATASETS):
        ax = axes[j]
        yvals = []
        for label, route in (("245", "m245"), ("490", "m490"),
                             ("980", "m980")):
            runs = _runs(ds, route)
            xs = [C.run_metrics(o)["comm_total_bytes"] / 1e6
                  for _, o in runs]
            ys = [C.run_metrics(o)["online_avg"] for _, o in runs]
            xm, xsd = C.mean_std(xs)
            ym, ysd = C.mean_std(ys)
            yvals += [ym - ysd, ym + ysd]
            ax.errorbar(xm, ym, xerr=xsd, yerr=ysd, fmt=markers[label],
                        color="#1F77B4", ms=3.5, capsize=2, lw=0.9,
                        elinewidth=0.8, capthick=0.8,
                        label=f"M={label} (DM)", zorder=2)
            ax.scatter(xs, ys, s=5, color="#1F77B4", alpha=0.5,
                       edgecolors="none", zorder=3)
            for seed, x, y in zip(C.SEEDS, xs, ys):
                data_rows.append({
                    "dataset": ds, "method": "DM",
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
        yvals += [ym - ysd, ym + ysd]
        ax.errorbar(xm, ym, xerr=xsd, yerr=ysd, fmt="D",
                    color="#333333", ms=4.0, capsize=2, lw=0.9,
                    elinewidth=0.8, capthick=0.8,
                    label="Image upload", zorder=2)
        ax.scatter(xs, ys, s=6, color="#333333", alpha=0.55,
                   edgecolors="none", zorder=3)
        for seed, x, y in zip(C.SEEDS, xs, ys):
            data_rows.append({
                "dataset": ds, "method": "Image upload",
                "budget": None, "seed": seed,
                "comm_mb": float(x), "online_acc": float(y),
                "mean_comm_mb": float(xm), "std_comm_mb": float(xsd),
                "mean_online_acc": float(ym),
                "std_online_acc": float(ysd), "n_seeds": len(C.SEEDS)})
        ax.set_xlabel("Cumulative upload (MB)")
        ax.set_ylabel("Online average accuracy (%)")
        ax.set_title(f"({chr(97 + j)}) {ds.replace('cifar', 'CIFAR-')}")
        ax.set_xlim(0, 168)
        _ylim(ax, min(yvals), max(yvals), floor_zero=False)
        _style_axes(ax, "both")
        _dense_ticks(ax)
        ax.set_box_aspect(1)
    _ax_legend(axes[0], "lower left", ncol=1)
    fig.tight_layout(pad=0.2)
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
    """主文只展示每轮最后 epoch 的训练 CE；test NLL 仍写入数据 CSV。"""
    routes = ["dm_multi", "exstream", "kip", "direct_upload_base"]
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH, 2.45))
    data_rows = []
    x = np.arange(C.NUM_ROUNDS)
    for j, ds in enumerate(C.DATASETS):
        ax = axes[j]
        vals = []
        for route in routes:
            trm, trs, tem, tes = _loss_curves(ds, route)
            _plot_curve(ax, x, trm, trs, route)
            vals += [float((trm - trs).min()), float((trm + trs).max())]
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
        ax.set_xlabel("Streaming round")
        ax.set_ylabel("Training CE")
        ax.set_title(f"({chr(97 + j)}) {ds.replace('cifar', 'CIFAR-')}")
        _style_axes(ax, "both")
        _dense_ticks(ax)
        ax.set_box_aspect(1)
    _ax_legend(axes[1], "upper right", ncol=1)
    fig.tight_layout(pad=0.2)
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
