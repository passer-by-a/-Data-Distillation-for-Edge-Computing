"""绘制合并后的资源开销图 fig_resource_costs（1x3 横向双栏布局）。

数据来源与口径：
- (a) 累计通信量：直接读取 paper_results/raw_runs 的原始 run JSON，
  按 application-message 的 theoretical_bytes 逐轮累加（含初始化阶段），
  得到 0..80 完成轮数上的 81 个累计统计点。
- (b)/(c) 计算量：直接读取原始 CIFAR-10 run JSON，调用现有 _flops.py
  的实测单元成本与解析计数（flops_vae / flops_raw），再按 export_metrics.py
  的相同阶段映射汇总；不根据论文表格反推，不修改任何实验结果。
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
import _flops as F  # noqa: E402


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
MARK_EVERY_COMM = 10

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


def _style_axes(ax, grid_axis="both"):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#444444")
        spine.set_linewidth(0.65)
    ax.tick_params(axis="both", which="major", direction="out",
                   length=3, width=0.6, color="#444444",
                   labelcolor="#222222", labelsize=8)
    if grid_axis == "y":
        ax.grid(False, axis="x")
        ax.grid(True, axis="y", color="#D0D0D0", linewidth=0.5,
                alpha=1.0)
    else:
        ax.grid(True, axis="both", color="#D0D0D0", linewidth=0.5,
                alpha=1.0)
    ax.set_axisbelow(True)


def _add_legend(ax, loc, handles=None, labels=None, fontsize=7.5):
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    leg = ax.legend(handles, labels, loc=loc, ncol=1, frameon=True,
                    facecolor="white", edgecolor="#D0D0D0",
                    framealpha=1.0, fontsize=fontsize, borderpad=0.25,
                    labelspacing=0.18, handlelength=1.5,
                    handletextpad=0.4, borderaxespad=0.35)
    leg.get_frame().set_linewidth(0.6)
    return leg


def _cum_comm(o):
    """累加 application-message bytes；返回 (completed_rounds, MB, total)。"""
    ent = sorted(o["communication"]["entries"],
                 key=lambda e: int(e["round"]))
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
        raise ValueError("通信末端与 summary cumulative_upload_bytes 不一致")
    if xs != list(range(NUM_ROUNDS + 1)):
        raise ValueError(
            f"累计通信横轴应为 0..{NUM_ROUNDS}，实际 {xs[:3]}..{xs[-3:]}")
    return np.asarray(xs, dtype=float), np.asarray(ys), total / 1e6


def _comm_data():
    categories = [
        ("Latent upload", ["dm_multi", "exstream", "kip"],
         "#1F77B4", "-", "o"),
        ("Image upload", ["direct_upload_base"],
         "#333333", "--", "D"),
    ]
    curves = {}
    raw_paths = set()
    for name, routes, _, _, _ in categories:
        for ds in C.DATASETS:
            series = []
            for route in routes:
                for seed in C.SEEDS:
                    o = C.load_run(ds, route, seed)
                    if o is None:
                        raise FileNotFoundError(
                            f"缺少 run: {ds}/{route}/seed{seed}")
                    _audit.validate_run(o, ds, route, seed)
                    raw_paths.add(C.run_path(ds, route, seed))
                    x, y, _ = _cum_comm(o)
                    series.append(y)
            ys = np.asarray(series)
            xs = np.arange(NUM_ROUNDS + 1, dtype=float)
            mean, std = ys.mean(0), ys.std(0, ddof=1)
            if name == "Latent upload":
                if not np.allclose(mean[0], 0.0, atol=1e-12):
                    raise ValueError(f"{ds} Latent upload 未从 0 MB 开始")
            else:
                if mean[0] <= 0.0:
                    raise ValueError(f"{ds} Image upload 缺少初始化通信量")
            curves[(name, ds)] = (xs, mean, std, len(series))
        y10 = curves[(name, "cifar10")][1]
        y100 = curves[(name, "cifar100")][1]
        diff = float(np.max(np.abs(y10 - y100)))
        if diff > 0.01:
            raise ValueError(
                f"{name}: C10/C100 通信差 {diff:.4f} MB 超过显示精度")
    return categories, curves, raw_paths


# 阶段映射与 export_metrics.py 完全一致。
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
GROUP_STAGES_FULL = {
    "A": ["base_model", "init_encode", "init_rep_build", "cloud_init_fit"],
    "B": ["online_vae_train", "online_encode", "alignment"],
    "C": ["rep_update"],
    "D": ["online_cloud"],
}
GROUP_STAGES_EXCL = {
    "B": ["online_encode", "alignment"],
    "C": ["rep_update"],
    "D": ["online_cloud"],
}
ROUTES_B = ["dm_multi", "exstream", "kip", "direct_upload_base"]
ROUTES_C = ["dm_multi", "exstream", "kip"]
METHOD_LABEL = {
    "dm_multi": "DM",
    "exstream": "ExStream",
    "kip": "KIP",
    "direct_upload_base": "Image upload",
}
XTICK_LABEL = {
    "dm_multi": "DM",
    "exstream": "ExStream",
    "kip": "KIP",
    "direct_upload_base": "Image\nupload",
}


def _compute_data():
    """直接从原始 CIFAR-10 run 日志与 _flops 公式重算各阶段 TFLOPs。"""
    units = F.measure_units()
    ds = "cifar10"
    per_seed = {}
    for route in ROUTES_B:
        vals_full, vals_excl = [], []
        init_vals, vae_vals = [], []
        for seed in C.SEEDS:
            o = C.load_run(ds, route, seed)
            if o is None:
                raise FileNotFoundError(f"缺少 run: {ds}/{route}/seed{seed}")
            _audit.validate_run(o, ds, route, seed)
            if route == "direct_upload_base":
                f = F.flops_raw(o, units)
            else:
                f = F.flops_vae(o, units)
            for s in F.STAGES:
                if s not in f or not np.isfinite(f[s]):
                    raise ValueError(f"{ds}/{route}/seed{seed}: 缺少 {s}")
            total = sum(float(f[s]) for s in F.STAGES) / 1e12
            full = {
                k: sum(float(f[s]) for s in GROUP_STAGES_FULL[k]) / 1e12
                for k in GROUP_ORDER
            }
            excl = {
                k: sum(float(f[s]) for s in GROUP_STAGES_EXCL[k]) / 1e12
                for k in GROUP_STAGES_EXCL
            }
            init = full["A"]
            vae = float(f["online_vae_train"]) / 1e12
            if not np.isclose(sum(full.values()), total,
                              rtol=1e-9, atol=1e-9):
                raise ValueError(f"{ds}/{route}/{seed}: 全流程阶段不守恒")
            if not np.isclose(sum(excl.values()), total - init - vae,
                              rtol=1e-9, atol=1e-9):
                raise ValueError(f"{ds}/{route}/{seed}: 剔除后阶段不守恒")
            vals_full.append(full)
            vals_excl.append(excl)
            init_vals.append(init)
            vae_vals.append(vae)
        out = {}
        for scope, rows in (("full", vals_full),
                            ("online_excl_vae", vals_excl)):
            keys = GROUP_ORDER if scope == "full" else ["B", "C", "D"]
            agg = {}
            for k in keys:
                arr = np.asarray([r[k] for r in rows])
                agg[k] = (float(arr.mean()), float(arr.std(ddof=1)))
            totals = np.asarray([sum(r.values()) for r in rows])
            agg["T"] = (float(totals.mean()), float(totals.std(ddof=1)))
            out[scope] = agg
        out["init"] = (float(np.mean(init_vals)),
                       float(np.std(init_vals, ddof=1)))
        out["vae"] = (float(np.mean(vae_vals)),
                      float(np.std(vae_vals, ddof=1)))
        per_seed[route] = out
    return per_seed


def _load_grouped_reference():
    path = os.path.join(C.OUT, "resources", "grouped_compute.csv")
    if not os.path.exists(path):
        return {}
    ref = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["dataset"] != "cifar10":
                continue
            ref[(r["route"], r["scope"], r["group_key"])] = \
                float(r["tflops_mean"])
    return ref


def _check_compute(per_seed):
    ref = _load_grouped_reference()
    for route in ROUTES_B:
        for scope in ("full", "online_excl_vae"):
            for key, (mean, _) in per_seed[route][scope].items():
                if ref:
                    expected = ref.get((route, scope, key))
                    if expected is None or not np.isclose(
                            mean, expected, rtol=1e-9, atol=1e-6):
                        raise AssertionError(
                            f"grouped_compute 不一致 {route}/{scope}/{key}: "
                            f"{mean} vs {expected}")
    full = {r: per_seed[r]["full"]["T"][0] for r in ROUTES_B}
    excl = {r: per_seed[r]["online_excl_vae"]["T"][0] for r in ROUTES_C}
    exp_full = {"dm_multi": 1894.7, "exstream": 1821.3,
                "kip": 1848.7, "direct_upload_base": 1731.2}
    exp_excl = {"dm_multi": 92.4, "exstream": 19.1, "kip": 46.4}
    for r, e in exp_full.items():
        if abs(full[r] - e) > 0.05:
            raise AssertionError(f"{r} 全流程 {full[r]:.2f} != {e}")
    for r, e in exp_excl.items():
        if abs(excl[r] - e) > 0.05:
            raise AssertionError(f"{r} 剔除后 {excl[r]:.2f} != {e}")
    init = per_seed["dm_multi"]["init"][0]
    vae = per_seed["dm_multi"]["vae"][0]
    cloud_lat = per_seed["dm_multi"]["full"]["D"][0]
    cloud_img = per_seed["direct_upload_base"]["full"]["D"][0]
    for name, val, exp, nd in (
            ("edge VAE init", init, 499.0, 1),
            ("online VAE train", vae, 1303.2, 1),
            ("latent cloud", cloud_lat, 0.834, 3),
            ("image cloud", cloud_img, 989.3, 1)):
        if abs(round(val, nd) - exp) > 10 ** (-nd) * 0.51:
            raise AssertionError(f"{name} {val} 与 {exp} 不一致")
    return full, excl, init, vae, cloud_lat, cloud_img


def _check_comm(categories, curves):
    totals, ends = {}, {}
    for name, _, _, _, _ in categories:
        for ds in C.DATASETS:
            _, mean, _, _ = curves[(name, ds)]
            totals[name] = totals.get(name, 0.0) + float(mean[-1]) / 2
            ends[(name, ds)] = float(mean[-1])
    latent = totals["Latent upload"]
    image = totals["Image upload"]
    if abs(round(latent, 2) - 40.72) > 0.005:
        raise AssertionError(f"Latent upload {latent:.4f} != 40.72")
    if abs(round(image, 2) - 151.25) > 0.005:
        raise AssertionError(f"Image upload {image:.4f} != 151.25")
    reduction = 1.0 - latent / image
    if abs(reduction * 100 - 73.1) > 0.1:
        raise AssertionError(f"总通信降低 {reduction * 100:.2f}% != 73.1%")
    init_img = float(curves[("Image upload", "cifar10")][1][0])
    stream_img = image - init_img
    stream_red = 1.0 - latent / stream_img
    if abs(round(stream_img, 2) - 121.00) > 1.0:
        raise AssertionError(f"流式 Image upload {stream_img:.2f} != 121.00")
    if abs(stream_red * 100 - 66.3) > 0.2:
        raise AssertionError(
            f"流式通信降低 {stream_red * 100:.2f}% != 66.3%")
    return latent, image, reduction, init_img, stream_img, stream_red


def _write_comm_csv(categories, curves):
    path = os.path.join(C.OUT, "figures", "cumulative_communication_data.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "category", "completed_rounds",
                    "cumulative_mb", "cumulative_mb_std", "n_runs"])
        for name, _, _, _, _ in categories:
            for ds in C.DATASETS:
                xs, mean, std, n = curves[(name, ds)]
                for i, t in enumerate(xs):
                    w.writerow([ds, name, int(t), float(mean[i]),
                                float(std[i]), n])
    print("data", path)
    return path


def _write_compute_csv(per_seed):
    path = os.path.join(C.OUT, "figures", "staged_compute_data.csv")
    full_keys = GROUP_ORDER + ["T"]
    excl_keys = ["B", "C", "D", "T"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "panel", "scope", "method", "stage_key",
                    "stage", "included_stages", "tflops_mean",
                    "tflops_std", "n_seeds"])
        for route in ROUTES_B:
            for key in full_keys:
                mean, std = per_seed[route]["full"][key]
                stage = "Total" if key == "T" else GROUP_LABEL[key]
                comps = ("all_stages" if key == "T" else
                         "+".join(GROUP_STAGES_FULL[key]))
                w.writerow(["cifar10", "b", "full",
                            METHOD_LABEL[route], key, stage, comps,
                            mean, std, len(C.SEEDS)])
        for route in ROUTES_C:
            for key in excl_keys:
                mean, std = per_seed[route]["online_excl_vae"][key]
                stage = "Total" if key == "T" else GROUP_LABEL[key]
                comps = ("all_online_stages_excluding_vae" if key == "T" else
                         "+".join(GROUP_STAGES_EXCL[key]))
                w.writerow(["cifar10", "c", "online_excl_vae",
                            METHOD_LABEL[route], key, stage, comps,
                            mean, std, len(C.SEEDS)])
    print("data", path)
    return path


def _stacked_bars(ax, x, data, routes, keys, scope, label_bars=True):
    bottom = np.zeros(len(routes), dtype=float)
    for k in keys:
        vals = np.asarray([data[r][scope][k][0] for r in routes])
        ax.bar(x, vals, width=0.60, bottom=bottom, color=GROUP_COLOR[k],
               label=GROUP_LABEL[k] if label_bars else None,
               edgecolor="white", linewidth=0.6, zorder=2)
        bottom += vals
    for i, v in enumerate(bottom):
        ax.annotate(f"{v:.1f}", xy=(x[i], v), xytext=(0, 2.5),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=8.2, color="#222222", zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([XTICK_LABEL[r] for r in routes], fontsize=8)
    ax.set_xlim(x[0] - 0.55, x[-1] + 0.55)
    return bottom


def main():
    categories, comm_curves, raw_paths = _comm_data()
    comm_stats = _check_comm(categories, comm_curves)
    compute = _compute_data()
    comp_stats = _check_compute(compute)

    fig, axes = plt.subplots(1, 3, figsize=(FIG_WIDTH, FIG_HEIGHT))
    fig.subplots_adjust(left=0.068, right=0.992, top=0.865, bottom=0.205,
                        wspace=0.34)

    # (a) Cumulative upload
    ax = axes[0]
    for name, _, color, ls, marker in categories:
        first = True
        for ds in C.DATASETS:
            xs, mean, _, _ = comm_curves[(name, ds)]
            ax.plot(xs, mean, color=color, ls=ls, lw=1.2, marker=marker,
                    markevery=MARK_EVERY_COMM, ms=2.8,
                    label=name if first else None, zorder=3)
            first = False
        ends = [comm_curves[(name, ds)][1][-1] for ds in C.DATASETS]
        val = float(np.mean(ends))
        ax.annotate(f"{val:.2f} MB", xy=(80, val), xytext=(-4, 4),
                    textcoords="offset points", ha="right", va="bottom",
                    fontsize=8.0, color="#222222", zorder=4)
    ax.set_xlim(-1, NUM_ROUNDS + 1)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_ylim(0, 180)
    ax.set_yticks([0, 30, 60, 90, 120, 150])
    ax.set_xlabel("Completed streaming rounds", fontsize=9)
    ax.set_ylabel("Cumulative upload (MB)", fontsize=9, labelpad=2)
    ax.set_title("(a) Cumulative upload", fontsize=9, pad=4)
    _style_axes(ax, "both")
    _add_legend(ax, "upper left")

    # (b) Complete pipeline
    ax = axes[1]
    xb = np.arange(len(ROUTES_B), dtype=float)
    totals_b = _stacked_bars(ax, xb, compute, ROUTES_B, GROUP_ORDER,
                             "full", label_bars=True)
    ax.set_ylim(0, float(np.ceil(max(totals_b) * 1.20 / 10) * 10))
    ax.set_yticks([0, 500, 1000, 1500, 2000])
    ax.set_ylabel("Estimated compute (TFLOPs)", fontsize=9, labelpad=2)
    ax.set_title("(b) Complete pipeline", fontsize=9, pad=4)
    _style_axes(ax, "y")

    # (c) Other online stages：剔除 Initialization 与在线 VAE 训练，
    # 保留 Online representation 中的 feature encoding + alignment。
    ax = axes[2]
    xc = np.arange(len(ROUTES_C), dtype=float)
    _stacked_bars(ax, xc, compute, ROUTES_C, ["B", "C", "D"],
                  "online_excl_vae", label_bars=False)
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.axhline(0, color="#666666", lw=0.6, zorder=1)
    ax.set_ylabel("Estimated compute (TFLOPs)", fontsize=9, labelpad=2)
    ax.set_title("(c) Other online stages", fontsize=9, pad=4)
    _style_axes(ax, "y")
    h, l = axes[1].get_legend_handles_labels()
    _add_legend(ax, "upper right", handles=h, labels=l)

    out_dir = os.path.join(C.OUT, "figures")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, "fig_resource_costs")
    fig.savefig(base + ".pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(base + ".png", dpi=600, bbox_inches="tight",
                pad_inches=0.01)
    plt.close(fig)
    print("figure", base)

    _write_comm_csv(categories, comm_curves)
    _write_compute_csv(compute)

    latent, image, reduction, init_img, stream_img, stream_red = comm_stats
    full, excl, init, vae, cloud_lat, cloud_img = comp_stats
    print("font", FONT_FAMILY, FONT_PATH)
    print("raw runs:", len(raw_paths), "files")
    print(f"comm: latent={latent:.4f} MB, image={image:.4f} MB, "
          f"reduction={reduction * 100:.2f}%, image init={init_img:.4f} MB, "
          f"stream image={stream_img:.4f} MB, "
          f"stream reduction={stream_red * 100:.2f}%")
    print(f"compute full: " + ", ".join(
        f"{METHOD_LABEL[r]}={full[r]:.1f}" for r in ROUTES_B))
    print(f"compute excl: " + ", ".join(
        f"{METHOD_LABEL[r]}={excl[r]:.1f}" for r in ROUTES_C))
    print(f"edge init={init:.1f}, online vae={vae:.1f}, "
          f"latent cloud={cloud_lat:.3f}, image cloud={cloud_img:.1f}")
    print("consistency OK")
    return base


if __name__ == "__main__":
    main()
