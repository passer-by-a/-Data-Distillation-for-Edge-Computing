"""生成论文 Figure 1–6：矢量 PDF + PNG 预览。"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import _common as C
import _flops as F

plt.rcParams.update({
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

COLORS = {
    "dm_multi": "#0072B2",
    "exstream": "#009E73",
    "kip": "#D55E00",
    "direct_upload_no_base": "#4D4D4D",
    "direct_upload_base": "#000000",
    "full": "#0072B2",
    "frozen_encoder": "#E69F00",
    "no_alignment": "#009E73",
    "current_only": "#CC79A7",
}
STYLES = {
    "dm_multi": "-", "exstream": "-", "kip": "-",
    "direct_upload_no_base": "--", "direct_upload_base": "-.",
    "full": "-", "frozen_encoder": "--",
    "no_alignment": "-.", "current_only": ":",
}
MARKERS = {"dm_multi": "o", "exstream": "s", "kip": "^",
           "direct_upload_no_base": "v", "direct_upload_base": "D",
           "full": "o", "frozen_encoder": "s",
           "no_alignment": "^", "current_only": "v"}


def _curves(ds, route, key="acc"):
    runs = C.load_route(ds, route)
    out = []
    for _, o in runs:
        m = C.run_metrics(o)
        arr = m["acc_curve"] if key == "acc" else (
            m["nll_curve"] if key == "nll" else m["f1_curve"])
        if arr:
            out.append([np.nan if v is None else float(v) for v in arr])
    if not out:
        return None, None, 0
    n = min(len(a) for a in out)
    a = np.asarray([x[:n] for x in out], dtype=float)
    return a.mean(0), a.std(0, ddof=1) if len(a) > 1 else np.zeros(n), len(a)


def _save(fig, name):
    os.makedirs(os.path.join(C.OUT, "figures"), exist_ok=True)
    base = os.path.join(C.OUT, "figures", name)
    fig.savefig(base + ".pdf", bbox_inches="tight")
    fig.savefig(base + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("figure", base)


def fig_main():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=False)
    for j, ds in enumerate(C.DATASETS):
        ax = axes[j]
        for route in ["dm_multi", "exstream", "kip",
                      "direct_upload_base"]:
            m, s, n = _curves(ds, route)
            if m is None:
                continue
            x = np.arange(1, len(m) + 1)
            ax.plot(x, m, STYLES[route], color=COLORS[route], lw=1.3,
                    label=C.LABELS[route])
            ax.fill_between(x, m - s, m + s, color=COLORS[route], alpha=0.14,
                            linewidth=0)
        ax.set_title(ds.replace("cifar", "CIFAR-"))
        ax.set_xlabel("Streaming round")
        ax.set_xlim(1, C.NUM_ROUNDS)
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.22)
    axes[0].set_ylabel("Online test accuracy (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    _save(fig, "fig1_main_online_accuracy")


def fig_ablation():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=False)
    for j, ds in enumerate(C.DATASETS):
        ax = axes[j]
        for route in ["full", "frozen_encoder", "no_alignment",
                      "current_only"]:
            m, s, n = _curves(ds, route)
            if m is None:
                continue
            x = np.arange(1, len(m) + 1)
            ax.plot(x, m, STYLES[route], color=COLORS[route], lw=1.3,
                    label=route)
            ax.fill_between(x, m - s, m + s, color=COLORS[route],
                            alpha=0.13, linewidth=0)
        ax.set_title(ds.replace("cifar", "CIFAR-"))
        ax.set_xlabel("Streaming round")
        ax.set_xlim(1, C.NUM_ROUNDS)
    axes[0].set_ylabel("Online test accuracy (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    _save(fig, "fig2_ablation_curves")


def _align_series(ds):
    before, after, rounds = [], [], None
    per_seed = {}
    for seed in C.SEEDS:
        o = C.load_run(ds, "full", seed)
        if o is None:
            continue
        rr = []
        for r in o["rounds"]:
            if int(r.get("round", -1)) < 0 or not r.get("vae_updated"):
                continue
            al = r.get("alignment") or {}
            if al.get("method") != "diagonal_affine":
                continue
            rr.append((int(r["round"]), float(al["no_align_heldout_mse"]),
                       float(al["heldout_mse"])))
        if rr:
            per_seed[seed] = rr
    if not per_seed:
        return None
    rounds = [x[0] for x in next(iter(per_seed.values()))]
    b = np.asarray([[x[1] for x in v] for v in per_seed.values()])
    a = np.asarray([[x[2] for x in v] for v in per_seed.values()])
    return rounds, b, a


def _paired_curve(ds):
    full = {s: o for s, o in C.load_route(ds, "full")}
    noal = {s: o for s, o in C.load_route(ds, "no_alignment")}
    seeds = sorted(set(full) & set(noal))
    if not seeds:
        return None, None, None
    n = min(len([r for r in full[s]["rounds"] if int(r["round"]) >= 0])
            for s in seeds)
    diffs, up = [], []
    for s in seeds:
        rf = [r for r in full[s]["rounds"] if int(r["round"]) >= 0][:n]
        rn = [r for r in noal[s]["rounds"] if int(r["round"]) >= 0][:n]
        diffs.append([float(a["acc"]) - float(b["acc"])
                      for a, b in zip(rf, rn)])
        up = [bool(a.get("vae_updated")) for a in rf]
    d = np.asarray(diffs)
    return d.mean(0), d.std(0, ddof=1) if len(d) > 1 else np.zeros(n), up


def fig_alignment():
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex="col")
    for j, ds in enumerate(C.DATASETS):
        ser = _align_series(ds)
        ax = axes[0, j]
        if ser is not None:
            rounds, b, a = ser
            x = np.asarray(rounds) + 1
            ax.plot(x, b.mean(0), "o-", color="#D55E00", lw=1.2, ms=3,
                    label="before alignment")
            ax.plot(x, a.mean(0), "s-", color="#0072B2", lw=1.2, ms=3,
                    label="after alignment")
            ax.set_title(ds.replace("cifar", "CIFAR-"))
            ax.set_ylabel("Held-out anchor MSE")
            ax.set_yscale("log")
        md, sd, up = _paired_curve(ds)
        ax = axes[1, j]
        if md is not None:
            x = np.arange(1, len(md) + 1)
            ax.axhline(0, color="0.5", lw=0.8)
            ax.plot(x, md, "-", color="#0072B2", lw=1.1)
            ax.fill_between(x, md - sd, md + sd, color="#0072B2",
                            alpha=0.15, linewidth=0)
            ux = x[[i for i, v in enumerate(up) if v]]
            ax.plot(ux, md[[i for i, v in enumerate(up) if v]], "o",
                    color="#D55E00", ms=3, label="encoder update round")
            ax.set_xlabel("Streaming round")
            ax.set_ylabel("Full $-$ no-alignment acc. (pp)")
            ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    _save(fig, "fig3_alignment")


def _cum_bytes(o, include_base=True):
    ent = o["communication"]["entries"]
    xs, ys, total = [], [], 0.0
    for e in ent:
        r = int(e["round"])
        if not include_base and r < 0:
            continue
        total += float(e["breakdown"]["features"]) / 1e6
        xs.append(r + 1)      # Base 上传 r=-1 → x=0；线上 r=0 → x=1
        ys.append(total)
    return np.asarray(xs), np.asarray(ys)


def fig_comm():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for j, ds in enumerate(C.DATASETS):
        ax = axes[j]
        routes = [("dm_multi", "VAE latent (3 methods)"),
                  ("direct_upload_no_base",
                   "Direct, no Base (= Base online-only)"),
                  ("direct_upload_base", "Direct + Base (full)")]
        for route, lab in routes:
            runs = C.load_route(ds, route)
            if not runs:
                continue
            curves = [_cum_bytes(o, True) for _, o in runs]
            n = min(len(y) for _, y in curves)
            x = curves[0][0][:n]
            y = np.asarray([c[1][:n] for c in curves])
            ax.plot(x, y.mean(0), "-" if route == "dm_multi" else
                    ("--" if route == "direct_upload_no_base" else "-."),
                    color=COLORS[route], lw=1.3, label=lab)
        ax.set_title(ds.replace("cifar", "CIFAR-"))
        ax.set_xlabel("Streaming round (0 = Base upload)")
        ax.set_ylabel("Cumulative uplink payload (MB)")
        ax.grid(alpha=0.22)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    _save(fig, "fig4_cumulative_communication")


def _flops_mean(ds, route, units):
    vals = []
    for _, o in C.load_route(ds, route):
        f = (F.flops_raw(o, units)
             if route in ("direct_upload_no_base", "direct_upload_base")
             else F.flops_vae(o, units))
        vals.append(f)
    if not vals:
        return None
    keys = ["base_model", "cloud_init_fit", "online_vae_train",
            "online_encode", "alignment", "rep_update", "online_cloud"]
    return {k: float(np.mean([v[k] for v in vals])) / 1e12 for k in keys}


def fig_compute(units):
    routes = ["dm_multi", "exstream", "kip",
              "direct_upload_no_base", "direct_upload_base"]
    comps = ["base_model", "online_vae_train", "online_encode",
             "alignment", "rep_update", "online_cloud"]
    labels = ["Base model training", "Online VAE update",
              "Encoding (current/replay)", "Alignment (anchors + fit)",
              "Representative update", "Cloud training"]
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8C8C8C", "#8172B2",
              "#CCB974"]
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.2),
                             gridspec_kw={"height_ratios": [1.35, 1]})
    x = np.arange(len(routes))
    for j, ds in enumerate(C.DATASETS):
        data = {r: _flops_mean(ds, r, units) for r in routes}
        ax = axes[0, j]
        bottom = np.zeros(len(routes))
        for k, lab, col in zip(comps, labels, colors):
            vals = np.asarray([data[r][k] if data[r] else 0 for r in routes])
            ax.bar(x, vals, 0.62, bottom=bottom, color=col, label=lab,
                   edgecolor="white", linewidth=0.4)
            bottom += vals
        ax.set_xticks(x)
        ax.set_xticklabels([C.LABELS[r].replace("VAE + ", "")
                            for r in routes], rotation=25, ha="right")
        ax.set_ylabel("Cumulative compute (TFLOPs)")
        ax.set_title(ds.replace("cifar", "CIFAR-") + " — full")
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)

        ax = axes[1, j]
        online = ["online_vae_train", "online_encode", "alignment",
                  "rep_update", "online_cloud"]
        labels2 = ["Online VAE update", "Encoding", "Alignment",
                   "Representative update", "Cloud training"]
        colors2 = ["#55A868", "#C44E52", "#8C8C8C", "#8172B2", "#CCB974"]
        bottom = np.zeros(len(routes))
        for k, lab, col in zip(online, labels2, colors2):
            vals = np.asarray([data[r][k] if data[r] else 0 for r in routes])
            ax.bar(x, vals, 0.62, bottom=bottom, color=col, label=lab,
                   edgecolor="white", linewidth=0.4)
            bottom += vals
        ax.set_xticks(x)
        ax.set_xticklabels([C.LABELS[r].replace("VAE + ", "")
                            for r in routes], rotation=25, ha="right")
        ax.set_ylabel("Online compute (TFLOPs)")
        ax.set_title(ds.replace("cifar", "CIFAR-") + " — online only")
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
    h1, l1 = axes[0, 0].get_legend_handles_labels()
    fig.legend(h1, l1, loc="lower center", ncol=3,
               frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    _save(fig, "fig5_staged_compute")


def fig_budget():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for j, ds in enumerate(C.DATASETS):
        ax = axes[j]
        for label, route in [("245", "m245"), ("490", "m490"),
                             ("980", "m980")]:
            runs = C.load_route(ds, route)
            if not runs:
                continue
            xs = [C.run_metrics(o)["comm_total_bytes"] / 1e6 for _, o in runs]
            ys = [C.run_metrics(o)["online_avg"] for _, o in runs]
            xm, xs_ = C.mean_std(xs)
            ym, ys_ = C.mean_std(ys)
            ax.errorbar(xm, ym, xerr=xs_, yerr=ys_, fmt="o",
                        color="#0072B2", ms=4, capsize=2, lw=1)
            ax.annotate(f"M={label}", (xm, ym), textcoords="offset points",
                        xytext=(4, 5), fontsize=7)
        ref = C.load_route(ds, "direct_upload_base")
        if ref:
            xs = [C.run_metrics(o)["comm_total_bytes"] / 1e6 for _, o in ref]
            ys = [C.run_metrics(o)["online_avg"] for _, o in ref]
            xm, xs_ = C.mean_std(xs)
            ym, ys_ = C.mean_std(ys)
            ax.errorbar(xm, ym, xerr=xs_, yerr=ys_, fmt="*",
                        color="#4D4D4D", ms=9, capsize=2, lw=1,
                        label="Direct upload + Base (different route)")
            ax.legend(frameon=False, loc="best")
        ax.set_title(ds.replace("cifar", "CIFAR-"))
        ax.set_xlabel("Cumulative uplink (MB)")
        ax.set_ylabel("Online average accuracy (%)")
        ax.grid(alpha=0.22)
    fig.tight_layout()
    _save(fig, "fig6_budget_tradeoff")


def main():
    units = F.measure_units()
    fig_main()
    fig_ablation()
    fig_alignment()
    fig_comm()
    fig_compute(units)
    fig_budget()


if __name__ == "__main__":
    main()
