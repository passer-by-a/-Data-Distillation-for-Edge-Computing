"""云端分类器训练曲线：准确率 / train loss / test loss。

3 张图，每张 2×2 布局：行 = 数据集，列 = 左 VAE 方法 / 右 原图直传基线。
横轴为轮次（有 Base 拟合时 0 = Initial Base，1..80 = 各轮结束；
无 Base 拟合时从第 1 轮开始），每轮一个点。
用法:
  python -m vae_streaming.experiments.plot_cloud_curves --seed 42
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

METRICS = [
    ("acc", "Test accuracy (%)", "accuracy"),
    ("train_loss", "Train loss (CE)", "train_loss"),
    ("test_loss", "Test loss (CE)", "test_loss"),
]
REPS = [("vae", "VAE latent"), ("raw", "Raw upload")]
DATASETS = ["cifar10", "cifar100"]
VAE_TAG = {"cifar10": "hist490ep10_noinit", "cifar100": "hist490ep10_noinit"}
RAW_TAG = "raw_resnet_ep10_noinit"
# 图中显示名与固定配色
METHODS = ["dm_multi", "kip", "exstream"]
DISPLAY = {"dm": "DM", "dm_multi": "DM-Multi", "exstream": "ExStream",
           "kip": "KIP", "gcr": "GCR", "online_reservoir": "Reservoir"}
COLORS = {"dm": "#0072B2", "dm_multi": "#0072B2",
          "exstream": "#009E73", "kip": "#D55E00",
          "gcr": "#D55E00", "online_reservoir": "#CC79A7"}
# 原图基线用中性深灰，保证与三方法的色相区分
RAW_COLOR = "#4D4D4D"


def _repr_of(obj):
    """结果 JSON 实际使用的表示（summary / config 字段）。"""
    s = obj.get("summary") or {}
    return str(s.get("representation")
               or (obj.get("config") or {}).get("representation") or "vae")


def _result_path(dataset, method, tag, seed, rep):
    if rep == "raw":
        cand = RESULTS / dataset / "raw" / "iid" / \
            f"raw_upload_{tag}_seed{seed}.json"
        table = [cand]
    else:
        table = [RESULTS / dataset / "iid" / f"{method}_{tag}_seed{seed}.json"]
    for cand in table:
        if not cand.exists():
            continue
        try:
            with open(cand) as f:
                obj = json.load(f)
        except (OSError, ValueError):
            continue
        if _repr_of(obj) == rep:
            return cand, obj
    return None, None


def _curve_from(obj):
    """把结果 JSON 转成逐轮曲线（x=0 为 Initial Base，x=t 为第 t 轮结束）。

    无 Base 拟合时首条记录 round=0，x 从 1 开始，图中不出现 x=0。
    每轮取该轮的云端评估：acc / test_loss 为轮末值，
    train_loss 为该轮训练样本的加权平均。
    """
    recs = sorted(obj["rounds"], key=lambda r: int(r["round"]))
    return {
        "x": [int(r["round"]) + 1 for r in recs],
        "xlabel": "streaming round",
        **{k: [r.get(k) for r in recs] for k, _, _ in METRICS},
    }


def load_curves(dataset, methods, vae_tag, seed, raw_tag):
    """返回 {(rep, method): curve}；原图基线用 ("raw", "_raw") 单条曲线。"""
    out = {}
    for m in methods:
        p, obj = _result_path(dataset, m, vae_tag, seed, "vae")
        if p is None:
            print(f"  [skip] {dataset}/vae/{m}: 无结果文件")
            continue
        out[("vae", m)] = _curve_from(obj)
    p, obj = _result_path(dataset, None, raw_tag, seed, "raw")
    if p is None:
        print(f"  [skip] {dataset}/raw: 无结果文件")
    else:
        out[("raw", "_raw")] = _curve_from(obj)
    return out


def _iter_series(data, methods):
    for m in methods:
        c = data.get(("vae", m))
        if c:
            yield c, COLORS.get(m), "-", DISPLAY.get(m, m), 1.6
    c = data.get(("raw", "_raw"))
    if c:
        # 论文风格：原图基线也用实线，仅靠颜色区分
        yield c, RAW_COLOR, "-", "Raw upload", 1.4


def plot_metric(metric, ylabel, fname, data, methods, out_dir, seed):
    # 只画该指标有数据的表示列（旧 VAE 结果没记逐 epoch 的 loss）
    cols = []
    for rep, rep_name in REPS:
        has = False
        for ds in DATASETS:
            for c, color, ls, label, lw in _iter_series(data.get(ds, {}),
                                                         methods):
                if (rep == "vae") != (label != "Raw upload"):
                    continue
                if any(v is not None for v in c[metric]):
                    has = True
                    break
            if has:
                break
        if has:
            cols.append((rep, rep_name))
    if not cols:
        print(f"  [skip] {fname}: 无任何曲线")
        return
    fig, axes = plt.subplots(2, len(cols), figsize=(6.5 * len(cols), 8.8),
                             sharex=True, squeeze=False)
    has_base = any(c["x"] and c["x"][0] == 0
                   for ds in DATASETS
                   for c in data.get(ds, {}).values())
    handles = {}
    for i, ds in enumerate(DATASETS):
        for j, (rep, rep_name) in enumerate(cols):
            ax = axes[i][j]
            for c, color, ls, label, lw in _iter_series(data.get(ds, {}),
                                                        methods):
                if rep == "vae" and label == "Raw upload":
                    continue
                if rep == "raw" and label != "Raw upload":
                    continue
                y = c[metric]
                if all(v is None for v in y):
                    continue
                ln, = ax.plot(c["x"], y, label=label,
                              color=color, linestyle=ls, linewidth=lw)
                handles.setdefault(label, ln)
            ax.set_title(f"{ds.upper()} · {rep_name}")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
            if i == 1:
                ax.set_xlabel(
                    "streaming round (0 = initial base fit)" if has_base
                    else "streaming round")
    fig.legend(handles.values(), handles.keys(), loc="lower center",
               ncol=len(handles), frameon=False, fontsize=10)
    fig.suptitle(f"{ylabel} (seed {seed})")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    out = out_dir / f"{fname}_seed{seed}.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"  写出 {out}")


def plot_metric_combined(metric, ylabel, fname, data, methods, out_dir,
                         seed):
    """每个数据集单独一张方形图：颜色 = 方法，虚线 = 原图直传基线"""
    plt.rcParams["font.family"] = ["DejaVu Sans", "Noto Sans CJK JP"]
    for ds in data:
        fig, ax = plt.subplots(figsize=(5.6, 5.6))
        for c, color, ls, label, lw in _iter_series(data[ds], methods):
            y = c[metric]
            if all(v is None for v in y):
                continue
            ax.plot(c["x"], y, ls, color=color,
                    linewidth=lw, label=label)
        ax.set_ylabel("Accuracy（%）" if metric == "acc" else "Loss")
        ax.set_xlabel("round")
        ax.grid(alpha=0.3)
        ax.set_xlim(0, 80)
        ax.xaxis.set_major_locator(MultipleLocator(20))
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.16 * (hi - lo))
        ax.legend(loc="upper right", ncol=2, fontsize=6.8,
                  frameon=True, framealpha=0.9, borderpad=0.35,
                  handlelength=2.0, columnspacing=0.9)
        fig.tight_layout()
        out = out_dir / f"{fname}_{ds}_3m_combined_seed{seed}.png"
        fig.savefig(out, dpi=200)
        plt.close(fig)
        print(f"  写出 {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None,
                    help="VAE 结果 tag；默认 hist490ep10")
    ap.add_argument("--raw-tag", default=RAW_TAG)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--methods", default=None)
    ap.add_argument("--datasets", default="cifar10,cifar100")
    ap.add_argument("--combined", action="store_true",
                    help="VAE 与原图基线同图（颜色=方法，虚线=原图）")
    ap.add_argument("--out", default=str(ROOT / "figures" / "cloud_curves"))
    ap.add_argument("--metrics", default=None,
                    help="逗号分隔的指标子集：acc,train_loss,test_loss")
    args = ap.parse_args()

    if args.methods:
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    else:
        methods = list(METHODS)
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = {ds: load_curves(ds, methods, args.tag or VAE_TAG.get(ds),
                            args.seed, args.raw_tag)
            for ds in datasets}
    plot_fn = plot_metric_combined if args.combined else plot_metric
    wanted = None
    if args.metrics:
        wanted = {m.strip() for m in args.metrics.split(",") if m.strip()}
    for metric, ylabel, fname in METRICS:
        if wanted is not None and metric not in wanted:
            continue
        plot_fn(metric, ylabel, fname, data, methods, out_dir, args.seed)


if __name__ == "__main__":
    main()
