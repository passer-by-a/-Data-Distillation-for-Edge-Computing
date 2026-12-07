"""计算量与上行通信量统计

图 1: VAE 方法的累计计算量分解（堆叠柱）
      - 左右两个面板: CIFAR-10 / CIFAR-100
      - 四段: Base 初始化 / 在线表示维护 / 在线代表更新 / 云端训练
图 2: VAE 与原图直传基线的累计上行特征载荷（含 Base 时 0 = Base 已上传）

FLOPs 口径: 1 次乘加 = 2 FLOPs；只统计训练与表示构建，
验证/测试前向不计入。模型算子用 torch.utils.flop_counter 在 CPU 上实测，
再乘以结果 JSON 中的实际执行次数。原图直传基线不做代表选择与蒸馏，
其边缘成本只有 Base 像素标准化。
"""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from vae_streaming.models.edge_vae import EdgeVAE
from vae_streaming.cloud.heads import build_cloud
from random_feature import RandomMLP

RESULTS = Path("vae_streaming/results")
FIGURES = Path("vae_streaming/figures")
DATASETS = ["cifar10", "cifar100"]
METHODS = ["dm_multi", "kip", "exstream"]
METHOD_LABELS = {"dm_multi": "DM-Multi", "exstream": "ExStream",
                 "kip": "KIP", "raw_upload": "Raw upload"}
VAE_TAG = {"cifar10": "hist490ep10_noinit", "cifar100": "hist490ep10_noinit"}
RAW_TAG = "raw_resnet_ep10_noinit"
DIM = {"vae": 1024, "raw": 3072}
NCLASS = {"cifar10": 10, "cifar100": 100}
NUM_ROUNDS = 80

COMPONENTS = ["base", "online_repr", "rep_update", "cloud_train"]
COMP_LABELS = {
    "base": "Base init",
    "online_repr": "Online repr. maintenance",
    "rep_update": "Representative update",
    "cloud_train": "Cloud training",
}
COMP_COLORS = {
    "base": "#4C72B0",
    "online_repr": "#55A868",
    "rep_update": "#C44E52",
    "cloud_train": "#8172B2",
}


# ----------------------------------------------------------------------
def _count(fn):
    try:
        ctx = FlopCounterMode(display=False)
    except TypeError:
        ctx = FlopCounterMode()
    with ctx as fc:
        fn()
    return float(fc.get_total_flops())


def measure_units():
    """单个算子单元的 FLOPs（每张图 / 每个特征）"""
    torch.manual_seed(0)
    vae = EdgeVAE(latent_dim=16, num_classes=10, base_channels=64)
    vae.train()
    x = torch.randn(4, 3, 32, 32)

    def vae_fb():
        out = vae(x)
        loss = out[0].mean() + out[2].mean() + out[3].mean()
        vae.zero_grad()
        loss.backward()

    units = {
        "vae_fwd": _count(lambda: vae(x)) / 4.0,
        "vae_fb": _count(vae_fb) / 4.0,
        "enc_fwd": _count(lambda: vae.encode_mu(x)) / 4.0,
    }
    vae.zero_grad()
    for c in (10, 100):
        net = build_cloud("mlp", 1024, c)
        xb = torch.randn(8, 1024)

        def cloud_fb():
            net.zero_grad()
            net(xb).sum().backward()
        units[f"cloud_fb_{c}"] = _count(cloud_fb) / 8.0
        net = build_cloud("resnet", 3072, c)
        xb = torch.randn(8, 3, 32, 32)

        def cloud_fb_raw():
            net.zero_grad()
            net(xb).sum().backward()
        units[f"cloud_fb_raw_{c}"] = _count(cloud_fb_raw) / 8.0
    dm = RandomMLP(input_dim=1024, hidden_dim=2048, output_dim=1024, seed=0)
    xd = torch.randn(8, 1024)
    units["dm_fwd"] = _count(lambda: dm(xd)) / 8.0
    xd2 = xd.clone().requires_grad_(True)

    def dm_fb():
        dm.zero_grad()
        dm(xd2).sum().backward()
    units["dm_fb"] = _count(dm_fb) / 8.0
    return units


# ----------------------------------------------------------------------
def _representation(d):
    """表示字段在 summary/config 下，顶层没有该键。"""
    return ((d.get("summary") or {}).get("representation")
            or (d.get("config") or {}).get("representation") or "vae")


def load_vae_run(dataset, method, tag, seed):
    p = RESULTS / dataset / "iid" / f"{method}_{tag}_seed{seed}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    return d if _representation(d) == "vae" else None


def load_raw_run(dataset, tag, seed):
    p = RESULTS / dataset / "raw" / "iid" / \
        f"raw_upload_{tag}_seed{seed}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    return d if _representation(d) == "raw" else None


def budget_vae(d, u, method):
    """返回四段累计 FLOPs（单位: TFLOPs）"""
    ds = d["stream"]["dataset"]
    c = NCLASS[ds]
    dim = DIM["vae"]
    rounds = [r for r in d["rounds"] if r["round"] >= 0]
    n_base = int(d["stream"]["n_base"])
    n_stream = int(sum(d["stream"]["round_sizes"]))
    n_upd = sum(1 for r in rounds if r.get("vae_updated"))
    # 锚点只在更新轮编码；round 0 无对齐信息，需对所有轮取最大值
    n_anchor = max(int((r.get("alignment") or {}).get("n_anchors") or 0)
                   for r in rounds)
    budget = int(d["config"]["memory"]["representative_budget"])
    ep_round = int(d["config"]["cloud"]["epochs_per_round"])
    init_fit = bool(d["config"]["cloud"].get("init_fit", True))
    # Base 阶段不预训练云端时没有初始拟合
    cloud_init = ep_round * budget if init_fit else 0
    cloud_round = ep_round * budget    # 每轮 ep × budget 代表
    cloud_per_sample = u[f"cloud_fb_{c}"]

    out = {}
    # 在线 VAE: 每 2 轮一次，每次 150 步 × 128 batch
    n_train_imgs = n_upd * 150 * 128
    train_base = 30 * n_base * u["vae_fb"]
    train_online = n_train_imgs * u["vae_fb"]
    # 初始编码量：仅 Base 初始化时编码全部 Base；空初始化时 Base 不编码，
    # 首轮流式数据已在 online 的 n_stream 中计入，不能再重复记一次
    init_n = n_base if init_fit else 0
    base = (train_base + init_n * u["enc_fwd"]
            + cloud_init * cloud_per_sample)
    online = (train_online
              + (n_stream + 2 * n_anchor * n_upd) * u["enc_fwd"])
    extra_re = {"dm_multi": 1000, "exstream": 0, "kip": 0}
    online += len(rounds) * extra_re[method] * u["enc_fwd"]
    # 编码器成本单列，便于画"不计编码器"的纯方法口径
    enc_base = init_n * u["enc_fwd"]
    enc_online = (n_stream + 2 * n_anchor * n_upd
                  + len(rounds) * extra_re[method]) * u["enc_fwd"]

    if method == "dm_multi":
        rep_cost = len(rounds) * (
            (1000 + n_stream / len(rounds)) * u["dm_fwd"]
            + 20 * budget * u["dm_fb"])
    elif method == "exstream":
        # 类缓冲满后，每个新样本一次类内 q×q 距离矩阵（cdist）
        q = float(budget) / c
        per_round = (n_stream / len(rounds)) * q * q * dim * 2.0
        rep_cost = len(rounds) * per_round
    elif method == "gcr":
        # 每轮在 4×budget 候选池上拟合 ridge 代理头并计算梯度内积矩阵:
        # H Hᵀ (n²D) + 闭式解 (D²n + D³) + R Rᵀ (n²C) + facility location
        n_pool = 4.0 * float(budget)
        per_round = 2.0 * (
            dim * n_pool * n_pool              # H Hᵀ
            + dim * dim * n_pool               # HᵀH + solve
            + n_pool * n_pool * c              # R Rᵀ
            + 16.0 * float(budget) ** 3 / (c * c))  # 逐类贪心覆盖
        rep_cost = len(rounds) * per_round
    elif method == "kip":
        # 每轮 KIP 优化: support/target 规模与步数直接取自结果 JSON。
        # 前向: 2·n_s²·D (K_ss) + n_s³/3 (闭式解) + 2·n_t·n_s·D (K_ts)
        #       + 2·n_t·n_s·C (K@alpha)
        # 反向约 2× 前向，另加首尾两次 no_grad 前向，故整轮约 (3T+2)×前向
        rep_cost = 0.0
        for r in rounds:
            di = r.get("distill") or {}
            n_s = float(di["n_support"])
            n_t = float(di["n_target"])
            steps = float(di["steps"])
            fwd = (2.0 * n_s * n_s * dim + 2.0 * n_t * n_s * dim
                   + n_s ** 3 / 3.0 + 2.0 * n_t * n_s * c)
            rep_cost += (3.0 * steps + 2.0) * fwd
    else:
        rep_cost = 0.0
    out["base"] = base / 1e12
    out["online_repr"] = online / 1e12
    out["rep_update"] = rep_cost / 1e12
    out["cloud_train"] = len(rounds) * cloud_round * cloud_per_sample / 1e12
    out["cloud_init"] = cloud_init * cloud_per_sample / 1e12
    # VAE 训练量单独列出，便于画"不计 VAE 训练"的口径
    out["train_base"] = train_base / 1e12
    out["train_online"] = train_online / 1e12
    # 编码器成本单独列出，便于画"不计编码器"的口径
    out["enc_base"] = enc_base / 1e12
    out["enc_online"] = enc_online / 1e12
    out["_meta"] = {"n_updates": n_upd, "n_base": n_base,
                    "n_stream": n_stream, "init_fit": init_fit}
    return out


def budget_raw(d, u):
    ds = d["stream"]["dataset"]
    c = NCLASS[ds]
    dim = DIM["raw"]
    n_base = int(d["stream"]["n_base"])
    n_stream = int(sum(d["stream"]["round_sizes"]))
    ep = int((d.get("config") or {}).get("cloud", {})
             .get("epochs_per_round", 10))
    init_fit = bool((d.get("config") or {}).get("cloud", {})
                    .get("init_fit", True))
    cloud_init = ep * n_base if init_fit else 0
    cloud_round = ep * n_stream        # 80 轮合计
    per_sample = u[f"cloud_fb_raw_{c}"]
    std = 2.0 * dim                     # 逐通道标准化 + 展平
    # 初始标准化量：仅 Base 初始化时处理全部 Base；空初始化时首轮已在
    # online 的 n_stream 中计入，Base 不参与
    init_n = n_base if init_fit else 0
    base = init_n * std + cloud_init * per_sample
    online = n_stream * std
    return {
        "base": base / 1e12,
        "online_repr": online / 1e12,
        "rep_update": 0.0,
        "cloud_train": cloud_round * per_sample / 1e12,
        "cloud_init": cloud_init * per_sample / 1e12,
        "train_base": 0.0, "train_online": 0.0,
        "enc_base": 0.0, "enc_online": 0.0,
        "_meta": {"n_updates": 0, "n_base": n_base, "n_stream": n_stream,
                  "init_fit": init_fit},
    }


# ----------------------------------------------------------------------
def plot_compute(data, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.6))
    width = 0.60
    for j, ds in enumerate(DATASETS):
        ax = axes[j]
        x = np.arange(len(METHODS))
        tops = []
        for i, m in enumerate(METHODS):
            b = data[ds][m]
            bottom = 0.0
            for k in COMPONENTS:
                ax.bar(x[i], b[k], width, bottom=bottom,
                       color=COMP_COLORS[k], edgecolor="white",
                       linewidth=0.4)
                bottom += b[k]
            tops.append(bottom)
            ax.text(x[i], bottom * 1.01, f"{bottom:.0f}",
                    ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS[m] for m in METHODS])
        ax.set_title(ds.upper())
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.set_ylim(0, max(tops) * 1.18)
    axes[0].set_ylabel("VAE latent — cumulative compute (TFLOPs)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COMP_COLORS[k])
               for k in COMPONENTS]
    labels = [COMP_LABELS[k] for k in COMPONENTS]
    fig.legend(handles, labels, loc="lower center", ncol=4,
               frameon=False, fontsize=7.6)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out = out_dir / "compute_stack.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"写出 {out}")


def plot_compute_cloud(data, raw, out_dir):
    """只统计云端侧计算：初始拟合 + 80 轮在线训练"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    segs = [("cloud_init", "Cloud init fit", "#9DB8DA"),
            ("cloud_train", "Online cloud training (80 rounds)", "#8172B2")]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), sharey=True)
    width = 0.6
    for j, ds in enumerate(DATASETS):
        ax = axes[j]
        groups = METHODS + ["raw_upload"]
        x = np.arange(len(groups))
        for i, m in enumerate(groups):
            b = data[ds][m] if m in data[ds] else raw[ds]
            bottom = 0.0
            for key, _, color in segs:
                ax.bar(x[i], b[key], width, bottom=bottom,
                       color=color, edgecolor="white", linewidth=0.4,
                       hatch="//" if m == "raw_upload" else None)
                bottom += b[key]
            ax.text(x[i], bottom * 1.02, f"{bottom:.2f}", ha="center",
                    va="bottom", fontsize=6.5)
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS[m] for m in groups],
                           rotation=20, ha="right")
        ax.set_title(ds.upper())
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Cloud-side cumulative compute (TFLOPs)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in segs]
    labels = [lab for _, lab, _ in segs]
    fig.legend(handles, labels, loc="lower center", ncol=2,
               frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    out = out_dir / "compute_cloud_side.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"写出 {out}")


def _cum_payload(d):
    cum, total = [], 0.0
    for e in d["communication"]["entries"]:
        total += e["breakdown"]["features"] / 1e6
        cum.append(total)
    assert len(cum) in (NUM_ROUNDS, NUM_ROUNDS + 1), len(cum)
    return cum


def plot_comm(vae_run, raw_run, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    series = [("VAE latent", _cum_payload(vae_run), "#4C72B0", "o"),
              ("Raw upload", _cum_payload(raw_run), "#C44E52", "s")]
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    for name, ys, color, mk in series:
        xs = np.arange(len(ys)) + (0 if len(ys) == NUM_ROUNDS + 1 else 1)
        ax.plot(xs, ys, "-", color=color,
                linewidth=2.0, marker=mk, markevery=20, markersize=5,
                label=f"{name}")
        ax.annotate(f"{ys[-1]:.1f} MB", (xs[-1], ys[-1]),
                    textcoords="offset points", xytext=(-10, -14),
                    ha="right", va="top", fontsize=8.5, color=color,
                    bbox=dict(facecolor="white", edgecolor="none",
                              alpha=0.85, pad=1.2))
    has_base = len(series[0][1]) == NUM_ROUNDS + 1
    ax.set_xlabel("Completed streaming rounds"
                  + (" (0 = base uploaded)" if has_base else ""))
    ax.set_ylabel("Cumulative uplink feature payload (MB)")
    ax.set_xlim(0 if has_base else 1, NUM_ROUNDS)
    ax.set_ylim(0, None)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_title("VAE vs raw upload: feature payload only (INT8)", fontsize=9)
    fig.tight_layout()
    out = out_dir / "comm_cumulative.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"写出 {out}")


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None,
                    help="VAE 结果 tag；默认 hist490ep10")
    ap.add_argument("--raw-tag", default=RAW_TAG)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(FIGURES))
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    u = measure_units()
    print("单元 FLOPs:")
    for k, v in u.items():
        print(f"  {k}: {v/1e9:.3f} GFLOPs")

    data, raw = {}, {}
    rows = []
    for ds in DATASETS:
        data[ds] = {}
        tag = args.tag or VAE_TAG[ds]
        for m in METHODS:
            d = load_vae_run(ds, m, tag, args.seed)
            if d is None:
                raise SystemExit(f"缺少 {ds}/vae/{m}")
            b = budget_vae(d, u, m)
            data[ds][m] = b
            rows.append({"dataset": ds, "representation": "vae",
                         "method": m,
                         **{k: round(b[k], 4) for k in COMPONENTS},
                         "cloud_init": round(b["cloud_init"], 4),
                         "train_base": round(b["train_base"], 4),
                         "train_online": round(b["train_online"], 4),
                         "enc_base": round(b["enc_base"], 4),
                         "enc_online": round(b["enc_online"], 4),
                         "init_fit": b["_meta"]["init_fit"],
                         "cloud_side": round(b["cloud_init"]
                                             + b["cloud_train"], 4),
                         "total": round(sum(b[k] for k in COMPONENTS), 4)})
        d = load_raw_run(ds, args.raw_tag, args.seed)
        if d is None:
            raise SystemExit(f"缺少 {ds}/raw")
        b = budget_raw(d, u)
        raw[ds] = b
        rows.append({"dataset": ds, "representation": "raw",
                     "method": "raw_upload",
                     **{k: round(b[k], 4) for k in COMPONENTS},
                     "cloud_init": round(b["cloud_init"], 4),
                     "train_base": 0.0, "train_online": 0.0,
                     "enc_base": 0.0, "enc_online": 0.0,
                     "init_fit": b["_meta"]["init_fit"],
                     "cloud_side": round(b["cloud_init"]
                                         + b["cloud_train"], 4),
                     "total": round(sum(b[k] for k in COMPONENTS), 4)})
    (out_dir / "compute_budget.json").write_text(
        json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")

    plot_compute(data, out_dir)
    plot_compute_cloud(data, raw, out_dir)
    plot_comm(load_vae_run("cifar10", "dm_multi",
                           args.tag or VAE_TAG["cifar10"], args.seed),
              load_raw_run("cifar10", args.raw_tag, args.seed), out_dir)
    for r in rows:
        print(f"{r['dataset']:8s} {r['representation']:4s} "
              f"{r['method']:17s} total {r['total']:8.3f} "
              f"(base {r['base']:.3f}, repr {r['online_repr']:.3f}, "
              f"update {r['rep_update']:.3f}, cloud {r['cloud_train']:.3f})")


if __name__ == "__main__":
    main()
