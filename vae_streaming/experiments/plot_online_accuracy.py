"""论文正文图：在线准确率（VAE 方法 vs 原图直传基线）

数据全部从结果 JSON 读取并逐项核对：
  - 协议: 监督 IID 流, Base 20%, 80 轮, VAE 每 2 轮更新, INT8 full_sync,
          batch=256, select_best_on_val=false
  - VAE 组: 云端 MLP, 每次拟合 10 epoch, M=490 代表集（保留历史）,
            每轮上传 490×1024 字节
  - 原图组: 云端小 ResNet, 每次拟合 10 epoch, 每轮上传该轮全部
            490 张新图（490×3072 字节）, Base 9800 张全量上传
  - 图 1: 2 数据集 × 3 方法 × 2 组 × 3 seed = 36 条轨迹

方法映射（与 FLOPs 图一致）:
  DM-Multi        -> dm_multi
  KIP             -> kip
  ExStream        -> exstream

输出:
  figures/fig_online_acc_490.pdf / .png
  results/paper_online_per_seed.csv
  results/paper_run_manifest.csv
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


RESULTS = Path("vae_streaming/results")
FIGURES = Path("vae_streaming/figures")
NUM_ROUNDS = 80
SEEDS = [42, 43, 44]
DATASETS = [("cifar10", "CIFAR-10"), ("cifar100", "CIFAR-100")]
# (method id, 图中显示名)
METHODS = [("dm_multi", "DM-Multi"),
           ("kip", "KIP"),
           ("exstream", "ExStream")]
NCLASS = {"cifar10": 10, "cifar100": 100}
VAE_TAG = {"cifar10": "hist490ep10_noinit", "cifar100": "hist490ep10_noinit"}
RAW_TAG = "raw_resnet_ep10_noinit"
VAE_BUDGET = 490
DIM = {"vae": 1024, "raw": 3072}
CLOUD_EPOCHS = 10
RAW_EPOCHS = 10
CLOUD_BATCH = 256

COLOR = {"vae": "#0072B2", "raw": "#D55E00"}
LS = {"vae": "-", "raw": "--"}
LABEL = {"vae": "VAE", "raw": "Raw upload"}


def setup_style():
    plt.rcParams.update({
        "font.family": "Liberation Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
    })


def _steps(n, batch):
    return int(np.ceil(n / batch))


def _load(path):
    return json.loads(Path(path).read_text())


def _has_base(d):
    """结果是否含 Base 初始拟合（init_fit=True 时 round=-1 为第 0 条）。"""
    return int(d["rounds"][0]["round"]) == -1


def _common_checks(d, ds, method, seed):
    s = d["summary"]
    assert s["scenario"] == "iid", (ds, method, seed, "scenario")
    assert s["dataset"] == ds
    assert int(s["seed"]) == seed
    assert int(s["num_rounds"]) == NUM_ROUNDS
    c = d["config"]
    assert abs(float(c["stream"]["initial_fraction"]) - 0.20) < 1e-9
    assert int(c["stream"]["num_rounds"]) == NUM_ROUNDS
    assert c["communication"]["mode"] == "full_sync"
    assert c["communication"]["quantization"] == "int8"
    assert c["cloud"]["head"] in ("mlp", "resnet")
    assert int(c["cloud"]["batch"]) == CLOUD_BATCH
    assert c["cloud"].get("select_best_on_val") is False
    rounds = d["rounds"]
    hb = _has_base(d)
    if hb:
        assert len(rounds) == NUM_ROUNDS + 1, (ds, method, seed)
        assert [int(r["round"]) for r in rounds] == \
            list(range(-1, NUM_ROUNDS))
    else:
        assert len(rounds) == NUM_ROUNDS, (ds, method, seed)
        assert [int(r["round"]) for r in rounds] == list(range(NUM_ROUNDS))
    assert all(r["acc"] is not None for r in rounds)
    return rounds


def _record(d, ds, method, method_label, rep, per_round, seed, tag, path):
    rounds = d["rounds"]
    hb = _has_base(d)
    accs = np.asarray([float(r["acc"]) for r in rounds])
    ents = d["communication"]["entries"]
    return {
        "dataset": ds, "method": method, "method_label": method_label,
        "representation": rep, "per_round_count": per_round, "seed": seed,
        "tag": tag, "has_base": hb,
        "base_acc": float(accs[0]) if hb else None,
        "final_acc": accs[-1],
        "online_avg_acc": float(accs[1:].mean() if hb else accs.mean()),
        "feature_payload_mb":
            sum(int(e["breakdown"]["features"]) for e in ents) / 1e6,
        "full_message_mb":
            sum(int(e["theoretical_bytes"]) for e in ents) / 1e6,
        "cloud_steps_base": int(rounds[0]["cloud"]["steps"]) if hb else None,
        "cloud_steps_round": int(rounds[1 if hb else 0]["cloud"]["steps"]),
        "accs": accs,
        "path": str(path),
        "stream_key": (d["stream"]["base_indices_sha1"],
                       tuple(d["stream"]["round_sizes"])),
        "stream_sha": d["stream"]["stream_indices_sha1"],
    }


def _validate_vae(d, ds, method, seed, tag):
    rounds = _common_checks(d, ds, method, seed)
    c, s = d["config"], d["summary"]
    assert s["method"] in (method, f"{method}_{tag}"), s["method"]
    assert c["cloud"]["head"] == "mlp"
    assert int(c["cloud"]["epochs_per_round"]) == CLOUD_EPOCHS
    assert int(s["n_reps"]) == VAE_BUDGET
    assert int(c["vae"]["update_every_rounds"]) == 2
    assert int(c["memory"]["representative_budget"]) == VAE_BUDGET
    want = _steps(VAE_BUDGET, CLOUD_BATCH) * CLOUD_EPOCHS
    assert {int(r["cloud"]["steps"]) for r in rounds} == {want}
    assert all(int(r["cloud"]["n_train"]) == VAE_BUDGET for r in rounds)
    for r in rounds:
        q = (r.get("memory") or {}).get("quotas")
        if q:
            assert sum(int(v) for v in q) == VAE_BUDGET
            assert len(q) == NCLASS[ds] and min(int(v) for v in q) >= 1
    ents = d["communication"]["entries"]
    assert len(ents) == NUM_ROUNDS + (1 if _has_base(d) else 0)
    assert {int(e["breakdown"]["features"]) for e in ents} == \
        {VAE_BUDGET * DIM["vae"]}
    return _record(d, ds, method, dict(METHODS)[method], "vae",
                   VAE_BUDGET, seed, tag, d["_path"])


def _validate_raw(d, ds, seed, tag):
    rounds = _common_checks(d, ds, "raw", seed)
    hb = _has_base(d)
    s, c = d["summary"], d["config"]
    assert c["cloud"]["head"] == "resnet", s.get("cloud_head")
    ep = int(c["cloud"]["epochs_per_round"])
    assert ep == RAW_EPOCHS, f"原图基线应为每轮 {RAW_EPOCHS} epoch"
    n_base = int(d["stream"]["n_base"])
    sizes = [int(v) for v in d["stream"]["round_sizes"]]
    assert s["upload_policy"] == "all_round_images"
    assert int(s["n_reps"]) == sizes[0]
    assert int(s["dim"]) == DIM["raw"]
    online = rounds[1:] if hb else rounds
    if hb:
        assert int(rounds[0]["cloud"]["n_train"]) == n_base
        assert int(rounds[0]["cloud"]["steps"]) == \
            _steps(n_base, CLOUD_BATCH) * ep
    assert [int(r["cloud"]["n_train"]) for r in online] == sizes
    want_steps = {_steps(n, CLOUD_BATCH) * ep for n in sizes}
    assert {int(r["cloud"]["steps"]) for r in online} == want_steps
    ents = d["communication"]["entries"]
    assert len(ents) == NUM_ROUNDS + (1 if hb else 0)
    feats = {int(e["breakdown"]["features"]) for e in ents}
    expect = {n * DIM["raw"] for n in sizes}
    if hb:
        expect |= {n_base * DIM["raw"]}
    assert feats == expect
    return _record(d, ds, "raw", "Raw upload", "raw",
                   sizes[0], seed, tag, d["_path"])


def _vae_path(ds, method, tag, seed):
    return RESULTS / ds / "iid" / f"{method}_{tag}_seed{seed}.json"


def _raw_path(ds, tag, seed):
    return RESULTS / ds / "raw" / "iid" / f"raw_upload_{tag}_seed{seed}.json"


def collect():
    traj, manifest = {}, []
    stream_ref = {}
    for ds, _ in DATASETS:
        for m, _ in METHODS:
            for seed in SEEDS:
                p = _vae_path(ds, m, VAE_TAG[ds], seed)
                d = _load(p)
                d["_path"] = p
                rec = _validate_vae(d, ds, m, seed, VAE_TAG[ds])
                traj[(ds, "vae", m, seed)] = rec
                manifest.append({
                    "dataset": ds, "method_id": m,
                    "method_label": rec["method_label"],
                    "representation": "vae",
                    "per_round_count": VAE_BUDGET, "seed": seed,
                    "tag": VAE_TAG[ds], "status": "reused",
                    "result_path": rec["path"]})
                _check_stream(stream_ref, ds, seed, rec)
        for seed in SEEDS:
            p = _raw_path(ds, RAW_TAG, seed)
            d = _load(p)
            d["_path"] = p
            rec = _validate_raw(d, ds, seed, RAW_TAG)
            for m, _ in METHODS:
                traj[(ds, "raw", m, seed)] = rec
            manifest.append({
                "dataset": ds, "method_id": "raw_upload",
                "method_label": rec["method_label"],
                "representation": "raw",
                "per_round_count": rec["per_round_count"],
                "seed": seed,
                "tag": RAW_TAG, "status": "new",
                "result_path": rec["path"]})
            _check_stream(stream_ref, ds, seed, rec)

    # 同一数据集各 seed 也共用同一份数据顺序（split_seed 固定 42）
    for ds, _ in DATASETS:
        keys = [stream_ref[(ds, s)] for s in SEEDS]
        assert all(k == keys[0] for k in keys), f"{ds} 各 seed 数据流不一致"

    # 用当前代码重建参考流：旧结果是 v1 指纹（仅哈希拼接索引），
    # 新结果是 v2 指纹（含轮边界）；两者都接受，但必须对应同一数据顺序。
    from vae_streaming.data.causal_stream import CausalStream
    for ds, _ in DATASETS:
        cfg = _load(traj[(ds, "vae", METHODS[0][0], SEEDS[0])]["path"])[
            "config"]
        s = cfg["stream"]
        ref = CausalStream(
            dataset=cfg["dataset"], initial_fraction=s["initial_fraction"],
            num_rounds=s["num_rounds"], seed=s["shuffle_seed"],
            class_balanced_initial=s.get("class_balanced_initial", True),
            scenario=s.get("scenario", "iid"), val_ratio=cfg["val_ratio"],
            split_seed=cfg["split_seed"], class_quota=s.get("class_quota"))
        ref_key = (ref.base_indices_sha1(),
                   tuple(len(r) for r in ref.round_indices))
        ref_sha = {ref.stream_indices_sha1(), ref.stream_indices_sha1_legacy()}
        for k, r in traj.items():
            if k[0] != ds:
                continue
            assert r["stream_key"] == ref_key, (
                f"{k} Base 划分或轮边界与参考流不一致")
            assert r["stream_sha"] in ref_sha, (
                f"{k} 数据流索引与参考流不一致: {r['stream_sha']}")
    return traj, manifest


def _check_stream(stream_ref, ds, seed, rec):
    key = (ds, seed)
    if key in stream_ref:
        assert stream_ref[key] == rec["stream_key"], (
            f"{ds}/seed{seed} Base 划分或数据流不一致")
    else:
        stream_ref[key] = rec["stream_key"]


def write_per_seed(traj, path):
    cols = ["dataset", "method_id", "method_label", "representation",
            "per_round_count", "seed", "base_acc", "final_acc",
            "online_avg_acc", "feature_payload_mb", "full_message_mb",
            "cloud_steps_base", "cloud_steps_round",
            "tag", "result_path"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for key in sorted(traj, key=lambda k: (k[0], k[2], k[1], k[3])):
            r = traj[key]
            w.writerow([r["dataset"], r["method"], r["method_label"],
                        r["representation"], r["per_round_count"], r["seed"],
                        "—" if r["base_acc"] is None
                        else f'{r["base_acc"]:.2f}',
                        f'{r["final_acc"]:.2f}',
                        f'{r["online_avg_acc"]:.3f}',
                        f'{r["feature_payload_mb"]:.3f}',
                        f'{r["full_message_mb"]:.3f}',
                        "—" if r["cloud_steps_base"] is None
                        else r["cloud_steps_base"],
                        r["cloud_steps_round"],
                        r["tag"], r["path"]])


def write_manifest(manifest, path):
    cols = list(manifest[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in manifest:
            w.writerow(r)


def fig_curves(traj, out_pdf):
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 5.2), sharey="row")
    bases = {r["has_base"] for r in traj.values()}
    assert len(bases) == 1, f"结果混用了含 Base / 不含 Base 的轨迹: {bases}"
    has_base = bases.pop()
    x = np.arange(NUM_ROUNDS + (1 if has_base else 0)) + \
        (0 if has_base else 1)
    for row, (ds, dsl) in enumerate(DATASETS):
        lo, hi = 1e9, -1e9
        for col, (m, ml) in enumerate(METHODS):
            ax = axes[row, col]
            for rep in ("vae", "raw"):
                ys = np.stack([traj[(ds, rep, m, s)]["accs"] for s in SEEDS])
                mu, sd = ys.mean(0), ys.std(0, ddof=1)
                ax.plot(x, mu, color=COLOR[rep], ls=LS[rep], lw=1.15,
                        label=LABEL[rep])
                ax.fill_between(x, mu - sd, mu + sd, color=COLOR[rep],
                                alpha=0.16, linewidth=0)
                lo, hi = min(lo, float((mu - sd).min())), \
                    max(hi, float((mu + sd).max()))
            ax.grid(color="0.88", linewidth=0.5)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.set_xlim(x[0], NUM_ROUNDS)
            ax.set_xticks([0, 20, 40, 60, 80] if has_base
                          else [1, 20, 40, 60, 80])
            if row == 0:
                ax.set_title(ml, pad=4)
            if col == 0:
                ax.set_ylabel("Test accuracy (%)")
                ax.text(0.03, 0.96, dsl, transform=ax.transAxes,
                        ha="left", va="top", fontsize=9, fontweight="bold")
        pad = 1.5
        axes[row, 0].set_ylim(lo - pad, hi + pad)
    for ax in axes[1]:
        ax.set_xlabel("Completed streaming rounds")

    handles = [Line2D([], [], color=COLOR["vae"], ls="-", lw=1.2,
                      label=LABEL["vae"]),
               Line2D([], [], color=COLOR["raw"], ls="--", lw=1.2,
                      label=LABEL["raw"])]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.55, 0.995))
    fig.tight_layout(rect=(0.02, 0, 1, 0.935), w_pad=1.2, h_pad=1.3)
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_pdf.with_suffix(".png"), dpi=600)
    plt.close(fig)
    print(f"写出 {out_pdf} / .png")


def main():
    setup_style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    traj, manifest = collect()

    for group in ("vae", "raw"):
        vals = {round(r["feature_payload_mb"], 3)
                for k, r in traj.items() if k[1] == group}
        print(f"{group}: payload MB = {sorted(vals)}")
    for ds, _ in DATASETS:
        mk = METHODS[0][0]
        vf = traj[(ds, "vae", mk, 42)]["full_message_mb"]
        rf = traj[(ds, "raw", mk, 42)]["full_message_mb"]
        print(f"{ds} 累计完整消息 MB: VAE {vf:.3f}, Raw {rf:.3f}, "
              f"相对差 {(rf / vf - 1) * 100:+.3f}%")
    print(f"每轮云端步数: VAE {traj[('cifar10', 'vae', METHODS[0][0], 42)]['cloud_steps_round']}, "
          f"Raw {traj[('cifar10', 'raw', METHODS[0][0], 42)]['cloud_steps_round']}")

    write_per_seed(traj, RESULTS / "paper_online_per_seed.csv")
    write_manifest(manifest, RESULTS / "paper_run_manifest.csv")

    for ds, _ in DATASETS:
        for m, ml in METHODS:
            v = np.mean([traj[(ds, "vae", m, s)]["online_avg_acc"]
                         for s in SEEDS])
            r = np.mean([traj[(ds, "raw", m, s)]["online_avg_acc"]
                         for s in SEEDS])
            print(f"{ds:8s} {ml:17s} VAE {v:6.2f}  Raw {r:6.2f}  "
                  f"Δ {v - r:+6.2f}")

    fig_curves(traj, FIGURES / "fig_online_acc_490.pdf")


if __name__ == "__main__":
    main()
