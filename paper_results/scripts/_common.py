"""论文结果导出的共享配置：结果路径、运行标签与逐 run 指标。"""
import json
import os
from statistics import mean

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
RESULTS = os.path.join(ROOT, "vae_streaming", "results")
OUT = os.path.join(ROOT, "paper_results")
DATASETS = ("cifar10", "cifar100")
SEEDS = (42, 43, 44)
NUM_ROUNDS = 80

# 论文主线使用的 tag。ExStream 修复了空初始化 r0 重复计数，使用 exfix 批次；
# 旧 hist490ep10_noinit 的 ExStream 结果保留但不进入论文主表。
TAGS = {
    "dm_multi": "hist490ep10_noinit",
    "kip": "hist490ep10_noinit",
    "exstream": "hist490ep10_noinit_exfix",
    "direct_upload_no_base": "direct_upload_no_base",
    "direct_upload_base": "direct_upload_base",
    # 消融
    "full": "hist490ep10_noinit",
    "frozen_encoder": "ablate_frozen",
    "no_alignment": "ablate_noalign",
    "current_only": "ablate_current",
    # 预算
    "m245": "budget245",
    "m490": "hist490ep10_noinit",
    "m980": "budget980",
}

LABELS = {
    "dm_multi": "VAE + DM-Multi",
    "exstream": "VAE + ExStream",
    "kip": "VAE + KIP",
    "direct_upload_no_base": "Direct upload (no Base)",
    "direct_upload_base": "Direct upload + Base",
    "full": "full",
    "frozen_encoder": "frozen_encoder",
    "no_alignment": "no_alignment",
    "current_only": "current_only",
}


def vae_path(ds, method, tag, seed):
    return os.path.join(RESULTS, ds, "iid",
                        f"{method}_{tag}_seed{seed}.json")


def raw_path(ds, tag, seed):
    return os.path.join(RESULTS, ds, "raw", "iid",
                        f"raw_upload_{tag}_seed{seed}.json")


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_run(ds, route, seed):
    tag = TAGS[route]
    if route in ("direct_upload_no_base", "direct_upload_base"):
        return load_json(raw_path(ds, tag, seed))
    method = "dm_multi" if route in (
        "full", "frozen_encoder", "no_alignment", "current_only",
        "m245", "m490", "m980") else route
    return load_json(vae_path(ds, method, tag, seed))


def load_route(ds, route, seeds=SEEDS):
    out = []
    for s in seeds:
        o = load_run(ds, route, s)
        if o is not None:
            out.append((s, o))
    return out


def is_complete(o):
    s = o.get("summary") or {}
    rs = [r for r in o.get("rounds", []) if int(r.get("round", -1)) >= 0]
    done = int(s.get("completed_rounds", len(rs)))
    return (not s.get("partial", False)
            and done == NUM_ROUNDS and len(rs) == NUM_ROUNDS)


def _round_bytes(r):
    if "sync" in r and isinstance(r["sync"], dict):
        return int(r["sync"]["bytes"]["theoretical_bytes"])
    return int(r.get("sync_bytes", 0))


def run_metrics(o):
    """逐 seed 指标；timing 为各 run 自身实测（并发运行会受资源竞争影响）。"""
    s = o["summary"]
    rs = [r for r in o["rounds"] if int(r.get("round", -1)) >= 0]
    rs.sort(key=lambda r: int(r["round"]))
    acc = [float(r["acc"]) for r in rs]
    f1 = [float(r["f1"]) for r in rs if r.get("f1") is not None]
    nll = [float(r["test_loss"]) for r in rs
           if r.get("test_loss") is not None]
    val = [float(r["val_acc"]) for r in rs
           if r.get("val_acc") is not None]
    vals = [float(r["val_loss"]) for r in rs
            if r.get("val_loss") is not None]
    cfg = o.get("config") or {}
    edge_base = s.get("edge_base_train_sec")
    if edge_base is None:
        edge_base = s.get("base_train_sec")
    edge_online = s.get("edge_online_sec")
    if s.get("representation") == "raw":
        # 原图直传没有边缘 VAE/代表更新；base/online 训练都在云端
        edge_online = 0.0
        cloud_sec = float(sum(
            (r.get("cloud") or {}).get("train_sec", 0.0) for r in rs))
    else:
        cloud_sec = s.get("cloud_total_sec")
    initial_bytes = int(s.get("initial_upload_bytes", 0) or 0)
    total_bytes = int(s.get("cumulative_upload_bytes", 0) or 0)
    return {
        "dataset": s.get("dataset"),
        "route": s.get("method"),
        "representation": s.get("representation"),
        "seed": int(s.get("seed", 0)),
        "n_rounds": len(rs),
        "online_avg": float(np.mean(acc)) if acc else None,
        "initial_acc": s.get("initial_acc"),
        "online_std_within_run": float(np.std(acc, ddof=1))
        if len(acc) > 1 else None,
        "final_acc": acc[-1] if acc else None,
        "final_f1": f1[-1] if f1 else None,
        "final_nll": nll[-1] if nll else None,
        "final_val_acc": val[-1] if val else None,
        "final_val_nll": vals[-1] if vals else None,
        "final_int8_acc": s.get("final_test_int8_acc"),
        "acc_curve": acc,
        "f1_curve": [float(r["f1"]) for r in rs],
        "nll_curve": [r.get("test_loss") for r in rs],
        "val_curve": [r.get("val_acc") for r in rs],
        "comm_total_bytes": total_bytes,
        "comm_initial_bytes": initial_bytes,
        "comm_online_bytes": total_bytes - initial_bytes,
        "comm_round_bytes": [_round_bytes(r) for r in rs],
        "total_steps": int(sum((r.get("cloud") or {}).get("steps", 0)
                               for r in rs)),
        "total_cloud_samples": int(sum(
            (r.get("cloud") or {}).get("n_train", 0)
            * max(1, int((r.get("cloud") or {}).get("epochs_per_round", 1)))
            for r in rs)),
        "n_updates": int(sum(1 for r in rs if r.get("vae_updated"))),
        "round_sec_mean": float(np.mean(
            [r.get("round_sec", 0.0) for r in rs])) if rs else None,
        "edge_base_sec": edge_base,
        "edge_online_sec": edge_online,
        "edge_train_sec": s.get("edge_train_sec"),
        "cloud_sec": cloud_sec,
        "wall_sec": s.get("wall_total_sec", s.get("wall_sec")),
        "peak_gpu_gb": s.get("peak_gpu_gb"),
        "base_epochs": (int(s["base_epochs"]) if s.get("base_epochs")
                        is not None else None),
        "config": cfg,
        "stream_sha1": (o.get("stream") or {}).get("stream_indices_sha1"),
        "path": None,
    }


def mean_std(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return None, None
    if len(vals) == 1:
        return float(vals[0]), 0.0
    return float(mean(vals)), float(np.std(vals, ddof=1))


def paired_diff(a, b):
    """逐 seed 配对差 a-b，返回 (mean, std, n)。"""
    diffs = [x - y for x, y in zip(a, b)
             if x is not None and y is not None]
    if not diffs:
        return None, None, 0
    if len(diffs) == 1:
        return float(diffs[0]), 0.0, 1
    return float(mean(diffs)), float(np.std(diffs, ddof=1)), len(diffs)


def curve_matrix(runs):
    """返回 [N_runs, R] 的曲线矩阵；要求所有 run 轮数一致。"""
    curves = [run_metrics(o)["acc_curve"] for _, o in runs]
    if not curves:
        return None
    n = min(len(c) for c in curves)
    return np.asarray([c[:n] for c in curves], dtype=float)
