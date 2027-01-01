"""解析式矩校正（Streaming Moment Calibration）

低成本对照: 不做梯度优化，直接把代表特征逐类、逐维缩放到当前统计记忆的
均值/方差。缩放系数截断，避免异常放大。
"""
import time

import numpy as np
import torch


def moment_calibration(reps, rep_y, real_stats, eps=1e-6, max_scale=3.0):
    """解析式矩校正: s' = mu_r + sqrt((v_r+eps)/(v_s+eps)) * (s - mu_s)

    逐类、逐维；缩放系数截断到 [1/max_scale, max_scale]，因此不保证
    所有维度方差完全匹配。代表特征少于 2 个的类跳过并记录。
    """
    t0 = time.time()
    out = reps.clone().float()
    rep_y = rep_y.long()
    info = {"eps": eps, "max_scale": max_scale, "classes": {},
            "skipped": [], "clamped_frac": 0.0, "pre_mean_mse": [],
            "post_mean_mse": [], "pre_var_mse": [], "post_var_mse": []}
    n_clamped = 0
    n_dims = 0
    for c in sorted(real_stats):
        idx = torch.where(rep_y == c)[0]
        if len(idx) < 2:
            info["skipped"].append(c)
            continue
        mu_r, var_r = real_stats[c]
        mu_s = out[idx].mean(0)
        var_s = out[idx].var(0, unbiased=False)
        scale = ((var_r + eps) / (var_s + eps)).sqrt()
        lo, hi = 1.0 / max_scale, max_scale
        n_clamped += int(((scale < lo) | (scale > hi)).sum())
        n_dims += int(scale.numel())
        scale = scale.clamp(lo, hi)
        out[idx] = mu_r + (out[idx] - mu_s) * scale
        mu_p = out[idx].mean(0)
        var_p = out[idx].var(0, unbiased=False)
        info["pre_mean_mse"].append(float((mu_s - mu_r).pow(2).mean()))
        info["post_mean_mse"].append(float((mu_p - mu_r).pow(2).mean()))
        info["pre_var_mse"].append(float((var_s - var_r).pow(2).mean()))
        info["post_var_mse"].append(float((var_p - var_r).pow(2).mean()))
        info["classes"][str(c)] = {"pre_mean_mse": info["pre_mean_mse"][-1],
                                   "post_mean_mse": info["post_mean_mse"][-1],
                                   "pre_var_mse": info["pre_var_mse"][-1],
                                   "post_var_mse": info["post_var_mse"][-1]}
    for k in ("pre_mean_mse", "post_mean_mse", "pre_var_mse", "post_var_mse"):
        info[k] = float(np.mean(info[k])) if info[k] else float("nan")
    info["clamped_frac"] = float(n_clamped / max(1, n_dims))
    info["elapsed_sec"] = time.time() - t0
    info["n_reps"] = int(len(out))
    info["n_classes"] = int(len(info["classes"]))
    assert torch.isfinite(out).all(), "moment calibration 产生 NaN/Inf"
    return out, info


def streaming_moment_calibrate(features, labels, statistics, allowed_idx=None,
                               eps=1e-6, max_scale=3.0, round_idx=0):
    t0 = time.time()
    feats = torch.as_tensor(features).float().cpu()
    ys = torch.as_tensor(labels).long().cpu()
    out, info = moment_calibration(feats, ys, statistics.stats_dict(),
                                   eps=eps, max_scale=max_scale)
    if allowed_idx is not None:
        allowed = torch.zeros(len(out), dtype=torch.bool)
        allowed[torch.as_tensor(allowed_idx, dtype=torch.long)] = True
        out[~allowed] = feats[~allowed]
        info["n_optimized"] = int(allowed.sum())
    else:
        info["n_optimized"] = int(len(out))
    info["round"] = int(round_idx)
    info["method"] = "moment_calibration"
    info["sec"] = time.time() - t0
    return out, info
