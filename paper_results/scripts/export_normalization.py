"""记录主实验实际使用的冻结归一化状态（r0 首轮流式特征）。

重启后从 Base VAE 权重与 CausalStream 的 r0 重建 FeatureProtocol，
从而补全旧结果 JSON 中未持久化的 mean/std；不参与任何训练。
"""
import csv
import glob
import json
import os
import sys

import numpy as np
import torch

import _common as C

ROOT = C.ROOT
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vae_streaming.data.causal_stream import CausalStream
from vae_streaming.models.online_vae import (FeatureProtocol, build_vae,
                                             encode_mu)


def _find_base_ckpt(ds, sig, seed):
    pat = os.path.join(ROOT, "vae_streaming", "checkpoints", ds,
                       "base_vae", "*.pt")
    for p in glob.glob(pat):
        try:
            obj = torch.load(p, map_location="cpu", weights_only=False)
        except Exception:
            continue
        if int(obj.get("seed", -1)) != int(seed):
            continue
        bs = obj.get("base_signature")
        if bs is not None and sig is not None and bs == sig:
            return p, obj
    # 兼容旧命名：按 seed 选第一个
    for p in glob.glob(pat):
        try:
            obj = torch.load(p, map_location="cpu", weights_only=False)
        except Exception:
            continue
        if int(obj.get("seed", -1)) == int(seed):
            return p, obj
    return None, None


def main():
    outdir = os.path.join(C.OUT, "resources", "normalization")
    os.makedirs(outdir, exist_ok=True)
    rows = []
    for ds in C.DATASETS:
        stream = CausalStream(dataset=ds, initial_fraction=0.20,
                              num_rounds=80, seed=42, scenario="iid")
        _ = stream.base
        r0 = stream.round(0)
        for seed in C.SEEDS:
            o = C.load_json(C.vae_path(ds, "dm_multi",
                                       C.TAGS["dm_multi"], seed))
            if o is None:
                raise FileNotFoundError(
                    f"缺少 run: {ds}/dm_multi/seed{seed}")
            sig = (o["summary"].get("base_cache_signature") or {})
            cfg = o.get("config") or {}
            p, obj = _find_base_ckpt(ds, sig, seed)
            if obj is None:
                rows.append({"dataset": ds, "seed": seed, "status": "missing"})
                continue
            vae = build_vae(int(cfg["num_classes"]),
                            latent_dim=int(cfg["latent_dim"]),
                            base_channels=int(cfg["base_channels"]),
                            device="cpu")
            vae.load_state_dict(obj["model_state_dict"])
            vae.eval()
            with torch.no_grad():
                raw = encode_mu(vae.encoder, r0.images, device="cpu")
            proto = FeatureProtocol.fit(raw)
            mean = proto.mean.flatten().numpy()
            std = proto.std.flatten().numpy()
            np.savez(os.path.join(outdir, f"{ds}_seed{seed}.npz"),
                     mean=mean, std=std)
            rows.append({
                "dataset": ds, "seed": seed, "status": "ok",
                "checkpoint": os.path.relpath(p, ROOT),
                "n_images": int(len(r0.images)),
                "mean_abs_mean": float(np.abs(mean).mean()),
                "std_mean": float(std.mean()),
                "std_min": float(std.min()),
                "std_max": float(std.max()),
                "batch_norm_buffers_in_fingerprint": True,
            })
            print(ds, seed, "ok", os.path.relpath(p, ROOT))
    path = os.path.join(C.OUT, "resources", "normalization_stats.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
