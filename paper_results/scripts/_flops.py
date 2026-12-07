"""解析 + 算子实测的 FLOPs 统计。

约定：1 次乘加 = 2 FLOPs。VAE/云端分类器/随机 MLP 的算子单元由
torch.utils.flop_counter 在 CPU 上实测；代表更新按结果 JSON 中的实际
步数、映射数与有效代表数换算。DM 的随机 MLP 参数冻结，但需要对代表
输入反传，因此单独测量 input-grad backward。
"""
import os
import sys

import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vae_streaming.models.edge_vae import EdgeVAE
from vae_streaming.cloud.heads import build_cloud
from random_feature import RandomMLP

NCLASS = {"cifar10": 10, "cifar100": 100}


def _count(fn):
    try:
        ctx = FlopCounterMode(display=False)
    except TypeError:
        ctx = FlopCounterMode()
    with ctx as fc:
        fn()
    return float(fc.get_total_flops())


def measure_units():
    torch.manual_seed(0)
    vae = EdgeVAE(latent_dim=16, num_classes=10, base_channels=64)
    vae.train()
    x = torch.randn(4, 3, 32, 32)

    def vae_fb():
        out = vae(x)
        loss = out[0].mean() + out[2].mean() + out[3].mean()
        vae.zero_grad()
        loss.backward()

    u = {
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
        u[f"cloud_fb_{c}"] = _count(cloud_fb) / 8.0

        net = build_cloud("resnet", 3072, c)
        xb = torch.randn(8, 3, 32, 32)

        def cloud_fb_raw():
            net.zero_grad()
            net(xb).sum().backward()
        u[f"cloud_fb_raw_{c}"] = _count(cloud_fb_raw) / 8.0

    dm = RandomMLP(input_dim=1024, hidden_dim=2048, output_dim=1024, seed=0)
    xd = torch.randn(8, 1024)
    u["dm_fwd"] = _count(lambda: dm(xd)) / 8.0
    for p in dm.parameters():
        p.requires_grad_(False)
    xd2 = xd.clone().requires_grad_(True)

    def dm_in_fb():
        xd2.grad = None
        dm(xd2).sum().backward()
    u["dm_in_fb"] = _count(dm_in_fb) / 8.0
    return u


def _rounds(o):
    return [r for r in o["rounds"] if int(r.get("round", -1)) >= 0]


def _cloud_round_flops(o, per_sample):
    total = 0.0
    for r in _rounds(o):
        ci = r.get("cloud") or {}
        n = int(ci.get("n_train", 0))
        ep = int(ci.get("epochs_per_round", 0) or 0)
        if ep <= 0:
            # 固定步数模式：每步一个 batch
            total += float(ci.get("steps", 0)) * float(ci.get("batch", 256))
        else:
            total += float(n) * float(ep)
    return total * per_sample


def flops_vae(o, u):
    cfg = o.get("config") or {}
    ds = (o.get("stream") or {}).get("dataset") or cfg["dataset"]
    c = NCLASS[ds]
    dim = 1024
    rounds = _rounds(o)
    rs = o["stream"]
    n_base = int(rs["n_base"])
    n_stream = int(sum(rs["round_sizes"]))
    init_fit = bool(cfg["cloud"].get("init_fit", True))
    base_epochs = int(cfg["vae"].get("initial_epochs", 30))
    budget = int(cfg["memory"]["representative_budget"])
    cloud_ep = int(cfg["cloud"].get("epochs_per_round", 0) or 0)
    init_fit_ep = int(cfg["cloud"].get("base_epochs", cloud_ep))
    method = str(cfg["distillation"].get("method", "dm"))
    feat_type = str(cfg["distillation"].get("feature_type", "mlp"))
    n_map = int(cfg["distillation"].get("num_mappings", 3)) \
        if feat_type == "multi_mlp" else 1

    base_model = base_epochs * n_base * u["vae_fb"]
    cloud_init = (init_fit_ep * budget * u[f"cloud_fb_{c}"]) if init_fit else 0.0

    n_upd = sum(1 for r in rounds if r.get("vae_updated"))
    steps = int(cfg["vae"].get("steps_per_round", 150))
    batch = int(cfg["vae"].get("batch_size", 128))
    online_vae = n_upd * steps * batch * u["vae_fb"]

    init_n = n_base if init_fit else int(rs["round_sizes"][0])
    anchors = sum(int((r.get("anchor_drift") or {}).get("n_anchors", 0))
                  for r in rounds)
    reenc = 0.0
    if method in ("dm", "kip"):
        for r in rounds:
            reenc += max(0, int(r.get("n_replay", 0))
                         - int(r.get("n_current", 0)))
    encode = (init_n + n_stream + reenc) * u["enc_fwd"]
    # 对齐：每个 encoder 更新轮编码 2×锚点；拟合/留出检验按
    # 每个锚点若干次逐维归约估算（远小于编码本身，但不记为 0）。
    align = 2.0 * anchors * u["enc_fwd"] \
        + 8.0 * anchors * dim

    rep = 0.0
    if method == "dm":
        for r in rounds:
            di = r.get("distill") or {}
            k = int(di.get("num_mappings", n_map))
            t = int(di.get("updates_per_class", 20))
            nt = int(di.get("n_target", r.get("n_current", 0)))
            rep += nt * k * u["dm_fwd"]
            rep += t * k * budget * (u["dm_fwd"] + u["dm_in_fb"])
    elif method == "kip":
        for r in rounds:
            di = r.get("distill") or {}
            n_s = float(di.get("n_support", budget))
            n_t = float(di.get("n_target", 0))
            st = float(di.get("steps", 20))
            fwd = (2.0 * n_s * n_s * dim + 2.0 * n_t * n_s * dim
                   + n_s ** 3 / 3.0 + 2.0 * n_t * n_s * c)
            rep += (3.0 * st + 2.0) * fwd
    elif method == "exstream":
        q = float(budget) / c
        for r in rounds:
            n_new = int(r.get("n_current", 0))
            rep += n_new * (2.0 * q * q * dim + q * dim)

    online_cloud = _cloud_round_flops(o, u[f"cloud_fb_{c}"])
    return {
        "base_model": base_model,
        "cloud_init_fit": cloud_init,
        "online_vae_train": online_vae,
        "online_encode": encode,
        "alignment": align,
        "rep_update": rep,
        "online_cloud": online_cloud,
        "total": (base_model + cloud_init + online_vae + encode + align
                  + rep + online_cloud),
    }


def flops_raw(o, u):
    cfg = o.get("config") or {}
    ds = (o.get("stream") or {}).get("dataset") or cfg["dataset"]
    c = NCLASS[ds]
    dim = 3072
    rs = o["stream"]
    n_base = int(rs["n_base"])
    n_stream = int(sum(rs["round_sizes"]))
    init_fit = bool(cfg["cloud"].get("init_fit", True))
    base_epochs = int((o.get("summary") or {}).get(
        "base_epochs", cfg["vae"].get("initial_epochs", 30)))
    base_model = (base_epochs * n_base * u[f"cloud_fb_raw_{c}"]) \
        if init_fit else 0.0
    encode = ((n_base if init_fit else 0) + n_stream) * 2.0 * dim
    online_cloud = _cloud_round_flops(o, u[f"cloud_fb_raw_{c}"])
    return {
        "base_model": base_model,
        "cloud_init_fit": 0.0,
        "online_vae_train": 0.0,
        "online_encode": encode,
        "alignment": 0.0,
        "rep_update": 0.0,
        "online_cloud": online_cloud,
        "total": base_model + encode + online_cloud,
    }
