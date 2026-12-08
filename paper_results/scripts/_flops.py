"""分阶段 FLOPs 统计：算子实测 + 显式解析计数。

约定
----
- 1 次乘加（MAC）= 2 FLOPs；卷积/矩阵乘按输出元素数 × 2 × 乘加维度计。
- VAE、云端分类器、DM 随机 MLP 的单元成本由
  ``torch.utils.flop_counter.FlopCounterMode`` 在 CPU 上实测，
  再乘 run JSON 中实际执行的样本/步数。
- ``torch.utils.flop_counter`` 不统计 ``torch.linalg.solve``、
  ``torch.cdist``、exp/median 等算子；KIP 与 ExStream 的相应成本
  用解析式显式补上，并在 ``coverage`` 中标注。
- DM 的 ``dm_in_fb`` 已经是 forward + input-grad backward，累计时
  不再额外加 ``dm_fwd``。
- Replay 编码数来自 ``_audit.stream_facts`` 重建的轮前 replay 长度，
  不使用 ``n_replay - n_current``。

阶段
----
``base_model``      初始 VAE（或 raw 路线的云端 Base ResNet）训练
``init_encode``     初始化批次编码（init_fit=False 时为 r0 批次）
``init_rep_build``  KMeans 初始代表构建（每类 q < n 时才执行）
``cloud_init_fit``  云端在 Base 代表上的初始拟合（主协议为 0）
``online_vae_train``在线 VAE 更新
``online_encode``   逐轮当前批次 + Replay 重编码
``alignment``       锚点双版本编码 + 对角仿射拟合
``rep_update``      DM / KIP / ExStream 代表更新
``online_cloud``    云端逐轮训练
"""
import math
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

import _audit

NCLASS = {"cifar10": 10, "cifar100": 100}
STAGES = ("base_model", "init_encode", "init_rep_build", "cloud_init_fit",
          "online_vae_train", "online_encode", "alignment", "rep_update",
          "online_cloud")

_FACTS = {}


def _count(fn):
    try:
        ctx = FlopCounterMode(display=False)
    except TypeError:
        ctx = FlopCounterMode()
    with ctx as fc:
        fn()
    return float(fc.get_total_flops())


# ----------------------------------------------------------------------
# 单元实测
# ----------------------------------------------------------------------
def measure_units():
    """返回每样本/每步的实测 FLOPs；CIFAR-10 与 CIFAR-100 分别测量。"""
    torch.manual_seed(0)
    u = {}
    for c in (10, 100):
        vae = EdgeVAE(latent_dim=16, num_classes=c, base_channels=64)
        vae.train()
        x = torch.randn(4, 3, 32, 32)
        vae.zero_grad()

        def vae_fb():
            recon, z, logits, mu, logvar = vae(x)
            loss = (recon.mean() + logits.mean()
                    + mu.pow(2).mean() + logvar.pow(2).mean())
            vae.zero_grad()
            loss.backward()

        u[f"vae_fb_{c}"] = _count(vae_fb) / 4.0
        u[f"vae_fwd_{c}"] = _count(lambda: vae(x)) / 4.0
        u[f"enc_fwd_{c}"] = _count(lambda: vae.encode_mu(x)) / 4.0
        vae.zero_grad()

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

    # DM 使用单个 RandomMLP 的单元成本，再乘实际 num_mappings。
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


# ----------------------------------------------------------------------
# run JSON 辅助
# ----------------------------------------------------------------------
def _rounds(o):
    rs = [r for r in o["rounds"] if int(r.get("round", -1)) >= 0]
    rs.sort(key=lambda r: int(r["round"]))
    return rs


def _facts(ds):
    if ds not in _FACTS:
        _FACTS[ds] = _audit.stream_facts(ds)
    return _FACTS[ds]


def _quota_stats(r, where):
    q = (r.get("memory") or {}).get("quotas")
    if not q:
        raise KeyError(f"{where}: 缺少 memory.quotas")
    q = [int(x) for x in q]
    if sum(q) <= 0 or max(q) <= 0:
        raise ValueError(f"{where}: quotas 非法 {q[:10]}")
    return q


def _cloud_flops(o, per_sample, rounds=None):
    rounds = _rounds(o) if rounds is None else rounds
    total = 0.0
    for r in rounds:
        ci = r.get("cloud") or {}
        n = int(ci.get("n_train", 0))
        ep = int(ci.get("epochs_per_round", 0) or 0)
        if ep > 0:
            total += float(n) * float(ep)
        else:
            total += float(ci.get("steps", 0)) * float(
                ci.get("batch", 256))
    return total * per_sample


def _init_counts(o, ds, init_fit):
    if init_fit:
        return [int(x) for x in (o["stream"].get("base_class_counts") or [])]
    return [int(x) for x in _facts(ds)[1][0]]


def _init_rep_build(quotas, counts, dim):
    """KMeans 初始代表构建的解析上界。

    实际代码仅在某类 ``q < n_c`` 时调用
    ``sklearn.cluster.KMeans(n_clusters=q, n_init=1, max_iter=100)``；
    ``q >= n_c`` 走“保留全部样本 + 确定性补齐”的路径，不做聚类。
    每次 Lloyd 迭代约为 ``2*n_c*q*dim`` FLOPs（距离）加 ``n_c*dim``
    （中心更新）。实际迭代次数未写入 run JSON，这里用 ``max_iter=100``
    作为明确标注的上界。
    """
    total = 0.0
    for q, n in zip(quotas, counts):
        q, n = int(q), int(n)
        if q <= 0 or n <= 0:
            continue
        if q < n:
            total += 100.0 * (2.0 * n * q * dim + n * dim)
    return total


# ----------------------------------------------------------------------
# VAE latent route
# ----------------------------------------------------------------------
def _exstream_events(ds, rounds):
    """按整数配额重建逐类插入/合并事件，并与日志总数对账。

    初始槽位：q >= n0 时保留全部 n0 个真实样本，其余槽位为空（计数 0）；
    q < n0 时走 KMeans，假设无空簇（若实际有空簇，插入数会对不上，
    这里直接报错而不是静默近似）。之后每轮按类顺序处理样本：优先填
    空槽，否则合并。该过程与 ``ExStreamCoreset.update`` 的空槽/合并
    分支一致；合并对象的具体选择不影响插入/合并次数。
    """
    counts = _facts(ds)[1]
    q0 = _quota_stats(rounds[0], "exstream round0")
    n0 = [int(x) for x in counts[0]]
    slots = []
    for q, n in zip(q0, n0):
        q, n = int(q), int(n)
        if q >= n:
            slots.append([1] * n + [0] * (q - n))
        else:
            slots.append([1] * q)
    events = []
    for r in rounds:
        t = int(r["round"])
        if t == 0:
            events.append(None)
            continue
        q = _quota_stats(r, f"exstream round {t}")
        if len(q) != len(slots):
            raise ValueError(f"exstream r{t}: 配额长度变化")
        per_ins, per_mer = [], []
        for c, qc in enumerate(q):
            if len(slots[c]) != qc:
                raise ValueError(f"exstream r{t} class {c}: 槽位数变化")
            cnt = slots[c]
            ins = mer = 0
            for _ in range(int(counts[t][c])):
                try:
                    j = cnt.index(0)
                except ValueError:
                    mer += 1
                else:
                    cnt[j] = 1
                    ins += 1
            per_ins.append(ins)
            per_mer.append(mer)
        di = r.get("distill") or {}
        if (sum(per_ins) != int(di.get("n_inserted", -1))
                or sum(per_mer) != int(di.get("n_merged", -1))):
            raise ValueError(
                f"exstream r{t}: 重建插入/合并 {sum(per_ins)}/{sum(per_mer)}"
                f" != 日志 {di.get('n_inserted')}/{di.get('n_merged')}")
        events.append((per_ins, per_mer, q))
    return events


def _kip_fwd_covered(ns, nt, dim, ncls):
    """FlopCounter 覆盖的 KIP forward 矩阵乘。"""
    return (2.0 * ns * ns * dim + 2.0 * nt * ns * dim
            + 2.0 * nt * ns * ncls)


def _kip_bwd_covered(ns, nt, dim, ncls):
    """FlopCounter 覆盖的 KIP backward 矩阵乘（不含 solve 反传）。

    包含 dK_ts、dK_ss（正反两个参数）、K_ts^T dPred 与 solve 的
    dA = -alpha dY^T 外层积；A^{-T} dalpha 的三角求解不被计数器覆盖，
    放在 solve supplement 中。
    """
    return (4.0 * nt * ns * ncls + 2.0 * nt * ns * dim
            + 4.0 * ns * ns * dim + 2.0 * ns * ns * ncls)


def _kip_solve_supplement(ns, ncls):
    """linalg.solve 的解析补项：LU 分解 + 前向三角求解 + 反传三角求解。"""
    return ((2.0 / 3.0) * ns ** 3 + 2.0 * ns * ns * ncls
            + 2.0 * ns * ns * ncls)


def _stride_len(n, max_n):
    """_stride_sample(x, max_n) 的实际输出行数。"""
    if max_n <= 0:
        raise ValueError("带宽采样上限必须为正")
    if n <= max_n:
        return int(n)
    step = (int(n) + int(max_n) - 1) // int(max_n)
    return int(min((int(n) + step - 1) // step, int(max_n)))


def flops_vae(o, u, detail=None):
    cfg = o.get("config") or {}
    ds = (o.get("stream") or {}).get("dataset") or cfg["dataset"]
    c = NCLASS[ds]
    dim = int((o.get("summary") or {}).get("dim", 1024))
    rounds = _rounds(o)
    rs = o["stream"]
    n_base = int(rs["n_base"])
    n_stream = int(sum(rs["round_sizes"]))
    init_fit = bool(cfg["cloud"].get("init_fit", True))
    init_n = n_base if init_fit else int(rs["round_sizes"][0])
    base_epochs = int((o.get("summary") or {}).get(
        "base_epochs", cfg["vae"].get("initial_epochs", 30)))
    budget = int(cfg["memory"]["representative_budget"])
    cloud_ep = int(cfg["cloud"].get("epochs_per_round", 0) or 0)
    init_fit_ep = int(cfg["cloud"].get("base_epochs", cloud_ep))
    method = str(cfg["distillation"].get("method", "dm"))
    feat_type = str(cfg["distillation"].get("feature_type", "mlp"))
    n_map = int(cfg["distillation"].get("num_mappings", 3)) \
        if feat_type == "multi_mlp" else 1

    vae_fb = u[f"vae_fb_{c}"]
    enc = u[f"enc_fwd_{c}"]
    cloud_fb = u[f"cloud_fb_{c}"]

    # 初始 VAE 训练：按 30 epoch × Base 样本计（缓存复用不影响 FLOPs）
    base_model = base_epochs * n_base * vae_fb

    # 初始化批次编码：协议统计 + 代表初始化共用同一次 encode_mu
    init_encode = init_n * enc

    # KMeans 初始代表构建；先取 r0 的配额（主协议 M=490）
    quotas0 = _quota_stats(rounds[0], "round0")
    init_counts = _init_counts(o, ds, init_fit)
    if len(init_counts) != len(quotas0):
        raise ValueError(
            f"初始化类别数不一致: counts={len(init_counts)} "
            f"quotas={len(quotas0)}")
    init_rep_build = _init_rep_build(quotas0, init_counts, dim)

    cloud_init_fit = (init_fit_ep * budget * cloud_fb) if init_fit else 0.0

    # 在线 VAE：优先使用逐轮日志中的 n_ce_labeled（= steps × batch），
    # 它自动覆盖不同 batch 组成（replay 比例变化）。
    n_ce = 0
    for r in rounds:
        if not r.get("vae_updated"):
            continue
        vi = r.get("vae") or {}
        n_ce += int(vi.get("n_ce_labeled", 0))
    if n_ce == 0:
        steps = int(cfg["vae"].get("steps_per_round", 150))
        batch = int(cfg["vae"].get("batch_size", 128))
        n_ce = sum(1 for r in rounds if r.get("vae_updated")) * steps * batch
    online_vae = n_ce * vae_fb

    # 逐轮编码：当前批次 + Replay（仅 DM/KIP 的精确目标重编码）
    seed = int(o["summary"]["seed"])
    replay_before = _facts(ds)[0][int(seed)]
    cur_counts, anc_counts, rep_counts = _audit.encoded_components(
        o, "exstream" if method == "exstream" else (
            "kip" if method == "kip" else "dm"), replay_before)
    online_encode = sum(cur_counts + rep_counts) * enc

    # 对齐：每轮两版本锚点编码 + 更新轮的对角仿射拟合（逐元素解析）
    anchors = sum(anc_counts)
    n_fit_rounds = sum(1 for r in rounds if r.get("vae_updated"))
    fit_ops = 20.0 * anchors * dim * (n_fit_rounds / max(1, len(rounds)))
    alignment = 2.0 * sum(int((r.get("anchor_drift") or {}).get(
        "n_anchors", 0)) for r in rounds) * enc + fit_ops

    # 代表更新
    rep = 0.0
    if method == "dm":
        dm_fwd = u["dm_fwd"]
        dm_in_fb = u["dm_in_fb"]
        for r in rounds:
            di = r.get("distill") or {}
            k = int(di.get("num_mappings", n_map))
            t = int(di.get("updates_per_class",
                           cfg["distillation"].get("updates_per_class", 20)))
            nt = int(di.get("n_target", r.get("n_current", 0)))
            quotas = _quota_stats(r, f"dm round {r['round']}")
            rows = len(quotas) * max(quotas)
            valid = int(di.get("n_optimized", sum(quotas)))
            # 目标集合前向（固定随机网络，不反传）
            rep += nt * k * dm_fwd
            # 优化步：p 的形状是 [C, qmax, D]；dm_in_fb 已含前向与输入反传
            rep += t * k * rows * dm_in_fb
            if detail is not None:
                detail.setdefault("dm_rows", []).append(rows)
                detail.setdefault("dm_valid", []).append(valid)
                detail.setdefault("dm_qmax", []).append(max(quotas))
    elif method == "kip":
        bw_max = int(cfg["distillation"].get("kip_bandwidth_samples", 512))
        for r in rounds:
            di = r.get("distill") or {}
            ns = int(di.get("n_support", budget))
            nt = int(di.get("n_target", 0))
            if nt <= 0:
                raise ValueError(f"KIP round {r['round']} 缺少 n_target")
            if "steps" not in di:
                raise ValueError(f"KIP round {r['round']} 缺少实际 steps")
            st = int(di["steps"])          # n_done，可能小于配置步数
            fwd = _kip_fwd_covered(ns, nt, dim, c)
            bwd = _kip_bwd_covered(ns, nt, dim, c)
            sol = _kip_solve_supplement(ns, c)
            # 优化前 _terms：kernel + solve + 预测，仅前向
            pre = fwd + sol
            # 优化后 _terms：仅当 n_done > 0 才再次调用
            post = (fwd + sol) if st > 0 else 0.0
            rep += pre + post + st * (fwd + bwd + sol)
            # 带宽：按配置上限与 _stride_sample 实际输出行数计
            na = _stride_len(ns, bw_max)
            nb = _stride_len(nt, bw_max)
            bw = 2.0 * na * nb * dim
            rep += bw
            if detail is not None:
                detail.setdefault("kip_support", []).append(ns)
                detail.setdefault("kip_target", []).append(nt)
                detail.setdefault("kip_steps", []).append(st)
                detail["kip_pre_eval_flops"] = (
                    detail.get("kip_pre_eval_flops", 0.0) + pre)
                detail["kip_step_flops"] = (
                    detail.get("kip_step_flops", 0.0) + st * (fwd + bwd + sol))
                detail["kip_post_eval_flops"] = (
                    detail.get("kip_post_eval_flops", 0.0) + post)
                detail["kip_bandwidth_flops"] = (
                    detail.get("kip_bandwidth_flops", 0.0) + bw)
                detail["kip_solve_flops"] = (
                    detail.get("kip_solve_flops", 0.0)
                    + (1 + (1 if st > 0 else 0) + st) * sol)
                detail.setdefault("kip_bw_rows_a", []).append(na)
                detail.setdefault("kip_bw_rows_b", []).append(nb)
    elif method == "exstream":
        events = _exstream_events(ds, rounds)
        for ev, r in zip(events, rounds):
            if ev is None:
                continue
            per_ins, per_mer, quotas = ev
            for c, qc in enumerate(quotas):
                qc = float(qc)
                # 插入只做索引/比较/内存拷贝，不计 FLOPs；合并的浮点部分：
                # cdist(q×q) 矩阵乘、平方、以及加权平均的 4·dim 算术。
                merge = per_mer[c] * (
                    2.0 * qc * qc * dim + qc * qc + 4.0 * dim)
                rep += merge
                if detail is not None:
                    detail["exstream_insert_copy_elems"] = (
                        detail.get("exstream_insert_copy_elems", 0)
                        + per_ins[c] * int(dim))
                    detail["exstream_insert_index_ops"] = (
                        detail.get("exstream_insert_index_ops", 0)
                        + per_ins[c] * int(2 * qc + 1))
                    detail["exstream_merge_compare_ops"] = (
                        detail.get("exstream_merge_compare_ops", 0)
                        + per_mer[c] * int(qc * qc - qc))
                    detail["exstream_merge_flops"] = (
                        detail.get("exstream_merge_flops", 0.0) + merge)
            if detail is not None:
                detail.setdefault("exstream_inserted", []).append(
                    int(sum(per_ins)))
                detail.setdefault("exstream_merged", []).append(
                    int(sum(per_mer)))
    else:
        raise ValueError(f"未知蒸馏方法: {method}")

    online_cloud = _cloud_flops(o, cloud_fb)
    stages = {
        "base_model": base_model,
        "init_encode": init_encode,
        "init_rep_build": init_rep_build,
        "cloud_init_fit": cloud_init_fit,
        "online_vae_train": online_vae,
        "online_encode": online_encode,
        "alignment": alignment,
        "rep_update": rep,
        "online_cloud": online_cloud,
    }
    stages["total"] = sum(stages[k] for k in STAGES)
    if detail is not None:
        detail.update({
            "dataset": ds, "route": method, "budget": budget,
            "init_fit": init_fit, "n_map": n_map,
            "n_current_total": int(sum(int(r["n_current"]) for r in rounds)),
            "n_replay_encoded": int(sum(rep_counts)),
            "n_anchor_encodes": int(2 * sum(
                int((r.get("anchor_drift") or {}).get("n_anchors", 0))
                for r in rounds)),
            "n_ce_labeled": int(n_ce),
            "base_epochs": base_epochs,
        })
    return stages


# ----------------------------------------------------------------------
# Raw pixel route
# ----------------------------------------------------------------------
def flops_raw(o, u, detail=None):
    cfg = o.get("config") or {}
    ds = (o.get("stream") or {}).get("dataset") or cfg["dataset"]
    c = NCLASS[ds]
    rounds = _rounds(o)
    n_base = int(o["stream"]["n_base"])
    base_epochs = int((o.get("summary") or {}).get(
        "base_epochs", cfg["cloud"].get("base_epochs", 0) or 0))
    cloud_fb = u[f"cloud_fb_raw_{c}"]
    base_model = base_epochs * n_base * cloud_fb
    online_cloud = _cloud_flops(o, cloud_fb, rounds)
    stages = {
        "base_model": base_model,
        "init_encode": 0.0,
        "init_rep_build": 0.0,
        "cloud_init_fit": 0.0,
        "online_vae_train": 0.0,
        # 原图直传没有编码器；像素量化/打包不计入模型 FLOPs
        "online_encode": 0.0,
        "alignment": 0.0,
        "rep_update": 0.0,
        "online_cloud": online_cloud,
    }
    stages["total"] = sum(stages[k] for k in STAGES)
    if detail is not None:
        detail.update({
            "dataset": ds, "route": "raw",
            "base_epochs": base_epochs,
            "n_current_total": int(sum(
                int((r.get("upload") or {}).get("n", 0)) for r in rounds)),
            "n_replay_encoded": 0,
            "n_anchor_encodes": 0,
        })
    return stages


# ----------------------------------------------------------------------
# 小规模解析 vs 算子计数
# ----------------------------------------------------------------------
def small_scale_validation():
    """用固定小形状比较解析式与 FlopCounterMode 实测。

    先只比较双方共同覆盖的矩阵乘；solve 等未被计数器覆盖的算子
    单列为 supplement，不用覆盖范围不同的总值接近作为通过依据。
    """
    from vae_streaming.distillation.kip import _rbf

    rows = []
    torch.manual_seed(0)

    # DM：一个优化步（forward + input grad）；无解析补项
    dm = RandomMLP(input_dim=64, hidden_dim=128, output_dim=64, seed=0)
    for p in dm.parameters():
        p.requires_grad_(False)
    xd = torch.randn(12, 64, requires_grad=True)

    def dm_step():
        xd.grad = None
        dm(xd).sum().backward()
    measured = _count(dm_step)
    covered = 2.0 * 12 * (2.0 * 64 * 128 + 2.0 * 128 * 64)
    rows.append({
        "operator": "dm_input_grad_step",
        "shape": "rows=12,d=64,h=128",
        "measured_flops": measured,
        "analytic_covered_flops": covered,
        "relative_error_covered": abs(covered - measured) / max(measured, 1),
        "analytic_supplement_flops": 0.0,
        "analytic_total_flops": covered,
        "supplement_ops": "",
        "note": "bias/ReLU not counted",
    })

    # KIP：一次 forward+backward；solve 单列
    ns, nt, dim, ncls = 32, 64, 128, 10
    p = torch.randn(ns, dim, requires_grad=True)
    rf = torch.randn(nt, dim)
    ys = torch.nn.functional.one_hot(torch.randint(0, ncls, (ns,)),
                                     ncls).float()
    yt = torch.nn.functional.one_hot(torch.randint(0, ncls, (nt,)),
                                     ncls).float()
    sig = 1.5

    def kip_step():
        k_ss = _rbf(p, p, sig) + 0.010001 * torch.eye(ns)
        alpha = torch.linalg.solve(k_ss, ys)
        torch.nn.functional.mse_loss(_rbf(rf, p, sig) @ alpha, yt).backward()
    p.grad = None
    measured = _count(kip_step)
    covered = (_kip_fwd_covered(ns, nt, dim, ncls)
               + _kip_bwd_covered(ns, nt, dim, ncls))
    supplement = _kip_solve_supplement(ns, ncls)
    rows.append({
        "operator": "kip_step_fwd_bwd",
        "shape": "support=32,target=64,d=128,C=10",
        "measured_flops": measured,
        "analytic_covered_flops": covered,
        "relative_error_covered": abs(covered - measured) / max(measured, 1),
        "analytic_supplement_flops": supplement,
        "analytic_total_flops": covered + supplement,
        "supplement_ops": "linalg.solve LU + triangular solves "
                          "(forward and backward)",
        "note": "exp/median sort not counted",
    })

    # ExStream：cdist 不被计数器统计；同时给出等价矩阵乘法行
    q, dim = 8, 64
    f = torch.randn(q, dim, requires_grad=True)

    def ex_merge_cdist():
        d2 = torch.cdist(f, f, p=2).pow(2)
        d2.fill_diagonal_(float("inf"))
        d2.argmin()
    measured = _count(ex_merge_cdist)
    supplement = 2.0 * q * q * dim
    rows.append({
        "operator": "exstream_class_merge_cdist",
        "shape": "q=8,d=64",
        "measured_flops": measured,
        "analytic_covered_flops": 0.0,
        "relative_error_covered": None,
        "analytic_supplement_flops": supplement,
        "analytic_total_flops": supplement,
        "supplement_ops": "torch.cdist q^2*d MACs",
        "note": "cdist is not counted by FlopCounterMode",
    })

    def ex_merge_matmul():
        f2 = f.pow(2).sum(1, keepdim=True)
        d2 = f2 + f2.t() - 2.0 * (f @ f.t())
        d2.clamp_min_(0.0).fill_diagonal_(float("inf"))
        d2.argmin()
    measured = _count(ex_merge_matmul)
    covered = 2.0 * q * q * dim
    rows.append({
        "operator": "exstream_class_merge_matmul",
        "shape": "q=8,d=64",
        "measured_flops": measured,
        "analytic_covered_flops": covered,
        "relative_error_covered": abs(covered - measured) / max(measured, 1),
        "analytic_supplement_flops": 0.0,
        "analytic_total_flops": covered,
        "supplement_ops": "",
        "note": "matmul form is counted by FlopCounterMode",
    })
    return rows
