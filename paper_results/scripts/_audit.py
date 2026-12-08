"""严格核查与逐轮长表所需的数据访问工具。

所有函数在字段缺失、轮次重复/缺口、字节不守恒时直接抛错。
"""
import csv
import os
import sys

import numpy as np

import _common as C

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vae_streaming.data.causal_stream import CausalStream
from vae_streaming.memory.replay_buffer import ClassBalancedReservoir

ROUNDS = list(range(80))
DS_CLASSES = {"cifar10": 10, "cifar100": 100}


def _require(o, path):
    cur = o
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            raise KeyError(f"缺少字段: {path}")
        cur = cur[k]
    return cur


def validate_run(o, ds, route, seed):
    """返回 rounds 列表；任何结构问题直接抛错。"""
    if o is None:
        raise FileNotFoundError(f"缺少 run: {ds}/{route}/seed{seed}")
    s = _require(o, "summary")
    if int(s.get("seed", -1)) != int(seed):
        raise ValueError(f"seed 不一致: {s.get('seed')} != {seed}")
    if s.get("dataset") != ds:
        raise ValueError(f"dataset 不一致: {s.get('dataset')} != {ds}")
    if s.get("num_rounds") != 80:
        raise ValueError(f"num_rounds != 80: {s.get('num_rounds')}")
    rs = [r for r in _require(o, "rounds")
          if int(r.get("round", -1)) >= 0]
    got = [int(r["round"]) for r in rs]
    if got != ROUNDS:
        raise ValueError(f"轮次必须恰好 0..79 且不重复: {got[:5]}...")
    if bool(s.get("partial", False)):
        raise ValueError("partial run 不能进入论文导出")
    rep = s.get("representation")
    if rep == "vae":
        for r in rs:
            if not r.get("encoder_sha1"):
                raise ValueError(f"空 encoder_sha1: round {r['round']}")
    is_raw = (s.get("representation") == "raw")
    for key in ("acc", "f1", "test_loss", "val_acc"):
        for r in rs:
            if r.get(key) is None:
                raise ValueError(f"缺少 {key}: round {r['round']}")
    for r in rs:
        if is_raw:
            if (r.get("upload") or {}).get("n") is None:
                raise ValueError(f"缺少 upload.n: round {r['round']}")
        elif r.get("n_current") is None:
            raise ValueError(f"缺少 n_current: round {r['round']}")
    return rs


def stream_facts(ds, seeds=C.SEEDS):
    """逐 seed 重建 replay 轮前长度，并记录每轮真实类别计数。"""
    Cnum = DS_CLASSES[ds]
    stream = CausalStream(dataset=ds, initial_fraction=0.20,
                          num_rounds=80, seed=42, scenario="iid")
    _ = stream.base
    counts = []
    for t in range(80):
        b = stream.round(t)
        counts.append(np.bincount(b.labels.numpy(), minlength=Cnum))
    out = {}
    for seed in seeds:
        replay = ClassBalancedReservoir(1000, Cnum, seed=int(seed))
        lens = []
        for t in range(80):
            lens.append(len(replay))
            b = stream.round(t)
            replay.add_batch(b.images, b.labels, round_idx=t,
                             source="stream")
        out[seed] = lens
    return out, counts


def comm_entries(o):
    """round -> entry；断言轮次完整、累计字节守恒。"""
    ent = _require(o, "communication.entries")
    by = {}
    for e in ent:
        r = int(e["round"])
        if r < 0:
            continue
        if r in by:
            raise ValueError(f"重复通信记录: round {r}")
        by[r] = e
    if sorted(by) != ROUNDS:
        raise ValueError(f"通信轮次不完整: {sorted(by)[:5]}...")
    s = o["summary"]
    total = int(s["initial_upload_bytes"]) + sum(
        int(e["theoretical_bytes"]) for e in by.values())
    if total != int(s["cumulative_upload_bytes"]):
        raise ValueError(f"theoretical bytes 不守恒: {total} != "
                         f"{s['cumulative_upload_bytes']}")
    return by


def encoded_components(o, route, replay_before):
    """逐轮实际编码样本数（当前/锚点/replay）。"""
    is_raw = (o["summary"].get("representation") == "raw")
    if is_raw:
        return [0] * 80, [0] * 80, [0] * 80
    method = "exstream" if route == "exstream" else (
        "kip" if route == "kip" else "dm")
    cur, anc, rep = [], [], []
    for i, r in enumerate([x for x in o["rounds"]
                           if int(x.get("round", -1)) >= 0]):
        cur.append(int(r["n_current"]))
        anc.append(2 * int((r.get("anchor_drift") or {}).get("n_anchors", 0)))
        rep.append(int(replay_before[i]) if method in ("dm", "kip") else 0)
    return cur, anc, rep


def round_rows(o, ds, route, seed, replay_before):
    rs = validate_run(o, ds, route, seed)
    ents = comm_entries(o)
    cu, an, rp = encoded_components(o, route, replay_before)
    cfg = o.get("config") or {}
    is_raw = (o["summary"].get("representation") == "raw")
    if is_raw:
        encode_init = 0
    else:
        init_fit = bool(cfg.get("cloud", {}).get("init_fit", True))
        encode_init = (int(o["stream"]["n_base"]) if init_fit
                       else int(o["stream"]["round_sizes"][0]))
    init_th = int(o["summary"].get("initial_upload_bytes", 0) or 0)
    init_fi = sum(int((e.get("breakdown") or {}).get("features", 0))
                  for e in o["communication"]["entries"]
                  if int(e["round"]) < 0)
    init_fl = sum(int(e.get("file_bytes", 0))
                  for e in o["communication"]["entries"]
                  if int(e["round"]) < 0)
    cum_t, cum_f, cum_fi = init_th, init_fl, init_fi
    rows = []
    for i, r in enumerate(rs):
        e = ents[i]
        bd = e.get("breakdown") or {}
        th = int(e["theoretical_bytes"])
        fi = int(e.get("file_bytes", 0))
        ft = int(bd.get("features", 0))
        cum_t += th
        cum_f += fi
        cum_fi += ft
        ci = r.get("cloud") or {}
        dist = r.get("distill") or {}
        sel = dist.get("selection") or {}
        n_current = (int(r["n_current"]) if not is_raw
                     else int((r.get("upload") or {}).get("n", 0)))
        rows.append({
            "dataset": ds, "method": o["summary"]["method"],
            "variant": route, "seed": int(seed),
            "round": int(r["round"]), "acc": r["acc"], "f1": r["f1"],
            "test_nll": r["test_loss"], "val_acc": r["val_acc"],
            "val_f1": r["val_f1"], "val_nll": r["val_loss"],
            "encoder_version": r.get("encoder_version"),
            "encoder_sha1": r.get("encoder_sha1"),
            "encoder_updated": bool(r.get("vae_updated")),
            "n_current": n_current,
            "n_replay": int(r.get("n_replay", 0)),
            "n_replay_before": int(replay_before[i]),
            "encode_current": int(cu[i]),
            "encode_anchors": int(an[i]),
            "encode_replay": int(rp[i]),
            "encode_total": int(cu[i] + an[i] + rp[i]),
            "encode_init": int(encode_init),
            "base_epochs": int((o.get("summary") or {}).get(
                "base_epochs", cfg.get("vae", {}).get("initial_epochs", 0))
                or 0),
            "n_base": int(o["stream"]["n_base"]),
            "init_fit": bool(cfg.get("cloud", {}).get("init_fit", False)),
            "cloud_epochs": int(ci.get("epochs_per_round", 0)),
            "cloud_steps": int(ci.get("steps", 0)),
            "cloud_samples_seen": int(ci.get("n_train", 0)),
            "cloud_samples_processed": int(
                ci.get("n_train", 0) * max(1, int(
                    ci.get("epochs_per_round", 0) or 0))),
            "comm_theoretical_bytes": th,
            "comm_features_bytes": ft,
            "comm_file_bytes": fi,
            "initial_upload_bytes": int(init_th),
            "initial_features_bytes": int(init_fi),
            "initial_file_bytes": int(init_fl),
            "cum_theoretical_bytes": cum_t,
            "cum_features_bytes": cum_fi,
            "cum_file_bytes": cum_f,
            "exstream_counts_sum": dist.get("counts_sum"),
            "exstream_inserted": dist.get("n_inserted"),
            "exstream_merged": dist.get("n_merged"),
            "selection_n_available": sel.get("n_available"),
            "selection_n_slots": sel.get("n_slots"),
            "selection_n_extra": sel.get("n_extra"),
            "selection_n_unique": sel.get("n_unique_selected"),
            "selection_ok": sel.get("ok"),
            "known_issue": ("legacy_current_only_c100_r79_pre_qfix"
                            if (ds == "cifar100"
                                and route == "current_only_legacy"
                                and int(r["round"]) == 79) else ""),
        })
    return rows


def write_rounds_long(objs, out_path):
    """objs: {(ds, route, seed): result}。"""
    all_rows = []
    facts = {ds: stream_facts(ds) for ds in C.DATASETS}
    for (ds, route, seed), o in sorted(objs.items()):
        all_rows.extend(round_rows(o, ds, route, seed,
                                   facts[ds][0][seed]))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    return all_rows


def all_run_objects():
    """加载所有论文 run；缺任何一个直接抛错。"""
    variants = []
    for r in ["dm_multi", "exstream", "kip",
              "direct_upload_no_base", "direct_upload_base"]:
        variants.append(r)
    for r in ["full", "frozen_encoder", "no_alignment", "current_only"]:
        variants.append(r)
    for r in ["m245", "m490", "m980"]:
        variants.append(r)
    objs = {}
    for ds in C.DATASETS:
        ds_variants = list(variants)
        if ds == "cifar100":
            ds_variants.append("current_only_legacy")
        for route in ds_variants:
            for seed in C.SEEDS:
                o = C.load_run(ds, route, seed)
                validate_run(o, ds, route, seed)
                objs[(ds, route, seed)] = o
    return objs
