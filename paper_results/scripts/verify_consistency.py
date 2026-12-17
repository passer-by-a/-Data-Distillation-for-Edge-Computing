"""论文结果的严格核查。

覆盖：seeds/轮次完整性、编码器指纹与共享 VAE 轨迹、ExStream 逐轮计数、
Base/stream/validation/test 索引隔离、通信字节守恒、云端步数。
任何失败都会在写出报告后以非零状态退出。
"""
import csv
import json
import os
import sys

import numpy as np
import torch

import _common as C
import _audit

ROOT = C.ROOT
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data import load_split
from vae_streaming.data.causal_stream import CausalStream

VARIANTS = ["dm_multi", "exstream", "kip",
            "direct_upload_no_base", "direct_upload_base",
            "full", "frozen_encoder", "no_alignment", "current_only",
            "m245", "m490", "m980"]
SHARED_VAE = ["dm_multi", "exstream", "kip", "full", "no_alignment",
              "current_only", "current_only_legacy", "m245", "m490", "m980"]
MAIN4 = ["dm_multi", "exstream", "kip", "direct_upload_base"]
NAME = {"dm_multi": "DM", "exstream": "ExStream", "kip": "KIP",
        "direct_upload_base": "Image upload"}


def _hashes(o):
    rs = [r for r in o["rounds"] if int(r.get("round", -1)) >= 0]
    return {int(r["round"]): r.get("encoder_sha1") for r in rs}


def _index_audit(ds):
    """重建切分并检查 base/stream/val/test 索引边界。"""
    n_total = 50000
    n_val = int(n_total * 0.02)
    perm = np.random.RandomState(42).permutation(n_total)
    val_orig = set(int(x) for x in perm[:n_val])
    train_orig = set(int(x) for x in perm[n_val:])
    stream = CausalStream(dataset=ds, initial_fraction=0.20,
                          num_rounds=80, seed=42, scenario="iid")
    _ = stream.base
    base = set(int(x) for x in stream.base_indices)
    rounds = [set(int(x) for x in idx) for idx in stream.round_indices]
    all_round = set().union(*rounds)
    n_train = len(stream.train_labels)
    out = {
        "train_val_disjoint": not (train_orig & val_orig),
        "split_union": (train_orig | val_orig) == set(range(n_total)),
        "base_stream_disjoint": not (base & all_round),
        "base_rounds_cover_train": (base | all_round) == set(range(n_train)),
        "rounds_disjoint": sum(len(x) for x in rounds) == len(all_round),
        "round_sizes": [len(x) for x in rounds],
        "n_base": len(base),
        "val_size": len(stream.val_labels),
        "test_size": len(stream.test_labels),
        "stream_sha1": stream.stream_indices_sha1(),
        "base_sha1": stream.base_indices_sha1(),
        "stream": stream,
    }
    return out


def main():
    report = {"checks": [], "failures": []}

    def check(name, ok, detail=""):
        report["checks"].append({"check": name, "ok": bool(ok),
                                 "detail": detail})
        if not ok:
            report["failures"].append({"check": name, "detail": detail})

    index = {}
    for ds in C.DATASETS:
        ia = _index_audit(ds)
        index[ds] = ia
        stream = ia["stream"]
        check(f"split_train_val_disjoint_{ds}", ia["train_val_disjoint"])
        check(f"split_union_{ds}", ia["split_union"])
        check(f"base_stream_disjoint_{ds}", ia["base_stream_disjoint"])
        check(f"base_rounds_cover_train_{ds}", ia["base_rounds_cover_train"])
        check(f"rounds_disjoint_{ds}", ia["rounds_disjoint"])
        check(f"val_size_{ds}", ia["val_size"] == 1000, str(ia["val_size"]))
        check(f"test_size_{ds}", ia["test_size"] == 10000, str(ia["test_size"]))
        check(f"n_base_{ds}", ia["n_base"] == (9800 if ds == "cifar10"
                                               else 9801), str(ia["n_base"]))
        # 测试集与训练/验证集来自不同张量；这里确认流对象持有的是官方
        # test split，且验证/测试不进入 base/rounds（上面的索引边界已证明）。
        split = load_split(ds, val_ratio=0.02, seed=42)
        check(f"test_tensor_equal_{ds}",
              stream.test_images.shape == split["test"][0].shape
              and torch.equal(stream.test_images, split["test"][0]))
        check(f"val_tensor_equal_{ds}",
              stream.val_images.shape == split["val"][0].shape
              and torch.equal(stream.val_images, split["val"][0]))

    # 1) 每组恰好 3 个 seed；每个 run 恰好 0..79；字段完整
    objects = {}
    for ds in C.DATASETS:
        ia = index[ds]
        ds_variants = list(VARIANTS)
        if ds == "cifar100":
            ds_variants.append("current_only_legacy")
        for route in ds_variants:
            found = []
            for seed in C.SEEDS:
                o = C.load_run(ds, route, seed)
                check(f"exists_{ds}_{route}_{seed}", o is not None)
                if o is None:
                    continue
                roots = [r for r in o["rounds"] if int(r.get("round", -1)) >= 0]
                check(f"n_rounds_{ds}_{route}_{seed}", len(roots) == 80,
                      f"n={len(roots)}")
                try:
                    _audit.validate_run(o, ds, route, seed)
                    objects[(ds, route, seed)] = o
                except Exception as exc:  # noqa: BLE001
                    check(f"validate_{ds}_{route}_{seed}", False, str(exc))
                found.append(seed)
                if ds in C.DATASETS:
                    check(f"stream_sha_{ds}_{route}_{seed}",
                          (o.get("stream") or {}).get(
                              "stream_indices_sha1") == ia["stream_sha1"],
                          str((o.get("stream") or {}).get(
                              "stream_indices_sha1")))
                    check(f"base_sha_{ds}_{route}_{seed}",
                          (o.get("stream") or {}).get(
                              "base_indices_sha1") == ia["base_sha1"])
                    check(f"round_sizes_{ds}_{route}_{seed}",
                          (o.get("stream") or {}).get("round_sizes")
                          == ia["round_sizes"])
            check(f"seeds_{ds}_{route}", found == list(C.SEEDS), str(found))

    # 2) 编码器指纹：非空、完整 80 轮；主方法与消融/预算共享 VAE 轨迹
    for ds in C.DATASETS:
        for seed in C.SEEDS:
            ref = None
            for route in SHARED_VAE:
                o = objects.get((ds, route, seed))
                if o is None:
                    continue
                h = _hashes(o)
                check(f"encoder_keys_{ds}_{route}_{seed}",
                      sorted(h) == list(range(80)),
                      f"n={len(h)}")
                check(f"encoder_nonempty_{ds}_{route}_{seed}",
                      all(bool(v) for v in h.values()))
                if ref is None:
                    ref = h
                else:
                    check(f"shared_vae_{ds}_{route}_{seed}", h == ref,
                          f"mismatch={sum(1 for t in ref if h.get(t) != ref[t])}")
            fr = objects.get((ds, "frozen_encoder", seed))
            if fr is not None:
                hf = _hashes(fr)
                check(f"frozen_encoder_constant_{ds}_{seed}",
                      len(set(hf.values())) == 1, f"n={len(set(hf.values()))}")
                if ref is not None:
                    check(f"frozen_encoder_initial_{ds}_{seed}",
                          hf.get(0) == ref.get(0))

    # 3) ExStream 每轮 counts_sum = 截至该轮的真实样本数
    for ds in C.DATASETS:
        for seed in C.SEEDS:
            o = objects.get((ds, "exstream", seed))
            if o is None:
                continue
            rs = [r for r in o["rounds"] if int(r["round"]) >= 0]
            seen = 0
            bad = []
            for r in rs:
                seen += int(r["n_current"])
                got = int((r.get("distill") or {}).get("counts_sum", -1))
                if got != seen:
                    bad.append((int(r["round"]), got, seen))
            check(f"exstream_counts_each_round_{ds}_{seed}", not bad,
                  f"bad={bad[:3]}")

    # 3b) 修复后的 C100 current_only：q>n 保留全部原始索引
    for seed in C.SEEDS:
        o = objects.get(("cifar100", "current_only", seed))
        if o is None:
            check(f"qfix_run_exists_{seed}", False)
            continue
        bad = []
        for r in [x for x in o["rounds"] if int(x["round"]) >= 0]:
            di = r.get("distill") or {}
            sel = di.get("selection") or {}
            n = int(r["n_current"])
            q = int(sel.get("n_slots", -1))
            if not sel:
                bad.append((int(r["round"]), "no_selection"))
                continue
            ok = (sel.get("ok") is True
                  and q == 490
                  and int(sel.get("n_available", -1)) == n
                  and int(sel.get("n_unique_selected", -1)) == n
                  and int(sel.get("n_extra", -1)) == max(0, q - n))
            if not ok:
                bad.append((int(r["round"]), sel))
        check(f"qfix_selection_each_round_{seed}", not bad,
              f"bad={bad[:2]}")

    # 4) 通信字节守恒、features/file 分列
    for (ds, route, seed), o in objects.items():
        try:
            ents = _audit.comm_entries(o)
            check(f"comm_rounds_{ds}_{route}_{seed}", len(ents) == 80)
        except Exception as exc:  # noqa: BLE001
            check(f"comm_bytes_{ds}_{route}_{seed}", False, str(exc))
            continue
        s = o["summary"]
        all_ent = o["communication"]["entries"]
        tot_f = sum(int((e.get("breakdown") or {}).get("features", 0))
                    for e in all_ent)
        tot_b = sum(int(e.get("file_bytes", 0)) for e in all_ent)
        check(f"features_le_theoretical_{ds}_{route}_{seed}",
              tot_f <= int(s["cumulative_upload_bytes"]))
        check(f"file_ge_theoretical_{ds}_{route}_{seed}",
              tot_b >= int(s["cumulative_upload_bytes"]))
        check(f"features_total_{ds}_{route}_{seed}",
              tot_f == C.run_metrics(o)["comm_features_bytes"])
        check(f"file_total_{ds}_{route}_{seed}",
              tot_b == C.run_metrics(o)["comm_file_bytes"])
        # 云端步数 = epochs × ceil(n_train/batch)，尾批必须参与
        cfg = o.get("config") or {}
        batch = int(cfg.get("cloud", {}).get("batch", 256))
        bad_steps = []
        for r in [x for x in o["rounds"] if int(x.get("round", -1)) >= 0]:
            ci = r.get("cloud") or {}
            n = int(ci.get("n_train", 0))
            ep = int(ci.get("epochs_per_round", 0) or 0)
            if n and ep and int(ci.get("steps", -1)) != \
                    ep * ((n + batch - 1) // batch):
                bad_steps.append(int(r["round"]))
        check(f"cloud_steps_tail_{ds}_{route}_{seed}", not bad_steps,
              f"bad={bad_steps[:3]}")

    # 5) 主表通信末端与逐 seed 累计完全一致
    main_path = os.path.join(C.OUT, "main", "main_results.csv")
    if os.path.exists(main_path):
        with open(main_path, newline="", encoding="utf-8") as f:
            main = {(r["dataset"], r["route"]): r for r in csv.DictReader(f)}
        for ds in C.DATASETS:
            for route in MAIN4:
                row = main.get((ds, route))
                if row is None:
                    check(f"main_comm_row_{ds}_{route}", False, "missing")
                    continue
                vals = [C.run_metrics(objects[(ds, route, s)])[
                    "comm_total_bytes"] / 1e6 for s in C.SEEDS]
                m, _ = C.mean_std(vals)
                got = float(row["comm_mb_mean"])
                check(f"main_comm_endpoint_{ds}_{route}",
                      abs(m - got) < 1e-9, f"{m} != {got}")

    # 6) 主协议隔离：VAE 不使用 Base 初始拟合/验证集选优
    for (ds, route, seed), o in objects.items():
        s = o["summary"]
        cfg = o.get("config") or {}
        if s.get("representation") == "vae":
            check(f"no_base_{ds}_{route}_{seed}",
                  cfg["cloud"].get("init_fit") is False
                  and s.get("initial_acc") is None
                  and int(s.get("initial_upload_bytes", 0)) == 0,
                  f"init_fit={cfg['cloud'].get('init_fit')}")
            check(f"no_val_selection_{ds}_{route}_{seed}",
                  cfg["cloud"].get("select_best_on_val") is False
                  and all((r.get("cloud") or {}).get("best_val_acc") is None
                          for r in o["rounds"]),
                  "select_best_on_val must be false")
        else:
            check(f"raw_val_logged_{ds}_{route}_{seed}",
                  all(r.get("val_acc") is not None
                      for r in o["rounds"]
                      if int(r.get("round", -1)) >= 0))
            check(f"raw_no_val_selection_{ds}_{route}_{seed}",
                  cfg["cloud"].get("select_best_on_val") is False)

    # 7) current_only C100 已知问题必须标记
    manifest_path = os.path.join(C.OUT, "manifest.csv")
    if os.path.exists(manifest_path):
        with open(manifest_path, newline="", encoding="utf-8") as f:
            man = list(csv.DictReader(f))
        check("manifest_rows", len(man) == 63, str(len(man)))
        check("manifest_status", all(r["status"] == "complete" for r in man))
        for r in man:
            check(f"manifest_raw_path_{r['run_id']}",
                  r["result_path"].startswith("paper_results/raw_runs/")
                  and os.path.exists(os.path.join(C.ROOT, r["result_path"])),
                  r["result_path"])
            check(f"manifest_version_{r['run_id']}",
                  r["experiment_version"] != ""
                  and r["export_version"] == "paper_export_v2")
            if (r["dataset"] == "cifar100"
                    and r["variant"] == "current_only_legacy"):
                check(f"legacy_issue_manifest_{r['seed']}",
                      bool(r.get("known_issue")), r.get("known_issue"))
            if (r["dataset"] == "cifar100"
                    and r["variant"] == "current_only"):
                check(f"qfix_tag_manifest_{r['seed']}",
                      "ablate_current_qfix" in r["result_path"],
                      r["result_path"])
                check(f"qfix_no_issue_manifest_{r['seed']}",
                      not r.get("known_issue"), r.get("known_issue"))
    else:
        check("manifest_exists", False)

    # 8) 逐轮长表：行数、分组、字段、轮次、累计字节
    long_path = os.path.join(C.OUT, "main", "rounds_long.csv")
    if os.path.exists(long_path):
        with open(long_path, newline="", encoding="utf-8") as f:
            lr = list(csv.DictReader(f))
        expected_groups = (len(VARIANTS) * len(C.DATASETS)
                           * len(C.SEEDS) + len(C.SEEDS))
        expected = expected_groups * 80
        check("rounds_long_rows", len(lr) == expected,
              f"{len(lr)} != {expected}")
        required = ["dataset", "method", "variant", "seed", "round", "acc",
                    "f1", "test_nll", "val_acc", "encoder_sha1",
                    "n_current", "n_replay", "encode_current",
                    "encode_anchors", "encode_replay", "encode_total",
                    "encode_init", "cloud_epochs", "cloud_steps",
                    "cloud_samples_seen", "cloud_samples_processed",
                    "base_epochs", "n_base", "init_fit",
                    "comm_theoretical_bytes", "comm_features_bytes",
                    "comm_file_bytes", "cum_theoretical_bytes"]
        check("rounds_long_fields",
              all(k in lr[0] for k in required),
              f"missing={[k for k in required if k not in lr[0]]}")
        groups = {}
        for r in lr:
            key = (r["dataset"], r["variant"], int(r["seed"]))
            groups.setdefault(key, []).append(r)
        check("rounds_long_groups", len(groups) == expected_groups,
              str(len(groups)))
        for key, rs in groups.items():
            rounds = sorted(int(x["round"]) for x in rs)
            check(f"rounds_long_rounds_{key}", rounds == list(range(80)))
            check(f"rounds_long_final_{key}",
                  any(int(x["round"]) == 79 for x in rs))
            for x in rs:
                check(f"encode_sum_{key}_{x['round']}",
                      int(x["encode_total"]) ==
                      int(x["encode_current"]) + int(x["encode_anchors"])
                      + int(x["encode_replay"]))
            # 末行累计字节 = 对应 run summary
            o = objects.get(key)
            if o is not None:
                last = max(rs, key=lambda x: int(x["round"]))
                check(f"rounds_long_cum_{key}",
                      int(last["cum_theoretical_bytes"]) ==
                      int(o["summary"]["cumulative_upload_bytes"]),
                      f"{last['cum_theoretical_bytes']} != "
                      f"{o['summary']['cumulative_upload_bytes']}")
                if o["summary"].get("representation") == "vae":
                    check(f"rounds_long_sha_{key}",
                          all(x["encoder_sha1"] for x in rs))
    else:
        check("rounds_long_exists", False)

    # 8b) 原始归档完整性：gzip 文件与解压 JSON 的 sha256/字节数
    idx_path = os.path.join(C.OUT, "raw_runs", "index.csv")
    if os.path.exists(idx_path):
        import gzip
        import hashlib
        with open(idx_path, newline="", encoding="utf-8") as f:
            idx = list(csv.DictReader(f))
        check("raw_index_rows", len(idx) == 63, str(len(idx)))
        check("raw_index_unique", len({r["run_id"] for r in idx}) == len(idx))
        if os.path.exists(manifest_path):
            check("raw_index_matches_manifest",
                  {r["run_id"] for r in idx} == {r["run_id"] for r in man})
        for r in idx:
            p = os.path.join(C.ROOT, r["raw_run_path"])
            if not os.path.exists(p):
                check(f"raw_exists_{r['run_id']}", False, p)
                continue
            with open(p, "rb") as f:
                packed = f.read()
            raw = gzip.decompress(packed)
            check(f"raw_file_sha_{r['run_id']}",
                  hashlib.sha256(packed).hexdigest() == r["sha256"])
            check(f"raw_json_sha_{r['run_id']}",
                  hashlib.sha256(raw).hexdigest() == r["json_sha256"])
            check(f"raw_sizes_{r['run_id']}",
                  len(packed) == int(r["size_bytes"])
                  and len(raw) == int(r["json_size_bytes"]))
    else:
        check("raw_index_exists", False)

    # 9) FLOPs 审计与小规模校验
    audit_path = os.path.join(C.OUT, "resources", "flops_audit.csv")
    if os.path.exists(audit_path):
        with open(audit_path, newline="", encoding="utf-8") as f:
            au = list(csv.DictReader(f))
        check("flops_audit_rows", len(au) == 100, str(len(au)))
        check("flops_audit_fields",
              all(k in au[0] for k in
                  ("dataset", "route", "stage", "old_flops", "new_flops",
                   "counting_method", "coverage", "correction_reason")))
        for r in au:
            check(f"flops_audit_nonneg_{r['dataset']}_{r['route']}_"
                  f"{r['stage']}", float(r["new_flops"]) >= 0)
        dm = [r for r in au if r["route"] == "dm_multi"
              and r["stage"] == "rep_update"]
        check("flops_audit_dm_changed",
              all(abs(float(r["old_flops"]) - float(r["new_flops"])) > 1e-6
                  for r in dm))
        kip = [r for r in au if r["route"] == "kip"
               and r["stage"] == "rep_update"]
        check("flops_audit_kip_changed",
              all(abs(float(r["old_flops"]) - float(r["new_flops"])) > 1e-6
                  for r in kip))
        ex = [r for r in au if r["route"] == "exstream"
              and r["stage"] == "rep_update"]
        check("flops_audit_exstream_coverage",
              all("cdist" in r["coverage"] for r in ex))
    else:
        check("flops_audit_exists", False)

    val_path = os.path.join(C.OUT, "resources", "flops_validation.csv")
    if os.path.exists(val_path):
        with open(val_path, newline="", encoding="utf-8") as f:
            fv = list(csv.DictReader(f))
        check("flops_validation_rows", len(fv) == 4, str(len(fv)))
        for r in fv:
            if r["relative_error_covered"] == "":
                continue
            check(f"flops_validation_covered_{r['operator']}",
                  float(r["relative_error_covered"]) < 0.05,
                  r["relative_error_covered"])
        kip = [r for r in fv if r["operator"] == "kip_step_fwd_bwd"]
        check("flops_validation_kip_supplement",
              bool(kip) and float(kip[0]["analytic_supplement_flops"]) > 0,
              str(kip))
        cd = [r for r in fv if r["operator"] == "exstream_class_merge_cdist"]
        check("flops_validation_cdist_supplement",
              bool(cd) and float(cd[0]["analytic_supplement_flops"]) > 0)
    else:
        check("flops_validation_exists", False)

    # 9b) KIP 分项与 ExStream 内存操作分列
    kip_path = os.path.join(C.OUT, "resources", "kip_flops_breakdown.csv")
    if os.path.exists(kip_path):
        with open(kip_path, newline="", encoding="utf-8") as f:
            kb = list(csv.DictReader(f))
        check("kip_breakdown_rows", len(kb) == 2, str(len(kb)))
        for r in kb:
            for k in ("pre_eval", "step", "post_eval", "bandwidth", "solve"):
                check(f"kip_breakdown_{r['dataset']}_{k}",
                      float(r[f"kip_{k}_flops_tflops_mean"]) >= 0)
            check(f"kip_breakdown_steps_{r['dataset']}",
                  float(r["steps_total_mean"]) == 1600,
                  r["steps_total_mean"])
    else:
        check("kip_breakdown_exists", False)
    ex_path = os.path.join(C.OUT, "resources", "exstream_memory_ops.csv")
    if os.path.exists(ex_path):
        with open(ex_path, newline="", encoding="utf-8") as f:
            ex = list(csv.DictReader(f))
        check("exstream_memory_rows", len(ex) == 6, str(len(ex)))
        check("exstream_memory_no_copy_flops",
              all(float(r["insert_flops"]) == 0.0 for r in ex))
        check("exstream_merge_flops_nonneg",
              all(float(r["merge_tflops"]) >= 0 for r in ex))
    else:
        check("exstream_memory_exists", False)

    # 10) 绘图只读审计后 CSV：不重新测量 FLOPs、不加载 CIFAR
    stages_path = os.path.join(C.OUT, "resources", "flops_stages.csv")
    if os.path.exists(stages_path):
        with open(stages_path, newline="", encoding="utf-8") as f:
            fs = list(csv.DictReader(f))
        check("flops_stages_rows", len(fs) == 100, str(len(fs)))
        check("flops_stages_positive",
              all(float(r["tflops_mean"]) >= 0 for r in fs))
    else:
        check("flops_stages_exists", False)
    fig_src = open(os.path.join(C.OUT, "scripts", "export_figures.py"),
                   encoding="utf-8").read()
    check("figures_no_flops_import", "import _flops" not in fig_src)
    check("figures_no_measure_units", "measure_units" not in fig_src)
    check("figures_no_stream_facts", "stream_facts" not in fig_src)
    check("figures_no_causalstream", "CausalStream" not in fig_src)
    check("fig5_no_inset", "inset_axes" not in fig_src)

    # 11) Fig.5 分组守恒：9 项 -> 4 组 -> Total
    gc_path = os.path.join(C.OUT, "resources", "grouped_compute.csv")
    fs_path = os.path.join(C.OUT, "resources", "flops_stages.csv")
    if os.path.exists(gc_path) and os.path.exists(fs_path):
        with open(gc_path, newline="", encoding="utf-8") as f:
            gc = list(csv.DictReader(f))
        with open(fs_path, newline="", encoding="utf-8") as f:
            fs = list(csv.DictReader(f))
        check("grouped_compute_rows", len(gc) == 90, str(len(gc)))
        fstage = {(r["dataset"], r["route"]): float(r["tflops_mean"])
                  for r in fs if r["stage"] == "total"}
        gmap = {(r["dataset"], r["route"], r["scope"], r["group_key"]):
                float(r["tflops_mean"]) for r in gc}
        for ds in C.DATASETS:
            for route in ("dm_multi", "exstream", "kip",
                          "direct_upload_no_base", "direct_upload_base"):
                full = sum(gmap[(ds, route, "full", k)]
                           for k in ("A", "B", "C", "D"))
                check(f"grouped_full_sum_{ds}_{route}",
                      abs(full - gmap[(ds, route, "full", "T")]) < 1e-9)
                check(f"grouped_full_total_{ds}_{route}",
                      abs(full - fstage[(ds, route)]) < 1e-9)
                online = sum(gmap[(ds, route, "online_excl_vae", k)]
                             for k in ("B", "C", "D"))
                check(f"grouped_online_sum_{ds}_{route}",
                      abs(online - gmap[
                          (ds, route, "online_excl_vae", "T")]) < 1e-9)
    else:
        check("grouped_compute_exists", False)

    # 11b) Fig.5 绘图数据：C10 两面板逐组求和 = 组内 Total；C100 行保留
    fig5_path = os.path.join(C.OUT, "figures", "data",
                             "fig5_staged_compute.csv")
    if os.path.exists(fig5_path):
        with open(fig5_path, newline="", encoding="utf-8") as f:
            f5 = list(csv.DictReader(f))
        check("fig5_rows", len(f5) == 2 * (4 * 5 + 3 * 4), str(len(f5)))
        check("fig5_c100_retained",
              any(r["dataset"] == "cifar100" for r in f5))
        f5map = {}
        for r in f5:
            key = (r["dataset"], r["method"], r["scope"], r["group_key"])
            f5map[key] = float(r["mean_tflops"])
        for route in MAIN4:
            keys = ("A", "B", "C", "D")
            got = sum(f5map[("cifar10", NAME[route], "full", k)]
                      for k in keys)
            total = f5map[("cifar10", NAME[route], "full", "T")]
            check(f"fig5_sum_{route}_full", abs(got - total) < 1e-9,
                  f"{got} != {total}")
        for route in ("dm_multi", "exstream", "kip"):
            keys = ("B", "C", "D")
            got = sum(f5map[("cifar10", NAME[route],
                             "online_excl_vae", k)] for k in keys)
            total = f5map[("cifar10", NAME[route],
                           "online_excl_vae", "T")]
            check(f"fig5_sum_{route}_online", abs(got - total) < 1e-9,
                  f"{got} != {total}")
    else:
        check("fig5_data_exists", False)

    # 12) Fig.7 逐点对应原始日志：80 轮、10 epoch、loss 有限
    fig7_path = os.path.join(C.OUT, "figures", "data",
                             "fig7_training_generalization.csv")
    if os.path.exists(fig7_path):
        with open(fig7_path, newline="", encoding="utf-8") as f:
            f7 = list(csv.DictReader(f))
        check("fig7_rows", len(f7) == 2 * 4 * 80, str(len(f7)))
        fmap = {(r["dataset"], r["method"], int(r["round"])): r
                for r in f7}
        for ds in C.DATASETS:
            for route in MAIN4:
                for seed in C.SEEDS:
                    o = objects[(ds, route, seed)]
                    rr = {int(x["round"]): x for x in o["rounds"]
                          if int(x.get("round", -1)) >= 0}
                    for t, r in rr.items():
                        pe = r.get("per_epoch")
                        check(f"fig7_epochs_{ds}_{route}_{seed}_{t}",
                              isinstance(pe, list) and len(pe) == 10)
                        check(f"fig7_finite_{ds}_{route}_{seed}_{t}",
                              np.isfinite(float(pe[-1]["train_loss"]))
                              and np.isfinite(float(r["test_loss"])))
                for t in (0, 79):
                    tr = np.mean([
                        {int(x["round"]): x for x in objects[
                            (ds, route, s)]["rounds"]
                         if int(x.get("round", -1)) >= 0}[t][
                            "per_epoch"][-1]["train_loss"]
                        for s in C.SEEDS])
                    te = np.mean([
                        {int(x["round"]): x for x in objects[
                            (ds, route, s)]["rounds"]
                         if int(x.get("round", -1)) >= 0}[t]["test_loss"]
                        for s in C.SEEDS])
                    row = fmap[(ds, NAME[route], t)]
                    check(f"fig7_train_mean_{ds}_{route}_{t}",
                          abs(tr - float(row["train_ce_mean"])) < 1e-6,
                          f"{tr} != {row['train_ce_mean']}")
                    check(f"fig7_test_mean_{ds}_{route}_{t}",
                          abs(te - float(row["test_nll_mean"])) < 1e-6,
                          f"{te} != {row['test_nll_mean']}")
    else:
        check("fig7_data_exists", False)

    # 13) Fig.4 绘图数据终点 = 通信表累计
    fig4_path = os.path.join(C.OUT, "figures", "data",
                             "fig4_cumulative_communication.csv")
    if os.path.exists(fig4_path):
        with open(fig4_path, newline="", encoding="utf-8") as f:
            f4 = list(csv.DictReader(f))
        name_route = {v: k for k, v in NAME.items()}
        for r in f4:
            if int(r["completed_rounds"]) != 80:
                continue
            route = name_route[r["method"]]
            o = objects[(r["dataset"], route, int(r["seed"]))]
            want = C.run_metrics(o)["comm_total_bytes"] / 1e6
            check(f"fig4_endpoint_{r['dataset']}_{route}_{r['seed']}",
                  abs(float(r["cumulative_mb"]) - want) < 1e-9,
                  f"{r['cumulative_mb']} != {want}")
    else:
        check("fig4_data_exists", False)

    # 14) 图 PDF：Fig.3 为 7.14 in 双栏宽，其余单栏图 3.5 in；
    #     字体已嵌入且为 Times New Roman 或 STIXGeneral
    fig_names = ["fig1_main_online_accuracy", "fig2_ablation_curves",
                 "fig3_alignment", "fig4_cumulative_communication",
                 "fig5_staged_compute", "fig6_budget_tradeoff",
                 "fig7_training_generalization"]
    try:
        from pypdf import PdfReader
    except ImportError:
        check("pdf_font_tool_available", False, "pypdf 未安装")
        PdfReader = None
    if PdfReader is not None:
        for nm in fig_names:
            path = os.path.join(C.OUT, "figures", nm + ".pdf")
            check(f"pdf_exists_{nm}", os.path.exists(path))
            if not os.path.exists(path):
                continue
            reader = PdfReader(path)
            width_in = float(reader.pages[0].mediabox.width) / 72.0
            width_expect = 7.14 if nm == "fig3_alignment" else 3.5
            check(f"pdf_width_{nm}", abs(width_in - width_expect) < 0.02,
                  f"{width_in:.3f} in (expect {width_expect})")
            fonts = []
            for page in reader.pages:
                res = page.get("/Resources")
                if res is None:
                    continue
                fdict = res.get("/Font")
                if fdict is None:
                    continue
                for _, ref in fdict.items():
                    stack = [ref.get_object()]
                    while stack:
                        cur = stack.pop()
                        fonts.append(cur)
                        desc = cur.get("/DescendantFonts")
                        if desc:
                            stack.extend(x.get_object() for x in desc)
            base_names, embedded, has_desc, type3 = set(), True, False, False
            for f in fonts:
                base = f.get("/BaseFont")
                if base:
                    base_names.add(str(base))
                if f.get("/Subtype") == "/Type3":
                    type3 = True
                desc = f.get("/FontDescriptor")
                if desc is not None:
                    has_desc = True
                    desc = desc.get_object()
                    if not any(k in desc for k in
                               ("/FontFile", "/FontFile2", "/FontFile3")):
                        embedded = False
            check(f"pdf_fonts_embedded_{nm}",
                  has_desc and embedded and not type3, f"{sorted(base_names)}")
            families = {("Times" if "Times" in x else "STIX")
                        for x in base_names
                        if ("Times" in x or "STIX" in x)}
            check(f"pdf_fonts_expected_{nm}",
                  bool(base_names)
                  and all(("Times" in x or "STIX" in x) for x in base_names)
                  and len(families) == 1,
                  f"{sorted(base_names)}")

    report["n_checks"] = len(report["checks"])
    report["n_failures"] = len(report["failures"])
    out = os.path.join(C.OUT, "verification_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"checks={report['n_checks']} failures={report['n_failures']}")
    for x in report["failures"][:20]:
        print("FAIL", x)
    if report["failures"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
