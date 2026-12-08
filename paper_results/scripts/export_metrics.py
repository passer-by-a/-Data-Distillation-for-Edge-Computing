"""生成论文表格、manifest、对齐诊断与资源统计（CSV / JSON / LaTeX）。"""
import csv
import hashlib
import json
import os
import subprocess

import numpy as np

import _common as C
import _flops as F
import _audit

MAIN_ROUTES = ["dm_multi", "exstream", "kip",
               "direct_upload_no_base", "direct_upload_base"]
# 论文主表/主文图只展示 Direct + Base；无 Base 直传仅保留在历史资源中。
DISPLAY_ROUTES = ["dm_multi", "exstream", "kip", "direct_upload_base"]
ABLATIONS = ["full", "frozen_encoder", "no_alignment", "current_only"]
BUDGETS = [("245", "m245"), ("490", "m490"), ("980", "m980")]
EXPORT_VERSION = "paper_export_v2"
EXPERIMENT_NEW_VERSION = "paper_run_2026-12-07"
EXPERIMENT_NEW_COMMIT = "6f622bf"
EXPERIMENT_NEW_PATCH = (
    "paper_results/patches/experiment_code_6f622bf_to_e696d96.patch")
EXPERIMENT_QFIX_VERSION = "paper_run_2026-12-08_qfix"
EXPERIMENT_QFIX_COMMIT = "40ab2de"
EXPERIMENT_QFIX_PATCH = (
    "paper_results/patches/current_only_selection_diagnostics.patch")
EXPERIMENT_PRE_QFIX_VERSION = "paper_run_2026-12-07_pre_qfix"
LEGACY_ROUTES = {"dm_multi", "kip", "full", "m490"}


def _experiment_meta(route):
    if route == "current_only":
        return {"experiment_version": EXPERIMENT_QFIX_VERSION,
                "experiment_commit": EXPERIMENT_QFIX_COMMIT,
                "experiment_dirty": "true",
                "experiment_patch": EXPERIMENT_QFIX_PATCH,
                "experiment_note": "使用修复后的 _pick_current_indices；"
                                   "selection 诊断不影响训练"}
    if route == "current_only_legacy":
        return {"experiment_version": EXPERIMENT_PRE_QFIX_VERSION,
                "experiment_commit": EXPERIMENT_NEW_COMMIT,
                "experiment_dirty": "true",
                "experiment_patch": EXPERIMENT_NEW_PATCH,
                "experiment_note": "修复前 q>n 选样；仅作旧结果归档，"
                                   "不进入修正后的消融表/Fig.2"}
    if route in LEGACY_ROUTES:
        return {"experiment_version": "legacy_unknown",
                "experiment_commit": "",
                "experiment_dirty": "",
                "experiment_patch": "",
                "experiment_note": "早于 paper_results 打包；精确工作区状态未记录"}
    return {"experiment_version": EXPERIMENT_NEW_VERSION,
            "experiment_commit": EXPERIMENT_NEW_COMMIT,
            "experiment_dirty": "true",
            "experiment_patch": EXPERIMENT_NEW_PATCH,
            "experiment_note": "与 e696d96 训练代码一致；dirty 补丁可恢复"}


def _scripts_sha1():
    import glob
    h = hashlib.sha1()
    for p in sorted(glob.glob(os.path.join(C.OUT, "scripts", "*.py"))):
        h.update(os.path.basename(p).encode())
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]


def _repo_git():
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=C.ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=C.ROOT, text=True).strip())
        diff = subprocess.check_output(["git", "diff"], cwd=C.ROOT)
        return commit, dirty, hashlib.sha1(diff).hexdigest()[:12]
    except Exception:
        return "unknown", True, "unknown"


def _sha1_json(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True,
                                   ensure_ascii=False).encode()).hexdigest()[:12]


def _write_csv(path, rows, fields=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            f.write("")
        return
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def _flatten(rows):
    """CSV 中把 (mean, std) 展开为 *_mean / *_std 两列。"""
    out = []
    for r in rows:
        f = {}
        for k, v in r.items():
            if isinstance(v, tuple) and len(v) == 2:
                f[f"{k}_mean"], f[f"{k}_std"] = v
            elif isinstance(v, list):
                f[k] = json.dumps(v)
            else:
                f[k] = v
        out.append(f)
    return out


def _ms(vals):
    return C.mean_std(vals)


def _fmt(m, s, nd=2):
    if m is None:
        return "—"
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def _fmt_tex(m, s, nd=2):
    if m is None:
        return "—"
    return f"${m:.{nd}f}_{{\\pm {s:.{nd}f}}}$"


def _tex_table(caption, label, header, rows):
    lines = ["\\begin{table}[t]", "\\centering", "\\small",
             f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\begin{tabular}{" + "l" + "c" * (len(header) - 1) + "}",
             "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    lines += [" & ".join(map(str, r)) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def collect_runs(units):
    """返回 (per_seed_rows, objects, flops_by_key, manifest_rows, details)。"""
    rows, objs, flops, details = [], {}, {}, []
    commit, dirty, diff_sha = _repo_git()
    variants = []
    for r in MAIN_ROUTES:
        variants.append(("main", r, r))
    for r in ABLATIONS:
        variants.append(("ablation", r, r))
    for label, r in BUDGETS:
        variants.append(("budget", r, r))
    seen_run_ids = {}
    for ds in C.DATASETS:
        ds_variants = list(variants)
        if ds == "cifar100":
            # 旧 q>n 选样结果仅归档，不进入修正后的消融表/Fig.2
            ds_variants.append(
                ("legacy", "current_only_legacy", "current_only_legacy"))
        for kind, route, role in ds_variants:
            for seed in C.SEEDS:
                o = C.load_run(ds, route, seed)
                if o is None:
                    raise FileNotFoundError(
                        f"缺少 run: {ds}/{route}/seed{seed}")
                _audit.validate_run(o, ds, route, seed)
                path = C.run_path(ds, route, seed)
                m = C.run_metrics(o)
                m["path"] = os.path.relpath(path, C.ROOT)
                m["route_key"] = route
                m["kind"] = kind
                m["run_id"] = f"{ds}_{route}_seed{seed}"
                m.update(_experiment_meta(route))
                # FLOPs：detail 保留 DM 填充行数/有效代表数、ExStream
                # 插入合并数、KIP support/target 等可复核计数。
                detail = {}
                f = (F.flops_raw(o, units, detail)
                     if route in ("direct_upload_no_base", "direct_upload_base")
                     else F.flops_vae(o, units, detail))
                detail.update({
                    "run_id": m["run_id"], "path": m["path"],
                    "seed": seed, "kind": kind})
                details.append(detail)
                for k, v in f.items():
                    m[f"flops_{k}_t"] = v / 1e12
                m["complete"] = C.is_complete(o)
                m["known_issue"] = (
                    "C100 current_only r79 used pre-fix q>n resampling; "
                    "archived only; superseded by ablate_current_qfix"
                    if (ds == "cifar100"
                        and route == "current_only_legacy")
                    else "")
                m["export_commit"] = commit
                m["export_worktree_dirty"] = dirty
                m["export_diff_sha1"] = diff_sha
                rows.append(m)
                objs[(ds, route, seed)] = o
                flops[(ds, route, seed)] = f
                # 同一物理 run 可能被多个角色复用（full / M=490），
                # manifest 以结果路径去重并合并 roles。
                key = m["path"]
                if key in seen_run_ids:
                    seen_run_ids[key]["roles"] += f",{kind}:{role}"
                else:
                    rec = dict(m)
                    rec["roles"] = f"{kind}:{role}"
                    seen_run_ids[key] = rec
    return rows, objs, flops, seen_run_ids, details


def write_manifest(per_run, units):
    commit, dirty, diff_sha = _repo_git()
    rows = []
    for _, m in sorted(per_run.items(), key=lambda kv: kv[1]["run_id"]):
        rid = m["run_id"]
        cfg = m.get("config") or {}
        rows.append({
            "run_id": rid,
            "roles": m["roles"],
            "dataset": m["dataset"],
            "representation": m["representation"],
            "method": m["route"],
            "variant": m["route_key"],
            "seed": m["seed"],
            "experiment_version": m.get("experiment_version"),
            "experiment_commit": m.get("experiment_commit"),
            "experiment_dirty": m.get("experiment_dirty"),
            "experiment_patch": m.get("experiment_patch"),
            "experiment_note": m.get("experiment_note"),
            "export_version": EXPORT_VERSION,
            "export_commit": commit,
            "export_worktree_dirty": dirty,
            "export_scripts_sha1": _scripts_sha1(),
            "config_sha1": _sha1_json(cfg),
            "config_path": f"configs/main/{m['dataset']}.yaml",
            "stream_id": m["stream_sha1"],
            "start_round": 0 if m["n_rounds"] else None,
            "end_round": (m["n_rounds"] - 1) if m["n_rounds"] else None,
            "num_rounds": m["n_rounds"],
            "status": "complete" if m["complete"] else "incomplete",
            "known_issue": m.get("known_issue", ""),
            "result_path": m["path"],
            "wall_sec": m["wall_sec"],
        })
        eff = os.path.join(C.OUT, "configs", "effective", f"{rid}.json")
        _write_json(eff, cfg)
    _write_csv(os.path.join(C.OUT, "manifest.csv"), rows)
    _write_json(os.path.join(C.OUT, "manifest.json"), rows)
    return rows


def main_table(rows):
    out = []
    for ds in C.DATASETS:
        for route in DISPLAY_ROUTES:
            rr = [r for r in rows if r["dataset"] == ds and
                  r["route_key"] == route and r["kind"] == "main"]
            if not rr:
                out.append({"dataset": ds, "route": route, "n": 0})
                continue
            g = lambda k: _ms([r.get(k) for r in rr])
            rec = {"dataset": ds, "route": route, "n": len(rr),
                   "initial_acc": _ms([r.get("initial_acc") for r in rr
                                       if r.get("initial_acc") is not None]),
                   "online_avg": g("online_avg"),
                   "final_acc": g("final_acc"),
                   "final_f1": g("final_f1"),
                   "final_nll": g("final_nll"),
                   "final_val_acc": g("final_val_acc"),
                   "comm_mb": _ms([r["comm_total_bytes"] / 1e6 for r in rr]),
                   "comm_app_message_mb": _ms([
                       r["comm_total_bytes"] / 1e6 for r in rr]),
                   "init_mb": _ms([r["comm_initial_bytes"] / 1e6 for r in rr]),
                   "init_app_message_mb": _ms([
                       r["comm_initial_bytes"] / 1e6 for r in rr]),
                   "comm_features_mb": _ms([
                       r["comm_features_bytes"] / 1e6 for r in rr]),
                   "comm_file_mb": _ms([
                       r["comm_file_bytes"] / 1e6 for r in rr]),
                   "total_tflops": g("flops_total_t"),
                   "online_tflops": _ms([
                       r["flops_total_t"] - r["flops_base_model_t"]
                       - r["flops_cloud_init_fit_t"]
                       - r["flops_init_encode_t"]
                       - r["flops_init_rep_build_t"] for r in rr]),
                   "wall_sec": g("wall_sec"),
                   "peak_gb": g("peak_gpu_gb")}
            out.append(rec)
    return out


def ablation_table(rows):
    out = []
    for ds in C.DATASETS:
        full = {r["seed"]: r for r in rows if r["dataset"] == ds
                and r["route_key"] == "full" and r["kind"] == "ablation"}
        for route in ABLATIONS:
            rr = {r["seed"]: r for r in rows if r["dataset"] == ds
                  and r["route_key"] == route and r["kind"] == "ablation"}
            if not rr:
                out.append({"dataset": ds, "group": route, "n": 0})
                continue
            seeds = sorted(set(rr) & set(full))
            rec = {"dataset": ds, "group": route, "n": len(rr)}
            if route == "current_only" and ds == "cifar10":
                rec["source_tag"] = C.TAGS["current_only_legacy"]
            else:
                rec["source_tag"] = C.TAGS[route]
            rec["known_issue"] = ""
            for key in ("online_avg", "final_acc", "final_f1", "final_nll"):
                m, s = _ms([rr[x].get(key) for x in rr])
                rec[f"{key}_mean"], rec[f"{key}_std"] = m, s
                dm, ds_, n = C.paired_diff(
                    [rr[x].get(key) for x in seeds],
                    [full[x].get(key) for x in seeds])
                rec[f"delta_{key}_mean"] = dm
                rec[f"delta_{key}_std"] = ds_
                rec["paired_n"] = n
            out.append(rec)
    return out


def budget_table(rows):
    out = []
    for ds in C.DATASETS:
        for label, route in BUDGETS:
            rr = [r for r in rows if r["dataset"] == ds
                  and r["route_key"] == route and r["kind"] == "budget"]
            if not rr:
                out.append({"dataset": ds, "budget": label, "n": 0})
                continue
            g = lambda k: _ms([r.get(k) for r in rr])
            out.append({
                "dataset": ds, "budget": int(label), "n": len(rr),
                "n_reps": _ms([(r.get("config") or {}).get(
                    "memory", {}).get("representative_budget") for r in rr]),
                "online_avg": g("online_avg"),
                "final_acc": g("final_acc"),
                "final_f1": g("final_f1"),
                "final_nll": g("final_nll"),
                "comm_mb": _ms([r["comm_total_bytes"] / 1e6 for r in rr]),
                "comm_app_message_mb": _ms([
                    r["comm_total_bytes"] / 1e6 for r in rr]),
                "total_steps": _ms([r["total_steps"] for r in rr]),
                "cloud_samples": _ms([r["total_cloud_samples"] for r in rr]),
                "total_tflops": g("flops_total_t"),
                "cloud_sec": g("cloud_sec"),
                "peak_gb": g("peak_gpu_gb"),
            })
    return out


def resource_table(rows):
    out = []
    routes = DISPLAY_ROUTES
    for ds in C.DATASETS:
        for route in routes:
            rr = [r for r in rows if r["dataset"] == ds
                  and r["route_key"] == route and r["kind"] == "main"]
            if not rr:
                continue
            g = lambda k: _ms([r.get(k) for r in rr])
            rec = {"dataset": ds, "route": route, "n": len(rr)}
            for k in ("flops_base_model_t", "flops_init_encode_t",
                      "flops_init_rep_build_t", "flops_cloud_init_fit_t",
                      "flops_online_vae_train_t", "flops_online_encode_t",
                      "flops_alignment_t", "flops_rep_update_t",
                      "flops_online_cloud_t", "flops_total_t"):
                rec[k] = g(k)
            rec["init_tflops"] = _ms([
                r["flops_base_model_t"] + r["flops_cloud_init_fit_t"]
                + r["flops_init_encode_t"] + r["flops_init_rep_build_t"]
                for r in rr])
            rec["online_tflops"] = _ms([
                r["flops_total_t"] - r["flops_base_model_t"]
                - r["flops_cloud_init_fit_t"] - r["flops_init_encode_t"]
                - r["flops_init_rep_build_t"] for r in rr])
            rec["init_mb"] = _ms([r["comm_initial_bytes"] / 1e6 for r in rr])
            rec["online_mb"] = _ms([r["comm_online_bytes"] / 1e6 for r in rr])
            rec["init_app_message_mb"] = rec["init_mb"]
            rec["online_app_message_mb"] = rec["online_mb"]
            rec["features_mb"] = _ms([
                r["comm_features_bytes"] / 1e6 for r in rr])
            rec["file_mb"] = _ms([r["comm_file_bytes"] / 1e6 for r in rr])
            rec["init_features_mb"] = _ms([
                r["comm_initial_features_bytes"] / 1e6 for r in rr])
            rec["init_file_mb"] = _ms([
                r["comm_initial_file_bytes"] / 1e6 for r in rr])
            rec["base_sec"] = g("edge_base_sec")
            rec["edge_online_sec"] = g("edge_online_sec")
            rec["cloud_sec"] = g("cloud_sec")
            rec["wall_sec"] = g("wall_sec")
            rec["peak_gb"] = g("peak_gpu_gb")
            rec["total_steps"] = g("total_steps")
            rec["cloud_samples"] = g("total_cloud_samples")
            out.append(rec)
    return out


def alignment_tables(objs):
    diag, diffs, summary = [], [], []
    for ds in C.DATASETS:
        full = {}
        noalign = {}
        for seed in C.SEEDS:
            of = C.load_run(ds, "full", seed)
            on = C.load_run(ds, "no_alignment", seed)
            if of is None or on is None:
                raise FileNotFoundError(
                    f"对齐诊断缺少 run: {ds}/seed{seed}")
            full[seed] = of
            noalign[seed] = on
        for seed, o in full.items():
            for r in o["rounds"]:
                if int(r.get("round", -1)) < 0:
                    continue
                al = r.get("alignment") or {}
                if not r.get("vae_updated"):
                    continue
                diag.append({
                    "dataset": ds, "seed": seed,
                    "round": int(r["round"]),
                    "encoder_version": r.get("encoder_version"),
                    "n_anchors": al.get("n_anchors"),
                    "n_fit": al.get("n_fit"),
                    "n_heldout": al.get("n_heldout"),
                    "n_classes_center_fit": al.get("n_classes_center_fit"),
                    "n_classes_center_heldout":
                        al.get("n_classes_center_heldout"),
                    "heldout_mse_before": al.get("no_align_heldout_mse"),
                    "heldout_mse_after": al.get("heldout_mse"),
                    "relative_err_before": al.get("no_align_relative_err"),
                    "relative_err_after": al.get("relative_err"),
                    "improvement": al.get("improvement_heldout"),
                    "clamped_frac": al.get("clamped_frac"),
                    "class_center_before": al.get(
                        "no_align_class_center_err"),
                    "class_center_after": al.get("class_center_err"),
                })
                if seed in noalign:
                    rn = next((x for x in noalign[seed]["rounds"]
                               if int(x.get("round", -1)) ==
                               int(r["round"])), None)
                    if rn is not None:
                        diffs.append({
                            "dataset": ds, "seed": seed,
                            "round": int(r["round"]),
                            "encoder_update": True,
                            "acc_full": float(r["acc"]),
                            "acc_no_alignment": float(rn["acc"]),
                            "delta_acc": float(r["acc"]) - float(rn["acc"]),
                        })
        # 汇总：每个 update round 的 heldout 前后误差（跨 seed 均值）
        by_round = {}
        for d in diag:
            if d["dataset"] != ds:
                continue
            by_round.setdefault(d["round"], []).append(d)
        for rd, items in sorted(by_round.items()):
            summary.append({
                "dataset": ds, "round": rd,
                "n_seeds": len(items),
                "heldout_before_mean": float(np.mean(
                    [x["heldout_mse_before"] for x in items])),
                "heldout_after_mean": float(np.mean(
                    [x["heldout_mse_after"] for x in items])),
                "relative_before_mean": float(np.mean(
                    [x["relative_err_before"] for x in items])),
                "relative_after_mean": float(np.mean(
                    [x["relative_err_after"] for x in items])),
                "clamped_frac_mean": float(np.mean(
                    [x["clamped_frac"] for x in items])),
            })
    return diag, diffs, summary


def write_tex_tables(main, abl, bud, res):
    out = []
    # main
    rows = []
    for r in main:
        if not r.get("n"):
            continue
        rows.append([
            r["dataset"].replace("cifar", "CIFAR-"),
            C.LABELS.get(r["route"], r["route"]), r["n"],
            _fmt_tex(*r["initial_acc"]) if r["initial_acc"][0] is not None
            else "—",
            _fmt_tex(*r["online_avg"]), _fmt_tex(*r["final_acc"]),
            _fmt_tex(*r["final_f1"]), _fmt_tex(*r["final_nll"]),
            _fmt_tex(*r["comm_mb"], 1)])
    out.append(_tex_table(
        "Main results (mean $\\pm$ sample std over 3 seeds). "
        "NLL is the final-round test cross-entropy. Upload is the "
        "cumulative application-message content size (theoretical "
        "serialization, MB $=10^6$ bytes), including the Base upload "
        "where applicable.",
        "tab:main",
        ["Dataset", "Route", "Seeds", "Initial acc.", "Online acc.",
         "Final acc.", "Final macro-F1", "Final NLL", "App. message (MB)"],
        rows))
    # ablation
    rows = []
    for r in abl:
        if not r.get("n"):
            continue
        rows.append([
            r["dataset"].replace("cifar", "CIFAR-"), r["group"], r["n"],
            _fmt_tex(r.get("online_avg_mean"), r.get("online_avg_std", 0)),
            _fmt_tex(r.get("final_acc_mean"), r.get("final_acc_std", 0)),
            _fmt_tex(r.get("delta_online_avg_mean"),
                     r.get("delta_online_avg_std", 0)),
            _fmt_tex(r.get("delta_final_acc_mean"),
                     r.get("delta_final_acc_std", 0))])
    out.append(_tex_table(
        "Mechanism ablations for VAE + DM-Multi. Deltas are seed-paired "
        "differences against full. current_only denotes Current-batch "
        "representatives (it keeps VAE replay and rebuilds the representative "
        "set with current-batch class quotas). CIFAR-100 current_only uses the "
        "q>n-fixed ablate_current_qfix tag; the pre-fix result is archived in "
        "current_only_legacy_c100.csv and manifest.csv.",
        "tab:ablation",
        ["Dataset", "Group", "Seeds", "Online acc.", "Final acc.",
         "$\\Delta$ online", "$\\Delta$ final"], rows))
    # budget
    rows = []
    for r in bud:
        if not r.get("n"):
            continue
        rows.append([
            r["dataset"].replace("cifar", "CIFAR-"), int(r["n_reps"][0]),
            _fmt_tex(*r["online_avg"]), _fmt_tex(*r["final_acc"]),
            _fmt_tex(*r["comm_mb"], 1),
            _fmt_tex(*r["total_tflops"], 1)])
    out.append(_tex_table(
        "Representative budget trade-off (VAE + DM-Multi). Epochs per round "
        "are fixed at 10, so cloud update steps differ across budgets "
        "(800/1600/3200); this is not a fixed-compute comparison.",
        "tab:budget",
        ["Dataset", "$M$", "Online acc.", "Final acc.",
         "App. message (MB)", "Total TFLOPs"], rows))
    # resource
    rows = []
    for r in res:
        rows.append([
            r["dataset"].replace("cifar", "CIFAR-"),
            C.LABELS.get(r["route"], r["route"]),
            _fmt_tex(*r["init_tflops"], 0),
            _fmt_tex(*r["online_tflops"], 1),
            _fmt_tex(*r["init_mb"], 1),
            _fmt_tex(*r["online_mb"], 1),
            _fmt_tex(*r["base_sec"], 0),
            _fmt_tex(*r["edge_online_sec"], 0),
            _fmt_tex(*r["cloud_sec"], 0),
            _fmt_tex(*r["wall_sec"], 0),
            _fmt_tex(*r["peak_gb"], 2)])
    out.append(_tex_table(
        "Initialization vs online cost (measured wall-clock on one RTX 4090 D; "
        "new ablation/budget runs shared the GPU and are indicative). "
        "Init TFLOPs includes Base training, initial encoding, KMeans "
        "representative construction and cloud initial fitting. "
        "Upload is application-message content bytes (theoretical), "
        "MB $=10^6$; the Base upload is included in Init MB. "
        "Features-only and actual NPZ file bytes are reported separately "
        "in the CSV. Base/Edge/Cloud are stage seconds from the run logs; "
        "Base=0 means the initial VAE cache was reused (FLOPs still counts "
        "the 30-epoch Base training).",
        "tab:resource",
        ["Dataset", "Route", "Init TFLOPs", "Online TFLOPs",
         "Init MB", "Online MB", "Base s", "Edge s", "Cloud s",
         "Wall s", "Peak GB"], rows))
    path = os.path.join(C.OUT, "tables", "paper_tables.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def _read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_flops_audit(rows, details):
    """old（v1 资源表）vs new 分阶段 FLOPs；旧文件先归档。"""
    old_path = os.path.join(C.OUT, "resources", "resource_costs.csv")
    archive = os.path.join(C.OUT, "resources", "resource_costs_v1.csv")
    if os.path.exists(old_path) and not os.path.exists(archive):
        import shutil
        shutil.copyfile(old_path, archive)
    old = {(r["dataset"], r["route"]): r for r in _read_csv(archive)}
    if not old:
        raise FileNotFoundError(
            "缺少 resources/resource_costs_v1.csv，无法生成 old/new 审计")
    # 防止把新版资源表误当成 v1 归档：抽查 DM 的旧 rep/encode 值。
    probe = old[("cifar10", "dm_multi")]
    if (abs(float(probe["flops_rep_update_t_mean"]) - 62.15039975424) > 1e-6
            or abs(float(probe["flops_online_encode_t_mean"])
                   - 20.2499719168) > 1e-6):
        raise ValueError(
            "resource_costs_v1.csv 不是预期的 v1 资源表；"
            "请从 e696d96 重新导出归档")
    dmap = {d["run_id"]: d for d in details if d["kind"] == "main"}
    route_method = {
        "dm_multi": "operator+analytic: DM random MLP",
        "exstream": "analytic: ExStream cdist/merge",
        "kip": "analytic: KIP kernel/solve/backward",
        "direct_upload_no_base": "operator: raw ResNet",
        "direct_upload_base": "operator: raw ResNet + Base",
    }
    coverage = {
        "base_model": "VAE/ResNet conv+matmul counted; BN/ReLU/exp not "
                      "counted (<1%)",
        "init_encode": "encoder conv+matmul counted; normalization not "
                       "counted (<0.1%)",
        "init_rep_build": "KMeans distance+center update; max_iter=100 "
                          "upper bound (actual iteration count not logged)",
        "cloud_init_fit": "MLP matmul counted; BN/ReLU not counted (<1%)",
        "online_vae_train": "VAE fwd+bwd matmul/conv counted; elementwise "
                            "loss ops not counted (<1%)",
        "online_encode": "encoder fwd conv+matmul counted",
        "alignment": "two encoder passes counted; affine fit is analytic "
                     "elementwise (20 FLOPs/anchor/dim)",
        "rep_update": None,  # route-specific
        "online_cloud": "cloud net fwd+bwd conv/matmul counted",
        "total": "sum of the stages above",
    }
    reason = {
        "base_model": "CIFAR-10/CIFAR-100 VAE measured separately; count "
                      "unchanged",
        "init_encode": "v1 folded initialization encoding into "
                       "online_encode",
        "init_rep_build": "v1 did not count KMeans initial representative "
                          "construction",
        "cloud_init_fit": "main protocol init_fit=false; unchanged",
        "online_vae_train": "unchanged: n_ce_labeled = steps × batch",
        "online_encode": "replay uses reconstructed pre-round replay length, "
                         "not n_replay − n_current; init encoding split out",
        "alignment": "encoding count unchanged; fit term made explicit",
        "rep_update": None,
        "online_cloud": "unchanged: n_train × epochs_per_round",
        "total": "recomputed from corrected stages",
    }
    rep_detail = {
        "dm_multi": ("DM: removed duplicated dm_fwd (dm_in_fb already "
                     "includes forward + input backward); use actual "
                     "C×qmax padded rows instead of budget"),
        "exstream": ("actual integer class quotas and logged n_inserted/"
                     "n_merged; per-class insert/merge events reconstructed; "
                     "r0 initialization not counted as a regular insertion; "
                     "KMeans build listed separately"),
        "kip": ("pre/post _terms each include linalg.solve; per-step count "
                "uses actual n_done; bandwidth uses configured cap and "
                "actual _stride_sample rows; linalg.solve is an analytic "
                "supplement"),
        "direct_upload_no_base": "raw route has no encoder; pixel operations "
                                 "not counted",
        "direct_upload_base": "raw route has no encoder; pixel operations "
                              "not counted",
    }
    rep_cov = {
        "dm_multi": "MLP matmul/input-grad counted; elementwise mean/anchor "
                    "not counted (<0.2%)",
        "exstream": "FLOPs only for cdist matrix multiply, square and "
                    "weighted-average arithmetic; data copies, index/gather "
                    "and argmin comparisons tracked separately, not counted "
                    "as FLOPs",
        "kip": "operator-covered matmul (pre/post eval + each step) compared "
               "separately; linalg.solve LU/triangular solves listed as "
               "analytic supplement; exp/median sort not counted; assumes no "
               "lstsq fallback (not logged)",
        "direct_upload_no_base": "ResNet conv/matmul counted",
        "direct_upload_base": "ResNet conv/matmul counted",
    }
    out = []
    for ds in C.DATASETS:
        for route in MAIN_ROUTES:
            rr = [r for r in rows if r["dataset"] == ds
                  and r["route_key"] == route and r["kind"] == "main"]
            if len(rr) != 3:
                raise ValueError(f"{ds}/{route}: 需要 3 个 seed，实际 {len(rr)}")
            orow = old.get((ds, route))
            if orow is None:
                raise KeyError(f"v1 资源表缺少 {ds}/{route}")
            for stage in F.STAGES + ("total",):
                key = f"flops_{stage}_t"
                vals = [float(r[key]) for r in rr]
                new_m, new_s = C.mean_std(vals)
                old_v = float(orow.get(f"{key}_mean", 0.0) or 0.0)
                rec = {
                    "dataset": ds, "route": route, "stage": stage,
                    "old_flops": old_v, "new_flops": new_m,
                    "counting_method": route_method[route],
                    "coverage": (rep_cov[route] if stage == "rep_update"
                                 else coverage[stage]),
                    "correction_reason": (rep_detail[route]
                                          if stage == "rep_update"
                                          else reason[stage]),
                    "unit": "TFLOPs",
                    "new_flops_std": new_s,
                    "n_seeds": len(rr),
                }
                if stage == "rep_update":
                    dd = [dmap.get(f"{ds}_{route}_seed{s}") for s in C.SEEDS]
                    if any(d is None for d in dd):
                        raise KeyError(f"{ds}/{route}: FLOPs detail 缺失")
                    if route == "dm_multi":
                        rec["effective_reps_total"] = float(np.mean(
                            [sum(d.get("dm_valid") or []) for d in dd]))
                        rec["padded_rows_total"] = float(np.mean(
                            [sum(d.get("dm_rows") or []) for d in dd]))
                        rec["effective_reps_per_round"] = (
                            rec["effective_reps_total"] / C.NUM_ROUNDS)
                        rec["padded_rows_per_round"] = (
                            rec["padded_rows_total"] / C.NUM_ROUNDS)
                    elif route == "exstream":
                        rec["inserted_total"] = int(np.mean(
                            [sum(d.get("exstream_inserted") or [])
                             for d in dd]))
                        rec["merged_total"] = int(np.mean(
                            [sum(d.get("exstream_merged") or [])
                             for d in dd]))
                    elif route == "kip":
                        rec["kip_support_mean"] = float(np.mean(
                            [np.mean(d.get("kip_support") or [0])
                             for d in dd]))
                        rec["kip_target_max"] = int(np.mean(
                            [max(d.get("kip_target") or [0]) for d in dd]))
                out.append(rec)
    path = os.path.join(C.OUT, "resources", "flops_audit.csv")
    _write_csv(path, out)
    return out


def write_flops_details(details):
    out = []
    for d in details:
        rec = {
            "run_id": d["run_id"], "path": d["path"],
            "dataset": d["dataset"], "route": d["route"],
            "seed": d["seed"], "kind": d["kind"],
            "budget": d.get("budget"), "init_fit": d.get("init_fit"),
            "base_epochs": d.get("base_epochs"),
            "n_current_total": d.get("n_current_total"),
            "n_replay_encoded": d.get("n_replay_encoded"),
            "n_anchor_encodes": d.get("n_anchor_encodes"),
            "n_ce_labeled": d.get("n_ce_labeled"),
        }
        rows = d.get("dm_rows") or []
        valid = d.get("dm_valid") or []
        qmax = d.get("dm_qmax") or []
        ins = d.get("exstream_inserted") or []
        mer = d.get("exstream_merged") or []
        sup = d.get("kip_support") or []
        tgt = d.get("kip_target") or []
        stp = d.get("kip_steps") or []
        rec.update({
            "dm_padded_rows_total": int(sum(rows)),
            "dm_valid_reps_total": int(sum(valid)),
            "dm_qmax_max": int(max(qmax)) if qmax else None,
            "exstream_inserted_total": int(sum(ins)) if ins else None,
            "exstream_merged_total": int(sum(mer)) if mer else None,
            "exstream_insert_copy_elems": d.get(
                "exstream_insert_copy_elems"),
            "exstream_insert_index_ops": d.get(
                "exstream_insert_index_ops"),
            "exstream_merge_compare_ops": d.get(
                "exstream_merge_compare_ops"),
            "exstream_merge_tflops": (
                d["exstream_merge_flops"] / 1e12
                if "exstream_merge_flops" in d else None),
            "kip_support_mean": float(np.mean(sup)) if sup else None,
            "kip_target_max": int(max(tgt)) if tgt else None,
            "kip_steps_total": int(sum(stp)) if stp else None,
            "kip_pre_eval_tflops": (
                d["kip_pre_eval_flops"] / 1e12
                if "kip_pre_eval_flops" in d else None),
            "kip_step_tflops": (
                d["kip_step_flops"] / 1e12
                if "kip_step_flops" in d else None),
            "kip_post_eval_tflops": (
                d["kip_post_eval_flops"] / 1e12
                if "kip_post_eval_flops" in d else None),
            "kip_bandwidth_tflops": (
                d["kip_bandwidth_flops"] / 1e12
                if "kip_bandwidth_flops" in d else None),
            "kip_solve_tflops": (
                d["kip_solve_flops"] / 1e12
                if "kip_solve_flops" in d else None),
            "kip_bandwidth_rows_a_mean": (
                float(np.mean(d["kip_bw_rows_a"]))
                if d.get("kip_bw_rows_a") else None),
            "kip_bandwidth_rows_b_mean": (
                float(np.mean(d["kip_bw_rows_b"]))
                if d.get("kip_bw_rows_b") else None),
        })
        out.append(rec)
    path = os.path.join(C.OUT, "resources", "flops_details.csv")
    _write_csv(path, out)
    return out


GROUPS_FULL = [
    ("A", "Initialization",
     ["base_model", "init_encode", "init_rep_build", "cloud_init_fit"]),
    ("B", "Online representation",
     ["online_vae_train", "online_encode", "alignment"]),
    ("C", "Representative update", ["rep_update"]),
    ("D", "Cloud training", ["online_cloud"]),
]
GROUPS_ONLINE_EXCL = [
    ("B", "Online representation", ["online_encode", "alignment"]),
    ("C", "Representative update", ["rep_update"]),
    ("D", "Cloud training", ["online_cloud"]),
]
SHORT_LABEL = {
    "dm_multi": "DM-Multi", "exstream": "ExStream", "kip": "KIP",
    "direct_upload_no_base": "Direct",
    "direct_upload_base": "Direct + Base",
}


def write_grouped_compute(rows):
    """9 个阶段 -> 4 个展示组；逐 run 守恒后再跨 seed 汇总。"""
    per_run = []
    for r in rows:
        if r["kind"] != "main":
            continue
        full = {g[0]: sum(float(r[f"flops_{s}_t"]) for s in g[2])
                for g in GROUPS_FULL}
        excl = {g[0]: sum(float(r[f"flops_{s}_t"]) for s in g[2])
                for g in GROUPS_ONLINE_EXCL}
        total = float(r["flops_total_t"])
        init = float(r["flops_base_model_t"]) + float(
            r["flops_init_encode_t"]) + float(r["flops_init_rep_build_t"]) + \
            float(r["flops_cloud_init_fit_t"])
        vae = float(r["flops_online_vae_train_t"])
        ten = sum(float(r[f"flops_{s}_t"]) for s in F.STAGES)
        for name, val in (("full", sum(full.values())),):
            if not np.isclose(val, total, rtol=1e-9, atol=1e-9):
                raise ValueError(
                    f"grouped full {r['run_id']}: {val} != total {total}")
        if not np.isclose(ten, total, rtol=1e-9, atol=1e-9):
            raise ValueError(
                f"9-stage {r['run_id']}: {ten} != total {total}")
        if not np.isclose(sum(excl.values()), total - init - vae,
                          rtol=1e-9, atol=1e-9):
            raise ValueError(f"grouped online {r['run_id']} 不守恒")
        per_run.append((r, full, excl))
    out = []
    for ds in C.DATASETS:
        for route in MAIN_ROUTES:
            rr = [(r, f, e) for r, f, e in per_run
                  if r["dataset"] == ds and r["route_key"] == route]
            if len(rr) != 3:
                raise ValueError(f"{ds}/{route}: grouped 需要 3 个 seed")
            for scope, gi, mapping in (
                    ("full", GROUPS_FULL, 1),
                    ("online_excl_vae", GROUPS_ONLINE_EXCL, 2)):
                for g in gi:
                    vals = [x[mapping][g[0]] for x in rr]
                    m, s = C.mean_std(vals)
                    out.append({
                        "dataset": ds, "route": route,
                        "label": SHORT_LABEL[route], "scope": scope,
                        "group_key": g[0], "group": g[1],
                        "n": len(rr), "tflops_mean": m, "tflops_std": s,
                    })
                vals = [sum(x[mapping].values()) for x in rr]
                m, s = C.mean_std(vals)
                out.append({
                    "dataset": ds, "route": route,
                    "label": SHORT_LABEL[route], "scope": scope,
                    "group_key": "T", "group": "Total",
                    "n": len(rr), "tflops_mean": m, "tflops_std": s,
                })
    path = os.path.join(C.OUT, "resources", "grouped_compute.csv")
    _write_csv(path, out)
    return out


def write_flops_stages(rows):
    """Fig.5 专用：按 dataset/route/stage 聚合的审计后 TFLOPs。"""
    out = []
    for ds in C.DATASETS:
        for route in MAIN_ROUTES:
            rr = [r for r in rows if r["dataset"] == ds
                  and r["route_key"] == route and r["kind"] == "main"]
            if len(rr) != 3:
                raise ValueError(f"{ds}/{route}: 需要 3 个 seed，实际 {len(rr)}")
            for stage in F.STAGES + ("total",):
                m, s = C.mean_std([r[f"flops_{stage}_t"] for r in rr])
                out.append({
                    "dataset": ds, "route": route,
                    "label": C.LABELS[route],
                    "stage": stage, "n": len(rr),
                    "tflops_mean": m, "tflops_std": s,
                })
    path = os.path.join(C.OUT, "resources", "flops_stages.csv")
    _write_csv(path, out)
    return out


def write_kip_breakdown(details):
    """KIP 的 pre-eval / per-step / post-eval / bandwidth / solve 分项。"""
    out = []
    for ds in C.DATASETS:
        dd = [d for d in details if d["kind"] == "main"
              and d.get("route") == "kip" and d.get("dataset") == ds]
        if len(dd) != 3:
            raise ValueError(f"{ds}/kip: 需要 3 个 seed，实际 {len(dd)}")
        rec = {"dataset": ds, "route": "kip", "n": len(dd)}
        for key in ("kip_pre_eval_flops", "kip_step_flops",
                    "kip_post_eval_flops", "kip_bandwidth_flops",
                    "kip_solve_flops"):
            m, s = C.mean_std([d[key] for d in dd])
            rec[f"{key}_tflops_mean"] = m / 1e12
            rec[f"{key}_tflops_std"] = s / 1e12
        rec["steps_total_mean"] = float(np.mean(
            [sum(d.get("kip_steps") or []) for d in dd]))
        rec["pre_evals_total"] = float(len(dd[0].get("kip_steps") or []))
        rec["post_evals_total_mean"] = float(np.mean([
            sum(1 for x in (d.get("kip_steps") or []) if x > 0)
            for d in dd]))
        rec["bandwidth_rows_a_mean"] = float(np.mean(
            [np.mean(d.get("kip_bw_rows_a") or [0]) for d in dd]))
        rec["bandwidth_rows_b_mean"] = float(np.mean(
            [np.mean(d.get("kip_bw_rows_b") or [0]) for d in dd]))
        out.append(rec)
    path = os.path.join(C.OUT, "resources", "kip_flops_breakdown.csv")
    _write_csv(path, out)
    return out


def write_exstream_breakdown(details):
    """ExStream 内存/索引/比较操作与浮点算术分列（不把拷贝算 FLOPs）。"""
    out = []
    for ds in C.DATASETS:
        dd = [d for d in details if d["kind"] == "main"
              and d.get("route") == "exstream" and d.get("dataset") == ds]
        if len(dd) != 3:
            raise ValueError(f"{ds}/exstream: 需要 3 个 seed，实际 {len(dd)}")
        for d in sorted(dd, key=lambda x: x["seed"]):
            out.append({
                "dataset": ds, "seed": d["seed"],
                "inserted_total": int(sum(d.get("exstream_inserted") or [])),
                "merged_total": int(sum(d.get("exstream_merged") or [])),
                "insert_copy_elems": int(
                    d.get("exstream_insert_copy_elems", 0)),
                "insert_index_ops": int(
                    d.get("exstream_insert_index_ops", 0)),
                "merge_compare_ops": int(
                    d.get("exstream_merge_compare_ops", 0)),
                "insert_flops": 0.0,
                "merge_tflops": (
                    d.get("exstream_merge_flops", 0.0) / 1e12),
                "note": "copy/index/compare are not FLOPs",
            })
    path = os.path.join(C.OUT, "resources", "exstream_memory_ops.csv")
    _write_csv(path, out)
    return out


def write_flops_validation():
    rows = F.small_scale_validation()
    path = os.path.join(C.OUT, "resources", "flops_validation.csv")
    _write_csv(path, rows)
    return rows


def write_legacy_current_only(rows):
    """归档旧 C100 current_only（q>n 修复前）的逐 seed 结果与来源。"""
    rr = [r for r in rows if r["kind"] == "legacy"
          and r["route_key"] == "current_only_legacy"]
    if len(rr) != 3:
        raise ValueError(f"旧 C100 current_only 需要 3 个 seed，实际 {len(rr)}")
    out = []
    for r in sorted(rr, key=lambda x: x["seed"]):
        out.append({
            "dataset": r["dataset"], "seed": r["seed"],
            "online_avg": r["online_avg"], "final_acc": r["final_acc"],
            "final_f1": r["final_f1"], "final_nll": r["final_nll"],
            "source_tag": C.TAGS["current_only_legacy"],
            "experiment_version": r["experiment_version"],
            "path": r["path"],
            "known_issue": r["known_issue"],
        })
    _write_csv(os.path.join(C.OUT, "ablations",
                            "current_only_legacy_c100.csv"), out)
    _write_json(os.path.join(C.OUT, "ablations",
                             "current_only_legacy_c100.json"), out)
    return out


def current_only_quota_table(objs):
    """current_only 的逐轮类别配额、与 Full 固定配额的差异、DM 损失项。"""
    rows = []
    for ds in C.DATASETS:
        counts = _audit.stream_facts(ds)[1]
        for seed in C.SEEDS:
            oc = objs[(ds, "current_only", seed)]
            of = objs[(ds, "full", seed)]
            full_q = [int(x) for x in
                      (of["rounds"][0].get("memory") or {}).get("quotas", [])]
            if not full_q:
                raise KeyError(f"{ds}/full/seed{seed}: 缺少 memory.quotas")
            for r in [x for x in oc["rounds"] if int(x["round"]) >= 0]:
                t = int(r["round"])
                q = [int(x) for x in
                     (r.get("memory") or {}).get("quotas", [])]
                if len(q) != len(full_q):
                    raise ValueError(f"{ds}/current_only r{t}: 配额长度不一致")
                cc = [int(x) for x in counts[t]]
                di = r.get("distill") or {}
                sel = di.get("selection") or {}
                pc = di.get("per_class") or []
                loss = float(np.mean([x["loss"] for x in pc])) if pc else None
                mean_t = (float(np.mean([x["mean"] for x in pc]))
                          if pc else None)
                anchor_t = (float(np.mean([x["anchor"] for x in pc]))
                            if pc else None)
                rows.append({
                    "dataset": ds, "seed": seed, "round": t,
                    "n_current": int(r["n_current"]),
                    "quota_sum": sum(q), "quota_max": max(q),
                    "full_quota_sum": sum(full_q),
                    "full_quota_max": max(full_q),
                    "quota_l1_vs_full": sum(abs(a - b)
                                            for a, b in zip(q, full_q)),
                    "quota_l1_vs_current_counts": sum(
                        abs(a - b) for a, b in zip(q, cc)),
                    "distill_loss_mean": loss,
                    "distill_mean_term": mean_t,
                    "distill_anchor_term": anchor_t,
                    "selection_n_available": sel.get("n_available"),
                    "selection_n_slots": sel.get("n_slots"),
                    "selection_n_extra": sel.get("n_extra"),
                    "selection_n_unique": sel.get("n_unique_selected"),
                    "selection_ok": sel.get("ok"),
                    "source_tag": (
                        C.TAGS["current_only_legacy"]
                        if ds == "cifar10" else C.TAGS["current_only"]),
                    "known_issue": ("q>n; fixed selection"
                                    if ds == "cifar100" and t == 79 else ""),
                })
    path = os.path.join(C.OUT, "alignment", "current_only_quotas.csv")
    _write_csv(path, rows)
    return rows


def main():
    units = F.measure_units()
    rows, objs, flops, per_run, details = collect_runs(units)
    manifest = write_manifest(per_run, units)
    main = main_table(rows)
    abl = ablation_table(rows)
    bud = budget_table(rows)
    res = resource_table(rows)
    _write_csv(os.path.join(C.OUT, "main", "main_results.csv"),
               _flatten(main))
    _write_json(os.path.join(C.OUT, "main", "main_results.json"), main)
    _write_csv(os.path.join(C.OUT, "ablations", "ablation_results.csv"),
               _flatten(abl))
    _write_json(os.path.join(C.OUT, "ablations", "ablation_results.json"), abl)
    write_legacy_current_only(rows)
    _write_csv(os.path.join(C.OUT, "budgets", "budget_results.csv"),
               _flatten(bud))
    _write_json(os.path.join(C.OUT, "budgets", "budget_results.json"), bud)
    # 逐 seed 明细：同一物理 run 只写一行（角色复用见 manifest）
    per_seed, seen_paths = [], set()
    for r in rows:
        if r["path"] in seen_paths:
            continue
        seen_paths.add(r["path"])
        per_seed.append({k: v for k, v in r.items()
                         if k not in ("acc_curve", "f1_curve", "nll_curve",
                                      "val_curve", "config")})
    _write_csv(os.path.join(C.OUT, "main", "per_seed_metrics.csv"), per_seed)
    _write_json(os.path.join(C.OUT, "main", "per_seed_metrics.json"),
                per_seed)
    _write_csv(os.path.join(C.OUT, "resources", "resource_costs.csv"),
               _flatten(res))
    _write_json(os.path.join(C.OUT, "resources", "resource_costs.json"), res)
    per_run_res = []
    for r in rows:
        if r["path"] in {x["path"] for x in per_run_res}:
            continue
        per_run_res.append({
            "run_id": r["run_id"], "path": r["path"],
            "dataset": r["dataset"], "route": r["route_key"],
            "seed": r["seed"], "total_tflops": r["flops_total_t"],
            "base_tflops": r["flops_base_model_t"],
            "init_tflops": (r["flops_base_model_t"]
                            + r["flops_cloud_init_fit_t"]
                            + r["flops_init_encode_t"]
                            + r["flops_init_rep_build_t"]),
            "online_tflops": (r["flops_total_t"]
                              - r["flops_base_model_t"]
                              - r["flops_cloud_init_fit_t"]
                              - r["flops_init_encode_t"]
                              - r["flops_init_rep_build_t"]),
            "total_mb": r["comm_total_bytes"] / 1e6,
            "init_mb": r["comm_initial_bytes"] / 1e6,
            "features_mb": r["comm_features_bytes"] / 1e6,
            "file_mb": r["comm_file_bytes"] / 1e6,
            "wall_sec": r["wall_sec"]})
    _write_csv(os.path.join(C.OUT, "resources", "per_run_resources.csv"),
               per_run_res)
    write_flops_audit(rows, details)
    write_flops_details(details)
    write_kip_breakdown(details)
    write_exstream_breakdown(details)
    write_grouped_compute(rows)
    write_flops_stages(rows)
    write_flops_validation()
    diag, diffs, asum = alignment_tables(objs)
    _write_csv(os.path.join(C.OUT, "alignment",
                            "alignment_diagnostics.csv"), diag)
    _write_csv(os.path.join(C.OUT, "alignment",
                            "alignment_summary.csv"), asum)
    _write_csv(os.path.join(C.OUT, "alignment",
                            "paired_accuracy_diff.csv"), diffs)
    current_only_quota_table(objs)
    write_tex_tables(main, abl, bud, res)
    objs_all = _audit.all_run_objects()
    _audit.write_rounds_long(
        objs_all, os.path.join(C.OUT, "main", "rounds_long.csv"))
    # CSV 也复制到 tables/ 以便论文作者直接取用
    for name, data in (("main", main), ("ablation", abl),
                       ("budget", bud), ("resource", res)):
        _write_csv(os.path.join(C.OUT, "tables", f"{name}.csv"),
                   _flatten(data))
    print(f"runs={len(rows)} manifest={len(manifest)} "
          f"alignment_rows={len(diag)}")


if __name__ == "__main__":
    main()
