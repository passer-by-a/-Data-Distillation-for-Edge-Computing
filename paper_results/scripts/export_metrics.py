"""生成论文表格、manifest、对齐诊断与资源统计（CSV / JSON / LaTeX）。"""
import csv
import hashlib
import json
import os
import subprocess

import numpy as np

import _common as C
import _flops as F

MAIN_ROUTES = ["dm_multi", "exstream", "kip",
               "direct_upload_no_base", "direct_upload_base"]
ABLATIONS = ["full", "frozen_encoder", "no_alignment", "current_only"]
BUDGETS = [("245", "m245"), ("490", "m490"), ("980", "m980")]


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
    fields = fields or list(rows[0].keys())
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
    """返回 (per_seed_rows, objects, flops_by_key)。"""
    rows, objs, flops = [], {}, {}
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
        for kind, route, role in variants:
            for seed in C.SEEDS:
                o = C.load_run(ds, route, seed)
                if o is None:
                    continue
                path = (C.raw_path(ds, C.TAGS[route], seed)
                        if route in ("direct_upload_no_base",
                                     "direct_upload_base")
                        else C.vae_path(
                            ds, "dm_multi" if route in (
                                "full", "frozen_encoder", "no_alignment",
                                "current_only", "m245", "m490", "m980")
                            else route, C.TAGS[route], seed))
                m = C.run_metrics(o)
                m["path"] = os.path.relpath(path, C.ROOT)
                m["route_key"] = route
                m["kind"] = kind
                m["run_id"] = f"{ds}_{route}_seed{seed}"
                # FLOPs
                f = (F.flops_raw(o, units)
                     if route in ("direct_upload_no_base", "direct_upload_base")
                     else F.flops_vae(o, units))
                for k, v in f.items():
                    m[f"flops_{k}_t"] = v / 1e12
                m["complete"] = C.is_complete(o)
                m["code_commit"] = commit
                m["code_dirty"] = dirty
                m["code_diff_sha1"] = diff_sha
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
    return rows, objs, flops, seen_run_ids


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
            "git_commit": commit,
            "git_dirty": dirty,
            "git_diff_sha1": diff_sha,
            "config_sha1": _sha1_json(cfg),
            "config_path": f"configs/main/{m['dataset']}.yaml",
            "stream_id": m["stream_sha1"],
            "start_round": 0 if m["n_rounds"] else None,
            "end_round": (m["n_rounds"] - 1) if m["n_rounds"] else None,
            "num_rounds": m["n_rounds"],
            "status": "complete" if m["complete"] else "incomplete",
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
        for route in MAIN_ROUTES:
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
                   "init_mb": _ms([r["comm_initial_bytes"] / 1e6 for r in rr]),
                   "total_tflops": g("flops_total_t"),
                   "online_tflops": _ms([
                       r["flops_total_t"] - r["flops_base_model_t"]
                       - r["flops_cloud_init_fit_t"] for r in rr]),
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
                "total_steps": _ms([r["total_steps"] for r in rr]),
                "cloud_samples": _ms([r["total_cloud_samples"] for r in rr]),
                "total_tflops": g("flops_total_t"),
                "cloud_sec": g("cloud_sec"),
                "peak_gb": g("peak_gpu_gb"),
            })
    return out


def resource_table(rows):
    out = []
    routes = MAIN_ROUTES
    for ds in C.DATASETS:
        for route in routes:
            rr = [r for r in rows if r["dataset"] == ds
                  and r["route_key"] == route and r["kind"] == "main"]
            if not rr:
                continue
            g = lambda k: _ms([r.get(k) for r in rr])
            rec = {"dataset": ds, "route": route, "n": len(rr)}
            for k in ("flops_base_model_t", "flops_cloud_init_fit_t",
                      "flops_online_vae_train_t", "flops_online_encode_t",
                      "flops_alignment_t", "flops_rep_update_t",
                      "flops_online_cloud_t", "flops_total_t"):
                rec[k] = g(k)
            rec["init_tflops"] = _ms([
                r["flops_base_model_t"] + r["flops_cloud_init_fit_t"]
                for r in rr])
            rec["online_tflops"] = _ms([
                r["flops_total_t"] - r["flops_base_model_t"]
                - r["flops_cloud_init_fit_t"] for r in rr])
            rec["init_mb"] = _ms([r["comm_initial_bytes"] / 1e6 for r in rr])
            rec["online_mb"] = _ms([r["comm_online_bytes"] / 1e6 for r in rr])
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
            if of is not None:
                full[seed] = of
            if on is not None:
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
        "NLL is the final-round test cross-entropy.",
        "tab:main",
        ["Dataset", "Route", "Seeds", "Initial acc.", "Online acc.",
         "Final acc.", "Final macro-F1", "Final NLL", "Upload (MB)"], rows))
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
        "Mechanism ablations for VAE + DM-Multi. "
        "Deltas are seed-paired differences against full.",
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
        "Representative budget trade-off (VAE + DM-Multi, fixed epochs).",
        "tab:budget",
        ["Dataset", "$M$", "Online acc.", "Final acc.",
         "Upload (MB)", "Total TFLOPs"], rows))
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
        "Base/Edge/Cloud are stage seconds from the run logs; Base=0 means "
        "the initial VAE cache was reused (FLOPs still counts the 30-epoch "
        "Base training).",
        "tab:resource",
        ["Dataset", "Route", "Init TFLOPs", "Online TFLOPs",
         "Init MB", "Online MB", "Base s", "Edge s", "Cloud s",
         "Wall s", "Peak GB"], rows))
    path = os.path.join(C.OUT, "tables", "paper_tables.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def main():
    units = F.measure_units()
    rows, objs, flops, per_run = collect_runs(units)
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
            "online_tflops": r["flops_total_t"]
            - r["flops_base_model_t"] - r["flops_cloud_init_fit_t"],
            "total_mb": r["comm_total_bytes"] / 1e6,
            "init_mb": r["comm_initial_bytes"] / 1e6,
            "wall_sec": r["wall_sec"]})
    _write_csv(os.path.join(C.OUT, "resources", "per_run_resources.csv"),
               per_run_res)
    diag, diffs, asum = alignment_tables(objs)
    _write_csv(os.path.join(C.OUT, "alignment",
                            "alignment_diagnostics.csv"), diag)
    _write_csv(os.path.join(C.OUT, "alignment",
                            "alignment_summary.csv"), asum)
    _write_csv(os.path.join(C.OUT, "alignment",
                            "paired_accuracy_diff.csv"), diffs)
    write_tex_tables(main, abl, bud, res)
    # CSV 也复制到 tables/ 以便论文作者直接取用
    for name, data in (("main", main), ("ablation", abl),
                       ("budget", bud), ("resource", res)):
        _write_csv(os.path.join(C.OUT, "tables", f"{name}.csv"),
                   _flatten(data))
    print(f"runs={len(rows)} manifest={len(manifest)} "
          f"alignment_rows={len(diag)}")


if __name__ == "__main__":
    main()
