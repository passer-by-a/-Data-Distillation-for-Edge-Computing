"""论文结果的正确性核查：数据流、VAE 轨迹共享、计数守恒、
Base/验证集隔离、通信与轮次完整性。
"""
import json
import os

import numpy as np

import _common as C


def _encoder_hashes(o):
    return {int(r["round"]): r.get("encoder_sha1")
            for r in o["rounds"] if int(r.get("round", -1)) >= 0}


def main():
    report = {"checks": [], "failures": []}

    def check(name, ok, detail=""):
        report["checks"].append({"check": name, "ok": bool(ok),
                                 "detail": detail})
        if not ok:
            report["failures"].append({"check": name, "detail": detail})

    # 1) 数据流一致
    stream_ids = {}
    for ds in C.DATASETS:
        ids = set()
        for route in ("dm_multi", "exstream", "kip", "direct_upload_no_base",
                      "direct_upload_base", "frozen_encoder",
                      "no_alignment", "current_only", "m245", "m980"):
            for _, o in C.load_route(ds, route):
                ids.add((o.get("stream") or {}).get("stream_indices_sha1"))
        stream_ids[ds] = sorted(x for x in ids if x)
        check(f"stream_id_unique_{ds}", len(stream_ids[ds]) == 1,
              str(stream_ids[ds]))

    # 2) 主结果完整性、Base 隔离、验证集不选优
    for ds in C.DATASETS:
        for route in ("dm_multi", "exstream", "kip", "direct_upload_no_base",
                      "direct_upload_base", "frozen_encoder",
                      "no_alignment", "current_only", "m245", "m980"):
            runs = C.load_route(ds, route)
            check(f"complete_{ds}_{route}", len(runs) == 3
                  and all(C.is_complete(o) for _, o in runs),
                  f"n={len(runs)}")
            for _, o in runs:
                s = o["summary"]
                cfg = o.get("config") or {}
                rs = [r for r in o["rounds"] if int(r.get("round", -1)) >= 0]
                # 通信字节可复核：初始 + 逐轮消息 = summary 累计
                by = int(s.get("initial_upload_bytes", 0)) + sum(
                    int(r["sync"]["bytes"]["theoretical_bytes"])
                    if "sync" in r else int(r.get("sync_bytes", 0))
                    for r in rs)
                check(f"bytes_recount_{ds}_{route}_{s['seed']}",
                      by == int(s["cumulative_upload_bytes"]),
                      f"recount={by} summary={s['cumulative_upload_bytes']}")
                # 云端步数 = epochs × ceil(n_train/batch)，尾批必须参与
                batch = int(cfg.get("cloud", {}).get("batch", 256))
                bad_steps = []
                for r in rs:
                    ci = r.get("cloud") or {}
                    n = int(ci.get("n_train", 0))
                    ep = int(ci.get("epochs_per_round", 0) or 0)
                    if n and ep and int(ci.get("steps", -1)) != \
                            ep * ((n + batch - 1) // batch):
                        bad_steps.append(int(r["round"]))
                check(f"cloud_steps_tail_{ds}_{route}_{s['seed']}",
                      not bad_steps, f"bad rounds={bad_steps[:5]}")
                if s.get("representation") == "vae":
                    check(f"no_base_{ds}_{route}_{s['seed']}",
                          cfg["cloud"].get("init_fit") is False
                          and s.get("initial_acc") is None
                          and int(s.get("initial_upload_bytes", 0)) == 0,
                          f"init_fit={cfg['cloud'].get('init_fit')} "
                          f"initial_acc={s.get('initial_acc')}")
                    check(f"no_val_selection_{ds}_{route}_{s['seed']}",
                          cfg["cloud"].get("select_best_on_val") is False
                          and all((r.get("cloud") or {}).get("best_val_acc")
                                  is None for r in o["rounds"]),
                          "select_best_on_val must be false")
                else:
                    check(f"raw_val_logged_{ds}_{route}_{s['seed']}",
                          all(r.get("val_acc") is not None
                              for r in o["rounds"]
                              if int(r.get("round", -1)) >= 0),
                          "raw per-round val missing")

    # 3) ExStream 计数守恒（修复后的 tag）
    for ds in C.DATASETS:
        for seed in C.SEEDS:
            o = C.load_json(C.vae_path(ds, "exstream",
                                       C.TAGS["exstream"], seed))
            if o is None:
                check(f"exstream_counts_{ds}_{seed}", False, "missing")
                continue
            rs = [r for r in o["rounds"] if int(r["round"]) >= 0]
            seen = sum(int(r["n_current"]) for r in rs)
            last = int(rs[-1]["distill"].get("counts_sum", -1))
            r0 = rs[0]["distill"]
            check(f"exstream_counts_{ds}_{seed}", last == seen,
                  f"counts_sum={last} seen={seen}")
            check(f"exstream_r0_skip_{ds}_{seed}",
                  r0.get("skipped") == "init_batch_already_consumed"
                  and int(r0.get("counts_sum", -1)) == int(rs[0]["n_current"]),
                  f"r0={r0}")

    # 4) 消融与预算：与 full 共享编码器轨迹（frozen 除外）
    for ds in C.DATASETS:
        for seed in C.SEEDS:
            full = C.load_json(C.vae_path(ds, "dm_multi",
                                          C.TAGS["full"], seed))
            if full is None:
                continue
            fh = _encoder_hashes(full)
            for route in ("no_alignment", "current_only", "m245", "m980"):
                o = C.load_json(C.vae_path(ds, "dm_multi",
                                           C.TAGS[route], seed))
                if o is None:
                    continue
                oh = _encoder_hashes(o)
                bad = [t for t in fh if t in oh and fh[t] != oh[t]]
                check(f"shared_encoder_{ds}_{route}_{seed}", not bad,
                      f"mismatch rounds={bad[:5]} ({len(bad)})")
            fr = C.load_json(C.vae_path(ds, "dm_multi",
                                        C.TAGS["frozen_encoder"], seed))
            if fr is not None:
                hashes = set(_encoder_hashes(fr).values())
                check(f"frozen_encoder_constant_{ds}_{seed}",
                      len(hashes) == 1, f"n_unique={len(hashes)}")

    # 5) 原始直传：Base 通信与 Base 准确率
    for ds in C.DATASETS:
        for seed in C.SEEDS:
            nb = C.load_json(C.raw_path(ds, C.TAGS["direct_upload_no_base"],
                                        seed))
            wb = C.load_json(C.raw_path(ds, C.TAGS["direct_upload_base"],
                                        seed))
            if nb is not None:
                check(f"raw_no_base_{ds}_{seed}",
                      int(nb["summary"]["initial_upload_bytes"]) == 0
                      and nb["summary"]["initial_acc"] is None,
                      "no-base must not upload/train Base")
            if wb is not None:
                check(f"raw_base_{ds}_{seed}",
                      int(wb["summary"]["initial_upload_bytes"]) > 0
                      and wb["summary"]["initial_acc"] is not None
                      and int(wb["summary"].get("base_epochs", 0)) == 30,
                      f"base_epochs={wb['summary'].get('base_epochs')} "
                      f"bytes={wb['summary']['initial_upload_bytes']}")

    report["n_checks"] = len(report["checks"])
    report["n_failures"] = len(report["failures"])
    out = os.path.join(C.OUT, "verification_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"checks={report['n_checks']} failures={report['n_failures']}")
    for x in report["failures"][:20]:
        print("FAIL", x)


if __name__ == "__main__":
    main()
