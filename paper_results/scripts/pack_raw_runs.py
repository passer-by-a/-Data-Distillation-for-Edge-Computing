"""把 manifest 引用的原始 run JSON 复制/压缩到 paper_results/raw_runs。

原始文件不做任何修改；输出为逐个 JSON 的 gzip 归档（内容仍是原 JSON），
供无 GPU、无 checkpoint 的导出与绘图直接读取。
"""
import csv
import gzip
import hashlib
import os
import shutil

import _common as C

OUT = os.path.join(C.OUT, "raw_runs")


def main():
    man = os.path.join(C.OUT, "manifest.csv")
    rows = list(csv.DictReader(open(man, encoding="utf-8")))
    os.makedirs(OUT, exist_ok=True)
    idx = []
    for r in rows:
        src = r["result_path"]
        if src.startswith("paper_results/raw_runs/"):
            src = os.path.join(C.ROOT, src)
        else:
            src = os.path.join(C.ROOT, src)
        if not os.path.exists(src):
            raise FileNotFoundError(src)
        if src.endswith(".json.gz"):
            rel = os.path.relpath(src, OUT)
        else:
            rel_base = os.path.relpath(
                src, os.path.join(C.ROOT, "vae_streaming", "results"))
            rel = rel_base + ".gz"
        dst = os.path.join(OUT, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(src, "rb") as f:
            src_bytes = f.read()
        if src.endswith(".json.gz"):
            raw = gzip.decompress(src_bytes)
            if os.path.abspath(src) != os.path.abspath(dst):
                shutil.copyfile(src, dst)
        else:
            raw = src_bytes
            with open(dst, "wb") as f:
                f.write(gzip.compress(raw, 6))
        with open(dst, "rb") as f:
            packed = f.read()
        idx.append({
            "run_id": r["run_id"], "dataset": r["dataset"],
            "variant": r["variant"], "seed": r["seed"],
            "raw_run_path": os.path.relpath(dst, C.ROOT),
            "sha256": hashlib.sha256(packed).hexdigest(),
            "size_bytes": len(packed),
            "json_sha256": hashlib.sha256(raw).hexdigest(),
            "json_size_bytes": len(raw),
        })
        print("packed", rel)
    with open(os.path.join(OUT, "index.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(idx[0].keys()))
        w.writeheader()
        w.writerows(idx)
    print(f"packed {len(idx)} runs -> {OUT}")


if __name__ == "__main__":
    main()
