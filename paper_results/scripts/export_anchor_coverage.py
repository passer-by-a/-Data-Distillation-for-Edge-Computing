"""重放 CausalStream + ClassBalancedReservoir，重建每次 encoder 更新的
锚点类别覆盖（不训练、不消耗随机性，仅使用已授权的历史轮次）。

引擎在 r0 尚未写入 replay，锚点回退为当前批次；r1 起 replay 含 t 之前
的轮次。这里逐轮重放相同的数据流与 reservoir 种子，得到与训练时一致的
锚点集合。
"""
import csv
import os

import numpy as np

import _common as C

import sys
ROOT = C.ROOT
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vae_streaming.data.causal_stream import CausalStream
from vae_streaming.experiments.engine import _stratified_anchor_indices
from vae_streaming.memory.replay_buffer import ClassBalancedReservoir


def main():
    rows = []
    summary = []
    for ds in C.DATASETS:
        Cnum = 10 if ds == "cifar10" else 100
        stream = CausalStream(dataset=ds, initial_fraction=0.20,
                              num_rounds=80, seed=42, scenario="iid")
        _ = stream.base
        for seed in C.SEEDS:
            replay = ClassBalancedReservoir(1000, Cnum, seed=int(seed))
            for t in range(80):
                batch = stream.round(t)
                if t > 0 and (t + 1) % 2 == 0:  # 更新轮：r1, r3, ..., r79
                    imgs, labels = replay.get()
                    if len(labels) == 0:
                        labels = batch.labels
                    n = min(200, len(labels))
                    sel = _stratified_anchor_indices(labels, n, Cnum)
                    y = labels[sel]
                    cnt = np.bincount(y.numpy(), minlength=Cnum)
                    covered = int((cnt > 0).sum())
                    summary.append({
                        "dataset": ds, "seed": seed, "round": t,
                        "n_anchors": int(len(sel)),
                        "n_classes_covered": covered,
                        "class_min": int(cnt[cnt > 0].min())
                        if covered else 0,
                        "class_max": int(cnt.max()) if covered else 0,
                        "class_70_count": int(cnt[70]) if Cnum > 70 else None,
                    })
                    for c in range(Cnum):
                        if cnt[c] > 0:
                            rows.append({"dataset": ds, "seed": seed,
                                         "round": t, "class": c,
                                         "n_anchors": int(cnt[c])})
                replay.add_batch(batch.images, batch.labels,
                                 round_idx=t, source="stream")
    out = os.path.join(C.OUT, "alignment")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "anchor_coverage.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "seed", "round",
                                          "class", "n_anchors"])
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "anchor_coverage_summary.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f"anchor coverage rows={len(rows)} rounds={len(summary)}")


if __name__ == "__main__":
    main()
