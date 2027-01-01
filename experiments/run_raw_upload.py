"""原图直传基线：每轮上传该轮全部原图，云端在 INT8 像素特征上继续训练

协议与 VAE 主实验对齐：
  - 同一 CausalStream（Base 20% + 80 轮，seeds 42/43/44）
  - 流式阶段云端每轮训练 10 个完整 epoch（--epochs-per-round，默认 10）；
    启用 Base 时 Base 预训练默认 30 epoch（--base-epochs，默认取
    vae.initial_epochs），batch_size=256，保留尾批；每轮重置余弦退火
  - INT8 全量同步；上传量按真实消息统计
  - 不做代表选择 / 蒸馏 / 编码器更新
  - 云端用图像小 ResNet（--head resnet），避免用 VAE 的 MLP 头评价原图
  - 可用 --lr-schedule global 改成全程一条余弦（诊断用，默认 per_round）

输出 JSON 与 VAE 结果同构，便于统一绘图与逐 seed 汇总。
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch

from cloud.incremental_trainer import IncrementalCloudLearner
from communication.payload_accounting import (CommunicationLedger,
                                                build_sync_message,
                                                message_size)
from communication.quantization import decode_features
from config_utils import load_config
from models.raw_protocol import RawFeatureProtocol
from .engine import _build_stream, _seed_everything


class _UploadMemory:
    """仅用于构造真实同步消息的最小代表集视图。"""

    def __init__(self, features, labels, ids, round_idx):
        self.features = torch.as_tensor(features).float().cpu()
        self.labels = torch.as_tensor(labels).long().cpu()
        self.ids = torch.as_tensor(ids).long().cpu()
        self.dim = int(self.features.shape[1])
        self.budget = int(len(self.labels))
        self.initialized = True
        self.versions = torch.full((self.budget,), int(round_idx) + 2,
                                   dtype=torch.long)
        self.quotas = np.bincount(self.labels.numpy(),
                                  minlength=int(self.labels.max()) + 1)


def _sync(ledger, features, labels, ids, round_idx, quant):
    """量化 + 构造真实消息，返回解码特征与消息大小。"""
    mem = _UploadMemory(features, labels, ids, round_idx)
    msg, _ = build_sync_message("full_sync", round_idx, mem,
                                quant_mode=quant)
    size = message_size(msg)
    kind = "initial_sync" if round_idx < 0 else "round_sync"
    ledger.add(kind, round_idx, size)
    header = json.loads(msg["meta"])
    return decode_features(msg["features"], header["quant"]), size


def run_one(cfg, seed, tag, quiet=False):
    # 原图直传没有编码器，seed 只影响云端头的初始化与批次顺序；
    # 显式写入 cloud.seed，避免 3 个 seed 得到完全相同的轨迹。
    cfg = copy.deepcopy(cfg)
    cfg["cloud"]["seed"] = int(seed)
    _seed_everything(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stream = _build_stream(cfg)
    num_classes = int(cfg["num_classes"])
    quant = str(cfg["communication"].get("quantization", "int8"))
    cloud_mode = str(cfg["cloud"].get("mode", "incremental"))
    select_best_on_val = bool(cfg["cloud"].get("select_best_on_val", False))
    # Base 阶段是否预训练云端（False 时与 VAE 侧一致，首轮才开始训练）
    init_fit = bool(cfg["cloud"].get("init_fit", True))
    n_ep = int(cfg["cloud"].get("epochs_per_round", 10))
    # Base 预训练 epoch 数固定为 VAE Base 的训练 epoch（默认 30）；
    # no-init 时 Base 不训练，该值不生效。
    n_base_ep = int(cfg["cloud"].get(
        "base_epochs", cfg["vae"].get("initial_epochs", 30))) \
        if init_fit else 0
    # global 调度需要整条流的总优化步数（Base + 80 轮）
    bsz = int(cfg["cloud"].get("batch", 256))
    summ = stream.summary()
    sizes = ([int(summ["n_base"])] if init_fit else []) + \
        [int(v) for v in summ["round_sizes"]]
    ep_for = ([n_base_ep] if init_fit else []) + [n_ep] * len(summ["round_sizes"])
    cfg["cloud"]["total_steps"] = int(
        sum((n + bsz - 1) // bsz * e for n, e in zip(sizes, ep_for)))

    base = stream.base
    # init_fit=False 时 Base 不参与初始化，像素标准化统计量取自首轮流式数据
    if init_fit:
        protocol = RawFeatureProtocol.fit(base.images)
    else:
        protocol = RawFeatureProtocol.fit(stream.round(0).images)
    dim = int(protocol.dim)

    base_feats = protocol(base.images) if init_fit else None
    test_feats = protocol(stream.test_images)
    test_labels = stream.test_labels
    # 逐轮 val 指标是必存字段；但不参与任何模型选择（select_best_on_val
    # 仍为 False，learner.update 不接收 val）。
    val_feats = protocol(stream.val_images)
    val_labels = stream.val_labels

    learner = IncrementalCloudLearner(cfg, dim, num_classes, device=device)
    ledger = CommunicationLedger()

    def evaluate(feats, labels):
        return learner.evaluate(feats, labels)

    t_start = time.time()
    base_record = None
    base_ep = 0
    base_train_sec = 0.0
    if init_fit:
        dec, size = _sync(ledger, base_feats, base.labels, base.indices, -1,
                          quant)
        per_epoch = []

        def _on_base_epoch_end(k, ep_loss):
            em = evaluate(test_feats, test_labels)
            per_epoch.append({"epoch": int(k + 1),
                              "train_loss": float(ep_loss),
                              "test_loss": em.get("loss"),
                              "acc": em["acc"], "f1": em["f1"]})

        # Base 阶段按 VAE Base 的 epoch 数训练，随后恢复每轮 10 epoch
        learner.epochs_per_round = int(n_base_ep)
        info = learner.update(dec, base.labels,
                              val_feats if select_best_on_val else None,
                              val_labels if select_best_on_val else None,
                              round_idx=-1, mode=cloud_mode,
                              on_epoch_end=_on_base_epoch_end)
        learner.epochs_per_round = int(n_ep)
        base_train_sec = float(info["train_sec"])
        met = evaluate(test_feats, test_labels)
        val_met = evaluate(val_feats, val_labels)
        base_record = {
            "round": -1, "encoder_version": 0,
            "representation": "raw", "feature_dim": dim,
            "feat_norm_protocol": protocol.meta(),
            "upload": {"n": int(len(base.labels)),
                       "quotas": np.bincount(base.labels.numpy(),
                                             minlength=num_classes).tolist()},
            "sync_bytes": int(size["theoretical_bytes"]),
            "acc": met["acc"], "f1": met["f1"], "test_loss": met.get("loss"),
            "val_acc": val_met["acc"], "val_f1": val_met["f1"],
            "val_loss": val_met.get("loss"),
            "train_loss": info["train_loss"], "per_epoch": per_epoch,
            "cloud": info,
        }
        base_ep = len(per_epoch)

    rounds = []
    for t in range(stream.num_rounds):
        batch = stream.round(t)
        feats = protocol(batch.images)
        dec, size = _sync(ledger, feats, batch.labels, batch.indices, t, quant)

        per_epoch = []

        def _on_epoch_end(k, ep_loss, _t=t):
            em = evaluate(test_feats, test_labels)
            per_epoch.append({"epoch": int(base_ep + _t * n_ep + k + 1),
                              "train_loss": float(ep_loss),
                              "test_loss": em.get("loss"),
                              "acc": em["acc"], "f1": em["f1"]})

        info = learner.update(dec, batch.labels,
                              val_feats if select_best_on_val else None,
                              val_labels if select_best_on_val else None,
                              round_idx=t, mode=cloud_mode,
                              on_epoch_end=_on_epoch_end)
        met = evaluate(test_feats, test_labels)
        val_met = evaluate(val_feats, val_labels)
        rounds.append({
            "round": t, "encoder_version": 0,
            "representation": "raw", "feature_dim": dim,
            "upload": {"n": int(len(batch.labels)),
                       "quotas": np.bincount(batch.labels.numpy(),
                                             minlength=num_classes).tolist()},
            "sync_bytes": int(size["theoretical_bytes"]),
            "acc": met["acc"], "f1": met["f1"],
            "test_loss": met.get("loss"),
            "val_acc": val_met["acc"], "val_f1": val_met["f1"],
            "val_loss": val_met.get("loss"),
            "train_loss": info["train_loss"], "per_epoch": per_epoch,
            "cloud": info,
        })
        if not quiet:
            print(f"  seed {seed} round {t + 1}/{stream.num_rounds} "
                  f"acc={met['acc']:.2f} bytes={size['theoretical_bytes']}",
                  flush=True)

    accs = [r["acc"] for r in rounds]
    method = f"raw_upload_{tag}" if tag else "raw_upload"
    result = {
        "summary": {
            "method": method,
            "representation": "raw",
            "scenario": "iid",
            "cloud_head": str(cfg["cloud"].get("head", "mlp")),
            "dataset": cfg["dataset"],
            "upload_policy": "all_round_images",
            "seed": int(seed),
            "n_reps": int(stream.summary()["round_sizes"][0]),
            "num_rounds": int(stream.num_rounds),
            "initial_acc": (float(base_record["acc"])
                            if base_record else None),
            "final_acc": float(accs[-1]),
            "avg_online_acc": float(np.mean(accs)),
            "dim": dim,
            "n_vae_updates": 0,
            "tag": tag,
            "base_epochs": int(n_base_ep),
            "base_train_sec": float(base_train_sec),
            "online_train_sec": float(sum(
                r["cloud"]["train_sec"] for r in rounds)),
            "wall_sec": float(time.time() - t_start),
            "peak_gpu_gb": float(torch.cuda.max_memory_allocated() / 1e9)
            if torch.cuda.is_available() else 0.0,
            "initial_upload_bytes": int(ledger.init_bytes),
            "cumulative_upload_bytes": int(ledger.cumulative_bytes),
            "cumulative_file_bytes": int(ledger.cumulative_file_bytes),
            "n_messages": len(ledger.entries),
        },
        "config": cfg,
        "stream": stream.summary(),
        "rounds": ([base_record] if base_record else []) + rounds,
        "communication": ledger.summary(),
    }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--tag", default="raw_resnet_ep10")
    ap.add_argument("--head", default="resnet",
                    help="云端分类头: resnet（图像先验）或 mlp")
    ap.add_argument("--epochs-per-round", type=int, default=10,
                    help="云端每轮 epoch 数（默认 10）")
    ap.add_argument("--base-epochs", type=int, default=None,
                    help="Base 预训练 epoch 数（默认取 vae.initial_epochs）")
    ap.add_argument("--lr-schedule", choices=("per_round", "global"),
                    default="per_round",
                    help="学习率调度: per_round（每轮重置，默认）或 global（全程一条）")
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--no-init-fit", action="store_true",
                    help="Base 阶段不训练云端（与 VAE 主线一致，首轮才开始训练）")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg["stream"]["scenario"] = "iid"
    if args.rounds is not None:
        cfg["stream"]["num_rounds"] = int(args.rounds)
    cfg = copy.deepcopy(cfg)
    cfg["representation"] = "raw"
    cfg["cloud"]["head"] = str(args.head)
    if args.epochs_per_round is not None:
        cfg["cloud"]["epochs_per_round"] = int(args.epochs_per_round)
    if args.base_epochs is not None:
        cfg["cloud"]["base_epochs"] = int(args.base_epochs)
    elif "base_epochs" not in cfg["cloud"]:
        cfg["cloud"]["base_epochs"] = int(
            cfg["vae"].get("initial_epochs", 30))
    if args.lr_schedule is not None:
        cfg["cloud"]["lr_schedule"] = str(args.lr_schedule)
    if args.no_init_fit:
        cfg["cloud"]["init_fit"] = False
    cfg["_run_tag"] = args.tag

    for seed in [int(s) for s in str(args.seeds).split(",") if s.strip()]:
        print(f"[raw] {cfg['dataset']} seed={seed}", flush=True)
        result = run_one(cfg, seed, args.tag, quiet=args.quiet)
        out_dir = os.path.join(cfg["results_dir"], cfg["dataset"], "raw", "iid")
        os.makedirs(out_dir, exist_ok=True)
        path = f"{out_dir}/raw_upload_{args.tag}_seed{seed}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
        print(f"[raw] saved {path} "
              f"online_avg={result['summary']['avg_online_acc']:.2f}",
              flush=True)


if __name__ == "__main__":
    main()
