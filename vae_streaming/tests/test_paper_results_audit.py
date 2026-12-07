"""反例测试：缺失字段、重复轮次、错误指纹、字节不守恒。

这些测试只构造最小 run JSON，不读取真实结果或 GPU。
"""
import copy
import os
import sys

import pytest

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "paper_results", "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import _audit  # noqa: E402


def _run(ds="cifar10", representation="vae"):
    rounds = []
    for t in range(80):
        rounds.append({
            "round": t, "acc": 1.0, "f1": 1.0, "test_loss": 1.0,
            "val_acc": 1.0, "n_current": 10, "n_replay": 0,
            "encoder_version": 0, "encoder_sha1": "abc123",
            "vae_updated": False, "anchor_drift": {"n_anchors": 0},
            "cloud": {"n_train": 10, "epochs_per_round": 1, "steps": 1},
            "sync": {"bytes": {"theoretical_bytes": 100}},
        })
    if representation == "raw":
        for r in rounds:
            r.pop("n_current")
            r["upload"] = {"n": 10}
            r["sync_bytes"] = 100
            r["sync"] = None
    return {
        "summary": {
            "seed": 42, "dataset": ds, "num_rounds": 80,
            "partial": False, "representation": representation,
            "method": "synthetic", "initial_upload_bytes": 0,
            "cumulative_upload_bytes": 80 * 100,
        },
        "stream": {
            "dataset": ds, "n_base": 10, "round_sizes": [10] * 80,
            "base_class_counts": [1] * (10 if ds == "cifar10" else 100),
        },
        "communication": {"entries": [
            {"round": t, "theoretical_bytes": 100} for t in range(80)]},
        "rounds": rounds,
    }


def test_validate_run_accepts_minimal_vae():
    rs = _audit.validate_run(_run(), "cifar10", "synthetic", 42)
    assert len(rs) == 80


def test_validate_run_accepts_raw_upload_n():
    rs = _audit.validate_run(_run(representation="raw"),
                             "cifar10", "synthetic", 42)
    assert len(rs) == 80


def test_validate_run_rejects_missing_accuracy():
    o = _run()
    o["rounds"][7].pop("acc")
    with pytest.raises(ValueError, match="缺少 acc"):
        _audit.validate_run(o, "cifar10", "synthetic", 42)


def test_validate_run_rejects_duplicate_round():
    o = _run()
    o["rounds"][5] = copy.deepcopy(o["rounds"][4])
    with pytest.raises(ValueError, match="轮次"):
        _audit.validate_run(o, "cifar10", "synthetic", 42)


def test_validate_run_rejects_empty_encoder_sha1():
    o = _run()
    o["rounds"][12]["encoder_sha1"] = None
    with pytest.raises(ValueError, match="encoder_sha1"):
        _audit.validate_run(o, "cifar10", "synthetic", 42)


def test_comm_entries_rejects_byte_mismatch():
    o = _run()
    o["summary"]["cumulative_upload_bytes"] += 1
    with pytest.raises(ValueError, match="不守恒"):
        _audit.comm_entries(o)


def test_comm_entries_rejects_duplicate_round():
    o = _run()
    o["communication"]["entries"][3]["round"] = 2
    with pytest.raises(ValueError, match="重复通信记录"):
        _audit.comm_entries(o)


def test_validate_run_rejects_wrong_seed():
    o = _run()
    with pytest.raises(ValueError, match="seed 不一致"):
        _audit.validate_run(o, "cifar10", "synthetic", 43)
