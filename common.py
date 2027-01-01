"""共享工具: 指标计算"""

import os
import sys

# cuBLAS 可复现性（必须早于首次 CUDA 矩阵乘）
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def macro_f1(pred, y, num_classes):
    from sklearn.metrics import f1_score
    return f1_score(y.cpu().numpy(), pred.cpu().numpy(),
                    average="macro", labels=list(range(num_classes)),
                    zero_division=0) * 100
