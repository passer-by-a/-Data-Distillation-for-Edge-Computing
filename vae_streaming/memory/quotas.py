"""按类配额分配（最大余数法）。"""
import numpy as np


def allocate_quotas(labels, M, num_classes):
    """按类别样本数比例分配，最大余数法；保证精确总和 M 且每类 ≥1。

    当 M > 可用样本数时按同一比例放大配额（不走 q ≤ count 的限制），
    实际代表由 initialize_representatives 的确定性补齐规则填充。
    """
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=num_classes).astype(np.int64)
    n = int(counts.sum())
    raw = M * counts / max(n, 1)
    q = np.floor(raw).astype(np.int64)
    q = np.maximum(q, 1)

    if M > n:
        # 超采样：每类配额可大于该类样本数，按最大余数补/减到 M
        rem = raw - np.floor(raw)
        order = sorted(range(num_classes), key=lambda c: (-rem[c], c))
        i = 0
        while q.sum() < M:
            q[order[i % num_classes]] += 1
            i += 1
        while q.sum() > M:
            j = int(np.argmax(q))
            if q[j] <= 1:
                raise RuntimeError("配额分配失败")
            q[j] -= 1
        return q

    # 先处理超出（极少见）
    while q.sum() > M:
        excess = np.where(q > 1)[0]
        j = excess[np.argmin(raw[excess] - np.floor(raw[excess]))]
        q[j] -= 1
    # 再补足：余数大的优先，平手取 class id 小
    rem = raw - np.floor(raw)
    order = sorted(range(num_classes), key=lambda c: (-rem[c], c))
    i = 0
    while q.sum() < M:
        c = order[i % num_classes]
        if q[c] < counts[c]:
            q[c] += 1
        i += 1
        if i > 10 * num_classes:
            raise RuntimeError("配额分配失败")
    return q
