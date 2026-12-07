"""云端分类头：Linear / MLP / 小 ResNet（原图直传基线用）。"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import macro_f1


class LinearCloud(nn.Module):
    def __init__(self, dim=1024, num_classes=10):
        super().__init__()
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x):
        return self.fc(x)


class MLPCloud(nn.Module):
    def __init__(self, dim=1024, hidden=512, num_classes=10, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, x):
        return self.net(x)


class _BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.down = None
        if stride != 1 or cin != cout:
            self.down = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False),
                nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        r = x if self.down is None else self.down(x)
        return F.relu(y + r)


class SmallResNet(nn.Module):
    """CIFAR 小号 ResNet（3×32×32），输入为展平像素时自动 reshape。

    用于原图直传基线的云端分类器：卷积结构提供图像先验，
    与 VAE 特征使用的 MLP 头区分开。
    """

    def __init__(self, dim=3072, num_classes=10, width=64,
                 blocks=(2, 2, 2)):
        super().__init__()
        if int(dim) != 3 * 32 * 32:
            raise ValueError(f"SmallResNet 需要 3x32x32 输入, 实际 dim={dim}")
        self.in_shape = (3, 32, 32)
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 3, 1, 1, bias=False),
            nn.BatchNorm2d(width), nn.ReLU(inplace=True))
        stages = []
        cin = width
        for i, (cout, n) in enumerate(zip((width, width * 2, width * 4),
                                          blocks)):
            for j in range(n):
                stages.append(_BasicBlock(
                    cin, cout, stride=2 if (i and j == 0) else 1))
                cin = cout
        self.stages = nn.Sequential(*stages)
        self.fc = nn.Linear(cin, num_classes)

    def forward(self, x):
        if x.dim() == 2:
            x = x.view(-1, *self.in_shape)
        x = self.stem(x)
        x = self.stages(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


def build_cloud(head, dim, num_classes):
    if head == "linear":
        return LinearCloud(dim, num_classes)
    if head == "mlp":
        return MLPCloud(dim, 512, num_classes)
    if head in ("resnet", "resnet_small"):
        return SmallResNet(dim, num_classes)
    raise ValueError(head)


@torch.no_grad()
def evaluate_cloud_classifier(model, features, labels, num_classes=10, batch=512):
    dev = next(model.parameters()).device
    model.eval()
    preds = []
    x = features.float()
    for i in range(0, x.size(0), batch):
        preds.append(model(x[i:i + batch].to(dev)).argmax(1).cpu())
    p = torch.cat(preds)
    y = labels.long().cpu()
    return {"acc": (p == y).float().mean().item() * 100,
            "f1": macro_f1(p, y, num_classes), "pred": p}
