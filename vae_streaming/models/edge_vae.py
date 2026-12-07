"""EdgeVAE: 16ch × 8×8 潜空间（3× 压缩）的卷积自编码器

结构:
  Encoder: 32→16→8 (n_down=2), 全程 64 通道 → 1×1 投影到 latent_dim 通道
  latent = [N, 16, 8, 8] = 1024 元素, 适配边缘
  Decoder: 1×1 上采样回 3×32×32, 输出 tanh

仅保留模型定义；训练与数据加载由 vae_streaming 的在线流程负责。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ResBlock(nn.Module):
    """残差块: Conv → BN → ReLU → Conv → BN, 加跳跃连接"""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


# ============================================================
# 编码器: 32×32 → 16×16 → 8×8 (全程 64 通道)
# ============================================================

class EdgeEncoder(nn.Module):
    def __init__(self, in_channels=3, latent_dim=16, base_channels=64, n_down=2):
        super().__init__()
        c = base_channels

        # [3, 32, 32] → [c, 32, 32]
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )

        # 每个 down: ResBlock + 4×4 stride2 下采样 + BN  (32→16→8)
        down = []
        for _ in range(n_down):
            down.append(nn.Sequential(
                ResBlock(c, c),
                nn.Conv2d(c, c, 4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c),
                nn.ReLU(inplace=True),
            ))
        self.down = nn.ModuleList(down)

        # 8×8 处两个残差块提特征
        self.mid = nn.Sequential(ResBlock(c, c), ResBlock(c, c))

        # 1×1 投影到潜空间 mu / logvar
        self.mu_conv = nn.Conv2d(c, latent_dim, 1)
        self.logvar_conv = nn.Conv2d(c, latent_dim, 1)

    def forward(self, x):
        h = self.conv1(x)
        for d in self.down:
            h = d(h)
        h = self.mid(h)
        mu = self.mu_conv(h)
        logvar = self.logvar_conv(h).clamp(-8, 8)
        return mu, logvar


# ============================================================
# 解码器: 8×8 → 16×16 → 32×32
# ============================================================

class EdgeDecoder(nn.Module):
    def __init__(self, latent_dim=16, out_channels=3, base_channels=64, n_down=2):
        super().__init__()
        c = base_channels

        # [latent_dim, 8, 8] → [c, 8, 8]
        self.in_conv = nn.Sequential(
            nn.Conv2d(latent_dim, c, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )

        # 8×8 处两个残差块
        self.mid = nn.Sequential(ResBlock(c, c), ResBlock(c, c))

        # 每个 up: ConvT 4×4 stride2 + BN + ResBlock (8→16→32)
        up = []
        for _ in range(n_down):
            up.append(nn.Sequential(
                nn.ConvTranspose2d(c, c, 4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c),
                nn.ReLU(inplace=True),
                ResBlock(c, c),
            ))
        self.up = nn.ModuleList(up)

        # 32×32: 降通道残差 + 3×3 出图 (tanh)
        self.out_conv = nn.Sequential(
            ResBlock(c, c // 2),
            nn.Conv2d(c // 2, out_channels, 3, padding=1),
        )

    def forward(self, z):
        h = self.in_conv(z)
        h = self.mid(h)
        for u in self.up:
            h = u(h)
        return torch.tanh(self.out_conv(h))


# ============================================================
# 完整 EdgeVAE
# ============================================================

class EdgeVAE(nn.Module):
    """变分自编码器 (小通道 × 8×8 布局)

    forward 返回 (recon, z, logits, mu, logvar),
    distill.py 与各评估脚本共用一套 API。
    """

    def __init__(self, in_channels=3, latent_dim=16, num_classes=10,
                 base_channels=64, n_down=2):
        super().__init__()
        self.encoder = EdgeEncoder(in_channels, latent_dim, base_channels, n_down)
        self.decoder = EdgeDecoder(latent_dim, in_channels, base_channels, n_down)
        self.latent_dim = latent_dim
        self.spatial_size = 32 // (2 ** n_down)  # 固定 8

        # 分类头: conv(latent→64) + GAP + FC (在 8×8 上做 3×3 卷积再池化, 塑造判别性)
        self.classifier = nn.Sequential(
            nn.Conv2d(latent_dim, base_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(base_channels, num_classes),
        )

    def encode_mu_logvar(self, x):
        """图片 → (mu, logvar)"""
        return self.encoder(x)

    def reparameterize(self, mu, logvar):
        """重参数化采样: z = mu + eps * exp(0.5*logvar)"""
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def encode(self, x):
        """图片 → 采样潜变量 (VAE 训练用)"""
        mu, logvar = self.encoder(x)
        return self.reparameterize(mu, logvar)

    def encode_mu(self, x):
        """图片 → 确定性潜变量 mu (蒸馏/评估用, 无随机性)"""
        return self.encoder(x)[0]

    def decode(self, z):
        """潜变量 → 图片"""
        return self.decoder(z)

    def classify(self, z):
        """潜变量 → 类别预测"""
        return self.classifier(z)

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        logits = self.classify(z)
        return recon, z, logits, mu, logvar
