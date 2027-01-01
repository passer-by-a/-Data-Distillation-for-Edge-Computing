"""固定随机 MLP 特征映射：分布匹配（DM）的随机特征空间。

随机网络参数初始化后完全冻结，梯度只穿过合成特征；不同映射由独立种子
生成，避免影响调用方的全局随机数状态。
"""
import torch
import torch.nn as nn


class RandomMLP(nn.Module):
    def __init__(self, input_dim=1024, hidden_dim=2048, output_dim=1024,
                 seed=0):
        super().__init__()
        # 固定初始化，不影响调用方的全局 RNG
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.net = nn.Sequential(
                nn.Linear(int(input_dim), int(hidden_dim)),
                nn.GELU(),
                nn.Linear(int(hidden_dim), int(output_dim)),
            )
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def forward(self, x):
        return self.net(x)


class ResidualMLP(nn.Module):
    """残差随机 MLP：f(x) = x + MLP(x)

    输出维度必须等于输入维度；残差支路让梯度可以近似恒等回传，
    缓解深层随机映射在合成特征上的梯度衰减。
    """

    def __init__(self, input_dim=1024, hidden_dim=2048, output_dim=1024,
                 seed=0):
        super().__init__()
        if int(output_dim) != int(input_dim):
            raise ValueError("ResidualMLP 要求 output_dim == input_dim")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.net = nn.Sequential(
                nn.Linear(int(input_dim), int(hidden_dim)),
                nn.GELU(),
                nn.Linear(int(hidden_dim), int(output_dim)),
            )
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def forward(self, x):
        return x + self.net(x)


class MultiRandomMLP(nn.Module):
    """多个独立随机映射，forward 返回 [K, N, D] 的堆叠特征"""

    def __init__(self, n_mappings=3, input_dim=1024, hidden_dim=2048,
                 output_dim=1024, seed=0):
        super().__init__()
        self.n_mappings = int(n_mappings)
        self.nets = nn.ModuleList([
            RandomMLP(input_dim, hidden_dim, output_dim, seed=int(seed) + i)
            for i in range(self.n_mappings)])

    def forward(self, x):
        return torch.stack([net(x) for net in self.nets], dim=0)
