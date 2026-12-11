"""ASRT-Net for binary VEED emotion recognition."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .emt import EmT


class AdaptiveBandGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(10, 10), nn.GELU(), nn.Linear(10, 5))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        descriptor = torch.cat((x.mean(-2), (x.square().mean(-2) + 1e-8).sqrt()), -1)
        gains = 1 + 0.1 * torch.tanh(self.net(descriptor))
        return x * gains.unsqueeze(-2)


class SEElectrodes(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(62, 7, bias=False), nn.ReLU(), nn.Linear(7, 62, bias=False), nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x.mean(-1)).unsqueeze(-1)


class RecalibratedGE2(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.attention = SEElectrodes()
        self.gate_logit = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, adj):
        weights = self.attention(x)
        ratio = 0.2 * self.gate_logit.sigmoid()
        return self.original(x + ratio * x * (2 * weights - 1), adj)


class RotaryAttention(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.to_qkv = original.to_qkv
        self.STA = original.STA
        self.to_out = original.to_out
        self.heads = original.heads
        self.scale = original.scale

    @staticmethod
    def rotate(x):
        frames, dim = x.shape[-2:]
        positions = torch.arange(frames, device=x.device, dtype=x.dtype)
        dimensions = torch.arange(0, dim, 2, device=x.device, dtype=x.dtype)
        angle = positions[:, None] / (10000 ** (dimensions / dim))
        even, odd = x[..., ::2], x[..., 1::2]
        return torch.stack(
            (even * angle.cos() - odd * angle.sin(), even * angle.sin() + odd * angle.cos()), -1
        ).flatten(-2)

    def forward(self, x):
        batch, frames, _ = x.shape
        q, k, v = [
            part.reshape(batch, frames, self.heads, -1).transpose(1, 2)
            for part in self.to_qkv(x).chunk(3, -1)
        ]
        scores = (self.rotate(q) @ self.rotate(k).transpose(-1, -2)) * self.scale
        weighted = self.STA(scores.softmax(-1) @ v)
        return self.to_out(weighted.transpose(1, 2).reshape(batch, frames, -1))


class MultiScaleTemporalFFN(nn.Module):
    def __init__(self, original_ffn):
        super().__init__()
        self.original_ffn = original_ffn
        kernels = (3, 5, 9)
        self.depthwise = nn.ModuleList(
            [nn.Conv1d(32, 32, kernel, padding=kernel // 2, groups=32) for kernel in kernels]
        )
        self.scale_logits = nn.Parameter(torch.zeros(len(kernels)))
        self.project = nn.Linear(32, 32)
        fraction = 0.02 / 0.2
        self.ratio_logit = nn.Parameter(torch.tensor(math.log(fraction / (1 - fraction))))

    def forward(self, x):
        base = self.original_ffn(x)
        weights = self.scale_logits.softmax(0)
        local = sum(weight * conv(x.transpose(1, 2)) for weight, conv in zip(weights, self.depthwise))
        local = self.project(F.gelu(local.transpose(1, 2)))
        reference_rms = base.detach().square().mean(-1, keepdim=True).sqrt()
        local_rms = (local.square().mean(-1, keepdim=True) + 1e-8).sqrt()
        correction = 0.2 * self.ratio_logit.sigmoid() * reference_rms * local / local_rms
        return base + correction


class ASRTNet(nn.Module):
    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.core = EmT(
            layers_graph=[1, 2], layers_transformer=8, num_adj=2, num_chan=62,
            num_feature=5, hidden_graph=32, K=4, num_head=16, dim_head=32,
            dropout=0.25, num_class=2, graph2token="Linear", encoder_type="Cheby", alpha=0.25,
        )
        with torch.random.fork_rng():
            torch.manual_seed(seed + 1001)
            self.band = AdaptiveBandGate()
        for index, (attention, ff) in enumerate(self.core.transformer.layers):
            with torch.random.fork_rng():
                torch.manual_seed(seed + 3001 + index)
                ff.fn = MultiScaleTemporalFFN(ff.fn)
            attention.fn = RotaryAttention(attention.fn)
        with torch.random.fork_rng():
            torch.manual_seed(seed + 2001)
            self.core.GE2 = RecalibratedGE2(self.core.GE2)
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0.20

    def forward(self, x):
        if x.ndim != 4 or x.shape[-2:] != (62, 5):
            raise ValueError(f"Expected input shaped (batch, frames, 62, 5), got {tuple(x.shape)}.")
        return self.core(self.band(x))


def build_asrt_net(*, seed=20261112):
    """Build the VEED ASRT-Net model with 713,684 trainable parameters."""
    return ASRTNet(seed)
