import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    device = timesteps.device
    half = dim // 2
    if half <= 0:
        return timesteps.float().unsqueeze(-1)
    freqs = torch.exp(
        -math.log(10000)
        * torch.arange(0, half, device=device, dtype=torch.float32)
        / max(half - 1, 1)
    )
    args = timesteps.float()[:, None] * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class ResBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        time_emb_dim: int,
        groups: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()
        g1 = min(groups, in_ch)
        while in_ch % g1 != 0 and g1 > 1:
            g1 -= 1
        g2 = min(groups, out_ch)
        while out_ch % g2 != 0 and g2 > 1:
            g2 -= 1
        self.norm1 = nn.GroupNorm(g1, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Linear(time_emb_dim, out_ch)
        self.norm2 = nn.GroupNorm(g2, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        h = h + self.time_proj(self.act(t_emb))[:, :, None, None]
        h = self.conv2(self.act(self.norm2(h)))
        h = self.dropout(h)
        return h + self.skip(x)


class SelfAttention(nn.Module):
    def __init__(self, ch: int, num_heads: int = 4):
        super().__init__()
        g = min(8, ch)
        while ch % g != 0 and g > 1:
            g -= 1
        self.norm = nn.GroupNorm(g, ch)
        self.num_heads = max(1, min(num_heads, ch))
        while ch % self.num_heads != 0 and self.num_heads > 1:
            self.num_heads -= 1
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_in = x
        x_n = self.norm(x)
        qkv = self.qkv(x_n)
        qkv = qkv.reshape(b, 3, self.num_heads, c // self.num_heads, h * w)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        q = q.permute(0, 1, 3, 2)
        k = k.permute(0, 1, 3, 2)
        v = v.permute(0, 1, 3, 2)
        scale = (c // self.num_heads) ** -0.5
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
        out = torch.matmul(attn, v)
        out = out.permute(0, 1, 3, 2).reshape(b, c, h, w)
        return x_in + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 4, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class UNet(nn.Module):
    def __init__(
        self,
        img_channels: int = 3,
        base_ch: int = 64,
        time_dim: int = 256,
        dropout: float = 0.0,
        num_classes: int = 0,
        attn_8x8: bool = False,
    ):
        super().__init__()
        self.base_ch = base_ch
        self.num_classes = int(num_classes)
        self.time_mlp = nn.Sequential(
            nn.Linear(base_ch, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        # Класс-условная генерация: индекс num_classes зарезервирован под "null" (CFG).
        self.class_emb = (
            nn.Embedding(self.num_classes + 1, time_dim) if self.num_classes > 0 else None
        )

        self.conv_in = nn.Conv2d(img_channels, base_ch, 3, padding=1)

        self.down1_block1 = ResBlock(base_ch, base_ch, time_dim, dropout=dropout)
        self.down1_block2 = ResBlock(base_ch, base_ch, time_dim, dropout=dropout)
        self.down1_down = Downsample(base_ch)

        self.down2_block1 = ResBlock(base_ch, base_ch * 2, time_dim, dropout=dropout)
        self.down2_block2 = ResBlock(base_ch * 2, base_ch * 2, time_dim, dropout=dropout)
        self.down2_attn = SelfAttention(base_ch * 2)
        self.down2_down = Downsample(base_ch * 2)

        self.down3_block1 = ResBlock(base_ch * 2, base_ch * 2, time_dim, dropout=dropout)
        self.down3_block2 = ResBlock(base_ch * 2, base_ch * 2, time_dim, dropout=dropout)
        self.down3_attn = SelfAttention(base_ch * 2) if attn_8x8 else None

        self.mid1 = ResBlock(base_ch * 2, base_ch * 2, time_dim, dropout=dropout)
        self.mid_attn = SelfAttention(base_ch * 2)
        self.mid2 = ResBlock(base_ch * 2, base_ch * 2, time_dim, dropout=dropout)

        self.up3_block1 = ResBlock(
            base_ch * 2 + base_ch * 2, base_ch * 2, time_dim, dropout=dropout
        )
        self.up3_block2 = ResBlock(base_ch * 2, base_ch * 2, time_dim, dropout=dropout)
        self.up3_attn = SelfAttention(base_ch * 2) if attn_8x8 else None
        self.up3_up = Upsample(base_ch * 2)

        self.up2_block1 = ResBlock(
            base_ch * 2 + base_ch * 2, base_ch * 2, time_dim, dropout=dropout
        )
        self.up2_block2 = ResBlock(base_ch * 2, base_ch, time_dim, dropout=dropout)
        self.up2_attn = SelfAttention(base_ch)
        self.up2_up = Upsample(base_ch)

        self.up1_block1 = ResBlock(base_ch + base_ch, base_ch, time_dim, dropout=dropout)
        self.up1_block2 = ResBlock(base_ch, base_ch, time_dim, dropout=dropout)

        g_out = min(8, base_ch)
        while base_ch % g_out != 0 and g_out > 1:
            g_out -= 1
        self.norm_out = nn.GroupNorm(g_out, base_ch)
        self.conv_out = nn.Conv2d(base_ch, img_channels, 3, padding=1)

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None
    ) -> torch.Tensor:
        if t.dim() == 0:
            t = t.unsqueeze(0).expand(x.shape[0])
        t_emb = sinusoidal_embedding(t, self.base_ch)
        t_emb = self.time_mlp(t_emb)
        if self.class_emb is not None:
            if y is None:
                y = torch.full(
                    (x.shape[0],), self.num_classes, device=x.device, dtype=torch.long
                )
            t_emb = t_emb + self.class_emb(y)

        x0 = self.conv_in(x)

        d1 = self.down1_block1(x0, t_emb)
        d1 = self.down1_block2(d1, t_emb)
        h = self.down1_down(d1)

        d2 = self.down2_block1(h, t_emb)
        d2 = self.down2_block2(d2, t_emb)
        d2 = self.down2_attn(d2)
        h = self.down2_down(d2)

        d3 = self.down3_block1(h, t_emb)
        d3 = self.down3_block2(d3, t_emb)
        if self.down3_attn is not None:
            d3 = self.down3_attn(d3)

        h = self.mid1(d3, t_emb)
        h = self.mid_attn(h)
        h = self.mid2(h, t_emb)

        h = self.up3_block1(torch.cat([h, d3], dim=1), t_emb)
        h = self.up3_block2(h, t_emb)
        if self.up3_attn is not None:
            h = self.up3_attn(h)
        h = self.up3_up(h)

        h = self.up2_block1(torch.cat([h, d2], dim=1), t_emb)
        h = self.up2_block2(h, t_emb)
        h = self.up2_attn(h)
        h = self.up2_up(h)

        h = self.up1_block1(torch.cat([h, d1], dim=1), t_emb)
        h = self.up1_block2(h, t_emb)

        out = self.conv_out(F.silu(self.norm_out(h)))
        return out
