import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import math
from math import ceil
from typing import Optional


##Group Norm setting
def safe_gn(num_channels: int, prefer_groups: int = 16) -> nn.GroupNorm:
    """Safely choose a GroupNorm group count that divides num_channels."""
    g = min(prefer_groups, num_channels)
    while g > 1 and (num_channels % g != 0):
        g //= 2
    return nn.GroupNorm(g, num_channels)




##Conv → Group Norm → ReLU
class Conv2D(nn.Module):
    def __init__(self, in_c, out_c, kernel_size=3, padding=1, dilation=1, bias=False,
                 act=True, use_gn=True, gn_groups=16):
        super().__init__()
        self.act = act
        norm = safe_gn(out_c, gn_groups) if use_gn else nn.BatchNorm2d(out_c)
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size, stride=1, padding=padding,
                      dilation=dilation, bias=bias),
            norm
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        return self.relu(x) if self.act else x


def make_dils_heavy_from_shallow(level: int,
                                 base=(1, 2, 3),
                                 grow: int = 1,
                                 max_d: int = 7):
    b1, b2, b3 = base
    d1 = b1
    d2 = min(b2 + level * grow, max_d)
    d3 = min(b3 + 2 * level * grow, max_d)
    return (d1, d2, d3)


def make_dils_lite_from_shallow(level: int,
                                base=(1, 2),
                                grow: float = 0.5,
                                max_d: int = 5):
    b1, b2 = base
    inc = int(round(level * grow))  # level=0→0, 1→1, 2→1, 3→2
    d1 = b1
    d2 = min(b2 + inc, max_d)
    return (d1, d2)


##conv_block (for decoder1) — SADM-style
class conv_block(nn.Module):
    def __init__(self, in_c, out_c, gn_groups=16,
                 spa_kernel=7,
                 grouped_fuse=True,
                 dils=(1, 2, 3)):
        super().__init__()
        self.stem = Conv2D(in_c, out_c, 3, padding=1, use_gn=True, gn_groups=gn_groups)

        d1, d2, d3 = dils
        self.branch_small = nn.Sequential(
            nn.Conv2d(out_c, out_c, 3, padding=d1, dilation=d1, groups=out_c, bias=False),
            safe_gn(out_c, gn_groups), nn.SiLU(inplace=True)
        )
        self.branch_medium = nn.Sequential(
            nn.Conv2d(out_c, out_c, 3, padding=d2, dilation=d2, groups=out_c, bias=False),
            safe_gn(out_c, gn_groups), nn.SiLU(inplace=True)
        )
        self.branch_large = nn.Sequential(
            nn.Conv2d(out_c, out_c, 3, padding=d3, dilation=d3, groups=out_c, bias=False),
            safe_gn(out_c, gn_groups), nn.SiLU(inplace=True)
        )

        g = (max(1, out_c // 16) if grouped_fuse else 1)
        self.fuse_pw = nn.Conv2d(out_c, out_c, kernel_size=1, groups=g, bias=False)
        self.fuse_gn = safe_gn(out_c, gn_groups)
        self.fuse_act = nn.SiLU(inplace=True)

        #self.attn = nn.Identity()
        self.attn = nn.Identity()
        self.residual = nn.Sequential(nn.Conv2d(in_c, out_c, 1, bias=False),
                                      safe_gn(out_c, gn_groups))
        self._init_projection_identity(in_c, out_c)

    def _init_projection_identity(self, in_c, out_c):
        conv = self.residual[0];
        gn = self.residual[1]
        with torch.no_grad():
            conv.weight.zero_()
            for i in range(min(in_c, out_c)):
                conv.weight[i, i, 0, 0] = 1.0
            if hasattr(gn, "weight") and gn.weight is not None: gn.weight.fill_(1.0)
            if hasattr(gn, "bias") and gn.bias is not None: gn.bias.zero_()

    def forward(self, x):
        identity = self.residual(x)
        z = self.stem(x)

        y = self.branch_small(z)
        y = y + self.branch_medium(z)
        y = y + self.branch_large(z)

        y = self.fuse_act(self.fuse_gn(self.fuse_pw(y)))
        y = self.attn(y)

        return F.silu(y + identity)


##Lite conv_block(for Encoder2/Decoder2)
class conv_block_lite(nn.Module):
    def __init__(self, in_c, out_c,
                 gn_groups=16, spa_k=5, ratio=0.75,
                 dils=(1, 2)):
        super().__init__()
        mid = max(32, int(out_c * ratio))
        self.stem = nn.Sequential(
            nn.Conv2d(in_c, mid, 1, bias=False),
            safe_gn(mid, gn_groups),
            nn.SiLU(inplace=True),
        )
        d1, d2 = dils
        self.b1 = nn.Sequential(
            nn.Conv2d(mid, mid, 3, padding=d1, dilation=d1, groups=mid, bias=False),
            safe_gn(mid, gn_groups), nn.SiLU(inplace=True)
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(mid, mid, 3, padding=d2, dilation=d2, groups=mid, bias=False),
            safe_gn(mid, gn_groups), nn.SiLU(inplace=True)
        )
        g = max(1, out_c // 16)
        self.fuse = nn.Sequential(
            nn.Conv2d(mid, out_c, kernel_size=1, groups=g, bias=False),
            safe_gn(out_c, gn_groups), nn.SiLU(inplace=True),
        )
        #self.attn = nn.Identity()
        self.attn = nn.Identity()
        self.residual = nn.Sequential(nn.Conv2d(in_c, out_c, 1, bias=False),
                                      safe_gn(out_c, gn_groups))
        self._init_projection_identity(in_c, out_c)
        self.act = nn.SiLU(inplace=True)

    def _init_projection_identity(self, in_c, out_c):
        conv, gn = self.residual[0], self.residual[1]
        with torch.no_grad():
            conv.weight.zero_()
            for i in range(min(in_c, out_c)):
                conv.weight[i, i, 0, 0] = 1.0
            if hasattr(gn, "weight") and gn.weight is not None: gn.weight.fill_(1.0)
            if hasattr(gn, "bias") and gn.bias is not None: gn.bias.zero_()

    def forward(self, x):
        r = self.residual(x)
        x = self.stem(x)
        x = self.b1(x) + self.b2(x)
        x = self.fuse(x)
        x = self.attn(x)
        return self.act(x + r)


##ASPP
class SA_HPF(nn.Module):
    """
    SA-HPF Auto (no tuning knobs, CNN-only):
    - 固定 3 個多尺度 DW-dilation 分支（d=1/2/3），避免你去手調 dils
    - 第 4 分支改成「High-Pass 殘差」：hp = z - GAP(z) (broadcast)，減少 global oversmooth、邊界更利
    - gate 改成 sigmoid + normalize（不需要 tau 溫度參數）
    - 仍保留便宜 refine + learnable residual alpha（讓模型自己決定注入強度）
    """
    def __init__(self, in_c: int, out_c: int, mid: int = None, gn_groups: int = 16):
        super().__init__()
        mid = int(mid or out_c)

        self.pre = nn.Sequential(
            nn.Conv2d(in_c, mid, 1, bias=False),
            safe_gn(mid, gn_groups),
            nn.SiLU(True),
        )

        def dw_pw(d: int):
            return nn.Sequential(
                nn.Conv2d(mid, mid, 3, padding=d, dilation=d, groups=mid, bias=False),
                safe_gn(mid, gn_groups), nn.SiLU(True),
                nn.Conv2d(mid, mid, 1, bias=False),
                safe_gn(mid, gn_groups), nn.SiLU(True),
            )

        # 固定 dilations：更少格點風險，也不用你調
        self.b1 = dw_pw(1)
        self.b2 = dw_pw(2)
        self.b3 = dw_pw(3)

        # gate：DW3x3 提供 local context，輸出 4 個權重
        self.gate = nn.Sequential(
            nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=False),
            safe_gn(mid, gn_groups), nn.SiLU(True),
            nn.Conv2d(mid, 4, 1, bias=True),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(mid, out_c, 1, bias=False),
            safe_gn(out_c, gn_groups),
            nn.SiLU(True),
        )

        # refine：便宜但常對邊界/DSC有感
        self.refine = nn.Sequential(
            nn.Conv2d(out_c, out_c, 3, padding=1, groups=out_c, bias=False),
            safe_gn(out_c, gn_groups), nn.SiLU(True),
            nn.Conv2d(out_c, out_c, 1, bias=False),
            safe_gn(out_c, gn_groups), nn.SiLU(True),
        )

        self.proj = nn.Conv2d(in_c, out_c, 1, bias=False)

        # residual 強度：一開始小一點，避免訓練初期把特徵攪亂
        self.alpha_logit = nn.Parameter(torch.tensor(-1.5))  # sigmoid≈0.18 起步

    @staticmethod
    def _norm4(w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        # w: (B,4,H,W) -> 0~1 並正規化，避免需要 softmax/tau
        w = torch.sigmoid(w)
        return w / (w.sum(dim=1, keepdim=True) + eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.proj(x)
        z = self.pre(x)

        f1 = self.b1(z)
        f2 = self.b2(z)
        f3 = self.b3(z)

        # High-Pass 分支：hp = z - GAP(z)
        g = F.adaptive_avg_pool2d(z, 1)
        g = F.interpolate(g, size=z.shape[2:], mode="bilinear", align_corners=False)
        fhp = z - g

        w = self._norm4(self.gate(z))  # (B,4,H,W)

        # 加一條 identity（z）避免 gate 退化時整體變弱，通常更穩
        z_mix = z + (f1 * w[:, 0:1] +
                     f2 * w[:, 1:2] +
                     f3 * w[:, 2:3] +
                     fhp * w[:, 3:4])

        y = self.refine(self.fuse(z_mix))
        alpha = torch.sigmoid(self.alpha_logit)
        return r + alpha * y

##Encoder/Decoders
class encoder1(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            'convnextv2_base', pretrained=True,
            features_only=True, out_indices=(0, 1, 2, 3)
        )
        self.proj_input = nn.Sequential(
            nn.Conv2d(3, 128, kernel_size=1, bias=False),
            safe_gn(128, 16), nn.ReLU(inplace=True)
        )

    def forward(self, x):
        feats = self.backbone(x)
        bottleneck = feats[3]  # 1024@H/32
        skip0 = feats[2]  # 512
        skip1 = feats[1]  # 256
        skip2 = feats[0]  # 128
        H, W = x.shape[-2:]
        x0_proj = self.proj_input(x)
        skip3 = F.interpolate(x0_proj, size=(H, W), mode='bilinear', align_corners=False)
        return bottleneck, [skip0, skip1, skip2, skip3]


class decoder1(nn.Module):
    def __init__(self):
        super().__init__()
        self.ctx1 = nn.Sequential(
            nn.Conv2d(128, 32, 1, bias=False),
            safe_gn(32, 16), nn.SiLU(True)
        )

        # Upsample: use F.interpolate (no class)
        # 深 → 淺（dilation 仍沿用原本 level=3..0 的規律）
        self.c1 = conv_block(256 + 512, 256, spa_kernel=5, dils=make_dils_heavy_from_shallow(level=3))
        self.c2 = conv_block(256 + 256, 128, spa_kernel=5, dils=make_dils_heavy_from_shallow(level=2))
        self.c3 = conv_block(128 + 128, 64, spa_kernel=5, dils=make_dils_heavy_from_shallow(level=1))
        self.c4 = conv_block(64 + 128, 32, spa_kernel=3, dils=make_dils_heavy_from_shallow(level=0))

    def forward(self, x, skip):
        s1, s2, s3, s4 = skip  # 512, 256, 128, 128

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if x.shape[-2:] != s1.shape[-2:]:
            x = F.interpolate(x, size=s1.shape[-2:], mode='bilinear', align_corners=False)
        x = self.c1(torch.cat([x, s1], dim=1))

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if x.shape[-2:] != s2.shape[-2:]:
            x = F.interpolate(x, size=s2.shape[-2:], mode='bilinear', align_corners=False)
        x = self.c2(torch.cat([x, s2], dim=1))

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if x.shape[-2:] != s3.shape[-2:]:
            x = F.interpolate(x, size=s3.shape[-2:], mode='bilinear', align_corners=False)
        x = self.c3(torch.cat([x, s3], dim=1))

        x = F.interpolate(x, scale_factor=4, mode="bilinear", align_corners=False)
        if x.shape[-2:] != s4.shape[-2:]:
            x = F.interpolate(x, size=s4.shape[-2:], mode='bilinear', align_corners=False)
        x = self.c4(torch.cat([x, s4], dim=1))

        x = x + self.ctx1(s4)
        return x


class DSDown(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 3, stride=2, padding=1, groups=c, bias=False)
        self.pw = nn.Conv2d(c, c, 1, bias=False)
        self.gn = safe_gn(c, 16)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        x = self.dw(x);
        x = self.pw(x);
        x = self.gn(x);
        return self.act(x)


class encoder2(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = conv_block_lite(3, 32, dils=make_dils_lite_from_shallow(level=0), spa_k=5)
        self.c2 = conv_block_lite(32, 64, dils=make_dils_lite_from_shallow(level=1), spa_k=5)
        self.c3 = conv_block_lite(64, 128, dils=make_dils_lite_from_shallow(level=2), spa_k=5)
        self.c4 = conv_block_lite(128, 256, dils=make_dils_lite_from_shallow(level=3), spa_k=3)
        self.d1 = DSDown(32)
        self.d2 = DSDown(64)
        self.d3 = DSDown(128)
        self.d4 = DSDown(256)

    def forward(self, x):
        x1 = self.c1(x);
        p1 = self.d1(x1)
        x2 = self.c2(p1);
        p2 = self.d2(x2)
        x3 = self.c3(p2);
        p3 = self.d3(x3)
        x4 = self.c4(p3);
        p4 = self.d4(x4)
        return p4, [x4, x3, x2, x1]


class decoder2(nn.Module):
    def __init__(self):
        super().__init__()
        self.ctx2 = nn.Sequential(
            nn.Conv2d(32, 32, 1, bias=False),
            safe_gn(32, 16), nn.SiLU(True)
        )

        # Upsample: use F.interpolate (no class)
        # 深 → 淺（dilation 仍沿用原本 level=3..0 的規律）
        self.c1 = conv_block_lite(128 + (512 + 256), 256, spa_k=5, dils=make_dils_lite_from_shallow(level=3))
        self.c2 = conv_block_lite(256 + (256 + 128), 128, spa_k=5, dils=make_dils_lite_from_shallow(level=2))
        self.c3 = conv_block_lite(128 + (128 + 64), 64, spa_k=5, dils=make_dils_lite_from_shallow(level=1))
        self.c4 = conv_block_lite(64 + (128 + 32), 32, spa_k=3, dils=make_dils_lite_from_shallow(level=0))

    def forward(self, x, skip1, skip2):
        # skip1 已在外部 resize 成與 skip2 同尺寸（skip1_d2）
        sc0 = torch.cat([skip1[0], skip2[0]], dim=1)  # 512+256
        sc1 = torch.cat([skip1[1], skip2[1]], dim=1)  # 256+128
        sc2 = torch.cat([skip1[2], skip2[2]], dim=1)  # 128+64
        sc3 = torch.cat([skip1[3], skip2[3]], dim=1)  # 128+32

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if x.shape[-2:] != sc0.shape[-2:]:
            x = F.interpolate(x, size=sc0.shape[-2:], mode='bilinear', align_corners=False)
        x = self.c1(torch.cat([x, sc0], dim=1))

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if x.shape[-2:] != sc1.shape[-2:]:
            x = F.interpolate(x, size=sc1.shape[-2:], mode='bilinear', align_corners=False)
        x = self.c2(torch.cat([x, sc1], dim=1))

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if x.shape[-2:] != sc2.shape[-2:]:
            x = F.interpolate(x, size=sc2.shape[-2:], mode='bilinear', align_corners=False)
        x = self.c3(torch.cat([x, sc2], dim=1))

        x = F.interpolate(x, scale_factor=4, mode="bilinear", align_corners=False)
        if x.shape[-2:] != sc3.shape[-2:]:
            x = F.interpolate(x, size=sc3.shape[-2:], mode='bilinear', align_corners=False)
        x = self.c4(torch.cat([x, sc3], dim=1))

        x = x + self.ctx2(skip2[3])
        return x


# Double U‑Net (simplified)
class build_doubleunet(nn.Module):
    """Double U-Net (simplified gating).

    Simplified gating logic (no extra heuristics).

    Now gating is simply:
        p = sigmoid(y1).detach()
        g = (1-gs)*1 + gs*p
    where gs = self.gate_strength in [0,1].
    """

    def __init__(self):
        super().__init__()
        self.e1 = encoder1()
        self.a1 = SA_HPF(1024, 256)
        self.d1 = decoder1()
        self.y1 = nn.Conv2d(32, 1, 3, padding=1)

        self.e2 = encoder2()
        self.a2 = SA_HPF(256, 128)
        self.d2 = decoder2()
        self.y2 = nn.Conv2d(32, 1, 3, padding=1)

        self.out_fuse = nn.Conv2d(2, 1, 1, bias=True)
        self.gate_strength = 1.0  # can be overwritten by train.py each epoch

        # init fuse head to start close to y2 (safer at beginning)
        with torch.no_grad():
            self.out_fuse.weight.zero_()
            self.out_fuse.weight[0, 0, 0, 0] = 0.25  # y1
            self.out_fuse.weight[0, 1, 0, 0] = 1.00  # y2
            if self.out_fuse.bias is not None:
                self.out_fuse.bias.zero_()

    def forward(self, x):
        x0 = x

        # U-Net #1
        x, skip1 = self.e1(x)
        x = self.a1(x)
        x = self.d1(x, skip1)
        y1_small = self.y1(x)  # logits
        y1 = F.interpolate(y1_small, size=x0.shape[2:], mode='bilinear', align_corners=False)
        # gating (Double U-Net style): use stage1 mask to modulate input
        # method B: keep end-to-end gradients + avoid fully zeroing the input
        mask = torch.sigmoid(y1)  # no detach
        mask = mask.clamp(min=1e-3)
        x1 = x0 * (0.5 + 0.5 * mask)  # 不用學參數也行，至少保留一半原訊號

        # U-Net #2
        x, skip2 = self.e2(x1)
        x = self.a2(x)

        # resize skip1 to match skip2 shapes for decoder2
        skip1_d2 = [F.interpolate(s, size=s2.shape[2:], mode='bilinear', align_corners=False)
                    for s, s2 in zip(skip1, skip2)]
        x = self.d2(x, skip1_d2, skip2)

        y2 = self.y2(x)  # logits
        y2 = F.interpolate(y2, size=x0.shape[2:], mode='bilinear', align_corners=False)

        # learnable fusion (logits): concat [y1, y2] -> 1x1 conv
        y_fuse = self.out_fuse(torch.cat([y1, y2], dim=1))

        return y1, y_fuse


if __name__ == "__main__":
    x = torch.randn(2, 3, 256, 256)
    model = build_doubleunet()
    y1, y_fuse = model(x)
    print(y1.shape, y_fuse.shape)



