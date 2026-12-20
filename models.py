import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
import torchvision.models as tv_models

# 自动将 HuggingFace/扩展模型缓存对齐至 TORCH_HOME 同级目录（如 D:\AppCaches\Models），避免占用 C 盘
_torch_hub_parent = Path(torch.hub.get_dir()).resolve().parent
os.environ.setdefault("HF_HOME", str(_torch_hub_parent / "huggingface"))

DINOV2_VITS14_REG4_URL = (
    "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth"
)

EMBEDDING_DIM = 192
SEGMENT_DIM = 64
SEGMENT_WEIGHTS = (0.40, 0.35, 0.25)  # gestalt, micro_margin_venation, outer_mature_ring
SEGMENT_SLICES = {
    "gestalt": (0, 64),
    "micro": (64, 128),
    "outer": (128, 192),
}


# --- 空间注意力正则化 ---
def compute_tv_loss(attention_masks):
    """按空间网格面积归一化的总变差损失，促使注意力掩膜连续成块。"""
    height, width = attention_masks.shape[-2:]
    area_scale = (height * width) / 49.0
    h_diff = torch.abs(attention_masks[:, :, 1:, :] - attention_masks[:, :, :-1, :])
    w_diff = torch.abs(attention_masks[:, :, :, 1:] - attention_masks[:, :, :, :-1])
    return (h_diff.mean() + w_diff.mean()) * area_scale


def compute_orthogonality_loss(attn_softmax, epsilon=1e-8):
    attn_fp32 = attn_softmax.float()
    B, K, _ = attn_fp32.size()
    attn_norm = attn_fp32 / (attn_fp32.norm(dim=-1, keepdim=True) + epsilon)
    sim_matrix = torch.bmm(attn_norm, attn_norm.transpose(1, 2))
    mask = torch.ones(K, K, device=attn_fp32.device) - torch.eye(K, device=attn_fp32.device)
    loss_orth = (sim_matrix * mask.unsqueeze(0)).sum(dim=(1, 2)) / (K * (K - 1))
    return loss_orth.mean()


def compute_attention_entropy_loss(attention_masks, foreground_mask, target_entropy=0.55):
    """防止空间注意力头坍缩为孤立单点。"""
    masks_fp32 = attention_masks.float()
    height, width = masks_fp32.shape[-2:]
    valid = F.adaptive_avg_pool2d(foreground_mask.float(), (height, width)) > 0.10
    valid_count = valid.flatten(1).sum(dim=1).clamp(min=2).float()

    probs = masks_fp32.clamp_min(1e-12)
    entropy = -(probs * probs.log()).sum(dim=(2, 3))
    normalized_entropy = entropy / valid_count.log().unsqueeze(1)
    return F.relu(target_entropy - normalized_entropy).pow(2).mean()


# --- 纯 PyTorch 原生 DINOv2 ViT-S/14-reg4 主干（精确匹配官方权重并支持 FlashAttention） ---
class _DinoLayerScale(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class _DinoAttention(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).reshape(B, N, C)
        return self.proj(attn_out)


class _DinoMlp(nn.Module):
    def __init__(self, in_features: int = 384, hidden_features: int = 1536):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _DinoPatchEmbed(nn.Module):
    def __init__(self, patch_size: int = 14, in_chans: int = 3, embed_dim: int = 384):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor):
        feat = self.proj(x)
        h_p, w_p = feat.shape[-2:]
        tokens = feat.flatten(2).transpose(1, 2)
        return tokens, h_p, w_p


class _DinoBlock(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _DinoAttention(dim, num_heads=num_heads)
        self.ls1 = _DinoLayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _DinoMlp(dim, int(dim * mlp_ratio))
        self.ls2 = _DinoLayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class DinoV2ViTS14Reg(nn.Module):
    """DINOv2 ViT-S/14 with 4 register tokens (LVD-142M self-supervised pretraining)."""

    def __init__(self, pretrained: bool = True, freeze_blocks: int = 8):
        super().__init__()
        self.embed_dim = 384
        self.patch_size = 14
        self.freeze_blocks = int(freeze_blocks)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, 384))
        self.register_tokens = nn.Parameter(torch.zeros(1, 4, 384))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1370, 384))
        self.mask_token = nn.Parameter(torch.zeros(1, 384))
        self.patch_embed = _DinoPatchEmbed(patch_size=14, in_chans=3, embed_dim=384)
        self.blocks = nn.ModuleList([
            _DinoBlock(dim=384, num_heads=6, mlp_ratio=4.0) for _ in range(12)
        ])
        self.norm = nn.LayerNorm(384, eps=1e-6)

        if pretrained:
            state = torch.hub.load_state_dict_from_url(
                DINOV2_VITS14_REG4_URL,
                map_location="cpu",
                weights_only=True,
            )
            self.load_state_dict(state, strict=True)

        self.configure_freezing(self.freeze_blocks)

    def configure_freezing(self, freeze_blocks: int = 8):
        self.freeze_blocks = max(0, min(12, int(freeze_blocks)))
        frozen_Header = (
            [self.cls_token, self.register_tokens, self.pos_embed, self.mask_token]
            + list(self.patch_embed.parameters())
        )
        for p in frozen_Header:
            p.requires_grad = (self.freeze_blocks == 0)
        for idx, blk in enumerate(self.blocks):
            req = idx >= self.freeze_blocks
            for p in blk.parameters():
                p.requires_grad = req
        for p in self.norm.parameters():
            p.requires_grad = True

    def _interpolate_pos_encoding(self, tokens: torch.Tensor, h_p: int, w_p: int) -> torch.Tensor:
        npatch = tokens.shape[1] - 1
        N = self.pos_embed.shape[1] - 1
        if npatch == N and h_p == w_p:
            return self.pos_embed.to(tokens.dtype)
        class_pos = self.pos_embed[:, :1].float()
        patch_pos = self.pos_embed[:, 1:].float()
        dim = tokens.shape[-1]
        m0 = int(math.isqrt(N))
        patch_pos = F.interpolate(
            patch_pos.reshape(1, m0, m0, dim).permute(0, 3, 1, 2),
            size=(h_p, w_p),
            mode="bicubic",
            align_corners=False,
        )
        patch_pos = patch_pos.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos, patch_pos), dim=1).to(tokens.dtype)

    def _embed_and_run_stem(self, sub_x: torch.Tensor):
        b_sub = sub_x.shape[0]
        patches, h_p, w_p = self.patch_embed(sub_x)
        cls_tok = self.cls_token.expand(b_sub, -1, -1).to(patches.dtype)
        tok = torch.cat((cls_tok, patches), dim=1)
        tok = tok + self._interpolate_pos_encoding(tok, h_p, w_p)
        reg_tok = self.register_tokens.expand(b_sub, -1, -1).to(tok.dtype)
        tok = torch.cat((tok[:, :1], reg_tok, tok[:, 1:]), dim=1)
        for idx in range(self.freeze_blocks):
            tok = self.blocks[idx](tok)
        return tok, h_p, w_p

    def forward_frozen_stem(self, x: torch.Tensor):
        _, _, H, W = x.shape
        if (H % self.patch_size != 0) or (W % self.patch_size != 0):
            target_h = max(self.patch_size, round(H / self.patch_size) * self.patch_size)
            target_w = max(self.patch_size, round(W / self.patch_size) * self.patch_size)
            x = F.interpolate(x, size=(target_h, target_w), mode="bicubic", align_corners=False)

        if self.freeze_blocks > 0:
            tok_chunks = []
            h_p, w_p = 0, 0
            with torch.no_grad():
                for sub_x in x.split(32, dim=0):
                    sub_tok, h_p, w_p = self._embed_and_run_stem(sub_x)
                    tok_chunks.append(sub_tok)
            return torch.cat(tok_chunks, dim=0).detach(), h_p, w_p

        return self._embed_and_run_stem(x)

    def forward_trainable_tail(self, tok: torch.Tensor, h_p: int, w_p: int, use_inner_ckpt: bool = True):
        B = tok.shape[0]
        for idx in range(self.freeze_blocks, len(self.blocks)):
            if use_inner_ckpt and self.training and tok.requires_grad:
                tok = grad_checkpoint(self.blocks[idx], tok, use_reentrant=False)
            else:
                tok = self.blocks[idx](tok)
        tok = self.norm(tok)
        cls_out = tok[:, 0]
        patch_tokens = tok[:, 5:]
        patch_map = patch_tokens.transpose(1, 2).reshape(B, self.embed_dim, h_p, w_p)
        return cls_out, patch_map

    def forward(self, x: torch.Tensor):
        tok, h_p, w_p = self.forward_frozen_stem(x)
        return self.forward_trainable_tail(tok, h_p, w_p, use_inner_ckpt=True)


class HighFreqMicroConvSidecar(nn.Module):
    """
    轻量级高分辨微距卷积旁路（基于 ConvNeXt-Tiny 前两阶，LayerNorm + 7x7 滑动大核）：
    在步幅 4 (98x98) 与步幅 8 (49x49) 尺度上捕捉叶缘微齿、单根顶芒、纤毛/枯膜与平行纵脉纹。
    """

    def __init__(self, out_channels: int = 192, pretrained: bool = True):
        super().__init__()
        weights = tv_models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        base = tv_models.convnext_tiny(weights=weights)
        # features[0..1]: stride-4 (96ch); features[2..3]: stride-8 (192ch)
        self.stage_s4 = nn.Sequential(base.features[0], base.features[1])
        self.stage_s8 = nn.Sequential(base.features[2], base.features[3])
        self.fuse = nn.Sequential(
            nn.Conv2d(96 + 192, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(1, out_channels),
            nn.GELU(),
        )

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        f_s4 = self.stage_s4(x)
        f_s8 = self.stage_s8(f_s4)
        # 平均池化与最大池化各半：最大池化专门保留细微毛刺与单根顶芒尖峰响应
        s4_avg = F.adaptive_avg_pool2d(f_s4, f_s8.shape[-2:])
        s4_max = F.adaptive_max_pool2d(f_s4, f_s8.shape[-2:])
        s4_down = 0.5 * (s4_avg + s4_max)
        return self.fuse(torch.cat([s4_down, f_s8], dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            # 按32张子块执行重计算检查点，将98x98/49x49倒残差峰值显存从8GB+压至1GB以内且梯度完全等价
            chunks = []
            for sub_x in x.split(32, dim=0):
                chunks.append(grad_checkpoint(self._forward_impl, sub_x, use_reentrant=False))
            return torch.cat(chunks, dim=0)
        return self._forward_impl(x)


class DualStreamPhenotypeBackbone(nn.Module):
    """Combines DINOv2 global part topology (28x28) with ConvNeXt high-freq micro-textures (49x49)."""

    def __init__(self, pretrained: bool = True, freeze_dino_blocks: int = 8):
        super().__init__()
        self.dino = DinoV2ViTS14Reg(pretrained=pretrained, freeze_blocks=freeze_dino_blocks)
        self.micro_sidecar = HighFreqMicroConvSidecar(out_channels=192, pretrained=pretrained)

    def forward(self, x: torch.Tensor):
        cls_dino, map_dino = self.dino(x)
        map_micro = self.micro_sidecar(x)
        return cls_dino, map_dino, map_micro


class PartAttentionAndGating(nn.Module):
    def __init__(self, in_channels: int = 384, num_parts: int = 4):
        super().__init__()
        self.num_parts = num_parts
        self.channel_dropout = nn.Dropout2d(p=0.15)
        self.attention_conv = nn.Conv2d(in_channels, num_parts, kernel_size=1)
        self.gating_fc = nn.ModuleList([nn.Linear(in_channels, 1) for _ in range(num_parts)])
        self.temperature = 3.5

    def forward(self, feature_map: torch.Tensor, fg_mask: torch.Tensor):
        B, _, H, W = feature_map.size()
        feat_dropped = self.channel_dropout(feature_map)
        attn_logits = self.attention_conv(feat_dropped).float()

        attn_flat = attn_logits.view(B, self.num_parts, -1) / self.temperature
        valid_flat = fg_mask.view(B, -1) > 0.05
        empty_samples = valid_flat.sum(dim=1) == 0
        if empty_samples.any():
            valid_flat = valid_flat.clone()
            valid_flat[empty_samples] = True
        attn_flat = attn_flat.masked_fill(~valid_flat.unsqueeze(1), -1e4)

        attn_softmax = F.softmax(attn_flat, dim=-1)
        attention_masks = attn_softmax.view(B, self.num_parts, H, W)
        masks_cast = attention_masks.to(feature_map.dtype)

        part_features = []
        gates = []
        for k in range(self.num_parts):
            mask_k = masks_cast[:, k, :, :].unsqueeze(1)
            F_k = (feature_map * mask_k).sum(dim=(2, 3))
            g_k = torch.sigmoid(self.gating_fc[k](F_k))
            part_features.append(F_k * g_k)
            gates.append(g_k)

        return torch.cat(part_features, dim=1), attention_masks, gates, attn_softmax


def _masked_mean(feat_map: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    w = mask.to(feat_map.dtype)
    denom = w.sum(dim=(2, 3)).clamp(min=1e-5)
    return (feat_map * w).sum(dim=(2, 3)) / denom


def _masked_mean_std(feat_map: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Simultaneously pool first-order mean and second-order spatial oscillation std."""
    f32 = feat_map.float()
    w = mask.float()
    denom = w.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
    mean = (f32 * w).sum(dim=(2, 3), keepdim=True) / denom
    var = (((f32 - mean) ** 2) * w).sum(dim=(2, 3), keepdim=True) / denom
    std = torch.sqrt(var.clamp(min=1e-5))
    return torch.cat([mean.flatten(1), std.flatten(1)], dim=1).to(feat_map.dtype)


def _anatomical_masks(fg_grid: torch.Tensor):
    """
    Derive zero-annotation botanical region masks on an HxW foreground grid:
    - rim_mask: outer leaf-margin & tip contour band (teeth, cilia, terminal awns, papery tips)
    - interior_mask: blade & window interior (venation confluence, striations, tubercles)
    - outer_ring: outer mature-leaf annulus (resilient to central young-leaf etiolation)
    """
    B, _, H, W = fg_grid.shape
    hard = (fg_grid > 0.12).float()
    empty = hard.sum(dim=(2, 3), keepdim=True) < 1.0
    if empty.any():
        hard = torch.where(empty, torch.ones_like(hard), hard)

    eroded = -F.max_pool2d(-hard, kernel_size=5, stride=1, padding=2)
    rim = (hard - eroded).clamp(min=0.0)
    rim_empty = rim.sum(dim=(2, 3), keepdim=True) < 1.0
    rim = torch.where(rim_empty, hard, rim)

    interior = eroded
    int_empty = interior.sum(dim=(2, 3), keepdim=True) < 1.0
    interior = torch.where(int_empty, hard, interior)

    ys = torch.linspace(-1.0, 1.0, H, device=fg_grid.device, dtype=torch.float32).view(1, 1, H, 1)
    xs = torch.linspace(-1.0, 1.0, W, device=fg_grid.device, dtype=torch.float32).view(1, 1, 1, W)
    mass = hard.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
    cy = (hard * ys).sum(dim=(2, 3), keepdim=True) / mass
    cx = (hard * xs).sum(dim=(2, 3), keepdim=True) / mass
    dist = torch.sqrt(((ys - cy) ** 2 + (xs - cx) ** 2).clamp(min=1e-8))
    # Equivalent foreground radius in [-1, 1]^2 coordinates (total canvas area = 4.0)
    eq_radius = torch.sqrt((4.0 * mass / (math.pi * H * W)).clamp(min=1e-4))
    r_norm = dist / eq_radius
    outer_ring = hard * ((r_norm >= 0.52).float())
    out_empty = outer_ring.sum(dim=(2, 3), keepdim=True) < 1.0
    outer_ring = torch.where(out_empty, hard, outer_ring)
    return hard, rim, interior, outer_ring


class _SegmentHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, out_dim: int = SEGMENT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(p=0.15),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x).float(), p=2, dim=1)


class TemperamentOmicsNet(nn.Module):
    """
    方案 B 双路结构化表型网络（总嵌入 192 维 = 3 x 64 维分段单位向量加权拼接）：
    - 段 1 (0:64, 权重 0.40): DINOv2 全局株型 + 4 头门控器官注意力（整体莲座气质与空间对应）
    - 段 2 (64:128, 权重 0.35): 49x49 高频微距旁路的【叶缘轮廓带 + 叶腹窗脉区】均值/标准差（微齿、顶芒、纤毛、平行纵脉）
    - 段 3 (128:192, 权重 0.25): 外圈成熟老叶环的 DINOv2 + 高频纹理特征（抵抗中心嫩叶徒长与包拢形变）
    """

    def __init__(self, num_parts: int = 4, pretrained: bool = True, freeze_dino_blocks: int = 8):
        super().__init__()
        self.embedding_dim = EMBEDDING_DIM
        self.backbone = DualStreamPhenotypeBackbone(
            pretrained=pretrained, freeze_dino_blocks=freeze_dino_blocks
        )
        self.part_fusion = PartAttentionAndGating(384, num_parts=num_parts)

        # 段 1: cls(384) + dino_fg_mean(384) + 4 * part_heads(1536) = 2304 -> 64
        self.gestalt_head = _SegmentHead(384 * (2 + num_parts), hidden_dim=384, out_dim=SEGMENT_DIM)
        # 段 2: rim_mean_std(384) + interior_mean_std(384) = 768 -> 64
        self.micro_head = _SegmentHead(192 * 4, hidden_dim=256, out_dim=SEGMENT_DIM)
        # 段 3: outer_dino_mean(384) + outer_micro_mean_std(384) = 768 -> 64
        self.outer_head = _SegmentHead(384 + 192 * 2, hidden_dim=256, out_dim=SEGMENT_DIM)

    def parameter_groups(self, backbone_lr: float = 2.5e-5, head_lr: float = 2.0e-4, weight_decay: float = 1e-4):
        dino_trainable = [p for p in self.backbone.dino.parameters() if p.requires_grad]
        micro_trainable = [p for p in self.backbone.micro_sidecar.parameters() if p.requires_grad]
        head_trainable = (
            list(self.part_fusion.parameters())
            + list(self.gestalt_head.parameters())
            + list(self.micro_head.parameters())
            + list(self.outer_head.parameters())
        )
        groups = []
        if dino_trainable:
            groups.append({"params": dino_trainable, "lr": backbone_lr, "weight_decay": weight_decay})
        if micro_trainable:
            groups.append({"params": micro_trainable, "lr": backbone_lr * 2.5, "weight_decay": weight_decay})
        groups.append({"params": head_trainable, "lr": head_lr, "weight_decay": weight_decay})
        return groups

    @staticmethod
    def _infer_fg_mask(x: torch.Tensor, fg_mask: torch.Tensor | None) -> torch.Tensor:
        if fg_mask is not None:
            return fg_mask.float()
        bg_mask = (
            (x[:, 0:1, :, :] < -1.5)
            & (x[:, 1:2, :, :] < -1.5)
            & (x[:, 2:3, :, :] < -1.5)
        )
        return (~bg_mask).float()

    def project_from_spatial_maps(
        self,
        cls_dino: torch.Tensor,
        map_dino: torch.Tensor,
        map_micro: torch.Tensor,
        fg_mask: torch.Tensor,
    ):
        fg_28 = F.adaptive_avg_pool2d(fg_mask, map_dino.shape[-2:])
        hard_28, _, _, outer_28 = _anatomical_masks(fg_28)

        fg_49 = F.adaptive_avg_pool2d(fg_mask, map_micro.shape[-2:])
        _, rim_49, int_49, outer_49 = _anatomical_masks(fg_49)

        dino_fg_mean = _masked_mean(map_dino, hard_28)
        parts_cat, masks, gates, attn_softmax = self.part_fusion(map_dino, hard_28)
        z_gestalt = self.gestalt_head(torch.cat([cls_dino, dino_fg_mean, parts_cat], dim=1))

        rim_ms = _masked_mean_std(map_micro, rim_49)
        int_ms = _masked_mean_std(map_micro, int_49)
        z_micro = self.micro_head(torch.cat([rim_ms, int_ms], dim=1))

        outer_dino = _masked_mean(map_dino, outer_28)
        outer_micro = _masked_mean_std(map_micro, outer_49)
        z_outer = self.outer_head(torch.cat([outer_dino, outer_micro], dim=1))

        w_g, w_m, w_o = (math.sqrt(w) for w in SEGMENT_WEIGHTS)
        z_full = F.normalize(
            torch.cat([w_g * z_gestalt, w_m * z_micro, w_o * z_outer], dim=1),
            p=2,
            dim=1,
        )
        segments = {"gestalt": z_gestalt, "micro": z_micro, "outer": z_outer}
        return z_full, segments, masks, gates, attn_softmax

    def extract_backbone_macro_vector(
        self,
        x: torch.Tensor,
        fg_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Extract pre-projector visual representation (DINOv2 Block-11 global/foreground
        + 49x49 micro-texture rim/interior statistics) prior to MLP Simplex-ETF orthogonalization,
        preserving macro-taxonomic hierarchy for dendrogram clustering.
        """
        fg = self._infer_fg_mask(x, fg_mask)
        cls_dino, map_dino, map_micro = self.backbone(x)
        fg_28 = (F.adaptive_avg_pool2d(fg, map_dino.shape[-2:]) > 0.12).float()
        empty_28 = fg_28.sum(dim=(2, 3), keepdim=True) < 1.0
        if empty_28.any():
            fg_28 = torch.where(empty_28, torch.ones_like(fg_28), fg_28)
        mean_dino = _masked_mean(map_dino.float(), fg_28)

        fg_49 = F.adaptive_avg_pool2d(fg, map_micro.shape[-2:])
        _, rim_49, int_49, _ = _anatomical_masks(fg_49)
        rim_ms = _masked_mean_std(map_micro.float(), rim_49)
        int_ms = _masked_mean_std(map_micro.float(), int_49)

        return F.normalize(
            torch.cat(
                [
                    0.50 * F.normalize(cls_dino.float(), p=2, dim=1),
                    0.50 * F.normalize(mean_dino, p=2, dim=1),
                    0.35 * F.normalize(rim_ms, p=2, dim=1),
                    0.35 * F.normalize(int_ms, p=2, dim=1),
                ],
                dim=1,
            ),
            p=2,
            dim=1,
        )

    def _forward_trainable_chunk(
        self,
        sub_x: torch.Tensor,
        sub_tok: torch.Tensor,
        sub_fg: torch.Tensor,
        h_p: int,
        w_p: int,
    ):
        cls_dino, map_dino = self.backbone.dino.forward_trainable_tail(
            sub_tok, h_p, w_p, use_inner_ckpt=False
        )
        map_micro = self.backbone.micro_sidecar._forward_impl(sub_x)
        z, segs, masks, _, attn_softmax = self.project_from_spatial_maps(
            cls_dino, map_dino, map_micro, sub_fg
        )
        return z, segs["gestalt"], segs["micro"], segs["outer"], masks, attn_softmax

    def forward(
        self,
        x: torch.Tensor,
        fg_mask: torch.Tensor | None = None,
        return_masks: bool = False,
        return_attention: bool = False,
        return_segments: bool = False,
    ):
        fg = self._infer_fg_mask(x, fg_mask)
        if self.training and x.shape[0] > 16 and not return_masks:
            tok_frozen, h_p, w_p = self.backbone.dino.forward_frozen_stem(x)
            zs, z_gs, z_ms, z_os, mask_list, attn_list = [], [], [], [], [], []
            for sub_x, sub_tok, sub_fg in zip(
                x.split(16, dim=0), tok_frozen.split(16, dim=0), fg.split(16, dim=0)
            ):
                z_c, zg_c, zm_c, zo_c, m_c, a_c = grad_checkpoint(
                    self._forward_trainable_chunk,
                    sub_x,
                    sub_tok,
                    sub_fg,
                    h_p,
                    w_p,
                    use_reentrant=False,
                )
                zs.append(z_c)
                z_gs.append(zg_c)
                z_ms.append(zm_c)
                z_os.append(zo_c)
                mask_list.append(m_c)
                attn_list.append(a_c)
            z = torch.cat(zs, dim=0)
            segments = {
                "gestalt": torch.cat(z_gs, dim=0),
                "micro": torch.cat(z_ms, dim=0),
                "outer": torch.cat(z_os, dim=0),
            }
            masks = torch.cat(mask_list, dim=0)
            attn_softmax = torch.cat(attn_list, dim=0)
        else:
            cls_dino, map_dino, map_micro = self.backbone(x)
            z, segments, masks, gates, attn_softmax = self.project_from_spatial_maps(
                cls_dino, map_dino, map_micro, fg
            )
            if return_masks:
                return z, masks, gates

        if return_attention and return_segments:
            return z, segments, attn_softmax, masks
        if return_attention:
            return z, attn_softmax, masks
        if return_segments:
            return z, segments
        return z


def score_with_component_reranking(
    query_vec: np.ndarray,
    proto_matrix: np.ndarray,
    veto_weight: float = 0.28,
):
    """
    两阶段分项一致性复核（慢思考重排）：
    当嵌入为 192 维三段式向量时，拆分【整体株型段】【叶缘与窗纹微观段】【外圈成熟叶段】：
    - 阶段 1 计算基础加权余弦相似度；
    - 阶段 2 对“仅靠整体圆球/敞口株型撞衫，但叶缘微齿或窗纹微观段明显违和”的候选施加一致性惩罚，
      并返回三个分项相似度及栽培状态/复合群冲突标记。
    """
    q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
    P = np.asarray(proto_matrix, dtype=np.float32)
    if P.ndim == 1:
        P = P.reshape(1, -1)
    q_norm = q / max(float(np.linalg.norm(q)), 1e-8)
    P_norm = P / np.clip(np.linalg.norm(P, axis=1, keepdims=True), 1e-8, None)
    base_sim = (P_norm @ q_norm).astype(np.float32)

    if q.shape[0] != EMBEDDING_DIM or P.shape[1] != EMBEDDING_DIM:
        return {
            "final_scores": base_sim,
            "base_scores": base_sim,
            "gestalt_scores": base_sim,
            "micro_scores": base_sim,
            "outer_scores": base_sim,
            "veto_penalties": np.zeros_like(base_sim),
        }

    def _norm_slice(arr, s0, s1):
        sub = arr[..., s0:s1]
        if sub.ndim == 1:
            return sub / max(float(np.linalg.norm(sub)), 1e-8)
        return sub / np.clip(np.linalg.norm(sub, axis=1, keepdims=True), 1e-8, None)

    qg = _norm_slice(q, *SEGMENT_SLICES["gestalt"])
    qm = _norm_slice(q, *SEGMENT_SLICES["micro"])
    qo = _norm_slice(q, *SEGMENT_SLICES["outer"])

    Pg = _norm_slice(P, *SEGMENT_SLICES["gestalt"])
    Pm = _norm_slice(P, *SEGMENT_SLICES["micro"])
    Po = _norm_slice(P, *SEGMENT_SLICES["outer"])

    s_g = (Pg @ qg).astype(np.float32)
    s_m = (Pm @ qm).astype(np.float32)
    s_o = (Po @ qo).astype(np.float32)

    top_k = min(8, len(base_sim))
    top_pool = np.argsort(-base_sim)[:top_k]
    best_pool_micro = float(s_m[top_pool].max()) if top_k > 0 else 0.0

    # 违和感惩罚：整体株型分高、但叶缘/窗纹微观分显著偏低（既低于自身株型分，又落后于候选池最优微观匹配）
    internal_mismatch = np.maximum(0.0, s_g - s_m - 0.06)
    relative_micro_deficit = np.maximum(0.0, best_pool_micro - s_m - 0.04)
    # 仅在确实存在微观明显落差时触发否决惩罚
    trigger = (internal_mismatch > 0.0) & (relative_micro_deficit > 0.0)
    penalty = np.where(
        trigger,
        veto_weight * (0.60 * internal_mismatch + 0.40 * relative_micro_deficit),
        0.0,
    ).astype(np.float32)
    final_scores = (base_sim - penalty).astype(np.float32)

    return {
        "final_scores": final_scores,
        "base_scores": base_sim,
        "gestalt_scores": s_g,
        "micro_scores": s_m,
        "outer_scores": s_o,
        "veto_penalties": penalty,
    }


class LargeMarginMultiViewLoss(nn.Module):
    """
    解耦变种监督、变种内多态松弛与物种软先验的大间隔对比损失：
    1. 同变种样本不预设固定子簇数量：紧凑单态类群自动对全体同类植株均匀拉近，
       多态类群按局部相似度聚焦近邻同型样本，并将同变种远距异型样本排除在负样本分母外，
       既不强压成单点，也不误作负样本排斥；
    2. 同物种不同变种仅由 alpha 控制负样本排斥松弛度，保留物种级非凸表型流形。
    """

    def __init__(
        self,
        global_affinity_matrix,
        id_to_idx_map,
        temperature=0.1,
        alpha=0.0,
        margin=0.15,
        self_view_weight=0.65,
        polymorphic_tau=0.15,
        polymorphic_pivot_drop=0.15,
    ):
        super().__init__()
        self.temperature = float(temperature)
        self.alpha = float(alpha)
        self.margin = float(margin)
        self.self_view_weight = float(self_view_weight)
        self.polymorphic_tau = float(polymorphic_tau)
        self.polymorphic_pivot_drop = float(polymorphic_pivot_drop)
        self.register_buffer("global_affinity", global_affinity_matrix)
        self.id_to_idx = id_to_idx_map
        self.cached_masks = {}

    def forward(self, features, labels, sample_weights=None):
        features = F.normalize(features.float(), p=2, dim=1)
        batch_size = features.shape[0] // 2
        device = features.device

        if batch_size not in self.cached_masks:
            W_instance = torch.eye(batch_size, device=device).repeat(2, 2)
            logits_mask = torch.ones_like(W_instance) - torch.eye(
                2 * batch_size, device=device
            )
            self.cached_masks[batch_size] = (W_instance, logits_mask)

        W_instance, logits_mask = self.cached_masks[batch_size]
        labels_cat = torch.cat([labels, labels], dim=0)
        idx = [self.id_to_idx[l.item()] for l in labels_cat]
        W_tax = self.global_affinity[idx][:, idx]

        same_taxon_mask = (W_tax >= 0.99).float() * logits_mask
        same_species_diff_taxon_mask = (
            (W_tax > 0.01) & (W_tax < 0.99)
        ).float() * logits_mask
        self_pair_mask = W_instance * logits_mask
        other_same_taxon_mask = (same_taxon_mask - self_pair_mask).clamp_min(0.0)

        cosine_sim = torch.matmul(features, features.T).clamp(-1.0, 1.0)

        if self.polymorphic_tau > 0.0:
            sim_det = cosine_sim.detach()
            self_denom = self_pair_mask.sum(dim=1, keepdim=True)
            has_self = self_denom > 0.5
            self_sim = (sim_det * self_pair_mask).sum(dim=1, keepdim=True) / self_denom.clamp(min=1.0)
            pivot = torch.where(
                has_self,
                self_sim - self.polymorphic_pivot_drop,
                torch.full_like(self_sim, 0.70),
            )
            rel_logits = ((sim_det - pivot) / self.polymorphic_tau).clamp(-20.0, 20.0)
            other_aff = torch.exp(rel_logits) * other_same_taxon_mask
            W_pos = other_aff + (self.self_view_weight * self_pair_mask)
            compat_gate = torch.sigmoid(rel_logits)
            effective_margin_mask = self_pair_mask + (other_same_taxon_mask * compat_gate)
        else:
            W_pos = other_same_taxon_mask + (self.self_view_weight * self_pair_mask)
            effective_margin_mask = same_taxon_mask

        sum_W_pos = W_pos.sum(dim=1, keepdim=True).clamp(min=1e-9)
        Q_target = W_pos / sum_W_pos

        penalized_sim = cosine_sim - (effective_margin_mask * self.margin)
        sim_scaled = penalized_sim / self.temperature

        same_species_neg_weight = max(0.15, min(1.0, 1.0 - 1.7 * self.alpha))
        neg_only_mask = (logits_mask - same_taxon_mask).clamp_min(0.0)
        denom_weights = (
            neg_only_mask
            - same_species_diff_taxon_mask * (1.0 - same_species_neg_weight)
        ).clamp_min(0.0)
        no_neg_rows = denom_weights.sum(dim=1, keepdim=True) <= 1e-12
        if no_neg_rows.any():
            denom_weights = torch.where(no_neg_rows, logits_mask, denom_weights)

        denom_log_weights = torch.where(
            denom_weights > 0,
            torch.log(denom_weights.clamp_min(1e-12)),
            torch.full_like(denom_weights, -1e9),
        )
        log_neg_denom = torch.logsumexp(
            (cosine_sim / self.temperature) + denom_log_weights, dim=1, keepdim=True
        )
        log_prob = sim_scaled - torch.logaddexp(sim_scaled, log_neg_denom)

        loss_per_anchor = -(Q_target * log_prob).sum(dim=1)
        if sample_weights is None:
            return loss_per_anchor.mean()

        weights = torch.cat([sample_weights, sample_weights], dim=0).to(
            device=device, dtype=torch.float32
        )
        normalized_weights = weights.clone()
        for label in labels_cat.unique():
            class_mask = labels_cat == label
            class_mean = weights[class_mask].mean().clamp_min(1e-8)
            normalized_weights[class_mask] = weights[class_mask] / class_mean
        normalized_weights = normalized_weights.clamp(0.35, 2.0)
        return (
            loss_per_anchor * normalized_weights
        ).sum() / normalized_weights.sum().clamp_min(1e-8)
