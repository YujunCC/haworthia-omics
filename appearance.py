"""Mode-conditioned foreground appearance generation.

The generator is intentionally separate from the metric-learning model. The
metric model supplies per-image mode assignments and one phenotype center per
mode; this module learns a class- and mode-conditioned RGBA autoencoder.
"""

from __future__ import annotations

import math
import os
import random
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

from database import DB_PATH
from segmentation import segmentation_engine
from standard_phenotype import measure_display_metrics


APPEARANCE_FORMAT_VERSION = 2
DEFAULT_PHENOTYPE_DIM = 128


def _foreground_crop(rgb, alpha, margin_ratio=0.10):
    thresholded = alpha.point(lambda value: 255 if value > 12 else 0)
    box = thresholded.getbbox()
    if box is None:
        return rgb, alpha
    left, top, right, bottom = box
    margin = int(max(right - left, bottom - top) * margin_ratio)
    box = (
        max(0, left - margin),
        max(0, top - margin),
        min(rgb.width, right + margin),
        min(rgb.height, bottom + margin),
    )
    return rgb.crop(box), alpha.crop(box)


def _square_rgba(rgb, alpha):
    rgba = rgb.convert("RGBA")
    rgba.putalpha(alpha)
    side = max(rgba.size)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(rgba, ((side - rgba.width) // 2, (side - rgba.height) // 2))
    return canvas


def _canonicalize_long_axis(rgba, minimum_axis_ratio=1.45):
    """Align clearly elongated specimens while leaving rosettes untouched."""
    alpha = np.asarray(rgba.getchannel("A"), dtype=np.float32) / 255.0
    yy, xx = np.nonzero(alpha > 0.12)
    if len(xx) < 32:
        return rgba
    weights = alpha[yy, xx]
    x = xx.astype(np.float32) - np.average(xx, weights=weights)
    y = yy.astype(np.float32) - np.average(yy, weights=weights)
    covariance = np.cov(np.stack([x, y]), aweights=weights)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if eigenvalues[0] <= 1e-6:
        return rgba
    if float(eigenvalues[-1] / eigenvalues[0]) < minimum_axis_ratio:
        return rgba
    major_x, major_y = eigenvectors[:, -1]
    angle = math.degrees(math.atan2(float(major_x), float(major_y)))
    angle = ((angle + 90.0) % 180.0) - 90.0
    return rgba.rotate(
        angle,
        resample=Image.Resampling.BILINEAR,
        expand=False,
        fillcolor=(0, 0, 0, 0),
    )


def prepare_appearance_tensor(orig_path, seg_path, resolution=128, augment=False):
    """Return a centered RGBA tensor with mild, generator-safe augmentation."""
    with Image.open(orig_path) as original:
        rgb = original.convert("RGB")
    with Image.open(seg_path) as segmented:
        alpha = (
            segmented.getchannel("A").copy()
            if "A" in segmented.getbands()
            else Image.new("L", segmented.size, 255)
        )
    if alpha.size != rgb.size:
        alpha = alpha.resize(rgb.size, Image.Resampling.BILINEAR)
    rgb, alpha = _foreground_crop(rgb, alpha)
    rgba = _canonicalize_long_axis(_square_rgba(rgb, alpha))
    rgba = TF.resize(
        rgba,
        [resolution, resolution],
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    )
    if augment:
        if random.random() < 0.5:
            rgba = TF.hflip(rgba)
        rgba = TF.affine(
            rgba,
            angle=random.uniform(-6.0, 6.0),
            translate=[
                int(random.uniform(-0.015, 0.015) * resolution),
                int(random.uniform(-0.015, 0.015) * resolution),
            ],
            scale=random.uniform(0.97, 1.03),
            shear=[0.0, 0.0],
            interpolation=InterpolationMode.BILINEAR,
            fill=(0, 0, 0, 0),
        )
    return TF.to_tensor(rgba).clamp(0.0, 1.0)


def _default_mode_manifest(catalog, image_rows, phenotype_dim):
    modes = []
    image_modes = {}
    by_taxon = defaultdict(list)
    for image_id, tax_id, *_ in image_rows:
        by_taxon[int(tax_id)].append(int(image_id))
    for mode_index, row in enumerate(catalog):
        tax_id = int(row["tax_id"])
        image_ids = by_taxon.get(tax_id, [])
        modes.append({
            "mode_index": mode_index,
            "tax_id": tax_id,
            "mode": 1,
            "sample_count": len(image_ids),
            "support_fraction": 1.0,
            "phenotype_center": [0.0] * phenotype_dim,
        })
        for image_id in image_ids:
            image_modes[str(image_id)] = mode_index
    return {
        "phenotype_dim": phenotype_dim,
        "modes": modes,
        "image_modes": image_modes,
    }


def _normalize_mode_manifest(mode_manifest, catalog, image_rows):
    if not mode_manifest:
        return _default_mode_manifest(
            catalog, image_rows, DEFAULT_PHENOTYPE_DIM
        )
    phenotype_dim = int(
        mode_manifest.get("phenotype_dim", DEFAULT_PHENOTYPE_DIM)
    )
    if phenotype_dim < 1:
        raise ValueError("表型模式维度必须为正整数。")
    modes = []
    for source in mode_manifest.get("modes", []):
        center = list(source.get("phenotype_center", []))
        if len(center) != phenotype_dim:
            raise ValueError("表型模式中心维度与模式清单不一致。")
        modes.append({
            "mode_index": int(source["mode_index"]),
            "tax_id": int(source["tax_id"]),
            "mode": int(source.get("mode", 1)),
            "sample_count": int(source.get("sample_count", 0)),
            "support_fraction": float(source.get("support_fraction", 0.0)),
            "cohesion_mean": float(source.get("cohesion_mean", 0.0)),
            "phenotype_center": [float(value) for value in center],
        })
    expected_indices = list(range(len(modes)))
    actual_indices = sorted(row["mode_index"] for row in modes)
    if actual_indices != expected_indices:
        raise ValueError("表型模式索引必须从 0 连续编号。")
    modes.sort(key=lambda row: row["mode_index"])
    modes_by_taxon = defaultdict(list)
    for row in modes:
        modes_by_taxon[row["tax_id"]].append(row)
    image_modes = {
        str(key): int(value)
        for key, value in mode_manifest.get("image_modes", {}).items()
    }
    for image_id, tax_id, *_ in image_rows:
        if str(image_id) not in image_modes:
            candidates = modes_by_taxon.get(int(tax_id), [])
            if not candidates:
                raise ValueError(f"类群 {tax_id} 没有表型模式。")
            image_modes[str(image_id)] = candidates[0]["mode_index"]
    return {
        "phenotype_dim": phenotype_dim,
        "modes": modes,
        "image_modes": image_modes,
    }


def _generator_quality_metrics(row):
    image_id, _, orig_path, seg_path = row
    try:
        with Image.open(seg_path) as segmented:
            alpha = (
                segmented.getchannel("A")
                if "A" in segmented.getbands()
                else Image.new("L", segmented.size, 255)
            )
            metrics = segmentation_engine.analyze_alpha(alpha, 70)
        metrics.update(measure_display_metrics(orig_path, seg_path))
    except Exception:
        metrics = {
            "quality_score": 0.0,
            "suspicious": True,
            "border_touch_sides": 4,
            "border_touch_bottom": True,
            "edge_foreground_ratio": 1.0,
        }
    return image_id, metrics


def _generator_sample_weight(metrics, minimum_weight=0.12):
    quality = float(np.clip(metrics.get("quality_score", 0.0), 0.0, 1.0))
    weight = 0.18 + 0.82 * quality
    if metrics.get("suspicious", False):
        weight *= 0.70
    touch_count = int(metrics.get("border_touch_sides", 0))
    if metrics.get("border_touch_bottom", False):
        weight *= 0.48
    if touch_count >= 2:
        weight *= 0.68
    edge_ratio = float(metrics.get("edge_foreground_ratio", 0.0))
    if edge_ratio > 0.25:
        weight *= max(0.45, 1.0 - (edge_ratio - 0.25))
    return float(np.clip(weight, minimum_weight, 1.0))


class AppearanceDataset(Dataset):
    def __init__(
            self,
            db_path=DB_PATH,
            resolution=128,
            augment=False,
            quality_aware=True,
            minimum_quality_weight=0.12,
            catalog=None,
            mode_manifest=None,
    ):
        self.resolution = int(resolution)
        self.augment = bool(augment)
        self.samples = []

        conn = sqlite3.connect(db_path)
        taxa = conn.execute(
            """
            SELECT taxonomy.id, taxonomy.species, taxonomy.variant,
                   COUNT(images.id) AS image_count
            FROM taxonomy
            JOIN images ON images.tax_id = taxonomy.id
            GROUP BY taxonomy.id, taxonomy.species, taxonomy.variant
            ORDER BY taxonomy.species COLLATE NOCASE,
                     taxonomy.variant COLLATE NOCASE,
                     taxonomy.id
            """
        ).fetchall()
        if catalog is None:
            self.catalog = [
                {
                    "tax_id": row[0],
                    "species": row[1],
                    "variant": row[2],
                    "image_count": row[3],
                    "class_index": index,
                }
                for index, row in enumerate(taxa)
            ]
        else:
            self.catalog = [dict(row) for row in catalog]
        class_by_tax_id = {
            int(row["tax_id"]): int(row["class_index"])
            for row in self.catalog
        }
        rows = conn.execute(
            "SELECT id, tax_id, orig_path, seg_path FROM images ORDER BY id"
        ).fetchall()
        conn.close()
        valid_rows = [
            row for row in rows
            if int(row[1]) in class_by_tax_id
            and os.path.exists(row[2])
            and os.path.exists(row[3])
        ]

        self.mode_manifest = _normalize_mode_manifest(
            mode_manifest, self.catalog, valid_rows
        )
        self.phenotype_dim = int(self.mode_manifest["phenotype_dim"])
        self.mode_catalog = [dict(row) for row in self.mode_manifest["modes"]]
        mode_by_index = {
            int(row["mode_index"]): row for row in self.mode_catalog
        }
        for row in self.mode_catalog:
            row["class_index"] = class_by_tax_id[row["tax_id"]]
        quality_by_image = {}
        if quality_aware and valid_rows:
            worker_count = min(8, max(2, os.cpu_count() or 2))
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                quality_by_image = dict(
                    executor.map(_generator_quality_metrics, valid_rows)
                )

        suspicious_count = 0
        bottom_touch_count = 0
        weights = []
        for image_id, tax_id, orig_path, seg_path in valid_rows:
            mode_index = int(
                self.mode_manifest["image_modes"][str(image_id)]
            )
            mode_row = mode_by_index.get(mode_index)
            if mode_row is None or int(mode_row["tax_id"]) != int(tax_id):
                raise ValueError("图片的表型模式与类群不一致。")
            metrics = quality_by_image.get(image_id, {})
            if quality_aware:
                quality_weight = _generator_sample_weight(
                    metrics, minimum_quality_weight
                )
                suspicious_count += int(metrics.get("suspicious", False))
                bottom_touch_count += int(
                    metrics.get("border_touch_bottom", False)
                )
            else:
                quality_weight = 1.0
            weights.append(quality_weight)
            self.samples.append((
                orig_path,
                seg_path,
                class_by_tax_id[int(tax_id)],
                mode_index,
                int(tax_id),
                float(quality_weight),
            ))
        self.quality_summary = {
            "enabled": bool(quality_aware),
            "suspicious_count": suspicious_count,
            "bottom_touch_count": bottom_touch_count,
            "mean_weight": float(np.mean(weights)) if weights else 0.0,
            "minimum_weight": minimum_quality_weight,
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        (
            orig_path, seg_path, class_index, mode_index, tax_id, quality_weight
        ) = self.samples[index]
        image = prepare_appearance_tensor(
            orig_path,
            seg_path,
            resolution=self.resolution,
            augment=self.augment,
        )
        phenotype = torch.tensor(
            self.mode_catalog[mode_index]["phenotype_center"],
            dtype=torch.float32,
        )
        return (
            image,
            class_index,
            mode_index,
            tax_id,
            quality_weight,
            phenotype,
        )

    def balanced_sample_weights(self):
        counts = Counter(sample[3] for sample in self.samples)
        return [
            quality_weight / math.sqrt(max(counts[mode_index], 1))
            for _, _, _, mode_index, _, quality_weight in self.samples
        ]


def _group_norm(channels):
    groups = min(8, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class MultimodalAppearanceVAE(nn.Module):
    """Contour-first VAE conditioned on taxon and phenotype-mode center."""

    def __init__(
            self,
            num_classes,
            phenotype_dim=DEFAULT_PHENOTYPE_DIM,
            resolution=128,
            latent_dim=64,
            class_dim=32,
            phenotype_condition_dim=64,
    ):
        super().__init__()
        if resolution < 64 or resolution % 16 != 0:
            raise ValueError("生成分辨率必须不小于 64 且能被 16 整除。")
        self.num_classes = int(num_classes)
        self.phenotype_dim = int(phenotype_dim)
        self.resolution = int(resolution)
        self.latent_dim = int(latent_dim)
        self.class_dim = int(class_dim)
        self.phenotype_condition_dim = int(phenotype_condition_dim)
        self.feature_side = resolution // 16
        self.class_embedding = nn.Embedding(num_classes, class_dim)
        self.phenotype_projection = nn.Sequential(
            nn.Linear(self.phenotype_dim, phenotype_condition_dim),
            nn.LayerNorm(phenotype_condition_dim),
            nn.SiLU(inplace=True),
        )
        encoder_channels = [4, 32, 64, 128, 192]
        encoder_layers = []
        for input_channels, output_channels in zip(
            encoder_channels[:-1], encoder_channels[1:]
        ):
            encoder_layers.extend([
                nn.Conv2d(input_channels, output_channels, 4, 2, 1),
                _group_norm(output_channels),
                nn.SiLU(inplace=True),
            ])
        self.encoder = nn.Sequential(*encoder_layers)
        flattened = 192 * self.feature_side * self.feature_side
        condition_dim = class_dim + phenotype_condition_dim
        self.encoder_fc = nn.Sequential(
            nn.Linear(flattened + condition_dim, 384),
            nn.SiLU(inplace=True),
        )
        self.mu = nn.Linear(384, latent_dim)
        self.logvar = nn.Linear(384, latent_dim)
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim + condition_dim, flattened),
            nn.SiLU(inplace=True),
        )
        decoder_layers = []
        for input_channels, output_channels in zip(
            [192, 128, 64, 32], [128, 64, 32, 32]
        ):
            decoder_layers.extend([
                nn.ConvTranspose2d(input_channels, output_channels, 4, 2, 1),
                _group_norm(output_channels),
                nn.SiLU(inplace=True),
            ])
        self.decoder_trunk = nn.Sequential(*decoder_layers)
        self.alpha_head = nn.Conv2d(32, 1, 3, padding=1)
        self.color_head = nn.Sequential(
            nn.Conv2d(33, 32, 3, padding=1),
            _group_norm(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 3, 1),
        )

    def _condition(self, class_indices, phenotype_features):
        return torch.cat([
            self.class_embedding(class_indices),
            self.phenotype_projection(phenotype_features),
        ], dim=1)

    def encode(self, images, class_indices, phenotype_features):
        features = self.encoder(images).flatten(1)
        hidden = self.encoder_fc(torch.cat([
            features,
            self._condition(class_indices, phenotype_features),
        ], dim=1))
        return self.mu(hidden), self.logvar(hidden).clamp(-10.0, 8.0)

    def decode(self, latent, class_indices, phenotype_features):
        conditioned = torch.cat([
            latent,
            self._condition(class_indices, phenotype_features),
        ], dim=1)
        features = self.decoder_fc(conditioned).view(
            -1, 192, self.feature_side, self.feature_side
        )
        features = self.decoder_trunk(features)
        alpha = self.alpha_head(features).sigmoid()
        color = self.color_head(torch.cat([features, alpha], dim=1)).sigmoid()
        return color, alpha

    def forward(self, images, class_indices, phenotype_features):
        mu, logvar = self.encode(images, class_indices, phenotype_features)
        std = torch.exp(0.5 * logvar)
        latent = mu + torch.randn_like(std) * std
        color, alpha = self.decode(latent, class_indices, phenotype_features)
        return color, alpha, mu, logvar


# Keep the public name import-compatible while making old checkpoints invalid
# through APPEARANCE_FORMAT_VERSION.
ConditionalAppearanceVAE = MultimodalAppearanceVAE


def _gradient_error(predicted, target):
    dx = (predicted[:, :, :, 1:] - predicted[:, :, :, :-1]) - (
        target[:, :, :, 1:] - target[:, :, :, :-1]
    )
    dy = (predicted[:, :, 1:, :] - predicted[:, :, :-1, :]) - (
        target[:, :, 1:, :] - target[:, :, :-1, :]
    )
    return dx.abs().flatten(1).mean(dim=1) + dy.abs().flatten(1).mean(dim=1)


def appearance_loss(color, alpha, target, mu, logvar, quality, beta):
    """Contour, multiscale color, detail, and VAE regularization losses."""
    color = color.float()
    alpha = alpha.float()
    target = target.float()
    mu = mu.float()
    logvar = logvar.float()
    target_color = target[:, :3]
    target_alpha = target[:, 3:4]
    foreground_weight = 0.08 + 0.92 * target_alpha
    rgb = (
        (color - target_color).abs() * foreground_weight
    ).flatten(1).sum(dim=1) / (
        foreground_weight.flatten(1).sum(dim=1).clamp_min(1.0) * 3.0
    )
    predicted_premultiplied = color * alpha
    target_premultiplied = target_color * target_alpha
    multiscale = torch.zeros_like(rgb)
    for scale in (2, 4):
        multiscale += F.avg_pool2d(
            (predicted_premultiplied - target_premultiplied).abs(), scale
        ).flatten(1).mean(dim=1)
    multiscale /= 2.0
    detail = _gradient_error(
        predicted_premultiplied, target_premultiplied
    )
    alpha_safe = alpha.clamp(1e-5, 1.0 - 1e-5)
    alpha_bce = -(
        target_alpha * alpha_safe.log()
        + (1.0 - target_alpha) * torch.log1p(-alpha_safe)
    ).flatten(1).mean(dim=1)
    intersection = (alpha * target_alpha).flatten(1).sum(dim=1)
    dice = 1.0 - (
        (2.0 * intersection + 1.0)
        / (
            alpha.flatten(1).sum(dim=1)
            + target_alpha.flatten(1).sum(dim=1)
            + 1.0
        )
    )
    alpha_edge = _gradient_error(alpha, target_alpha)
    kl = -0.5 * (
        1.0 + logvar - mu.pow(2) - logvar.exp()
    ).mean(dim=1)
    per_sample = (
        rgb
        + 0.35 * multiscale
        + 0.15 * detail
        + alpha_bce
        + 0.60 * dice
        + 0.25 * alpha_edge
        + beta * kl
    )
    quality = quality.to(per_sample.device, dtype=per_sample.dtype)
    quality = quality / quality.mean().clamp_min(1e-6)
    loss = (per_sample * quality).sum() / quality.sum().clamp_min(1e-6)
    return loss, {
        "rgb_loss": float(rgb.mean().detach()),
        "multiscale_loss": float(multiscale.mean().detach()),
        "detail_loss": float(detail.mean().detach()),
        "alpha_loss": float(alpha_bce.mean().detach()),
        "dice_loss": float(dice.mean().detach()),
        "edge_loss": float(alpha_edge.mean().detach()),
        "kl_loss": float(kl.mean().detach()),
    }


def _atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _catalog_signature(catalog):
    return [
        (int(row["tax_id"]), str(row["species"]), str(row["variant"]))
        for row in catalog
    ]


def _mode_signature(mode_manifest):
    modes = tuple(
        (
            int(row["mode_index"]),
            int(row["tax_id"]),
            int(row.get("mode", 1)),
            tuple(round(float(value), 5) for value in row["phenotype_center"]),
        )
        for row in mode_manifest["modes"]
    )
    assignments = tuple(sorted(
        (int(image_id), int(mode_index))
        for image_id, mode_index in mode_manifest["image_modes"].items()
    ))
    return modes, assignments


def compute_mode_latent_centers(
        model, dataset, device, batch_size=64, state_bus=None
):
    dataset.augment = False
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    sums = defaultdict(lambda: torch.zeros(model.latent_dim))
    weights = defaultdict(float)
    model.eval()
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            images, class_indices, mode_indices, _, quality, phenotype = batch
            images = images.to(device, non_blocking=True)
            class_indices = class_indices.to(device, non_blocking=True)
            phenotype = phenotype.to(device, non_blocking=True)
            mu, _ = model.encode(images, class_indices, phenotype)
            for latent, mode_index, sample_weight in zip(
                mu.cpu(), mode_indices.tolist(), quality.tolist()
            ):
                sums[int(mode_index)] += latent * float(sample_weight)
                weights[int(mode_index)] += float(sample_weight)
            if state_bus is not None:
                state_bus["message"] = (
                    "正在固化各变种表型模式的潜在中心："
                    f"{min((batch_index + 1) * batch_size, len(dataset))} / "
                    f"{len(dataset)}"
                )
    return {
        mode_index: sums[mode_index] / max(weights[mode_index], 1e-8)
        for mode_index in sums
    }


def run_appearance_training(
        device,
        state_bus,
        target_epochs,
        batch_size,
        learning_rate,
        beta,
        resolution,
        latent_dim,
        resume,
        model_path,
        checkpoint_path,
        db_path=DB_PATH,
        quality_aware=True,
        mode_manifest=None,
        progress_callback=None,
):
    def publish_progress():
        if progress_callback is not None:
            progress_callback()

    state_bus["message"] = "正在读取并规范化多模式透明前景图库..."
    publish_progress()
    dataset = AppearanceDataset(
        db_path=db_path,
        resolution=resolution,
        augment=True,
        quality_aware=quality_aware,
        mode_manifest=mode_manifest,
    )
    if len(dataset) < 8 or len(dataset.catalog) < 2:
        raise ValueError("生成器训练至少需要 2 个类群和 8 张可用图片。")
    state_bus.update({
        "sample_count": len(dataset),
        "taxon_count": len(dataset.catalog),
        "mode_count": len(dataset.mode_catalog),
        "quality_summary": dataset.quality_summary,
        "resolution": resolution,
        "latent_dim": latent_dim,
    })
    publish_progress()
    model = MultimodalAppearanceVAE(
        num_classes=len(dataset.catalog),
        phenotype_dim=dataset.phenotype_dim,
        resolution=resolution,
        latent_dim=latent_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(target_epochs, 1),
        eta_min=learning_rate * 0.05,
    )
    start_epoch = 0
    history = []
    if resume:
        if not Path(checkpoint_path).is_file():
            raise ValueError("未找到新版多模式生成器断点。")
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=True
        )
        if int(checkpoint.get("format_version", 0)) != APPEARANCE_FORMAT_VERSION:
            raise ValueError("旧版生成器断点不能用于多模式模型，请从头训练。")
        if _catalog_signature(checkpoint["catalog"]) != _catalog_signature(
            dataset.catalog
        ):
            raise ValueError("类群目录已变化，请从头训练多模式生成器。")
        if _mode_signature(checkpoint["mode_manifest"]) != _mode_signature(
            dataset.mode_manifest
        ):
            raise ValueError("表型模式或图片构成已变化，请从头训练生成器。")
        config = checkpoint["config"]
        if (
            int(config["resolution"]) != resolution
            or int(config["latent_dim"]) != latent_dim
            or int(config["phenotype_dim"]) != dataset.phenotype_dim
        ):
            raise ValueError("断点的分辨率或潜在维度与当前设置不一致。")
        model.load_state_dict(checkpoint["model_state"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        scheduler.T_max = max(target_epochs, 1)
        scheduler.eta_min = learning_rate * 0.05
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        history = list(checkpoint.get("history", []))
        if target_epochs <= start_epoch:
            raise ValueError(
                f"断点已完成 {start_epoch} 轮；目标轮次必须更大。"
            )
        state_bus["message"] = f"从 Epoch {start_epoch} 恢复多模式生成器训练。"
        publish_progress()

    sampler = WeightedRandomSampler(
        dataset.balanced_sample_weights(),
        num_samples=len(dataset),
        replacement=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        sampler=sampler,
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=len(dataset) >= batch_size,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    completed = True
    for epoch in range(start_epoch, target_epochs):
        if not state_bus.get("is_training", False):
            completed = False
            break
        model.train()
        state_bus["current_epoch"] = epoch + 1
        state_bus["message"] = "多模式轮廓优先生成器正在收敛..."
        current_beta = beta * min(
            1.0, (epoch + 1) / max(10.0, target_epochs * 0.20)
        )
        totals = defaultdict(float)
        batches = 0
        for batch in loader:
            if not state_bus.get("is_training", False):
                completed = False
                break
            images, class_indices, _, _, quality, phenotype = batch
            images = images.to(device, non_blocking=True)
            class_indices = class_indices.to(device, non_blocking=True)
            quality = quality.to(device, non_blocking=True)
            phenotype = phenotype.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                color, alpha, mu, logvar = model(
                    images, class_indices, phenotype
                )
                loss, components = appearance_loss(
                    color,
                    alpha,
                    images,
                    mu,
                    logvar,
                    quality,
                    current_beta,
                )
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "多模式生成器出现非有限损失，已停止并保护成品模型。"
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            totals["loss"] += float(loss.detach())
            for name, value in components.items():
                totals[name] += value
            batches += 1
        scheduler.step()
        divisor = max(batches, 1)
        epoch_metrics = {
            name: value / divisor for name, value in totals.items()
        }
        history.append({"epoch": epoch + 1, **epoch_metrics})
        state_bus.update(epoch_metrics)
        state_bus["beta"] = current_beta
        state_bus["learning_rate"] = scheduler.get_last_lr()[0]
        publish_progress()
        if not completed or (epoch + 1) % 5 == 0 or epoch + 1 == target_epochs:
            _atomic_torch_save({
                "format_version": APPEARANCE_FORMAT_VERSION,
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "catalog": dataset.catalog,
                "mode_manifest": dataset.mode_manifest,
                "config": {
                    "resolution": resolution,
                    "latent_dim": latent_dim,
                    "class_dim": model.class_dim,
                    "phenotype_dim": model.phenotype_dim,
                    "phenotype_condition_dim": model.phenotype_condition_dim,
                },
                "sample_count": len(dataset),
                "quality_summary": dataset.quality_summary,
                "target_epochs": target_epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "beta": beta,
                "history": history[-100:],
            }, checkpoint_path)
        if not completed:
            break
    if not completed:
        if Path(checkpoint_path).is_file():
            state_bus["message"] = (
                "训练已安全停止；最近新版断点已保存，当前成品未被覆盖。"
            )
        else:
            state_bus["message"] = (
                "任务已在进入首轮训练前安全停止；未创建断点或成品模型。"
            )
        publish_progress()
        return None, None, False

    centers = compute_mode_latent_centers(
        model,
        dataset,
        device,
        batch_size=max(batch_size, 32),
        state_bus=state_bus,
    )
    publish_progress()
    bundle = {
        "format_version": APPEARANCE_FORMAT_VERSION,
        "model_state": model.state_dict(),
        "catalog": dataset.catalog,
        "mode_manifest": dataset.mode_manifest,
        "mode_catalog": dataset.mode_catalog,
        "latent_centers": centers,
        "sample_count": len(dataset),
        "trained_epochs": target_epochs,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "quality_summary": dataset.quality_summary,
        "history": history[-100:],
        "config": {
            "resolution": resolution,
            "latent_dim": latent_dim,
            "class_dim": model.class_dim,
            "phenotype_dim": model.phenotype_dim,
            "phenotype_condition_dim": model.phenotype_condition_dim,
        },
    }
    _atomic_torch_save(bundle, model_path)
    model.eval()
    return model, bundle, True


def load_appearance_model(path, device):
    path = Path(path)
    if not path.is_file():
        return None, None
    bundle = torch.load(path, map_location=device, weights_only=True)
    if int(bundle.get("format_version", 0)) != APPEARANCE_FORMAT_VERSION:
        raise ValueError("该文件不是新版多模式生成器模型。")
    config = bundle["config"]
    model = MultimodalAppearanceVAE(
        num_classes=len(bundle["catalog"]),
        phenotype_dim=int(config["phenotype_dim"]),
        resolution=int(config["resolution"]),
        latent_dim=int(config["latent_dim"]),
        class_dim=int(config.get("class_dim", 32)),
        phenotype_condition_dim=int(
            config.get("phenotype_condition_dim", 64)
        ),
    ).to(device)
    model.load_state_dict(bundle["model_state"], strict=True)
    model.eval()
    return model, bundle


def decoded_tensor_to_rgba(color, alpha, output_size=384):
    color = color.detach().cpu().clamp(0.0, 1.0)
    alpha = alpha.detach().cpu().clamp(0.0, 1.0)
    rgba = torch.cat([color, alpha], dim=0)
    array = (
        rgba.permute(1, 2, 0).numpy() * 255.0
    ).round().astype(np.uint8)
    image = Image.fromarray(array, mode="RGBA")
    if output_size and image.width != output_size:
        image = image.resize(
            (output_size, output_size), Image.Resampling.LANCZOS
        )
    return image


def _bundle_mode_catalog(bundle):
    return bundle.get("mode_catalog") or bundle["mode_manifest"]["modes"]


def generate_appearances(
        model,
        bundle,
        tax_id,
        device,
        variation_count=3,
        variation_scale=0.22,
):
    catalog_row = next(
        (
            row for row in bundle["catalog"]
            if int(row["tax_id"]) == int(tax_id)
        ),
        None,
    )
    if catalog_row is None:
        raise KeyError(tax_id)
    class_index = int(catalog_row["class_index"])
    class_tensor = torch.tensor(
        [class_index], device=device, dtype=torch.long
    )
    mode_results = []
    for mode_row in sorted(
        (
            row for row in _bundle_mode_catalog(bundle)
            if int(row["tax_id"]) == int(tax_id)
        ),
        key=lambda row: int(row.get("mode", 1)),
    ):
        mode_index = int(mode_row["mode_index"])
        center = bundle["latent_centers"].get(mode_index)
        if center is None:
            center = bundle["latent_centers"].get(str(mode_index))
        if center is None:
            continue
        center = center.to(device=device, dtype=torch.float32).unsqueeze(0)
        phenotype = torch.tensor(
            [mode_row["phenotype_center"]],
            device=device,
            dtype=torch.float32,
        )
        generator = torch.Generator(device="cpu")
        generator.manual_seed(
            int(tax_id) * 1009 + int(mode_row.get("mode", 1)) * 97 + 17
        )
        latents = [center]
        for _ in range(max(0, int(variation_count))):
            noise = torch.randn(
                center.shape,
                generator=generator,
                device="cpu",
                dtype=torch.float32,
            ).to(device)
            latents.append(center + float(variation_scale) * noise)
        images = []
        model.eval()
        with torch.no_grad():
            for latent in latents:
                color, alpha = model.decode(
                    latent, class_tensor, phenotype
                )
                images.append(
                    decoded_tensor_to_rgba(color[0], alpha[0])
                )
        mode_results.append({
            "mode": int(mode_row.get("mode", 1)),
            "mode_index": mode_index,
            "sample_count": int(mode_row.get("sample_count", 0)),
            "support_fraction": float(
                mode_row.get("support_fraction", 0.0)
            ),
            "cohesion_mean": float(mode_row.get("cohesion_mean", 0.0)),
            "images": images,
        })
    if not mode_results:
        raise ValueError("该类群没有可用的模式潜在中心。")
    return catalog_row, mode_results


def generate_species_appearances(
        model,
        bundle,
        species,
        device,
        variation_count=3,
        variation_scale=0.22,
):
    rows = [
        row for row in bundle["catalog"]
        if str(row["species"]).casefold() == str(species).casefold()
    ]
    if not rows:
        raise KeyError(species)
    variants = []
    for row in rows:
        _, modes = generate_appearances(
            model,
            bundle,
            row["tax_id"],
            device,
            variation_count=variation_count,
            variation_scale=variation_scale,
        )
        variants.append({"taxon": row, "modes": modes})
    return {
        "species": rows[0]["species"],
        "variant_count": len(rows),
        "image_count": sum(int(row.get("image_count", 0)) for row in rows),
        "tax_ids": [int(row["tax_id"]) for row in rows],
    }, variants
