"""Foreground-aware self-supervised phenotype consensus extraction.

The encoder is trained from random initialization. Taxonomy labels are not used
by the representation objective or observation-state discovery; they are only
used after indexing to group evidence for a user-selected report.
"""

from __future__ import annotations

import base64
import io
import math
import os
import random
import sqlite3
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.models import resnet18
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

from database import DB_PATH
from segmentation import segmentation_engine
from standard_phenotype import measure_display_metrics


SSL_FORMAT_VERSION = 2
SSL_INDEX_FORMAT_VERSION = 1
DEFAULT_RESOLUTION = 224


def _foreground_crop(rgb, alpha, margin_ratio=0.08):
    binary = alpha.point(lambda value: 255 if value > 12 else 0)
    box = binary.getbbox()
    if box is None:
        return rgb, alpha
    left, top, right, bottom = box
    margin = int(round(max(right - left, bottom - top) * margin_ratio))
    box = (
        max(0, left - margin),
        max(0, top - margin),
        min(rgb.width, right + margin),
        min(rgb.height, bottom + margin),
    )
    return rgb.crop(box), alpha.crop(box)


def _canonicalize_elongated(rgba, minimum_axis_ratio=1.55):
    alpha = np.asarray(rgba.getchannel("A"), dtype=np.float32) / 255.0
    yy, xx = np.nonzero(alpha > 0.12)
    if len(xx) < 48:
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
        fillcolor=(0, 0, 0, 0),
    )


def standardized_rgba(orig_path, seg_path, resolution=DEFAULT_RESOLUTION):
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
    rgba = rgb.convert("RGBA")
    rgba.putalpha(alpha)
    side = max(rgba.size)
    square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    square.paste(rgba, ((side - rgba.width) // 2, (side - rgba.height) // 2))
    square = _canonicalize_elongated(square)
    return square.resize(
        (resolution, resolution), Image.Resampling.LANCZOS
    )


def _neutral_composite(rgba, tone=0.94):
    value = int(round(float(np.clip(tone, 0.0, 1.0)) * 255))
    canvas = Image.new("RGB", rgba.size, (value, value, value))
    canvas.paste(rgba.convert("RGB"), mask=rgba.getchannel("A"))
    return canvas


def _photometric_view(rgb):
    image = ImageEnhance.Brightness(rgb).enhance(random.uniform(0.78, 1.20))
    image = ImageEnhance.Contrast(image).enhance(random.uniform(0.78, 1.22))
    image = ImageEnhance.Color(image).enhance(random.uniform(0.68, 1.30))
    if random.random() < 0.18:
        image = ImageOps.grayscale(image).convert("RGB")
    if random.random() < 0.30:
        image = image.filter(
            ImageFilter.GaussianBlur(radius=random.uniform(0.25, 1.25))
        )
    tensor = TF.to_tensor(image)
    if random.random() < 0.25:
        tensor = (tensor + torch.randn_like(tensor) * 0.025).clamp(0.0, 1.0)
    return tensor


def _geometry_descriptor(alpha, grid=16):
    small = alpha.resize((grid, grid), Image.Resampling.BILINEAR)
    values = np.asarray(small, dtype=np.float32) / 255.0
    binary = values > 0.10
    yy, xx = np.nonzero(binary)
    if len(xx):
        width = float(xx.max() - xx.min() + 1) / grid
        height = float(yy.max() - yy.min() + 1) / grid
        center_x = float(xx.mean() / max(grid - 1, 1))
        center_y = float(yy.mean() / max(grid - 1, 1))
    else:
        width = height = 0.0
        center_x = center_y = 0.5
    extra = np.asarray([
        values.mean(),
        width,
        height,
        width / max(height, 1e-4),
        center_x,
        center_y,
        float(values[0].mean()),
        float(values[-1].mean()),
        float(values[:, 0].mean()),
        float(values[:, -1].mean()),
    ], dtype=np.float32)
    return np.concatenate([values.reshape(-1), extra])


def _read_catalog_and_images(db_path):
    conn = sqlite3.connect(db_path)
    catalog_rows = conn.execute(
        """
        SELECT taxonomy.id, taxonomy.species, taxonomy.variant,
               COUNT(images.id)
        FROM taxonomy
        JOIN images ON images.tax_id = taxonomy.id
        GROUP BY taxonomy.id, taxonomy.species, taxonomy.variant
        ORDER BY taxonomy.species COLLATE NOCASE,
                 taxonomy.variant COLLATE NOCASE,
                 taxonomy.id
        """
    ).fetchall()
    image_rows = conn.execute(
        """
        SELECT images.id, images.tax_id, images.orig_path, images.seg_path
        FROM images
        ORDER BY images.id
        """
    ).fetchall()
    conn.close()
    catalog = [
        {
            "tax_id": int(row[0]),
            "species": row[1],
            "variant": row[2],
            "image_count": int(row[3]),
        }
        for row in catalog_rows
    ]
    images = [
        {
            "image_id": int(row[0]),
            "tax_id": int(row[1]),
            "orig_path": str(row[2]),
            "seg_path": str(row[3]),
        }
        for row in image_rows
        if os.path.exists(row[2]) and os.path.exists(row[3])
    ]
    return catalog, images


def _automatic_mask_weight(row):
    try:
        with Image.open(row["seg_path"]) as segmented:
            alpha = (
                segmented.getchannel("A")
                if "A" in segmented.getbands()
                else Image.new("L", segmented.size, 255)
            )
            metrics = segmentation_engine.analyze_alpha(alpha, 70)
        metrics.update(measure_display_metrics(
            row["orig_path"], row["seg_path"]
        ))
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
        weight = float(np.clip(weight, 0.12, 1.0))
        suspicious = bool(metrics.get("suspicious", False))
        bottom_touch = bool(metrics.get("border_touch_bottom", False))
    except Exception:
        weight = 0.12
        suspicious = True
        bottom_touch = False
    return {
        "weight": weight,
        "suspicious": bool(suspicious),
        "bottom_touch": bottom_touch,
    }


class SSLPhenotypeDataset(Dataset):
    def __init__(
            self,
            db_path=DB_PATH,
            resolution=DEFAULT_RESOLUTION,
            records=None,
            quality_aware=True,
    ):
        self.resolution = int(resolution)
        if records is None:
            self.catalog, self.records = _read_catalog_and_images(db_path)
        else:
            self.catalog = []
            self.records = [dict(row) for row in records]
        if quality_aware and self.records:
            with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as executor:
                quality_rows = list(executor.map(
                    _automatic_mask_weight, self.records
                ))
        else:
            quality_rows = [
                {"weight": 1.0, "suspicious": False}
                for _ in self.records
            ]
        self.sample_weights = [row["weight"] for row in quality_rows]
        self.quality_summary = {
            "enabled": bool(quality_aware),
            "suspicious_count": int(sum(
                row.get("suspicious", False) for row in quality_rows
            )),
            "bottom_touch_count": int(sum(
                row.get("bottom_touch", False) for row in quality_rows
            )),
            "mean_weight": float(np.mean(self.sample_weights))
            if self.sample_weights else 0.0,
            "minimum_weight": float(min(self.sample_weights))
            if self.sample_weights else 0.0,
        }

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        rgba = standardized_rgba(
            row["orig_path"], row["seg_path"], self.resolution
        )
        if random.random() < 0.5:
            rgba = ImageOps.mirror(rgba)
        if random.random() < 0.75:
            angle = random.uniform(-5.0, 5.0)
            rgba = rgba.rotate(
                angle,
                resample=Image.Resampling.BILINEAR,
                fillcolor=(0, 0, 0, 0),
            )
        tone = random.uniform(0.88, 0.98)
        rgb = _neutral_composite(rgba, tone=tone)
        mask = TF.to_tensor(rgba.getchannel("A"))
        return (
            _photometric_view(rgb),
            _photometric_view(rgb),
            mask,
            int(row["image_id"]),
        )


class ForegroundSSLNet(nn.Module):
    def __init__(self, projection_dim=256, patch_dim=128):
        super().__init__()
        backbone = resnet18(weights=None)
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.global_projector = nn.Sequential(
            nn.Linear(512, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, projection_dim, bias=False),
        )
        self.patch_projector = nn.Sequential(
            nn.Conv2d(256, 256, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, patch_dim, 1),
        )
        self.mask_head = nn.Conv2d(256, 1, 1)
        self.projection_dim = int(projection_dim)
        self.patch_dim = int(patch_dim)

    def encode(self, images):
        x = self.stem(images)
        x = self.layer1(x)
        x = self.layer2(x)
        layer3 = self.layer3(x)
        layer4 = self.layer4(layer3)
        global_features = F.adaptive_avg_pool2d(layer4, 1).flatten(1)
        projected = self.global_projector(global_features)
        patches = self.patch_projector(layer3)
        mask_logits = self.mask_head(layer3)
        return global_features, projected, patches, mask_logits

    def extract(self, images):
        global_features, _, patches, mask_logits = self.encode(images)
        return (
            F.normalize(global_features, dim=1),
            F.normalize(patches, dim=1),
            mask_logits,
        )


def _off_diagonal(matrix):
    size = matrix.shape[0]
    return matrix.flatten()[:-1].view(size - 1, size + 1)[:, 1:].flatten()


def _patch_vicreg(patches, patch_mask):
    tokens = patches.float().permute(0, 2, 3, 1)
    selected = tokens[patch_mask.squeeze(1) > 0.18]
    if selected.shape[0] < 2:
        selected = tokens.reshape(-1, tokens.shape[-1])
    centered = selected - selected.mean(dim=0, keepdim=True)
    standard_deviation = torch.sqrt(
        centered.pow(2).mean(dim=0) + 1e-4
    )
    variance_loss = F.relu(0.50 - standard_deviation).mean()
    covariance = centered.T @ centered / max(selected.shape[0] - 1, 1)
    covariance_loss = _off_diagonal(covariance).pow(2).mean()
    return variance_loss, covariance_loss


def foreground_ssl_loss(outputs_one, outputs_two, target_mask, redundancy=0.005):
    _, global_one, patches_one, mask_one = outputs_one
    _, global_two, patches_two, mask_two = outputs_two
    batch_size = global_one.shape[0]
    z1 = (global_one - global_one.mean(0)) / global_one.std(0).clamp_min(1e-4)
    z2 = (global_two - global_two.mean(0)) / global_two.std(0).clamp_min(1e-4)
    correlation = z1.T @ z2 / max(batch_size, 1)
    invariance = (torch.diagonal(correlation) - 1.0).pow(2).mean()
    redundancy_loss = _off_diagonal(correlation).pow(2).mean()

    patch_mask = F.interpolate(
        target_mask.float(), size=patches_one.shape[-2:], mode="area"
    )
    patch_variance_one, patch_covariance_one = _patch_vicreg(
        patches_one, patch_mask
    )
    patch_variance_two, patch_covariance_two = _patch_vicreg(
        patches_two, patch_mask
    )
    patch_variance = 0.5 * (patch_variance_one + patch_variance_two)
    patch_covariance = 0.5 * (patch_covariance_one + patch_covariance_two)
    patches_one = F.normalize(patches_one, dim=1)
    patches_two = F.normalize(patches_two, dim=1)
    patch_weights = 0.10 + 0.90 * patch_mask
    patch_distance = 1.0 - (patches_one * patches_two).sum(dim=1, keepdim=True)
    patch_consistency = (
        patch_distance * patch_weights
    ).sum() / patch_weights.sum().clamp_min(1.0)

    target_patch_mask = patch_mask.clamp(0.0, 1.0)
    mask_loss = 0.5 * (
        F.binary_cross_entropy_with_logits(mask_one.float(), target_patch_mask)
        + F.binary_cross_entropy_with_logits(mask_two.float(), target_patch_mask)
    )
    total = (
        invariance
        + redundancy * redundancy_loss
        + 0.75 * patch_consistency
        + 0.25 * patch_variance
        + 0.02 * patch_covariance
        + 0.45 * mask_loss
    )
    return total, {
        "invariance_loss": float(invariance.detach()),
        "redundancy_loss": float(redundancy_loss.detach()),
        "patch_loss": float(patch_consistency.detach()),
        "patch_variance_loss": float(patch_variance.detach()),
        "patch_covariance_loss": float(patch_covariance.detach()),
        "mask_loss": float(mask_loss.detach()),
    }


def _atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        temporary = path.with_name(
            path.name + f".{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )
        try:
            torch.save(payload, temporary)
            os.replace(temporary, path)
            return
        except OSError:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            if attempt < 3:
                time.sleep(0.05 * (attempt + 1))
    raise OSError(f"无法安全写入模型文件：{path}")


def run_ssl_training(
        device,
        state_bus,
        target_epochs,
        batch_size,
        learning_rate,
        model_path,
        checkpoint_path,
        db_path=DB_PATH,
        resolution=DEFAULT_RESOLUTION,
        resume=False,
        progress_callback=None,
):
    def publish():
        if progress_callback is not None:
            progress_callback()

    dataset = SSLPhenotypeDataset(db_path=db_path, resolution=resolution)
    if len(dataset) < 32:
        raise ValueError("无监督训练至少需要 32 张可用图片。")
    state_bus.update({
        "sample_count": len(dataset),
        "taxon_count": len(dataset.catalog),
        "resolution": resolution,
        "quality_summary": dataset.quality_summary,
        "message": "正在初始化纯无监督前景编码器...",
    })
    publish()
    model = ForegroundSSLNet().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(target_epochs, 1),
        eta_min=learning_rate * 0.03,
    )
    start_epoch = 0
    history = []
    if resume:
        if not Path(checkpoint_path).is_file():
            raise ValueError("未找到无监督编码器断点。")
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=True
        )
        if int(checkpoint.get("format_version", 0)) != SSL_FORMAT_VERSION:
            raise ValueError("无监督编码器断点格式不兼容。")
        if int(checkpoint.get("sample_count", -1)) != len(dataset):
            raise ValueError("图库图片数量已变化，请从头训练或先恢复原图库。")
        model.load_state_dict(checkpoint["model_state"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        scheduler.T_max = max(target_epochs, 1)
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        history = list(checkpoint.get("history", []))
        if target_epochs <= start_epoch:
            raise ValueError(f"断点已完成 {start_epoch} 轮，请提高目标轮次。")
    sampler = WeightedRandomSampler(
        dataset.sample_weights,
        num_samples=len(dataset),
        replacement=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=min(int(batch_size), len(dataset)),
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
        totals = defaultdict(float)
        batches = 0
        state_bus.update({
            "current_epoch": epoch + 1,
            "message": "无监督编码器正在学习跨光照与局部部件一致性...",
        })
        for view_one, view_two, mask, _ in loader:
            if not state_bus.get("is_training", False):
                completed = False
                break
            view_one = view_one.to(device, non_blocking=True)
            view_two = view_two.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                outputs_one = model.encode(view_one)
                outputs_two = model.encode(view_two)
                loss, components = foreground_ssl_loss(
                    outputs_one, outputs_two, mask
                )
            if not torch.isfinite(loss):
                raise FloatingPointError("无监督训练出现非有限损失，已安全停止。")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            scaler.step(optimizer)
            scaler.update()
            totals["loss"] += float(loss.detach())
            for name, value in components.items():
                totals[name] += value
            batches += 1
        scheduler.step()
        divisor = max(batches, 1)
        metrics = {name: value / divisor for name, value in totals.items()}
        history.append({"epoch": epoch + 1, **metrics})
        state_bus.update(metrics)
        state_bus["learning_rate"] = scheduler.get_last_lr()[0]
        publish()
        if not completed or (epoch + 1) % 5 == 0 or epoch + 1 == target_epochs:
            _atomic_torch_save({
                "format_version": SSL_FORMAT_VERSION,
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "sample_count": len(dataset),
                "taxon_count": len(dataset.catalog),
                "resolution": resolution,
                "quality_summary": dataset.quality_summary,
                "target_epochs": target_epochs,
                "history": history[-100:],
            }, checkpoint_path)
        if not completed:
            break
    if not completed:
        state_bus["message"] = "无监督训练已安全停止，最近断点已保存。"
        publish()
        return None, None, False
    bundle = {
        "format_version": SSL_FORMAT_VERSION,
        "model_state": model.state_dict(),
        "sample_count": len(dataset),
        "taxon_count": len(dataset.catalog),
        "resolution": resolution,
        "quality_summary": dataset.quality_summary,
        "trained_epochs": target_epochs,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "history": history[-100:],
        "method": "foreground_barlow_patch_vicreg_consistency",
    }
    _atomic_torch_save(bundle, model_path)
    model.eval().cpu()
    return model, bundle, True


def load_ssl_model(path, device="cpu"):
    path = Path(path)
    if not path.is_file():
        return None, None
    bundle = torch.load(path, map_location=device, weights_only=True)
    if int(bundle.get("format_version", 0)) != SSL_FORMAT_VERSION:
        raise ValueError("无监督编码器模型格式不兼容。")
    model = ForegroundSSLNet().to(device)
    model.load_state_dict(bundle["model_state"], strict=True)
    model.eval()
    return model, bundle


def _inference_tensor(row, resolution):
    rgba = standardized_rgba(row["orig_path"], row["seg_path"], resolution)
    rgb = _neutral_composite(rgba, tone=0.94)
    tensor = TF.to_tensor(rgb)
    mask = TF.to_tensor(rgba.getchannel("A"))
    geometry = _geometry_descriptor(rgba.getchannel("A"))
    return tensor, mask, geometry


def _select_observation_states(geometry, random_state=42):
    values = np.asarray(geometry, dtype=np.float32)
    values = (values - values.mean(0)) / values.std(0).clip(1e-5)
    components = min(24, values.shape[0] - 1, values.shape[1])
    reduced = PCA(
        n_components=max(2, components), random_state=random_state
    ).fit_transform(values)
    minimum_size = max(12, int(math.ceil(0.025 * len(values))))
    maximum_k = min(8, max(2, len(values) // minimum_size))
    best = None
    candidates = []
    for k in range(2, maximum_k + 1):
        estimator = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        labels = estimator.fit_predict(reduced)
        sizes = np.bincount(labels, minlength=k)
        if np.any(sizes < minimum_size):
            candidates.append({
                "k": k,
                "status": "rejected",
                "cluster_sizes": sizes.astype(int).tolist(),
            })
            continue
        score = float(silhouette_score(
            reduced,
            labels,
            sample_size=min(len(reduced), 2000),
            random_state=random_state,
        ))
        adjusted = score - 0.008 * (k - 2)
        candidate = {
            "k": k,
            "status": "eligible",
            "silhouette": score,
            "adjusted_score": adjusted,
            "cluster_sizes": sizes.astype(int).tolist(),
        }
        candidates.append(candidate)
        if best is None or adjusted > best[0]:
            best = (adjusted, labels, estimator.cluster_centers_, candidate)
    if best is None:
        labels = np.zeros(len(values), dtype=np.int64)
        centers = np.mean(reduced, axis=0, keepdims=True)
        selected_k = 1
        silhouette = None
    else:
        _, labels, centers, selected = best
        selected["status"] = "selected"
        selected_k = int(selected["k"])
        silhouette = float(selected["silhouette"])
    return {
        "labels": labels.astype(np.int16),
        "selected_k": selected_k,
        "silhouette": silhouette,
        "candidates": candidates,
        "centers": np.asarray(centers, dtype=np.float32),
    }


def build_ssl_index(
        model,
        device,
        index_path,
        db_path=DB_PATH,
        resolution=DEFAULT_RESOLUTION,
        batch_size=32,
        state_bus=None,
        progress_callback=None,
):
    catalog, records = _read_catalog_and_images(db_path)
    if not records:
        raise ValueError("图库中没有可建立无监督索引的图片。")
    embeddings = []
    geometry_rows = []
    patch_grid = None
    model = model.to(device).eval()
    for start in range(0, len(records), batch_size):
        rows = records[start:start + batch_size]
        prepared = [_inference_tensor(row, resolution) for row in rows]
        images = torch.stack([item[0] for item in prepared]).to(device)
        with torch.no_grad():
            global_features, patch_features, _ = model.extract(images)
        patch_grid = [int(value) for value in patch_features.shape[-2:]]
        embeddings.append(global_features.cpu())
        geometry_rows.extend(item[2] for item in prepared)
        if state_bus is not None:
            state_bus.update({
                "index_current": min(start + batch_size, len(records)),
                "index_total": len(records),
                "message": (
                    "正在建立无监督图库索引："
                    f"{min(start + batch_size, len(records))} / {len(records)}"
                ),
            })
        if progress_callback is not None:
            progress_callback()
    embeddings = torch.cat(embeddings).float()
    observation = _select_observation_states(geometry_rows)
    taxon_centroids = {}
    labels = observation["labels"]
    tax_ids = np.asarray([row["tax_id"] for row in records], dtype=np.int64)
    embedding_values = embeddings.numpy()
    for tax_id in sorted(set(tax_ids.tolist())):
        taxon_indices = np.flatnonzero(tax_ids == tax_id)
        state_centers = []
        for state_label in sorted(set(labels[taxon_indices].tolist())):
            state_indices = taxon_indices[labels[taxon_indices] == state_label]
            if len(state_indices) < 2:
                continue
            center = embedding_values[state_indices].mean(axis=0)
            center /= max(float(np.linalg.norm(center)), 1e-8)
            state_centers.append(center)
        if not state_centers:
            center = embedding_values[taxon_indices].mean(axis=0)
        else:
            center = np.mean(state_centers, axis=0)
        center /= max(float(np.linalg.norm(center)), 1e-8)
        taxon_centroids[str(tax_id)] = torch.tensor(center, dtype=torch.float16)
    index_bundle = {
        "format_version": SSL_INDEX_FORMAT_VERSION,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "method": "view_balanced_set_consensus",
        "resolution": resolution,
        "patch_grid": patch_grid,
        "catalog": catalog,
        "records": records,
        "embeddings": embeddings.half(),
        "observation_labels": torch.tensor(labels, dtype=torch.int16),
        "observation_state_count": observation["selected_k"],
        "observation_silhouette": observation["silhouette"],
        "observation_candidates": observation["candidates"],
        "taxon_centroids": taxon_centroids,
    }
    _atomic_torch_save(index_bundle, index_path)
    model.cpu()
    return index_bundle


def load_ssl_index(path):
    path = Path(path)
    if not path.is_file():
        return None
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if int(bundle.get("format_version", 0)) != SSL_INDEX_FORMAT_VERSION:
        raise ValueError("无监督表型索引格式不兼容。")
    return bundle


def _encode_png(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _patch_crop(
        row,
        patch_row,
        patch_col,
        resolution,
        patch_grid,
        output_size=150,
):
    rgba = standardized_rgba(row["orig_path"], row["seg_path"], resolution)
    image = _neutral_composite(rgba, tone=0.94)
    grid_height, grid_width = patch_grid
    cell_x = resolution / max(grid_width, 1)
    cell_y = resolution / max(grid_height, 1)
    center_x = (patch_col + 0.5) * cell_x
    center_y = (patch_row + 0.5) * cell_y
    radius_x = cell_x * 1.35
    radius_y = cell_y * 1.35
    box = (
        max(0, int(center_x - radius_x)),
        max(0, int(center_y - radius_y)),
        min(resolution, int(center_x + radius_x)),
        min(resolution, int(center_y + radius_y)),
    )
    crop = image.crop(box)
    return ImageOps.fit(
        crop, (output_size, output_size), Image.Resampling.LANCZOS
    )


def _consensus_overlay(row, patch_scores, resolution):
    rgba = standardized_rgba(row["orig_path"], row["seg_path"], resolution)
    image = np.asarray(_neutral_composite(rgba, tone=0.94), dtype=np.float32)
    score_image = Image.fromarray(
        np.clip(patch_scores * 255.0, 0, 255).astype(np.uint8), "L"
    ).resize((resolution, resolution), Image.Resampling.BILINEAR)
    scores = np.asarray(score_image, dtype=np.float32) / 255.0
    color = np.asarray([20.0, 158.0, 92.0], dtype=np.float32)
    strength = (scores ** 1.5 * 0.52)[..., None]
    output = image * (1.0 - strength) + color * strength
    return Image.fromarray(np.clip(output, 0, 255).astype(np.uint8), "RGB")


def create_ssl_report(
        model,
        index_bundle,
        tax_id,
        device,
        max_parts=8,
        batch_size=24,
):
    catalog_row = next(
        (
            row for row in index_bundle["catalog"]
            if int(row["tax_id"]) == int(tax_id)
        ),
        None,
    )
    if catalog_row is None:
        raise KeyError(tax_id)
    all_records = index_bundle["records"]
    selected_indices = [
        index for index, row in enumerate(all_records)
        if int(row["tax_id"]) == int(tax_id)
    ]
    if not selected_indices:
        raise ValueError("该类群没有无监督索引记录。")
    records = [all_records[index] for index in selected_indices]
    embeddings = index_bundle["embeddings"][selected_indices].float().numpy()
    state_labels = (
        index_bundle["observation_labels"][selected_indices].numpy().astype(int)
    )
    resolution = int(index_bundle.get("resolution", DEFAULT_RESOLUTION))
    patch_grid = index_bundle.get("patch_grid")

    observation_states = []
    for state_label in sorted(set(state_labels.tolist())):
        local_indices = np.flatnonzero(state_labels == state_label)
        center = embeddings[local_indices].mean(axis=0)
        center /= max(float(np.linalg.norm(center)), 1e-8)
        similarities = embeddings[local_indices] @ center
        medoid_local = int(local_indices[int(np.argmax(similarities))])
        medoid = records[medoid_local]
        preview = _neutral_composite(
            standardized_rgba(
                medoid["orig_path"], medoid["seg_path"], resolution
            ),
            tone=0.94,
        )
        observation_states.append({
            "state": int(state_label) + 1,
            "image_count": int(len(local_indices)),
            "support_fraction": float(len(local_indices) / len(records)),
            "cohesion": float(np.mean(similarities)),
            "image_id": int(medoid["image_id"]),
            "preview_png_base64": _encode_png(preview),
        })

    model = model.to(device).eval()
    patch_tokens = []
    patch_metadata = []
    per_image_tokens = []
    for start in range(0, len(records), batch_size):
        batch_rows = records[start:start + batch_size]
        prepared = [_inference_tensor(row, resolution) for row in batch_rows]
        images = torch.stack([item[0] for item in prepared]).to(device)
        masks = torch.stack([item[1] for item in prepared])
        with torch.no_grad():
            _, patches, _ = model.extract(images)
        patches = patches.cpu().permute(0, 2, 3, 1).numpy()
        if patch_grid is None:
            patch_grid = [int(patches.shape[1]), int(patches.shape[2])]
        mask_grid = F.interpolate(
            masks.float(), size=patches.shape[1:3], mode="area"
        ).squeeze(1).numpy()
        for batch_index, row in enumerate(batch_rows):
            image_index = start + batch_index
            valid = mask_grid[batch_index] > 0.18
            coords = np.argwhere(valid)
            tokens = patches[batch_index][valid]
            per_image_tokens.append(tokens)
            patch_tokens.append(tokens)
            patch_metadata.extend(
                (image_index, int(coord[0]), int(coord[1])) for coord in coords
            )
    model.cpu()
    tokens = np.concatenate(patch_tokens, axis=0).astype(np.float32)
    if len(tokens) < 16:
        raise ValueError("该类群的有效前景 patch 太少，无法提取共性部件。")
    part_count = min(int(max_parts), max(3, int(round(math.sqrt(len(records)) + 2))))
    part_count = min(part_count, len(tokens))
    estimator = MiniBatchKMeans(
        n_clusters=part_count,
        batch_size=min(1024, len(tokens)),
        n_init=10,
        random_state=42,
    )
    assignments = estimator.fit_predict(tokens)
    centers = estimator.cluster_centers_.astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True).clip(1e-8)
    state_count = len(set(state_labels.tolist()))
    recurring_parts = []
    for part_index, center in enumerate(centers):
        image_maximum = []
        for image_tokens in per_image_tokens:
            image_maximum.append(
                float(np.max(image_tokens @ center)) if len(image_tokens) else -1.0
            )
        image_maximum = np.asarray(image_maximum, dtype=np.float32)
        threshold = max(0.58, float(np.percentile(image_maximum, 35)))
        supported = image_maximum >= threshold
        image_support = float(supported.mean())
        state_supports = []
        for state_label in sorted(set(state_labels.tolist())):
            members = state_labels == state_label
            state_supports.append(float(np.mean(image_maximum[members] >= threshold)))
        view_support = float(np.mean(np.asarray(state_supports) >= 0.35))
        stability = float(np.mean(image_maximum[supported])) if supported.any() else 0.0
        token_indices = np.flatnonzero(assignments == part_index)
        if len(token_indices):
            token_similarities = tokens[token_indices] @ center
            representative_token = int(
                token_indices[int(np.argmax(token_similarities))]
            )
        else:
            representative_token = int(np.argmax(tokens @ center))
        image_index, patch_row, patch_col = patch_metadata[representative_token]
        crop = _patch_crop(
            records[image_index],
            patch_row,
            patch_col,
            resolution,
            patch_grid,
        )
        recurring_parts.append({
            "part": part_index + 1,
            "image_support": image_support,
            "observation_support": view_support,
            "supported_observation_states": int(round(view_support * state_count)),
            "stability": stability,
            "score": float(0.55 * image_support + 0.30 * view_support + 0.15 * stability),
            "representative_image_id": int(records[image_index]["image_id"]),
            "patch_png_base64": _encode_png(crop),
            "center": center,
        })
    recurring_parts.sort(key=lambda row: row["score"], reverse=True)

    taxon_center = index_bundle["taxon_centroids"].get(str(tax_id))
    neighbor_rows = []
    if taxon_center is not None:
        center = taxon_center.float().numpy()
        catalog_lookup = {
            int(row["tax_id"]): row for row in index_bundle["catalog"]
        }
        for other_id, other_center in index_bundle["taxon_centroids"].items():
            other_id = int(other_id)
            if other_id == int(tax_id):
                continue
            similarity = float(center @ other_center.float().numpy())
            other = catalog_lookup.get(other_id, {})
            neighbor_rows.append({
                "tax_id": other_id,
                "species": other.get("species", ""),
                "variant": other.get("variant", ""),
                "similarity": similarity,
            })
        neighbor_rows.sort(key=lambda row: row["similarity"], reverse=True)

    strongest_parts = recurring_parts[:min(6, len(recurring_parts))]
    medoid_index = int(np.argmax(
        embeddings @ (embeddings.mean(axis=0) / np.linalg.norm(embeddings.mean(axis=0)).clip(1e-8))
    ))
    medoid_row = records[medoid_index]
    medoid_prepared = _inference_tensor(medoid_row, resolution)
    model = model.to(device).eval()
    with torch.no_grad():
        _, medoid_patches, _ = model.extract(
            medoid_prepared[0].unsqueeze(0).to(device)
        )
    model.cpu()
    medoid_tokens = medoid_patches[0].cpu().permute(1, 2, 0).numpy()
    if strongest_parts:
        common_centers = np.stack([row["center"] for row in strongest_parts])
        heat = (medoid_tokens.reshape(-1, medoid_tokens.shape[-1]) @ common_centers.T).max(axis=1)
        heat = heat.reshape(medoid_tokens.shape[:2])
        heat = np.clip((heat - 0.45) / 0.45, 0.0, 1.0)
    else:
        heat = np.zeros(medoid_tokens.shape[:2], dtype=np.float32)
    overlay = _consensus_overlay(medoid_row, heat, resolution)
    for row in recurring_parts:
        row.pop("center", None)

    return {
        "taxon": catalog_row,
        "method": "foreground_self_supervised_set_consensus",
        "scope": (
            "编码器从随机初始化在当前图库上自监督训练；分类名称不参与表征训练或观察状态发现，"
            "只用于汇总所选类群。重复部件是视觉 patch 共识，不是自动命名的植物学器官。"
        ),
        "image_count": len(records),
        "global_observation_state_count": int(
            index_bundle.get("observation_state_count", 1)
        ),
        "taxon_observation_state_count": len(observation_states),
        "observation_states": observation_states,
        "recurring_parts": recurring_parts,
        "consensus_image_id": int(medoid_row["image_id"]),
        "consensus_overlay_png_base64": _encode_png(overlay),
        "commonality_score": float(np.mean([
            row["score"] for row in strongest_parts
        ])) if strongest_parts else 0.0,
        "nearest_taxa": neighbor_rows[:8],
    }
