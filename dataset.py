import os
import random
import sqlite3
from collections import defaultdict

from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torch.utils.data.sampler import Sampler
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

from database import DB_PATH
from segmentation import segmentation_engine


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
# 与 ImageNet 均值对齐的中性背景，标准化后约为 0，避免纯黑背景在细刺与深色叶片边缘引入硬截断伪影
NEUTRAL_BG_RGB = (124, 116, 104)
# 392 = 14 * 28 = 8 * 49 = 4 * 98，同时精确对齐 DINOv2/14 网格与步幅 4/8 高频微距网格
DEFAULT_INPUT_SIZE = 392


def _pad_to_square(image, fill):
    width, height = image.size
    side = max(width, height)
    left = (side - width) // 2
    top = (side - height) // 2
    canvas = Image.new(image.mode, (side, side), fill)
    canvas.paste(image, (left, top))
    return canvas


def _foreground_crop(rgb, alpha, margin_ratio=0.08, threshold=16):
    """Tight-crop around foreground plant so small subjects fill the input frame."""
    binary = alpha.point(lambda value: 255 if value > threshold else 0)
    box = binary.getbbox()
    if box is None:
        return rgb, alpha
    left, top, right, bottom = box
    box_area = (right - left) * (bottom - top)
    img_area = max(1, rgb.width * rgb.height)
    # 掩膜面积极小或疑似损坏时回退全图，避免过度放大噪点
    if box_area < img_area * 0.005:
        return rgb, alpha
    margin = int(round(max(right - left, bottom - top) * margin_ratio))
    crop_box = (
        max(0, left - margin),
        max(0, top - margin),
        min(rgb.width, right + margin),
        min(rgb.height, bottom + margin),
    )
    return rgb.crop(crop_box), alpha.crop(crop_box)


def _extract_source_and_alpha(image, alpha_image=None):
    if alpha_image is None:
        rgba = image.convert("RGBA")
        alpha = rgba.getchannel("A")
        source_rgb = rgba.convert("RGB")
    else:
        source_rgb = image.convert("RGB")
        alpha = alpha_image.convert("L")
        if alpha.size != source_rgb.size:
            alpha = alpha.resize(source_rgb.size, Image.Resampling.BILINEAR)
    return source_rgb, alpha


def _composite_rgb(source_rgb, alpha, bg_color=NEUTRAL_BG_RGB):
    canvas = Image.new("RGB", source_rgb.size, bg_color)
    canvas.paste(source_rgb, mask=alpha)
    return canvas


class PairedImageTransform:
    """Apply identical geometry to RGB and alpha while focusing on the foreground plant."""

    def __init__(self, input_size=DEFAULT_INPUT_SIZE, training=False, bg_color=NEUTRAL_BG_RGB):
        self.input_size = int(input_size)
        self.training = training
        self.bg_color = bg_color
        self.color_jitter = transforms.ColorJitter(
            brightness=0.18, contrast=0.18, saturation=0.18, hue=0.025
        )

    def prepare_pil(self, image, alpha_image=None, bg_color=None):
        """Return foreground-cropped, square-padded, resized (rgb, alpha) PIL images."""
        bg = self.bg_color if bg_color is None else bg_color
        source_rgb, alpha = _extract_source_and_alpha(image, alpha_image)
        source_rgb, alpha = _foreground_crop(source_rgb, alpha)
        rgb = _composite_rgb(source_rgb, alpha, bg_color=bg)
        rgb = _pad_to_square(rgb, bg)
        alpha = _pad_to_square(alpha, 0)
        rgb = TF.resize(
            rgb, [self.input_size, self.input_size], interpolation=InterpolationMode.BICUBIC
        )
        alpha = TF.resize(
            alpha, [self.input_size, self.input_size], interpolation=InterpolationMode.BILINEAR
        )
        return rgb, alpha

    def apply_with_mask(self, image, alpha_image=None):
        source_rgb, alpha = _extract_source_and_alpha(image, alpha_image)
        source_rgb, alpha = _foreground_crop(source_rgb, alpha)

        if self.training:
            # 在合成中性背景之前做色彩与白平衡扰动，消除植物补光灯色偏捷径并保持背景中性均值恒定
            source_rgb = self.color_jitter(source_rgb)
            wb_gains = [random.uniform(0.90, 1.10) for _ in range(3)]
            wb_mean = sum(wb_gains) / 3.0
            r_ch, g_ch, b_ch = source_rgb.split()
            source_rgb = Image.merge(
                "RGB",
                (
                    r_ch.point(lambda v, s=wb_gains[0] / wb_mean: min(255, int(v * s))),
                    g_ch.point(lambda v, s=wb_gains[1] / wb_mean: min(255, int(v * s))),
                    b_ch.point(lambda v, s=wb_gains[2] / wb_mean: min(255, int(v * s))),
                ),
            )

        rgb = _composite_rgb(source_rgb, alpha, bg_color=self.bg_color)
        rgb = _pad_to_square(rgb, self.bg_color)
        alpha = _pad_to_square(alpha, 0)

        if self.training:
            # 轻度非等比纵横微缩(0.91~1.09)，温和模拟同一植株在饱水微张与控水收拢间的投影形变
            aspect = random.uniform(0.91, 1.09)
            h_jit = max(64, int(round(self.input_size * (aspect ** 0.5))))
            w_jit = max(64, int(round(self.input_size / (aspect ** 0.5))))
            rgb = TF.resize(rgb, [h_jit, w_jit], interpolation=InterpolationMode.BICUBIC)
            alpha = TF.resize(alpha, [h_jit, w_jit], interpolation=InterpolationMode.BILINEAR)

        rgb = TF.resize(
            rgb, [self.input_size, self.input_size], interpolation=InterpolationMode.BICUBIC
        )
        alpha = TF.resize(
            alpha, [self.input_size, self.input_size], interpolation=InterpolationMode.BILINEAR
        )

        if self.training:
            if random.random() < 0.5:
                rgb = TF.hflip(rgb)
                alpha = TF.hflip(alpha)

            angle = random.uniform(-30.0, 30.0)
            translate = [
                int(random.uniform(-0.05, 0.05) * self.input_size),
                int(random.uniform(-0.05, 0.05) * self.input_size),
            ]
            scale = random.uniform(0.86, 1.04)
            rgb = TF.affine(
                rgb, angle, translate, scale, 0.0,
                interpolation=InterpolationMode.BILINEAR, fill=self.bg_color
            )
            alpha = TF.affine(
                alpha, angle, translate, scale, 0.0,
                interpolation=InterpolationMode.BILINEAR, fill=0
            )

        image_tensor = TF.normalize(TF.to_tensor(rgb), IMAGENET_MEAN, IMAGENET_STD)
        mask_tensor = TF.to_tensor(alpha).clamp(0.0, 1.0)
        return image_tensor, mask_tensor

    def __call__(self, image):
        image_tensor, _ = self.apply_with_mask(image)
        return image_tensor


train_transforms = PairedImageTransform(input_size=DEFAULT_INPUT_SIZE, training=True)
val_transforms = PairedImageTransform(input_size=DEFAULT_INPUT_SIZE, training=False)


class HaworthiaMultiViewDataset(Dataset):
    def __init__(
            self, db_path=DB_PATH, transform=None, is_training=False,
            quality_aware=False, minimum_quality_weight=0.35,
    ):
        self.transform = transform
        self.is_training = is_training
        self.quality_aware = quality_aware
        self.minimum_quality_weight = minimum_quality_weight
        self.samples = []

        conn = sqlite3.connect(db_path)
        c = conn.cursor()
        c.execute("SELECT tax_id, orig_path, seg_path FROM images")
        suspicious_count = 0
        quality_scores = []
        for tax_id, orig_path, seg_path in c.fetchall():
            if os.path.exists(orig_path) and os.path.exists(seg_path):
                quality_score = 1.0
                if quality_aware:
                    try:
                        with Image.open(seg_path) as segmented:
                            alpha = (
                                segmented.getchannel("A")
                                if "A" in segmented.getbands()
                                else Image.new("L", segmented.size, 255)
                            )
                            metrics = segmentation_engine.analyze_alpha(alpha, 70)
                            quality_score = metrics["quality_score"]
                            if metrics["suspicious"]:
                                quality_score *= 0.65
                                suspicious_count += 1
                    except Exception:
                        quality_score = 0.0
                        suspicious_count += 1
                quality_weight = minimum_quality_weight + (
                    (1.0 - minimum_quality_weight) * quality_score
                )
                quality_scores.append(quality_score)
                self.samples.append(
                    (orig_path, seg_path, tax_id, float(quality_weight))
                )
        conn.close()
        self.quality_summary = {
            "enabled": quality_aware,
            "suspicious_count": suspicious_count,
            "mean_score": (
                sum(quality_scores) / len(quality_scores) if quality_scores else 0.0
            ),
            "minimum_weight": minimum_quality_weight,
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        orig_path, seg_path, label, quality_weight = self.samples[idx]
        with Image.open(orig_path) as orig_file:
            image = ImageOps.exif_transpose(orig_file).convert("RGB")
        with Image.open(seg_path) as segmented:
            if "A" in segmented.getbands():
                alpha = segmented.getchannel("A").copy()
            else:
                alpha = Image.new("L", segmented.size, 255)

        if self.transform is None:
            raise ValueError("A paired image transform is required.")

        if self.is_training:
            img_v1, mask_v1 = self.transform.apply_with_mask(image, alpha)
            img_v2, mask_v2 = self.transform.apply_with_mask(image, alpha)
            return img_v1, mask_v1, img_v2, mask_v2, label, quality_weight

        image_tensor, mask_tensor = self.transform.apply_with_mask(image, alpha)
        return image_tensor, mask_tensor, label


class PKBatchSampler(Sampler):
    def __init__(
            self, dataset, p_classes=16, k_instances=4,
            quality_sampling_strength=0.5,
            neighbor_fraction=0.35,
    ):
        self.class_indices = defaultdict(list)
        self.sample_weights = {}
        for idx, (_, _, label, quality_weight) in enumerate(dataset.samples):
            self.class_indices[label].append(idx)
            self.sample_weights[idx] = (
                (1.0 - quality_sampling_strength)
                + quality_sampling_strength * quality_weight
            )
        self.classes = list(self.class_indices.keys())
        self.class_set = set(self.classes)
        self.p_classes = min(p_classes, len(self.classes))
        self.k_instances = k_instances
        self.neighbor_fraction = float(max(0.0, min(0.5, neighbor_fraction)))
        self.neighbor_map = {}
        self.batch_size = self.p_classes * self.k_instances
        self.num_batches = max(1, len(dataset.samples) // self.batch_size)

    def set_neighbor_map(self, neighbor_map):
        """Update per-taxon nearest-neighbor candidates for gentle mixed-batch sampling."""
        cleaned = {}
        for cid, nbrs in (neighbor_map or {}).items():
            valid = [int(n) for n in nbrs if int(n) in self.class_set and int(n) != int(cid)]
            if valid:
                cleaned[int(cid)] = valid
        self.neighbor_map = cleaned

    def _sample_batch_classes(self):
        if not self.neighbor_map or self.neighbor_fraction <= 0.0 or self.p_classes < 4:
            return random.sample(self.classes, self.p_classes)

        n_neighbors = min(
            int(round(self.p_classes * self.neighbor_fraction)),
            self.p_classes // 2,
        )
        n_anchors = self.p_classes - n_neighbors
        chosen = random.sample(self.classes, n_anchors)
        chosen_set = set(chosen)

        anchor_pool = list(chosen)
        random.shuffle(anchor_pool)
        for anchor in anchor_pool:
            if len(chosen) >= self.p_classes:
                break
            candidates = [c for c in self.neighbor_map.get(anchor, []) if c not in chosen_set]
            if candidates:
                pick = random.choice(candidates)
                chosen.append(pick)
                chosen_set.add(pick)

        if len(chosen) < self.p_classes:
            remaining = [c for c in self.classes if c not in chosen_set]
            need = min(self.p_classes - len(chosen), len(remaining))
            chosen.extend(random.sample(remaining, need))
        return chosen

    def _weighted_sample(self, indices):
        if len(indices) < self.k_instances:
            weights = [self.sample_weights[index] for index in indices]
            return random.choices(indices, weights=weights, k=self.k_instances)

        remaining = list(indices)
        selected = []
        for _ in range(self.k_instances):
            weights = [self.sample_weights[index] for index in remaining]
            chosen = random.choices(remaining, weights=weights, k=1)[0]
            selected.append(chosen)
            remaining.remove(chosen)
        return selected

    def __iter__(self):
        for _ in range(self.num_batches):
            batch = []
            sampled_classes = self._sample_batch_classes()
            for class_id in sampled_classes:
                indices = self.class_indices[class_id]
                batch.extend(self._weighted_sample(indices))
            yield batch

    def __len__(self):
        return self.num_batches
