"""Standardize real specimen images for evidence-based phenotype atlases."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from typical_synthesizer import measure_plant_purity


def _load_rgb_alpha(orig_path, seg_path):
    with Image.open(orig_path) as original:
        rgb = ImageOps.exif_transpose(original).convert("RGB")
    with Image.open(seg_path) as segmented:
        alpha = (
            segmented.getchannel("A").copy()
            if "A" in segmented.getbands()
            else Image.new("L", segmented.size, 255)
        )
    if alpha.size != rgb.size:
        alpha = alpha.resize(rgb.size, Image.Resampling.BILINEAR)
    return rgb, alpha


def _foreground_box(alpha, threshold=12, margin_ratio=0.08):
    binary = alpha.point(lambda value: 255 if value > threshold else 0)
    box = binary.getbbox()
    if box is None:
        return (0, 0, alpha.width, alpha.height)
    left, top, right, bottom = box
    margin = int(round(max(right - left, bottom - top) * margin_ratio))
    return (
        max(0, left - margin),
        max(0, top - margin),
        min(alpha.width, right + margin),
        min(alpha.height, bottom + margin),
    )


def _normalized_alpha(alpha, size=224, occupied_ratio=0.84):
    crop = alpha.crop(_foreground_box(alpha))
    inner = max(1, int(round(size * occupied_ratio)))
    crop.thumbnail((inner, inner), Image.Resampling.BILINEAR)
    canvas = Image.new("L", (size, size), 0)
    canvas.paste(crop, ((size - crop.width) // 2, (size - crop.height) // 2))
    return canvas


def standardized_specimen_image(
        orig_path,
        seg_path,
        size=320,
        occupied_ratio=0.84,
        background=(242, 244, 241),
):
    """Return a centered, scale-normalized real cutout on a neutral background."""
    rgb, alpha = _load_rgb_alpha(orig_path, seg_path)
    box = _foreground_box(alpha)
    rgba = rgb.crop(box).convert("RGBA")
    rgba.putalpha(alpha.crop(box))
    inner = max(1, int(round(size * occupied_ratio)))
    rgba.thumbnail((inner, inner), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), background)
    offset = ((size - rgba.width) // 2, (size - rgba.height) // 2)
    canvas.paste(rgba.convert("RGB"), offset, rgba.getchannel("A"))
    return canvas


def measure_display_metrics(orig_path, seg_path):
    """Measure framing and sharpness without assigning botanical meaning."""
    rgb, alpha_image = _load_rgb_alpha(orig_path, seg_path)
    alpha = np.asarray(alpha_image, dtype=np.float32) / 255.0
    foreground = alpha > 0.10
    height, width = foreground.shape
    band = max(1, int(round(min(height, width) * 0.015)))
    touch_top = bool(foreground[:band].any())
    touch_bottom = bool(foreground[-band:].any())
    touch_left = bool(foreground[:, :band].any())
    touch_right = bool(foreground[:, -band:].any())
    sides = [touch_top, touch_bottom, touch_left, touch_right]

    gray = np.asarray(rgb.convert("L"), dtype=np.float32) / 255.0
    horizontal = np.abs(np.diff(gray, axis=1))
    vertical = np.abs(np.diff(gray, axis=0))
    horizontal_mask = foreground[:, 1:] & foreground[:, :-1]
    vertical_mask = foreground[1:, :] & foreground[:-1, :]
    edge_values = []
    if horizontal_mask.any():
        edge_values.append(horizontal[horizontal_mask])
    if vertical_mask.any():
        edge_values.append(vertical[vertical_mask])
    sharpness = (
        float(np.concatenate(edge_values).mean()) if edge_values else 0.0
    )
    rgb_float = np.asarray(rgb, dtype=np.float32) / 255.0
    plant_purity = measure_plant_purity(rgb_float, alpha)
    return {
        "border_touch_top": touch_top,
        "border_touch_bottom": touch_bottom,
        "border_touch_left": touch_left,
        "border_touch_right": touch_right,
        "border_touch_sides": int(sum(bool(value) for value in sides)),
        "border_clearance_score": float(1.0 - sum(sides) / 4.0),
        "sharpness": sharpness,
        "plant_purity": plant_purity,
    }


def score_display_suitability(metrics_rows):
    """Add a 0..1 display score and concise warnings to metric dictionaries."""
    if not metrics_rows:
        return []
    sharpness = np.asarray(
        [float(row.get("sharpness", 0.0)) for row in metrics_rows],
        dtype=np.float32,
    )
    low, high = np.percentile(sharpness, [10, 90])
    normalized_sharpness = np.clip(
        (sharpness - low) / max(float(high - low), 1e-6), 0.0, 1.0
    )

    results = []
    for index, source in enumerate(metrics_rows):
        row = dict(source)
        quality = float(np.clip(row.get("quality_score", 0.0), 0.0, 1.0))
        center = 1.0 - min(float(row.get("center_offset", 1.0)) / 0.35, 1.0)
        border = float(np.clip(row.get("border_clearance_score", 0.0), 0.0, 1.0))
        brightness = float(row.get("masked_brightness", 0.0))
        exposure = 1.0 - min(abs(brightness - 0.52) / 0.48, 1.0)
        foreground_ratio = float(row.get("foreground_ratio", 0.0))
        if foreground_ratio < 0.03:
            framing = foreground_ratio / 0.03
        elif foreground_ratio > 0.88:
            framing = max(0.0, (1.0 - foreground_ratio) / 0.12)
        else:
            framing = 1.0
        score = (
            0.35 * quality
            + 0.22 * border
            + 0.15 * center
            + 0.15 * float(normalized_sharpness[index])
            + 0.10 * exposure
            + 0.03 * framing
        )
        if row.get("suspicious", False):
            score *= 0.62

        touch_count = int(row.get("border_touch_sides", 0))
        touch_bottom = bool(row.get("border_touch_bottom", False))
        if touch_bottom:
            # Bottom contact is a useful warning for pot/soil leakage or a
            # cropped basal rosette. Keep it out of authoritative core images.
            score *= 0.38
        if touch_count >= 2:
            score *= 0.55
        elif touch_count == 1 and not touch_bottom:
            score *= 0.78

        plant_purity = float(np.clip(row.get("plant_purity", 1.0), 0.0, 1.0))
        if plant_purity < 0.56:
            score *= 0.25 + 0.75 * plant_purity

        flags = []
        if row.get("suspicious", False):
            flags.append("疑似分割")
        if plant_purity < 0.56:
            flags.append("外缘疑似混入花盆或铺面颗粒")
        if touch_bottom:
            flags.append("底部触边，可能混入盆土或主体不完整")
        elif touch_count:
            flags.append("主体触边")
        if float(normalized_sharpness[index]) < 0.15:
            flags.append("清晰度偏低")
        if brightness < 0.18:
            flags.append("主体偏暗")
        elif brightness > 0.90:
            flags.append("主体过亮")
        if foreground_ratio < 0.03:
            flags.append("主体过小")
        elif foreground_ratio > 0.88:
            flags.append("主体占画面过满")

        row["sharpness_score"] = float(normalized_sharpness[index])
        row["display_suitability_score"] = float(np.clip(score, 0.0, 1.0))
        row["display_candidate_eligible"] = bool(
            not row.get("suspicious", False)
            and touch_count == 0
            and plant_purity >= 0.56
            and 0.03 <= foreground_ratio <= 0.88
            and 0.18 <= brightness <= 0.90
        )
        row["display_flags"] = flags
        results.append(row)
    return results


def silhouette_probability_image(seg_paths, size=260):
    """Render aligned foreground occupancy and return quantitative spread."""
    normalized = []
    for path in seg_paths:
        with Image.open(path) as segmented:
            alpha = (
                segmented.getchannel("A").copy()
                if "A" in segmented.getbands()
                else Image.new("L", segmented.size, 255)
            )
        normalized.append(
            np.asarray(_normalized_alpha(alpha, size=size), dtype=np.float32) / 255.0
        )
    if not normalized:
        raise ValueError("at least one segmented image is required")

    probability = np.mean(normalized, axis=0)
    display_probability = np.asarray(
        Image.fromarray(
            np.clip(probability * 255.0, 0, 255).astype(np.uint8), "L"
        ).filter(ImageFilter.GaussianBlur(radius=max(1.0, size * 0.012))),
        dtype=np.float32,
    ) / 255.0
    background = np.asarray([246, 247, 244], dtype=np.float32)
    foreground = np.asarray([38, 112, 72], dtype=np.float32)
    strength = np.power(display_probability, 0.72)[..., None]
    image = background * (1.0 - strength) + foreground * strength

    for threshold, color in (
        (0.50, np.asarray([25, 82, 54], dtype=np.float32)),
        (0.80, np.asarray([10, 55, 37], dtype=np.float32)),
    ):
        mask = display_probability >= threshold
        interior = mask.copy()
        interior[1:-1, 1:-1] &= (
            mask[:-2, 1:-1]
            & mask[2:, 1:-1]
            & mask[1:-1, :-2]
            & mask[1:-1, 2:]
        )
        boundary = mask & ~interior
        image[boundary] = color

    ambiguity = 4.0 * probability * (1.0 - probability)
    stats = {
        "sample_count": len(normalized),
        "occupancy_50": float((probability >= 0.50).mean()),
        "occupancy_80": float((probability >= 0.80).mean()),
        "mean_variability": float(ambiguity.mean()),
        "mean_alpha": float(probability.mean()),
    }
    return Image.fromarray(np.clip(image, 0, 255).astype(np.uint8), "RGB"), stats
