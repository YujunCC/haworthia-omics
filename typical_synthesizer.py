"""Phase-locked morphometric consensus synthesis for typical Haworthia appearances.

Decomposes typical appearance synthesis into four mathematically closed layers
without pixel-averaging blur ("green mush") or generative trait hallucination:
1. Botanical mask purity filtering (rejecting pot rims and pumice gravel leaks).
2. Fréchet-mean Signed Distance Field (SDF) silhouette & low-harmonic radial warp
   (aligns macro rosette proportions while preserving acute leaf tips and cilia).
3. Population median CIELAB photometric calibration (strips LED/lamp color casts).
4. Coarse-to-fine dense optical phase alignment & multi-scale Laplacian pyramid
   consensus fusion gated by local structural phase coherence.
"""

from __future__ import annotations

import math
from PIL import Image, ImageOps
import numpy as np
from scipy import ndimage


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB float32 [0, 1] array (H, W, 3) to CIE L*a*b*."""
    rgb = np.clip(rgb, 0.0, 1.0).astype(np.float32)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    mat = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = lin @ mat.T
    xyz[:, :, 0] /= 0.95047
    xyz[:, :, 2] /= 1.08883
    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0
    f_xyz = np.where(xyz > eps, np.cbrt(np.maximum(xyz, 0.0)), (kap * xyz + 16.0) / 116.0)
    l_ch = 116.0 * f_xyz[:, :, 1] - 16.0
    a_ch = 500.0 * (f_xyz[:, :, 0] - f_xyz[:, :, 1])
    b_ch = 200.0 * (f_xyz[:, :, 1] - f_xyz[:, :, 2])
    return np.stack([l_ch, a_ch, b_ch], axis=-1).astype(np.float32)


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIE L*a*b* array (H, W, 3) back to sRGB float32 [0, 1]."""
    l_ch, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    fy = (l_ch + 16.0) / 116.0
    fx = a_ch / 500.0 + fy
    fz = fy - b_ch / 200.0
    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0
    xr = np.where(fx ** 3 > eps, fx ** 3, (116.0 * fx - 16.0) / kap)
    yr = np.where(l_ch > kap * eps, ((l_ch + 16.0) / 116.0) ** 3, l_ch / kap)
    zr = np.where(fz ** 3 > eps, fz ** 3, (116.0 * fz - 16.0) / kap)
    xyz = np.stack([xr * 0.95047, yr, zr * 1.08883], axis=-1)
    mat_inv = np.array(
        [
            [3.2404542, -1.5371385, -0.4985314],
            [-0.9692660, 1.8760108, 0.0415560],
            [0.0556434, -0.2040259, 1.0572252],
        ],
        dtype=np.float32,
    )
    lin = np.clip(xyz @ mat_inv.T, 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)
    return np.clip(srgb, 0.0, 1.0).astype(np.float32)


def extrapolate_foreground_rgb(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Extrapolate nearest foreground color outward so filtering/warping never bleeds black halos."""
    fg = alpha > 0.22
    if not fg.any() or fg.all():
        return rgb
    _, idx = ndimage.distance_transform_edt(~fg, return_indices=True)
    filled = rgb[idx[0], idx[1]]
    weight = np.clip((alpha - 0.05) / 0.35, 0.0, 1.0)[:, :, None]
    return rgb * weight + filled * (1.0 - weight)


def measure_plant_purity(rgb: np.ndarray, alpha: np.ndarray) -> float:
    """
    Score [0.05, 1.0] measuring whether the foreground mask isolates the plant
    rather than leaking terracotta/black flowerpots or white/tan pumice gravel beds.
    """
    fg = alpha > 0.18
    if int(fg.sum()) < 64:
        return 0.05
    dist_in = ndimage.distance_transform_edt(fg)
    r_max = max(float(np.percentile(dist_in[fg], 95)), 1.0)
    outer_ring = fg & (dist_in <= 0.32 * r_max)
    inner_core = fg & (dist_in > 0.38 * r_max)
    if not outer_ring.any() or not inner_core.any():
        return 0.65

    r_ch, g_ch, b_ch = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    ge = g_ch - 0.5 * (r_ch + b_ch)
    lum = 0.299 * r_ch + 0.587 * g_ch + 0.114 * b_ch

    ge_inner = float(np.median(ge[inner_core]))
    ge_outer = float(np.median(ge[outer_ring]))
    non_plant_outer = (
        ((ge < 0.012) & (lum > 0.52))
        | ((r_ch - g_ch > 0.08) & (r_ch > b_ch + 0.08))
        | ((lum < 0.14) & (np.abs(r_ch - b_ch) < 0.04))
    )
    bad_outer_frac = float(non_plant_outer[outer_ring].mean())
    ge_drop = max(0.0, ge_inner - ge_outer)
    purity = 1.0 - 1.15 * bad_outer_frac - 2.2 * max(0.0, ge_drop - 0.035)
    return float(np.clip(purity, 0.05, 1.0))


def _normalize_specimen_canvas(
    orig_path: str,
    seg_path: str,
    size: int = 320,
    target_r_ratio: float = 0.34,
):
    with Image.open(orig_path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    with Image.open(seg_path) as sm:
        alpha = (
            sm.getchannel("A").copy()
            if "A" in sm.getbands()
            else Image.new("L", sm.size, 255)
        )
    if alpha.size != rgb.size:
        alpha = alpha.resize(rgb.size, Image.Resampling.BILINEAR)

    a_np = np.asarray(alpha, dtype=np.float32) / 255.0
    fg = a_np > 0.12
    if int(fg.sum()) < 32:
        fg = np.ones_like(a_np, dtype=bool)
    yy, xx = np.nonzero(fg)
    weights = np.maximum(a_np[yy, xx], 1e-3)
    cx = float(np.average(xx, weights=weights))
    cy = float(np.average(yy, weights=weights))
    area = float(a_np[fg].sum())
    r_eq = max(float(np.sqrt(area / math.pi)), 4.0)

    dx = xx.astype(np.float32) - cx
    dy = yy.astype(np.float32) - cy
    if len(xx) >= 8:
        cov = np.cov(np.stack([dx, dy]), aweights=weights)
        evals, evecs = np.linalg.eigh(cov)
        axis_ratio = float(np.sqrt(max(evals[-1], 1e-5) / max(evals[0], 1e-5)))
        major_vec = evecs[:, -1]
        major_angle = math.degrees(math.atan2(float(major_vec[1]), float(major_vec[0])))
        if major_angle > 90.0:
            major_angle -= 180.0
        elif major_angle < -90.0:
            major_angle += 180.0
    else:
        axis_ratio = 1.0
        major_angle = 0.0

    max_extent = max(
        float(np.percentile(np.abs(dx), 99.5)),
        float(np.percentile(np.abs(dy), 99.5)),
        r_eq,
    )
    desired_scale = (target_r_ratio * size) / r_eq
    max_scale = (0.43 * size) / max(max_extent, 1.0)
    scale = min(desired_scale, max_scale)

    rgba = rgb.convert("RGBA")
    rgba.putalpha(alpha)
    half = 0.5 * size
    inv_s = 1.0 / max(scale, 1e-5)
    c_off = cx - inv_s * half
    f_off = cy - inv_s * half
    centered = rgba.transform(
        (size, size),
        Image.Transform.AFFINE,
        (inv_s, 0.0, c_off, 0.0, inv_s, f_off),
        resample=Image.Resampling.BICUBIC,
    )
    rgb_c = np.asarray(centered.convert("RGB"), dtype=np.float32) / 255.0
    a_c = np.asarray(centered.getchannel("A"), dtype=np.float32) / 255.0
    purity = measure_plant_purity(rgb_c, a_c)
    rgb_c = extrapolate_foreground_rgb(rgb_c, a_c)
    return rgb_c, a_c, axis_ratio, major_angle, purity


def _rotate_mirror_rgba(rgb: np.ndarray, alpha: np.ndarray, angle_deg: float, mirror: bool):
    if mirror:
        rgb = rgb[:, ::-1].copy()
        alpha = alpha[:, ::-1].copy()
    if abs(angle_deg) < 0.25:
        return rgb, alpha
    pil_rgb = Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), "RGB")
    pil_a = Image.fromarray(np.clip(alpha * 255.0, 0, 255).astype(np.uint8), "L")
    pil_rgb = pil_rgb.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=False)
    pil_a = pil_a.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=False)
    out_rgb = np.asarray(pil_rgb, dtype=np.float32) / 255.0
    out_a = np.asarray(pil_a, dtype=np.float32) / 255.0
    return extrapolate_foreground_rgb(out_rgb, out_a), out_a


def _fast_align_orientation(
    ref_m_small: np.ndarray,
    ref_l_small: np.ndarray,
    rgb: np.ndarray,
    alpha: np.ndarray,
    test_angles: tuple[float, ...],
):
    """Search optimal (angle, mirror) on 96x96 thumbnails, then apply once at full resolution."""
    small_sz = 96
    pil_l = Image.fromarray(
        np.clip(rgb.mean(axis=-1) * alpha * 255.0, 0, 255).astype(np.uint8), "L"
    ).resize((small_sz, small_sz), Image.Resampling.BILINEAR)
    pil_a = Image.fromarray(
        np.clip(alpha * 255.0, 0, 255).astype(np.uint8), "L"
    ).resize((small_sz, small_sz), Image.Resampling.BILINEAR)

    ref_m_norm = max(float(np.linalg.norm(ref_m_small)), 1e-6)
    ref_l_norm = max(float(np.linalg.norm(ref_l_small)), 1e-6)

    best_score = -1e9
    best_ang = 0.0
    best_mir = False
    for mir in (False, True):
        base_a = pil_a.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if mir else pil_a
        base_l = pil_l.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if mir else pil_l
        for ang in test_angles:
            a_rot = base_a.rotate(ang, resample=Image.Resampling.BILINEAR) if abs(ang) > 0.2 else base_a
            l_rot = base_l.rotate(ang, resample=Image.Resampling.BILINEAR) if abs(ang) > 0.2 else base_l
            m_arr = ndimage.gaussian_filter(np.asarray(a_rot, dtype=np.float32) / 255.0, sigma=1.5)
            l_arr = ndimage.gaussian_filter(np.asarray(l_rot, dtype=np.float32) / 255.0, sigma=2.0)
            s_iou = float((ref_m_small * m_arr).sum()) / max(ref_m_norm * float(np.linalg.norm(m_arr)), 1e-6)
            s_lum = float((ref_l_small * l_arr).sum()) / max(ref_l_norm * float(np.linalg.norm(l_arr)), 1e-6)
            sc = 0.65 * s_iou + 0.35 * s_lum
            if sc > best_score:
                best_score = sc
                best_ang = ang
                best_mir = mir
    return _rotate_mirror_rgba(rgb, alpha, best_ang, best_mir)


def _macro_radial_profile(
    mask: np.ndarray,
    n_angles: int = 180,
    smooth_sigma_deg: float = 16.0,
) -> np.ndarray:
    height, width = mask.shape
    cy, cx = 0.5 * height, 0.5 * width
    yy, xx = np.nonzero(mask)
    if len(xx) < 32:
        return np.full(n_angles, 0.30 * height, dtype=np.float32)
    ang = np.arctan2(yy - cy, xx - cx)
    rad = np.hypot(yy - cy, xx - cx)
    bins = np.linspace(-math.pi, math.pi, n_angles + 1)
    idx = np.clip(np.digitize(ang, bins) - 1, 0, n_angles - 1)
    prof = np.zeros(n_angles, dtype=np.float32)
    med_r = float(np.percentile(rad, 90))
    for b_idx in range(n_angles):
        sel = rad[idx == b_idx]
        prof[b_idx] = float(np.percentile(sel, 96)) if sel.size >= 3 else med_r
    sigma_bins = smooth_sigma_deg * n_angles / 360.0
    return ndimage.gaussian_filter1d(prof, sigma=sigma_bins, mode="wrap")


def _warp_to_macro_contour(
    rgb: np.ndarray,
    alpha: np.ndarray,
    target_prof: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Diffeomorphic low-harmonic radial warp: aligns macro shape while preserving fine leaf tips."""
    height, width = alpha.shape
    src_prof = _macro_radial_profile(alpha > 0.15, n_angles=len(target_prof), smooth_sigma_deg=16.0)
    scale_ang = np.clip(target_prof / np.maximum(src_prof, 4.0), 0.72, 1.38)

    cy, cx = 0.5 * height, 0.5 * width
    yy, xx = np.indices((height, width), dtype=np.float32)
    dy = yy - cy
    dx = xx - cx
    theta = np.arctan2(dy, dx)
    radius = np.hypot(dy, dx)

    pos = (theta + math.pi) / (2.0 * math.pi) * len(target_prof)
    i0 = np.floor(pos).astype(np.int32) % len(target_prof)
    i1 = (i0 + 1) % len(target_prof)
    frac = pos - np.floor(pos)
    s_theta = (1.0 - frac) * scale_ang[i0] + frac * scale_ang[i1]

    taper = 1.0 - np.exp(-((radius / (0.12 * height)) ** 2))
    eff_s = 1.0 + taper * (s_theta - 1.0)
    r_src = radius / np.maximum(eff_s, 0.25)

    coords = np.array([cy + r_src * np.sin(theta), cx + r_src * np.cos(theta)], dtype=np.float32)
    warped_rgb = np.stack(
        [ndimage.map_coordinates(rgb[:, :, c], coords, order=1, mode="nearest") for c in range(3)],
        axis=-1,
    )
    warped_a = ndimage.map_coordinates(alpha, coords, order=1, mode="constant", cval=0.0)
    warped_a = np.clip(warped_a, 0.0, 1.0)
    return extrapolate_foreground_rgb(np.clip(warped_rgb, 0.0, 1.0), warped_a), warped_a


def _dense_phase_align(
    ref_gray: np.ndarray,
    mov_rgb: np.ndarray,
    mov_a: np.ndarray,
    max_shift: float = 11.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-scale smooth Lucas-Kanade optical phase alignment on high-pass leaf structure."""
    height, width = ref_gray.shape
    u_flow = np.zeros((height, width), dtype=np.float32)
    v_flow = np.zeros((height, width), dtype=np.float32)
    yy_base, xx_base = np.indices((height, width), dtype=np.float32)
    ref_hp = ref_gray - ndimage.gaussian_filter(ref_gray, sigma=7.0)

    for sigma_smooth, win_sigma, step_gain in ((14.0, 11.0, 0.85), (7.5, 6.5, 0.75)):
        coords = np.array([yy_base + v_flow, xx_base + u_flow], dtype=np.float32)
        cur_rgb = np.stack(
            [ndimage.map_coordinates(mov_rgb[:, :, c], coords, order=1, mode="nearest") for c in range(3)],
            axis=-1,
        )
        cur_a = ndimage.map_coordinates(mov_a, coords, order=1, mode="constant", cval=0.0)
        cur_gray = (
            0.299 * cur_rgb[:, :, 0] + 0.587 * cur_rgb[:, :, 1] + 0.114 * cur_rgb[:, :, 2]
        ) * (cur_a > 0.15)
        cur_hp = cur_gray - ndimage.gaussian_filter(cur_gray, sigma=7.0)

        r_blur = ndimage.gaussian_filter(ref_hp, sigma=1.4)
        m_blur = ndimage.gaussian_filter(cur_hp, sigma=1.4)
        iy, ix = np.gradient(m_blur)
        it_diff = r_blur - m_blur

        valid = (cur_a > 0.25).astype(np.float32)
        ixx = ndimage.gaussian_filter(ix * ix * valid, sigma=win_sigma) + 1e-3
        iyy = ndimage.gaussian_filter(iy * iy * valid, sigma=win_sigma) + 1e-3
        ixy = ndimage.gaussian_filter(ix * iy * valid, sigma=win_sigma)
        ixt = ndimage.gaussian_filter(ix * it_diff * valid, sigma=win_sigma)
        iyt = ndimage.gaussian_filter(iy * it_diff * valid, sigma=win_sigma)

        det = np.maximum(ixx * iyy - ixy * ixy, 1e-5)
        du = step_gain * (iyy * ixt - ixy * iyt) / det
        dv = step_gain * (ixx * iyt - ixy * ixt) / det
        u_flow = ndimage.gaussian_filter(np.clip(u_flow - du, -max_shift, max_shift), sigma=sigma_smooth)
        v_flow = ndimage.gaussian_filter(np.clip(v_flow - dv, -max_shift, max_shift), sigma=sigma_smooth)

    coords = np.array([yy_base + v_flow, xx_base + u_flow], dtype=np.float32)
    out_rgb = np.stack(
        [ndimage.map_coordinates(mov_rgb[:, :, c], coords, order=1, mode="nearest") for c in range(3)],
        axis=-1,
    )
    out_a = np.clip(
        ndimage.map_coordinates(mov_a, coords, order=1, mode="constant", cval=0.0),
        0.0,
        1.0,
    )
    return extrapolate_foreground_rgb(np.clip(out_rgb, 0.0, 1.0), out_a), out_a


def _local_phase_coherence(
    ref_gray: np.ndarray,
    mov_gray: np.ndarray,
    sigma: float = 4.5,
) -> np.ndarray:
    r_hp = ref_gray - ndimage.gaussian_filter(ref_gray, sigma=6.0)
    m_hp = mov_gray - ndimage.gaussian_filter(mov_gray, sigma=6.0)
    cov = ndimage.gaussian_filter(r_hp * m_hp, sigma=sigma)
    vr = ndimage.gaussian_filter(r_hp * r_hp, sigma=sigma)
    vm = ndimage.gaussian_filter(m_hp * m_hp, sigma=sigma)
    ncc = cov / np.sqrt(np.maximum(vr * vm, 1e-6))
    return np.clip((ncc - 0.22) / 0.48, 0.0, 1.0) ** 1.6


def _laplacian_pyramid(img: np.ndarray, sigmas: tuple[float, ...] = (1.6, 4.0, 10.0, 24.0)):
    bands = []
    prev = img
    for s_val in sigmas:
        low = np.stack(
            [ndimage.gaussian_filter(img[:, :, c], sigma=s_val) for c in range(img.shape[2])],
            axis=-1,
        )
        bands.append(prev - low)
        prev = low
    return bands, prev


def _render_sdf_envelope(
    mean_sdf: np.ndarray,
    p20_sdf: np.ndarray,
    p80_sdf: np.ndarray,
) -> Image.Image:
    size_h, size_w = mean_sdf.shape
    sdf_vis = np.full((size_h, size_w, 3), 246.0 / 255.0, dtype=np.float32)
    env_band = (p20_sdf <= 0.0) & (p80_sdf > 0.0)
    core_band = p80_sdf <= 0.0
    sdf_vis[env_band] = np.array([182, 218, 194], dtype=np.float32) / 255.0
    sdf_vis[core_band] = np.array([62, 136, 94], dtype=np.float32) / 255.0
    med_mask = mean_sdf <= 0.0
    med_edge = med_mask & (~ndimage.binary_erosion(med_mask, iterations=2))
    sdf_vis[med_edge] = np.array([15, 52, 33], dtype=np.float32) / 255.0
    return Image.fromarray(np.clip(sdf_vis * 255.0, 0, 255).astype(np.uint8), "RGB")


def synthesize_mode_typical_appearance(
    member_rows: list[dict],
    representative_local_index: int = 0,
    size: int = 300,
    background: tuple[int, int, int] = (242, 244, 241),
) -> dict:
    """
    Synthesize a crisp, phase-locked typical appearance RGBA & neutral preview for one
    discovered embedding mode, alongside its Fréchet-mean SDF contour and pixel-mean baseline.
    """
    if not member_rows:
        raise ValueError("member_rows cannot be empty")

    scored_entries = []
    for idx, row in enumerate(member_rows):
        met = row.get("metrics", {})
        disp = float(met.get("display_suitability_score", 0.6))
        sim = max(0.05, float(row.get("similarity", 0.85)))
        pur = float(met.get("plant_purity", 0.85))
        eligible = bool(met.get("display_candidate_eligible", True)) and pur >= 0.56
        clean_score = (0.55 * sim + 0.45 * disp) * (0.15 + 0.85 * (pur ** 2))
        scored_entries.append((idx, eligible, clean_score))

    clean_indices = [idx for idx, elig, _ in scored_entries if elig]
    if len(clean_indices) >= 3:
        clean_indices.sort(key=lambda idx: -scored_entries[idx][2])
        selected_indices = clean_indices[:min(16, len(clean_indices))]
    else:
        all_sorted = sorted(scored_entries, key=lambda item: -item[2])
        selected_indices = [item[0] for item in all_sorted[:min(12, len(all_sorted))]]

    # Ensure the mode's representative is included if reasonably pure
    if (
        0 <= representative_local_index < len(member_rows)
        and representative_local_index not in selected_indices
        and scored_entries[representative_local_index][2] >= 0.25
    ):
        selected_indices.insert(0, representative_local_index)

    norm_items = []
    for idx in selected_indices:
        row = member_rows[idx]
        rgb_c, a_c, ax_r, maj_ang, pur = _normalize_specimen_canvas(
            row["orig_path"], row["seg_path"], size=size
        )
        sim = max(0.05, float(row.get("similarity", 0.85)))
        disp = float(row.get("metrics", {}).get("display_suitability_score", 0.6))
        weight = max(0.08, (0.55 * sim + 0.45 * disp) * (0.15 + 0.85 * (pur ** 2)))
        norm_items.append({
            "local_idx": idx,
            "image_id": int(row["image_id"]),
            "rgb": rgb_c,
            "alpha": a_c,
            "axis_ratio": ax_r,
            "major_angle": maj_ang,
            "purity": pur,
            "weight": weight,
        })

    n_pop = len(norm_items)
    med_axis_ratio = float(np.median([it["axis_ratio"] for it in norm_items]))
    is_elongated = med_axis_ratio >= 1.32
    if is_elongated:
        for it in norm_items:
            it["rgb"], it["alpha"] = _rotate_mirror_rgba(
                it["rgb"], it["alpha"], it["major_angle"], False
            )

    # Select structural phase anchor (prefer representative if high purity & strong silhouette overlap)
    coarse_masks = [ndimage.gaussian_filter(it["alpha"], sigma=5.0) for it in norm_items]
    medoid_scores = []
    for i in range(n_pop):
        mi = coarse_masks[i]
        sim_sum = 0.0
        for j in range(n_pop):
            mj = coarse_masks[j]
            num = float((mi * mj).sum())
            den = max(float(np.linalg.norm(mi) * np.linalg.norm(mj)), 1e-6)
            sim_sum += (num / den) * norm_items[j]["weight"]
        rep_bonus = 1.08 if norm_items[i]["local_idx"] == representative_local_index else 1.0
        medoid_scores.append(sim_sum * (0.35 + 0.65 * norm_items[i]["weight"]) * rep_bonus)
    anchor_pos = int(np.argmax(medoid_scores))
    norm_items[0], norm_items[anchor_pos] = norm_items[anchor_pos], norm_items[0]

    # Fast 96x96 orientation alignment to anchor
    small_sz = 96
    ref_a96 = np.asarray(
        Image.fromarray(np.clip(norm_items[0]["alpha"] * 255.0, 0, 255).astype(np.uint8), "L").resize(
            (small_sz, small_sz), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    ) / 255.0
    ref_l96 = np.asarray(
        Image.fromarray(
            np.clip(norm_items[0]["rgb"].mean(axis=-1) * norm_items[0]["alpha"] * 255.0, 0, 255).astype(np.uint8),
            "L",
        ).resize((small_sz, small_sz), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    ref_m_small = ndimage.gaussian_filter(ref_a96, sigma=1.5)
    ref_l_small = ndimage.gaussian_filter(ref_l96, sigma=2.0)

    test_angles = (-10.0, -5.0, 0.0, 5.0, 10.0) if is_elongated else (-18.0, -12.0, -6.0, 0.0, 6.0, 12.0, 18.0)
    for k in range(1, n_pop):
        norm_items[k]["rgb"], norm_items[k]["alpha"] = _fast_align_orientation(
            ref_m_small, ref_l_small, norm_items[k]["rgb"], norm_items[k]["alpha"], test_angles
        )

    # 1. Population Fréchet-mean Signed Distance Field
    weights = np.array([it["weight"] for it in norm_items], dtype=np.float32)
    weights /= max(float(weights.sum()), 1e-6)
    sdfs = []
    for it in norm_items:
        fg_b = it["alpha"] > 0.20
        if not fg_b.any():
            fg_b = np.ones_like(it["alpha"], dtype=bool)
        sdf = ndimage.distance_transform_edt(~fg_b) - ndimage.distance_transform_edt(fg_b)
        sdfs.append(sdf.astype(np.float32))
    sdfs_arr = np.stack(sdfs, axis=0)
    mean_sdf = np.tensordot(weights, sdfs_arr, axes=(0, 0))
    p20_sdf = np.percentile(sdfs_arr, 20, axis=0)
    p80_sdf = np.percentile(sdfs_arr, 80, axis=0)
    consensus_mask = mean_sdf <= 0.0
    target_macro_prof = _macro_radial_profile(consensus_mask, n_angles=180, smooth_sigma_deg=16.0)

    # 2. Population Consensus CIELAB Photometric Calibration
    labs = []
    lab_meds = []
    lab_iqrs = []
    for it in norm_items:
        lab = srgb_to_lab(it["rgb"])
        labs.append(lab)
        fg_b = it["alpha"] > 0.30
        vals = lab[fg_b] if int(fg_b.sum()) >= 32 else lab.reshape(-1, 3)
        q25, q50, q75 = np.percentile(vals, [25, 50, 75], axis=0)
        lab_meds.append(q50)
        lab_iqrs.append(np.maximum(q75 - q25, 4.0))
    target_med = np.median(np.stack(lab_meds, axis=0), axis=0)
    target_iqr = np.median(np.stack(lab_iqrs, axis=0), axis=0)

    # 3. Warp top-K core specimens to population SDF macro-contour & consensus Lab skin tone
    k_core = min(6, n_pop)
    warped_rgbs = []
    warped_alphas = []
    for k in range(k_core):
        scale_c = np.clip(target_iqr / lab_iqrs[k], 0.72, 1.35)
        lab_norm = (labs[k] - lab_meds[k]) * (0.25 + 0.75 * scale_c) + (
            0.25 * lab_meds[k] + 0.75 * target_med
        )
        lab_norm[:, :, 0] = np.clip(lab_norm[:, :, 0], 0.0, 100.0)
        rgb_norm = lab_to_srgb(lab_norm)
        w_rgb, w_a = _warp_to_macro_contour(rgb_norm, norm_items[k]["alpha"], target_macro_prof)
        warped_rgbs.append(w_rgb)
        warped_alphas.append(w_a)

    ref_gray = (
        0.299 * warped_rgbs[0][:, :, 0]
        + 0.587 * warped_rgbs[0][:, :, 1]
        + 0.114 * warped_rgbs[0][:, :, 2]
    ) * (warped_alphas[0] > 0.12)

    aligned_rgbs = [warped_rgbs[0]]
    aligned_alphas = [warped_alphas[0]]
    coherences = [np.ones((size, size), dtype=np.float32)]
    mean_coh_vals = []

    for k in range(1, k_core):
        al_rgb, al_a = _dense_phase_align(ref_gray, warped_rgbs[k], warped_alphas[k], max_shift=11.0)
        al_gray = (
            0.299 * al_rgb[:, :, 0] + 0.587 * al_rgb[:, :, 1] + 0.114 * al_rgb[:, :, 2]
        ) * (al_a > 0.12)
        coh = _local_phase_coherence(ref_gray, al_gray, sigma=4.5) * np.clip(al_a, 0.0, 1.0)
        fg_overlap = (warped_alphas[0] > 0.25) & (al_a > 0.25)
        if fg_overlap.any():
            mean_coh_vals.append(float(coh[fg_overlap].mean()))
        aligned_rgbs.append(al_rgb)
        aligned_alphas.append(al_a)
        coherences.append(coh)

    # 4. Multi-Scale Phase-Locked Laplacian Pyramid Consensus Fusion
    pyramids = [_laplacian_pyramid(img) for img in aligned_rgbs]
    n_bands = len(pyramids[0][0])

    base_acc = np.zeros((size, size, 3), dtype=np.float32)
    base_w = np.zeros((size, size, 1), dtype=np.float32)
    for k in range(k_core):
        wk = float(weights[k]) * (1.25 if k == 0 else 1.0)
        mk = np.clip(aligned_alphas[k], 0.0, 1.0)[:, :, None] * wk
        base_acc += pyramids[k][1] * mk
        base_w += mk
    fused_base = np.where(base_w > 1e-4, base_acc / np.maximum(base_w, 1e-4), pyramids[0][1])

    ref_lum = (
        0.299 * aligned_rgbs[0][:, :, 0]
        + 0.587 * aligned_rgbs[0][:, :, 1]
        + 0.114 * aligned_rgbs[0][:, :, 2]
    )
    anchor_glare_damp = np.where(ref_lum > 0.90, 0.35, 1.0).astype(np.float32)

    fused_bands = []
    for b_idx in range(n_bands):
        coh_pow = 1.35 if b_idx == 0 else (1.10 if b_idx == 1 else 0.80)
        band_acc = np.zeros((size, size, 3), dtype=np.float32)
        band_w = np.zeros((size, size, 1), dtype=np.float32)
        for k in range(k_core):
            band_k = pyramids[k][0][b_idx]
            if k == 0:
                wk_map = (anchor_glare_damp * np.clip(aligned_alphas[0], 0.05, 1.0))[:, :, None]
            else:
                lum_k = (
                    0.299 * aligned_rgbs[k][:, :, 0]
                    + 0.587 * aligned_rgbs[k][:, :, 1]
                    + 0.114 * aligned_rgbs[k][:, :, 2]
                )
                glare_k = np.where(lum_k > 0.90, 0.25, 1.0)
                wk_map = (0.85 * (coherences[k] ** coh_pow) * glare_k)[:, :, None]
            band_acc += band_k * wk_map
            band_w += wk_map
        boost = 1.06 if b_idx <= 1 else 1.02
        fused_bands.append(boost * band_acc / np.maximum(band_w, 1e-4))

    syn_rgb = fused_base.copy()
    for fb in fused_bands:
        syn_rgb += fb
    syn_rgb = np.clip(syn_rgb, 0.0, 1.0)

    consensus_soft = np.clip(0.5 - mean_sdf / 2.5, 0.0, 1.0)
    rim_allowance = np.clip(1.0 - np.maximum(mean_sdf, 0.0) / 10.0, 0.0, 1.0)
    coherent_support_alpha = aligned_alphas[0].copy()
    for k in range(1, k_core):
        coherent_support_alpha = np.maximum(coherent_support_alpha, aligned_alphas[k] * coherences[k])
    syn_alpha = np.clip(
        np.maximum(
            consensus_soft * np.clip(coherent_support_alpha * 1.12, 0.0, 1.0),
            aligned_alphas[0] * rim_allowance,
        ),
        0.0,
        1.0,
    )

    bg_arr = np.asarray(background, dtype=np.float32) / 255.0
    comp_syn = syn_rgb * syn_alpha[:, :, None] + bg_arr * (1.0 - syn_alpha[:, :, None])
    syn_preview_pil = Image.fromarray(np.clip(comp_syn * 255.0, 0, 255).astype(np.uint8), "RGB")

    rgba_arr = np.concatenate([syn_rgb, syn_alpha[:, :, None]], axis=-1)
    syn_rgba_pil = Image.fromarray(np.clip(rgba_arr * 255.0, 0, 255).astype(np.uint8), "RGBA")

    naive_rgb = np.mean(np.stack(warped_rgbs, axis=0), axis=0)
    naive_a = np.mean(np.stack(warped_alphas, axis=0), axis=0)
    comp_naive = naive_rgb * naive_a[:, :, None] + bg_arr * (1.0 - naive_a[:, :, None])
    naive_pil = Image.fromarray(np.clip(comp_naive * 255.0, 0, 255).astype(np.uint8), "RGB")

    sdf_pil = _render_sdf_envelope(mean_sdf, p20_sdf, p80_sdf)

    return {
        "synthesized_rgba": syn_rgba_pil,
        "synthesized_preview": syn_preview_pil,
        "sdf_contour_image": sdf_pil,
        "naive_average_preview": naive_pil,
        "synthesis_stats": {
            "core_fused_count": int(k_core),
            "sdf_population_count": int(n_pop),
            "anchor_image_id": int(norm_items[0]["image_id"]),
            "is_elongated_fan": bool(is_elongated),
            "median_aspect_ratio": round(med_axis_ratio, 3),
            "mean_phase_coherence": round(float(np.mean(mean_coh_vals)) if mean_coh_vals else 1.0, 3),
            "consensus_lab": [round(float(v), 2) for v in target_med],
        },
    }
