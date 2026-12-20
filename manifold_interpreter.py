"""Contrastive spatial attribution and non-convex phenotypic manifold analysis.

Provides objective, auditable visual and geometric summaries without over-claiming
wild vs. horticultural origin from finite photographed galleries:
1. Counterfactual spatial attribution & core-specimen patch comparison ("Why A vs B?").
2. Exact 2D orthonormal subspace projection and two-prototype spherical chord fit.
3. Explicit morphological descriptors vs. residual holistic shape coupling.
4. Taxon-level k-NN geodesic path vs. straight-chord density profile.
"""

from __future__ import annotations

import base64
import heapq
import io
import math
import os
import sqlite3
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
import torch
import torch.nn.functional as F

from database import DB_PATH, select_adaptive_subprototypes
from dataset import DEFAULT_INPUT_SIZE, val_transforms
from models import EMBEDDING_DIM, score_with_component_reranking

for _font_path in (
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
):
    if os.path.exists(_font_path):
        font_manager.fontManager.addfont(_font_path)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


EXPLICIT_TRAIT_NAMES = [
    "叶缘刺",
    "叶窗对比",
    "叶面纵纹",
    "株型紧凑度",
    "株型规整度",
    "肌色",
]


def _fig_to_png_bytes(fig, dpi=145) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=dpi, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def _png_bytes_to_b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def compute_explicit_morphometrics(rgb_pil: Image.Image, alpha_pil: Image.Image) -> np.ndarray:
    """Compute 6 deterministic morphological descriptors from foreground (rgb, alpha)."""
    if rgb_pil.size != (160, 160):
        rgb_pil = rgb_pil.resize((160, 160), Image.Resampling.BILINEAR)
    if alpha_pil.size != (160, 160):
        alpha_pil = alpha_pil.resize((160, 160), Image.Resampling.BILINEAR)
    rgb = np.asarray(rgb_pil.convert("RGB"), dtype=np.float32) / 255.0
    alpha = np.asarray(alpha_pil.convert("L"), dtype=np.float32) / 255.0
    mask = alpha > 0.15
    area = float(mask.sum())
    if area < 32:
        return np.zeros(len(EXPLICIT_TRAIT_NAMES), dtype=np.float32)

    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    # 1. 叶缘刺：边缘轮廓高频梯度与二阶拉普拉斯能量
    eroded = ndimage.binary_erosion(mask, iterations=2)
    rim = mask & (~eroded)
    gx = ndimage.sobel(gray, axis=1)
    gy = ndimage.sobel(gray, axis=0)
    grad_mag = np.hypot(gx, gy)
    lap_alpha = np.abs(ndimage.laplace(alpha))
    rim_spikiness = float(grad_mag[rim].mean() + 0.5 * lap_alpha[rim].mean()) if rim.any() else 0.0

    # 2. 叶窗对比：叶片远端外环局部明暗对比度及远近端亮度差
    yy, xx = np.nonzero(mask)
    cy, cx = float(yy.mean()), float(xx.mean())
    radii = np.hypot(yy - cy, xx - cx)
    r_max = max(float(np.percentile(radii, 98)), 1.0)
    r_norm = radii / r_max
    distal_vals = gray[yy[r_norm >= 0.52], xx[r_norm >= 0.52]]
    prox_vals = gray[yy[r_norm < 0.52], xx[r_norm < 0.52]]
    local_mean = ndimage.uniform_filter(gray, size=7)
    local_sq = ndimage.uniform_filter(gray * gray, size=7)
    local_std = np.sqrt(np.maximum(local_sq - local_mean * local_mean, 0.0))
    distal_contrast = (
        float(local_std[yy[r_norm >= 0.45], xx[r_norm >= 0.45]].mean())
        if (r_norm >= 0.45).any()
        else float(local_std[mask].mean())
    )
    if distal_vals.size and prox_vals.size:
        distal_window_idx = distal_contrast + 0.25 * abs(float(distal_vals.mean() - prox_vals.mean()))
    else:
        distal_window_idx = distal_contrast

    # 3. 叶面纵纹：沿径向切向梯度能量
    interior = eroded if eroded.sum() >= 16 else mask
    iy, ix = np.nonzero(interior)
    dy = iy - cy
    dx = ix - cx
    rn = np.hypot(dx, dy).clip(min=1e-5)
    ux, uy = dx / rn, dy / rn
    g_tangential = np.abs(-gx[iy, ix] * uy + gy[iy, ix] * ux)
    striation_energy = float(g_tangential.mean())

    # 4 & 5. 株型紧凑度与株型规整度
    angles = np.arctan2(yy - cy, xx - cx)
    bins = np.linspace(-math.pi, math.pi, 37)
    bin_idx = np.clip(np.digitize(angles, bins) - 1, 0, 35)
    sector_r = np.zeros(36, dtype=np.float32)
    for b in range(36):
        sel = radii[bin_idx == b]
        if sel.size:
            sector_r[b] = float(np.percentile(sel, 97))
    nonzero_sectors = sector_r[sector_r > 0]
    if nonzero_sectors.size >= 6:
        poly_area = float(0.5 * (2 * math.pi / 36.0) * np.sum(sector_r ** 2))
        solidity = float(np.clip(area / max(poly_area, 1.0), 0.1, 1.0))
        roundness = float(1.0 - np.clip(nonzero_sectors.std() / max(nonzero_sectors.mean(), 1e-5), 0.0, 1.0))
    else:
        solidity = 0.5
        roundness = 0.5

    # 6. 肌色：表皮绿-紫褐相对色度轴
    r_ch = rgb[:, :, 0][mask]
    g_ch = rgb[:, :, 1][mask]
    b_ch = rgb[:, :, 2][mask]
    denom = (r_ch + g_ch + b_ch).clip(min=1e-4)
    skin_tone = float(((g_ch - r_ch) / denom).mean())

    return np.asarray(
        [
            rim_spikiness,
            distal_window_idx,
            striation_energy,
            solidity,
            roundness,
            skin_tone,
        ],
        dtype=np.float32,
    )


class ManifoldInterpreter:
    """Caches gallery embeddings + explicit traits and serves contrastive/manifold analyses."""

    CACHE_VERSION = 2

    def __init__(self, db_path=DB_PATH, runtime_dir=".haworthia_runtime"):
        self.db_path = str(db_path)
        self.runtime_dir = Path(runtime_dir)
        self.cache_path = self.runtime_dir / "manifold_interpreter_cache.npz"
        self._data = None

    def _signature(self, model_path: str | None) -> str:
        conn = sqlite3.connect(self.db_path)
        img_count, max_id = conn.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM images").fetchone()
        tax_count = conn.execute("SELECT COUNT(*) FROM taxonomy").fetchone()[0]
        conn.close()
        m_mtime = int(Path(model_path).stat().st_mtime) if model_path and os.path.exists(model_path) else 0
        m_size = int(Path(model_path).stat().st_size) if model_path and os.path.exists(model_path) else 0
        return f"v{self.CACHE_VERSION}_d{EMBEDDING_DIM}_imgs{img_count}_max{max_id}_tax{tax_count}_m{m_mtime}_{m_size}"

    def ensure_index(self, model, device, model_path: str | None = None, force_rebuild: bool = False):
        sig = self._signature(model_path)
        if not force_rebuild and self._data is not None and self._data.get("signature") == sig:
            return self._data

        if not force_rebuild and self.cache_path.is_file():
            try:
                loaded = np.load(self.cache_path, allow_pickle=False)
                if (
                    str(loaded["signature"].item()) == sig
                    and loaded["features"].ndim == 2
                    and loaded["features"].shape[1] == EMBEDDING_DIM
                ):
                    self._data = self._build_derived_structures(
                        signature=sig,
                        image_ids=loaded["image_ids"],
                        tax_ids=loaded["tax_ids"],
                        features=loaded["features"],
                        traits=loaded["traits"],
                    )
                    return self._data
            except Exception:
                pass

        conn = sqlite3.connect(self.db_path)
        rows = conn.execute(
            "SELECT i.id, i.tax_id, i.orig_path, i.seg_path "
            "FROM images i JOIN taxonomy t ON t.id = i.tax_id "
            "ORDER BY t.species COLLATE NOCASE, t.variant COLLATE NOCASE, i.id"
        ).fetchall()
        conn.close()

        valid = [r for r in rows if os.path.exists(r[2]) and os.path.exists(r[3])]
        if len(valid) < 4:
            raise ValueError("图库中有效分割图像不足，无法建立表型流形索引。")

        model.eval()
        use_amp = (device.type == "cuda")
        feats_list = []
        traits_list = []
        img_ids = []
        tax_ids = []

        def _prep_one(item):
            iid, tid, orig_p, seg_p = item
            with Image.open(orig_p) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
            with Image.open(seg_p) as sm:
                alpha = sm.getchannel("A").copy() if "A" in sm.getbands() else Image.new("L", sm.size, 255)
            pil_rgb, pil_alpha = val_transforms.prepare_pil(rgb, alpha)
            tr = compute_explicit_morphometrics(pil_rgb, pil_alpha)
            t_img, t_mask = val_transforms.apply_with_mask(rgb, alpha)
            return int(iid), int(tid), tr, t_img, t_mask

        batch_size = 64
        workers = min(8, os.cpu_count() or 4)
        with torch.inference_mode(), ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(valid), batch_size):
                chunk = valid[start:start + batch_size]
                prepared = list(pool.map(_prep_one, chunk))
                tensors, masks = [], []
                for iid, tid, tr, t_img, t_mask in prepared:
                    traits_list.append(tr)
                    tensors.append(t_img)
                    masks.append(t_mask)
                    img_ids.append(iid)
                    tax_ids.append(tid)

                b_img = torch.stack(tensors).to(device)
                b_msk = torch.stack(masks).to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    z = model(b_img, fg_mask=b_msk).float().cpu()
                feats_list.append(F.normalize(z, p=2, dim=1))

        features = torch.cat(feats_list, dim=0).numpy().astype(np.float32)
        traits = np.vstack(traits_list).astype(np.float32)
        image_ids = np.asarray(img_ids, dtype=np.int64)
        tax_ids_arr = np.asarray(tax_ids, dtype=np.int64)

        try:
            self.runtime_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                self.cache_path,
                signature=np.asarray(sig),
                image_ids=image_ids,
                tax_ids=tax_ids_arr,
                features=features,
                traits=traits,
            )
        except Exception:
            pass

        self._data = self._build_derived_structures(
            signature=sig,
            image_ids=image_ids,
            tax_ids=tax_ids_arr,
            features=features,
            traits=traits,
        )
        return self._data

    def _build_derived_structures(self, signature, image_ids, tax_ids, features, traits):
        conn = sqlite3.connect(self.db_path)
        tax_rows = conn.execute("SELECT id, species, variant FROM taxonomy").fetchall()
        img_rows = conn.execute("SELECT id, orig_path, seg_path FROM images").fetchall()
        conn.close()

        tax_meta = {int(r[0]): (r[1], r[2] or "") for r in tax_rows}
        img_paths = {int(r[0]): (r[1], r[2]) for r in img_rows}

        unique_tids = sorted(
            {int(t) for t in tax_ids if int(t) in tax_meta},
            key=lambda t: (tax_meta[t][0].lower(), tax_meta[t][1].lower(), t),
        )
        tid_to_cid = {t: i for i, t in enumerate(unique_tids)}
        num_classes = len(unique_tids)

        centroids = np.zeros((num_classes, features.shape[1]), dtype=np.float32)
        sub_protos = {}
        radii_p90 = np.zeros(num_classes, dtype=np.float32)
        core_image_id = {}
        class_indices = {}

        raw_by_cid = {}
        for cid, tid in enumerate(unique_tids):
            idxs = np.nonzero(tax_ids == tid)[0]
            class_indices[cid] = idxs
            vals = features[idxs]
            raw_by_cid[cid] = vals
            c = vals.mean(axis=0)
            c = c / max(float(np.linalg.norm(c)), 1e-8)
            centroids[cid] = c

            sims_to_c = vals @ c
            core_image_id[cid] = int(image_ids[idxs[int(np.argmax(sims_to_c))]])

        adaptive_subs = select_adaptive_subprototypes(raw_by_cid, max_prototypes=10, min_cluster_size=2)
        for cid, vals in raw_by_cid.items():
            subs, _ = adaptive_subs[cid]
            sub_protos[cid] = subs
            intra_dists = 1.0 - (vals @ subs.T).max(axis=1)
            radii_p90[cid] = float(np.percentile(intra_dists, 90)) if len(intra_dists) > 1 else 0.18

        sim_all = np.clip(features @ features.T, -1.0, 1.0)
        np.fill_diagonal(sim_all, -9.0)
        k_nn = min(8, len(features) - 1)
        top_k_idx = np.argpartition(-sim_all, kth=k_nn, axis=1)[:, :k_nn]
        top_k_sims = np.take_along_axis(sim_all, top_k_idx, axis=1)
        order_k = np.argsort(-top_k_sims, axis=1)
        top_k_sims = np.take_along_axis(top_k_sims, order_k, axis=1)

        knn5_dists = 1.0 - top_k_sims[:, :min(5, k_nn)].mean(axis=1)
        sorted_wild_knn5 = np.sort(knn5_dists)

        # 类群级k-NN流形邻接图（追踪跨变种渐变路径）
        c_sim = np.clip(centroids @ centroids.T, -1.0, 1.0)
        np.fill_diagonal(c_sim, -9.0)
        k_tax = min(5, max(1, num_classes - 1))
        adj = defaultdict(dict)
        taxon_neighbors = defaultdict(set)
        for ci in range(num_classes):
            nbrs = np.argsort(-c_sim[ci])[:k_tax]
            for cj in nbrs:
                cj = int(cj)
                s_ij = float(c_sim[ci, cj])
                if s_ij >= 0.28:
                    ang = float(math.acos(max(-1.0, min(1.0, s_ij))))
                    adj[ci][cj] = ang
                    adj[cj][ci] = ang
                    taxon_neighbors[ci].add(cj)
                    taxon_neighbors[cj].add(ci)

        trait_mean = traits.mean(axis=0)
        trait_std = traits.std(axis=0).clip(min=1e-6)
        traits_z = (traits - trait_mean) / trait_std
        emb_from_traits = Ridge(alpha=10.0).fit(traits_z, features)
        pred_features = emb_from_traits.predict(traits_z)

        return {
            "signature": signature,
            "image_ids": image_ids,
            "tax_ids": tax_ids,
            "features": features,
            "traits": traits,
            "traits_z": traits_z,
            "trait_mean": trait_mean,
            "trait_std": trait_std,
            "pred_features_from_traits": pred_features.astype(np.float32),
            "tax_meta": tax_meta,
            "img_paths": img_paths,
            "unique_tids": unique_tids,
            "tid_to_cid": tid_to_cid,
            "centroids": centroids,
            "sub_protos": sub_protos,
            "radii_p90": radii_p90,
            "core_image_id": core_image_id,
            "class_indices": class_indices,
            "sorted_wild_knn5": sorted_wild_knn5,
            "adj": adj,
            "taxon_neighbors": taxon_neighbors,
        }

    @staticmethod
    def _taxon_label(species: str, variant: str) -> str:
        sp = species.replace("Haworthia ", "H. ")
        if variant and variant.lower() != species.split()[-1].lower():
            return f"{sp} var. {variant}"
        return f"{sp} ({variant})" if variant else sp

    def summarize_species_nonconvexity(self, model, device, model_path=None):
        """Compute spherical chord-intrusion statistics across multi-variety species."""
        data = self.ensure_index(model, device, model_path)
        centroids = data["centroids"]
        unique_tids = data["unique_tids"]
        tax_meta = data["tax_meta"]
        sim_mat = centroids @ centroids.T

        sp_to_cids = defaultdict(list)
        for cid, tid in enumerate(unique_tids):
            sp_to_cids[tax_meta[tid][0]].append(cid)

        species_rows = []
        intrusion_examples = []
        total_chords = 0
        total_intruded = 0
        total_strict = 0

        for sp, cids in sorted(sp_to_cids.items()):
            if len(cids) < 2:
                continue
            n_pairs = 0
            n_intruded = 0
            n_strict = 0
            for i in range(len(cids)):
                for j in range(i + 1, len(cids)):
                    ca, cb = cids[i], cids[j]
                    mid = centroids[ca] + centroids[cb]
                    norm = float(np.linalg.norm(mid))
                    if norm < 1e-8:
                        continue
                    mid = mid / norm
                    m_sims = centroids @ mid
                    best_any = int(np.argmax(m_sims))
                    m_int = m_sims.copy()
                    m_int[ca] = -9.0
                    m_int[cb] = -9.0
                    best_int = int(np.argmax(m_int))

                    sp_any = tax_meta[unique_tids[best_any]][0]
                    sp_int = tax_meta[unique_tids[best_int]][0]
                    is_strict = (sp_any != sp)
                    is_intruded = (sp_int != sp)
                    n_pairs += 1
                    total_chords += 1
                    if is_intruded:
                        n_intruded += 1
                        total_intruded += 1
                    if is_strict:
                        n_strict += 1
                        total_strict += 1
                    if is_intruded:
                        ta, tb, ti = unique_tids[ca], unique_tids[cb], unique_tids[best_int]
                        intrusion_examples.append({
                            "species": sp,
                            "tax_a_id": int(ta),
                            "tax_b_id": int(tb),
                            "tax_a": self._taxon_label(*tax_meta[ta]),
                            "tax_b": self._taxon_label(*tax_meta[tb]),
                            "pair_cosine": round(float(sim_mat[ca, cb]), 3),
                            "intruder_tax_id": int(ti),
                            "intruder": self._taxon_label(*tax_meta[ti]),
                            "midpoint_cosine": round(float(m_sims[best_int]), 3),
                            "strict_hole": bool(is_strict),
                        })

            species_rows.append({
                "species": sp,
                "variety_count": len(cids),
                "chord_count": n_pairs,
                "intruded_chords": n_intruded,
                "strict_hole_chords": n_strict,
                "intrusion_rate": round(100.0 * n_intruded / max(1, n_pairs), 1),
            })

        species_rows.sort(key=lambda r: (-r["intruded_chords"], -r["intrusion_rate"], r["species"]))
        intrusion_examples.sort(key=lambda r: (not r["strict_hole"], r["pair_cosine"]))
        return {
            "total_multi_variety_species": len(species_rows),
            "total_chords": total_chords,
            "intruded_chords": total_intruded,
            "strict_hole_chords": total_strict,
            "overall_intrusion_rate": round(100.0 * total_intruded / max(1, total_chords), 1),
            "species_table": species_rows,
            "top_intrusions": intrusion_examples[:40],
        }

    def _shortest_manifold_path(self, data, cid_a: int, cid_b: int):
        """Find geodesic shortest path between cid_a and cid_b on the local k-NN taxon graph."""
        adj = data["adj"]
        dist = {cid_a: 0.0}
        prev = {}
        pq = [(0.0, cid_a)]
        visited = set()
        while pq:
            d_u, u = heapq.heappop(pq)
            if u in visited:
                continue
            visited.add(u)
            if u == cid_b:
                break
            for v, w in adj[u].items():
                if u == cid_a and v == cid_b and float(np.dot(data["centroids"][cid_a], data["centroids"][cid_b])) < 0.55:
                    continue
                nd = d_u + w
                if nd < dist.get(v, 1e9):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))

        if cid_b not in dist:
            return None, math.inf
        path = []
        cur = cid_b
        while cur != cid_a:
            path.append(cur)
            cur = prev[cur]
        path.append(cid_a)
        path.reverse()
        return path, float(dist[cid_b])

    def _load_clean_thumb(self, orig_path: str, seg_path: str, size: int = 180) -> Image.Image:
        with Image.open(orig_path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
        with Image.open(seg_path) as sm:
            alpha = sm.getchannel("A").copy() if "A" in sm.getbands() else Image.new("L", sm.size, 255)
        pil_rgb, _ = val_transforms.prepare_pil(rgb, alpha, bg_color=(244, 244, 242))
        return pil_rgb.resize((size, size), Image.Resampling.LANCZOS)

    def explain_geodesic_vs_chord(self, model, device, tax_a_id: int, tax_b_id: int, model_path=None):
        """Compare curved k-NN manifold path against straight spherical chord between two taxa."""
        data = self.ensure_index(model, device, model_path)
        tid_to_cid = data["tid_to_cid"]
        if tax_a_id not in tid_to_cid or tax_b_id not in tid_to_cid:
            raise ValueError("所选类群不在当前流形索引中。")
        if tax_a_id == tax_b_id:
            raise ValueError("请选择两个不同的类群进行比较。")

        cid_a, cid_b = tid_to_cid[tax_a_id], tid_to_cid[tax_b_id]
        tax_meta = data["tax_meta"]
        unique_tids = data["unique_tids"]
        centroids = data["centroids"]
        features = data["features"]
        img_paths = data["img_paths"]

        mu_a, mu_b = centroids[cid_a], centroids[cid_b]
        cos_ab = float(np.clip(np.dot(mu_a, mu_b), -1.0, 1.0))
        chord_angle = float(math.acos(cos_ab))

        path_nodes, geo_angle = self._shortest_manifold_path(data, cid_a, cid_b)
        connected = path_nodes is not None
        detour_ratio = round(geo_angle / max(chord_angle, 1e-4), 2) if connected else None

        if connected:
            if len(path_nodes) > 6:
                picks = np.linspace(0, len(path_nodes) - 1, 6).round().astype(int)
                sampled_cids = [path_nodes[int(i)] for i in picks]
            else:
                sampled_cids = path_nodes
        else:
            sampled_cids = [cid_a, cid_b]

        sp_a, _ = tax_meta[tax_a_id]
        sp_b, _ = tax_meta[tax_b_id]
        same_species = (sp_a == sp_b)

        waypoints = []
        foreign_detour = False
        for step_cid in sampled_cids:
            tid_w = int(unique_tids[step_cid])
            sp_w, var_w = tax_meta[tid_w]
            is_foreign = (same_species and sp_w != sp_a) or ((not same_species) and sp_w not in (sp_a, sp_b))
            if is_foreign:
                foreign_detour = True
            waypoints.append({
                "image_id": int(data["core_image_id"][step_cid]),
                "tax_id": tid_w,
                "label": self._taxon_label(sp_w, var_w),
                "is_foreign_species": bool(is_foreign),
            })

        ts = np.linspace(0.0, 1.0, 21)
        chord_densities = []
        for t in ts:
            pt = (1.0 - t) * mu_a + t * mu_b
            pt /= max(float(np.linalg.norm(pt)), 1e-8)
            sims = features @ pt
            top5 = np.sort(sims)[-5:]
            knn5_d = float(1.0 - top5.mean())
            pct_out = float(np.searchsorted(data["sorted_wild_knn5"], knn5_d) / len(data["sorted_wild_knn5"]))
            chord_densities.append(round(100.0 * (1.0 - pct_out), 1))

        mid = (mu_a + mu_b) / max(float(np.linalg.norm(mu_a + mu_b)), 1e-8)
        m_sims = centroids @ mid
        best_any_cid = int(np.argmax(m_sims))
        m_int = m_sims.copy()
        m_int[cid_a] = -9.0
        m_int[cid_b] = -9.0
        best_int_cid = int(np.argmax(m_int))
        intruder_tid = unique_tids[best_int_cid]
        intruder_sp, intruder_var = tax_meta[intruder_tid]
        intruder_is_foreign = (intruder_sp not in (sp_a, sp_b))
        strict_hole = (tax_meta[unique_tids[best_any_cid]][0] not in (sp_a, sp_b))
        intruder_img_id = data["core_image_id"][best_int_cid]

        n_cols = max(len(waypoints), 4)
        fig = plt.figure(figsize=(2.25 * n_cols, 5.8))
        gs = fig.add_gridspec(2, n_cols, height_ratios=[1.08, 1.0], hspace=0.40, wspace=0.15)

        for col, wp in enumerate(waypoints):
            ax = fig.add_subplot(gs[0, col])
            orig_p, seg_p = img_paths[wp["image_id"]]
            thumb = self._load_clean_thumb(orig_p, seg_p, size=190)
            ax.imshow(thumb)
            border_color = "#c53030" if wp["is_foreign_species"] else ("#2b6cb0" if col in (0, len(waypoints) - 1) else "#2f855a")
            for spine in ax.spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(2.0 if wp["is_foreign_species"] else 1.3)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                step_tag = "起点"
            elif col == len(waypoints) - 1:
                step_tag = "终点"
            elif wp["is_foreign_species"]:
                step_tag = f"经外物种#{col}"
            else:
                step_tag = f"中间节点#{col}"
            ax.set_title(f"{step_tag}\n{wp['label']}", fontsize=8.0, color=border_color, pad=4)

        if not connected:
            fig.text(0.5, 0.72, "当前图库k-NN邻接图上未形成连续路径", ha="center", color="#c53030", fontsize=9.5)

        ax_curve = fig.add_subplot(gs[1, :max(2, n_cols - 2)])
        ax_curve.plot(ts, chord_densities, color="#2b6cb0", linewidth=1.9, marker="o", markersize=3.0)
        ax_curve.fill_between(ts, 0, chord_densities, color="#90cdf4", alpha=0.25)
        ax_curve.axhline(10.0, color="#c53030", linestyle="--", linewidth=1.0, label="图库低密度阈值(10%)")
        ax_curve.axvline(0.5, color="#718096", linestyle=":", linewidth=1.0)
        ax_curve.set_xlim(0.0, 1.0)
        ax_curve.set_ylim(0.0, 105.0)
        name_a_short = tax_meta[tax_a_id][1] or sp_a.split()[-1]
        name_b_short = tax_meta[tax_b_id][1] or sp_b.split()[-1]
        ax_curve.set_xlabel(f"球面弦插值比例t（0={name_a_short}，1={name_b_short}）", fontsize=8.6)
        ax_curve.set_ylabel("图库样本密度分位(%)", fontsize=8.6)
        ax_curve.tick_params(labelsize=8.0)
        title_curve = (
            f"球面弦密度剖面（两端余弦={cos_ab:.3f}"
            + (f"，测地绕行比={detour_ratio}x）" if detour_ratio else "，路径未连通）")
        )
        ax_curve.set_title(title_curve, fontsize=9.2)
        ax_curve.legend(loc="upper right", fontsize=8.0)
        ax_curve.grid(alpha=0.22)

        ax_int = fig.add_subplot(gs[1, max(2, n_cols - 2):])
        orig_i, seg_i = img_paths[intruder_img_id]
        ax_int.imshow(self._load_clean_thumb(orig_i, seg_i, size=200))
        ax_int.set_xticks([])
        ax_int.set_yticks([])
        int_color = "#c53030" if intruder_is_foreign else "#2f855a"
        for spine in ax_int.spines.values():
            spine.set_edgecolor(int_color)
            spine.set_linewidth(2.0)
        hole_tag = "外物种更贴近弦中点" if strict_hole else ("弦中点最近为外物种" if intruder_is_foreign else "弦中点最近为同种类群")
        ax_int.set_title(
            f"{hole_tag}\n{self._taxon_label(intruder_sp, intruder_var)}（余弦={float(m_sims[best_int_cid]):.3f}）",
            fontsize=8.5,
            color=int_color,
            pad=4,
        )

        png_bytes = _fig_to_png_bytes(fig, dpi=145)
        return {
            "tax_a": self._taxon_label(*tax_meta[tax_a_id]),
            "tax_b": self._taxon_label(*tax_meta[tax_b_id]),
            "same_species": bool(same_species),
            "pair_cosine": round(cos_ab, 4),
            "manifold_connected": bool(connected),
            "detour_ratio": detour_ratio,
            "foreign_species_detour": bool(foreign_detour),
            "chord_midpoint_density_pct": chord_densities[10],
            "chord_min_density_pct": min(chord_densities[4:17]),
            "midpoint_nearest_taxon": self._taxon_label(intruder_sp, intruder_var),
            "midpoint_nearest_cosine": round(float(m_sims[best_int_cid]), 4),
            "intruded_by_foreign_species": bool(intruder_is_foreign),
            "strict_hole": bool(strict_hole),
            "waypoints": waypoints,
            "figure_png_b64": _png_bytes_to_b64(png_bytes),
            "figure_png_bytes": png_bytes,
        }

    @staticmethod
    def _combined_patch_map(map_dino: torch.Tensor, map_micro: torch.Tensor) -> np.ndarray:
        micro_aligned = F.adaptive_avg_pool2d(map_micro.float(), map_dino.shape[-2:])
        dino_n = F.normalize(map_dino.float(), p=2, dim=1) * math.sqrt(0.55)
        micro_n = F.normalize(micro_aligned, p=2, dim=1) * math.sqrt(0.45)
        return torch.cat([dino_n, micro_n], dim=1)[0].cpu().numpy()

    def _counterfactual_spatial_maps(self, model, device, tensor_in, fg_mask, mu_a: np.ndarray, mu_b: np.ndarray):
        """Dual-stream 28x28 + 49x49 local 3x3 patch ablation on DINOv2 and micro-texture feature maps."""
        model.eval()
        use_amp = (device.type == "cuda")
        with torch.inference_mode():
            x = tensor_in.unsqueeze(0).to(device)
            m = fg_mask.unsqueeze(0).to(device).float()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                cls_dino, map_dino, map_micro = model.backbone(x)
                z_base, _, _, _, _ = model.project_from_spatial_maps(cls_dino, map_dino, map_micro, m)
            z_base = z_base.float()[0]
            cls_dino = cls_dino.float()
            map_dino = map_dino.float()
            map_micro = map_micro.float()

            H_d, W_d = map_dino.shape[-2:]
            H_m, W_m = map_micro.shape[-2:]
            hard_fg_d = (F.adaptive_avg_pool2d(m, (H_d, W_d)) > 0.10).float()
            hard_fg_m = (F.adaptive_avg_pool2d(m, (H_m, W_m)) > 0.10).float()

            fg_cells = (hard_fg_d[0, 0] > 0.5).cpu().numpy()
            if not fg_cells.any():
                fg_cells = np.ones((H_d, W_d), dtype=bool)
                hard_fg_d = torch.ones_like(hard_fg_d)
                hard_fg_m = torch.ones_like(hard_fg_m)

            ua = torch.from_numpy(mu_a).to(device=device, dtype=torch.float32)
            ub = torch.from_numpy(mu_b).to(device=device, dtype=torch.float32)
            base_sa = float(torch.dot(z_base, ua).item())
            base_sb = float(torch.dot(z_base, ub).item())
            base_diff = base_sa - base_sb

            support_a = np.zeros((H_d, W_d), dtype=np.float32)
            contrast_ab = np.zeros((H_d, W_d), dtype=np.float32)

            coords = [(r, c) for r in range(H_d) for c in range(W_d) if fg_cells[r, c]]
            if coords:
                mean_dino = (map_dino * hard_fg_d).sum(dim=(2, 3), keepdim=True) / hard_fg_d.sum().clamp_min(1.0)
                mean_micro = (map_micro * hard_fg_m).sum(dim=(2, 3), keepdim=True) / hard_fg_m.sum().clamp_min(1.0)
                chunk_sz = 64
                for start in range(0, len(coords), chunk_sz):
                    sub_coords = coords[start:start + chunk_sz]
                    n_sub = len(sub_coords)
                    ab_dino = map_dino.repeat(n_sub, 1, 1, 1)
                    ab_micro = map_micro.repeat(n_sub, 1, 1, 1)
                    cls_rep = cls_dino.repeat(n_sub, 1)
                    m_rep = m.repeat(n_sub, 1, 1, 1)
                    for idx_c, (r, c) in enumerate(sub_coords):
                        r0, r1 = max(0, r - 1), min(H_d, r + 2)
                        c0, c1 = max(0, c - 1), min(W_d, c + 2)
                        ab_dino[idx_c, :, r0:r1, c0:c1] = mean_dino[0]

                        mr0 = max(0, int(round(r0 * H_m / H_d)))
                        mr1 = min(H_m, max(mr0 + 1, int(round(r1 * H_m / H_d))))
                        mc0 = max(0, int(round(c0 * W_m / W_d)))
                        mc1 = min(W_m, max(mc0 + 1, int(round(c1 * W_m / W_d))))
                        ab_micro[idx_c, :, mr0:mr1, mc0:mc1] = mean_micro[0]

                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        z_ab, _, _, _, _ = model.project_from_spatial_maps(cls_rep, ab_dino, ab_micro, m_rep)
                    z_ab = z_ab.float()
                    sa_ab = (z_ab @ ua).cpu().numpy()
                    sb_ab = (z_ab @ ub).cpu().numpy()
                    for idx_c, (r, c) in enumerate(sub_coords):
                        support_a[r, c] = base_sa - float(sa_ab[idx_c])
                        contrast_ab[r, c] = base_diff - float(sa_ab[idx_c] - sb_ab[idx_c])

            combined_map = self._combined_patch_map(map_dino, map_micro)
            return z_base.cpu().numpy(), combined_map, fg_cells, support_a, contrast_ab

    def explain_single_plant(
        self,
        model,
        device,
        segmented_rgba: Image.Image,
        compare_tax_id: int | None = None,
        model_path: str | None = None,
    ):
        """Objective single-plant contrastive attribution, local block matching, and 2D subspace projection."""
        data = self.ensure_index(model, device, model_path)
        centroids = data["centroids"]
        sub_protos = data["sub_protos"]
        unique_tids = data["unique_tids"]
        tid_to_cid = data["tid_to_cid"]
        tax_meta = data["tax_meta"]
        features = data["features"]
        img_paths = data["img_paths"]

        pil_rgb_gray, pil_alpha = val_transforms.prepare_pil(segmented_rgba, bg_color=(244, 244, 242))
        pil_rgb_black, _ = val_transforms.prepare_pil(segmented_rgba, bg_color=(16, 18, 22))
        tensor_in, fg_mask = val_transforms.apply_with_mask(segmented_rgba)

        model.eval()
        with torch.inference_mode():
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                z0 = model(
                    tensor_in.unsqueeze(0).to(device),
                    fg_mask=fg_mask.unsqueeze(0).to(device),
                ).float().cpu().numpy()[0]
        z0 = z0 / max(float(np.linalg.norm(z0)), 1e-8)

        num_classes = len(unique_tids)
        sub_rows = []
        sub_ranges = []
        cursor = 0
        for cid in range(num_classes):
            subs = sub_protos[cid]
            sub_rows.append(subs)
            sub_ranges.append((cursor, cursor + len(subs)))
            cursor += len(subs)
        all_subs = np.vstack(sub_rows).astype(np.float32)
        reranked = score_with_component_reranking(z0, all_subs)

        taxon_scores = np.zeros(num_classes, dtype=np.float32)
        taxon_base_cos = np.zeros(num_classes, dtype=np.float32)
        taxon_gestalt_cos = np.zeros(num_classes, dtype=np.float32)
        taxon_micro_cos = np.zeros(num_classes, dtype=np.float32)
        taxon_outer_cos = np.zeros(num_classes, dtype=np.float32)
        taxon_veto = np.zeros(num_classes, dtype=np.float32)
        best_sub_vec = np.zeros_like(centroids)
        for cid, (s0, s1) in enumerate(sub_ranges):
            sl_final = reranked["final_scores"][s0:s1]
            best_m = int(np.argmax(sl_final))
            g_idx = s0 + best_m
            taxon_scores[cid] = float(reranked["final_scores"][g_idx])
            taxon_base_cos[cid] = float(reranked["base_scores"][g_idx])
            taxon_gestalt_cos[cid] = float(reranked["gestalt_scores"][g_idx])
            taxon_micro_cos[cid] = float(reranked["micro_scores"][g_idx])
            taxon_outer_cos[cid] = float(reranked["outer_scores"][g_idx])
            taxon_veto[cid] = float(reranked["veto_penalties"][g_idx])
            best_sub_vec[cid] = sub_protos[cid][best_m]

        ranked_cids = np.argsort(-taxon_scores)
        cid_a = int(ranked_cids[0])
        if compare_tax_id is not None and compare_tax_id in tid_to_cid and tid_to_cid[compare_tax_id] != cid_a:
            cid_b = int(tid_to_cid[compare_tax_id])
        else:
            cid_b = int(ranked_cids[1])

        tid_a, tid_b = unique_tids[cid_a], unique_tids[cid_b]
        label_a = self._taxon_label(*tax_meta[tid_a])
        label_b = self._taxon_label(*tax_meta[tid_b])
        mu_a = best_sub_vec[cid_a]
        mu_b = best_sub_vec[cid_b]

        best_g_cid = int(np.argmax(taxon_gestalt_cos))
        best_m_cid = int(np.argmax(taxon_micro_cos))
        g_gap = float(taxon_gestalt_cos[best_g_cid] - taxon_gestalt_cos[cid_a])
        m_gap = float(taxon_micro_cos[best_m_cid] - taxon_micro_cos[cid_a])
        gm_spread = abs(float(taxon_gestalt_cos[cid_a] - taxon_micro_cos[cid_a]))
        component_conflict = False
        component_conflict_note = ""
        if (best_g_cid != cid_a and g_gap > 0.03) or (best_m_cid != cid_a and m_gap > 0.03):
            component_conflict = True
            g_lbl = self._taxon_label(*tax_meta[unique_tids[best_g_cid]])
            m_lbl = self._taxon_label(*tax_meta[unique_tids[best_m_cid]])
            component_conflict_note = (
                f"分项特征存在分化：整体株型最接近{g_lbl}，叶缘与窗纹细节最接近{m_lbl}，"
                "建议结合栽培状态与叶尖细部人工复核。"
            )
        elif gm_spread > 0.14:
            component_conflict = True
            component_conflict_note = (
                f"分项得分落差较大（整体株型{float(taxon_gestalt_cos[cid_a]):.3f}，"
                f"叶缘与窗纹{float(taxon_micro_cos[cid_a]):.3f}），可能受徒长、控水包拢或局部遮挡影响。"
            )

        # 1. 反事实28x28+49x49双路局部差分归因
        z, M_query, fg_cells, support_a, contrast_ab = self._counterfactual_spatial_maps(
            model, device, tensor_in, fg_mask, mu_a, mu_b
        )

        # 2. 图库经验密度与最佳双原型球面弦投影（仅报告客观几何位置，不推断野生/园艺身份）
        sims_gallery = features @ z
        top5_wild = np.sort(sims_gallery)[-5:]
        knn5_dist = float(1.0 - top5_wild.mean())
        wild_out_pct = float(np.searchsorted(data["sorted_wild_knn5"], knn5_dist) / len(data["sorted_wild_knn5"]))
        gallery_density_pct = round(100.0 * (1.0 - wild_out_pct), 1)
        intra_dist_a = float(1.0 - taxon_base_cos[cid_a])
        radius_a_p90 = float(data["radii_p90"][cid_a])

        top_pool = [int(c) for c in ranked_cids[:8]]
        best_chord = None
        ts_grid = np.linspace(0.05, 0.95, 37)
        for i_idx in range(len(top_pool)):
            for j_idx in range(i_idx + 1, len(top_pool)):
                c1, c2 = top_pool[i_idx], top_pool[j_idx]
                v1, v2 = best_sub_vec[c1], best_sub_vec[c2]
                pts = (1.0 - ts_grid[:, None]) * v1[None, :] + ts_grid[:, None] * v2[None, :]
                pts /= np.clip(np.linalg.norm(pts, axis=1, keepdims=True), 1e-8, None)
                c_sims = pts @ z
                k_best = int(np.argmax(c_sims))
                s_best = float(c_sims[k_best])
                t_best = float(ts_grid[k_best])
                if best_chord is None or s_best > best_chord["chord_sim"]:
                    best_chord = {
                        "c1": c1,
                        "c2": c2,
                        "t": t_best,
                        "chord_sim": s_best,
                    }

        c1, c2 = best_chord["c1"], best_chord["c2"]
        t_mix = best_chord["t"]
        chord_sim = best_chord["chord_sim"]
        mix_gain = chord_sim - float(taxon_scores[cid_a])
        chord_label_1 = self._taxon_label(*tax_meta[unique_tids[c1]])
        chord_label_2 = self._taxon_label(*tax_meta[unique_tids[c2]])

        in_envelope = intra_dist_a <= max(radius_a_p90 * 1.15, 0.03)
        if in_envelope and mix_gain < 0.025:
            gallery_position = "图库单原型包络内"
        elif 0.18 <= t_mix <= 0.82 and mix_gain >= 0.025:
            gallery_position = "双原型插值弦区间"
        else:
            gallery_position = "图库原型包络外侧"

        # 3. 与首选类群核心代表图的局部块比对
        core_iid_a = data["core_image_id"][cid_a]
        orig_a, seg_a = img_paths[core_iid_a]
        with Image.open(orig_a) as ima:
            rgb_a_raw = ImageOps.exif_transpose(ima).convert("RGB")
        with Image.open(seg_a) as sma:
            alpha_a_raw = sma.getchannel("A").copy() if "A" in sma.getbands() else Image.new("L", sma.size, 255)
        pil_ref_a, _ = val_transforms.prepare_pil(rgb_a_raw, alpha_a_raw, bg_color=(244, 244, 242))
        t_ref_a, m_ref_a = val_transforms.apply_with_mask(rgb_a_raw, alpha_a_raw)
        with torch.inference_mode():
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                _, ref_dino, ref_micro = model.backbone(t_ref_a.unsqueeze(0).to(device))
            M_ref_a = self._combined_patch_map(ref_dino, ref_micro)
            H_g, W_g = M_ref_a.shape[-2:]
            fg_ref_a = (
                F.adaptive_avg_pool2d(m_ref_a.unsqueeze(0).float(), (H_g, W_g))[0, 0].numpy() > 0.10
            )

        masked_contrast = np.where(fg_cells, contrast_ab, -1e9)
        r_star, c_star = np.unravel_index(int(np.argmax(masked_contrast)), masked_contrast.shape)
        q_vec = M_query[:, r_star, c_star]
        q_vec = q_vec / max(float(np.linalg.norm(q_vec)), 1e-8)

        ref_flat = M_ref_a.reshape(M_ref_a.shape[0], -1)
        ref_norms = np.linalg.norm(ref_flat, axis=0, keepdims=True).clip(min=1e-8)
        patch_sims = (q_vec[:, None] * (ref_flat / ref_norms)).sum(axis=0).reshape(H_g, W_g)
        patch_sims = np.where(fg_ref_a, patch_sims, -1e9)
        r_ref, c_ref = np.unravel_index(int(np.argmax(patch_sims)), patch_sims.shape)
        best_patch_sim = float(patch_sims[r_ref, c_ref])

        # 4. 6项显式单指标与整体形态耦合残差
        q_traits = compute_explicit_morphometrics(pil_rgb_gray, pil_alpha)
        q_traits_z = (q_traits - data["trait_mean"]) / data["trait_std"]
        idxs_a = data["class_indices"][cid_a]
        idxs_b = data["class_indices"][cid_b]
        traits_a_z = data["traits_z"][idxs_a]
        traits_b_z = data["traits_z"][idxs_b]

        ab_idxs = np.concatenate([idxs_a, idxs_b])
        disc_axis = centroids[cid_a] - centroids[cid_b]
        disc_axis /= max(float(np.linalg.norm(disc_axis)), 1e-8)
        true_proj = features[ab_idxs] @ disc_axis
        explicit_proj = data["pred_features_from_traits"][ab_idxs] @ disc_axis
        var_true = float(np.var(true_proj))
        if var_true > 1e-8:
            corr = float(np.corrcoef(true_proj, explicit_proj)[0, 1]) if np.std(explicit_proj) > 1e-8 else 0.0
            explicit_r2 = float(np.clip(corr * corr, 0.0, 1.0))
        else:
            explicit_r2 = 0.0
        gestalt_residual_pct = round(100.0 * (1.0 - explicit_r2), 1)
        explicit_explained_pct = round(100.0 * explicit_r2, 1)

        # 5. 绘制比例协调的四联解释图
        fig = plt.figure(figsize=(12.6, 7.6))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.24], height_ratios=[1.02, 1.0], hspace=0.35, wspace=0.26)
        marker_color = "#b91c1c"

        # 图1：对比差分归因
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(pil_rgb_black)
        up_contrast = F.interpolate(
            torch.from_numpy(contrast_ab)[None, None],
            size=(DEFAULT_INPUT_SIZE, DEFAULT_INPUT_SIZE),
            mode="bilinear",
            align_corners=False,
        )[0, 0].numpy()
        alpha_np = (np.asarray(pil_alpha, dtype=np.float32) / 255.0) > 0.08
        vmax = max(float(np.percentile(np.abs(up_contrast[alpha_np]), 98)) if alpha_np.any() else 0.01, 1e-4)
        masked_heat = np.ma.masked_where(~alpha_np, up_contrast)
        im_heat = ax1.imshow(masked_heat, cmap="coolwarm", vmin=-vmax, vmax=vmax, alpha=0.60)
        cell_px = DEFAULT_INPUT_SIZE / H_g
        rect_q = plt.Rectangle(
            ((c_star - 1.2) * cell_px, (r_star - 1.2) * cell_px),
            2.4 * cell_px,
            2.4 * cell_px,
            fill=False,
            edgecolor="#f6ad55",
            linewidth=2.0,
        )
        ax1.add_patch(rect_q)
        ax1.set_xticks([])
        ax1.set_yticks([])
        ax1.set_title(
            f"1. 对比差分归因：{label_a}\n对比{label_b}（红支持首选，蓝偏向对比）",
            fontsize=8.8,
            pad=6,
        )
        cbar = plt.colorbar(im_heat, ax=ax1, fraction=0.042, pad=0.02)
        cbar.ax.tick_params(labelsize=8.0)

        # 图2：局部块比对
        ax2 = fig.add_subplot(gs[0, 1])
        canvas_match = Image.new("RGB", (DEFAULT_INPUT_SIZE * 2 + 16, DEFAULT_INPUT_SIZE), (255, 255, 255))
        q_draw = pil_rgb_gray.copy()
        r_draw = pil_ref_a.copy()
        dq = ImageDraw.Draw(q_draw)
        dr = ImageDraw.Draw(r_draw)
        box_q = [
            max(0, int((c_star - 1.5) * cell_px)),
            max(0, int((r_star - 1.5) * cell_px)),
            min(DEFAULT_INPUT_SIZE - 1, int((c_star + 2.5) * cell_px)),
            min(DEFAULT_INPUT_SIZE - 1, int((r_star + 2.5) * cell_px)),
        ]
        box_r = [
            max(0, int((c_ref - 1.5) * cell_px)),
            max(0, int((r_ref - 1.5) * cell_px)),
            min(DEFAULT_INPUT_SIZE - 1, int((c_ref + 2.5) * cell_px)),
            min(DEFAULT_INPUT_SIZE - 1, int((r_ref + 2.5) * cell_px)),
        ]
        dq.rectangle(box_q, outline="#d97706", width=4)
        dr.rectangle(box_r, outline="#2f855a", width=4)
        canvas_match.paste(q_draw, (0, 0))
        canvas_match.paste(r_draw, (DEFAULT_INPUT_SIZE + 16, 0))
        ax2.imshow(canvas_match)
        qx_mid = 0.5 * (box_q[0] + box_q[2])
        qy_mid = 0.5 * (box_q[1] + box_q[3])
        rx_mid = DEFAULT_INPUT_SIZE + 16 + 0.5 * (box_r[0] + box_r[2])
        ry_mid = 0.5 * (box_r[1] + box_r[3])
        ax2.plot([qx_mid, rx_mid], [qy_mid, ry_mid], color="#d97706", linestyle="--", linewidth=1.8)
        ax2.set_xticks([])
        ax2.set_yticks([])
        ax2.set_title(
            f"2. 关键局部比对：待测样本（左）与代表株（右）\n{label_a}（局部余弦={best_patch_sim:.3f}）",
            fontsize=8.8,
            pad=6,
        )

        # 图3：二维流形正交截面投影
        ax3 = fig.add_subplot(gs[1, 0])
        p_c1 = c1 if c1 != c2 else cid_a
        p_c2 = c2 if c2 != p_c1 else cid_b
        e1 = centroids[p_c1].copy()
        v_orth = centroids[p_c2] - float(np.dot(centroids[p_c2], e1)) * e1
        e2 = v_orth / max(float(np.linalg.norm(v_orth)), 1e-8)

        def proj2d(mat):
            return mat @ e1, mat @ e2

        xa, ya = proj2d(features[data["class_indices"][p_c1]])
        xb, yb = proj2d(features[data["class_indices"][p_c2]])
        ax3.scatter(xa, ya, c="#2f855a", alpha=0.62, s=24, label=self._taxon_label(*tax_meta[unique_tids[p_c1]]))
        ax3.scatter(xb, yb, c="#2b6cb0", alpha=0.62, s=24, label=self._taxon_label(*tax_meta[unique_tids[p_c2]]))

        mid_p = centroids[p_c1] + centroids[p_c2]
        mid_p /= max(float(np.linalg.norm(mid_p)), 1e-8)
        ms_p = centroids @ mid_p
        ms_p[p_c1] = -9.0
        ms_p[p_c2] = -9.0
        c_int = int(np.argmax(ms_p))
        if float(ms_p[c_int]) > 0.42:
            xi, yi = proj2d(features[data["class_indices"][c_int]])
            ax3.scatter(
                xi, yi, c="#a0aec0", alpha=0.50, s=18, marker="^",
                label=f"弦间近邻：{self._taxon_label(*tax_meta[unique_tids[c_int]])}",
            )

        arc_pts = (1.0 - ts_grid[:, None]) * centroids[p_c1][None, :] + ts_grid[:, None] * centroids[p_c2][None, :]
        arc_pts /= np.clip(np.linalg.norm(arc_pts, axis=1, keepdims=True), 1e-8, None)
        ax_arc, ay_arc = proj2d(arc_pts)
        ax3.plot(ax_arc, ay_arc, color="#718096", linestyle="--", linewidth=1.2, label="双原型球面弦")

        zq_x, zq_y = float(np.dot(z, e1)), float(np.dot(z, e2))
        off_plane = math.sqrt(max(0.0, 1.0 - min(1.0, zq_x * zq_x + zq_y * zq_y)))
        ax3.scatter(
            [zq_x], [zq_y], c=marker_color, s=130, marker="*",
            edgecolors="black", linewidths=0.8, zorder=10,
            label=f"待测样本（截面外残差={off_plane:.2f}）",
        )
        ax3.set_xlabel(f"主轴e1（{tax_meta[unique_tids[p_c1]][1] or tax_meta[unique_tids[p_c1]][0].split()[-1]}）", fontsize=8.6)
        ax3.set_ylabel("正交轴e2", fontsize=8.6)
        ax3.tick_params(labelsize=8.0)
        ax3.set_title(
            f"3. 二维流形截面投影（双原型弦增益+{mix_gain:.3f}，图库密度分位{gallery_density_pct:.1f}%）",
            fontsize=9.1,
            pad=6,
        )
        ax3.legend(loc="best", fontsize=7.8, framealpha=0.88)
        ax3.grid(alpha=0.22)

        # 图4：6项单指标对照
        ax4 = fig.add_subplot(gs[1, 1])
        y_pos = np.arange(len(EXPLICIT_TRAIT_NAMES))
        a_p25, a_p75 = np.percentile(traits_a_z, [25, 75], axis=0)
        b_med = np.median(traits_b_z, axis=0)
        for idx_t in range(len(EXPLICIT_TRAIT_NAMES)):
            ax4.plot(
                [a_p25[idx_t], a_p75[idx_t]], [idx_t, idx_t],
                color="#68d391", linewidth=6, alpha=0.68, solid_capstyle="round",
                label="首选类群四分位区间" if idx_t == 0 else None,
            )
        ax4.scatter(b_med, y_pos, color="#3182ce", marker="D", s=34, zorder=4, label="对比类群中位数")
        ax4.scatter(q_traits_z, y_pos, color=marker_color, marker="*", s=115, edgecolors="black", linewidths=0.7, zorder=6, label="待测样本")
        ax4.axvline(0.0, color="#cbd5e0", linestyle=":", linewidth=1.0)
        ax4.set_yticks(y_pos)
        ax4.set_yticklabels(EXPLICIT_TRAIT_NAMES, fontsize=8.8)
        ax4.set_xlabel("图库标准化Z值(SD)", fontsize=8.6)
        ax4.tick_params(axis="x", labelsize=8.0)
        ax4.set_title(
            f"4. 单项形态指标对照（6项线性解释{explicit_explained_pct}%判别方差，\n其余{gestalt_residual_pct}%来自整体形态耦合）",
            fontsize=9.0,
            pad=6,
        )
        ax4.legend(loc="best", fontsize=7.8, framealpha=0.88)
        ax4.grid(axis="x", alpha=0.22)

        png_bytes = _fig_to_png_bytes(fig, dpi=145)

        top5_candidates = [
            {
                "tax_id": int(unique_tids[int(c)]),
                "label": self._taxon_label(*tax_meta[unique_tids[int(c)]]),
                "cosine": round(float(taxon_scores[int(c)]), 4),
                "base_cosine": round(float(taxon_base_cos[int(c)]), 4),
                "gestalt_cosine": round(float(taxon_gestalt_cos[int(c)]), 4),
                "micro_cosine": round(float(taxon_micro_cos[int(c)]), 4),
                "outer_cosine": round(float(taxon_outer_cos[int(c)]), 4),
                "veto_penalty": round(float(taxon_veto[int(c)]), 4),
            }
            for c in ranked_cids[:5]
        ]

        trait_breakdown = []
        for idx_t, t_name in enumerate(EXPLICIT_TRAIT_NAMES):
            trait_breakdown.append({
                "trait": t_name,
                "plant_z": round(float(q_traits_z[idx_t]), 2),
                "top1_iqr": [round(float(a_p25[idx_t]), 2), round(float(a_p75[idx_t]), 2)],
                "compare_median_z": round(float(b_med[idx_t]), 2),
            })

        return {
            "top1_tax_id": int(tid_a),
            "top1_label": label_a,
            "top1_cosine": round(float(taxon_scores[cid_a]), 4),
            "top1_base_cosine": round(float(taxon_base_cos[cid_a]), 4),
            "top1_gestalt_cosine": round(float(taxon_gestalt_cos[cid_a]), 4),
            "top1_micro_cosine": round(float(taxon_micro_cos[cid_a]), 4),
            "top1_outer_cosine": round(float(taxon_outer_cos[cid_a]), 4),
            "top1_veto_penalty": round(float(taxon_veto[cid_a]), 4),
            "component_conflict": bool(component_conflict),
            "component_conflict_note": component_conflict_note,
            "compare_tax_id": int(tid_b),
            "compare_label": label_b,
            "compare_cosine": round(float(taxon_scores[cid_b]), 4),
            "gallery_position": gallery_position,
            "gallery_density_percentile": gallery_density_pct,
            "intra_taxon_distance": round(intra_dist_a, 4),
            "taxon_p90_radius": round(radius_a_p90, 4),
            "best_chord_pair": [chord_label_1, chord_label_2],
            "best_chord_mix_ratio": round(t_mix, 3),
            "best_chord_gain": round(mix_gain, 4),
            "patch_match_cosine": round(best_patch_sim, 4),
            "explicit_traits_explained_pct": explicit_explained_pct,
            "holistic_gestalt_residual_pct": gestalt_residual_pct,
            "top5_candidates": top5_candidates,
            "trait_breakdown": trait_breakdown,
            "figure_png_b64": _png_bytes_to_b64(png_bytes),
            "figure_png_bytes": png_bytes,
        }


manifold_interpreter = ManifoldInterpreter()
