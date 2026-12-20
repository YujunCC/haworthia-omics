import math
import unittest
import numpy as np
import torch
from PIL import Image, ImageDraw

from database import select_adaptive_subprototypes
from dataset import DEFAULT_INPUT_SIZE, PKBatchSampler, PairedImageTransform, val_transforms
from models import (
    EMBEDDING_DIM,
    SEGMENT_WEIGHTS,
    LargeMarginMultiViewLoss,
    TemperamentOmicsNet,
    compute_attention_entropy_loss,
    compute_orthogonality_loss,
    compute_tv_loss,
    score_with_component_reranking,
)
from segmentation import SegmentationEngine


class MetricLossAndModelTests(unittest.TestCase):
    def _make_affinity(self):
        # Taxa 0 & 1 share species A; Taxon 2 is species B
        affinity = torch.tensor([
            [1.0, 0.5, 0.0],
            [0.5, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=torch.float32)
        id_to_idx = {10: 0, 11: 1, 20: 2}
        return affinity, id_to_idx

    def test_zero_alpha_still_pulls_same_variety_together(self):
        affinity, id_to_idx = self._make_affinity()
        criterion = LargeMarginMultiViewLoss(
            affinity, id_to_idx, temperature=0.1, alpha=0.0, margin=0.15
        )
        # 2 plants per taxon (tax 10 and tax 20), dual view -> 8 embeddings
        labels = torch.tensor([10, 10, 20, 20])
        base = torch.tensor([
            [1.0, 0.0, 0.0, 0.0],   # plant 1 of tax 10
            [0.95, 0.31, 0.0, 0.0], # plant 2 of tax 10 (close)
            [0.0, 0.0, 1.0, 0.0],   # plant 1 of tax 20
            [0.0, 0.0, 0.95, 0.31], # plant 2 of tax 20 (close)
        ], dtype=torch.float32)
        far = torch.tensor([
            [1.0, 0.0, 0.0, 0.0],   # plant 1 of tax 10
            [0.0, 1.0, 0.0, 0.0],   # plant 2 of tax 10 (orthogonal!)
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=torch.float32)

        loss_close = criterion(torch.cat([base, base], dim=0), labels)
        loss_far = criterion(torch.cat([far, far], dim=0), labels)
        self.assertTrue(torch.isfinite(loss_close))
        self.assertTrue(torch.isfinite(loss_far))
        self.assertLess(loss_close.item(), loss_far.item())

    def test_nonzero_alpha_does_not_force_sibling_varieties_to_collapse(self):
        affinity, id_to_idx = self._make_affinity()
        criterion = LargeMarginMultiViewLoss(
            affinity, id_to_idx, temperature=0.1, alpha=0.25, margin=0.15
        )
        # Taxon 10 & 11 are sibling varieties of same species; Taxon 20 is another species
        labels = torch.tensor([10, 10, 11, 11, 20, 20])
        # Distinct sibling varieties (orthogonal to each other) vs collapsed sibling varieties
        distinct = torch.tensor([
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ], dtype=torch.float32)
        collapsed = torch.tensor([
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ], dtype=torch.float32)
        loss_distinct = criterion(torch.cat([distinct, distinct], dim=0), labels)
        loss_collapsed = criterion(torch.cat([collapsed, collapsed], dim=0), labels)
        # Keeping sibling varieties distinct MUST have lower loss than collapsing them together!
        self.assertLess(loss_distinct.item(), loss_collapsed.item())

    def test_foreground_crop_enlarges_small_subject(self):
        # Create a 400x400 image with a small 80x80 foreground square in the center
        rgb = Image.new("RGB", (400, 400), (10, 10, 10))
        alpha = Image.new("L", (400, 400), 0)
        for y in range(160, 240):
            for x in range(160, 240):
                rgb.putpixel((x, y), (80, 160, 90))
                alpha.putpixel((x, y), 255)
        tensor, mask = val_transforms.apply_with_mask(rgb, alpha)
        self.assertEqual(tensor.shape, (3, DEFAULT_INPUT_SIZE, DEFAULT_INPUT_SIZE))
        self.assertEqual(mask.shape, (1, DEFAULT_INPUT_SIZE, DEFAULT_INPUT_SIZE))
        # After tight foreground crop, plant should cover > 60% of the resized canvas
        self.assertGreater(float((mask > 0.5).float().mean()), 0.60)

    def test_high_res_attention_grid_and_state_dict_compatibility(self):
        model = TemperamentOmicsNet(pretrained=False)
        model.eval()
        x = torch.randn(2, 3, DEFAULT_INPUT_SIZE, DEFAULT_INPUT_SIZE)
        mask = torch.ones(2, 1, DEFAULT_INPUT_SIZE, DEFAULT_INPUT_SIZE)
        z, segments, attn_softmax, masks = model(
            x, fg_mask=mask, return_attention=True, return_segments=True
        )
        self.assertEqual(z.shape, (2, EMBEDDING_DIM))
        self.assertEqual(segments["gestalt"].shape, (2, 64))
        self.assertEqual(segments["micro"].shape, (2, 64))
        self.assertEqual(segments["outer"].shape, (2, 64))
        expected_grid = DEFAULT_INPUT_SIZE // 14
        self.assertEqual(masks.shape, (2, 4, expected_grid, expected_grid))
        self.assertTrue(torch.isfinite(compute_tv_loss(masks)))
        self.assertTrue(torch.isfinite(compute_orthogonality_loss(attn_softmax)))
        self.assertTrue(torch.isfinite(compute_attention_entropy_loss(masks, mask)))

    def test_polymorphic_loss_relaxes_cross_morphotype_collapse_without_false_repulsion(self):
        affinity, id_to_idx = self._make_affinity()
        # Taxon 10 has 2 plants of morphotype A and 2 plants of orthogonal morphotype B; Taxon 20 has 2 plants
        labels = torch.tensor([10, 10, 10, 10, 20, 20])
        v1 = torch.tensor([
            [1.0, 0.0, 0.0, 0.0],    # morphotype A1
            [0.98, 0.20, 0.0, 0.0],  # morphotype A2
            [0.0, 1.0, 0.0, 0.0],    # morphotype B1
            [0.20, 0.98, 0.0, 0.0],  # morphotype B2
            [0.0, 0.0, 1.0, 0.0],    # negative taxon 20
            [0.0, 0.0, 0.98, 0.20],
        ], dtype=torch.float32)

        feats_poly = torch.cat([v1, v1], dim=0).clone().requires_grad_(True)
        loss_poly = LargeMarginMultiViewLoss(
            affinity, id_to_idx, temperature=0.1, alpha=0.0, margin=0.15, polymorphic_tau=0.15
        )(feats_poly, labels)
        loss_poly.backward()

        feats_uniform = torch.cat([v1, v1], dim=0).clone().requires_grad_(True)
        loss_uniform = LargeMarginMultiViewLoss(
            affinity, id_to_idx, temperature=0.1, alpha=0.0, margin=0.15, polymorphic_tau=0.0
        )(feats_uniform, labels)
        loss_uniform.backward()

        # Direction pulling A1 ([1,0,0,0]) toward distant morphotype B1 ([0,1,0,0]) is +y (dim 1).
        # Under minimization (step = -lr * grad), grad[0, 1] <= 0 means attraction (never false repulsion > 0),
        # and polymorphic relaxation must cut that forced cross-morphotype pull dramatically vs uniform loss.
        pull_toward_b_poly = -float(feats_poly.grad[0, 1].item())
        pull_toward_b_uniform = -float(feats_uniform.grad[0, 1].item())
        self.assertGreaterEqual(pull_toward_b_poly, -1e-6)
        self.assertLess(pull_toward_b_poly, 0.25 * pull_toward_b_uniform)

    def test_adaptive_subprototypes_scales_from_one_to_many_and_filters_singleton_outlier(self):
        rng = np.random.default_rng(42)

        def make_cluster(axis, n_pts, noise=0.03):
            base = np.zeros((n_pts, 16), dtype=np.float32)
            base[:, axis] = 1.0
            base += rng.normal(0.0, noise, size=base.shape).astype(np.float32)
            base /= np.linalg.norm(base, axis=1, keepdims=True)
            return base

        # 3 compact monomorphic taxa (one contains a single corrupt orthogonal outlier)
        c1 = make_cluster(0, 20, noise=0.025)
        c2 = make_cluster(1, 20, noise=0.025)
        c3 = np.vstack([make_cluster(2, 19, noise=0.025), make_cluster(15, 1, noise=0.001)])
        # 1 dimorphic taxon (2 modes)
        dimorphic = np.vstack([make_cluster(3, 12, noise=0.025), make_cluster(4, 12, noise=0.025)])
        # 1 richly polymorphic taxon (5 modes + 1 isolated outlier -> should find 5 modes, not stop at 1 or 3)
        poly5 = np.vstack([
            make_cluster(5, 8, noise=0.025),
            make_cluster(6, 8, noise=0.025),
            make_cluster(7, 8, noise=0.025),
            make_cluster(8, 8, noise=0.025),
            make_cluster(9, 8, noise=0.025),
            make_cluster(14, 1, noise=0.001),
        ])

        res = select_adaptive_subprototypes(
            {1: c1, 2: c2, 3: c3, 4: dimorphic, 5: poly5},
            max_prototypes=10,
            min_cluster_size=2,
        )
        self.assertEqual(len(res[1][1]), 1)
        self.assertEqual(len(res[2][1]), 1)
        self.assertEqual(len(res[3][1]), 1)
        self.assertEqual(len(res[4][1]), 2)
        self.assertEqual(len(res[5][1]), 5)
        self.assertEqual(sum(res[5][1]), len(poly5))

    def test_mixed_neighborhood_pk_sampler_boosts_neighbor_cooccurrence(self):
        class _DummyDataset:
            def __init__(self):
                self.samples = [("o", "s", cid, 1.0) for cid in range(1, 25) for _ in range(4)]

        ds = _DummyDataset()
        sampler = PKBatchSampler(ds, p_classes=8, k_instances=2, neighbor_fraction=0.35)
        sampler.set_neighbor_map({1: [2], 2: [1]})
        co_hits = 0
        total_with_1 = 0
        for _ in range(40):
            for batch in sampler:
                batch_labels = {ds.samples[i][2] for i in batch}
                self.assertEqual(len(batch), 16)
                if 1 in batch_labels:
                    total_with_1 += 1
                    if 2 in batch_labels:
                        co_hits += 1
        self.assertGreater(total_with_1, 0)
        self.assertGreater(co_hits / total_with_1, 0.45)

    def test_component_reranking_penalizes_gestalt_impostor_with_poor_micro_match(self):
        wg, wm, wo = (math.sqrt(w) for w in SEGMENT_WEIGHTS)

        def pack(vg, vm, vo):
            return np.concatenate([wg * vg, wm * vm, wo * vo]).astype(np.float32)

        e0 = np.zeros(64, dtype=np.float32)
        e0[0] = 1.0
        e1 = np.zeros(64, dtype=np.float32)
        e1[1] = 1.0

        query = pack(e0, e0, e0)
        # Impostor has near-identical global ball shape (cos=0.995) but mismatched margin micro-texture (cos=0.60)
        imp_g = (0.995 * e0 + math.sqrt(1.0 - 0.995 ** 2) * e1)
        imp_m = (0.60 * e0 + 0.80 * e1)
        imp_o = (0.86 * e0 + math.sqrt(1.0 - 0.86 ** 2) * e1)
        impostor = pack(imp_g, imp_m, imp_o)

        # True taxon has slightly different rosette openness (cos=0.82) but crisp matching margin/venation (cos=0.95)
        true_g = (0.82 * e0 + math.sqrt(1.0 - 0.82 ** 2) * e1)
        true_m = (0.95 * e0 + math.sqrt(1.0 - 0.95 ** 2) * e1)
        true_o = (0.88 * e0 + math.sqrt(1.0 - 0.88 ** 2) * e1)
        true_proto = pack(true_g, true_m, true_o)

        res = score_with_component_reranking(query, np.vstack([impostor, true_proto]))
        self.assertGreater(float(res["veto_penalties"][0]), float(res["veto_penalties"][1]))
        self.assertGreater(float(res["final_scores"][1]), float(res["final_scores"][0]))

    def test_segmentation_strips_neighbor_pot_and_plastic_tag_while_keeping_thin_hairs(self):
        rgb = Image.new("RGB", (240, 240), (35, 30, 28))
        alpha = np.zeros((240, 240), dtype=np.float32)
        draw = ImageDraw.Draw(rgb)

        # Central green rosette (x: 70..170, y: 80..180)
        draw.ellipse([70, 80, 170, 180], fill=(72, 138, 68))
        yy, xx = np.ogrid[:240, :240]
        rosette = ((xx - 120) ** 2 + (yy - 130) ** 2) <= 50 ** 2
        alpha[rosette] = 1.0

        # Thin 1px white central hairs on the rosette (must NOT be removed by tag suppressor)
        for hx in range(95, 145, 8):
            draw.line([(hx, 105), (hx + 4, 150)], fill=(242, 242, 240), width=1)

        # Disconnected neighbor plant in top-left corner (x: 6..42, y: 6..42)
        draw.ellipse([6, 6, 42, 42], fill=(65, 128, 60))
        neighbor = ((xx - 24) ** 2 + (yy - 24) ** 2) <= 18 ** 2
        alpha[neighbor] = 0.95

        # Protruding pink-white plastic plant tag sticking out from top-right of rosette (x: 138..172, y: 24..92)
        draw.rectangle([138, 24, 172, 92], fill=(236, 224, 238))
        alpha[24:93, 138:173] = 0.98

        # Upper half of central rosette has pink LED grow-light window glare (must NOT be bitten into!)
        upper_window = rosette & (yy < 125)
        rgb_np = np.asarray(rgb).copy()
        rgb_np[upper_window] = np.array([232, 212, 228], dtype=np.uint8)
        rgb = Image.fromarray(rgb_np, mode="RGB")

        kept = SegmentationEngine._keep_relevant_components(alpha)
        cleaned = SegmentationEngine._suppress_plastic_tags(rgb, kept)

        # Corner neighbor pot stripped
        self.assertEqual(float(cleaned[neighbor].max()), 0.0)
        # Protruding plastic tag head stripped
        self.assertLess(float((cleaned[26:72, 140:170] > 0.1).mean()), 0.10)
        # Central rosette (including pink-LED upper translucent windows and thin white hairs) intact
        self.assertGreater(float((cleaned[rosette] > 0.8).mean()), 0.96)

    def test_backbone_macro_vector_and_geodesic_dendrogram_distance(self):
        from main import _compute_geodesic_distance_matrix, _format_dendrogram_taxon_labels

        net = TemperamentOmicsNet(pretrained=False)
        net.eval()
        x = torch.randn(2, 3, DEFAULT_INPUT_SIZE, DEFAULT_INPUT_SIZE)
        mask = torch.ones(2, 1, DEFAULT_INPUT_SIZE, DEFAULT_INPUT_SIZE)
        with torch.no_grad():
            macro = net.extract_backbone_macro_vector(x, fg_mask=mask)
        self.assertEqual(macro.ndim, 2)
        self.assertEqual(macro.shape[0], 2)
        self.assertGreater(macro.shape[1], EMBEDDING_DIM)
        norms = torch.linalg.norm(macro, dim=1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-4))

        # Curved trajectory on S^2: (1,0,0) -> (1,1,0)/sqrt2 -> (0,1,1)/sqrt2 -> (0,0,1)
        # Direct spherical angle between endpoints is 90 deg (0.5*pi), while manifold k-NN chain detours via +Y
        s2 = math.sqrt(0.5)
        chain_feats = np.array([
            [1.0, 0.0, 0.0],
            [s2, s2, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, s2, s2],
            [0.0, 0.0, 1.0],
        ], dtype=np.float32)
        geo = _compute_geodesic_distance_matrix(chain_feats, k_neighbors=2)
        self.assertEqual(geo.shape, (5, 5))
        self.assertTrue(np.all(np.isfinite(geo)))
        self.assertTrue(np.allclose(geo, geo.T, atol=1e-8))
        direct_arc = math.acos(float(np.clip(np.dot(chain_feats[0], chain_feats[-1]), -1.0, 1.0))) / math.pi
        self.assertAlmostEqual(direct_arc, 0.5, places=5)
        self.assertAlmostEqual(float(geo[0, -1]), 0.75, places=4)
        self.assertGreater(float(geo[0, -1]), direct_arc)

        labels = _format_dendrogram_taxon_labels([
            (1, "Haworthia lockwoodii", "lockwoodii", b""),
            (2, "Haworthia cooperi", "cooperi", b""),
            (3, "Haworthia cooperi", "pilifera", b""),
        ])
        self.assertEqual(labels, ["H. lockwoodii", "H. cooperi var. cooperi", "H. cooperi var. pilifera"])

    def test_open_rgb_with_exif_restores_rotated_camera_jpeg(self):
        import io
        from main import _open_rgb_with_exif

        # Upright asymmetric image (80 wide x 40 tall): green top half, dark bottom half
        upright = Image.new("RGB", (80, 40), (30, 30, 30))
        for y in range(20):
            for x in range(80):
                upright.putpixel((x, y), (60, 180, 80))

        # Simulate phone camera storing raw sensor buffer rotated 90 deg CCW (40x80) with EXIF Orientation=6 (rotate 90 CW)
        raw_sensor = upright.transpose(Image.Transpose.ROTATE_90)
        exif = raw_sensor.getexif()
        exif[274] = 6  # Orientation: Rotate 90 CW to restore upright
        buf = io.BytesIO()
        raw_sensor.save(buf, format="JPEG", quality=100, exif=exif.tobytes())

        restored = _open_rgb_with_exif(buf.getvalue())
        self.assertEqual(restored.size, (80, 40))
        arr = np.asarray(restored, dtype=np.float32)
        # Top half must be green-dominant, bottom half dark neutral
        self.assertGreater(float(arr[:16, :, 1].mean()), 150.0)
        self.assertLess(float(arr[24:, :, 1].mean()), 55.0)


if __name__ == "__main__":
    unittest.main()
