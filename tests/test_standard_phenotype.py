import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from standard_phenotype import (
    measure_display_metrics,
    score_display_suitability,
    silhouette_probability_image,
    standardized_specimen_image,
)
from typical_synthesizer import (
    measure_plant_purity,
    synthesize_mode_typical_appearance,
)


class StandardPhenotypeTests(unittest.TestCase):
    def _write_pair(self, root, name, box):
        original = Image.new("RGB", (120, 80), (105, 76, 48))
        ImageDraw.Draw(original).ellipse(box, fill=(55, 125, 70))
        alpha = Image.new("L", original.size, 0)
        ImageDraw.Draw(alpha).ellipse(box, fill=255)
        segmented = original.convert("RGBA")
        segmented.putalpha(alpha)
        original_path = root / f"{name}_orig.jpg"
        segmented_path = root / f"{name}_seg.png"
        original.save(original_path)
        segmented.save(segmented_path)
        return original_path, segmented_path

    def test_standardized_image_removes_unmasked_background(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original, segmented = self._write_pair(root, "one", (42, 16, 78, 64))

            result = standardized_specimen_image(original, segmented, size=160)
            values = np.asarray(result)

            self.assertEqual(result.size, (160, 160))
            self.assertTrue(np.all(values[0, 0] == np.asarray([242, 244, 241])))
            self.assertGreater(values[80, 80, 1], values[80, 80, 0])

    def test_display_score_prefers_complete_clear_candidate(self):
        common = {
            "quality_score": 0.9,
            "masked_brightness": 0.52,
            "foreground_ratio": 0.35,
            "suspicious": False,
        }
        rows = score_display_suitability([
            {**common, "center_offset": 0.03, "border_clearance_score": 1.0, "border_touch_sides": 0, "sharpness": 0.10},
            {**common, "center_offset": 0.30, "border_clearance_score": 0.25, "border_touch_sides": 3, "border_touch_bottom": True, "sharpness": 0.01},
        ])

        self.assertGreater(
            rows[0]["display_suitability_score"],
            rows[1]["display_suitability_score"],
        )
        self.assertTrue(rows[0]["display_candidate_eligible"])
        self.assertFalse(rows[1]["display_candidate_eligible"])
        self.assertIn(
            "底部触边，可能混入盆土或主体不完整",
            rows[1]["display_flags"],
        )

    def test_display_metrics_report_individual_edge_contacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original, segmented = self._write_pair(
                root, "bottom", (42, 20, 78, 84)
            )

            metrics = measure_display_metrics(original, segmented)

            self.assertTrue(metrics["border_touch_bottom"])
            self.assertFalse(metrics["border_touch_top"])
            self.assertEqual(metrics["border_touch_sides"], 1)

    def test_silhouette_probability_reports_shared_core(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, first = self._write_pair(root, "first", (30, 15, 76, 65))
            _, second = self._write_pair(root, "second", (44, 15, 90, 65))

            image, stats = silhouette_probability_image([first, second], size=120)

            self.assertEqual(image.size, (120, 120))
            self.assertEqual(stats["sample_count"], 2)
            self.assertGreater(stats["occupancy_50"], 0.05)
            self.assertGreaterEqual(stats["occupancy_50"], stats["occupancy_80"])

    def test_plant_purity_penalizes_pot_and_pumice_perimeter_leakage(self):
        yy, xx = np.ogrid[:160, :160]
        rosette = ((xx - 80) ** 2 + (yy - 80) ** 2) <= 46 ** 2
        pot_ring = (((xx - 80) ** 2 + (yy - 80) ** 2) <= 68 ** 2) & (~rosette)

        clean_rgb = np.full((160, 160, 3), 0.15, dtype=np.float32)
        clean_rgb[rosette] = np.array([0.24, 0.52, 0.26], dtype=np.float32)
        clean_alpha = rosette.astype(np.float32)

        leaked_rgb = clean_rgb.copy()
        leaked_rgb[pot_ring] = np.array([0.86, 0.84, 0.82], dtype=np.float32)
        leaked_alpha = (rosette | pot_ring).astype(np.float32)

        pur_clean = measure_plant_purity(clean_rgb, clean_alpha)
        pur_leaked = measure_plant_purity(leaked_rgb, leaked_alpha)
        self.assertGreater(pur_clean, 0.80)
        self.assertLess(pur_leaked, 0.45)

        scored = score_display_suitability([
            {
                "quality_score": 0.9,
                "masked_brightness": 0.50,
                "foreground_ratio": 0.40,
                "center_offset": 0.02,
                "border_clearance_score": 1.0,
                "border_touch_sides": 0,
                "sharpness": 0.08,
                "plant_purity": pur_leaked,
                "suspicious": False,
            }
        ])
        self.assertFalse(scored[0]["display_candidate_eligible"])
        self.assertIn("外缘疑似混入花盆或铺面颗粒", scored[0]["display_flags"])

    def test_phase_locked_synthesis_stays_sharper_than_naive_pixel_average(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for idx, phase_deg in enumerate((0.0, 14.0, 28.0, 41.0)):
                im = Image.new("RGB", (180, 180), (25, 25, 25))
                al = Image.new("L", (180, 180), 0)
                d_im = ImageDraw.Draw(im)
                d_al = ImageDraw.Draw(al)
                # Slightly varying aspect ratio + radial white striations
                rx = 58 + (idx % 2) * 5
                ry = 56 - (idx % 2) * 4
                d_im.ellipse((90 - rx, 90 - ry, 90 + rx, 90 + ry), fill=(52, 122, 62))
                d_al.ellipse((90 - rx, 90 - ry, 90 + rx, 90 + ry), fill=255)
                for k in range(12):
                    ang = np.deg2rad(k * 30.0 + phase_deg)
                    x1 = int(90 + (rx - 4) * np.cos(ang))
                    y1 = int(90 + (ry - 4) * np.sin(ang))
                    d_im.line([(90, 90), (x1, y1)], fill=(215, 232, 210), width=3)
                op = root / f"s_{idx}_orig.png"
                sp = root / f"s_{idx}_seg.png"
                im.save(op)
                rgba = im.convert("RGBA")
                rgba.putalpha(al)
                rgba.save(sp)
                rows.append({
                    "image_id": idx + 1,
                    "orig_path": str(op),
                    "seg_path": str(sp),
                    "similarity": 0.96 - 0.02 * idx,
                    "metrics": {
                        "display_suitability_score": 0.90,
                        "display_candidate_eligible": True,
                        "plant_purity": 0.95,
                    },
                })

            out = synthesize_mode_typical_appearance(rows, representative_local_index=0, size=192)
            self.assertEqual(out["synthesized_rgba"].size, (192, 192))
            self.assertEqual(out["synthesized_rgba"].mode, "RGBA")
            self.assertEqual(int(out["synthesized_rgba"].getchannel("A").getpixel((0, 0))), 0)

            syn_gray = np.asarray(out["synthesized_preview"].convert("L"), dtype=np.float32)
            naive_gray = np.asarray(out["naive_average_preview"].convert("L"), dtype=np.float32)
            syn_grad = float(np.hypot(np.gradient(syn_gray)[0], np.gradient(syn_gray)[1]).mean())
            naive_grad = float(np.hypot(np.gradient(naive_gray)[0], np.gradient(naive_gray)[1]).mean())
            self.assertGreater(syn_grad, naive_grad * 1.15)


if __name__ == "__main__":
    unittest.main()
