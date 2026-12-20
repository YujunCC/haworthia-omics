import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw
import torch

from manifold_interpreter import (
    EXPLICIT_TRAIT_NAMES,
    ManifoldInterpreter,
    compute_explicit_morphometrics,
)
from models import TemperamentOmicsNet


class ManifoldInterpreterTests(unittest.TestCase):
    def _create_synthetic_plant(self, path_orig, path_seg, color, spiky=False):
        rgb = Image.new("RGB", (160, 160), (20, 20, 20))
        alpha = Image.new("L", (160, 160), 0)
        d_rgb = ImageDraw.Draw(rgb)
        d_a = ImageDraw.Draw(alpha)
        if spiky:
            pts = [(80, 18), (96, 62), (142, 80), (96, 98), (80, 142), (64, 98), (18, 80), (64, 62)]
            d_rgb.polygon(pts, fill=color)
            d_a.polygon(pts, fill=255)
        else:
            d_rgb.ellipse([32, 32, 128, 128], fill=color)
            d_a.ellipse([32, 32, 128, 128], fill=255)
        rgb.save(path_orig)
        rgba = rgb.copy().convert("RGBA")
        rgba.putalpha(alpha)
        rgba.save(path_seg)
        return rgba

    def test_explicit_morphometrics_distinguishes_star_from_disc(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            star_rgba = self._create_synthetic_plant(p / "s_o.png", p / "s_s.png", (70, 150, 80), spiky=True)
            disc_rgba = self._create_synthetic_plant(p / "d_o.png", p / "d_s.png", (140, 80, 70), spiky=False)
            t_star = compute_explicit_morphometrics(star_rgba.convert("RGB"), star_rgba.getchannel("A"))
            t_disc = compute_explicit_morphometrics(disc_rgba.convert("RGB"), disc_rgba.getchannel("A"))
            self.assertEqual(len(t_star), 6)
            # Disc has higher solidity than 4-point star; green star has higher green-bronze index than reddish disc
            self.assertGreater(float(t_disc[3]), float(t_star[3]))
            self.assertGreater(float(t_star[5]), float(t_disc[5]))

    def test_single_plant_and_geodesic_explanations_run_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            db_path = p / "mini.db"
            conn = sqlite3.connect(db_path)
            conn.execute("CREATE TABLE taxonomy (id INTEGER PRIMARY KEY, species TEXT, variant TEXT)")
            conn.execute("CREATE TABLE images (id INTEGER PRIMARY KEY, tax_id INTEGER, orig_path TEXT, seg_path TEXT)")
            conn.executemany(
                "INSERT INTO taxonomy (id, species, variant) VALUES (?, ?, ?)",
                [
                    (1, "Haworthia nortieri", "nortieri"),
                    (2, "Haworthia nortieri", "pehlemanniae"),
                    (3, "Haworthia arachnoidea", "scabrispina"),
                ],
            )
            sample_rgba = None
            iid = 1
            for tid, col, spk in [(1, (60, 140, 75), False), (2, (130, 130, 125), True), (3, (150, 140, 130), True)]:
                for k in range(3):
                    orig = p / f"o_{iid}.png"
                    seg = p / f"s_{iid}.png"
                    rgba = self._create_synthetic_plant(orig, seg, (col[0] + k * 4, col[1], col[2]), spiky=spk)
                    if sample_rgba is None:
                        sample_rgba = rgba
                    conn.execute(
                        "INSERT INTO images (id, tax_id, orig_path, seg_path) VALUES (?, ?, ?, ?)",
                        (iid, tid, str(orig), str(seg)),
                    )
                    iid += 1
            conn.commit()
            conn.close()

            model = TemperamentOmicsNet(pretrained=False)
            model.eval()
            interp = ManifoldInterpreter(db_path=str(db_path), runtime_dir=str(p / "rt"))
            summary = interp.summarize_species_nonconvexity(model, torch.device("cpu"))
            self.assertEqual(summary["total_multi_variety_species"], 1)

            geo = interp.explain_geodesic_vs_chord(model, torch.device("cpu"), 1, 2)
            self.assertTrue(len(geo["figure_png_bytes"]) > 1000)

            single = interp.explain_single_plant(model, torch.device("cpu"), sample_rgba)
            self.assertEqual(EXPLICIT_TRAIT_NAMES[-1], "肌色")
            self.assertNotIn("manifold_state", single)
            self.assertNotIn("manifold_description", single)
            self.assertIn("top1_gestalt_cosine", single)
            self.assertIn("top1_micro_cosine", single)
            self.assertIn("top1_outer_cosine", single)
            self.assertIn("component_conflict", single)
            self.assertIn(
                single["gallery_position"],
                {
                    "图库单原型包络内",
                    "双原型插值弦区间",
                    "图库原型包络外侧",
                },
            )
            self.assertIn("gallery_density_percentile", single)
            self.assertTrue(len(single["figure_png_bytes"]) > 1000)


if __name__ == "__main__":
    unittest.main()
