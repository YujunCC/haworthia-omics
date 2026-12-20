import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image, ImageDraw

import database
from unsupervised_phenotype import (
    ForegroundSSLNet,
    SSLPhenotypeDataset,
    build_ssl_index,
    create_ssl_report,
    foreground_ssl_loss,
    load_ssl_index,
    load_ssl_model,
    run_ssl_training,
)


class UnsupervisedPhenotypeTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.original_db_path = database.DB_PATH
        self.original_image_dir = database.IMG_DIR
        database.DB_PATH = str(self.root / "test.db")
        database.IMG_DIR = str(self.root / "images")
        database.init_db()
        self._create_taxon("Haworthia alpha", "one", (62, 132, 76), 0)
        self._create_taxon("Haworthia beta", "two", (104, 116, 62), 5)

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        database.IMG_DIR = self.original_image_dir
        self.temporary_directory.cleanup()

    def _create_taxon(self, species, variant, color, offset):
        tax_id, _ = database.insert_taxonomy(species, variant)
        for index in range(16):
            original = Image.new("RGB", (72, 64), (38, 30, 22))
            alpha = Image.new("L", original.size, 0)
            draw = ImageDraw.Draw(alpha)
            if index % 2:
                draw.ellipse((10 + offset, 7, 60, 58), fill=255)
            else:
                draw.polygon(
                    [(36, 3), (62, 56), (12 + offset, 57)],
                    fill=255,
                )
            foreground = Image.new("RGB", original.size, color)
            original.paste(foreground, mask=alpha)
            segmented = original.convert("RGBA")
            segmented.putalpha(alpha)
            orig_path = self.root / f"{tax_id}_{index}_orig.jpg"
            seg_path = self.root / f"{tax_id}_{index}_seg.png"
            original.save(orig_path)
            segmented.save(seg_path)
            database.insert_image_record(tax_id, str(orig_path), str(seg_path))

    def test_model_shapes_and_finite_loss(self):
        model = ForegroundSSLNet(projection_dim=32, patch_dim=16)
        images = torch.rand(4, 3, 64, 64)
        mask = torch.ones(4, 1, 64, 64)
        output_one = model.encode(images)
        output_two = model.encode(images * 0.9)
        loss, components = foreground_ssl_loss(output_one, output_two, mask)

        self.assertEqual(output_one[0].shape, (4, 512))
        self.assertEqual(output_one[2].shape, (4, 16, 4, 4))
        self.assertEqual(output_one[3].shape, (4, 1, 4, 4))
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in components.values()))
        self.assertIn("patch_variance_loss", components)
        self.assertIn("patch_covariance_loss", components)

    def test_training_index_and_report_round_trip(self):
        model_path = self.root / "ssl_model.pth"
        checkpoint_path = self.root / "ssl_checkpoint.pth"
        index_path = self.root / "ssl_index.pth"
        state = {"is_training": True}

        model, bundle, completed = run_ssl_training(
            device=torch.device("cpu"),
            state_bus=state,
            target_epochs=1,
            batch_size=32,
            learning_rate=3e-4,
            model_path=model_path,
            checkpoint_path=checkpoint_path,
            db_path=database.DB_PATH,
            resolution=64,
        )

        self.assertTrue(completed)
        self.assertEqual(bundle["sample_count"], 32)
        self.assertTrue(model_path.is_file())
        loaded_model, loaded_bundle = load_ssl_model(model_path)
        self.assertEqual(loaded_bundle["trained_epochs"], 1)
        index = build_ssl_index(
            loaded_model,
            torch.device("cpu"),
            index_path,
            db_path=database.DB_PATH,
            resolution=64,
            batch_size=16,
        )
        loaded_index = load_ssl_index(index_path)
        self.assertEqual(index["patch_grid"], [4, 4])
        self.assertEqual(len(loaded_index["records"]), 32)
        self.assertEqual(len(loaded_index["taxon_centroids"]), 2)

        tax_id = loaded_index["catalog"][0]["tax_id"]
        report = create_ssl_report(
            loaded_model,
            loaded_index,
            tax_id,
            torch.device("cpu"),
            max_parts=4,
            batch_size=8,
        )
        self.assertEqual(report["taxon"]["tax_id"], tax_id)
        self.assertTrue(report["recurring_parts"])
        self.assertTrue(report["observation_states"])
        self.assertTrue(report["consensus_overlay_png_base64"])

    def test_dataset_catalog_is_alphabetized(self):
        dataset = SSLPhenotypeDataset(db_path=database.DB_PATH, resolution=64)
        self.assertEqual(
            [row["species"] for row in dataset.catalog],
            ["Haworthia alpha", "Haworthia beta"],
        )


if __name__ == "__main__":
    unittest.main()
