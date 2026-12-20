import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image, ImageDraw

import database
from appearance import (
    AppearanceDataset,
    MultimodalAppearanceVAE,
    appearance_loss,
    generate_appearances,
    generate_species_appearances,
    load_appearance_model,
    run_appearance_training,
)


class AppearanceTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.original_db_path = database.DB_PATH
        self.original_image_dir = database.IMG_DIR
        database.DB_PATH = str(self.root / "test.db")
        database.IMG_DIR = str(self.root / "images")
        database.init_db()
        self._create_taxon("Haworthia alpha", "one", (58, 126, 72), offset=0)
        self._create_taxon("Haworthia beta", "two", (92, 112, 58), offset=5)

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        database.IMG_DIR = self.original_image_dir
        self.temporary_directory.cleanup()

    def _create_taxon(self, species, variant, color, offset):
        tax_id, _ = database.insert_taxonomy(species, variant)
        for index in range(4):
            original = Image.new("RGB", (72, 64), (35, 28, 22))
            alpha = Image.new("L", original.size, 0)
            draw = ImageDraw.Draw(alpha)
            draw.ellipse(
                (12 + offset, 8 + index, 58 + offset, 58),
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

    def _mode_manifest(self):
        modes = []
        image_modes = {}
        mode_index = 0
        for tax_id, _, _ in database.get_taxonomy_records():
            records = database.get_image_records_by_tax(tax_id)
            for local_mode, members in enumerate((records[:2], records[2:]), 1):
                center = [0.0] * 4
                center[(mode_index + 1) % 4] = 1.0
                modes.append({
                    "mode_index": mode_index,
                    "tax_id": tax_id,
                    "mode": local_mode,
                    "sample_count": len(members),
                    "support_fraction": len(members) / len(records),
                    "phenotype_center": center,
                })
                for image_id, *_ in members:
                    image_modes[str(image_id)] = mode_index
                mode_index += 1
        return {
            "phenotype_dim": 4,
            "modes": modes,
            "image_modes": image_modes,
        }

    def test_one_epoch_round_trip_and_generation(self):
        model_path = self.root / "appearance_model.pth"
        checkpoint_path = self.root / "appearance_checkpoint.pth"
        state = {"is_training": True}
        progress_updates = []

        model, bundle, completed = run_appearance_training(
            device=torch.device("cpu"),
            state_bus=state,
            target_epochs=1,
            batch_size=4,
            learning_rate=2e-4,
            beta=0.004,
            resolution=64,
            latent_dim=16,
            resume=False,
            model_path=model_path,
            checkpoint_path=checkpoint_path,
            db_path=database.DB_PATH,
            quality_aware=False,
            mode_manifest=self._mode_manifest(),
            progress_callback=lambda: progress_updates.append(
                state.get("current_epoch", 0)
            ),
        )

        self.assertTrue(completed)
        self.assertTrue(model_path.is_file())
        self.assertIn(1, progress_updates)
        self.assertEqual(len(bundle["catalog"]), 2)
        loaded_model, loaded_bundle = load_appearance_model(
            model_path, torch.device("cpu")
        )
        tax_id = loaded_bundle["catalog"][0]["tax_id"]
        _, modes = generate_appearances(
            loaded_model,
            loaded_bundle,
            tax_id,
            torch.device("cpu"),
            variation_count=1,
        )
        self.assertEqual(len(modes), 2)
        self.assertEqual(len(modes[0]["images"]), 2)
        self.assertEqual(modes[0]["images"][0].mode, "RGBA")
        self.assertEqual(modes[0]["images"][0].size, (384, 384))
        species_row, variants = generate_species_appearances(
            loaded_model,
            loaded_bundle,
            "Haworthia alpha",
            torch.device("cpu"),
            variation_count=1,
        )
        self.assertEqual(species_row["variant_count"], 1)
        self.assertEqual(len(variants), 1)
        self.assertEqual(len(variants[0]["modes"]), 2)
        self.assertEqual(bundle["format_version"], 2)
        self.assertEqual(len(bundle["mode_catalog"]), 4)

    def test_dataset_catalog_is_alphabetized(self):
        dataset = AppearanceDataset(
            db_path=database.DB_PATH,
            resolution=64,
            augment=False,
            quality_aware=False,
        )
        self.assertEqual(
            [row["species"] for row in dataset.catalog],
            ["Haworthia alpha", "Haworthia beta"],
        )
        self.assertEqual(len(dataset), 8)
        sample = dataset[0]
        self.assertEqual(len(sample), 6)
        self.assertEqual(sample[-1].shape, (128,))

    def test_contour_first_decoder_uses_mode_condition(self):
        model = MultimodalAppearanceVAE(
            num_classes=2,
            phenotype_dim=4,
            resolution=64,
            latent_dim=16,
        )
        latent = torch.zeros((2, 16))
        classes = torch.tensor([0, 1])
        phenotype = torch.tensor([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ])

        color, alpha = model.decode(latent, classes, phenotype)

        self.assertEqual(color.shape, (2, 3, 64, 64))
        self.assertEqual(alpha.shape, (2, 1, 64, 64))
        self.assertTrue(torch.isfinite(color).all())
        self.assertTrue(torch.isfinite(alpha).all())

    def test_alpha_loss_is_finite_for_saturated_float16_predictions(self):
        color = torch.zeros((2, 3, 8, 8), dtype=torch.float16)
        alpha = torch.stack([
            torch.ones((1, 8, 8), dtype=torch.float16),
            torch.zeros((1, 8, 8), dtype=torch.float16),
        ])
        target = torch.zeros((2, 4, 8, 8), dtype=torch.float16)
        target[1, 3] = 1
        mu = torch.zeros((2, 4), dtype=torch.float16)
        logvar = torch.zeros_like(mu)
        quality = torch.ones(2)

        loss, components = appearance_loss(
            color, alpha, target, mu, logvar, quality, beta=0.004
        )

        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(torch.tensor(components["alpha_loss"])))


if __name__ == "__main__":
    unittest.main()
