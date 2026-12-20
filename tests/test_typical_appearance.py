import unittest

import numpy as np

from typical_appearance import discover_typical_modes


def clustered_features(centers, samples_per_center, noise=0.025, seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    for center, count in zip(centers, samples_per_center):
        rows.extend(center + rng.normal(0.0, noise, (count, len(center))))
    return np.asarray(rows, dtype=np.float32)


class TypicalAppearanceTests(unittest.TestCase):
    def test_selects_one_mode_for_a_compact_group(self):
        features = clustered_features([[1.0, 0.0, 0.0]], [24], noise=0.02)

        result = discover_typical_modes(features)

        self.assertEqual(result["selected_k"], 1)
        self.assertEqual(result["modes"][0]["assigned_image_count"], 24)

    def test_selects_two_balanced_deep_modes(self):
        features = clustered_features(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [18, 16]
        )

        result = discover_typical_modes(features)

        self.assertEqual(result["selected_k"], 2)
        self.assertEqual(
            sorted(mode["assigned_image_count"] for mode in result["modes"]),
            [16, 18],
        )

    def test_selects_three_modes_only_when_the_third_adds_separation(self):
        features = clustered_features(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [15, 15, 15],
        )

        result = discover_typical_modes(features)

        self.assertEqual(result["selected_k"], 3)

    def test_rejects_a_singleton_outlier(self):
        main_group = clustered_features([[1.0, 0.0, 0.0]], [29], noise=0.015)
        features = np.vstack([main_group, [0.0, 1.0, 0.0]])

        result = discover_typical_modes(features)

        self.assertEqual(result["selected_k"], 1)
        candidate_two = next(
            row for row in result["candidate_scores"] if row["k"] == 2
        )
        self.assertEqual(candidate_two["reason"], "small_cluster")

    def test_quality_breaks_an_embedding_tie_for_the_representative(self):
        features = np.asarray([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
        quality = [0.2, 0.95, 0.5]

        result = discover_typical_modes(features, quality)

        self.assertEqual(result["modes"][0]["representative_index"], 1)

    def test_display_suitability_breaks_an_embedding_tie(self):
        features = np.repeat([[1.0, 0.0]], 8, axis=0).astype(np.float32)
        quality = np.ones(8, dtype=np.float32)
        display = np.asarray([0.1, 0.2, 0.3, 0.95, 0.4, 0.3, 0.2, 0.1])

        result = discover_typical_modes(features, quality, display)

        mode = result["modes"][0]
        self.assertEqual(mode["representative_index"], 3)
        self.assertNotIn(mode["representative_index"], mode["support_indices"])
        self.assertLessEqual(len(mode["evidence_indices"]), 3)

    def test_eligible_display_candidate_is_preferred_within_a_mode(self):
        features = np.asarray([
            [1.00, 0.00],
            [0.99, 0.01],
            [0.98, 0.02],
            [0.97, 0.03],
        ], dtype=np.float32)

        result = discover_typical_modes(
            features,
            quality_scores=[1.0] * 4,
            display_scores=[0.95, 0.90, 0.85, 0.60],
            display_eligible=[False, False, False, True],
        )

        mode = result["modes"][0]
        self.assertEqual(mode["representative_index"], 3)
        self.assertTrue(mode["representative_eligible"])
        self.assertEqual(mode["eligible_image_count"], 1)

    def test_mode_without_eligible_image_is_marked_as_fallback(self):
        features = np.asarray([[1.0, 0.0], [0.99, 0.01]], dtype=np.float32)

        result = discover_typical_modes(
            features,
            display_eligible=[False, False],
        )

        self.assertFalse(result["modes"][0]["representative_eligible"])
        self.assertEqual(result["modes"][0]["eligible_image_count"], 0)


if __name__ == "__main__":
    unittest.main()
