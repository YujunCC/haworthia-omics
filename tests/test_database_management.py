import tempfile
import unittest
from pathlib import Path

import database


class DatabaseManagementTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        root = Path(self.temporary_directory.name)
        self.original_db_path = database.DB_PATH
        self.original_image_dir = database.IMG_DIR
        database.DB_PATH = str(root / "test.db")
        database.IMG_DIR = str(root / "images")
        database.init_db()

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        database.IMG_DIR = self.original_image_dir
        self.temporary_directory.cleanup()

    def test_catalog_is_alphabetized_and_counted_in_one_result(self):
        zeta_id, _ = database.insert_taxonomy("Haworthia zeta", "alpha")
        alpha_b_id, _ = database.insert_taxonomy("haworthia Alpha", "Beta")
        alpha_a_id, _ = database.insert_taxonomy("Haworthia alpha", "alpha")
        database.insert_image_record(alpha_a_id, "one.jpg", "one.png")
        database.insert_image_record(alpha_a_id, "two.jpg", "two.png")

        records = database.get_taxonomy_records_with_counts()

        self.assertEqual(
            [(row[0], row[3]) for row in records],
            [(alpha_a_id, 2), (alpha_b_id, 0), (zeta_id, 0)],
        )

    def test_image_page_is_bounded_and_reports_totals(self):
        tax_id, _ = database.insert_taxonomy("Haworthia alpha", "alpha")
        for index in range(18):
            database.insert_image_record(
                tax_id, f"original-{index}.jpg", f"segment-{index}.png"
            )

        records, total, page, total_pages = database.get_image_records_page(
            tax_id, page=3, page_size=8
        )

        self.assertEqual(len(records), 2)
        self.assertEqual((total, page, total_pages), (18, 3, 3))

    def test_adjacent_import_operations_are_merged(self):
        tax_id, _ = database.insert_taxonomy("Haworthia alpha", "alpha")
        database.log_operation(
            "import_images", tax_id=tax_id, item_count=1, merge_window_seconds=300
        )
        database.log_operation(
            "import_images", tax_id=tax_id, item_count=2, merge_window_seconds=300
        )

        operations = database.get_recent_operations()

        self.assertEqual(len(operations), 1)
        self.assertEqual(operations[0][7], 3)


if __name__ == "__main__":
    unittest.main()
