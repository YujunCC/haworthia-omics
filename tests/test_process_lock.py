import tempfile
import unittest
from pathlib import Path

from process_lock import ProcessFileLock


class ProcessFileLockTests(unittest.TestCase):
    def test_second_lock_is_rejected_until_first_is_released(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "service.lock"
            first = ProcessFileLock(path)
            second = ProcessFileLock(path)

            self.assertTrue(first.acquire())
            self.assertFalse(second.acquire())
            first.release()
            self.assertTrue(second.acquire())
            second.release()


if __name__ == "__main__":
    unittest.main()
