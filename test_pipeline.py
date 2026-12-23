import json
import unittest
from pathlib import Path

from prepare import TASKS, expand, normalize


class PreparationTests(unittest.TestCase):
    def test_conflicting_labels(self):
        rows = {"س ص": [("س", 2), ("س", 0), ("ص", 1), ("ص", 1)]}
        self.assertEqual(expand(rows, rows, "sentence"), [])
        self.assertEqual(expand(rows, rows, "aspect"), [["س ص", "ص", 1]])

    def test_implicit(self):
        rows = {"ممتاز": [("NULL", 2)]}
        self.assertEqual(expand(rows, rows, "aspect"), [])
        self.assertEqual(expand(rows, rows, "sentence"), [["ممتاز", "", 2]])

    def test_normalize(self):
        self.assertEqual(normalize(" جيد   جدا "), "جيد جدا")

    @unittest.skipUnless(Path("data/aspect-test.json").exists(), "run prepare.py first")
    def test_splits(self):
        seen = set()
        for split in ("train", "valid", "test"):
            current = set()
            for task in TASKS:
                rows = json.loads(Path(f"data/{task}-{split}.json").read_text())
                self.assertEqual({r[2] for r in rows}, {0, 1, 2})
                self.assertEqual(len(rows), len({(t, a) for t, a, _ in rows}))
                current.update(t for t, _, _ in rows)
            self.assertFalse(seen & current)
            seen.update(current)


if __name__ == "__main__":
    unittest.main()
