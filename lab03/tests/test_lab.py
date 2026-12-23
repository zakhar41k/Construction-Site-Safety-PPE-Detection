import unittest
from pathlib import Path

import yaml

from src.audit import view
from src.evaluate import iou, match
from src.prepare import ROOT, digest, img, labels, records
from src.train import YOLO, dataset, detect


class Checks(unittest.TestCase):
    def test_paths(self):
        d = yaml.safe_load(Path(dataset()).read_text())
        self.assertEqual(len(records()), 160)
        for part in ("train", "val", "test"):
            expected = {img(r).resolve() for r in records() if r["split"] == part}
            self.assertTrue(expected)
            self.assertEqual(expected, set((Path(d["path"]) / d[part]).glob("*.jpg")))
            self.assertEqual(
                {p.stem for p in (ROOT / "labels" / part).glob("*.txt")},
                {p.stem for p in expected},
            )

    def test_labels(self):
        for r in records():
            for c, x, y, w, h in labels(r):
                self.assertIn(c, [0, 1, 2])
                self.assertTrue(0 < w <= 1 and 0 < h <= 1)
                self.assertTrue(0 <= x <= 1 and 0 <= y <= 1)
                self.assertTrue(
                    min(x - w / 2, y - h / 2) >= -1e-5
                    and max(x + w / 2, y + h / 2) <= 1.00001
                )

    def test_groups(self):
        rows = records()
        for r in rows:
            self.assertEqual(digest(img(r)), r["sha256"])
        for k in ["id", "source", "sha256", "group"]:
            seen = {}
            for r in rows:
                self.assertEqual(seen.setdefault(r[k], r["split"]), r["split"])
        for r in rows:
            for s in rows:
                if r["split"] != s["split"]:
                    self.assertGreater(
                        (int(r["phash"], 16) ^ int(s["phash"], 16)).bit_count(), 8
                    )

    def test_image(self):
        self.assertEqual(view(records()[0], 256).shape, (256, 256, 3))

    def test_duplicate(self):
        b = [0, 0, 10, 10, 0.9, 0]
        self.assertEqual(iou(b, b), 1)
        self.assertEqual(list(map(len, match([b], [b, b]))), [1, 1, 0])
        self.assertEqual(list(map(len, match([b], [b[:-1] + [1]]))), [0, 1, 1])

    def test_prediction(self):
        p = detect(YOLO("yolov8n.pt"), str(img(records()[0])), 640, 0.25)
        self.assertIsInstance(p, list)
        self.assertTrue(p)
        for x, y, a, b, s, c in p:
            self.assertTrue(x < a and y < b and 0 <= s <= 1 and c in range(80))
