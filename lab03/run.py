"""Запуск из lab03. По умолчанию — проверка сохранённых артефактов."""

import csv
import json
import os
import sys
from pathlib import Path
from statistics import median
from subprocess import run


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def launch(*args):
    run([sys.executable, "-m", *args], check=True)


def verify():
    with open("data/manifest.csv", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(set(r["sha256"] for r in rows)) == 160
    for col in ["group", "sha256", "id", "source"]:
        mapping = {}
        for r in rows:
            assert mapping.setdefault(r[col], r["split"]) == r["split"]
    test = {r["id"] for r in rows if r["split"] == "test"}
    assert len(test) == 30
    train = read("reports/training.json")
    assert train["selected"] == max(["E1", "E2"], key=lambda x: train[x]["val_map"])
    print("Train 106 | Validation 24 | Test 30 | Selected", train["selected"])
    for k, res in read("reports/test.json").items():
        pred = read(f"reports/{k}-boxes.json")
        assert set(pred) == test
        for boxes in pred.values():
            for x, y, a, b, s, c in boxes:
                assert x < a and y < b and 0 <= s <= 1 and c in range(3)
        with open(f"reports/{k}-latency.csv") as f:
            ts = [float(r[0]) for r in list(csv.reader(f))[1:]]
        assert len(ts) == 90 and abs(median(ts) - res["median_ms"][0]) < 0.001
        assert (
            abs(sum(v[3] for v in res["classes"].values()) / 3 - res["mean"][3]) < 1e-6
        )
        print(
            k,
            "P R mAP50 mAP50-95",
            *[round(x, 4) for x in res["mean"]],
            "median ms",
            round(median(ts), 2),
        )


if __name__ == "__main__":
    os.environ.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    if "--full" in sys.argv:
        launch("src.prepare")
        launch("unittest", "discover", "-s", "tests")
        launch("src.audit")
        launch("src.train")
        launch("src.evaluate")
        launch("src.gallery")
    verify()
