import csv
import hashlib
import random
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("runs/set")
URL = "https://github.com/ultralytics/assets/releases/download/"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(name, link, sha):
    p = Path(name)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        urllib.request.urlretrieve(URL + link, p)
    if digest(p) != sha:
        raise ValueError("Неверная версия " + name)
    return p


def records():
    with Path("data/manifest.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def labels(row):
    return [
        list(map(float, x.split()))
        for x in (ROOT / "labels" / row["split"] / (row["id"] + ".txt"))
        .read_text()
        .splitlines()
    ]


def img(row):
    return ROOT / "images" / row["split"] / (row["id"] + ".jpg")


GROUPS = {
    "forklift": (
        "test",
        [
            15,
            22,
            30,
            34,
            40,
            49,
            60,
            70,
            83,
            86,
            88,
            98,
            103,
            104,
            113,
            114,
            121,
            124,
            126,
            128,
            131,
            137,
            141,
            145,
            151,
            153,
            156,
        ],
    ),
    "wind": ("test", [31, 135, 138]),
    "pipe": ("val", [6, 19, 64, 69, 117]),
    "wood": ("val", [27, 39, 51, 53, 59, 76, 84, 92, 94, 118, 123, 132, 159]),
    "wet": ("val", [36, 41, 66, 73, 79, 152]),
    "warehouse": ("train", [1, 18, 35, 52, 67, 71, 99, 111, 130, 133]),
    "metal": ("train", [11, 12, 46, 54, 56, 62, 63, 80, 89, 96, 125, 157]),
    "road": ("train", [13, 55, 93, 150]),
    "cone": ("train", [29, 32, 72, 74, 85]),
    "building": ("train", [23, 25, 45, 82, 107, 108, 134]),
    "glass": ("train", [44, 119]),
}


def prepare():
    get(
        "yolov8n.pt",
        "v8.3.0/yolov8n.pt",
        "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
    )
    z = zipfile.ZipFile(
        get(
            "runs/ppe.zip",
            "v0.0.0/construction-ppe.zip",
            "e5817aa9c73f33e525d76ca6bc6af4e4eac9dcea9bcfef1cfd1a71c09fbc1232",
        )
    )
    rng = random.Random(42)
    files = []
    for part, n in [("train", 136), ("val", 24)]:
        files += rng.sample(
            sorted(
                f
                for f in z.namelist()
                if "/images/" + part + "/" in f and f.endswith(".jpg")
            ),
            n,
        )
    data = []
    for i, f in enumerate(files):
        group, split = next(
            ((g, s) for g, (s, ids) in GROUPS.items() if i in ids),
            (Path(f).stem, "train"),
        )
        key = f"{i:03}"
        b = z.read(f)
        im = cv2.imdecode(np.frombuffer(b, dtype=np.uint8), 1)
        h, w = im.shape[:2]
        ph = cv2.dct(
            cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (32, 32)).astype("float32")
        )[:8, :8]
        hashcode = np.packbits(ph > np.median(ph)).tobytes().hex()
        boxes = []
        for line in (
            z.read(f.replace("/images/", "/labels/").replace(".jpg", ".txt"))
            .decode()
            .splitlines()
        ):
            c, *vals = line.split()
            if c in ["0", "2", "6"]:
                boxes.append(" ".join([str(["0", "2", "6"].index(c)), *vals]))
        for folder in ["images", "labels"]:
            (ROOT / folder / split).mkdir(exist_ok=True, parents=True)
        (ROOT / "images" / split / (key + ".jpg")).write_bytes(b)
        (ROOT / "labels" / split / (key + ".txt")).write_text(
            "".join(x + "\n" for x in boxes)
        )
        data.append(
            [key, f, split, group, hashlib.sha256(b).hexdigest(), hashcode, w, h]
        )
    # Объединение визуально близких источников в группы.
    for a in data:
        for b in data:
            if (int(a[5], 16) ^ int(b[5], 16)).bit_count() <= 8:
                old = b[3]
                for r in data:
                    if r[3] == old:
                        r[3] = a[3]
    with Path("data/manifest.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow("id source split group sha256 phash width height".split())
        out.writerows(data)


if __name__ == "__main__":
    prepare()
