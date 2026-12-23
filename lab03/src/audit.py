import random

import cv2
import numpy as np

from .prepare import img, labels, records


def view(r, side):
    im = cv2.imread(str(img(r)))
    h, w = im.shape[:2]
    s = side / max(h, w)
    w, h = round(w * s), round(h * s)
    out = np.full((side, side, 3), 32, np.uint8)
    out[:h, :w] = cv2.resize(im, (w, h))
    for c, x, y, a, b in labels(r):
        cv2.rectangle(
            out,
            (int(w * (x - a / 2)), int(h * (y - b / 2))),
            (int(w * (x + a / 2)), int(h * (y + b / 2))),
            [(0, 255, 255), (0, 255, 0), (0, 0, 255)][int(c)],
            2,
        )
    cv2.putText(out, r["id"], (3, side - 4), 0, 0.55, (255, 255, 255), 2)
    return out


def sheets(rows, n, side, prefix):
    for k in range(0, len(rows), n * n):
        a = [view(r, side) for r in rows[k : k + n * n]]
        while len(a) < n * n:
            a.append(np.zeros_like(a[0]))
        cv2.imwrite(
            f"runs/{prefix}{k // (n * n)}.jpg",
            np.vstack([np.hstack(a[i : i + n]) for i in range(0, n * n, n)]),
        )


def sample():
    rows = records()
    chosen = random.Random(310).sample(rows, 30)
    hard = sorted(
        [r for r in rows if r not in chosen and labels(r)],
        key=lambda r: min(a * b for _, _, _, a, b in labels(r)),
    )[:10]
    return chosen + hard


if __name__ == "__main__":
    sheets(records(), 9, 120, "all")
    sheets(sample(), 4, 308, "audit")
