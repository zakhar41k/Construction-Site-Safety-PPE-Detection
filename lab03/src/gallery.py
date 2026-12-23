"""Галереи с локальными фрагментами и привязкой к исходным ID."""

import json
from pathlib import Path

import cv2
import numpy as np

from .evaluate import NAMES, gold, iou, match, small
from .prepare import img, records


def tile(r, g, p, note):
    im = cv2.imread(str(img(r)))
    h, w = im.shape[:2]
    box = g if g is not None else p
    x, y, a, b = box[:4]
    span = max(a - x, b - y, 55) * 2.1
    x0 = max(0, int((x + a - span) / 2))
    y0 = max(0, int((y + b - span) / 2))
    crop = im[
        y0 : min(h, int((y + b + span) / 2)), x0 : min(w, int((x + a + span) / 2))
    ]
    ch, cw = crop.shape[:2]
    scale = min(350 / cw, 244 / ch)
    dest = np.full((320, 364, 3), (39, 30, 22), np.uint8)
    rw, rh = round(cw * scale), round(ch * scale)
    dest[5 : 5 + rh, 7 : 7 + rw] = cv2.resize(crop, (rw, rh))
    for obj, col in [(g, (112, 244, 72)), (p, (18, 155, 255))]:
        if obj:
            x, y, a, b = obj[:4]
            cv2.rectangle(
                dest,
                (7 + round((x - x0) * scale), 5 + round((y - y0) * scale)),
                (7 + round((a - x0) * scale), 5 + round((b - y0) * scale)),
                col,
                2,
            )
    for j, (s, color) in enumerate(
        [
            (r["id"] + "  " + note, (255, 255, 255)),
            ("GT  " + (NAMES[g[-1]] if g else "-"), (112, 244, 72)),
            ("Pred  " + (f"{NAMES[p[-1]]}  {p[4]:.3f}" if p else "-"), (18, 155, 255)),
        ]
    ):
        cv2.putText(dest, s, (9, 268 + j * 21), 0, 0.51, color, 1, cv2.LINE_AA)
    return dest


def render():
    rows = {r["id"]: r for r in records()}
    sets = {k: [] for k in ["fp", "miss", "iou", "confusion", "small", "review"]}

    def add(k, priority, g, p, note):
        sets[k].append((priority, r["id"], g, p, note))

    for name in ["E1", "E2"]:
        boxes = json.loads(Path(f"reports/{name}-boxes.json").read_text())
        for key, preds in boxes.items():
            r = rows[key]
            gt = gold(r)
            hits, fp, fn = match(gt, preds)
            for p in fp:
                g = max(gt, key=lambda x: iou(p, x), default=None)
                v = iou(g, p) if g else 0
                add("fp", p[4], g if v > 0.05 else None, p, name + " FP")
                if g and v >= 0.5 and g[-1] != p[-1]:
                    add("confusion", p[4], g, p, name + " class")
            for g in fn:
                p = max(
                    [x for x in preds if x[-1] == g[-1] and iou(x, g) >= 0.3],
                    key=lambda x: x[4],
                    default=None,
                )
                if g[-1] == 2:
                    add("miss", p[4] if p else 0, g, p, name + " FN")
                if small(r, g):
                    add("small", 1 - (p[4] if p else 0), g, p, name + " small FN")
            for g, p in hits:
                v = iou(g, p)
                if v < 0.75:
                    add("iou", 1 - v, g, p, name + f" IoU {v:.2f}")
    # Сомнения по результатам визуального просмотра, без замены эталона.
    for key, c, reason in [
        ("095", 2, "cut off"),
        ("155", 2, "occlusion"),
        ("120", 0, "beam"),
        ("071", 2, "low light"),
    ]:
        r = rows[key]
        g = min((x for x in gold(r) if x[-1] == c), key=lambda x: x[3] - x[1])
        add("review", 1, g, None, reason)
    out = {}
    for k, events in sets.items():
        seen = set()
        tiles = []
        out[k] = []
        for _, key, g, p, txt in sorted(events, key=lambda e: -e[0]):
            if key in seen:
                continue
            seen.add(key)
            tiles.append(tile(rows[key], g, p, txt))
            out[k].append(dict(id=key, gt=g, pred=p, case=txt))
            if len(tiles) == 6:
                break
        if not tiles:
            blank = np.full((120, 728, 3), 245, np.uint8)
            cv2.putText(
                blank,
                "No events at conf 0.25 / IoU 0.50",
                (30, 70),
                0,
                0.8,
                (65, 51, 33),
                2,
            )
            result = blank
        else:
            width = 3 if len(tiles) > 4 else 2
            while len(tiles) % width:
                tiles.append(np.zeros_like(tiles[0]))
            result = np.vstack(
                [np.hstack(tiles[i : i + width]) for i in range(0, len(tiles), width)]
            )
        cv2.imwrite(f"reports/{k}.jpg", result, [cv2.IMWRITE_JPEG_QUALITY, 87])
    Path("reports/gallery.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    render()
