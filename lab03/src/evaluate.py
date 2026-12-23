"""Итоговая оценка после выбора на validation. Один вызов = один файл."""

import json
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import psutil
import torch
from ultralytics.utils.metrics import ConfusionMatrix

from .prepare import img, labels, records
from .train import CFG, YOLO, dataset, detect

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = ["helmet", "vest", "no_helmet"]


def gold(r):
    W, H = int(r["width"]), int(r["height"])
    return [
        [
            (x - w / 2) * W,
            (y - h / 2) * H,
            (x + w / 2) * W,
            (y + h / 2) * H,
            1.0,
            int(c),
        ]
        for c, x, y, w, h in labels(r)
    ]


def area(a):
    return max(0, a[2] - a[0]) * max(0, a[3] - a[1])


def iou(a, b):
    v = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return v / max(1e-9, area(a) + area(b) - v)


def match(gt, pr, conf=0.25):
    pred = sorted([p for p in pr if p[4] >= conf], key=lambda p: -p[4])
    free = list(gt)
    hits = []
    fp = []
    for p in pred:
        best = max(
            (g for g in free if g[5] == p[5]), key=lambda g: iou(p, g), default=None
        )
        if best and iou(p, best) >= 0.5:
            hits.append((best, p))
            free.remove(best)
        else:
            fp.append(p)
    return hits, fp, free


def small(r, g):
    return area(g) / int(r["width"]) / int(r["height"]) < 0.01


def score(rows, outputs, threshold=0.25):
    tp = fp = fn = st = sn = alarms = 0
    for r in rows:
        a, b, c = match(gold(r), outputs[r["id"]], threshold)
        tp += len(a)
        fp += len(b)
        fn += len(c)
        alarms += sum(x[-1] == 2 for x in b)
        st += sum(small(r, g) for g, p in a)
        sn += sum(small(r, g) for g in c)
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        false_alerts=alarms,
        small_tp=st,
        small_n=st + sn,
        P=tp / max(tp + fp, 1),
        R=tp / max(tp + fn, 1),
    )


def tensor(boxes):
    t = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 6)
    return dict(bboxes=t[:, :4], cls=t[:, 5], conf=t[:, 4])


def stress(im, gt, kind):
    if kind == "dark":
        return cv2.convertScaleAbs(im, alpha=0.45)
    if kind == "rotate":
        # Поворот изображения на 90 градусов по часовой стрелке.
        return cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
    if kind == "cover":
        im = im.copy()
        for x, y, a, b, *_ in gt:
            im[int(y) : int(b), int(x) : int(x + 0.35 * (a - x))] = 110
    return im


def evaluate(name, rows, axes):
    size = CFG[name]["imgsz"]
    net = YOLO(f"runs/ppe/{name}/weights/best.pt")
    metrics = net.val(
        data=dataset(),
        split="test",
        imgsz=size,
        batch=8,
        workers=0,
        device="cpu",
        conf=0.001,
        iou=0.7,
        plots=False,
        verbose=False,
    )
    m = metrics.box
    summary = dict(
        mean=list(map(float, m.mean_results())),
        classes={n: list(map(float, m.class_result(i))) for i, n in enumerate(NAMES)},
    )
    for ax, (x, y, xlab, ylab) in zip(axes, m.curves_results[:2]):
        for n, v, color in zip(NAMES, y, ["#086a82", "#d77612", "#9646a2"]):
            ax.plot(x, v, label=n, color=color, lw=1.5)
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1.025),
            xlabel=xlab,
            ylabel=ylab,
            title=name + " · " + ylab + " / " + xlab,
        )
        ax.grid(alpha=0.22)
        ax.legend(fontsize=8, loc="lower left")
    model = YOLO(f"runs/ppe/{name}/weights/best.pt")
    for _ in range(3):
        detect(model, str(img(rows[0])), size, 0.25)
    times = []
    mem = []
    proc = psutil.Process()
    for _ in range(3):
        for r in rows:
            start = time.perf_counter()
            im = cv2.imread(str(img(r)))
            t = time.perf_counter()
            out = model.predict(
                im, imgsz=size, conf=0.25, iou=0.7, device="cpu", verbose=False
            )[0]
            out.boxes.data.tolist()
            total = (time.perf_counter() - start) * 1000
            times.append(
                [
                    total,
                    (t - start) * 1000,
                    *[out.speed[k] for k in ["preprocess", "inference", "postprocess"]],
                ]
            )
            mem.append(proc.memory_info().rss / 2**20)
    np.savetxt(
        f"reports/{name}-latency.csv",
        times,
        delimiter=",",
        header="total,decode,preprocess,inference,postprocess",
        fmt="%.5f",
    )
    summary.update(
        median_ms=np.median(times, axis=0).tolist(),
        p95_ms=float(np.percentile(times, 95, axis=0)[0]),
        fps=1000 / float(np.mean(times, axis=0)[0]),
        rss_mib=max(mem),
    )
    cm = ConfusionMatrix(names=dict(enumerate(NAMES)))
    probes = {k: {} for k in ["base", "dark", "rotate", "cover", "nms45", "nms90"]}
    for r in rows:
        im = cv2.imread(str(img(r)))
        gt = gold(r)
        for k, d in probes.items():
            nms = {"nms45": 0.45, "nms90": 0.9}.get(k, 0.7)
            p = detect(model, stress(im, gt, k), size, 0.05, nms)
            if k == "rotate":
                h = im.shape[0]
                p = [[y, h - a, b, h - x, s, c] for x, y, a, b, s, c in p]
            d[r["id"]] = p
            if k == "base":
                cm.process_batch(tensor(p), tensor(gt), conf=0.25, iou_thres=0.5)
    summary["matrix"] = cm.matrix.astype(int).tolist()
    summary["probes"] = {k: score(rows, d) for k, d in probes.items()}
    summary["thresholds"] = {
        str(c): score(rows, probes["base"], c) for c in [0.1, 0.25, 0.5, 0.75]
    }
    kept = {i: [p for p in v if p[4] >= 0.05] for i, v in probes["base"].items()}
    Path(f"reports/{name}-boxes.json").write_text(json.dumps(kept))
    Path(f"runs/{name}-stress.json").write_text(json.dumps(probes))
    return summary


if __name__ == "__main__":
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    assert json.loads(Path("reports/training.json").read_text())["selected"] in CFG
    rows = [r for r in records() if r["split"] == "test"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    results = {}
    for n, ax in zip(["E1", "E2"], axes):
        results[n] = evaluate(n, rows, ax)
        Path("reports/test.json").write_text(json.dumps(results, indent=2))
    fig.savefig("reports/curves.png", dpi=135)
