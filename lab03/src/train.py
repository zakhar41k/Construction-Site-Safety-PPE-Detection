import os

os.environ["YOLO_OFFLINE"] = "true"
import json
import random
import shutil
import time

import numpy as np
import torch
import yaml
from ultralytics import YOLO

from .prepare import ROOT, Path, digest, img, records

CFG = json.loads(Path("configs/train.json").read_text())


def dataset():
    d = yaml.safe_load(Path("configs/ppe.yaml").read_text())
    d["path"] = str(ROOT.resolve())
    p = Path("runs/ppe.yaml")
    p.write_text(yaml.safe_dump(d))
    return str(p.resolve())


def detect(model, source, size, conf=0.001, nms=0.7):
    r = model.predict(
        source, imgsz=size, conf=conf, iou=nms, device="cpu", verbose=False
    )[0]
    return [[*map(float, box[:5]), int(box[5])] for box in r.boxes.data.tolist()]


def run():
    torch.set_num_threads(4)
    data = dataset()
    net = YOLO("yolov8n.pt")
    sample = [r for r in records() if r["split"] == "train"][:10]
    e0 = {r["id"]: detect(net, str(img(r)), 640, 0.25) for r in sample}
    Path("reports/E0.json").write_text(
        json.dumps({"names": net.names, "predictions": e0})
    )
    log = {}
    for name in ["E1", "E2"]:
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        t = time.perf_counter()
        model = YOLO("yolov8n.pt")
        model.train(data=data, name=name, **CFG["common"], **CFG[name])
        folder = Path(model.trainer.save_dir)
        shutil.copyfile(folder / "results.csv", f"reports/{name}.csv")
        best = folder / "weights/best.pt"
        met = YOLO(best).val(
            data=data,
            split="val",
            imgsz=CFG[name]["imgsz"],
            batch=8,
            workers=0,
            device="cpu",
            plots=False,
            verbose=False,
        )
        log[name] = dict(
            seconds=time.perf_counter() - t,
            val_map=float(met.box.map),
            sha256=digest(best),
        )
        Path("reports/training.json").write_text(json.dumps(log, indent=2))
    log["selected"] = max(log, key=lambda k: log[k]["val_map"])
    Path("reports/training.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    run()
