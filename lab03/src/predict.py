import json
import sys
from pathlib import Path

from .train import CFG, YOLO, detect

if __name__ == "__main__":
    name = json.loads(Path("reports/training.json").read_text())["selected"]
    model = YOLO(f"runs/ppe/{name}/weights/best.pt")
    boxes = detect(model, sys.argv[1], CFG[name]["imgsz"], 0.25)
    print(json.dumps({"names": model.names, "xyxy_conf_cls": boxes}))
