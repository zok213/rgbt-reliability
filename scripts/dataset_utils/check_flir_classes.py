#!/usr/bin/env python3
"""Check FLIR model class names."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "YOLOv11-RGBT"))
from ultralytics import YOLO

def main():
    path = str(Path(__file__).resolve().parents[2] / "weights/FLIR_aligned3C-yolo11x-RGBT-midfusion-MCF-e300-16-lr0=0.01-warmup_epochs1-SGD.pt")
    model = YOLO(path)
    print("Class Names:")
    print(model.names)

if __name__ == "__main__":
    main()
