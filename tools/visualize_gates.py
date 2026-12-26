#!/usr/bin/env python3
"""
Visualize per-scale RGB vs. IR gate weights from GatedSpatialFusion_V3 layers.
Supports paired RGB + IR images or synthetic illumination sweeps (no checkpoint required).
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
YOLO_RGBT_DIR = PROJECT_ROOT / "YOLOv11-RGBT"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(YOLO_RGBT_DIR) not in sys.path:
    sys.path.insert(0, str(YOLO_RGBT_DIR))

from ultralytics import YOLO
from ultralytics.nn.modules.block import GatedSpatialFusion_V3, GatedSpatialFusion_V4, GatedSpatialFusion_V5
from ultralytics.nn.tasks import DetectionModel

FUSION_TYPES = (GatedSpatialFusion_V3, GatedSpatialFusion_V4, GatedSpatialFusion_V5)


def _load_rgbt_tensor(rgb_path=None, ir_path=None, imgsz=640, brightness=0.1):
    """Build a (1, 4, imgsz, imgsz) float32 tensor in [0, 1] RGB+T order."""
    if rgb_path and os.path.exists(rgb_path):
        rgb_bgr = cv2.imread(rgb_path)
        rgb = cv2.cvtColor(cv2.resize(rgb_bgr, (imgsz, imgsz)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    else:
        rgb = np.full((imgsz, imgsz, 3), float(brightness), dtype=np.float32)

    if ir_path and os.path.exists(ir_path):
        ir_gray = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)
        ir = cv2.resize(ir_gray, (imgsz, imgsz)).astype(np.float32) / 255.0
    else:
        ir = np.full((imgsz, imgsz), 0.5, dtype=np.float32)

    rgbt = np.concatenate([rgb, ir[..., None]], axis=2)
    return torch.from_numpy(rgbt).permute(2, 0, 1).unsqueeze(0).contiguous()


def visualize_gates(model_or_path, rgb_path=None, ir_path=None, save_path="gate_viz.png", brightness=0.1):
    """Run a single eval forward pass and plot RGB vs. IR gate weights per fusion level."""
    if isinstance(model_or_path, (str, Path)):
        path_str = str(model_or_path)
        if path_str.endswith(".yaml"):
            model = DetectionModel(path_str, ch=4, nc=1, verbose=False)
        else:
            model = YOLO(path_str).model
    elif isinstance(model_or_path, DetectionModel):
        model = model_or_path
    else:
        model = model_or_path.model if hasattr(model_or_path, "model") else model_or_path

    for m in model.modules():
        if isinstance(m, FUSION_TYPES):
            m.export_gates = True
            m.active_gate_weights = None

    model.eval()
    device = next(model.parameters()).device
    img = _load_rgbt_tensor(rgb_path=rgb_path, ir_path=ir_path, brightness=brightness).to(device)

    with torch.no_grad():
        _ = model(img)

    levels, rgb_weights, ir_weights = [], [], []
    scale_names = ["P3/8", "P4/16", "P5/32"]
    layer_idx = 0
    for m in model.modules():
        if isinstance(m, FUSION_TYPES):
            if m.active_gate_weights is not None:
                gw = m.active_gate_weights
                levels.append(scale_names[layer_idx] if layer_idx < len(scale_names) else f"Gate {layer_idx}")
                rgb_weights.append(gw[:, 0].mean().item())
                ir_weights.append(gw[:, 1].mean().item())
                layer_idx += 1
                m.active_gate_weights = None

    if not levels:
        raise RuntimeError("No GatedSpatialFusion (V3/V4/V5) gate weights were captured.")

    illum_val = img[:, :3].mean().item()
    plt.figure(figsize=(8, 4.5), dpi=150)
    x = np.arange(len(levels))
    width = 0.34
    plt.bar(x - width / 2, rgb_weights, width, label="RGB Gate", color="#2B59C3", alpha=0.88)
    plt.bar(x + width / 2, ir_weights, width, label="Thermal (IR) Gate", color="#C84B31", alpha=0.88)
    plt.ylabel("Mean Spatial Gate Weight")
    plt.title(f"GatedSpatialFusion_V3 Modality Weights (RGB Mean Illum: {illum_val:.3f})")
    plt.xticks(x, levels)
    plt.ylim(0, 1.05)
    plt.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    return list(zip(levels, rgb_weights, ir_weights))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize GatedSpatialFusion_V3 gate weights")
    parser.add_argument(
        "--model",
        type=str,
        default=str(YOLO_RGBT_DIR / "ultralytics/cfg/models/11-RGBT/yolo11x-RGBT-gated-v3.yaml"),
        help="Path to model checkpoint (.pt) or architecture YAML (.yaml)",
    )
    parser.add_argument("--rgb", type=str, default=None, help="Optional RGB image path")
    parser.add_argument("--ir", type=str, default=None, help="Optional paired IR image path")
    parser.add_argument("--brightness", type=float, default=0.1, help="Synthetic RGB intensity in [0,1] if --rgb omitted")
    parser.add_argument("--output", type=str, default="gate_viz.png", help="Output PNG path")
    args = parser.parse_args()
    summary = visualize_gates(args.model, rgb_path=args.rgb, ir_path=args.ir, save_path=args.output, brightness=args.brightness)
    for lvl, g_r, g_i in summary:
        print(f"{lvl}: RGB={g_r:.4f}, IR={g_i:.4f}")
