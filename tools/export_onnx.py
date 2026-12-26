"""
Export YOLO26-RGBT-V4 (end2end=True, reg_max=1, NMS-free) to ONNX (opset=17),
verify graph integrity via onnx.checker, verify numerical parity against PyTorch
via onnxruntime, and benchmark FP32 CPU latency.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "YOLOv11-RGBT"))

from ultralytics.nn.tasks import DetectionModel


def export_and_verify(
    cfg_path: Path,
    scale: str = "n",
    fusion: str = "v5",
    ch: int = 4,
    nc: int = 6,
    imgsz: int = 640,
    output: Path = Path("yolo26n_rgbt_v5.onnx"),
    weights: Path | None = None,
    opset: int = 17,
    n_bench: int = 6,
) -> dict:
    import onnx
    import onnxruntime as ort

    d = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    d["scale"] = scale
    d["ch"] = ch
    model = DetectionModel(d, ch=ch, nc=nc, verbose=False)
    if weights is not None and weights.exists():
        sd = torch.load(str(weights), map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=False)
    model.eval()
    head = model.model[-1]
    head.export = True

    torch.manual_seed(0)
    x = torch.rand(1, ch, imgsz, imgsz, dtype=torch.float32)

    with torch.no_grad():
        pt_out = model(x)
        if isinstance(pt_out, (tuple, list)):
            pt_out = pt_out[0]
        pt_np = pt_out.cpu().numpy()

    output.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = {
        "opset_version": opset,
        "input_names": ["images"],
        "output_names": ["detections"],
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        # Force legacy single-file opset=17 exporter on PyTorch 2.6+ for exact parity
        export_kwargs["dynamo"] = False
    torch.onnx.export(model, x, str(output), **export_kwargs)

    onnx_model = onnx.load(str(output))
    onnx.checker.check_model(onnx_model)

    sess = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"images": x.numpy()})[0]

    max_abs_diff = float(np.max(np.abs(pt_np - ort_out)))
    mean_abs_diff = float(np.mean(np.abs(pt_np - ort_out)))

    # Benchmark PyTorch FP32 CPU vs ONNXRuntime FP32 CPU
    with torch.no_grad():
        _ = model(x)
        t0 = time.perf_counter()
        for _ in range(n_bench):
            _ = model(x)
        pt_ms = (time.perf_counter() - t0) * 1000.0 / n_bench

    _ = sess.run(None, {"images": x.numpy()})
    t0 = time.perf_counter()
    for _ in range(n_bench):
        _ = sess.run(None, {"images": x.numpy()})
    ort_ms = (time.perf_counter() - t0) * 1000.0 / n_bench

    speedup_pct = 100.0 * (pt_ms - ort_ms) / max(pt_ms, 1e-6)
    size_mb = output.stat().st_size / (1024 ** 2)

    report = {
        "model": f"yolo26{scale}-RGBT-{fusion}{'-6c' if ch == 6 else ''}",
        "output_onnx": str(output.name),
        "opset": opset,
        "ch": ch,
        "nc": nc,
        "imgsz": imgsz,
        "end2end": bool(getattr(head, "end2end", False)),
        "reg_max": int(getattr(head, "reg_max", 16)),
        "output_shape": list(ort_out.shape),
        "onnx_size_mb": round(size_mb, 2),
        "max_abs_diff": round(max_abs_diff, 6),
        "mean_abs_diff": round(mean_abs_diff, 8),
        "pytorch_cpu_ms": round(pt_ms, 2),
        "onnxruntime_cpu_ms": round(ort_ms, 2),
        "speedup_pct": round(speedup_pct, 1),
        "speedup_x": round(pt_ms / max(ort_ms, 1e-6), 2),
        "onnx_checker_ok": True,
    }
    return report


def main():
    p = argparse.ArgumentParser(description="Export YOLO26-RGBT-V4 to ONNX and verify parity/latency.")
    p.add_argument("--scale", default="n", choices=["n", "s", "m", "l", "x"])
    p.add_argument("--fusion", default="v4", choices=["v4", "v5"])
    p.add_argument("--ch", type=int, default=4, choices=[4, 6])
    p.add_argument("--nc", type=int, default=6)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--output", type=Path, default=Path("yolo26n_rgbt_v4.onnx"))
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args()

    cfg_name = "yolo26-RGBT-v4-6c.yaml" if args.ch == 6 else f"yolo26-RGBT-{args.fusion}.yaml"
    cfg_path = ROOT / "YOLOv11-RGBT" / "ultralytics" / "cfg" / "models" / "26" / cfg_name
    report = export_and_verify(
        cfg_path=cfg_path,
        scale=args.scale,
        fusion="v4" if args.ch == 6 else args.fusion,
        ch=args.ch,
        nc=args.nc,
        imgsz=args.imgsz,
        output=args.output,
        weights=args.weights,
    )
    print(json.dumps(report, indent=2))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
