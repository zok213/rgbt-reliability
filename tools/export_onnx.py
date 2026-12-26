"""
Export YOLO26-RGBT (V4/V5, end2end=True, reg_max=1, NMS-free) to ONNX (opset=17),
optionally quantize to FP16 and static INT8 QDQ, verify graph integrity via
onnx.checker, verify numerical parity against PyTorch via onnxruntime, and
benchmark latency and optional real-dataset validation mAP.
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "YOLOv11-RGBT"))

from ultralytics.nn.tasks import DetectionModel

# Ops kept in FP32 when converting to FP16 so GridSample/TopK/index ops stay exact.
_FP16_OP_BLOCKLIST = [
    "GridSample",
    "TopK",
    "Resize",
    "NonMaxSuppression",
    "Range",
    "Shape",
    "Gather",
    "Cast",
    "Where",
    "NonZero",
    "ArgMax",
]


def _bench_ort_session(sess, x_np: np.ndarray, input_name: str, n_bench: int = 8) -> float:
    _ = sess.run(None, {input_name: x_np})
    t0 = time.perf_counter()
    for _ in range(n_bench):
        _ = sess.run(None, {input_name: x_np})
    return (time.perf_counter() - t0) * 1000.0 / max(1, n_bench)


def _sorted_score_diff(ref_out: np.ndarray, test_out: np.ndarray) -> float:
    """Compare sorted detection confidence scores (invariant to tie-order swaps)."""
    if ref_out.ndim != 3 or test_out.ndim != 3 or ref_out.shape[-1] < 5 or test_out.shape[-1] < 5:
        return float(np.max(np.abs(ref_out - test_out)))
    s_ref = np.sort(ref_out[0, :, 4])[::-1]
    s_tst = np.sort(test_out[0, :, 4])[::-1]
    return float(np.max(np.abs(s_ref - s_tst)))


def _try_bench_cuda(onnx_path: Path, x_np: np.ndarray, input_name: str, n_bench: int = 10) -> float | None:
    import onnxruntime as ort

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        return None
    try:
        sess = ort.InferenceSession(str(onnx_path), providers=["CUDAExecutionProvider"])
        if "CUDAExecutionProvider" not in sess.get_providers():
            return None
        return round(_bench_ort_session(sess, x_np, input_name, n_bench=n_bench), 2)
    except Exception:
        return None


def convert_onnx_fp16(fp32_path: Path, fp16_path: Path) -> Path:
    """Convert FP32 Conv/MatMul/Gemm/BN weight initializers to FP16 with Cast-to-FP32.

    Avoids ``onnx.shape_inference`` hangs and mixed-dtype errors around
    ``GridSample``/``TopK``/``Clip`` ops in ``YOLO26-RGBT``, cutting ONNX file
    size by ~2x while preserving exact FP32 activation semantics in ORT.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(fp32_path))
    safe_ops = {"Conv", "MatMul", "Gemm", "BatchNormalization"}
    for init in list(model.graph.initializer):
        if init.data_type != TensorProto.FLOAT:
            continue
        arr = numpy_helper.to_array(init)
        if arr.size < 64:
            continue
        consumers = [n for n in model.graph.node if init.name in n.input]
        if not consumers or not all(n.op_type in safe_ops for n in consumers):
            continue
        fp16_name = f"{init.name}__fp16"
        fp16_arr = np.clip(arr, -65504.0, 65504.0).astype(np.float16)
        model.graph.initializer.append(numpy_helper.from_array(fp16_arr, name=fp16_name))
        model.graph.initializer.remove(init)
        cast_node = helper.make_node(
            "Cast",
            inputs=[fp16_name],
            outputs=[init.name],
            name=f"{init.name}__cast_fp32",
            to=TensorProto.FLOAT,
        )
        model.graph.node.insert(0, cast_node)

    fp16_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(fp16_path))
    onnx.checker.check_model(onnx.load(str(fp16_path)))
    return fp16_path


def _build_calib_reader(val_images: Path | None, ch: int, imgsz: int, n_samples: int, input_name: str):
    from onnxruntime.quantization import CalibrationDataReader

    samples: list[np.ndarray] = []
    if val_images is not None and val_images.exists():
        from tools.train import load_rgbt_image

        exts = {".tiff", ".tif", ".png", ".jpg", ".jpeg"}
        paths = sorted(p for p in val_images.iterdir() if p.suffix.lower() in exts)
        if paths:
            idxs = np.linspace(0, len(paths) - 1, min(n_samples, len(paths)), dtype=int)
            for i in idxs:
                arr = load_rgbt_image(paths[i], target_ch=ch, imgsz=imgsz)
                samples.append(arr[None, ...].astype(np.float32))
    if not samples:
        rng = np.random.default_rng(0)
        samples = [rng.random((1, ch, imgsz, imgsz), dtype=np.float32) for _ in range(min(n_samples, 8))]

    class _Reader(CalibrationDataReader):
        def __init__(self, data: list[np.ndarray]):
            self._data = data
            self._idx = 0

        def get_next(self):
            if self._idx >= len(self._data):
                return None
            item = {input_name: self._data[self._idx]}
            self._idx += 1
            return item

        def rewind(self):
            self._idx = 0

    return _Reader(samples)


def quantize_onnx_int8_qdq(
    fp32_path: Path,
    int8_path: Path,
    val_images: Path | None = None,
    ch: int = 4,
    imgsz: int = 320,
    calib_samples: int = 24,
    input_name: str = "images",
) -> Path:
    """Apply static INT8 QDQ quantization to Conv/MatMul/Gemm nodes using calibration data."""
    import onnx
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static

    reader = _build_calib_reader(val_images, ch=ch, imgsz=imgsz, n_samples=calib_samples, input_name=input_name)
    int8_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_static(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["Conv", "MatMul", "Gemm"],
        calibrate_method=CalibrationMethod.MinMax,
        per_channel=False,
    )
    onnx.checker.check_model(onnx.load(str(int8_path)))
    return int8_path


def eval_onnx_session_map(
    sess,
    input_name: str,
    val_images: Path,
    val_labels: Path,
    ch: int,
    nc: int,
    imgsz: int,
    max_eval: int = 80,
    conf_thr: float = 0.05,
) -> dict:
    """Evaluate an end2end NMS-free ONNXRuntime session on a real RGB-T val set."""
    from tools.train import RGBTYoloDataset, evaluate_map

    ds = RGBTYoloDataset(val_images, val_labels, ch=ch, imgsz=imgsz, augment=False)
    n_eval = min(max_eval, len(ds)) if max_eval > 0 else len(ds)
    idxs = np.linspace(0, len(ds) - 1, n_eval, dtype=int) if n_eval < len(ds) else np.arange(len(ds))

    preds_all, gts_all = [], []
    for i in idxs:
        x_t, lbl_t = ds[int(i)]
        x_np = x_t.unsqueeze(0).numpy().astype(np.float32)
        det = sess.run(None, {input_name: x_np})[0][0]
        keep = det[det[:, 4] >= conf_thr]
        preds_all.append(keep)
        lbl = lbl_t.numpy()
        if len(lbl):
            c_i = lbl[:, 0:1]
            cx, cy, bw, bh = np.split(lbl[:, 1:5] * imgsz, 4, axis=-1)
            gts_all.append(np.concatenate([c_i, cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], axis=-1))
        else:
            gts_all.append(np.zeros((0, 5), dtype=np.float32))

    res = evaluate_map(preds_all, gts_all, nc=nc)
    res["n_eval"] = int(n_eval)
    return res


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
    quantize: str = "none",
    val_images: Path | None = None,
    val_labels: Path | None = None,
    max_eval: int = 80,
    calib_samples: int = 24,
    bench_cuda: bool = False,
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
    x_np = x.numpy()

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
    ort_out = sess.run(None, {"images": x_np})[0]

    max_abs_diff = float(np.max(np.abs(pt_np - ort_out)))
    mean_abs_diff = float(np.mean(np.abs(pt_np - ort_out)))
    score_diff = _sorted_score_diff(pt_np, ort_out)

    # Benchmark PyTorch FP32 CPU vs ONNXRuntime FP32 CPU
    with torch.no_grad():
        _ = model(x)
        t0 = time.perf_counter()
        for _ in range(n_bench):
            _ = model(x)
        pt_ms = (time.perf_counter() - t0) * 1000.0 / n_bench

    ort_ms = _bench_ort_session(sess, x_np, "images", n_bench=n_bench)
    speedup_pct = 100.0 * (pt_ms - ort_ms) / max(pt_ms, 1e-6)
    size_mb = output.stat().st_size / (1024 ** 2)

    report = {
        "model": f"yolo26{scale}-RGBT-{fusion}{'-6c' if ch == 6 else ''}",
        "output_onnx": str(output.name),
        "opset": opset,
        "torch_version": torch.__version__,
        "ort_version": ort.__version__,
        "ch": ch,
        "nc": nc,
        "imgsz": imgsz,
        "end2end": bool(getattr(head, "end2end", False)),
        "reg_max": int(getattr(head, "reg_max", 16)),
        "output_shape": list(ort_out.shape),
        "onnx_size_mb": round(size_mb, 2),
        "max_abs_diff": round(max_abs_diff, 6),
        "mean_abs_diff": round(mean_abs_diff, 8),
        "sorted_score_diff": round(score_diff, 8),
        "pytorch_cpu_ms": round(pt_ms, 2),
        "onnxruntime_cpu_ms": round(ort_ms, 2),
        "speedup_pct": round(speedup_pct, 1),
        "speedup_x": round(pt_ms / max(ort_ms, 1e-6), 2),
        "onnx_checker_ok": True,
    }

    has_val = val_images is not None and val_labels is not None and val_images.exists() and val_labels.exists()
    if quantize != "none" or bench_cuda or has_val:
        variants: dict[str, dict] = {}
        fp32_entry = {
            "path": output.name,
            "size_mb": round(size_mb, 2),
            "compression_x": 1.0,
            "onnx_checker_ok": True,
            "ort_cpu_ms": round(ort_ms, 2),
            "ort_cpu_fps": round(1000.0 / max(ort_ms, 1e-6), 2),
            "speedup_vs_pt_x": round(pt_ms / max(ort_ms, 1e-6), 2),
            "max_abs_diff_vs_fp32": 0.0,
            "sorted_score_diff_vs_fp32": 0.0,
        }
        if bench_cuda:
            fp32_entry["ort_cuda_ms"] = _try_bench_cuda(output, x_np, "images", n_bench=max(n_bench, 8))
        if has_val and bool(getattr(head, "end2end", False)):
            fp32_entry["val_metrics"] = eval_onnx_session_map(
                sess, "images", val_images, val_labels, ch=ch, nc=nc, imgsz=imgsz, max_eval=max_eval
            )
        variants["fp32"] = fp32_entry

        if quantize in {"fp16", "all"}:
            fp16_path = output.with_name(f"{output.stem}_fp16.onnx")
            try:
                convert_onnx_fp16(output, fp16_path)
                s16 = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])
                o16 = s16.run(None, {"images": x_np})[0]
                ms16 = _bench_ort_session(s16, x_np, "images", n_bench=n_bench)
                sz16 = fp16_path.stat().st_size / (1024 ** 2)
                e16 = {
                    "path": fp16_path.name,
                    "size_mb": round(sz16, 2),
                    "compression_x": round(size_mb / max(sz16, 1e-6), 2),
                    "onnx_checker_ok": True,
                    "ort_cpu_ms": round(ms16, 2),
                    "ort_cpu_fps": round(1000.0 / max(ms16, 1e-6), 2),
                    "speedup_vs_pt_x": round(pt_ms / max(ms16, 1e-6), 2),
                    "speedup_vs_fp32_cpu_x": round(ort_ms / max(ms16, 1e-6), 2),
                    "max_abs_diff_vs_fp32": round(float(np.max(np.abs(ort_out - o16))), 6),
                    "sorted_score_diff_vs_fp32": round(_sorted_score_diff(ort_out, o16), 8),
                }
                if bench_cuda:
                    e16["ort_cuda_ms"] = _try_bench_cuda(fp16_path, x_np, "images", n_bench=max(n_bench, 8))
                if has_val and bool(getattr(head, "end2end", False)):
                    e16["val_metrics"] = eval_onnx_session_map(
                        s16, "images", val_images, val_labels, ch=ch, nc=nc, imgsz=imgsz, max_eval=max_eval
                    )
                variants["fp16"] = e16
            except Exception as exc:
                variants["fp16"] = {"error": f"{type(exc).__name__}: {exc}"}

        if quantize in {"int8", "all"}:
            int8_path = output.with_name(f"{output.stem}_int8_qdq.onnx")
            try:
                quantize_onnx_int8_qdq(
                    output,
                    int8_path,
                    val_images=val_images,
                    ch=ch,
                    imgsz=imgsz,
                    calib_samples=calib_samples,
                    input_name="images",
                )
                s8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
                o8 = s8.run(None, {"images": x_np})[0]
                ms8 = _bench_ort_session(s8, x_np, "images", n_bench=n_bench)
                sz8 = int8_path.stat().st_size / (1024 ** 2)
                e8 = {
                    "path": int8_path.name,
                    "size_mb": round(sz8, 2),
                    "compression_x": round(size_mb / max(sz8, 1e-6), 2),
                    "onnx_checker_ok": True,
                    "ort_cpu_ms": round(ms8, 2),
                    "ort_cpu_fps": round(1000.0 / max(ms8, 1e-6), 2),
                    "speedup_vs_pt_x": round(pt_ms / max(ms8, 1e-6), 2),
                    "speedup_vs_fp32_cpu_x": round(ort_ms / max(ms8, 1e-6), 2),
                    "max_abs_diff_vs_fp32": round(float(np.max(np.abs(ort_out - o8))), 6),
                    "sorted_score_diff_vs_fp32": round(_sorted_score_diff(ort_out, o8), 8),
                    "calib_samples": int(calib_samples),
                }
                if bench_cuda:
                    e8["ort_cuda_ms"] = _try_bench_cuda(int8_path, x_np, "images", n_bench=max(n_bench, 8))
                if has_val and bool(getattr(head, "end2end", False)):
                    e8["val_metrics"] = eval_onnx_session_map(
                        s8, "images", val_images, val_labels, ch=ch, nc=nc, imgsz=imgsz, max_eval=max_eval
                    )
                variants["int8_qdq"] = e8
            except Exception as exc:
                variants["int8_qdq"] = {"error": f"{type(exc).__name__}: {exc}"}

        report["quantization"] = variants
    return report


def main():
    p = argparse.ArgumentParser(description="Export YOLO26-RGBT to ONNX and benchmark FP32/FP16/INT8.")
    p.add_argument("--scale", default="n", choices=["n", "s", "m", "l", "x"])
    p.add_argument("--fusion", default="v5", choices=["v4", "v5"])
    p.add_argument("--ch", type=int, default=4, choices=[4, 6])
    p.add_argument("--nc", type=int, default=6)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--output", type=Path, default=Path("yolo26n_rgbt_v5.onnx"))
    p.add_argument("--json-out", type=Path, default=None)
    p.add_argument("--quantize", default="none", choices=["none", "fp16", "int8", "all"])
    p.add_argument("--val-images", type=Path, default=None)
    p.add_argument("--val-labels", type=Path, default=None)
    p.add_argument("--max-eval", type=int, default=80)
    p.add_argument("--calib-samples", type=int, default=24)
    p.add_argument("--bench-cuda", action="store_true", default=False)
    p.add_argument("--n-bench", type=int, default=6)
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
        n_bench=args.n_bench,
        quantize=args.quantize,
        val_images=args.val_images,
        val_labels=args.val_labels,
        max_eval=args.max_eval,
        calib_samples=args.calib_samples,
        bench_cuda=args.bench_cuda,
    )
    print(json.dumps(report, indent=2))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
