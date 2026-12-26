"""Benchmark CoarseRGBTRegistrar on real paired 4-channel RGB-T frames.

Evaluates large cross-sensor geometric perturbations that exceed bounded
feature-level residual flow (±8 px) inside GatedSpatialFusion_V5:
  1. ``large_translation``   -- dx in [-35, 35] px, dy in [-25, 25] px
  2. ``fov_scale_rot_shift`` -- scale 0.90-1.12, rot ±5 deg, shift ±22 px
  3. ``projective_homography`` -- perspective corner jitter ±14 px + shift ±12 px
  4. ``corrupted_ir_safety`` -- blank/noise IR verifying identity fallback rate

Reports Corner Reprojection RMSE (px) before vs. after registration,
median post-registration error, % frames brought within ±8 px (V5 flow
budget), Edge NCC gain, acceptance rate, and latency (ms/frame).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rgbt_core.registration import CoarseRGBTRegistrar


def _load_rgb_ir(path: Path, imgsz: int) -> tuple[np.ndarray, np.ndarray]:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Failed to read {path}")
    if img.ndim == 2:
        rgb = np.stack([img, img, img], axis=-1)
        ir = img
    elif img.shape[2] == 3:
        rgb = img[:, :, ::-1]
        ir = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        rgb = img[:, :, :3][:, :, ::-1]
        ir = img[:, :, 3]
    rgb = cv2.resize(rgb, (imgsz, imgsz), interpolation=cv2.INTER_AREA)
    ir = cv2.resize(ir, (imgsz, imgsz), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgb), np.ascontiguousarray(ir)


def _to_3x3(m: np.ndarray) -> np.ndarray:
    if m.shape == (3, 3):
        return m.astype(np.float64)
    return np.vstack([m.astype(np.float64), [0.0, 0.0, 1.0]])


def _corner_rmse_from_homographies(h_gt_fwd: np.ndarray, h_est_inv: np.ndarray, h: int, w: int) -> float:
    """Measure residual corner error after applying ``h_est_inv`` to an IR warped by ``h_gt_fwd``.

    ``h_gt_fwd`` maps aligned coords -> perturbed IR coords (applied with normal
    ``warpPerspective`` / ``warpAffine``). ``h_est_inv`` is ECC's matrix mapping
    RGB (template) -> perturbed IR (input). For exact alignment,
    ``h_est_inv^{-1} @ h_gt_fwd == I``.
    """
    corners = np.array([[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]], dtype=np.float64)
    c_h = np.concatenate([corners, np.ones((4, 1), dtype=np.float64)], axis=1)
    try:
        comp = np.linalg.inv(h_est_inv) @ h_gt_fwd
    except np.linalg.LinAlgError:
        return float("inf")
    proj = (comp @ c_h.T).T
    if np.any(np.abs(proj[:, 2]) < 1e-6):
        return float("inf")
    pts = proj[:, :2] / proj[:, 2:3]
    err = np.linalg.norm(pts - corners, axis=1)
    return float(np.sqrt(np.mean(err * err)))


def _make_perturbed_ir(ir: np.ndarray, scenario: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray | None]:
    h, w = ir.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    if scenario == "large_translation":
        dx = float(rng.uniform(-35.0, 35.0))
        dy = float(rng.uniform(-25.0, 25.0))
        if abs(dx) < 10.0 and abs(dy) < 10.0:
            dx = 18.0 if dx >= 0 else -18.0
        m = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        pert = cv2.warpAffine(ir, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return pert, _to_3x3(m)

    if scenario == "fov_scale_rot_shift":
        scale = float(rng.uniform(0.90, 1.12))
        if abs(scale - 1.0) < 0.03:
            scale = 1.07
        angle = float(rng.uniform(-5.0, 5.0))
        dx = float(rng.uniform(-22.0, 22.0))
        dy = float(rng.uniform(-22.0, 22.0))
        m = cv2.getRotationMatrix2D((cx, cy), angle, scale).astype(np.float32)
        m[0, 2] += dx
        m[1, 2] += dy
        pert = cv2.warpAffine(ir, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return pert, _to_3x3(m)

    if scenario == "projective_homography":
        src = np.array([[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]], dtype=np.float32)
        jitter = rng.uniform(-14.0, 14.0, size=(4, 2)).astype(np.float32)
        shift = rng.uniform(-12.0, 12.0, size=(1, 2)).astype(np.float32)
        dst = src + jitter + shift
        hm = cv2.getPerspectiveTransform(src, dst)
        pert = cv2.warpPerspective(ir, hm, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return pert, hm.astype(np.float64)

    if scenario == "corrupted_ir_safety":
        if rng.random() < 0.5:
            return np.zeros_like(ir), None
        noise = rng.normal(128.0, 60.0, size=ir.shape).clip(0, 255).astype(ir.dtype)
        return noise, None

    raise ValueError(f"Unknown scenario: {scenario}")


def benchmark_dataset(img_dir: Path, max_images: int, imgsz: int, motion: str, seed: int = 42) -> dict:
    exts = {".tiff", ".tif", ".png", ".jpg", ".jpeg"}
    all_paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in exts)
    if not all_paths:
        raise FileNotFoundError(f"No images found in {img_dir}")
    idx = np.linspace(0, len(all_paths) - 1, min(max_images, len(all_paths)), dtype=int)
    sel = [all_paths[i] for i in idx]

    registrar = CoarseRGBTRegistrar(motion_model=motion)
    rng = np.random.default_rng(seed)
    scenarios = ["large_translation", "fov_scale_rot_shift", "projective_homography", "corrupted_ir_safety"]
    out = {
        "dataset_name": img_dir.parent.parent.name if img_dir.parent.name in {"val", "train"} else img_dir.name,
        "n_images": len(sel),
        "imgsz": imgsz,
        "motion_model": motion,
        "seed": seed,
        "scenarios": {},
    }

    for sc in scenarios:
        rmses_before, rmses_after = [], []
        nccs_before, nccs_after = [], []
        accepted_flags, times_ms = [], []
        for p in sel:
            rgb, ir = _load_rgb_ir(p, imgsz=imgsz)
            pert, h_gt = _make_perturbed_ir(ir, sc, rng)
            res = registrar.register(rgb, pert)
            nccs_before.append(res.ncc_before)
            nccs_after.append(res.ncc_after)
            accepted_flags.append(1.0 if res.accepted else 0.0)
            times_ms.append(res.elapsed_ms)
            if h_gt is not None:
                rmses_before.append(_corner_rmse_from_homographies(h_gt, np.eye(3), imgsz, imgsz))
                rmses_after.append(_corner_rmse_from_homographies(h_gt, _to_3x3(res.warp_matrix), imgsz, imgsz))

        row: dict = {
            "n_frames": len(sel),
            "accept_rate_pct": round(100.0 * float(np.mean(accepted_flags)), 1),
            "ncc_before_mean": round(float(np.mean(nccs_before)), 4),
            "ncc_after_mean": round(float(np.mean(nccs_after)), 4),
            "elapsed_ms_mean": round(float(np.mean(times_ms)), 2),
        }
        if rmses_before:
            rb = np.asarray(rmses_before, dtype=np.float64)
            ra = np.asarray(rmses_after, dtype=np.float64)
            finite = np.isfinite(ra)
            row.update(
                {
                    "rmse_before_mean_px": round(float(np.mean(rb)), 2),
                    "rmse_after_mean_px": round(float(np.mean(ra[finite])), 2) if finite.any() else None,
                    "rmse_after_median_px": round(float(np.median(ra[finite])), 2) if finite.any() else None,
                    "rmse_reduction_pct": round(100.0 * (1.0 - float(np.mean(ra[finite])) / max(float(np.mean(rb)), 1e-6)), 1)
                    if finite.any()
                    else 0.0,
                    "within_8px_before_pct": round(100.0 * float(np.mean(rb <= 8.0)), 1),
                    "within_8px_after_pct": round(100.0 * float(np.mean(ra <= 8.0)), 1),
                }
            )
        else:
            row["identity_fallback_pct"] = round(100.0 * (1.0 - float(np.mean(accepted_flags))), 1)
        out["scenarios"][sc] = row
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark CoarseRGBTRegistrar on real paired RGB-T images.")
    p.add_argument("--img-dir", type=Path, required=True)
    p.add_argument("--max-images", type=int, default=40)
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--motion", default="affine", choices=["translation", "euclidean", "affine", "homography"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args()

    res = benchmark_dataset(args.img_dir, args.max_images, args.imgsz, args.motion, seed=args.seed)
    print(json.dumps(res, indent=2))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
