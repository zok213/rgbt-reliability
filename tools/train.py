"""
Portable PyTorch Trainer & Robustness Evaluator for RGB-T Detection
(`yolo11n-concat`, `yolo11n-v3`, `yolo26n-v4`, `yolo26s-v4`, `yolo26n-v4-6c`).

Supports standard 4-channel TIFF/PNG RGB-T YOLO datasets (e.g. M3FD_RGBT,
LLVIP_RGBT, or custom paired folders) and reports real measured:
- Clean validation mAP@50, mAP@50:95, Precision, Recall
- Shifted (+6 px IR) + localized noise/glare corrupted validation mAP@50
- RGB-dropout validation mAP@50
- Eval-time Corruption-Detection AUROC (spatial uncertainty separation)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "YOLOv11-RGBT"))

from rgbt_core.gate_supervision import GatedDetectionLoss
from ultralytics.nn.modules.block import (
    ConcatDropout,
    GatedSpatialFusion_V3,
    GatedSpatialFusion_V4,
    GatedSpatialFusion_V5,
)
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.ops import non_max_suppression
from ultralytics.utils.yolo26_components import MuSGD, ProgE2EDetectLoss

VARIANT_CONFIGS = {
    "yolo11n-concat": ("YOLOv11-RGBT/ultralytics/cfg/models/11-RGBT/yolo11-RGBT-midfusion.yaml", "n", 4),
    "yolo11n-v3": ("YOLOv11-RGBT/ultralytics/cfg/models/11-RGBT/yolo11x-RGBT-gated-v3.yaml", "n", 4),
    "yolo11n-v5": ("YOLOv11-RGBT/ultralytics/cfg/models/11-RGBT/yolo11-RGBT-v5.yaml", "n", 4),
    "yolo26n-concat": ("YOLOv11-RGBT/ultralytics/cfg/models/26/yolo26-RGBT-concat.yaml", "n", 4),
    "yolo26n-concat-dropout": ("YOLOv11-RGBT/ultralytics/cfg/models/26/yolo26-RGBT-concat-dropout.yaml", "n", 4),
    "yolo26n-v4": ("YOLOv11-RGBT/ultralytics/cfg/models/26/yolo26-RGBT-v4.yaml", "n", 4),
    "yolo26n-v5": ("YOLOv11-RGBT/ultralytics/cfg/models/26/yolo26-RGBT-v5.yaml", "n", 4),
    "yolo26s-v4": ("YOLOv11-RGBT/ultralytics/cfg/models/26/yolo26-RGBT-v4.yaml", "s", 4),
    "yolo26n-v4-6c": ("YOLOv11-RGBT/ultralytics/cfg/models/26/yolo26-RGBT-v4-6c.yaml", "n", 6),
}


def load_rgbt_image(path: Path, target_ch: int = 4, imgsz: int = 512) -> np.ndarray:
    """Load 4ch TIFF/PNG (or 3ch fallback) and return float32 CHW in [0, 1]."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    if img.ndim == 2:
        img = np.stack([img, img, img, img], axis=-1)
    elif img.shape[2] == 3:
        # Grayscale duplicate as 4th channel if image is only 3ch
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[:, :, None]
        img = np.concatenate([img[:, :, ::-1], gray], axis=-1)
    elif img.shape[2] >= 4:
        # OpenCV reads BGR(A) -> convert first 3 to RGB, keep 4th as IR
        rgb = img[:, :, :3][:, :, ::-1]
        ir = img[:, :, 3:4]
        img = np.concatenate([rgb, ir], axis=-1)

    if img.dtype == np.uint16:
        img = img.astype(np.float32) / 65535.0
    else:
        img = img.astype(np.float32) / 255.0

    img = cv2.resize(img, (imgsz, imgsz), interpolation=cv2.INTER_AREA)
    if target_ch == 6:
        ir_rep = np.repeat(img[:, :, 3:4], 3, axis=2)
        img = np.concatenate([img[:, :, :3], ir_rep], axis=2)
    else:
        img = img[:, :, :4]
    return np.ascontiguousarray(img.transpose(2, 0, 1))


def _load_rgbt_uint8_hwc(path: Path, target_ch: int = 4, imgsz: int = 512) -> np.ndarray:
    """Load 4ch TIFF/PNG (or 3ch fallback) as resized uint8 HWC for compact RAM caching."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    if img.ndim == 2:
        img = np.stack([img, img, img, img], axis=-1)
    elif img.shape[2] == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[:, :, None]
        img = np.concatenate([img[:, :, ::-1], gray], axis=-1)
    elif img.shape[2] >= 4:
        rgb = img[:, :, :3][:, :, ::-1]
        ir = img[:, :, 3:4]
        img = np.concatenate([rgb, ir], axis=-1)

    if img.dtype == np.uint16:
        img = (img >> 8).astype(np.uint8)
    elif img.dtype != np.uint8:
        arr = img.astype(np.float32)
        if float(arr.max()) <= 1.5:
            arr = arr * 255.0
        img = np.clip(arr, 0.0, 255.0).astype(np.uint8)

    img = cv2.resize(img, (imgsz, imgsz), interpolation=cv2.INTER_AREA)
    if target_ch == 6:
        ir_rep = np.repeat(img[:, :, 3:4], 3, axis=2)
        img = np.concatenate([img[:, :, :3], ir_rep], axis=2)
    else:
        img = img[:, :, :4]
    return np.ascontiguousarray(img)


class RGBTYoloDataset(Dataset):
    def __init__(
        self,
        img_dir: Path,
        lbl_dir: Path,
        ch: int = 4,
        imgsz: int = 512,
        augment: bool = False,
        cache_ram: bool = False,
    ):
        exts = {".tiff", ".tif", ".png", ".jpg", ".jpeg"}
        self.img_paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in exts)
        self.lbl_dir = lbl_dir
        self.ch = ch
        self.imgsz = imgsz
        self.augment = augment
        self.cache_ram = bool(cache_ram)
        self._img_cache: list[np.ndarray] | None = None
        self._lbl_cache: list[np.ndarray] | None = None
        if self.cache_ram:
            self._img_cache = [_load_rgbt_uint8_hwc(p, target_ch=ch, imgsz=imgsz) for p in self.img_paths]
            self._lbl_cache = [self._read_labels(p) for p in self.img_paths]
            print(f"[RGBTYoloDataset] Cached {len(self._img_cache)} images ({imgsz}px, uint8 HWC) in RAM.")

    def _read_labels(self, ip: Path) -> np.ndarray:
        lp = self.lbl_dir / f"{ip.stem}.txt"
        labels = []
        if lp.exists():
            for line in lp.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = float(parts[0])
                    cx, cy, w, h = map(float, parts[1:5])
                    if w > 0.002 and h > 0.002:
                        labels.append([cls_id, cx, cy, w, h])
        return np.array(labels, dtype=np.float32) if labels else np.zeros((0, 5), dtype=np.float32)

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        if self._img_cache is not None and self._lbl_cache is not None:
            x = self._img_cache[idx].astype(np.float32) / 255.0
            x = np.ascontiguousarray(x.transpose(2, 0, 1))
            lbl_arr = self._lbl_cache[idx].copy()
        else:
            ip = self.img_paths[idx]
            x = load_rgbt_image(ip, target_ch=self.ch, imgsz=self.imgsz)
            lbl_arr = self._read_labels(ip)

        if self.augment and np.random.rand() < 0.5:
            x = np.ascontiguousarray(x[:, :, ::-1])
            if len(lbl_arr):
                lbl_arr[:, 1] = 1.0 - lbl_arr[:, 1]

        return torch.from_numpy(x), torch.from_numpy(lbl_arr)


def collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    b_idx, b_cls, b_box = [], [], []
    for i, (_, lbl) in enumerate(batch):
        if lbl.shape[0] > 0:
            b_idx.append(torch.full((lbl.shape[0],), float(i)))
            b_cls.append(lbl[:, 0:1])
            b_box.append(lbl[:, 1:5])
    if b_idx:
        out_idx = torch.cat(b_idx)
        out_cls = torch.cat(b_cls)
        out_box = torch.cat(b_box)
    else:
        out_idx = torch.zeros((0,), dtype=torch.float32)
        out_cls = torch.zeros((0, 1), dtype=torch.float32)
        out_box = torch.zeros((0, 4), dtype=torch.float32)
    return {"img": imgs, "batch_idx": out_idx, "cls": out_cls, "bboxes": out_box}


def box_iou_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ax1, ay1, ax2, ay2 = np.split(a[:, None, :], 4, axis=-1)
    bx1, by1, bx2, by2 = np.split(b[None, :, :], 4, axis=-1)
    iw = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    ih = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    inter = iw * ih
    aa = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    ab = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    return (inter / np.maximum(1e-9, aa + ab - inter)).squeeze(-1)


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    r = np.asarray(recalls, dtype=np.float64)
    p = np.asarray(precisions, dtype=np.float64)
    if r.size == 0 or p.size == 0:
        return 0.0
    env = np.flip(np.maximum.accumulate(np.flip(p)))
    x = np.linspace(0.0, 1.0, 101)
    idx = np.searchsorted(r, x, side="left")
    q = np.zeros_like(x)
    valid = idx < env.size
    q[valid] = env[idx[valid]]
    return float(np.mean(q))


def evaluate_map(preds_per_img: list[np.ndarray], gts_per_img: list[np.ndarray], nc: int) -> dict:
    """Compute COCO-style mAP@50, mAP@50:95, Precision, Recall."""
    iou_thrs = np.linspace(0.50, 0.95, 10)
    aps = np.zeros((nc, len(iou_thrs)), dtype=np.float64)
    has_cls = np.zeros(nc, dtype=bool)
    tp50_total, fp50_total, gt_total = 0, 0, 0

    for c in range(nc):
        all_det = []
        gt_by_img = {}
        n_gt = 0
        for img_i, (pr, gt) in enumerate(zip(preds_per_img, gts_per_img)):
            g_c = gt[gt[:, 0] == c][:, 1:5] if len(gt) else np.zeros((0, 4), dtype=np.float32)
            gt_by_img[img_i] = g_c
            n_gt += len(g_c)
            if len(pr):
                p_c = pr[pr[:, 5] == c]
                for row in p_c:
                    all_det.append((float(row[4]), img_i, row[:4]))
        if n_gt == 0:
            continue
        has_cls[c] = True
        gt_total += n_gt
        all_det.sort(key=lambda t: t[0], reverse=True)
        if not all_det:
            continue

        for ti, thr in enumerate(iou_thrs):
            matched = {k: np.zeros(len(v), dtype=bool) for k, v in gt_by_img.items()}
            tp = np.zeros(len(all_det), dtype=np.float64)
            fp = np.zeros(len(all_det), dtype=np.float64)
            for di, (_, img_i, box) in enumerate(all_det):
                g_c = gt_by_img[img_i]
                if len(g_c) == 0:
                    fp[di] = 1.0
                    continue
                ious = box_iou_np(box[None, :], g_c)[0]
                best_j = int(np.argmax(ious))
                if ious[best_j] >= thr and not matched[img_i][best_j]:
                    matched[img_i][best_j] = True
                    tp[di] = 1.0
                else:
                    fp[di] = 1.0
            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            rec = tp_cum / max(n_gt, 1)
            prec = tp_cum / np.maximum(1e-9, tp_cum + fp_cum)
            aps[c, ti] = compute_ap(rec, prec)
            if ti == 0:
                tp50_total += int(tp.sum())
                fp50_total += int(fp.sum())

    if not has_cls.any():
        return {"mAP50": 0.0, "mAP50_95": 0.0, "precision": 0.0, "recall": 0.0}
    return {
        "mAP50": round(float(aps[has_cls, 0].mean()), 4),
        "mAP50_95": round(float(aps[has_cls].mean()), 4),
        "precision": round(float(tp50_total / max(1, tp50_total + fp50_total)), 4),
        "recall": round(float(tp50_total / max(1, gt_total)), 4),
    }


def fast_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0 or np.allclose(scores, scores[0]):
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        for idx in range(len(counts)):
            if counts[idx] > 1:
                m = inv == idx
                ranks[m] = ranks[m].mean()
    return float((ranks[labels == 1].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


@torch.no_grad()
def run_eval(
    model,
    loader,
    device,
    nc: int,
    imgsz: int,
    mode: str = "clean",
    conf_thr: float = 0.05,
    force_o2m: bool = False,
) -> dict:
    model.eval()
    head = model.model[-1]
    orig_end2end = bool(getattr(head, "end2end", False))
    use_end2end = orig_end2end and (not force_o2m)
    preds_all, gts_all = [], []
    u_scores_all, u_labels_all = [], []
    flow_errs_px: list[float] = []
    shift_sy, shift_sx = (4, 6) if mode in {"shift_only", "corrupt_shift"} else (0, 0)

    try:
        if orig_end2end and force_o2m:
            head.end2end = False
        for batch in loader:
            imgs = batch["img"].to(device)
            B, C, H, W = imgs.shape

            if mode == "glare_only":
                noise = torch.randn_like(imgs[:, :3, :, W // 2 :]) * 0.45
                imgs[:, :3, :, W // 2 :] = (imgs[:, :3, :, W // 2 :] + noise).clamp(0.0, 1.0)
            elif mode == "shift_only":
                imgs[:, 3:] = torch.roll(imgs[:, 3:], shifts=(shift_sy, shift_sx), dims=(2, 3))
            elif mode == "corrupt_shift":
                imgs[:, 3:] = torch.roll(imgs[:, 3:], shifts=(shift_sy, shift_sx), dims=(2, 3))
                noise = torch.randn_like(imgs[:, :3, :, W // 2 :]) * 0.45
                imgs[:, :3, :, W // 2 :] = (imgs[:, :3, :, W // 2 :] + noise).clamp(0.0, 1.0)
            elif mode == "drop_rgb":
                imgs[:, :3] = 0.0

            out = model(imgs)
            if use_end2end:
                dets = out[0] if isinstance(out, tuple) else out
                for bi in range(B):
                    row = dets[bi].cpu().numpy()
                    keep = row[row[:, 4] >= conf_thr]
                    preds_all.append(keep)
            else:
                raw = out[0] if isinstance(out, tuple) else out
                nms_out = non_max_suppression(raw, conf_thres=conf_thr, iou_thres=0.5, max_det=100)
                for bi in range(B):
                    preds_all.append(nms_out[bi].cpu().numpy())

            if mode in {"glare_only", "corrupt_shift"}:
                for m in model.modules():
                    if isinstance(m, (GatedSpatialFusion_V4, GatedSpatialFusion_V5)) and getattr(m, "active_unc_maps", None) is not None:
                        um = m.active_unc_maps[:, 0:1].cpu().numpy()  # (B, 1, fh, fw)
                        fh, fw = um.shape[-2:]
                        lbl = np.zeros_like(um)
                        lbl[:, :, :, fw // 2 :] = 1.0
                        u_scores_all.append(um.reshape(-1))
                        u_labels_all.append(lbl.reshape(-1))
                        break

            if mode in {"shift_only", "corrupt_shift"}:
                for m in model.modules():
                    if isinstance(m, (GatedSpatialFusion_V4, GatedSpatialFusion_V5)) and getattr(m, "active_flow", None) is not None:
                        fl = m.active_flow.detach().float()
                        pred_dx = fl[:, 0] * (W * 0.5)
                        pred_dy = fl[:, 1] * (H * 0.5)
                        err = 0.5 * ((pred_dx - float(shift_sx)).abs().mean() + (pred_dy - float(shift_sy)).abs().mean())
                        flow_errs_px.append(float(err.item()))

            # Build GT xyxy in pixel coords
            b_idx = batch["batch_idx"].numpy()
            b_cls = batch["cls"].numpy()
            b_box = batch["bboxes"].numpy()
            for bi in range(B):
                mask = b_idx == bi
                if mask.any():
                    c_i = b_cls[mask]
                    cx, cy, bw, bh = np.split(b_box[mask] * imgsz, 4, axis=-1)
                    x1, y1 = cx - 0.5 * bw, cy - 0.5 * bh
                    x2, y2 = cx + 0.5 * bw, cy + 0.5 * bh
                    gts_all.append(np.concatenate([c_i, x1, y1, x2, y2], axis=-1))
                else:
                    gts_all.append(np.zeros((0, 5), dtype=np.float32))
    finally:
        if orig_end2end and force_o2m:
            head.end2end = True

    metrics = evaluate_map(preds_all, gts_all, nc=nc)
    if mode in {"glare_only", "corrupt_shift"}:
        if u_scores_all:
            metrics["corruption_auroc"] = round(fast_auroc(np.concatenate(u_scores_all), np.concatenate(u_labels_all)), 4)
        else:
            metrics["corruption_auroc"] = 0.5
    if mode in {"shift_only", "corrupt_shift"}:
        metrics["shift_flow_mae_px"] = round(float(np.mean(flow_errs_px)), 4) if flow_errs_px else None
    return metrics


def load_pretrained_dual_stream(model: DetectionModel, ckpt_path: Path, variant: str) -> dict:
    """Transfer single-stream RGB pretrained backbone weights (e.g. yolo11n.pt)
    into both RGB and IR streams of a dual-stream RGB-T model.

    For 1-channel IR stems, averages the 3-channel RGB stem kernel across the input
    channel dimension (``src.mean(dim=1, keepdim=True)``) to preserve spatial edge
    filters cleanly.
    """
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        src_obj = ckpt["model"]
        src_sd = src_obj.float().state_dict() if hasattr(src_obj, "state_dict") else src_obj
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        src_sd = ckpt["state_dict"]
    else:
        src_sd = ckpt

    if variant.startswith("yolo11"):
        n_layers = 9  # src 0..8 -> rgb 2..10, ir 12..20
        rgb_off, ir_off = 2, 12
    else:
        n_layers = 11  # src 0..10 -> rgb 2..12, ir 14..24
        rgb_off, ir_off = 2, 14

    dst_sd = model.state_dict()
    ir_stem_key = f"model.{ir_off}.conv.weight"
    loaded_tensors = 0
    loaded_params = 0

    for k, src_t in src_sd.items():
        if not k.startswith("model."):
            continue
        parts = k.split(".", 2)
        if len(parts) < 3 or not parts[1].isdigit():
            continue
        src_idx = int(parts[1])
        if src_idx >= n_layers:
            continue
        suffix = parts[2]
        for off in (rgb_off, ir_off):
            dst_k = f"model.{src_idx + off}.{suffix}"
            if dst_k not in dst_sd:
                continue
            dst_t = dst_sd[dst_k]
            if dst_t.shape == src_t.shape:
                dst_sd[dst_k] = src_t.to(device=dst_t.device, dtype=dst_t.dtype)
                loaded_tensors += 1
                loaded_params += int(dst_t.numel())
            elif (
                dst_k == ir_stem_key
                and src_t.ndim == 4
                and dst_t.ndim == 4
                and src_t.shape[1] == 3
                and dst_t.shape[1] == 1
                and src_t.shape[0] == dst_t.shape[0]
                and src_t.shape[2:] == dst_t.shape[2:]
            ):
                dst_sd[dst_k] = src_t.mean(dim=1, keepdim=True).to(device=dst_t.device, dtype=dst_t.dtype)
                loaded_tensors += 1
                loaded_params += int(dst_t.numel())

    model.load_state_dict(dst_sd, strict=True)
    total_params = sum(p.numel() for p in model.parameters())
    stats = {
        "loaded_tensors": loaded_tensors,
        "loaded_params": loaded_params,
        "total_params": total_params,
        "pct_loaded": round(100.0 * loaded_params / max(1, total_params), 2),
    }
    print(
        f"[{variant}] pretrained transfer from {ckpt_path.name}: "
        f"{loaded_tensors} tensors, {loaded_params:,}/{total_params:,} params ({stats['pct_loaded']}%)"
    )
    return stats


def set_fusion_dropout(model: nn.Module, p: float) -> None:
    """Update modality dropout probability on all GatedSpatialFusion V3/V4/V5 and ConcatDropout layers."""
    for m in model.modules():
        if isinstance(m, (GatedSpatialFusion_V3, GatedSpatialFusion_V4, GatedSpatialFusion_V5, ConcatDropout)):
            m.dropout_prob = float(p)


def compute_align_weight(
    epoch: int,
    total_epochs: int,
    base_weight: float,
    schedule: str = "cosine",
    min_ratio: float = 0.05,
    hold_frac: float = 0.20,
) -> float:
    """Compute epoch-scheduled self-supervised registration loss weight (L_align).

    - ``constant`` returns ``base_weight`` for all epochs.
    - ``cosine`` holds ``base_weight`` for the first ``hold_frac`` of training
      so ``flow_conv`` locks onto sub-pixel shifts, then cosine-decays to
      ``base_weight * min_ratio`` so later epochs recover Clean/Drop-RGB mAP.
    """
    if base_weight <= 0.0 or schedule == "constant":
        return float(base_weight)
    p = epoch / max(total_epochs - 1, 1)
    if p <= hold_frac:
        return float(base_weight)
    q = (p - hold_frac) / max(1.0 - hold_frac, 1e-8)
    factor = min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * q))
    return float(base_weight * factor)


def build_model(variant: str, nc: int, device: str) -> DetectionModel:
    rel_yaml, scale, ch = VARIANT_CONFIGS[variant]
    d = yaml.safe_load((ROOT / rel_yaml).read_text(encoding="utf-8"))
    d["scale"] = scale
    d["ch"] = ch
    model = DetectionModel(d, ch=ch, nc=nc, verbose=False).to(device)
    model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    for m in model.modules():
        if isinstance(m, (GatedSpatialFusion_V3, GatedSpatialFusion_V4, GatedSpatialFusion_V5)):
            m.export_gates = True
    return model


def main():
    p = argparse.ArgumentParser(description="Train and evaluate RGB-T YOLO models.")
    p.add_argument("--variant", default="yolo26n-v4", choices=list(VARIANT_CONFIGS.keys()))
    p.add_argument("--train-images", type=Path, required=True)
    p.add_argument("--train-labels", type=Path, required=True)
    p.add_argument("--val-images", type=Path, required=True)
    p.add_argument("--val-labels", type=Path, required=True)
    p.add_argument("--nc", type=int, default=6)
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--optimizer", default="adamw", choices=["musgd", "adamw"])
    p.add_argument("--corrupt-aug", action="store_true", default=True)
    p.add_argument("--no-corrupt-aug", dest="corrupt_aug", action="store_false")
    p.add_argument("--pretrained", type=Path, default=None, help="Path to single-stream RGB pretrained checkpoint (e.g. yolo11n.pt).")
    p.add_argument("--target-dropout", type=float, default=0.15, help="Target modality dropout probability on fusion layers.")
    p.add_argument("--dropout-warmup", action="store_true", default=False, help="Ramp fusion modality dropout linearly from 0 to --target-dropout over first 35%% epochs.")
    p.add_argument("--gate-loss-weight", type=float, default=0.02, help="Auxiliary illumination gate loss weight.")
    p.add_argument("--shift-range", type=int, default=4, help="Max synthetic IR pixel shift [-range, +range] during corrupt_aug.")
    p.add_argument("--align-loss-weight", type=float, default=0.0, help="Self-supervised cross-modal registration loss weight (L_align) on flow_conv.")
    p.add_argument("--align-schedule", default="cosine", choices=["constant", "cosine"], help="Schedule for L_align loss weight across epochs.")
    p.add_argument("--align-min-ratio", type=float, default=0.05, help="Final ratio of base L_align weight under cosine decay.")
    p.add_argument("--align-hold-frac", type=float, default=0.20, help="Initial fraction of epochs holding full L_align weight before cosine decay.")
    p.add_argument("--workers", type=int, default=0, help="DataLoader num_workers.")
    p.add_argument("--cache-ram", action="store_true", default=False, help="Preload resized uint8 HWC images into RAM for faster multi-epoch training.")
    p.add_argument("--amp", action="store_true", default=False, help="Enable CUDA FP16 AMP forward with FP32 loss/BCE computation.")
    p.add_argument("--eval-interval", type=int, default=5, help="Run clean validation every N epochs (always evaluates half and final epochs).")
    p.add_argument("--out-dir", type=Path, default=Path("runs/rgbt_exp"))
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = bool(args.amp and device == "cuda")
    _, _, ch = VARIANT_CONFIGS[args.variant]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tr_ds = RGBTYoloDataset(args.train_images, args.train_labels, ch=ch, imgsz=args.imgsz, augment=True, cache_ram=args.cache_ram)
    va_ds = RGBTYoloDataset(args.val_images, args.val_labels, ch=ch, imgsz=args.imgsz, augment=False, cache_ram=args.cache_ram)
    pin = device == "cuda"
    tr_loader = DataLoader(tr_ds, batch_size=args.batch, shuffle=True, collate_fn=collate_fn, num_workers=args.workers, pin_memory=pin, drop_last=False)
    va_loader = DataLoader(va_ds, batch_size=args.batch, shuffle=False, collate_fn=collate_fn, num_workers=args.workers, pin_memory=pin)

    model = build_model(args.variant, nc=args.nc, device=device)
    pretrained_stats = None
    if args.pretrained is not None:
        pretrained_stats = load_pretrained_dual_stream(model, args.pretrained, args.variant)
    if not args.dropout_warmup:
        set_fusion_dropout(model, args.target_dropout)
    total_params = sum(p.numel() for p in model.parameters())
    is_e2e = bool(getattr(model.model[-1], "end2end", False))

    if is_e2e:
        base_crit = ProgE2EDetectLoss(model)
        crit = GatedDetectionLoss(model, base_crit, gate_loss_weight=args.gate_loss_weight, unc_reg_weight=0.005, flow_tv_weight=0.005)
    else:
        base_crit = model.init_criterion()
        crit = GatedDetectionLoss(model, base_crit, gate_loss_weight=args.gate_loss_weight, unc_reg_weight=0.005, flow_tv_weight=0.005)

    if args.optimizer == "musgd" and is_e2e:
        opt = MuSGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4, muon_ratio=0.5, ns_steps=3)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.perf_counter()
    best_map = -1.0
    history = []
    warmup_end_ep = max(1, int(0.35 * args.epochs))
    for epoch in range(args.epochs):
        if args.dropout_warmup:
            frac = min(1.0, epoch / float(warmup_end_ep))
            set_fusion_dropout(model, args.target_dropout * frac)
        if is_e2e:
            base_crit.set_progress(epoch / max(args.epochs - 1, 1))
        # Warmup (2 epochs) + Cosine decay
        if epoch < 2:
            cur_lr = args.lr * (epoch + 1) / 2.0
        else:
            prog = (epoch - 2) / max(args.epochs - 2, 1)
            cur_lr = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = cur_lr

        cur_align_w = compute_align_weight(
            epoch=epoch,
            total_epochs=args.epochs,
            base_weight=args.align_loss_weight,
            schedule=args.align_schedule,
            min_ratio=args.align_min_ratio,
            hold_frac=args.align_hold_frac,
        )
        model.train()
        ep_loss = 0.0
        n_steps = 0
        for batch in tr_loader:
            if batch["bboxes"].shape[0] == 0:
                continue
            imgs = batch["img"].to(device)
            B_cur, _, H_cur, W_cur = imgs.shape
            corrupt_mask = None
            sy, sx = 0, 0
            aug_prob = 0.50 if args.align_loss_weight > 0.0 else 0.35
            if args.corrupt_aug and np.random.rand() < aug_prob:
                # Identical perturbation across all variants for fair comparison:
                # localized half-frame noise/glare on RGB + bounded IR shift
                imgs = imgs.clone()
                sy = int(np.random.randint(-args.shift_range, args.shift_range + 1))
                sx = int(np.random.randint(-args.shift_range, args.shift_range + 1))
                imgs[:, 3:] = torch.roll(imgs[:, 3:], shifts=(sy, sx), dims=(2, 3))
                corrupt_mask = torch.zeros((B_cur, 1, H_cur, W_cur), device=device)
                if np.random.rand() < 0.5:
                    imgs[:, :3, :, W_cur // 2 :] = (imgs[:, :3, :, W_cur // 2 :] + torch.randn_like(imgs[:, :3, :, W_cur // 2 :]) * 0.4).clamp(0.0, 1.0)
                    corrupt_mask[:, :, :, W_cur // 2 :] = 1.0
                else:
                    imgs[:, :3, :, : W_cur // 2] = (imgs[:, :3, :, : W_cur // 2] + torch.randn_like(imgs[:, :3, :, : W_cur // 2]) * 0.4).clamp(0.0, 1.0)
                    corrupt_mask[:, :, :, : W_cur // 2] = 1.0
            batch["img"] = imgs
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                preds = model(imgs)
            # Compute auxiliary uncertainty, L_align (incl. BCE), and detection loss in FP32 for AMP safety
            with torch.amp.autocast("cuda", enabled=False):
                extra_u = torch.zeros((), device=device)
                n_u = 0
                extra_align = torch.zeros((), device=device)
                n_align = 0
                if corrupt_mask is not None:
                    for m in model.modules():
                        if isinstance(m, (GatedSpatialFusion_V4, GatedSpatialFusion_V5)) and getattr(m, "active_log_vars", None) is not None:
                            lv_r = m.active_log_vars[:, 0:1].float()
                            cm = F.interpolate(corrupt_mask, size=lv_r.shape[-2:], mode="nearest")
                            u_tgt = torch.where(cm > 0.5, torch.full_like(lv_r, 2.0), torch.full_like(lv_r, -1.0))
                            extra_u = extra_u + F.mse_loss(lv_r, u_tgt)
                            n_u += 1
                if args.align_loss_weight > 0.0:
                    tgt_dx = 2.0 * float(sx) / float(W_cur)
                    tgt_dy = 2.0 * float(sy) / float(H_cur)
                    for m in model.modules():
                        if isinstance(m, (GatedSpatialFusion_V4, GatedSpatialFusion_V5)) and getattr(m, "active_flow", None) is not None:
                            fl = m.active_flow.float()
                            l_flow = (
                                F.smooth_l1_loss(fl[:, 0:1], torch.full_like(fl[:, 0:1], tgt_dx))
                                + F.smooth_l1_loss(fl[:, 1:2], torch.full_like(fl[:, 1:2], tgt_dy))
                            )
                            l_rel = torch.zeros((), device=device)
                            rel = getattr(m, "active_reliability", None)
                            if (abs(sx) + abs(sy) > 0) and rel is not None:
                                rel_f = rel.float().clamp(1e-5, 1.0 - 1e-5)
                                l_rel = F.binary_cross_entropy(rel_f, torch.ones_like(rel_f))
                            extra_align = extra_align + (l_flow + 0.05 * l_rel)
                            n_align += 1
                if isinstance(preds, dict):
                    preds_fp32 = {k: [t.float() for t in v] if isinstance(v, (list, tuple)) else v.float() for k, v in preds.items()}
                elif isinstance(preds, (list, tuple)):
                    preds_fp32 = [t.float() if torch.is_tensor(t) else t for t in preds]
                else:
                    preds_fp32 = preds.float()
                loss, _ = crit(preds_fp32, batch)
                if n_u > 0:
                    loss = loss + 0.25 * (extra_u / n_u)
                if n_align > 0:
                    loss = loss + cur_align_w * (extra_align / n_align)
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            ep_loss += float(loss.item())
            n_steps += 1

        mean_loss = ep_loss / max(1, n_steps)
        row = {
            "epoch": epoch + 1,
            "loss": round(mean_loss, 4),
            "lr": round(cur_lr, 6),
            "align_w": round(cur_align_w, 4),
        }
        eval_every = max(1, int(args.eval_interval))
        if (epoch + 1) in {args.epochs, max(1, args.epochs // 2)} or (epoch + 1) % eval_every == 0:
            m_clean = run_eval(model, va_loader, device, args.nc, args.imgsz, mode="clean")
            row["val_mAP50"] = m_clean["mAP50"]
            row["val_mAP50_95"] = m_clean["mAP50_95"]
            if m_clean["mAP50"] >= best_map:
                best_map = m_clean["mAP50"]
                torch.save(model.state_dict(), str(args.out_dir / "best.pt"))
        history.append(row)
        print(f"[{args.variant}] ep {epoch+1:2d}/{args.epochs} loss={mean_loss:.4f} lr={cur_lr:.5f}" + (f" mAP50={row['val_mAP50']:.4f}" if "val_mAP50" in row else ""))

    if (args.out_dir / "best.pt").exists():
        model.load_state_dict(torch.load(str(args.out_dir / "best.pt"), map_location=device, weights_only=True))

    clean_res = run_eval(model, va_loader, device, args.nc, args.imgsz, mode="clean")
    clean_o2m_res = run_eval(model, va_loader, device, args.nc, args.imgsz, mode="clean", force_o2m=True) if is_e2e else None
    glare_res = run_eval(model, va_loader, device, args.nc, args.imgsz, mode="glare_only")
    shift_res = run_eval(model, va_loader, device, args.nc, args.imgsz, mode="shift_only")
    corrupt_res = run_eval(model, va_loader, device, args.nc, args.imgsz, mode="corrupt_shift")
    drop_res = run_eval(model, va_loader, device, args.nc, args.imgsz, mode="drop_rgb")

    summary = {
        "variant": args.variant,
        "total_params": total_params,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "train_samples": len(tr_ds),
        "val_samples": len(va_ds),
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "seed": args.seed,
        "optimizer": args.optimizer if is_e2e else "adamw",
        "pretrained": args.pretrained.name if args.pretrained is not None else None,
        "pretrained_stats": pretrained_stats,
        "dropout_warmup": args.dropout_warmup,
        "target_dropout": args.target_dropout,
        "gate_loss_weight": args.gate_loss_weight,
        "shift_range": args.shift_range,
        "align_loss_weight": args.align_loss_weight,
        "align_schedule": args.align_schedule,
        "align_min_ratio": args.align_min_ratio,
        "align_hold_frac": args.align_hold_frac,
        "amp": use_amp,
        "cache_ram": args.cache_ram,
        "workers": args.workers,
        "eval_interval": args.eval_interval,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "clean": clean_res,
        "clean_o2m": clean_o2m_res,
        "glare_only": glare_res,
        "shift_only": shift_res,
        "corrupt_shift": corrupt_res,
        "drop_rgb": drop_res,
        "history": history,
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
