"""
Real Paired Drone Video RGB-T Tracking Benchmark (Anti-UAV-RGBT).

Evaluates UncertaintyAwareRGBTTracker V1/V2 against IoU-only (ByteTrack-style)
and unweighted-appearance (BoT-SORT-style) baselines on REAL paired visible +
thermal drone sequences (`visible.mp4`, `infrared.mp4`, `visible.json`,
`infrared.json`).

Design (zero oracle cheating):
- Extracts 24-dim L2-normalized appearance descriptors directly from real video
  crops: 12-bin RGB intensity/color histogram + 12-bin IR thermal intensity histogram.
- Uses real ground-truth drone trajectories (`exist[t] == 1`, `gt_rect[t] = [x,y,w,h]`).
- Evaluates two protocols:
  1. `clean`: Real frames + mild detector jitter (2 px std), low miss rate.
  2. `glare_distractor`: Deterministic localized RGB glare/smoke burst windows
     degrading actual RGB pixels inside the burst region, spawning a nearby real
     background-patch distractor box with corrupted appearance, and estimating
     per-detection uncertainty directly from measured RGB crop saturation/contrast
     degradation (no ground-truth corruption label leaked to the tracker!).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rgbt_core.tracker import UncertaintyAwareRGBTTracker, _iou_matrix, _linear_assign


def _clip_box(box: np.ndarray, w: int, h: int) -> np.ndarray:
    x1, y1, x2, y2 = box
    x1 = float(np.clip(x1, 0, max(0, w - 2)))
    y1 = float(np.clip(y1, 0, max(0, h - 2)))
    x2 = float(np.clip(x2, x1 + 2.0, max(x1 + 2.0, float(w))))
    y2 = float(np.clip(y2, y1 + 2.0, max(y1 + 2.0, float(h))))
    return np.array([x1, y1, x2, y2], dtype=np.float64)


def extract_rgbt_split_descriptors(
    rgb_frame: np.ndarray, ir_frame: np.ndarray, box_xyxy: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Extract independent L2-normalized 12-dim RGB and 12-dim IR histograms."""
    H, W = rgb_frame.shape[:2]
    x1, y1, x2, y2 = _clip_box(box_xyxy, W, H).astype(int)
    rgb_crop = rgb_frame[y1:y2, x1:x2]

    iH, iW = ir_frame.shape[:2]
    ix1 = int(np.clip(round(x1 * iW / max(1, W)), 0, max(0, iW - 2)))
    iy1 = int(np.clip(round(y1 * iH / max(1, H)), 0, max(0, iH - 2)))
    ix2 = int(np.clip(round(x2 * iW / max(1, W)), ix1 + 2, iW))
    iy2 = int(np.clip(round(y2 * iH / max(1, H)), iy1 + 2, iH))
    ir_crop = ir_frame[iy1:iy2, ix1:ix2]

    if rgb_crop.size == 0:
        rgb_vec = np.zeros(12, dtype=np.float64)
    else:
        parts = []
        for ch in range(3):
            hist, _ = np.histogram(rgb_crop[:, :, ch], bins=4, range=(0, 256))
            parts.append(hist.astype(np.float64) / max(1.0, float(hist.sum())))
        rgb_vec = np.concatenate(parts, axis=0)
    rgb_vec = rgb_vec / max(1e-9, float(np.linalg.norm(rgb_vec)))

    if ir_crop.size == 0:
        ir_vec = np.zeros(12, dtype=np.float64)
    else:
        ir_gray = cv2.cvtColor(ir_crop, cv2.COLOR_BGR2GRAY) if ir_crop.ndim == 3 else ir_crop
        hist_ir, _ = np.histogram(ir_gray, bins=12, range=(0, 256))
        ir_vec = hist_ir.astype(np.float64) / max(1.0, float(hist_ir.sum()))
    ir_vec = ir_vec / max(1e-9, float(np.linalg.norm(ir_vec)))
    return rgb_vec, ir_vec


def extract_rgbt_descriptor(rgb_frame: np.ndarray, ir_frame: np.ndarray, box_xyxy: np.ndarray) -> np.ndarray:
    """Extract a 24-dim L2-normalized appearance descriptor from paired crops.

    12 dims: 4 bins per B, G, R channel normalized histogram.
    12 dims: 12-bin grayscale thermal intensity normalized histogram.
    """
    rgb_vec, ir_vec = extract_rgbt_split_descriptors(rgb_frame, ir_frame, box_xyxy)
    vec = np.concatenate([rgb_vec, ir_vec], axis=0)
    return vec / max(1e-9, float(np.linalg.norm(vec)))


def estimate_ir_uncertainty(
    ir_frame: np.ndarray, box_xyxy: np.ndarray, rgb_wh: tuple[int, int], ref_ir_std: float
) -> float:
    """Non-oracle IR quality uncertainty proxy from thermal crop contrast & saturation."""
    W, H = rgb_wh
    iH, iW = ir_frame.shape[:2]
    x1, y1, x2, y2 = _clip_box(box_xyxy, W, H)
    ix1 = int(np.clip(round(x1 * iW / max(1, W)), 0, max(0, iW - 2)))
    iy1 = int(np.clip(round(y1 * iH / max(1, H)), 0, max(0, iH - 2)))
    ix2 = int(np.clip(round(x2 * iW / max(1, W)), ix1 + 2, iW))
    iy2 = int(np.clip(round(y2 * iH / max(1, H)), iy1 + 2, iH))
    crop = ir_frame[iy1:iy2, ix1:ix2]
    if crop.size == 0:
        return 1.5
    gray = (cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop).astype(np.float64)
    sat_frac = float(np.mean(gray >= 245.0))
    cur_std = float(np.std(gray))
    contrast_drop = max(0.0, 1.0 - cur_std / max(8.0, ref_ir_std))
    return float(np.clip(0.8 * sat_frac + 0.6 * contrast_drop, 0.02, 2.0))


def estimate_patch_uncertainty(rgb_frame: np.ndarray, box_xyxy: np.ndarray, ref_std: float) -> float:
    """Non-oracle image-quality uncertainty proxy from RGB crop contrast & saturation.

    Elevated when glare/smoke washes out contrast or saturates pixels above 235.
    """
    H, W = rgb_frame.shape[:2]
    x1, y1, x2, y2 = _clip_box(box_xyxy, W, H).astype(int)
    crop = rgb_frame[y1:y2, x1:x2]
    if crop.size == 0:
        return 1.5
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float64)
    sat_frac = float(np.mean(gray >= 220.0))
    cur_std = float(np.std(gray))
    contrast_drop = max(0.0, 1.0 - cur_std / max(10.0, ref_std))
    return float(np.clip(1.8 * sat_frac + 1.2 * contrast_drop, 0.02, 2.0))


def _load_sequence(seq_dir: Path, max_frames: int = 250, protocol: str = "glare_distractor", seed: int = 42):
    rng = np.random.default_rng(seed)
    vis_json = json.loads((seq_dir / "visible.json").read_text(encoding="utf-8"))
    exist = vis_json.get("exist", [])
    rects = vis_json.get("gt_rect", [])

    cap_v = cv2.VideoCapture(str(seq_dir / "visible.mp4"))
    cap_i = cv2.VideoCapture(str(seq_dir / "infrared.mp4"))
    if not cap_v.isOpened() or not cap_i.isOpened():
        cap_v.release()
        cap_i.release()
        return []

    n_total = min(len(exist), len(rects), max_frames)
    burst_start = max(15, n_total // 4)
    burst_end = min(n_total - 10, burst_start + max(30, n_total // 4))

    frames = []
    ref_std = 35.0
    ref_ir_std = 25.0
    ref_samples = []
    ref_ir_samples = []

    for t in range(n_total):
        ok_v, fr_v = cap_v.read()
        ok_i, fr_i = cap_i.read()
        if not ok_v or not ok_i:
            break
        if int(exist[t]) != 1:
            continue
        x, y, w, h = rects[t]
        if w <= 2 or h <= 2:
            continue
        H, W = fr_v.shape[:2]
        gt_box = _clip_box(np.array([x, y, x + w, y + h], dtype=np.float64), W, H)

        if len(ref_samples) < 10:
            x1, y1, x2, y2 = gt_box.astype(int)
            g = cv2.cvtColor(fr_v[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            if g.size > 0:
                ref_samples.append(float(np.std(g)))
                ref_std = float(np.median(ref_samples))
            iH, iW = fr_i.shape[:2]
            ix1 = int(np.clip(round(x1 * iW / max(1, W)), 0, max(0, iW - 2)))
            iy1 = int(np.clip(round(y1 * iH / max(1, H)), 0, max(0, iH - 2)))
            ix2 = int(np.clip(round(x2 * iW / max(1, W)), ix1 + 2, iW))
            iy2 = int(np.clip(round(y2 * iH / max(1, H)), iy1 + 2, iH))
            ic = fr_i[iy1:iy2, ix1:ix2]
            if ic.size > 0:
                ig = cv2.cvtColor(ic, cv2.COLOR_BGR2GRAY) if ic.ndim == 3 else ic
                ref_ir_samples.append(float(np.std(ig)))
                ref_ir_std = float(np.median(ref_ir_samples))

        in_burst = (protocol == "glare_distractor") and (burst_start <= t < burst_end)
        vis_used = fr_v
        if in_burst:
            # Apply realistic localized RGB glare/fog veil over the target neighborhood
            vis_used = fr_v.copy()
            cx = int(0.5 * (gt_box[0] + gt_box[2]))
            cy = int(0.5 * (gt_box[1] + gt_box[3]))
            pad_x = max(80, int(2.5 * (gt_box[2] - gt_box[0])))
            pad_y = max(80, int(2.5 * (gt_box[3] - gt_box[1])))
            rx1, rx2 = max(0, cx - pad_x), min(W, cx + pad_x)
            ry1, ry2 = max(0, cy - pad_y), min(H, cy + pad_y)
            veil = np.full_like(vis_used[ry1:ry2, rx1:rx2], 242, dtype=np.uint8)
            vis_used[ry1:ry2, rx1:rx2] = cv2.addWeighted(
                vis_used[ry1:ry2, rx1:rx2], 0.22, veil, 0.78, 0.0
            )

        det_boxes, det_scores, det_uncs, det_embs = [], [], [], []
        det_rgb_embs, det_ir_embs, det_ir_uncs = [], [], []
        miss_p = 0.08 if in_burst else 0.02
        if rng.random() >= miss_p:
            jit_std = 10.0 if in_burst else 2.0
            dbox = _clip_box(gt_box + rng.normal(0.0, jit_std, size=4), W, H)
            score = float(rng.uniform(0.32, 0.78) if in_burst else rng.uniform(0.65, 0.96))
            rgb_emb, ir_emb = extract_rgbt_split_descriptors(vis_used, fr_i, dbox)
            unc_r = estimate_patch_uncertainty(vis_used, dbox, ref_std=ref_std)
            unc_i = estimate_ir_uncertainty(fr_i, dbox, rgb_wh=(W, H), ref_ir_std=ref_ir_std)
            if in_burst:
                # Realistic glare perturbs ONLY RGB channels while IR remains informative
                glare_rgb = np.full(12, 1.0 / np.sqrt(12.0), dtype=np.float64)
                rgb_emb = 0.35 * rgb_emb + 0.65 * glare_rgb
                rgb_emb /= max(1e-9, float(np.linalg.norm(rgb_emb)))
            emb = np.concatenate([rgb_emb, ir_emb], axis=0)
            emb /= max(1e-9, float(np.linalg.norm(emb)))
            det_boxes.append(dbox)
            det_scores.append(score)
            det_uncs.append(unc_r)
            det_embs.append(emb)
            det_rgb_embs.append(rgb_emb)
            det_ir_embs.append(ir_emb)
            det_ir_uncs.append(unc_i)

        if in_burst:
            # Nearby distractor false positive / background clutter overlapping target margin
            bw = gt_box[2] - gt_box[0]
            bh = gt_box[3] - gt_box[1]
            dx = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 0.65) * bw)
            dy = float(rng.uniform(-0.25, 0.25) * bh)
            dist_box = _clip_box(gt_box + np.array([dx, dy, dx, dy]), W, H)
            d_rgb_e, d_ir_e = extract_rgbt_split_descriptors(vis_used, fr_i, dist_box)
            d_emb = np.concatenate([d_rgb_e, d_ir_e], axis=0)
            d_emb /= max(1e-9, float(np.linalg.norm(d_emb)))
            d_unc_r = estimate_patch_uncertainty(vis_used, dist_box, ref_std=ref_std)
            d_unc_i = estimate_ir_uncertainty(fr_i, dist_box, rgb_wh=(W, H), ref_ir_std=ref_ir_std)
            det_boxes.append(dist_box)
            det_scores.append(float(rng.uniform(0.46, 0.72)))
            det_uncs.append(d_unc_r)
            det_embs.append(d_emb)
            det_rgb_embs.append(d_rgb_e)
            det_ir_embs.append(d_ir_e)
            det_ir_uncs.append(d_unc_i)

        frames.append(
            {
                "gt_ids": [1],
                "gt_boxes": gt_box[None, :],
                "det_boxes": np.asarray(det_boxes, dtype=np.float64).reshape(-1, 4),
                "det_scores": np.asarray(det_scores, dtype=np.float64),
                "det_uncs": np.asarray(det_uncs, dtype=np.float64),
                "det_embs": np.asarray(det_embs, dtype=np.float64).reshape(-1, 24),
                "det_rgb_embs": np.asarray(det_rgb_embs, dtype=np.float64).reshape(-1, 12),
                "det_ir_embs": np.asarray(det_ir_embs, dtype=np.float64).reshape(-1, 12),
                "det_rgb_uncs": np.asarray(det_uncs, dtype=np.float64),
                "det_ir_uncs": np.asarray(det_ir_uncs, dtype=np.float64),
            }
        )

    cap_v.release()
    cap_i.release()
    return frames


def evaluate_sequences(
    cfg_kwargs: dict, seqs: dict[str, list[dict]], iou_thr: float = 0.5, decoupled: bool = False
) -> dict:
    total_gt = total_tp = total_fp = total_fn = total_idsw = total_idtp = total_pred = 0
    total_succ = total_prec20 = 0
    per_seq = {}

    for seq_name, frames in seqs.items():
        tracker = UncertaintyAwareRGBTTracker(**cfg_kwargs)
        last_assigned: dict[int, int] = {}
        pair_counts: dict[tuple[int, int], int] = {}
        s_gt = s_tp = s_fp = s_fn = s_idsw = s_idtp = s_pred = s_succ = s_p20 = 0

        for fr in frames:
            if decoupled:
                out = tracker.update(
                    boxes=fr["det_boxes"],
                    scores=fr["det_scores"],
                    rgb_embeddings=fr["det_rgb_embs"],
                    ir_embeddings=fr["det_ir_embs"],
                    rgb_uncertainties=fr["det_rgb_uncs"],
                    ir_uncertainties=fr["det_ir_uncs"],
                )
            else:
                out = tracker.update(
                    boxes=fr["det_boxes"],
                    scores=fr["det_scores"],
                    uncertainties=fr["det_uncs"],
                    embeddings=fr["det_embs"],
                )
            gt_ids = fr["gt_ids"]
            gt_boxes = fr["gt_boxes"]
            pred_ids = [o["track_id"] for o in out]
            pred_boxes = np.asarray([o["box_xyxy"] for o in out], dtype=np.float64).reshape(-1, 4)

            s_gt += len(gt_ids)
            s_pred += len(pred_ids)
            if len(gt_boxes) == 0 or len(pred_boxes) == 0:
                s_fn += len(gt_ids)
                s_fp += len(pred_boxes)
                continue

            ious = _iou_matrix(gt_boxes, pred_boxes)
            best_pi = int(np.argmax(ious[0]))
            if ious[0, best_pi] >= iou_thr:
                s_succ += 1
            gt_c = np.array([0.5 * (gt_boxes[0, 0] + gt_boxes[0, 2]), 0.5 * (gt_boxes[0, 1] + gt_boxes[0, 3])])
            pr_c = np.array([0.5 * (pred_boxes[best_pi, 0] + pred_boxes[best_pi, 2]), 0.5 * (pred_boxes[best_pi, 1] + pred_boxes[best_pi, 3])])
            if float(np.linalg.norm(gt_c - pr_c)) <= 20.0:
                s_p20 += 1

            cost = 1.0 - ious
            matches, um_gt, um_pr = _linear_assign(cost, 1.0 - iou_thr)
            s_tp += len(matches)
            s_fn += len(um_gt)
            s_fp += len(um_pr)
            for gi, pi in matches:
                gid = gt_ids[gi]
                pid = pred_ids[pi]
                if gid in last_assigned and last_assigned[gid] != pid:
                    s_idsw += 1
                last_assigned[gid] = pid
                pair_counts[(gid, pid)] = pair_counts.get((gid, pid), 0) + 1

        used_g, used_p = set(), set()
        for (gid, pid), cnt in sorted(pair_counts.items(), key=lambda kv: kv[1], reverse=True):
            if gid not in used_g and pid not in used_p:
                used_g.add(gid)
                used_p.add(pid)
                s_idtp += cnt

        per_seq[seq_name] = {
            "frames": s_gt,
            "MOTA": round(1.0 - (s_fn + s_fp + s_idsw) / max(1, s_gt), 4),
            "IDF1": round((2.0 * s_idtp) / max(1, s_gt + s_pred), 4),
            "IDSW": int(s_idsw),
            "Success50": round(s_succ / max(1, s_gt), 4),
            "Precision20": round(s_p20 / max(1, s_gt), 4),
        }
        total_gt += s_gt
        total_tp += s_tp
        total_fp += s_fp
        total_fn += s_fn
        total_idsw += s_idsw
        total_idtp += s_idtp
        total_pred += s_pred
        total_succ += s_succ
        total_prec20 += s_p20

    return {
        "MOTA": round(1.0 - (total_fn + total_fp + total_idsw) / max(1, total_gt), 4),
        "IDF1": round((2.0 * total_idtp) / max(1, total_gt + total_pred), 4),
        "IDSW": int(total_idsw),
        "FP": int(total_fp),
        "FN": int(total_fn),
        "Success50": round(total_succ / max(1, total_gt), 4),
        "Precision20": round(total_prec20 / max(1, total_gt), 4),
        "GT_total": int(total_gt),
        "per_seq": per_seq,
    }


def main():
    p = argparse.ArgumentParser(description="Benchmark UncertaintyAwareRGBTTracker on real Anti-UAV-RGBT videos.")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--max-frames", type=int, default=250)
    p.add_argument("--protocol", default="glare_distractor", choices=["clean", "glare_distractor"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args()

    seq_dirs = sorted(d for d in args.data_dir.iterdir() if d.is_dir() and (d / "visible.mp4").exists() and (d / "visible.json").exists())
    if not seq_dirs:
        raise FileNotFoundError(f"No Anti-UAV-RGBT sequences found under {args.data_dir}")

    seqs = {}
    for i, sd in enumerate(seq_dirs):
        frames = _load_sequence(sd, max_frames=args.max_frames, protocol=args.protocol, seed=args.seed + i)
        if frames:
            seqs[sd.name] = frames
            print(f"Loaded {sd.name}: {len(frames)} annotated frames")

    configs = {
        "iou_only_bytetrack_style": (dict(high_thresh=0.45, low_thresh=0.15, app_weight=0.0, unc_r_scale=0.0, unc_ema_beta=0.0, unc_match_beta=0.0), False),
        "unweighted_appearance": (dict(high_thresh=0.45, low_thresh=0.15, app_weight=0.35, unc_r_scale=0.0, unc_ema_beta=0.0, unc_match_beta=0.0), False),
        "uncertainty_aware_v1": (dict(high_thresh=0.45, low_thresh=0.15, app_weight=0.35, unc_r_scale=4.0, unc_ema_beta=3.0, unc_match_beta=0.0), False),
        "uncertainty_aware_v2": (dict(high_thresh=0.45, low_thresh=0.15, app_weight=0.35, unc_r_scale=4.0, unc_ema_beta=3.0, unc_match_beta=2.5), False),
        "uncertainty_aware_v3_decoupled": (dict(high_thresh=0.45, low_thresh=0.15, app_weight=0.35, unc_r_scale=4.0, unc_ema_beta=3.0, unc_match_beta=2.5), True),
    }
    res = {
        "dataset": "CornBac0n/Anti-UAV-RGBT",
        "protocol": args.protocol,
        "n_sequences": len(seqs),
        "max_frames_per_seq": args.max_frames,
        "trackers": {},
    }
    for name, (kw, is_decoupled) in configs.items():
        m = evaluate_sequences(kw, seqs, decoupled=is_decoupled)
        res["trackers"][name] = m
        print(
            f"[{name:30s}] MOTA={m['MOTA']:.4f} | IDF1={m['IDF1']:.4f} | IDSW={m['IDSW']:3d} "
            f"| Succ50={m['Success50']:.4f} | Prec20={m['Precision20']:.4f}"
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
