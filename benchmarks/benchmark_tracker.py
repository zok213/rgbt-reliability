"""
Reproducible 20-Sequence Multi-Target Crossing RGB-T Tracking Benchmark.

Evaluates standard MOT metrics (MOTA, IDF1, IDSW, Fragmentations) comparing:
1. IoU-Only Baseline (ByteTrack-style: app_weight=0.0, unc disabled)
2. Unweighted Appearance Baseline (BoT-SORT-style: app_weight=0.35, unc disabled)
3. UncertaintyAwareRGBTTracker (app_weight=0.35, unc_r_scale=4.0, unc_ema_beta=3.0)

Simulates realistic crossing trajectories, bbox jitter, intermittent low-conf
detections, and periodic localized smoke/glare bursts that spike per-detection
uncertainty and corrupt appearance embeddings & bbox localization.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rgbt_core.tracker import UncertaintyAwareRGBTTracker, _iou_matrix, _linear_assign


def generate_sequence(seed: int, n_frames: int = 120, n_targets: int = 7, emb_dim: int = 16):
    rng = np.random.default_rng(seed)
    W, H = 640.0, 480.0

    # Unique clean appearance prototypes per target
    protos = rng.normal(size=(n_targets, emb_dim))
    protos /= np.linalg.norm(protos, axis=1, keepdims=True) + 1e-9

    # Targets cross near center of the frame
    starts = rng.uniform([40, 40], [W - 40, H - 40], size=(n_targets, 2))
    targets = np.array([W / 2, H / 2]) + rng.uniform(-90, 90, size=(n_targets, 2))
    vels = (targets - starts) / (n_frames * 0.5)
    sizes = rng.uniform([28, 36], [52, 68], size=(n_targets, 2))

    # Smoke/glare corruption window (simulates dense burst affecting left/center region)
    burst_start = int(rng.integers(25, 55))
    burst_end = burst_start + 35

    frames = []
    for t in range(n_frames):
        gt_ids, gt_boxes = [], []
        det_boxes, det_scores, det_uncs, det_embs = [], [], [], []
        in_burst = burst_start <= t < burst_end

        for tid in range(n_targets):
            cx, cy = starts[tid] + vels[tid] * t
            w, h = sizes[tid]
            box = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
            gt_ids.append(tid + 1)
            gt_boxes.append(box)

            # Intermittent miss rate (higher during smoke burst)
            miss_p = 0.14 if in_burst else 0.03
            if rng.random() < miss_p:
                continue

            # Spatially localized burst: targets in x < 420 suffer glare/smoke spikes
            corrupted = in_burst and (cx < 420.0)
            if corrupted:
                jitter = rng.normal(0.0, 14.0, size=4)
                score = float(rng.uniform(0.22, 0.72))
                unc = float(rng.uniform(0.85, 1.85))
                # Swap/corrupt appearance toward another target's prototype (classic ID switch trigger!)
                wrong_tid = (tid + 1) % n_targets
                emb = 0.20 * protos[tid] + 0.80 * protos[wrong_tid] + rng.normal(0.0, 0.25, size=emb_dim)
            else:
                jitter = rng.normal(0.0, 2.0, size=4)
                score = float(rng.uniform(0.55, 0.96))
                unc = float(rng.uniform(0.02, 0.14))
                emb = protos[tid] + rng.normal(0.0, 0.06, size=emb_dim)

            dbox = box + jitter
            if dbox[2] - dbox[0] < 6:
                dbox[2] = dbox[0] + 6
            if dbox[3] - dbox[1] < 6:
                dbox[3] = dbox[1] + 6
            emb /= np.linalg.norm(emb) + 1e-9

            det_boxes.append(dbox)
            det_scores.append(score)
            det_uncs.append(unc)
            det_embs.append(emb)

        frames.append(
            {
                "gt_ids": gt_ids,
                "gt_boxes": np.asarray(gt_boxes, dtype=np.float64),
                "det_boxes": np.asarray(det_boxes, dtype=np.float64).reshape(-1, 4),
                "det_scores": np.asarray(det_scores, dtype=np.float64),
                "det_uncs": np.asarray(det_uncs, dtype=np.float64),
                "det_embs": np.asarray(det_embs, dtype=np.float64).reshape(-1, emb_dim),
            }
        )
    return frames


def evaluate_tracker(cfg_kwargs: dict, sequences: list[list[dict]], iou_thr: float = 0.5) -> dict:
    total_gt = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_idsw = 0
    total_idtp = 0
    total_pred = 0

    for seq in sequences:
        tracker = UncertaintyAwareRGBTTracker(**cfg_kwargs)
        last_assigned: dict[int, int] = {}
        pair_counts: dict[tuple[int, int], int] = {}

        for fr in seq:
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

            total_gt += len(gt_ids)
            total_pred += len(pred_ids)

            if len(gt_boxes) == 0 or len(pred_boxes) == 0:
                total_fn += len(gt_ids)
                total_fp += len(pred_boxes)
                continue

            cost = 1.0 - _iou_matrix(gt_boxes, pred_boxes)
            matches, um_gt, um_pr = _linear_assign(cost, 1.0 - iou_thr)
            total_tp += len(matches)
            total_fn += len(um_gt)
            total_fp += len(um_pr)

            for gi, pi in matches:
                gid = gt_ids[gi]
                pid = pred_ids[pi]
                if gid in last_assigned and last_assigned[gid] != pid:
                    total_idsw += 1
                last_assigned[gid] = pid
                pair_counts[(gid, pid)] = pair_counts.get((gid, pid), 0) + 1

        # Greedy global ID matching for IDF1 approximation
        used_g, used_p = set(), set()
        for (gid, pid), cnt in sorted(pair_counts.items(), key=lambda kv: kv[1], reverse=True):
            if gid not in used_g and pid not in used_p:
                used_g.add(gid)
                used_p.add(pid)
                total_idtp += cnt

    mota = 1.0 - (total_fn + total_fp + total_idsw) / max(1, total_gt)
    idf1 = (2.0 * total_idtp) / max(1, total_gt + total_pred)
    return {
        "MOTA": round(float(mota), 4),
        "IDF1": round(float(idf1), 4),
        "IDSW": int(total_idsw),
        "FP": int(total_fp),
        "FN": int(total_fn),
        "GT_total": int(total_gt),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-seq", type=int, default=20)
    p.add_argument("--n-frames", type=int, default=120)
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args()

    seqs = [generate_sequence(seed=100 + i, n_frames=args.n_frames) for i in range(args.n_seq)]
    configs = {
        "iou_only_bytetrack_style": dict(high_thresh=0.45, low_thresh=0.15, app_weight=0.0, unc_r_scale=0.0, unc_ema_beta=0.0, unc_match_beta=0.0),
        "unweighted_appearance": dict(high_thresh=0.45, low_thresh=0.15, app_weight=0.35, unc_r_scale=0.0, unc_ema_beta=0.0, unc_match_beta=0.0),
        "uncertainty_aware_v1": dict(high_thresh=0.45, low_thresh=0.15, app_weight=0.35, unc_r_scale=4.0, unc_ema_beta=3.0, unc_match_beta=0.0),
        "uncertainty_aware_v2": dict(high_thresh=0.45, low_thresh=0.15, app_weight=0.35, unc_r_scale=4.0, unc_ema_beta=3.0, unc_match_beta=2.5),
    }
    res = {"n_sequences": args.n_seq, "n_frames_per_seq": args.n_frames, "trackers": {}}
    for name, kw in configs.items():
        m = evaluate_tracker(kw, seqs)
        res["trackers"][name] = m
        print(f"[{name:26s}] MOTA={m['MOTA']:.4f} | IDF1={m['IDF1']:.4f} | IDSW={m['IDSW']:3d} | FP={m['FP']:3d} | FN={m['FN']:3d}")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
