"""
Uncertainty-Aware RGB-T Online Multi-Object Tracker (rgbt_tracker.py).

Inspired by Ultralytics Tracker (arXiv:2612.14102v2), tailored for dual-modal
RGB-Thermal detection pipelines emitting per-detection uncertainty scores
(e.g., from GatedSpatialFusion_V4 spatial aleatoric variance maps).

Design:
- Constant-velocity Kalman filter [cx, cy, w, h, vx, vy, vw, vh] with
  measurement noise R scaled by (1 + unc_r_scale * det_uncertainty).
- Two-stage ByteTrack-style association (high-confidence first, then
  low-confidence recovery) combining IoU and cosine appearance similarity.
- Uncertainty-gated appearance EMA: when a detection has elevated modality
  uncertainty (e.g. smoke/glare spike), the track's appearance prototype update
  rate shrinks to prevent poisoning identity embeddings.
- Zero heavy dependencies: pure NumPy (uses scipy.optimize.linear_sum_assignment
  when installed, with a deterministic greedy fallback otherwise).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment as _hungarian
except Exception:  # pragma: no cover
    _hungarian = None


def _xyxy_to_cxcywh(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box
    return np.array(
        [0.5 * (x1 + x2), 0.5 * (y1 + y2), max(1e-3, x2 - x1), max(1e-3, y2 - y1)],
        dtype=np.float64,
    )


def _cxcywh_to_xyxy(state: np.ndarray) -> np.ndarray:
    cx, cy, w, h = state[:4]
    return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float64)


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    ax1, ay1, ax2, ay2 = np.split(boxes_a[:, None, :], 4, axis=-1)
    bx1, by1, bx2, by2 = np.split(boxes_b[None, :, :], 4, axis=-1)
    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = np.maximum(1e-9, area_a + area_b - inter)
    return (inter / union).squeeze(-1)


def _cosine_dist_matrix(embs_a: np.ndarray, embs_b: np.ndarray) -> np.ndarray:
    a = embs_a / np.maximum(1e-9, np.linalg.norm(embs_a, axis=1, keepdims=True))
    b = embs_b / np.maximum(1e-9, np.linalg.norm(embs_b, axis=1, keepdims=True))
    sim = np.clip(a @ b.T, -1.0, 1.0)
    return 1.0 - sim


def _linear_assign(cost: np.ndarray, max_cost: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))

    matches: list[tuple[int, int]] = []
    if _hungarian is not None:
        r_idx, c_idx = _hungarian(cost)
        used_r, used_c = set(), set()
        for r, c in zip(r_idx, c_idx):
            if cost[r, c] <= max_cost:
                matches.append((int(r), int(c)))
                used_r.add(int(r))
                used_c.add(int(c))
    else:  # pragma: no cover
        used_r, used_c = set(), set()
        flat = [(cost[r, c], r, c) for r in range(n_rows) for c in range(n_cols) if cost[r, c] <= max_cost]
        flat.sort(key=lambda t: t[0])
        for _, r, c in flat:
            if r not in used_r and c not in used_c:
                matches.append((r, c))
                used_r.add(r)
                used_c.add(c)

    unmatched_r = [r for r in range(n_rows) if r not in used_r]
    unmatched_c = [c for c in range(n_cols) if c not in used_c]
    return matches, unmatched_r, unmatched_c


@dataclass
class _Track:
    track_id: int
    x: np.ndarray  # [cx, cy, w, h, vx, vy, vw, vh]
    P: np.ndarray  # (8, 8) covariance
    score: float
    cls_id: int
    uncertainty: float = 0.0
    embedding: Optional[np.ndarray] = None
    rgb_embedding: Optional[np.ndarray] = None
    ir_embedding: Optional[np.ndarray] = None
    age: int = 1
    hits: int = 1
    time_since_update: int = 0
    last_alpha: float = 0.0
    last_alpha_rgb: float = 0.0
    last_alpha_ir: float = 0.0
    history: list[np.ndarray] = field(default_factory=list)

    @property
    def box_xyxy(self) -> np.ndarray:
        return _cxcywh_to_xyxy(self.x)


class UncertaintyAwareRGBTTracker:
    """
    Two-stage online tracker with uncertainty-scaled Kalman updates and
    uncertainty-gated appearance prototype EMA.
    """

    def __init__(
        self,
        high_thresh: float = 0.45,
        low_thresh: float = 0.15,
        max_age: int = 30,
        min_hits: int = 1,
        iou_cost_thresh: float = 0.70,
        app_weight: float = 0.35,
        unc_r_scale: float = 4.0,
        base_ema_alpha: float = 0.35,
        unc_ema_beta: float = 3.0,
        unc_match_beta: float = 2.5,
    ):
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_cost_thresh = iou_cost_thresh
        self.app_weight = app_weight
        self.unc_r_scale = unc_r_scale
        self.base_ema_alpha = base_ema_alpha
        self.unc_ema_beta = unc_ema_beta
        self.unc_match_beta = unc_match_beta

        self._next_id = 1
        self.tracks: list[_Track] = []

        # Constant-velocity transition & observation matrices
        self._F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self._F[i, i + 4] = 1.0
        self._H = np.zeros((4, 8), dtype=np.float64)
        self._H[:4, :4] = np.eye(4, dtype=np.float64)
        self._Q = np.diag([1.0, 1.0, 1.0, 1.0, 0.25, 0.25, 0.25, 0.25]).astype(np.float64)
        self._R_base = np.diag([4.0, 4.0, 9.0, 9.0]).astype(np.float64)

    def _predict_track(self, t: _Track) -> None:
        t.x = self._F @ t.x
        t.x[2] = max(1e-3, t.x[2])
        t.x[3] = max(1e-3, t.x[3])
        t.P = self._F @ t.P @ self._F.T + self._Q
        t.age += 1
        t.time_since_update += 1

    def _update_track(
        self,
        t: _Track,
        box_xyxy: np.ndarray,
        score: float,
        cls_id: int,
        unc: float,
        emb: Optional[np.ndarray],
        rgb_emb: Optional[np.ndarray] = None,
        ir_emb: Optional[np.ndarray] = None,
        rgb_unc: Optional[float] = None,
        ir_unc: Optional[float] = None,
    ) -> None:
        z = _xyxy_to_cxcywh(box_xyxy)
        decoupled = rgb_emb is not None and ir_emb is not None
        if decoupled:
            u_r = max(0.0, float(unc if rgb_unc is None else rgb_unc))
            u_i = max(0.0, float(unc if ir_unc is None else ir_unc))
            # Exact parallel-sensor harmonic precision: clean IR prevents sluggish
            # Kalman drift during RGB-only glare/smoke bursts.
            u_joint = (u_r * u_i) / (u_r + u_i + 1e-6)
            unc_clamped = max(0.0, float(u_joint))
        else:
            u_r = u_i = 0.0
            unc_clamped = max(0.0, float(unc))
        R = self._R_base * (1.0 + self.unc_r_scale * unc_clamped)
        y = z - self._H @ t.x
        S = self._H @ t.P @ self._H.T + R
        K = t.P @ self._H.T @ np.linalg.inv(S)
        t.x = t.x + K @ y
        t.x[2] = max(1e-3, t.x[2])
        t.x[3] = max(1e-3, t.x[3])
        I = np.eye(8, dtype=np.float64)
        t.P = (I - K @ self._H) @ t.P

        t.score = float(score)
        t.cls_id = int(cls_id)
        t.uncertainty = unc_clamped
        t.hits += 1
        t.time_since_update = 0

        if emb is not None:
            e_norm = emb.astype(np.float64)
            e_norm = e_norm / max(1e-9, float(np.linalg.norm(e_norm)))
            alpha = self.base_ema_alpha * float(np.exp(-self.unc_ema_beta * unc_clamped))
            t.last_alpha = alpha
            if t.embedding is None:
                t.embedding = e_norm
                t.last_alpha = 1.0
            else:
                updated = (1.0 - alpha) * t.embedding + alpha * e_norm
                t.embedding = updated / max(1e-9, float(np.linalg.norm(updated)))

        if decoupled:
            er = rgb_emb.astype(np.float64)
            er = er / max(1e-9, float(np.linalg.norm(er)))
            ei = ir_emb.astype(np.float64)
            ei = ei / max(1e-9, float(np.linalg.norm(ei)))
            a_r = self.base_ema_alpha * float(np.exp(-self.unc_ema_beta * u_r))
            a_i = self.base_ema_alpha * float(np.exp(-self.unc_ema_beta * u_i))
            t.last_alpha_rgb = a_r
            t.last_alpha_ir = a_i
            if t.rgb_embedding is None:
                t.rgb_embedding = er
                t.last_alpha_rgb = 1.0
            else:
                ur = (1.0 - a_r) * t.rgb_embedding + a_r * er
                t.rgb_embedding = ur / max(1e-9, float(np.linalg.norm(ur)))
            if t.ir_embedding is None:
                t.ir_embedding = ei
                t.last_alpha_ir = 1.0
            else:
                ui = (1.0 - a_i) * t.ir_embedding + a_i * ei
                t.ir_embedding = ui / max(1e-9, float(np.linalg.norm(ui)))

    def _spawn_track(
        self,
        box_xyxy: np.ndarray,
        score: float,
        cls_id: int,
        unc: float,
        emb: Optional[np.ndarray],
        rgb_emb: Optional[np.ndarray] = None,
        ir_emb: Optional[np.ndarray] = None,
    ) -> None:
        z = _xyxy_to_cxcywh(box_xyxy)
        x = np.zeros(8, dtype=np.float64)
        x[:4] = z
        P = np.diag([10.0, 10.0, 10.0, 10.0, 25.0, 25.0, 25.0, 25.0]).astype(np.float64)
        e_norm = None
        if emb is not None:
            e_norm = emb.astype(np.float64)
            e_norm = e_norm / max(1e-9, float(np.linalg.norm(e_norm)))
        r_norm = None
        if rgb_emb is not None:
            r_norm = rgb_emb.astype(np.float64)
            r_norm = r_norm / max(1e-9, float(np.linalg.norm(r_norm)))
        i_norm = None
        if ir_emb is not None:
            i_norm = ir_emb.astype(np.float64)
            i_norm = i_norm / max(1e-9, float(np.linalg.norm(i_norm)))
        self.tracks.append(
            _Track(
                track_id=self._next_id,
                x=x,
                P=P,
                score=float(score),
                cls_id=int(cls_id),
                uncertainty=max(0.0, float(unc)),
                embedding=e_norm,
                rgb_embedding=r_norm,
                ir_embedding=i_norm,
            )
        )
        self._next_id += 1

    def _build_cost(
        self,
        track_indices: list[int],
        boxes: np.ndarray,
        embeddings: Optional[np.ndarray],
        use_app: bool,
        det_uncs: Optional[np.ndarray] = None,
        rgb_embeddings: Optional[np.ndarray] = None,
        ir_embeddings: Optional[np.ndarray] = None,
        rgb_uncs: Optional[np.ndarray] = None,
        ir_uncs: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        t_boxes = np.stack([self.tracks[i].box_xyxy for i in track_indices], axis=0)
        iou_cost = 1.0 - _iou_matrix(t_boxes, boxes)
        if not use_app:
            return iou_cost

        # V3 Modality-Decoupled Bayesian Precision Matching
        if rgb_embeddings is not None and ir_embeddings is not None:
            has_split = all(
                self.tracks[i].rgb_embedding is not None and self.tracks[i].ir_embedding is not None
                for i in track_indices
            )
            if has_split:
                t_rgb = np.stack([self.tracks[i].rgb_embedding for i in track_indices], axis=0)
                t_ir = np.stack([self.tracks[i].ir_embedding for i in track_indices], axis=0)
                d_rgb = _cosine_dist_matrix(t_rgb, rgb_embeddings)
                d_ir = _cosine_dist_matrix(t_ir, ir_embeddings)
                ur = np.zeros(len(boxes), dtype=np.float64) if rgb_uncs is None else np.maximum(0.0, rgb_uncs)
                ui = np.zeros(len(boxes), dtype=np.float64) if ir_uncs is None else np.maximum(0.0, ir_uncs)
                r_rgb = np.exp(-self.unc_match_beta * ur)[None, :]
                r_ir = np.exp(-self.unc_match_beta * ui)[None, :]
                d_app = (r_rgb * d_rgb + r_ir * d_ir) / (r_rgb + r_ir + 1e-9)
                eff_w = self.app_weight * np.maximum(r_rgb, r_ir)
                return (1.0 - eff_w) * iou_cost + eff_w * d_app

        if embeddings is None:
            return iou_cost

        has_all_emb = all(self.tracks[i].embedding is not None for i in track_indices)
        if not has_all_emb:
            return iou_cost

        t_embs = np.stack([self.tracks[i].embedding for i in track_indices], axis=0)
        app_cost = _cosine_dist_matrix(t_embs, embeddings)
        if det_uncs is not None and self.unc_match_beta > 0.0:
            eff_w = (self.app_weight * np.exp(-self.unc_match_beta * np.maximum(0.0, det_uncs)))[None, :]
        else:
            eff_w = self.app_weight
        return (1.0 - eff_w) * iou_cost + eff_w * app_cost

    def update(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        cls_ids: Optional[np.ndarray] = None,
        uncertainties: Optional[np.ndarray] = None,
        embeddings: Optional[np.ndarray] = None,
        rgb_embeddings: Optional[np.ndarray] = None,
        ir_embeddings: Optional[np.ndarray] = None,
        rgb_uncertainties: Optional[np.ndarray] = None,
        ir_uncertainties: Optional[np.ndarray] = None,
    ) -> list[dict]:
        """
        Update tracker with detections from the current frame.

        Supports legacy single-embedding/scalar-uncertainty mode (V1/V2) and
        modality-decoupled RGB/IR mode (V3) when ``rgb_embeddings`` and
        ``ir_embeddings`` are provided.
        """
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        n = len(boxes)
        cls_ids = np.zeros(n, dtype=np.int64) if cls_ids is None else np.asarray(cls_ids, dtype=np.int64)
        uncertainties = (
            np.zeros(n, dtype=np.float64)
            if uncertainties is None
            else np.asarray(uncertainties, dtype=np.float64)
        )
        embs = None if embeddings is None else np.asarray(embeddings, dtype=np.float64)
        r_embs = None if rgb_embeddings is None else np.asarray(rgb_embeddings, dtype=np.float64)
        i_embs = None if ir_embeddings is None else np.asarray(ir_embeddings, dtype=np.float64)
        r_uncs = None if rgb_uncertainties is None else np.asarray(rgb_uncertainties, dtype=np.float64)
        i_uncs = None if ir_uncertainties is None else np.asarray(ir_uncertainties, dtype=np.float64)
        decoupled = r_embs is not None and i_embs is not None

        for t in self.tracks:
            self._predict_track(t)

        high_mask = scores >= self.high_thresh
        low_mask = (scores >= self.low_thresh) & (~high_mask)
        high_idx = np.where(high_mask)[0]
        low_idx = np.where(low_mask)[0]

        all_track_idx = list(range(len(self.tracks)))
        unmatched_tracks = all_track_idx

        # Stage 1: High-confidence detections (IoU + optional uncertainty-gated appearance)
        if len(all_track_idx) > 0 and len(high_idx) > 0:
            cost_hi = self._build_cost(
                all_track_idx,
                boxes[high_idx],
                None if embs is None else embs[high_idx],
                use_app=True,
                det_uncs=uncertainties[high_idx],
                rgb_embeddings=None if r_embs is None else r_embs[high_idx],
                ir_embeddings=None if i_embs is None else i_embs[high_idx],
                rgb_uncs=None if r_uncs is None else r_uncs[high_idx],
                ir_uncs=None if i_uncs is None else i_uncs[high_idx],
            )
            matches_hi, unmatched_t_local, unmatched_d_local = _linear_assign(cost_hi, self.iou_cost_thresh)
            for ti_l, di_l in matches_hi:
                t = self.tracks[all_track_idx[ti_l]]
                di = int(high_idx[di_l])
                self._update_track(
                    t,
                    boxes[di],
                    scores[di],
                    cls_ids[di],
                    uncertainties[di],
                    None if embs is None else embs[di],
                    rgb_emb=None if r_embs is None else r_embs[di],
                    ir_emb=None if i_embs is None else i_embs[di],
                    rgb_unc=None if r_uncs is None else float(r_uncs[di]),
                    ir_unc=None if i_uncs is None else float(i_uncs[di]),
                )
            unmatched_tracks = [all_track_idx[ti_l] for ti_l in unmatched_t_local]
            unmatched_high = [int(high_idx[di_l]) for di_l in unmatched_d_local]
        else:
            unmatched_high = [int(i) for i in high_idx]

        # Stage 2: Recover suppressed/low-confidence detections via IoU only
        if len(unmatched_tracks) > 0 and len(low_idx) > 0:
            cost_lo = self._build_cost(unmatched_tracks, boxes[low_idx], None, use_app=False)
            matches_lo, unmatched_t_local, _ = _linear_assign(cost_lo, self.iou_cost_thresh)
            for ti_l, di_l in matches_lo:
                t = self.tracks[unmatched_tracks[ti_l]]
                di = int(low_idx[di_l])
                self._update_track(
                    t,
                    boxes[di],
                    scores[di],
                    cls_ids[di],
                    uncertainties[di],
                    None if embs is None else embs[di],
                    rgb_emb=None if r_embs is None else r_embs[di],
                    ir_emb=None if i_embs is None else i_embs[di],
                    rgb_unc=None if r_uncs is None else float(r_uncs[di]),
                    ir_unc=None if i_uncs is None else float(i_uncs[di]),
                )
            unmatched_tracks = [unmatched_tracks[ti_l] for ti_l in unmatched_t_local]

        # Spawn new tracks for unmatched high-confidence detections
        for di in unmatched_high:
            self._spawn_track(
                boxes[di],
                scores[di],
                cls_ids[di],
                uncertainties[di],
                None if embs is None else embs[di],
                rgb_emb=None if r_embs is None else r_embs[di],
                ir_emb=None if i_embs is None else i_embs[di],
            )

        # Prune stale tracks
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        outputs = []
        for t in self.tracks:
            if t.time_since_update == 0 and t.hits >= self.min_hits:
                rec = {
                    "track_id": t.track_id,
                    "box_xyxy": t.box_xyxy.copy(),
                    "score": t.score,
                    "cls_id": t.cls_id,
                    "uncertainty": t.uncertainty,
                    "last_alpha": t.last_alpha,
                }
                if decoupled:
                    rec["last_alpha_rgb"] = t.last_alpha_rgb
                    rec["last_alpha_ir"] = t.last_alpha_ir
                outputs.append(rec)
        return outputs
