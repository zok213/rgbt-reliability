"""
YOLO26-aligned training components for RGB-T detection in rgbt-reliability:
- STALAssigner: Small-Target-Aware Label Assignment (boosts positive anchor
  coverage for tiny aerial objects).
- ProgE2EDetectLoss: Progressive Loss Balancing between one-to-many and
  one-to-one heads, supporting DFL-free (reg_max=1) end-to-end training.
- MuSGD: Hybrid Muon-inspired orthogonalized momentum (for 2D/4D weights) +
  momentum SGD (for 1D/bias/norm tensors).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import TaskAlignedAssigner


class STALAssigner(TaskAlignedAssigner):
    """
    Small-Target-Aware Label Assignment (STAL).

    Extends TaskAlignedAssigner so small ground-truth boxes (area < small_area_px2)
    receive a relaxed minimum spatial center-distance candidate mask, preventing
    tiny aerial targets (8-32 px) from being starved of positive gradients.
    """

    def __init__(
        self,
        topk: int = 13,
        num_classes: int = 80,
        alpha: float = 1.0,
        beta: float = 6.0,
        eps: float = 1e-9,
        small_area_px2: float = 32.0 * 32.0,
        min_radius_px: float = 12.0,
    ):
        super().__init__(topk=topk, num_classes=num_classes, alpha=alpha, beta=beta, eps=eps)
        self.small_area_px2 = float(small_area_px2)
        self.min_radius_px = float(min_radius_px)

    @staticmethod
    def _select_small_center_candidates(
        xy_centers: torch.Tensor,
        gt_bboxes: torch.Tensor,
        small_area_px2: float,
        min_radius_px: float,
    ) -> torch.Tensor:
        """Return (B, max_gt, N_anc) float mask admitting near-center anchors for small GTs."""
        n_boxes = gt_bboxes.shape[1]
        bs = gt_bboxes.shape[0]
        x1, y1, x2, y2 = gt_bboxes.chunk(4, dim=-1)  # (B, n_boxes, 1)
        w = (x2 - x1).clamp(min=0.0)
        h = (y2 - y1).clamp(min=0.0)
        area = w * h
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)

        is_small = (area > 0.0) & (area < small_area_px2)  # (B, n_boxes, 1)
        if not is_small.any():
            return torch.zeros((bs, n_boxes, xy_centers.shape[0]), device=gt_bboxes.device, dtype=gt_bboxes.dtype)

        anc_x = xy_centers[:, 0].view(1, 1, -1)
        anc_y = xy_centers[:, 1].view(1, 1, -1)
        dist_sq = (anc_x - cx).pow(2) + (anc_y - cy).pow(2)
        in_radius = (dist_sq <= (min_radius_px ** 2)) & is_small
        return in_radius.to(gt_bboxes.dtype)

    def get_pos_mask(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt):
        mask_in_gts = self.select_candidates_in_gts(anc_points, gt_bboxes)
        small_mask = self._select_small_center_candidates(
            anc_points, gt_bboxes, self.small_area_px2, self.min_radius_px
        )
        # Union preserves standard interior anchors AND guarantees coverage for tiny boxes
        expanded_in_gts = torch.clamp(mask_in_gts + small_mask, max=1.0)
        align_metric, overlaps = self.get_box_metrics(
            pd_scores, pd_bboxes, gt_labels, gt_bboxes, expanded_in_gts * mask_gt
        )
        mask_topk = self.select_topk_candidates(
            align_metric, topk_mask=mask_gt.expand(-1, -1, self.topk).bool()
        )
        mask_pos = mask_topk * expanded_in_gts * mask_gt
        return mask_pos, align_metric, overlaps


class ProgE2EDetectLoss:
    """
    Progressive End-to-End Detection Loss (ProgLoss + STAL) for dual-head
    DFL-free (reg_max=1) YOLO26-RGBT architectures.

    Progressively shifts emphasis from the dense one-to-many branch early in
    training to the NMS-free one-to-one branch late in training with constant
    sum ``w_o2m + w_o2o = 2.0``:
        w_o2m(p) = 1.4 - 0.8 * p   (1.4 -> 0.6)
        w_o2o(p) = 0.6 + 0.8 * p   (0.6 -> 1.4)
    where p = clamp(epoch / max_epochs, 0, 1).
    """

    def __init__(
        self,
        model,
        tal_topk_o2m: int = 10,
        tal_topk_o2o: int = 1,
        small_area_px2: float = 32.0 * 32.0,
        min_radius_px: float = 12.0,
    ):
        self.one2many = v8DetectionLoss(model, tal_topk=tal_topk_o2m)
        self.one2one = v8DetectionLoss(model, tal_topk=tal_topk_o2o)
        self.one2many.assigner = STALAssigner(
            topk=tal_topk_o2m,
            num_classes=self.one2many.nc,
            alpha=0.5,
            beta=6.0,
            small_area_px2=small_area_px2,
            min_radius_px=min_radius_px,
        )
        self.one2one.assigner = STALAssigner(
            topk=tal_topk_o2o,
            num_classes=self.one2one.nc,
            alpha=0.5,
            beta=6.0,
            small_area_px2=small_area_px2,
            min_radius_px=min_radius_px,
        )
        self.progress = 0.0
        self.w_o2m = 1.4
        self.w_o2o = 0.6

    def set_progress(self, progress: float) -> tuple[float, float]:
        p = float(max(0.0, min(1.0, progress)))
        self.progress = p
        # Constant sum w_o2m + w_o2o = 2.0 prevents artificial total-loss inflation
        self.w_o2m = 1.4 - 0.8 * p
        self.w_o2o = 0.6 + 0.8 * p
        return self.w_o2m, self.w_o2o

    def __call__(self, preds, batch):
        preds = preds[1] if isinstance(preds, tuple) else preds
        l_o2m, items_o2m = self.one2many(preds["one2many"], batch)
        l_o2o, items_o2o = self.one2one(preds["one2one"], batch)
        total = self.w_o2m * l_o2m + self.w_o2o * l_o2o
        items = self.w_o2m * items_o2m + self.w_o2o * items_o2o
        return total, items


@torch.no_grad()
def _newton_schulz_ortho(mat: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Fast approximate matrix orthogonalization via Newton-Schulz iterations."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    orig_dtype = mat.dtype
    X = mat.float()
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.t()
        transposed = True
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.t()
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.t()
    return X.to(orig_dtype)


class MuSGD(torch.optim.Optimizer):
    """
    Hybrid Muon-inspired + SGD optimizer (MuSGD) for lightweight & end-to-end
    YOLO26-RGBT backbones.

    - 2D/4D weight matrices (Conv/Linear kernels): momentum + Newton-Schulz
      orthogonalized update direction scaled by sqrt(max(1, rows / cols)).
    - 1D/bias/norm tensors: standard momentum SGD with weight decay.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-2,
        momentum: float = 0.9,
        weight_decay: float = 5e-4,
        muon_ratio: float = 0.5,
        ns_steps: int = 5,
        nesterov: bool = True,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            muon_ratio=muon_ratio,
            ns_steps=ns_steps,
            nesterov=nesterov,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            mom = group["momentum"]
            wd = group["weight_decay"]
            muon_ratio = group["muon_ratio"]
            ns_steps = group["ns_steps"]
            nesterov = group["nesterov"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if wd != 0.0:
                    g = g.add(p, alpha=wd)

                state = self.state[p]
                buf = state.get("momentum_buffer")
                if buf is None:
                    buf = state["momentum_buffer"] = torch.clone(g).detach()
                else:
                    buf.mul_(mom).add_(g)

                update = g.add(buf, alpha=mom) if nesterov else buf

                if p.ndim >= 2 and min(p.shape[0], p.numel() // p.shape[0]) >= 2 and muon_ratio > 0.0:
                    mat = update.reshape(p.shape[0], -1)
                    ortho = _newton_schulz_ortho(mat, steps=ns_steps)
                    # Norm-preserving orthogonalization: matches standard SGD step scale
                    ortho = ortho * (update.norm() / (ortho.norm() + 1e-8))
                    ortho = ortho.reshape(p.shape)
                    blended = (1.0 - muon_ratio) * update + muon_ratio * ortho
                    p.add_(blended, alpha=-lr)
                else:
                    p.add_(update, alpha=-lr)

        return loss
