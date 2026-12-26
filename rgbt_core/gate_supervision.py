import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedDetectionLoss(nn.Module):
    """
    Wrapper around Ultralytics detection losses (v8DetectionLoss, E2EDetectLoss,
    ProgE2EDetectLoss) adding auxiliary supervision for GatedSpatialFusion_V3,
    GatedSpatialFusion_V4, and GatedSpatialFusion_V5 layers:

    1. Illumination-aware gate supervision (spatial for V4, global mean for V3).
    2. Calibrated heteroscedastic & modality-dropout uncertainty loss:
       - Dropped modality streams (active_drop_mask == 1) are supervised toward
         high log-variance (+2.0).
       - Active modality streams (active_drop_mask == 0) combine a mild
         heteroscedastic residual consistency term with an L2 prior toward -1.0.
    3. Flow total-variation smoothness regularization (when residual flow is active).
    4. Graph safety: always clears active_* buffers in ``finally`` so EMA
       ``deepcopy`` never retains computation graphs.
    """

    def __init__(
        self,
        model,
        original_loss,
        gate_loss_weight: float = 0.05,
        unc_reg_weight: float = 0.01,
        flow_tv_weight: float = 0.01,
    ):
        super().__init__()
        self.model = model
        self.original_loss = original_loss
        self.gate_loss_weight = gate_loss_weight
        self.unc_reg_weight = unc_reg_weight
        self.flow_tv_weight = flow_tv_weight

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            orig = self.__dict__.get("original_loss") or self._modules.get("original_loss")
            if orig is not None and name not in (
                "original_loss",
                "model",
                "gate_loss_weight",
                "unc_reg_weight",
                "flow_tv_weight",
            ):
                return getattr(orig, name)
            raise

    @staticmethod
    def _rgb_targets(rgb_imgs: torch.Tensor, H: int, W: int, dtype):
        r, g, b = rgb_imgs[:, 0:1], rgb_imgs[:, 1:2], rgb_imgs[:, 2:3]
        luma = F.adaptive_avg_pool2d((0.299 * r + 0.587 * g + 0.114 * b).float(), (H, W)).to(dtype=dtype)
        target_rgb = torch.clamp(luma, 0.05, 0.9)
        target_ir = torch.clamp(1.0 - luma * 0.5, 0.5, 1.0)
        t_sum = target_rgb + target_ir + 1e-6
        return target_rgb / t_sum, target_ir / t_sum

    @staticmethod
    def _flow_tv(flow: torch.Tensor) -> torch.Tensor:
        dx = (flow[:, :, :, 1:] - flow[:, :, :, :-1]).abs().mean()
        dy = (flow[:, :, 1:, :] - flow[:, :, :-1, :]).abs().mean()
        return dx + dy

    def _calibrated_unc_loss(self, m, gw, lv, dm, dtype) -> torch.Tensor:
        B, _, H, W = lv.shape
        device = lv.device
        lv_f = lv.float()
        # Local spatial deviation proxy (detached) reflecting local gate disagreement
        if gw is not None:
            g_local = F.avg_pool2d(gw.detach().float(), kernel_size=3, stride=1, padding=1)
            res_sq = (gw.detach().float() - g_local).pow(2)
        else:
            res_sq = torch.zeros_like(lv_f)

        drop_m = (
            dm.to(device=device, dtype=torch.float32).view(B, 2, 1, 1).expand(B, 2, H, W)
            if dm is not None
            else torch.zeros_like(lv_f)
        )
        active_m = 1.0 - drop_m

        # Dropped modalities -> high uncertainty (+2.0)
        l_drop = ((lv_f - 2.0).pow(2) * drop_m).sum() / drop_m.sum().clamp(min=1.0)
        # Active modalities -> heteroscedastic consistency + mild prior toward -1.0
        hetero = 0.5 * (torch.exp(-lv_f) * res_sq + lv_f)
        prior = (lv_f + 1.0).pow(2)
        l_active = ((hetero + 0.1 * prior) * active_m).sum() / active_m.sum().clamp(min=1.0)
        return (l_drop + l_active).to(dtype=dtype)

    def __call__(self, preds, batch):
        loss, loss_items = self.original_loss(preds, batch)

        imgs = batch["img"]
        if imgs.shape[1] < 3:
            return loss, loss_items

        rgb_imgs = imgs[:, :3, :, :]
        global_illum = rgb_imgs.mean(dim=(1, 2, 3), keepdim=False).view(-1, 1)
        g_t_rgb = torch.clamp(global_illum, 0.05, 0.9)
        g_t_ir = torch.clamp(1.0 - global_illum * 0.5, 0.5, 1.0)
        g_sum = g_t_rgb + g_t_ir + 1e-6
        g_t_rgb = (g_t_rgb / g_sum).to(dtype=loss.dtype)
        g_t_ir = (g_t_ir / g_sum).to(dtype=loss.dtype)

        from ultralytics.nn.modules.block import GatedSpatialFusion_V3, GatedSpatialFusion_V4, GatedSpatialFusion_V5

        fusion_types = (GatedSpatialFusion_V3, GatedSpatialFusion_V4, GatedSpatialFusion_V5)
        modules = list(self.model.modules() if hasattr(self.model, "modules") else self.model.model.modules())

        gate_loss = torch.zeros((), device=loss.device, dtype=loss.dtype)
        unc_loss = torch.zeros((), device=loss.device, dtype=loss.dtype)
        flow_loss = torch.zeros((), device=loss.device, dtype=loss.dtype)
        count = 0

        try:
            for m in modules:
                if not isinstance(m, fusion_types):
                    continue
                gw = getattr(m, "active_gate_weights", None)
                if gw is not None:
                    if isinstance(m, (GatedSpatialFusion_V4, GatedSpatialFusion_V5)):
                        H, W = gw.shape[-2:]
                        t_rgb, t_ir = self._rgb_targets(rgb_imgs, H, W, loss.dtype)
                        l_rgb = F.mse_loss(gw[:, 0:1].to(dtype=loss.dtype), t_rgb)
                        l_ir = F.mse_loss(gw[:, 1:2].to(dtype=loss.dtype), t_ir)
                        gate_loss = gate_loss + (l_rgb + l_ir)
                    else:
                        gate_mean = gw.mean(dim=(2, 3))
                        l_rgb = F.mse_loss(gate_mean[:, 0:1].to(dtype=loss.dtype), g_t_rgb)
                        l_ir = F.mse_loss(gate_mean[:, 1:2].to(dtype=loss.dtype), g_t_ir)
                        gate_loss = gate_loss + (l_rgb + l_ir)
                    count += 1

                lv = getattr(m, "active_log_vars", None)
                if lv is not None:
                    dm = getattr(m, "active_drop_mask", None)
                    unc_loss = unc_loss + self._calibrated_unc_loss(m, gw, lv, dm, loss.dtype)
                else:
                    um = getattr(m, "active_unc_maps", None)
                    if um is not None:
                        unc_loss = unc_loss + (um.to(dtype=loss.dtype).mean() - 0.3).pow(2)

                fl = getattr(m, "active_flow", None)
                if fl is not None:
                    flow_loss = flow_loss + self._flow_tv(fl.to(dtype=loss.dtype))
        finally:
            for m in modules:
                if isinstance(m, fusion_types):
                    m.active_gate_weights = None
                    for attr in ("active_unc_maps", "active_log_vars", "active_drop_mask", "active_flow", "active_reliability"):
                        if hasattr(m, attr):
                            setattr(m, attr, None)

        if count > 0:
            if self.gate_loss_weight > 0:
                loss = loss + gate_loss * self.gate_loss_weight
            if self.unc_reg_weight > 0:
                loss = loss + unc_loss * self.unc_reg_weight
            if self.flow_tv_weight > 0:
                loss = loss + flow_loss * self.flow_tv_weight

        return loss, loss_items
