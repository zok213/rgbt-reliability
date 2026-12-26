import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedDetectionLoss(nn.Module):
    """
    Wrapper around Ultralytics detection losses (v8DetectionLoss, E2EDetectLoss,
    ProgE2EDetectLoss) adding auxiliary supervision for GatedSpatialFusion_V3
    and GatedSpatialFusion_V4 layers:

    1. Illumination-aware gate supervision (spatial for V4, global mean for V3).
    2. Mild uncertainty regularization (prevents variance collapse/explosion).
    3. Flow total-variation smoothness regularization (when residual flow is active).
    4. Graph safety: always clears active_* buffers in ``finally`` so EMA
       ``deepcopy`` never retains computation graphs.
    """

    def __init__(
        self,
        model,
        original_loss,
        gate_loss_weight: float = 0.05,
        unc_reg_weight: float = 0.005,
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

        from ultralytics.nn.modules.block import GatedSpatialFusion_V3, GatedSpatialFusion_V4

        fusion_types = (GatedSpatialFusion_V3, GatedSpatialFusion_V4)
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
                    if isinstance(m, GatedSpatialFusion_V4):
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

                um = getattr(m, "active_unc_maps", None)
                if um is not None:
                    # Mild prior pulling variance toward a well-behaved moderate range
                    unc_loss = unc_loss + (um.to(dtype=loss.dtype).mean() - 0.3).pow(2)

                fl = getattr(m, "active_flow", None)
                if fl is not None:
                    flow_loss = flow_loss + self._flow_tv(fl.to(dtype=loss.dtype))
        finally:
            for m in modules:
                if isinstance(m, fusion_types):
                    m.active_gate_weights = None
                    if hasattr(m, "active_unc_maps"):
                        m.active_unc_maps = None
                    if hasattr(m, "active_flow"):
                        m.active_flow = None
                    if hasattr(m, "active_reliability"):
                        m.active_reliability = None

        if count > 0:
            if self.gate_loss_weight > 0:
                loss = loss + gate_loss * self.gate_loss_weight
            if self.unc_reg_weight > 0:
                loss = loss + unc_loss * self.unc_reg_weight
            if self.flow_tv_weight > 0:
                loss = loss + flow_loss * self.flow_tv_weight

        return loss, loss_items
