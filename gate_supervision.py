import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedDetectionLoss(nn.Module):
    """
    Wrapper around Ultralytics v8DetectionLoss adding illumination-aware
    auxiliary Gate Supervision for GatedSpatialFusion_V3 layers.

    Principles:
    1. Low RGB illumination -> target lower RGB gate weight and higher IR weight.
    2. High RGB illumination -> target balanced/higher RGB weight.
    3. Graph safety -> always clears ``active_gate_weights`` in ``finally`` so
       EMA ``deepcopy`` never retains computation graphs.
    """

    def __init__(self, model, original_loss, gate_loss_weight: float = 0.05):
        super().__init__()
        self.model = model
        self.original_loss = original_loss
        self.gate_loss_weight = gate_loss_weight

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            orig = self.__dict__.get("original_loss") or self._modules.get("original_loss")
            if orig is not None and name not in ("original_loss", "model", "gate_loss_weight"):
                return getattr(orig, name)
            raise

    def __call__(self, preds, batch):
        loss, loss_items = self.original_loss(preds, batch)

        imgs = batch["img"]
        if imgs.shape[1] < 3:
            return loss, loss_items

        rgb_imgs = imgs[:, :3, :, :]
        # Global per-image mean illumination in [0, 1] -> (B, 1)
        illum = rgb_imgs.mean(dim=(1, 2, 3), keepdim=False).view(-1, 1)

        target_rgb = torch.clamp(illum, 0.05, 0.9)
        target_ir = torch.clamp(1.0 - illum * 0.5, 0.5, 1.0)
        t_sum = target_rgb + target_ir + 1e-6
        target_rgb = (target_rgb / t_sum).to(dtype=loss.dtype)
        target_ir = (target_ir / t_sum).to(dtype=loss.dtype)

        from ultralytics.nn.modules.block import GatedSpatialFusion_V3

        modules = list(self.model.modules() if hasattr(self.model, "modules") else self.model.model.modules())
        gate_loss = torch.zeros((), device=loss.device, dtype=loss.dtype)
        count = 0

        try:
            for m in modules:
                if isinstance(m, GatedSpatialFusion_V3):
                    gw = getattr(m, "active_gate_weights", None)
                    if gw is not None:
                        gate_mean = gw.mean(dim=(2, 3))  # (B, 2)
                        g_rgb = gate_mean[:, 0:1].to(dtype=loss.dtype)
                        g_ir = gate_mean[:, 1:2].to(dtype=loss.dtype)
                        l_rgb = F.mse_loss(g_rgb, target_rgb)
                        l_ir = F.mse_loss(g_ir, target_ir)
                        gate_loss = gate_loss + (l_rgb + l_ir)
                        count += 1
        finally:
            for m in modules:
                if isinstance(m, GatedSpatialFusion_V3):
                    m.active_gate_weights = None

        if count > 0 and self.gate_loss_weight > 0:
            loss = loss + gate_loss * self.gate_loss_weight

        return loss, loss_items
