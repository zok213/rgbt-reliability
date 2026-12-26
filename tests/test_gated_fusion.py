import copy
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
YOLO_RGBT_DIR = PROJECT_ROOT / "YOLOv11-RGBT"
for p in (PROJECT_ROOT, YOLO_RGBT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from rgbt_core.gate_supervision import GatedDetectionLoss
from ultralytics.nn.modules.block import GatedSpatialFusion_V3
from ultralytics.nn.tasks import DetectionModel


def test_uncertainty_proxy_train_vs_eval():
    module = GatedSpatialFusion_V3(512, 256)
    feat = torch.ones(4, 256, 20, 20)

    module.train()
    unc_train = module.estimate_uncertainty(feat, module.rgb_dropout)
    assert unc_train.shape == (4,)
    assert unc_train.mean().item() > 0.01

    module.eval()
    unc_eval = module.estimate_uncertainty(feat, module.rgb_dropout)
    assert unc_eval.shape == (4,)
    assert unc_eval.max().item() < 1e-6


def test_illumination_prior_and_calibrated_modulation():
    module = GatedSpatialFusion_V3(256, 256)
    module.eval()
    module.export_gates = True

    rgb_feat = torch.randn(2, 128, 20, 20)
    ir_feat = torch.randn(2, 128, 20, 20)

    _ = module([rgb_feat, ir_feat], torch.zeros(2, 3, 64, 64))
    g_rgb_dark = module.active_gate_weights[:, 0].mean().item()
    g_ir_dark = module.active_gate_weights[:, 1].mean().item()
    assert g_rgb_dark < 0.25 and g_ir_dark > 0.75
    assert abs((g_rgb_dark + g_ir_dark) - 1.0) < 1e-4

    with torch.no_grad():
        module.illum_estimator[1].weight.fill_(1.5)
    _ = module([rgb_feat, ir_feat], torch.ones(2, 3, 64, 64))
    g_rgb_bright = module.active_gate_weights[:, 0].mean().item()
    module.active_gate_weights = None
    assert g_rgb_bright > g_rgb_dark


def test_gate_supervision_backprop_and_deepcopy_safety():
    cfg_path = YOLO_RGBT_DIR / "ultralytics/cfg/models/11-RGBT/yolo11-RGBT-gated.yaml"
    # Test directly with GatedSpatialFusion_V3 full X-Large YAML
    cfg_v3 = YOLO_RGBT_DIR / "ultralytics/cfg/models/11-RGBT/yolo11x-RGBT-gated-v3.yaml"
    model = DetectionModel(str(cfg_v3), ch=4, nc=1, verbose=False)
    fusion_layers = [m for m in model.modules() if isinstance(m, GatedSpatialFusion_V3)]
    assert len(fusion_layers) == 3

    model.eval()
    with torch.no_grad():
        out4 = model(torch.randn(1, 4, 320, 320))
        out6 = model(torch.randn(1, 6, 320, 320))
    assert out4[0].shape == (1, 5, 2100)
    assert out6[0].shape == (1, 5, 2100)

    model.train()
    for m in fusion_layers:
        m.export_gates = True

    class _DummyLoss:
        def __call__(self, preds, batch):
            return sum(p.sum() * 0.0 for p in preds), torch.zeros(3)

    criterion = GatedDetectionLoss(model, _DummyLoss())
    batch = {"img": torch.rand(1, 4, 320, 320)}
    total_loss, _ = criterion(model(batch["img"]), batch)
    assert total_loss.requires_grad
    total_loss.backward()
    assert all(m.active_gate_weights is None for m in fusion_layers)
    _ = copy.deepcopy(model)
