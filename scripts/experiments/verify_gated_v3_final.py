#!/usr/bin/env python3
"""
Verification Suite for GatedSpatialFusion_V3 & GatedDetectionLoss
=================================================================
Tests the implemented single-pass uncertainty proxy, illumination-aware gating,
token gradient propagation, GatedDetectionLoss backpropagation, EMA deepcopy safety,
and full YOLOv11x-RGBT-Gated-V3 4ch/6ch forward integration.
"""
import copy
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
YOLO_RGBT_DIR = PROJECT_ROOT / "YOLOv11-RGBT"
for p in (PROJECT_ROOT, YOLO_RGBT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from gate_supervision import GatedDetectionLoss
from ultralytics.nn.modules.block import GatedSpatialFusion_V3
from ultralytics.nn.tasks import DetectionModel


def test_1_uncertainty_proxy_behavior():
    print("\n--- Test 1: Single-Pass Dropout Deviation Proxy ---")
    module = GatedSpatialFusion_V3(512, 256)
    feat = torch.ones(4, 256, 20, 20)

    module.train()
    unc_train = module.estimate_uncertainty(feat, module.rgb_dropout)
    assert unc_train.shape == (4,), f"Expected (4,), got {unc_train.shape}"
    assert unc_train.mean().item() > 0.01, f"Expected non-zero train uncertainty, got {unc_train.mean().item()}"

    module.eval()
    unc_eval = module.estimate_uncertainty(feat, module.rgb_dropout)
    assert unc_eval.shape == (4,), f"Expected (4,), got {unc_eval.shape}"
    assert unc_eval.max().item() < 1e-6, f"Expected deterministic 0 in eval mode, got {unc_eval.max().item()}"
    print(f"PASS: train_mean={unc_train.mean().item():.4f}, eval_max={unc_eval.max().item():.6f}")


def test_2_illumination_night_vs_day():
    print("\n--- Test 2: Illumination Modulation (IR-Prior Init & Calibrated Dark vs. Bright) ---")
    module = GatedSpatialFusion_V3(256, 256)
    module.eval()
    module.export_gates = True

    rgb_feat = torch.randn(2, 128, 20, 20)
    ir_feat = torch.randn(2, 128, 20, 20)

    # Check IR-biased prior at initialization (bias=-2.0 -> sigmoid ~ 0.119)
    dark_img = torch.zeros(2, 3, 64, 64)
    _ = module([rgb_feat, ir_feat], dark_img)
    gw_dark = module.active_gate_weights.clone()
    g_rgb_dark = gw_dark[:, 0].mean().item()
    g_ir_dark = gw_dark[:, 1].mean().item()
    assert g_rgb_dark < 0.25 and g_ir_dark > 0.75, f"Night prior failed: RGB={g_rgb_dark:.3f}, IR={g_ir_dark:.3f}"

    # Verify positive illumination response once estimator learns positive RGB luminance weights
    with torch.no_grad():
        module.illum_estimator[1].weight.fill_(1.5)
    bright_img = torch.ones(2, 3, 64, 64)
    _ = module([rgb_feat, ir_feat], bright_img)
    gw_bright = module.active_gate_weights.clone()
    g_rgb_bright = gw_bright[:, 0].mean().item()
    g_ir_bright = gw_bright[:, 1].mean().item()

    module.active_gate_weights = None
    assert g_rgb_bright > g_rgb_dark, f"Expected brighter RGB gate > dark RGB gate ({g_rgb_bright:.3f} vs {g_rgb_dark:.3f})"
    assert abs((g_rgb_dark + g_ir_dark) - 1.0) < 1e-4
    print(f"PASS: dark_prior=(RGB {g_rgb_dark:.3f}, IR {g_ir_dark:.3f}), bright=(RGB {g_rgb_bright:.3f}, IR {g_ir_bright:.3f})")


def test_3_token_and_gate_gradient_flow():
    print("\n--- Test 3: Token & Gate Supervision Gradient Flow + Deepcopy Safety ---")
    module = GatedSpatialFusion_V3(512, 256, dropout_prob=0.5)
    module.train()
    module.export_gates = True

    # Deterministic check on token gradient via direct pass & probabilistic dropout
    dummy_img = torch.rand(2, 3, 64, 64)
    for _ in range(16):
        out = module([torch.randn(2, 256, 20, 20), torch.randn(2, 256, 20, 20)], dummy_img)
        loss = out.sum() + module.active_gate_weights.mean()
        loss.backward()
        module.active_gate_weights = None

    assert module.E_rgb.grad is not None and module.E_rgb.grad.abs().mean().item() > 1e-6
    assert module.E_ir.grad is not None and module.E_ir.grad.abs().mean().item() > 1e-6
    assert module.illum_scale.grad is not None
    assert module.gate_conv[1].conv.weight.grad is not None

    module.zero_grad(set_to_none=True)
    module_copy = copy.deepcopy(module)
    assert isinstance(module_copy, GatedSpatialFusion_V3)
    print("PASS: Learnable tokens, gate_conv, and illum_scale receive gradients; deepcopy succeeds.")


def test_4_full_model_4ch_6ch_and_loss():
    print("\n--- Test 4: Full YOLOv11x-RGBT-Gated-V3 (4ch & 6ch) + GatedDetectionLoss ---")
    cfg_path = YOLO_RGBT_DIR / "ultralytics/cfg/models/11-RGBT/yolo11x-RGBT-gated-v3.yaml"
    model = DetectionModel(str(cfg_path), ch=4, nc=1, verbose=False)

    fusion_layers = [m for m in model.modules() if isinstance(m, GatedSpatialFusion_V3)]
    assert len(fusion_layers) == 3, f"Expected 3 GatedSpatialFusion_V3 layers, got {len(fusion_layers)}"

    model.eval()
    with torch.no_grad():
        out4 = model(torch.randn(1, 4, 640, 640))
        out6 = model(torch.randn(1, 6, 640, 640))
    assert out4[0].shape == (1, 5, 8400), f"Unexpected 4ch output shape: {out4[0].shape}"
    assert out6[0].shape == (1, 5, 8400), f"Unexpected 6ch output shape: {out6[0].shape}"

    # Verify GatedDetectionLoss clears active_gate_weights & produces backprop-ready loss
    model.train()
    for m in fusion_layers:
        m.export_gates = True

    class _DummyBaseLoss:
        def __call__(self, preds, batch):
            base = sum(p.sum() * 0.0 for p in preds)
            return base, torch.zeros(3)

    criterion = GatedDetectionLoss(model, _DummyBaseLoss())
    batch = {"img": torch.rand(1, 4, 320, 320)}
    preds = model(batch["img"])
    total_loss, _ = criterion(preds, batch)
    assert total_loss.requires_grad, "GatedDetectionLoss output must require gradients!"
    total_loss.backward()
    assert all(m.active_gate_weights is None for m in fusion_layers), "active_gate_weights was not cleared!"
    _ = copy.deepcopy(model)
    print("PASS: 4ch/6ch forward, GatedDetectionLoss gradient propagation, graph cleanup, and deepcopy all passed.")


if __name__ == "__main__":
    test_1_uncertainty_proxy_behavior()
    test_2_illumination_night_vs_day()
    test_3_token_and_gate_gradient_flow()
    test_4_full_model_4ch_6ch_and_loss()
    print("\nALL VERIFICATION TESTS PASSED.")
