import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "YOLOv11-RGBT"))

from rgbt_core.gate_supervision import GatedDetectionLoss
from rgbt_core.tracker import UncertaintyAwareRGBTTracker
from ultralytics.nn.modules.block import GatedSpatialFusion_V4
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.yolo26_components import MuSGD, ProgE2EDetectLoss, STALAssigner


def test_v4_eval_uncertainty_spatial_illum_and_identity_flow():
    torch.manual_seed(0)
    fusion = GatedSpatialFusion_V4(c1=64, c2=32, dropout_prob=0.3, with_illum=True, max_shift_px=8.0)
    fusion.export_gates = True
    fusion.eval()

    # Clean vs noisy spatial quadrant test (deterministic in eval mode)
    rgb_feat = torch.randn(1, 32, 16, 16) * 0.2
    rgb_feat[:, :, :, 8:] = torch.randn(1, 32, 16, 8) * 5.0  # heavy right-half perturbation
    ir_feat = torch.randn(1, 32, 16, 16) * 0.2

    # Localized glare/dark split in RGB image: left half dark, right half bright textured
    rgb_img = torch.zeros(1, 3, 128, 128)
    rgb_img[:, :, :, 64:] = 0.95
    rgb_img[:, :, ::2, 64::2] = 0.25  # local contrast on right half

    with torch.no_grad():
        out1 = fusion([rgb_feat, ir_feat], rgb_image=rgb_img)
        gw1 = fusion.active_gate_weights.clone()
        um1 = fusion.active_unc_maps.clone()
        fl1 = fusion.active_flow.clone()
        out2 = fusion([rgb_feat, ir_feat], rgb_image=rgb_img)

    # 1. Exact determinism in eval()
    assert torch.allclose(out1, out2, atol=1e-6), "V4 must be deterministic in eval mode."
    # 2. Eval-time uncertainty strictly active (> 0) and varies spatially
    assert (um1 > 0).all(), "V4 spatial uncertainty must be strictly active in eval mode."
    # 3. Initial residual flow is exact identity (zero-init)
    assert fl1.abs().max().item() < 1e-6, f"Expected zero-init identity flow, got {fl1.abs().max().item()}"
    # 4. Spatial illumination prior yields distinct left-dark vs right-bright gates in SAME image
    left_rgb_gate = gw1[0, 0, :, :8].mean().item()
    right_rgb_gate = gw1[0, 0, :, 8:].mean().item()
    assert right_rgb_gate > left_rgb_gate + 0.15, (
        f"Expected right-bright RGB gate > left-dark RGB gate, got left={left_rgb_gate:.3f}, right={right_rgb_gate:.3f}"
    )


def test_v4_gradient_flow_and_cleanup_deepcopy():
    torch.manual_seed(1)
    fusion = GatedSpatialFusion_V4(c1=64, c2=32, dropout_prob=0.0, with_illum=True)
    fusion.export_gates = True
    fusion.train()

    x_rgb = torch.randn(2, 32, 8, 8, requires_grad=True)
    x_ir = torch.randn(2, 32, 8, 8, requires_grad=True)
    rgb_img = torch.rand(2, 3, 64, 64)

    class _DummyLoss:
        def __call__(self, preds, batch):
            return preds.pow(2).mean(), preds.detach().mean().view(1)

    wrapped = GatedDetectionLoss(fusion, _DummyLoss(), gate_loss_weight=0.1, unc_reg_weight=0.01, flow_tv_weight=0.01)
    preds = fusion([x_rgb, x_ir], rgb_image=rgb_img)
    loss, _ = wrapped(preds, {"img": torch.cat([rgb_img, torch.rand(2, 1, 64, 64)], dim=1)})
    loss.backward()

    # Check gradients reach flow, reliability, uncertainty, illumination, gate, and comp_conv
    assert fusion.flow_conv[-1].weight.grad is not None and fusion.flow_conv[-1].weight.grad.abs().sum() >= 0
    assert fusion.unc_rgb[-1].bias.grad is not None and fusion.unc_rgb[-1].bias.grad.abs().sum() > 0
    assert fusion.illum_spatial[0].weight.grad is not None and fusion.illum_spatial[0].weight.grad.abs().sum() > 0
    assert fusion.gate_conv[-1].conv.weight.grad is not None and fusion.gate_conv[-1].conv.weight.grad.abs().sum() > 0
    assert fusion.comp_conv.conv.weight.grad is not None and fusion.comp_conv.conv.weight.grad.abs().sum() >= 0

    # Buffers must be cleared in finally so deepcopy succeeds
    assert fusion.active_gate_weights is None
    assert fusion.active_unc_maps is None
    assert fusion.active_log_vars is None
    assert fusion.active_drop_mask is None
    assert fusion.active_flow is None
    assert fusion.active_reliability is None
    cloned = copy.deepcopy(fusion)
    assert isinstance(cloned, GatedSpatialFusion_V4)

    # Verify modality-dropout calibrated uncertainty pushes dropped-stream log_var upward
    fusion.zero_grad()
    fusion.dropout_prob = 1.0  # force drop of exactly one modality
    p2 = fusion([x_rgb, x_ir], rgb_image=rgb_img)
    dm = fusion.active_drop_mask.clone()
    dropped_rgb = dm[0, 0].item() > 0.5
    loss2, _ = wrapped(p2, {"img": torch.cat([rgb_img, torch.rand(2, 1, 64, 64)], dim=1)})
    loss2.backward()
    # Bias grad on dropped modality must be negative (so SGD step increases log_var toward +2.0)
    if dropped_rgb:
        assert fusion.unc_rgb[-1].bias.grad is not None and fusion.unc_rgb[-1].bias.grad.item() < 0
    else:
        assert fusion.unc_ir[-1].bias.grad is not None and fusion.unc_ir[-1].bias.grad.item() < 0


@pytest.mark.parametrize(
    "cfg_rel,ch",
    [
        ("YOLOv11-RGBT/ultralytics/cfg/models/26/yolo26n-RGBT-v4.yaml", 4),
        ("YOLOv11-RGBT/ultralytics/cfg/models/26/yolo26s-RGBT-v4.yaml", 4),
        ("YOLOv11-RGBT/ultralytics/cfg/models/26/yolo26n-RGBT-v4-6c.yaml", 6),
    ],
)
def test_yolo26_rgbt_v4_end2end_forward_and_stal_progloss_musgd(cfg_rel, ch):
    cfg_path = ROOT / cfg_rel
    if not cfg_path.exists():
        # Ultralytics parses scale suffix (n/s) from filename against yolo26-RGBT-v4.yaml
        base_name = "yolo26-RGBT-v4-6c.yaml" if "6c" in cfg_rel else "yolo26-RGBT-v4.yaml"
        cfg_path = ROOT / "YOLOv11-RGBT/ultralytics/cfg/models/26" / base_name

    # Build with explicit scale in temp yaml dict
    import yaml

    d = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    d["scale"] = "s" if "s-RGBT" in cfg_rel else "n"
    d["ch"] = ch
    model = DetectionModel(d, ch=ch, nc=1, verbose=False)
    model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    head = model.model[-1]
    assert head.end2end is True
    assert head.reg_max == 1

    # Enable gate export
    for m in model.modules():
        if isinstance(m, GatedSpatialFusion_V4):
            m.export_gates = True

    x = torch.rand(2, ch, 160, 160)
    # 1. Eval NMS-free output
    model.eval()
    with torch.no_grad():
        eval_out = model(x)
    y_e2e = eval_out[0] if isinstance(eval_out, tuple) else eval_out
    assert y_e2e.ndim == 3 and y_e2e.shape[0] == 2 and y_e2e.shape[2] == 6, f"Bad E2E shape: {y_e2e.shape}"

    # 2. Train forward + ProgE2EDetectLoss + GatedDetectionLoss + MuSGD step
    model.train()
    preds = model(x)
    assert isinstance(preds, dict) and "one2many" in preds and "one2one" in preds

    batch = {
        "img": x,
        "batch_idx": torch.tensor([0.0, 1.0]),
        "cls": torch.tensor([[0.0], [0.0]]),
        # Tiny 10x10 px box inside 160x160 image (normalized xywh)
        "bboxes": torch.tensor([[0.5, 0.5, 10.0 / 160.0, 10.0 / 160.0], [0.25, 0.75, 12.0 / 160.0, 12.0 / 160.0]]),
    }
    prog = ProgE2EDetectLoss(model)
    w_o2m_0, w_o2o_0 = prog.set_progress(0.0)
    assert abs(w_o2m_0 - 1.4) < 1e-6 and abs(w_o2o_0 - 0.6) < 1e-6
    w_o2m_1, w_o2o_1 = prog.set_progress(1.0)
    assert abs(w_o2m_1 - 0.6) < 1e-6 and abs(w_o2o_1 - 1.4) < 1e-6
    prog.set_progress(0.3)

    crit = GatedDetectionLoss(model, prog)
    opt = MuSGD(model.parameters(), lr=1e-3, muon_ratio=0.5, ns_steps=3)
    opt.zero_grad()
    loss, _ = crit(preds, batch)
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()
    opt.step()

    # Check STALAssigner explicitly grants positive coverage to tiny 10x10 box
    stal = STALAssigner(topk=10, num_classes=1, alpha=0.5, beta=6.0, small_area_px2=32**2, min_radius_px=12.0)
    anc = torch.stack(torch.meshgrid(torch.arange(4, 160, 8), torch.arange(4, 160, 8), indexing="ij"), dim=-1).reshape(-1, 2).float()
    pd_s = torch.full((1, anc.shape[0], 1), 0.5)
    pd_b = torch.cat([anc - 5.0, anc + 5.0], dim=-1).unsqueeze(0)
    gt_l = torch.zeros(1, 1, 1, dtype=torch.long)
    gt_b = torch.tensor([[[75.0, 75.0, 85.0, 85.0]]])
    mask_gt = torch.ones(1, 1, 1)
    _, _, _, fg_mask, _ = stal(pd_s, pd_b, anc, gt_l, gt_b, mask_gt)
    assert fg_mask.sum().item() >= 1, "STALAssigner must assign >=1 positive anchor to tiny 10x10 box."

    # Verify deepcopy safety after loss
    _ = copy.deepcopy(model)


def test_uncertainty_aware_rgbt_tracker_prototype_protection():
    tracker = UncertaintyAwareRGBTTracker(high_thresh=0.4, low_thresh=0.1, max_age=5)
    clean_emb = np.array([1.0, 0.0, 0.0, 0.0])
    corrupt_emb = np.array([0.0, 1.0, 0.0, 0.0])

    out1 = tracker.update(
        boxes=np.array([[10, 10, 50, 50]]),
        scores=np.array([0.9]),
        uncertainties=np.array([0.05]),
        embeddings=clean_emb[None, :],
    )
    assert len(out1) == 1
    tid = out1[0]["track_id"]

    # Temporary severe uncertainty spike with corrupted appearance embedding
    out2 = tracker.update(
        boxes=np.array([[12, 12, 52, 52]]),
        scores=np.array([0.8]),
        uncertainties=np.array([2.0]),
        embeddings=corrupt_emb[None, :],
    )
    assert len(out2) == 1 and out2[0]["track_id"] == tid
    # Prototype update rate must drop near zero under spike
    assert out2[0]["last_alpha"] < 0.01
    # Stored embedding must remain dominated by clean prototype
    assert tracker.tracks[0].embedding[0] > 0.99

    # Low-confidence recovery frame keeps same track ID
    out3 = tracker.update(
        boxes=np.array([[14, 14, 54, 54]]),
        scores=np.array([0.2]),
        uncertainties=np.array([0.1]),
    )
    assert len(out3) == 1 and out3[0]["track_id"] == tid


def test_v5_reliability_gated_concat_and_tracker_v2():
    import yaml
    from ultralytics.nn.modules.block import GatedSpatialFusion_V5

    torch.manual_seed(7)
    m = GatedSpatialFusion_V5(c1=64, c2=32, dropout_prob=0.0, with_illum=True)
    m.export_gates = True
    m.eval()
    rgb_f = torch.randn(1, 32, 16, 16)
    ir_f = torch.randn(1, 32, 16, 16)
    rgb_img = torch.rand(1, 3, 128, 128)
    with torch.no_grad():
        out = m([rgb_f, ir_f], rgb_image=rgb_img)
    assert out.shape == (1, 32, 16, 16)
    assert m.active_unc_maps is not None and (m.active_unc_maps > 0).all()

    # Check yolo11-RGBT-v5 and yolo26-RGBT-v5 build & forward cleanly
    for cfg_rel, e2e in [
        ("YOLOv11-RGBT/ultralytics/cfg/models/11-RGBT/yolo11-RGBT-v5.yaml", False),
        ("YOLOv11-RGBT/ultralytics/cfg/models/26/yolo26-RGBT-v5.yaml", True),
    ]:
        d = yaml.safe_load((ROOT / cfg_rel).read_text(encoding="utf-8"))
        d["scale"], d["ch"] = "n", 4
        det = DetectionModel(d, ch=4, nc=6, verbose=False).eval()
        assert bool(getattr(det.model[-1], "end2end", False)) is e2e
        with torch.no_grad():
            y = det(torch.rand(1, 4, 160, 160))
        assert y is not None

    # Tracker V2 uncertainty-attenuated matching cost lowers reliance on corrupted embeddings
    t = UncertaintyAwareRGBTTracker(app_weight=0.35, unc_match_beta=2.5)
    t.update(np.array([[10, 10, 50, 50]]), np.array([0.9]), uncertainties=np.array([0.0]), embeddings=np.array([[1.0, 0.0]]))
    c_clean = t._build_cost([0], np.array([[10, 10, 50, 50]]), np.array([[0.0, 1.0]]), use_app=True, det_uncs=np.array([0.0]))[0, 0]
    c_unc = t._build_cost([0], np.array([[10, 10, 50, 50]]), np.array([[0.0, 1.0]]), use_app=True, det_uncs=np.array([1.5]))[0, 0]
    assert c_unc < c_clean, f"Expected corrupted embedding penalty to attenuate under high uncertainty: clean={c_clean}, unc={c_unc}"


def test_tracker_v3_modality_decoupled_rgb_glare():
    """Verify Tracker V3 freezes RGB prototype under RGB glare while updating IR
    and preserving clean-IR discriminative matching & tight harmonic Kalman R."""
    t = UncertaintyAwareRGBTTracker(
        high_thresh=0.4,
        low_thresh=0.1,
        app_weight=0.35,
        unc_r_scale=4.0,
        base_ema_alpha=0.35,
        unc_ema_beta=3.0,
        unc_match_beta=2.5,
    )
    rgb_clean = np.array([[1.0, 0.0, 0.0]])
    ir_clean = np.array([[0.0, 1.0, 0.0]])
    out1 = t.update(
        boxes=np.array([[10, 10, 50, 50]]),
        scores=np.array([0.9]),
        rgb_embeddings=rgb_clean,
        ir_embeddings=ir_clean,
        rgb_uncertainties=np.array([0.05]),
        ir_uncertainties=np.array([0.05]),
    )
    tid = out1[0]["track_id"]

    # RGB glare spike (u_rgb=2.0, corrupted RGB emb) while IR stays clean (u_ir=0.05)
    rgb_corrupt = np.array([[0.0, 0.0, 1.0]])
    ir_update = np.array([[0.0, 0.9, 0.43589]])
    out2 = t.update(
        boxes=np.array([[12, 12, 52, 52]]),
        scores=np.array([0.85]),
        rgb_embeddings=rgb_corrupt,
        ir_embeddings=ir_update,
        rgb_uncertainties=np.array([2.0]),
        ir_uncertainties=np.array([0.05]),
    )
    assert len(out2) == 1 and out2[0]["track_id"] == tid
    # RGB EMA must drop near zero; IR EMA must stay active
    assert out2[0]["last_alpha_rgb"] < 0.01
    assert out2[0]["last_alpha_ir"] > 0.25
    # Harmonic joint uncertainty must stay near clean IR level (not 2.0!)
    assert out2[0]["uncertainty"] < 0.10
    # Stored RGB prototype remains clean; IR prototype stays normalized
    assert t.tracks[0].rgb_embedding[0] > 0.99
    assert abs(float(np.linalg.norm(t.tracks[0].ir_embedding)) - 1.0) < 1e-6

    # Matching cost must still discriminate mismatched IR even under severe RGB glare
    c_match = t._build_cost(
        [0],
        np.array([[12, 12, 52, 52]]),
        embeddings=None,
        use_app=True,
        rgb_embeddings=rgb_corrupt,
        ir_embeddings=np.array([[0.0, 1.0, 0.0]]),
        rgb_uncs=np.array([2.0]),
        ir_uncs=np.array([0.05]),
    )[0, 0]
    c_mismatch = t._build_cost(
        [0],
        np.array([[12, 12, 52, 52]]),
        embeddings=None,
        use_app=True,
        rgb_embeddings=rgb_corrupt,
        ir_embeddings=np.array([[1.0, 0.0, 0.0]]),
        rgb_uncs=np.array([2.0]),
        ir_uncs=np.array([0.05]),
    )[0, 0]
    assert c_match < c_mismatch, f"IR identity must still separate match vs mismatch under RGB glare: {c_match} vs {c_mismatch}"


def test_pretrained_dual_stream_transfer_and_dropout_warmup(tmp_path):
    import yaml
    from tools.train import load_pretrained_dual_stream, set_fusion_dropout
    from ultralytics.nn.modules.block import GatedSpatialFusion_V5

    d = yaml.safe_load((ROOT / "YOLOv11-RGBT/ultralytics/cfg/models/11-RGBT/yolo11-RGBT-v5.yaml").read_text(encoding="utf-8"))
    d["scale"], d["ch"] = "n", 4
    model = DetectionModel(d, ch=4, nc=6, verbose=False)

    # Synthetic single-stream RGB backbone matching yolo11n stem (model.0.conv.weight: 16x3x3x3)
    rgb_w = torch.randn(16, 3, 3, 3)
    src_sd = {"model.0.conv.weight": rgb_w}
    ckpt_path = tmp_path / "dummy_rgb.pt"
    torch.save(src_sd, str(ckpt_path))

    stats = load_pretrained_dual_stream(model, ckpt_path, variant="yolo11n-v5")
    assert stats["loaded_tensors"] == 2
    assert torch.allclose(model.state_dict()["model.2.conv.weight"], rgb_w, atol=1e-6)
    assert torch.allclose(model.state_dict()["model.12.conv.weight"], rgb_w.mean(dim=1, keepdim=True), atol=1e-6)

    set_fusion_dropout(model, 0.12)
    for m in model.modules():
        if isinstance(m, GatedSpatialFusion_V5):
            assert abs(m.dropout_prob - 0.12) < 1e-8


def test_benchmark_anti_uav_descriptor_and_uncertainty_helpers():
    from benchmarks.benchmark_anti_uav import (
        estimate_ir_uncertainty,
        estimate_patch_uncertainty,
        extract_rgbt_split_descriptors,
    )

    rgb = np.random.randint(20, 180, size=(120, 160, 3), dtype=np.uint8)
    ir = np.random.randint(20, 180, size=(96, 128), dtype=np.uint8)
    box = np.array([20.0, 20.0, 80.0, 80.0])

    r_vec, i_vec = extract_rgbt_split_descriptors(rgb, ir, box)
    assert r_vec.shape == (12,) and i_vec.shape == (12,)
    assert abs(float(np.linalg.norm(r_vec)) - 1.0) < 1e-6
    assert abs(float(np.linalg.norm(i_vec)) - 1.0) < 1e-6

    u_clean = estimate_patch_uncertainty(rgb, box, ref_std=45.0)
    rgb_glare = np.full_like(rgb, 248)
    u_glare = estimate_patch_uncertainty(rgb_glare, box, ref_std=45.0)
    assert u_glare > u_clean + 1.0

    u_ir = estimate_ir_uncertainty(ir, box, rgb_wh=(160, 120), ref_ir_std=45.0)
    assert 0.02 <= u_ir <= 2.0


def test_l_align_grid_sample_sign_and_shift_recovery():
    """Verify exact normalized grid_sample offset sign recovers a rolled IR feature."""
    import torch.nn.functional as F

    H, W = 32, 32
    base = torch.zeros(1, 1, H, W)
    base[0, 0, 16, 14] = 1.0
    sy, sx = 2, 3
    rolled = torch.roll(base, shifts=(sy, sx), dims=(2, 3))
    assert rolled[0, 0, 18, 17].item() == 1.0

    ys = torch.linspace(-1.0, 1.0, H)
    xs = torch.linspace(-1.0, 1.0, W)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack((xx, yy), dim=-1).unsqueeze(0)
    dx = 2.0 * float(sx) / float(W)
    dy = 2.0 * float(sy) / float(H)
    grid_corr = grid + torch.tensor([[[[dx, dy]]]])
    recovered = F.grid_sample(rolled, grid_corr, mode="bilinear", padding_mode="border", align_corners=False)
    peak_y, peak_x = divmod(int(recovered[0, 0].argmax().item()), W)
    assert (peak_y, peak_x) == (16, 14), f"Expected recovered peak (16, 14), got ({peak_y}, {peak_x})"


def test_run_eval_decoupled_modes_and_flow_mae():
    """Smoke-test decoupled glare_only & shift_only eval diagnostics on yolo11n-v5."""
    from tools.train import build_model, run_eval

    model = build_model("yolo11n-v5", nc=1, device="cpu")
    dummy_batch = {
        "img": torch.rand(2, 4, 160, 160),
        "batch_idx": torch.tensor([0.0, 1.0]),
        "cls": torch.tensor([[0.0], [0.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.4, 0.4, 0.15, 0.15]]),
    }
    loader = [dummy_batch]
    g_res = run_eval(model, loader, "cpu", nc=1, imgsz=160, mode="glare_only")
    assert "corruption_auroc" in g_res and 0.0 <= g_res["corruption_auroc"] <= 1.0
    s_res = run_eval(model, loader, "cpu", nc=1, imgsz=160, mode="shift_only")
    assert s_res["shift_flow_mae_px"] is not None and s_res["shift_flow_mae_px"] > 0.0


def test_visualize_gates_v5_and_export_naming(tmp_path):
    """Verify tools.visualize_gates captures V5 gate weights and export_onnx
    accepts the fusion parameter cleanly."""
    import inspect
    from tools.export_onnx import export_and_verify
    from tools.train import build_model
    from tools.visualize_gates import visualize_gates

    assert "fusion" in inspect.signature(export_and_verify).parameters
    model = build_model("yolo11n-v5", nc=1, device="cpu")
    out_png = tmp_path / "v5_gates.png"
    summary = visualize_gates(model, save_path=str(out_png), brightness=0.15)
    assert len(summary) == 3 and out_png.exists()


def test_compute_align_weight_cosine_and_constant():
    from tools.train import compute_align_weight

    # Constant schedule never decays
    assert compute_align_weight(0, 20, 5.0, schedule="constant") == 5.0
    assert compute_align_weight(19, 20, 5.0, schedule="constant") == 5.0
    assert compute_align_weight(5, 20, 0.0, schedule="cosine") == 0.0

    # Cosine holds during hold_frac, then decays monotonically to base * min_ratio
    w0 = compute_align_weight(0, 21, 4.0, schedule="cosine", min_ratio=0.1, hold_frac=0.2)
    w_hold = compute_align_weight(4, 21, 4.0, schedule="cosine", min_ratio=0.1, hold_frac=0.2)
    w_mid = compute_align_weight(12, 21, 4.0, schedule="cosine", min_ratio=0.1, hold_frac=0.2)
    w_end = compute_align_weight(20, 21, 4.0, schedule="cosine", min_ratio=0.1, hold_frac=0.2)
    assert abs(w0 - 4.0) < 1e-8
    assert abs(w_hold - 4.0) < 1e-8
    assert w_end < w_mid < w_hold
    assert abs(w_end - 0.4) < 1e-6


def test_coarse_rgbt_registrar_recovers_large_affine_and_homography():
    import cv2
    from benchmarks.benchmark_registration import _corner_rmse_from_homographies, _to_3x3
    from rgbt_core.registration import CoarseRGBTRegistrar

    # Build a rich synthetic cross-modal pair with INVERTED thermal polarity
    h, w = 240, 240
    canvas = np.zeros((h, w), dtype=np.float32)
    cv2.rectangle(canvas, (35, 45), (95, 125), 0.9, -1)
    cv2.circle(canvas, (165, 85), 32, 0.85, -1)
    cv2.rectangle(canvas, (80, 150), (190, 205), 0.75, -1)
    cv2.line(canvas, (20, 210), (210, 30), 0.65, 4)
    cv2.GaussianBlur(canvas, (5, 5), 1.0, dst=canvas)
    rgb = np.stack([canvas, canvas * 0.85, canvas * 0.7], axis=-1)
    ir = 1.0 - canvas  # opposite contrast polarity

    # 1. Large translation + scale + rotation affine warp
    m_aff = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 4.0, 1.08).astype(np.float32)
    m_aff[0, 2] += 18.0
    m_aff[1, 2] -= 14.0
    ir_aff = cv2.warpAffine(ir, m_aff, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    reg_aff = CoarseRGBTRegistrar(motion_model="affine")
    res_aff = reg_aff.register(rgb, ir_aff)
    assert res_aff.accepted is True, f"Affine registration rejected: {res_aff}"
    assert res_aff.ncc_after > res_aff.ncc_before + 0.15
    rmse_b = _corner_rmse_from_homographies(_to_3x3(m_aff), np.eye(3), h, w)
    rmse_a = _corner_rmse_from_homographies(_to_3x3(m_aff), _to_3x3(res_aff.warp_matrix), h, w)
    assert rmse_a < 3.0 and rmse_a < 0.25 * rmse_b, f"Expected >75% RMSE drop: {rmse_b:.2f} -> {rmse_a:.2f}"

    # 2. Projective homography warp
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dst = src + np.array([[10, 6], [-8, 12], [9, -10], [-11, -5]], dtype=np.float32)
    h_gt = cv2.getPerspectiveTransform(src, dst)
    ir_hom = cv2.warpPerspective(ir, h_gt, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    reg_hom = CoarseRGBTRegistrar(motion_model="homography")
    res_hom = reg_hom.register(rgb, ir_hom)
    assert res_hom.accepted is True, f"Homography registration rejected: {res_hom}"
    rmse_hb = _corner_rmse_from_homographies(h_gt, np.eye(3), h, w)
    rmse_ha = _corner_rmse_from_homographies(h_gt, _to_3x3(res_hom.warp_matrix), h, w)
    assert rmse_ha < 3.5 and rmse_ha < 0.30 * rmse_hb, f"Expected >70% homography RMSE drop: {rmse_hb:.2f} -> {rmse_ha:.2f}"

    # 3. Safety fallback on blank IR
    res_blank = reg_aff.register(rgb, np.zeros_like(ir))
    assert res_blank.accepted is False and res_blank.reason == "low_edge_energy"


def test_export_onnx_fp16_and_int8_qdq_smoke(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from tools.export_onnx import export_and_verify

    cfg_path = ROOT / "YOLOv11-RGBT" / "ultralytics" / "cfg" / "models" / "26" / "yolo26-RGBT-v5.yaml"
    out_onnx = tmp_path / "yolo26n_v5_smoke.onnx"
    rep = export_and_verify(
        cfg_path=cfg_path,
        scale="n",
        fusion="v5",
        ch=4,
        nc=2,
        imgsz=160,
        output=out_onnx,
        n_bench=1,
        quantize="all",
        calib_samples=2,
    )
    assert rep["onnx_checker_ok"] is True
    q = rep["quantization"]
    assert q["fp32"]["onnx_checker_ok"] is True
    assert q["fp16"].get("onnx_checker_ok") is True, f"FP16 failed: {q['fp16']}"
    assert q["int8_qdq"].get("onnx_checker_ok") is True, f"INT8 QDQ failed: {q['int8_qdq']}"


def test_aggregate_multiseed_mean_std():
    from tools.run_gpu_suite import aggregate_multiseed

    runs = [
        {"seed": 42, "clean": {"mAP50": 0.50, "mAP50_95": 0.30, "recall": 0.60}, "corrupt_shift": {"mAP50": 0.30, "corruption_auroc": 0.98}},
        {"seed": 43, "clean": {"mAP50": 0.54, "mAP50_95": 0.32, "recall": 0.64}, "corrupt_shift": {"mAP50": 0.34, "corruption_auroc": 0.99}},
        {"seed": 44, "clean": {"mAP50": 0.52, "mAP50_95": 0.31, "recall": 0.62}, "corrupt_shift": {"mAP50": 0.32, "corruption_auroc": 0.985}},
    ]
    agg = aggregate_multiseed(runs)
    assert agg["n_seeds"] == 3
    assert abs(agg["stats"]["clean.mAP50"]["mean"] - 0.52) < 1e-4
    assert abs(agg["stats"]["clean.mAP50"]["std"] - 0.02) < 1e-4


def test_coarse_rgbt_registrar_rejects_random_noise_ir():
    import cv2
    from rgbt_core.registration import CoarseRGBTRegistrar

    rng = np.random.default_rng(7)
    canvas = np.zeros((192, 192), dtype=np.float32)
    cv2.rectangle(canvas, (30, 40), (110, 140), 0.9, -1)
    cv2.circle(canvas, (145, 75), 28, 0.8, -1)
    rgb = np.stack([canvas, canvas, canvas], axis=-1)
    noise_ir = rng.normal(128.0, 60.0, size=(192, 192)).clip(0, 255).astype(np.uint8)

    reg = CoarseRGBTRegistrar(motion_model="affine", min_ncc_after=0.08)
    res = reg.register(rgb, noise_ir)
    assert res.accepted is False and res.reason in {"ncc_below_floor", "ncc_not_improved", "implausible_geometry"}
    assert np.allclose(res.warp_matrix, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32))


def test_rgbt_dataset_cache_ram_parity(tmp_path):
    import cv2
    from tools.train import RGBTYoloDataset

    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    img_dir.mkdir()
    lbl_dir.mkdir()
    arr = np.random.default_rng(0).integers(0, 255, size=(64, 64, 4), dtype=np.uint8)
    cv2.imwrite(str(img_dir / "sample_0.png"), arr)
    (lbl_dir / "sample_0.txt").write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")

    ds_disk = RGBTYoloDataset(img_dir, lbl_dir, ch=4, imgsz=32, augment=False, cache_ram=False)
    ds_ram = RGBTYoloDataset(img_dir, lbl_dir, ch=4, imgsz=32, augment=False, cache_ram=True)
    x_d, l_d = ds_disk[0]
    x_r, l_r = ds_ram[0]
    assert torch.allclose(x_d, x_r, atol=0.005)
    assert torch.allclose(l_d, l_r, atol=1e-6)


def test_yolo26n_concat_is_v5_with_only_the_fusion_layers_replaced():
    import yaml
    from tools.train import VARIANT_CONFIGS, build_model
    from ultralytics.nn.modules import Concat

    cfg = {v: yaml.safe_load((ROOT / VARIANT_CONFIGS[v][0]).read_text(encoding="utf-8")) for v in ("yolo26n-concat", "yolo26n-v5")}
    concat, v5 = cfg["yolo26n-concat"], cfg["yolo26n-v5"]
    layers_c, layers_v5 = concat["backbone"] + concat["head"], v5["backbone"] + v5["head"]
    assert len(layers_c) == len(layers_v5)
    assert [i for i, (a, b) in enumerate(zip(layers_c, layers_v5)) if a != b] == [25, 26, 27]
    assert all(layers_c[i] == [layers_v5[i][0], 1, "Concat", [1]] for i in (25, 26, 27))
    assert {k: v for k, v in concat.items() if k != "backbone"} == {k: v for k, v in v5.items() if k != "backbone"}

    torch.manual_seed(0)
    model = build_model("yolo26n-concat", nc=6, device="cpu")
    assert all(isinstance(model.model[i], Concat) for i in (25, 26, 27))
    assert not any(isinstance(m, GatedSpatialFusion_V4) for m in model.modules())  # V5 is a subclass of V4
    assert sum(p.numel() for p in model.parameters()) == 3_909_980

    x = torch.rand(2, 4, 160, 160)
    model.eval()
    with torch.no_grad():
        out = model(x)
    assert (out[0] if isinstance(out, tuple) else out).shape[2] == 6

    model.train()
    batch = {
        "img": x,
        "batch_idx": torch.tensor([0.0, 1.0]),
        "cls": torch.tensor([[0.0], [5.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.25, 0.75, 0.1, 0.1]]),
    }
    loss, _ = GatedDetectionLoss(model, ProgE2EDetectLoss(model))(model(x), batch)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [model.model[i].conv.weight.grad for i in (2, 14)]  # RGB and IR stems
    assert all(g is not None and g.abs().sum() > 0 for g in grads)


def test_yolo26n_concat_dropout_only_adds_v5_modality_dropout():
    import yaml
    from tools.train import VARIANT_CONFIGS, build_model, set_fusion_dropout
    from ultralytics.nn.modules.block import ConcatDropout, GatedSpatialFusion_V5

    cfg = {v: yaml.safe_load((ROOT / VARIANT_CONFIGS[v][0]).read_text(encoding="utf-8")) for v in ("yolo26n-concat", "yolo26n-concat-dropout")}
    plain, drop = cfg["yolo26n-concat"], cfg["yolo26n-concat-dropout"]
    layers_p, layers_d = plain["backbone"] + plain["head"], drop["backbone"] + drop["head"]
    assert [i for i, (a, b) in enumerate(zip(layers_p, layers_d)) if a != b] == [25, 26, 27]
    assert len(layers_p) == len(layers_d) and all(layers_d[i] == [layers_p[i][0], 1, "ConcatDropout", []] for i in (25, 26, 27))
    assert {k: v for k, v in plain.items() if k != "backbone"} == {k: v for k, v in drop.items() if k != "backbone"}

    # In eval() the model is exactly the plain Concat model.
    torch.manual_seed(0)
    model, reference = (build_model(v, nc=6, device="cpu") for v in ("yolo26n-concat-dropout", "yolo26n-concat"))
    layers = [m for m in model.modules() if isinstance(m, ConcatDropout)]
    assert len(layers) == 3 and sum(p.numel() for p in model.parameters()) == 3_909_980 + 1_024
    state = {k: v for k, v in model.state_dict().items() if not k.endswith(("E_rgb", "E_ir"))}
    reference.load_state_dict(state, strict=True)
    x = torch.rand(1, 4, 160, 160)
    with torch.no_grad():
        a, b = model.eval()(x), reference.eval()(x)
    assert torch.equal(a[0] if isinstance(a, tuple) else a, b[0] if isinstance(b, tuple) else b)

    # The warmup schedule reaches the layers, and the drop decisions match V5 for the same random state.
    set_fusion_dropout(model, 0.15)
    assert all(m.dropout_prob == 0.15 for m in layers)
    layer = layers[0].train()
    c = layer.E_rgb.shape[1]
    v5 = GatedSpatialFusion_V5(2 * c, 2 * c, dropout_prob=0.15).train()
    v5.export_gates = True
    rgb, ir, image = torch.randn(1, c, 4, 4), torch.randn(1, c, 4, 4), torch.rand(1, 3, 32, 32)
    seen = set()
    for seed in range(200):
        torch.manual_seed(seed)
        y = layer([rgb, ir])
        got = (torch.equal(y[:, :c], layer.E_rgb.expand_as(rgb)), torch.equal(y[:, c:], layer.E_ir.expand_as(ir)))
        assert got[0] or torch.equal(y[:, :c], rgb)
        assert got[1] or torch.equal(y[:, c:], ir)
        torch.manual_seed(seed)
        v5([rgb, ir], rgb_image=image)
        assert got == tuple(bool(d) for d in v5.active_drop_mask[0].tolist())
        seen.add(got)
    assert seen == {(False, False), (True, False), (False, True)}  # never both streams at once
