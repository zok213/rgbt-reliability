#!/usr/bin/env python3
"""
Train Near-View Gated Mid-Fusion Model (Phase 1 Warmup + Phase 2 Fine-Tuning)
=============================================================================
Two-phase transfer learning on near-view RGB-T imagery:
  - Phase 1: Freeze dual backbones (layers 1..20) and warm up GatedSpatialFusion_V3 + Neck/Head.
  - Phase 2: Unfreeze full network and fine-tune with SGD + cosine LR annealing.
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(os.environ.get("RGBT_PROJECT_ROOT", Path(__file__).resolve().parent)).resolve()
YOLO_RGBT_DIR = PROJECT_ROOT / "YOLOv11-RGBT"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(YOLO_RGBT_DIR) not in sys.path:
    sys.path.insert(0, str(YOLO_RGBT_DIR))

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import DEFAULT_CFG
from ultralytics.utils import loss as loss_module

# Patch v8DetectionLoss.bbox_decode for multi-device / AMP projection consistency
_original_bbox_decode = loss_module.v8DetectionLoss.bbox_decode


def _patched_bbox_decode(self, anchor_points, pred_dist):
    """Auto-move self.proj to match pred_dist device."""
    if self.use_dfl and self.proj.device != pred_dist.device:
        self.proj = self.proj.to(pred_dist.device)
    return _original_bbox_decode(self, anchor_points, pred_dist)


loss_module.v8DetectionLoss.bbox_decode = _patched_bbox_decode


class MCFTrainer(DetectionTrainer):
    """Custom trainer preserving pre-loaded RGB-T model and enabling Gate Supervision."""

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None, mcf_model=None):
        self._mcf_model = mcf_model
        super().__init__(cfg, overrides, _callbacks)

    def setup_model(self):
        """Load or retain pre-built model and enable gate export on GatedSpatialFusion_V3."""
        model = self._mcf_model if self._mcf_model is not None else super().setup_model()

        from ultralytics.nn.modules.block import GatedSpatialFusion_V3

        count = 0
        modules = model.modules() if hasattr(model, "modules") else model.model.modules()
        for m in modules:
            if isinstance(m, GatedSpatialFusion_V3):
                m.export_gates = True
                m.active_gate_weights = None
                count += 1
        print(f"[MCFTrainer] Enabled gate export on {count} GatedSpatialFusion_V3 layers.")

        if self._mcf_model is not None:
            self.model = model
            self.model.to(self.device)
            self.model.args = self.args
            return self.model
        return model

    def get_loss(self):
        """Wrap standard detection loss with illumination-aware GatedDetectionLoss."""
        loss = super().get_loss()
        from gate_supervision import GatedDetectionLoss

        print("[MCFTrainer] Wrapping loss with GatedDetectionLoss (weight=0.05).")
        return GatedDetectionLoss(self.model, loss)


def _on_train_start(trainer):
    """Apply gradient norm clipping before optimizer steps."""
    if hasattr(trainer, "optimizer") and trainer.optimizer is not None:
        orig_step = trainer.optimizer.step

        def clipped_step(closure=None):
            torch.nn.utils.clip_grad_norm_(trainer.model.parameters(), max_norm=10.0)
            return orig_step(closure)

        trainer.optimizer.step = clipped_step
        print("[Callback] Gradient clipping (max_norm=10.0) attached.")


def _clear_active_gates(model):
    """Ensure cached gate tensors are cleared before EMA/checkpoint serialization."""
    from ultralytics.nn.modules.block import GatedSpatialFusion_V3

    for m in model.modules():
        if isinstance(m, GatedSpatialFusion_V3):
            m.active_gate_weights = None


def parse_args():
    parser = argparse.ArgumentParser(description="Train Near-View YOLOv11x Gated Mid-Fusion Model")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "datasets/vtmot_near/near_view_clean.yaml")
    parser.add_argument(
        "--model-yaml",
        type=Path,
        default=YOLO_RGBT_DIR / "ultralytics/cfg/models/11-RGBT/yolo11x-RGBT-gated-v3.yaml",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=PROJECT_ROOT / "weights/FLIR_aligned3C-yolo11x-RGBT-midfusion-MCF-e300-16-lr0=0.01-warmup_epochs1-SGD.pt",
    )
    parser.add_argument("--runs-dir", type=Path, default=PROJECT_ROOT / "runs/gated_experiment")
    parser.add_argument("--device", default="0")
    parser.add_argument("--cache", default="disk", choices=["ram", "disk", "false"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--phase1-epochs", type=int, default=20)
    parser.add_argument("--phase2-epochs", type=int, default=50)
    parser.add_argument("--phase1-batch", type=int, default=16)
    parser.add_argument("--phase2-batch", type=int, default=12)
    return parser.parse_args()


def train(args):
    cache_mode = False if args.cache == "false" else args.cache
    device = int(args.device) if str(args.device).isdigit() else args.device

    phase1_name = "near_view_gated_phase1"
    last_ckpt = args.runs_dir / phase1_name / "weights/last.pt"
    resume_flag = False

    if last_ckpt.exists():
        print(f"[RESUME] Loading Phase 1 checkpoint: {last_ckpt}")
        model = YOLO(str(last_ckpt))
        resume_flag = True
    else:
        print(f"[INIT] Building model from YAML: {args.model_yaml}")
        model = YOLO(str(args.model_yaml))
        if args.weights.exists():
            print(f"[TRANSFER] Loading pretrained RGB-T weights: {args.weights}")
            ckpt = torch.load(str(args.weights), map_location="cpu")
            if "model" in ckpt:
                chk_sd = ckpt["model"].state_dict()
                mdl_sd = model.model.state_dict()
                filtered = {k: v for k, v in chk_sd.items() if k in mdl_sd and v.shape == mdl_sd[k].shape}
                if filtered:
                    model.model.load_state_dict(filtered, strict=False)
                    print(f"[TRANSFER] Loaded {len(filtered)}/{len(mdl_sd)} compatible tensors.")
        else:
            print(f"[WARN] Pretrained weights not found at {args.weights}; using random initialization.")

    # Dual RGB (layers 1..10) + IR (layers 11..20) backbones; keep fusion (21..23) & neck/head (24..38) trainable.
    freeze_layers = list(range(1, 21))

    phase1_config = {
        "model": str(last_ckpt) if resume_flag else str(args.model_yaml),
        "data": str(args.data),
        "epochs": args.phase1_epochs,
        "imgsz": 640,
        "batch": args.phase1_batch,
        "device": device,
        "use_simotm": "RGBRGB6C",
        "channels": 6,
        "pairs_rgb_ir": ["_rgb_", "_ir_"],
        "optimizer": "AdamW",
        "lr0": 0.001,
        "warmup_epochs": 1,
        "freeze": freeze_layers,
        "project": str(args.runs_dir),
        "name": phase1_name,
        "exist_ok": True,
        "cache": cache_mode,
        "workers": args.workers,
        "resume": resume_flag,
    }

    val_dir = args.data.parent / "images/val"

    def on_train_epoch_end(trainer):
        _clear_active_gates(trainer.model)
        epoch = trainer.epoch + 1
        if epoch % 5 == 0 and val_dir.exists():
            rgb_imgs = sorted(glob.glob(str(val_dir / "*_rgb_*.jpg")))
            if rgb_imgs:
                from visualize_gates import visualize_gates

                ir_candidate = rgb_imgs[0].replace("_rgb_", "_ir_")
                save_path = trainer.save_dir / f"gate_viz_epoch_{epoch}.png"
                try:
                    visualize_gates(
                        trainer.model,
                        rgb_path=rgb_imgs[0],
                        ir_path=ir_candidate if os.path.exists(ir_candidate) else None,
                        save_path=str(save_path),
                    )
                except Exception as exc:
                    print(f"[WARN] Gate visualization skipped: {exc}")

    print("\n--- PHASE 1: Frozen-Backbone Fusion & Head Warmup ---")
    trainer1 = MCFTrainer(overrides=phase1_config, mcf_model=None if resume_flag else model.model)
    trainer1.add_callback("on_train_start", _on_train_start)
    trainer1.add_callback("on_train_epoch_end", on_train_epoch_end)
    trainer1.train()

    phase2_name = "near_view_gated_phase2"
    phase2_ckpt = args.runs_dir / phase2_name / "weights/last.pt"
    if phase2_ckpt.exists():
        print(f"\n[RESUME] Loading Phase 2 checkpoint: {phase2_ckpt}")
        model2 = YOLO(str(phase2_ckpt))
        resume_phase2 = True
        phase2_src = phase2_ckpt
    else:
        best_phase1 = args.runs_dir / phase1_name / "weights/best.pt"
        if not best_phase1.exists():
            best_phase1 = args.runs_dir / phase1_name / "weights/last.pt"
        print(f"\n[START] Loading Phase 1 weights: {best_phase1}")
        model2 = YOLO(str(best_phase1))
        resume_phase2 = False
        phase2_src = best_phase1

    phase2_config = {
        "model": str(phase2_src),
        "data": str(args.data),
        "epochs": args.phase2_epochs,
        "imgsz": 640,
        "batch": args.phase2_batch,
        "device": device,
        "use_simotm": "RGBRGB6C",
        "channels": 6,
        "pairs_rgb_ir": ["_rgb_", "_ir_"],
        "optimizer": "SGD",
        "lr0": 0.0005,
        "lrf": 0.01,
        "cos_lr": True,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "mosaic": 1.0,
        "mixup": 0.15,
        "copy_paste": 0.1,
        "scale": 0.7,
        "close_mosaic": 10,
        "freeze": None,
        "project": str(args.runs_dir),
        "name": phase2_name,
        "exist_ok": True,
        "cache": cache_mode,
        "workers": args.workers,
        "resume": resume_phase2,
    }

    print("\n--- PHASE 2: Full End-to-End Fine-Tuning ---")
    trainer2 = MCFTrainer(overrides=phase2_config, mcf_model=None if resume_phase2 else model2.model)
    trainer2.add_callback("on_train_start", _on_train_start)
    trainer2.add_callback("on_train_epoch_end", on_train_epoch_end)
    trainer2.train()
    print("\n[DONE] Near-view gated training complete.")


if __name__ == "__main__":
    train(parse_args())
