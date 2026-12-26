#!/usr/bin/env python3
"""
Train Far-View Gated Mid-Fusion Model (Near -> Far Domain Adaptation)
=====================================================================
Starts from near-view gated weights (when available) or FLIR pretrained RGB-T weights
and fine-tunes end-to-end on the far-view split with small-object augmentations.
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
        try:
            from gate_supervision import GatedDetectionLoss

            print("[MCFTrainer] Wrapping loss with GatedDetectionLoss (weight=0.05).")
            return GatedDetectionLoss(self.model, loss)
        except ImportError:
            print("[MCFTrainer] gate_supervision not found; falling back to base loss.")
            return loss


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
    from ultralytics.nn.modules.block import GatedSpatialFusion_V3

    for m in model.modules():
        if isinstance(m, GatedSpatialFusion_V3):
            m.active_gate_weights = None


def parse_args():
    parser = argparse.ArgumentParser(description="Train Far-View YOLOv11x Gated Mid-Fusion Model")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "datasets/vtmot_far/far_view_clean.yaml")
    parser.add_argument(
        "--model-yaml",
        type=Path,
        default=YOLO_RGBT_DIR / "ultralytics/cfg/models/11-RGBT/yolo11x-RGBT-gated-v3.yaml",
    )
    parser.add_argument(
        "--near-weights",
        type=Path,
        default=PROJECT_ROOT / "runs/gated_experiment/near_view_gated_phase1/weights/best.pt",
    )
    parser.add_argument(
        "--flir-weights",
        type=Path,
        default=PROJECT_ROOT / "weights/FLIR_aligned3C-yolo11x-RGBT-midfusion-MCF-e300-16-lr0=0.01-warmup_epochs1-SGD.pt",
    )
    parser.add_argument("--runs-dir", type=Path, default=PROJECT_ROOT / "runs/far_gated_deployment")
    parser.add_argument("--name", default="far_view_gated_v1")
    parser.add_argument("--device", default="0")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--cache", default="disk", choices=["ram", "disk", "false"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--amp", action="store_true", default=True)
    return parser.parse_args()


def train(args):
    cache_mode = False if args.cache == "false" else args.cache
    device = int(args.device) if str(args.device).isdigit() else args.device

    last_ckpt = args.runs_dir / f"{args.name}/weights/last.pt"
    resume_flag = False

    if last_ckpt.exists():
        print(f"[RESUME] Found checkpoint: {last_ckpt}")
        model = YOLO(str(last_ckpt))
        resume_flag = True
    elif args.near_weights.exists():
        print(f"[TRANSFER] Loading near-view gated weights: {args.near_weights}")
        model = YOLO(str(args.near_weights))
    else:
        print(f"[FALLBACK] Near weights not found; initializing from YAML: {args.model_yaml}")
        model = YOLO(str(args.model_yaml))
        if args.flir_weights.exists():
            print(f"[TRANSFER] Loading FLIR RGB-T weights: {args.flir_weights}")
            ckpt = torch.load(str(args.flir_weights), map_location="cpu")
            if "model" in ckpt:
                chk_sd = ckpt["model"].state_dict()
                mdl_sd = model.model.state_dict()
                filtered = {k: v for k, v in chk_sd.items() if k in mdl_sd and v.shape == mdl_sd[k].shape}
                if filtered:
                    model.model.load_state_dict(filtered, strict=False)
                    print(f"[TRANSFER] Loaded {len(filtered)}/{len(mdl_sd)} compatible layers.")

    config = {
        "model": str(last_ckpt) if resume_flag else str(args.model_yaml),
        "data": str(args.data),
        "epochs": args.epochs,
        "imgsz": 640,
        "batch": args.batch,
        "device": device,
        "use_simotm": "RGBRGB6C",
        "channels": 6,
        "pairs_rgb_ir": ["_rgb_", "_ir_"],
        "optimizer": "SGD",
        "lr0": 0.005,
        "lrf": 0.01,
        "cos_lr": True,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "warmup_epochs": 2,
        "warmup_bias_lr": 0.05,
        "amp": args.amp,
        "mosaic": 1.0,
        "mixup": 0.15,
        "copy_paste": 0.1,
        "scale": 0.7,
        "close_mosaic": 10,
        "patience": 15,
        "save_period": 5,
        "freeze": None,
        "project": str(args.runs_dir),
        "name": args.name,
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
            val_imgs = sorted(glob.glob(str(val_dir / "*_rgb_*.jpg")))
            if val_imgs:
                from visualize_gates import visualize_gates

                ir_candidate = val_imgs[0].replace("_rgb_", "_ir_")
                save_path = trainer.save_dir / f"gate_viz_epoch_{epoch}.png"
                try:
                    visualize_gates(
                        trainer.model,
                        rgb_path=val_imgs[0],
                        ir_path=ir_candidate if os.path.exists(ir_candidate) else None,
                        save_path=str(save_path),
                    )
                except Exception as exc:
                    print(f"[WARN] Gate visualization skipped: {exc}")

    trainer = MCFTrainer(overrides=config, mcf_model=None if resume_flag else model.model)
    trainer.add_callback("on_train_start", _on_train_start)
    trainer.add_callback("on_train_epoch_end", on_train_epoch_end)
    trainer.train()

    print(f"\n[DONE] Far-view gated training complete: {args.runs_dir / args.name / 'weights/best.pt'}")


if __name__ == "__main__":
    train(parse_args())
