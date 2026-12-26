# Architecture Specification (`YOLOv11x-RGBT-Gated-V3`)

This document describes the **verified architecture** implemented in [`YOLOv11-RGBT/ultralytics/cfg/models/11-RGBT/yolo11x-RGBT-gated-v3.yaml`](../YOLOv11-RGBT/ultralytics/cfg/models/11-RGBT/yolo11x-RGBT-gated-v3.yaml), [`YOLOv11-RGBT/ultralytics/nn/modules/block.py`](../YOLOv11-RGBT/ultralytics/nn/modules/block.py), and [`YOLOv11-RGBT/ultralytics/nn/tasks.py`](../YOLOv11-RGBT/ultralytics/nn/tasks.py).

## 1. End-to-End Pipeline

1. **Multi-Spectral Input (`B, C_in, H, W`):**
   - Configured with `ch: 4` (`[R, G, B, T]`) or `use_simotm="RGBRGB6C"` (`[R, G, B, T_0, T_1, T_2]`).
   - `L00` (`nn.Identity`, replacing deprecated `Silence`) passes the raw multi-channel tensor to both stream selectors.
   - `L01` (`SilenceChannel(0, 3)`) extracts the 3-channel RGB image `(B, 3, H, W)`.
   - `L11` (`SilenceChannel(3, 4)`) extracts the single-channel thermal map `(B, 1, H, W)`. (When 6-channel `RGBRGB6C` inputs are supplied, only channel `3` enters the thermal stem.)
2. **Dual-Stream Backbones (`L02..L10` RGB, `L12..L20` Thermal):**
   - Independent CSPDarknet/C3k2 backbones extract modality-specific features at strides `8`, `16`, and `32` (`P3/8`, `P4/16`, `P5/32`).
   - Under YOLOv11x scaling (`depth=1.00, width=1.50, max_channels=512`), `make_divisible(min(c, 512) * 1.5, 8)` yields `768` channels at `P3`, `P4`, and `P5` for **both** streams (`80x80x768`, `40x40x768`, `20x20x768` for `640x640` input).
   - RGB backbone (`L02..L10`): `23,505,696` parameters (`27.76%`).
   - Thermal backbone (`L12..L20`): `23,503,968` parameters (`27.76%`; `1,728` fewer parameters due to `1`-channel vs. `3`-channel stem convolution).
3. **Multi-Scale Gated Spatial Fusion Bridge (`L21..L23`):**
   - Three `GatedSpatialFusion_V3` modules fuse `[L06, L16]` (`P3/8`), `[L08, L18]` (`P4/16`), and `[L10, L20]` (`P5/32`).
   - Combined fusion parameters: `3,848,475` (`4.54%` of model total).
   - `DetectionModel._predict_once` (`tasks.py:182-185`) injects `rgb_image=input_img[:, :3]` into every `GatedSpatialFusion` / `GatedSpatialFusion_V3` forward call for illumination estimation.
4. **Unified Neck & Detection Head (`L24..L38`):**
   - `L24` (`SPPF`, `1024->768`) + `L25` (`C2PSA`) refine fused `P5` features.
   - `L26..L37` implement the PANet top-down and bottom-up feature pyramid across `P3` (`384ch`), `P4` (`768ch`), and `P5` (`768ch`).
   - `L38` (`Detect`) predicts `(B, 4 + nc, 8400)` box distributions + class logits (`80x80 + 40x40 + 20x20 = 8,400` anchors at `640x640`).
   - Neck + Head combined: `33,821,779` parameters (`39.94%`).

## 2. Exact Tensor & Parameter Breakdown (`640x640`, `nc=1`)

| Index | Module | `from` | Output Shape | Parameters | Role |
|---:|---|---|---|---:|---|
| `0` | `nn.Identity` | `-1` | `(B, 4, 640, 640)` | `0` | Input multiplexer |
| `1..10` | RGB Backbone (`SilenceChannel(0,3)` + `Conv`/`C3k2`) | `0..-1` | `P3: (B,768,80,80)`, `P4: (B,768,40,40)`, `P5: (B,768,20,20)` | `23,505,696` | Visible feature extraction |
| `11..20` | IR Backbone (`SilenceChannel(3,4)` + `Conv`/`C3k2`) | `0..-1` | `P3: (B,768,80,80)`, `P4: (B,768,40,40)`, `P5: (B,768,20,20)` | `23,503,968` | Thermal feature extraction |
| `21` | `GatedSpatialFusion_V3(1536, 384)` | `[6, 16]` | `(B, 384, 80, 80)` | `1,479,945` | `P3/8` gated fusion + `1x1` projection |
| `22` | `GatedSpatialFusion_V3(1536, 768)` | `[8, 18]` | `(B, 768, 40, 40)` | `1,184,265` | `P4/16` gated fusion (`Identity` proj.) |
| `23` | `GatedSpatialFusion_V3(1536, 768)` | `[10, 20]` | `(B, 768, 20, 20)` | `1,184,265` | `P5/32` gated fusion (`Identity` proj.) |
| `24..37` | `SPPF` + `C2PSA` + PANet Neck | `-1` | `P3: 384`, `P4: 768`, `P5: 768` | `30,675,072` | Multi-scale aggregation |
| `38` | `Detect(nc=1)` | `[31, 34, 37]` | `(B, 5, 8400)` | `3,146,707` | Anchor-free decoupled head |
| **Total** | **39 Layers** | — | **`8,400` anchors** | **`84,679,918`** | **`162.24 GMACs` / `324.48 GFLOPs`** |

## 3. Training & Auxiliary Components

- **`MCFTrainer` (`train_near_model_gated.py`, `train_far_model_gated.py`):** Enables `export_gates = True` on all `GatedSpatialFusion_V3` layers, applies gradient clipping (`max_norm = 10.0`), patches `v8DetectionLoss.bbox_decode` for device safety, and clears `active_gate_weights` at epoch boundaries.
- **`GatedDetectionLoss` (`gate_supervision.py`):** Wraps `v8DetectionLoss` with an illumination-guided MSE penalty (`lambda_gate = 0.05`) on spatial-mean gate weights and clears `active_gate_weights` in a `finally` block so EMA `deepcopy` never retains autograd graphs.
- **Pair Integrity Filter (`YOLOv11-RGBT/ultralytics/data/base.py`):** Filters out visible images lacking matching thermal pairs at dataset initialization before label caching.
