# Architecture Specification (`rgbt-reliability`)

This document describes the verified dual-stream RGB + Thermal architectures implemented in:
- Fusion & alignment modules: [`YOLOv11-RGBT/ultralytics/nn/modules/block.py`](../YOLOv11-RGBT/ultralytics/nn/modules/block.py)
- Detection head (`end2end`, `reg_max=1` + `nn.Softplus()`): [`YOLOv11-RGBT/ultralytics/nn/modules/head.py`](../YOLOv11-RGBT/ultralytics/nn/modules/head.py)
- Model YAMLs: [`YOLOv11-RGBT/ultralytics/cfg/models/11-RGBT/`](../YOLOv11-RGBT/ultralytics/cfg/models/11-RGBT/) and [`YOLOv11-RGBT/ultralytics/cfg/models/26/`](../YOLOv11-RGBT/ultralytics/cfg/models/26/)
- Training components (`STAL`, `ProgE2EDetectLoss`, `MuSGD`): [`YOLOv11-RGBT/ultralytics/utils/yolo26_components.py`](../YOLOv11-RGBT/ultralytics/utils/yolo26_components.py)
- Auxiliary loss, coarse registration & online tracker: [`rgbt_core/gate_supervision.py`](../rgbt_core/gate_supervision.py), [`rgbt_core/registration.py`](../rgbt_core/registration.py), and [`rgbt_core/tracker.py`](../rgbt_core/tracker.py)

---

## 1. Dual-Stream Multi-Scale Pipeline

0. **Upstream Coarse Geometric Registration (`rgbt_core/registration.py`, Optional Pre-Stage):**
   - For cameras with large cross-sensor FoV, scale, rotation, or projective homography mismatch (exceeding `±max_shift_px`), `CoarseRGBTRegistrar` aligns raw IR to RGB coordinates via polarity-invariant Scharr gradient magnitude maps, optional Hann-windowed `cv2.phaseCorrelate` seeding, and multi-scale `cv2.findTransformECC` (`translation`, `euclidean`, `affine`, or `homography`) guarded by edge-energy, determinant/displacement, and masked edge-NCC safety gates.
   - `GatedSpatialFusion_V5` then handles fine local parallax within `±max_shift_px` via residual `grid_sample` flow supervised by cosine-decayed `L_align`.
1. **Input Multiplexing (`L00`, `ch: 4` or `6`):**
   - `SilenceChannel(0, 3)` extracts visible RGB `(B, 3, H, W)`.
   - `SilenceChannel(3, 4)` extracts 1-channel thermal IR `(B, 1, H, W)` (or `SilenceChannel(3, 6)` for 3-channel false-color thermal in `yolo26-RGBT-v4-6c.yaml`).
2. **Independent RGB & IR Backbones:**
   - Dual CSPDarknet/`C3k2` encoders produce multi-scale pyramid features at `P3/8`, `P4/16`, and `P5/32`.
   - In `YOLO26-RGBT-V4/V5`, both backbones include `SPPF + C2PSA` at `P5` prior to fusion.
   - `DetectionModel._predict_once` injects the raw `rgb_image = input_img[:, :3]` into every `GatedSpatialFusion` layer for illumination & local-contrast estimation.
3. **Pretrained Dual-Stream Transfer (`tools/train.py --pretrained`):**
   - Copies single-stream COCO RGB backbone weights (e.g., `yolo11n.pt`) into both RGB and IR streams (`44.1%–60.2%` of total dual-stream parameters).
   - Initializes the 1-channel IR stem kernel via `src.mean(dim=1, keepdim=True)` to preserve spatial edge filters.
4. **Shared PAN-FPN Neck & Detection Head:**
   - `yolo11-RGBT-v5` uses the standard `one2many` `Detect` head (apples-to-apples counterpart to `yolo11-RGBT-midfusion`).
   - `yolo26-RGBT-v4` / `yolo26-RGBT-v5` enable `end2end: True` (dual `one2many` / `one2one` heads outputting `(B, 300, 6)` NMS-free at inference) and `reg_max: 1` (DFL-free regression with `nn.Softplus()`).

---

## 2. Fusion Module Evolution (`V3` -> `V4` -> `V5`)

| Capability | `GatedSpatialFusion_V3` | `GatedSpatialFusion_V4` | `GatedSpatialFusion_V5` *(Recommended)* |
| :--- | :--- | :--- | :--- |
| **Alignment** | None | Bounded residual flow (`grid_sample`, `±max_shift_px`) + shared-space `GroupNorm` reliability gate `R` | Same as `V4` + cosine-decayed **`L_align`** (pairs with upstream `CoarseRGBTRegistrar`) |
| **Uncertainty Head** | `Dropout2d(0.2)` deviation *(collapses to `0.0` in `eval()`)* | Deterministic spatial aleatoric log-variance *(active in `train()` & `eval()`)* | Same as `V4` (`0.980–0.997` eval AUROC) |
| **Illumination Prior** | Global scalar `GAP(RGB)` | Dense spatial `[luminance, local_contrast]` map `(B, 1, H, W)` | Same as `V4` |
| **Aggregation** | Additive `w_r * F_r + w_t * F_t` (`2C -> C`) | Additive + zero-init gated complementary residual | **Unit-gain Reliability-Gated `Concat` (`2C`) + `Conv1x1` + `SE`** |
| **Channel Loss** | Discards `50%` width on fusion | Partially mitigated by residual branch | **Zero destructive channel addition** |
| **ONNX `opset=17`** | N/A | Verified (`16.36 MB`, `max_diff=6.1e-5`, `5.78×` CPU speedup) | Verified (`16.35 MB`, `8.1e-8` sorted-score diff, `3.69×` speedup) |

---

## 3. Model Configs Included

| Config File | Stream Ch | Fusion | `end2end` | `reg_max` | `n`-scale Params |
| :--- | :---: | :---: | :---: | :---: | ---: |
| `11-RGBT/yolo11-RGBT-midfusion.yaml` | 4 | Naive `Concat` | No | 16 | `3,796,066` *(nc=6)* |
| `11-RGBT/yolo11x-RGBT-gated-v3.yaml` | 4 | `GatedSpatialFusion_V3` | No | 16 | `3,745,789` *(nc=6)* |
| `11-RGBT/yolo11-RGBT-v5.yaml` | 4 | `GatedSpatialFusion_V5` | No | 16 | `4,334,642` *(nc=6)* |
| `26/yolo26-RGBT-v4.yaml` | 4 | `GatedSpatialFusion_V4` | Yes | 1 | `4,361,324` *(nc=6)* |
| `26/yolo26-RGBT-v4-6c.yaml` | 6 | `GatedSpatialFusion_V4` | Yes | 1 | `4,093,131` *(nc=1)* |
| `26/yolo26-RGBT-v5.yaml` | 4 | `GatedSpatialFusion_V5` | Yes | 1 | `4,564,452` *(nc=6)* |

*(See [`docs/BENCHMARKS.md`](BENCHMARKS.md) for full `n/s/m/x` parameter, GMAC, latency, and peak VRAM tables.)*

---

## 4. Online Tracking Architecture (`rgbt_core/tracker.py`)

`UncertaintyAwareRGBTTracker` implements a pure-NumPy two-stage ByteTrack-style online tracker (optional SciPy Hungarian solver) with three progressive uncertainty modes:
- **`V1`:** Exponential appearance EMA protection under uncertainty spikes + uncertainty-scaled Kalman `R`.
- **`V2`:** Adds uncertainty-attenuated matching cost during Stage-1 association (`exp(-unc_match_beta * u)`).
- **`V3` (Modality-Decoupled):** Maintains separate `rgb_embedding` / `ir_embedding` prototypes and independent `u_rgb` / `u_ir`, using exact parallel-sensor harmonic uncertainty `u_joint = (u_rgb * u_ir) / (u_rgb + u_ir + eps)` for Kalman updates so RGB-only glare never poisons clean thermal tracking.
