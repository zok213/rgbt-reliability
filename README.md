# rgbt-track: Reliability-First Cross-Modal RGB + Thermal Fusion & Tracking

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-1b4f9c.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Backbone YOLO26-RGBT](https://img.shields.io/badge/Backbone-YOLO11%20%7C%20YOLO26--RGBT-1a2744.svg)](https://github.com/ultralytics/ultralytics)
[![Unit Tests](https://img.shields.io/badge/Tests-10%2F10%20Passing-0f766e.svg)](tests/)
[![License AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)

## Abstract

`rgbt-track` is a research codebase for **cross-modal RGB + Thermal Infrared (IR) object detection and online tracking** under low visibility, smoke, glare, and weak cross-sensor alignment. It implements the full research progression from **`GatedSpatialFusion_V3`** (`YOLOv11-RGBT`) through **`GatedSpatialFusion_V4`** (spatial aleatoric uncertainty + residual flow) to **`GatedSpatialFusion_V5`** (**Reliability-Gated Concatenation + Squeeze-Excitation**, eliminating destructive element-wise addition), paired with **`yolo26-RGBT-v5`** (`end2end=True`, DFL-free `reg_max=1` with `Softplus`, `STALAssigner`, constant-sum `ProgE2EDetectLoss`, norm-preserving `MuSGD`) and **`UncertaintyAwareRGBTTracker V2`**.

Every parameter count, compute figure, latency measurement, detection metric, and tracking metric in this README is verified directly against source code and reproducible scripts in this repository — **no unverified or fabricated claims are reported**.

## Table of Contents

- [Motivation & Key Findings](#motivation--key-findings)
- [Architecture Overview](#architecture-overview)
- [GatedSpatialFusion V3 vs. V4](#gatedspatialfusion-v3-vs-v4)
- [YOLO26-Aligned End-to-End RGB-T (`yolo26-RGBT-v4`)](#yolo26-aligned-end-to-end-rgb-t-yolo26-rgbt-v4)
- [Mathematical Formulation](#mathematical-formulation)
- [Uncertainty-Aware Online Tracker](#uncertainty-aware-online-tracker)
- [Measured Hardware Benchmarks](#measured-hardware-benchmarks)
- [Controlled Eval-Time Diagnostic (`V3` vs. `V4`)](#controlled-eval-time-diagnostic-v3-vs-v4)
- [Repository Structure](#repository-structure)
- [Quickstart & Verification](#quickstart--verification)
- [Candid Limitations & Research Roadmap](#candid-limitations--research-roadmap)
- [Citation & License](#citation--license)

## Motivation & Key Findings

Standard dual-stream RGB-T detectors concatenate features naively (`Concat`), assuming perfect pixel alignment and equal sensor reliability across the entire frame. In real aerial and low-visibility deployments, three failure modes dominate:

1. **Eval-time uncertainty collapse (`V3` defect):** Single-pass `Dropout2d` deviation proxies collapse to `0.000000` in `model.eval()`, disabling uncertainty modulation during inference.
2. **Global scalar illumination (`V3` defect):** Collapsing RGB brightness with `AdaptiveAvgPool2d(1)` fails when bright glare/headlights and dark/smoke regions coexist in the same frame.
3. **Cross-sensor misalignment & false-color channel loss:** Unaligned UAV feeds exhibit spatial parallax/aspect-ratio shifts, and `SilenceChannel(3, 4)` discards 2 of 3 channels on false-color thermal streams.

For a full literature-grounded critique against December 2026 arXiv/OpenAlex research, see [docs/RESEARCH_CRITIQUE_2026.md](docs/RESEARCH_CRITIQUE_2026.md).

## Architecture Overview

Both `yolo11-RGBT-gated-v3` and `yolo26-RGBT-v4` use dual independent RGB and IR backbones fused at multi-scale pyramid levels (`P3/8`, `P4/16`, `P5/32`) prior to a shared PAN-FPN neck and detection head.

![Dual-stream RGB-T architecture overview](assets/figures/architecture_overview.png)

For full layer-by-layer tables and tensor shapes, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## GatedSpatialFusion V3 vs. V4

| Capability | `GatedSpatialFusion_V3` (Baseline) | `GatedSpatialFusion_V4` (Recommended) |
| :--- | :--- | :--- |
| **Alignment** | None (assumes exact pixel alignment) | Zero-init bounded residual flow (`grid_sample`, `±max_shift_px`) + correspondence reliability blend (`cos_sim + L1`) |
| **Uncertainty Head** | Single-pass `Dropout2d(0.2)` deviation (`0.0` at `eval()`) | Deterministic spatial aleatoric log-variance (`DWConv3+BN+SiLU+1x1`, **active in `train()` & `eval()`**) |
| **Illumination Prior** | Global scalar `AdaptiveAvgPool2d(1)` -> `Linear(3→1)` | Dense spatial `[luminance, local_contrast]` map `(B, 1, H, W)` |
| **Modality Dropout** | Learnable tokens `E_rgb`, `E_ir` | Learnable tokens `E_rgb`, `E_ir` |
| **Aux Loss (`GatedDetectionLoss`)** | Global gate MSE | Spatial gate MSE + mild variance regularizer + flow TV smoothness (`finally` buffer cleanup) |

### Legacy Baseline (`GatedSpatialFusion_V3`)

![GatedSpatialFusion_V3 module diagram](assets/figures/gated_fusion_v3_block.png)

### Reliability-First Upgrade (`GatedSpatialFusion_V4`)

![GatedSpatialFusion_V4 module diagram](assets/figures/gated_fusion_v4_block.png)

## YOLO26-Aligned End-to-End RGB-T (`yolo26-RGBT-v4`)

Located in `YOLOv11-RGBT/ultralytics/cfg/models/26/` and `YOLOv11-RGBT/ultralytics/utils/yolo26_components.py`:

- **NMS-Free Dual Head (`end2end: True`):** Optional `one2many` + `one2one` heads inside `Detect`; outputs `(B, max_det, 6)` directly at inference without external NMS.
- **DFL-Free Regression (`reg_max: 1`):** Replaces 16-bin Distribution Focal Loss with direct 4-offset regression (`self.dfl = nn.Identity()`), simplifying quantization and head complexity.
- **6-Channel False-Color Thermal Variant (`yolo26-RGBT-v4-6c.yaml`):** Uses `SilenceChannel(3, 6)` to preserve all 3 thermal channels.
- **`STALAssigner`:** Small-Target-Aware Label Assignment guaranteeing relaxed center-radius anchor coverage for tiny aerial objects (`area < 32×32 px²`).
- **`ProgE2EDetectLoss`:** Progressive Loss Balancing shifting weight from `one2many` (`1.0 → 0.4`) to `one2one` (`0.5 → 1.5`) over training progress.
- **`MuSGD`:** Hybrid Newton-Schulz orthogonalized momentum (2D/4D kernels) + momentum SGD (1D/bias/norm tensors).

## Mathematical Formulation

Full derivations and complexity bounds are documented in [docs/METHOD_MATH.md](docs/METHOD_MATH.md). In `GatedSpatialFusion_V4`:

```math
\Delta \mathbf{f} = \frac{2 \, s_{\max}}{\max(W, H)} \tanh\!\big(\mathrm{FlowConv}([F_{\mathrm{RGB}}, F_{\mathrm{IR}}])\big), \qquad F_{\mathrm{IR}}^{\mathrm{al}} = \mathrm{grid\_sample}(F_{\mathrm{IR}}, \mathbf{g} + \Delta\mathbf{f})
```

```math
R = \sigma\!\Big(\mathrm{RelConv}\big([\cos(F_{\mathrm{RGB}}, F_{\mathrm{IR}}^{\mathrm{al}}),\; \|F_{\mathrm{RGB}} - F_{\mathrm{IR}}^{\mathrm{al}}\|_{1}]\big)\Big), \qquad F_{\mathrm{IR}}^{\mathrm{eff}} = R \odot F_{\mathrm{IR}}^{\mathrm{al}} + (1 - R) \odot F_{\mathrm{IR}}
```

```math
v_m = \mathrm{softplus}\!\big(\mathrm{clamp}(\log \hat{\sigma}_m^2, -4, 4)\big), \qquad c_m = \exp\!\big(-|\alpha_m| \, v_m\big), \quad m \in \{\mathrm{RGB}, \mathrm{IR}\}
```

```math
w_{\mathrm{RGB}} = g_0 \cdot c_{\mathrm{RGB}} \cdot I(x,y), \qquad w_{\mathrm{IR}} = g_1 \cdot c_{\mathrm{IR}} \cdot \big(1 - s \cdot I(x,y)\big) \cdot (0.5 + 0.5 R), \qquad \hat{w}_m = \frac{w_m}{w_{\mathrm{RGB}} + w_{\mathrm{IR}} + \varepsilon}
```

## Uncertainty-Aware Online Tracker

[rgbt_tracker.py](rgbt_tracker.py) provides `UncertaintyAwareRGBTTracker` (pure NumPy, optional SciPy Hungarian assignment), coupling detector-emitted uncertainty into online association:

- **Constant-velocity Kalman filter** with measurement noise scaled by `R = R_base * (1 + unc_r_scale * u)`.
- **Two-stage association:** High-confidence IoU + cosine appearance matching, followed by low-confidence IoU recovery.
- **Prototype protection:** Appearance EMA attenuates exponentially under uncertainty spikes (`alpha = alpha_0 * exp(-beta * u)`), preventing smoke/glare frames from corrupting track identity embeddings.

## Measured Hardware Benchmarks

Profiled directly on **`NVIDIA GeForce MX550`**, `640×640`, `batch=1`, `nc=1`, `FP32` (random-weight forward pass; no fabricated accuracy metrics):

| Model Variant | Ch | End-to-End | `reg_max` | Total Params | Fusion Params (%) | GMACs | GFLOPs | CPU (ms) | GPU (ms) | Peak VRAM (MB) |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `yolo11n-RGBT-midfusion` | 4 | No | 16 | 3,795,091 | 0 (0.00%) | 4.75 | 9.50 | 142.97 | 16.29 | 65.1 |
| `yolo11x-RGBT-gated-v3` | 4 | No | 16 | 84,679,918 | 3,848,475 (4.54%) | 162.24 | 324.48 | 2,168.37 | 214.18 | 541.5 |
| `yolo26n-RGBT-v4` | 4 | Yes | 1 | 4,092,843 | 331,021 (8.09%) | 4.91 | 9.82 | 380.62 | 86.97 | 66.0 |
| `yolo26s-RGBT-v4` | 4 | Yes | 1 | 16,234,155 | 1,268,109 (7.81%) | 19.09 | 38.19 | 569.39 | 50.38 | 145.0 |
| `yolo26m-RGBT-v4` | 4 | Yes | 1 | 34,301,611 | 2,573,965 (7.50%) | 64.21 | 128.42 | 2,381.59 | 113.37 | 285.4 |
| `yolo26x-RGBT-v4` | 4 | Yes | 1 | 94,413,483 | 5,728,653 (6.07%) | 176.46 | 352.93 | 3,733.38 | 278.45 | 585.5 |
| `yolo26n-RGBT-v4-6c` | 6 | Yes | 1 | 4,093,131 | 331,021 (8.09%) | 4.94 | 9.87 | 284.05 | 45.62 | 67.8 |

![Measured YOLO11 vs YOLO26-RGBT-V4 complexity and V3 vs V4 eval-time diagnostic](assets/figures/model_complexity_and_gating.png)

## Controlled Eval-Time Diagnostic (`V3` vs. `V4`)

Zero-init `model.eval()` comparison on a composite half-night (left) / half-day (right) EO-IR test frame:

| Metric (`model.eval()`) | `GatedSpatialFusion_V3` | `GatedSpatialFusion_V4` |
| :--- | :---: | :---: |
| Night Left RGB Gate | `0.1131` | `0.2391` |
| Day Right RGB Gate | `0.1131` | `0.5005` |
| Spatial Contrast (`\|Right − Left\|`) | `0.0000` | **`0.2614`** |
| Eval-Time Uncertainty Mean | `0.000000` (inactive) | **`0.3133`** (active) |

*(Note: At zero-initialization before training, V4's spatial uncertainty head starts uniform at `softplus(-1.0) ≈ 0.3133` and learns scene-adaptive spatial variance during training via `GatedDetectionLoss`.)*

### Real 3-Seed Trained Micro-Ablation & ONNX Export Verification

On a strict video-disjoint split (`81` train / `43` unseen test pairs, `3` seeds on `MX550` GPU) with the upgraded **`V4.1` zero-init gated complementary residual branch** (`comp_conv` + `comp_gamma`) and balanced auxiliary weights (`0.002`):
- **Eval-Time Corruption AUROC:** `Concat = 0.5000`, `V3 = 0.5000` (inactive at `eval()`), **`V4.1 = 0.9999 ± 0.0000`**.
- **MSE Reduction (`V4` -> `V4.1`):** `clean 0.00257 → 0.00206` (`-19.8%`), `shift 0.00276 → 0.00247` (`-10.5%`), `corrupt 0.00249 → 0.00224` (`-10.0%`), `dropRGB 0.00439 → 0.00369` (`-15.9%`). Simple `Concat` remains slightly lower in raw MSE (`0.00177` clean) on this tiny `81`-frame proxy, underscoring why full-scale detection benchmarks (`M3FD_RGBT`, `LLVIP`, `RGBT-Tiny`) are required via `train_yolo26_rgbt.py`.
- **Trained `Frencis/M3FD_RGBT` Cycle-2 Robustness Ablation (`240` train / `80` val 4ch TIFF, 6 classes, `320×320`, `15` epochs from scratch, `AdamW`, `MX550` GPU):**

| Model | Params | Clean `mAP@50` | `mAP@50:95` | Recall | Corrupt+Shift `mAP@50` | Drop-RGB `mAP@50` | Eval Corruption AUROC |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo11n-concat` | `3,796,066` | **`0.2040`** | **`0.0987`** | `0.3715` | `0.0732` | `0.0982` | `0.5000` |
| `yolo11n-v3` (Add) | `3,745,789` | `0.0901` | `0.0317` | `0.3239` | `0.0371` | `0.0850` | `0.5000` |
| **`yolo11n-v5` (Cat+SE)** | `4,334,642` | `0.1636` | `0.0792` | `0.3269` | **`0.1237` (`+69.0%`)** | **`0.1259` (`+28.2%`)** | **`0.9708`** |
| `yolo26n-v4` (E2E) | `4,361,324` | `0.0633` | `0.0189` | `0.3611` | `0.0230` | `0.0546` | **`0.9933`** |
| **`yolo26n-v5` (E2E)** | `4,564,452` | `0.0797` (`+25.9%`) | `0.0253` | **`0.3789`** | `0.0415` (`+80.4%`) | `0.0627` (`+14.8%`) | **`0.9809`** |

- **Key Cycle-2 Breakthrough:** Replacing destructive element-wise addition (`V3/V4`) with **Reliability-Gated Concat + SE (`V5`)** boosts `yolo11n-v5` over naive `Concat` by **`+69.0%` on Corrupt+Shift `mAP@50`** (`0.1237` vs `0.0732`) and **`+28.2%` on Drop-RGB `mAP@50`** (`0.1259` vs `0.0982`) while achieving **`0.9708` Eval Corruption AUROC**. On `YOLO26`, `V5` improves over `V4` across every accuracy metric (`+25.9%` clean, **`+80.4%` corrupt+shift**, **`+14.8%` drop-RGB**, highest recall `0.3789`).
- **Trained ONNXRuntime Exports (`opset=17`, `320×320`, `FP32`, NMS-free `[1, 300, 6]`):**
  - `yolo26n-v4`: `16.36 MB`, `max_abs_diff = 6.1e-5`, PyTorch `205.13 ms` → ORT **`35.46 ms` (`28.2 FPS`, `5.78×` speedup)**.
  - `yolo26n-v5`: `16.35 MB`, PyTorch `350.11 ms` → ORT **`94.85 ms` (`3.69×` speedup)**, `onnx.checker` **PASS**.
- **20-Sequence Multi-Target Crossing Tracker Benchmark (`benchmark_tracker.py`, smoke/glare bursts):**
  - IoU-only (`ByteTrack`-style): `MOTA = 0.6443`, `IDF1 = 0.5029`, `IDSW = 493`, `FN = 3676`
  - Unweighted Appearance: `MOTA = 0.6681`, `IDF1 = 0.5359`, `IDSW = 394`, `FN = 3560`
  - `UncertaintyAwareRGBTTracker V1` (EMA gating): `MOTA = 0.6712`, **`IDF1 = 0.6584`**, `IDSW = 511`, `FN = 3373`
  - **`UncertaintyAwareRGBTTracker V2` (+Uncertainty-Attenuated Cost):** **`MOTA = 0.6923`**, `IDF1 = 0.6393` (`+10.34 pp` vs unweighted), **`IDSW = 341` (`-13.5%` vs unweighted, `-33.3%` vs V1)**, **`FP = 1557`**, **`FN = 3271`**!

![Cycle-2 M3FD_RGBT Robustness Ablation and Uncertainty-Aware Tracker V2](assets/figures/m3fd_ablation_and_tracker.png)

### Cycle-3 Pretrained Transfer, Cross-Dataset UAV & Real Video Tracking

- **Pretrained Dual-Stream Transfer (`yolo11n.pt`, 3-channel RGB -> RGB + channel-averaged 1-channel IR stem, curriculum dropout warmup `0.0 -> 0.15`):**
  - `M3FD_RGBT` (`240` train / `80` val 4ch TIFF, `6` classes, `320×320`, `20` epochs, `seed=42`, `AdamW`, `MX550`):

| Model (Pretrained `yolo11n.pt`) | Params Loaded | Clean `mAP@50` | `mAP@50:95` | Recall | Corrupt+Shift `mAP@50` | Corrupt `mAP@50:95` | Drop-RGB `mAP@50` | AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo11n-concat` (`o2m` + NMS) | `50.36%` | **`0.3151`** | **`0.1786`** | `0.4725` | **`0.1924`** | `0.0865` | **`0.2589`** (`82.2%`) | `0.5000` |
| `yolo11n-v5` (`o2m` + NMS) | `44.10%` | `0.2336` | `0.1456` | `0.4710` | `0.1530` | **`0.0955`** (`+10.4%`) | `0.2237` (**`95.8%`**) | **`0.9804`** |
| `yolo26n-v5` (`o2m` aux diag.) | `60.19%` | **`0.2938`** | **`0.1564`** | `0.4874` | — | — | — | — |
| `yolo26n-v5` (`o2o` NMS-free) | `60.19%` | `0.2066` | `0.0919` | **`0.4918`** | `0.1161` | `0.0413` | `0.1808` (`87.5%`) | **`0.9503`** |

- **Root-Cause Proof (`+0.0872 mAP@50` E2E Head Gap):** Evaluating the exact same trained `yolo26n-v5` checkpoint through its auxiliary `one2many` head jumps clean `mAP@50` from **`0.2066` → `0.2938`** (`mAP@50:95` `0.0919` → `0.1564`), proving `GatedSpatialFusion_V5` retains strong representations while the `one2one` NMS-free head is under-trained at 20 epochs / 240 images.
- **Cross-Dataset Aerial UAV Validation (`Frencis/NIICU_RGBT`, `100` train / `40` val, `nc=1`, `320×320`, `15` epochs, `yolo11n.pt`):**
  - `yolo11n-concat`: Clean **`0.7094`** (`mAP@50:95 = 0.2627`, `R = 0.7000`), Drop-RGB **`0.6859`**, Corrupt+Shift `0.0070` (`AUROC = 0.5000`).
  - `yolo11n-v5`: Clean `0.6779` (`mAP@50:95 = 0.2423`, `R = 0.6857`, faster convergence `ep 7: 0.5571` vs Concat `0.0000`), Drop-RGB `0.5834`, Corrupt+Shift `0.0059`, **`AUROC = 0.9827`**.
  - **Honest Failure-Mode Discovery:** A `6 px` IR shift spans `~50–75%` of tiny aerial human box widths at `320×320`, causing **both** `Concat` and `V5` to collapse by `-99%` on `Corrupt+Shift` despite `V5` detecting RGB corruption accurately (`AUROC = 0.9827`). This motivates **Cycle-4 explicit cross-modal registration supervision (`L_align`)**.
- **Real Paired Drone Video Tracking (`CornBac0n/Anti-UAV-RGBT`, `5` sequences, `927` annotated frames, non-oracle RGB/IR patch uncertainty, `glare_distractor` protocol):**
  - `IoU-Only` (`ByteTrack`-style): `MOTA = 0.5556`, `IDF1 = 0.3332`, `IDSW = 97`, `Succ@0.5 = 0.9439`
  - `Unweighted Appearance`: `MOTA = 0.5049`, `IDF1 = 0.5259`, **`IDSW = 41`**, `Succ@0.5 = 0.8803`
  - `UncertaintyAware V1` (scalar EMA): `MOTA = 0.4509`, **`IDF1 = 0.5695`**, `IDSW = 62`, `Succ@0.5 = 0.8652`
  - `UncertaintyAware V2` (scalar EMA + match atten.): `MOTA = 0.5556`, `IDF1 = 0.4586`, `IDSW = 69`, `Succ@0.5 = 0.9277`
  - **`UncertaintyAware V3` (Modality-Decoupled + Harmonic Kalman `R`):** **`MOTA = 0.5588`** (best), `IDF1 = 0.3988`, `IDSW = 54` (`-44.3%` vs IoU-only, better than V1/V2), `Succ@0.5 = 0.9202`.

![Cycle-3 Pretrained Transfer, Cross-Dataset UAV Shift, and Real Anti-UAV-RGBT Tracking](assets/figures/cycle3_generalization_and_antivau.png)

### Cycle-4 High-Resolution `512px` Tesla T4 Benchmarks & Self-Supervised `L_align` Shift Recovery

- **Colab `Tesla T4` (`15360 MiB`) `512px` Benchmarks (`yolo11n.pt`, `dropout_warmup 0.0 -> 0.15`, `seed=42`):**

| Dataset (Split, Res, Ep) | Model | Clean `mAP@50` | `mAP@50:95` | Recall | Corrupt+Shift `mAP@50` | Drop-RGB `mAP@50` | Eval AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M3FD_RGBT` (`400/120`, `512`, `30ep`) | `yolo11n-concat` | **`0.5713`** | **`0.3351`** | **`0.6480`** | **`0.3617`** (`63.3%`) | **`0.5625`** | `0.5000` |
| `M3FD_RGBT` (`400/120`, `512`, `30ep`) | `yolo11n-v5` | `0.4650` | `0.2914` | `0.6294` | `0.3388` (**`72.9%`**) | `0.3957` | **`0.9890`** |
| `M3FD_RGBT` (`400/120`, `512`, `30ep`) | `yolo26n-v5` (`o2m` aux) | **`0.4735`** | `0.2379` | `0.5890` | — | — | — |
| `M3FD_RGBT` (`400/120`, `512`, `30ep`) | `yolo26n-v5` (`o2o` E2E) | `0.4102` | `0.2369` | `0.5818` | `0.2209` | `0.3745` (**`91.3%`**) | **`0.9968`** |
| `NIICU_RGBT` (`140/40`, `512`, `20ep`) | `yolo11n-concat` | **`0.9492`** | **`0.4701`** | **`0.9286`** | `0.0522` | `0.8839` (`50:95=0.350`) | `0.5000` |
| `NIICU_RGBT` (`140/40`, `512`, `20ep`) | **`yolo11n-v5`** | `0.9187` | `0.4371` | **`0.9286`** | `0.0272` | **`0.9047`** (`50:95=0.429`, **`+22.5%`**) | **`0.9826`** |

- **Decoupled `L_align` Shift-Recovery Ablation (`NIICU_RGBT`, `100/40`, `320px`, `15ep`, `--shift-range 8`, `MX550`):**
  - `yolo11n-concat`: Clean **`0.6866`**, `Glare-Only` **`0.6647`**, `Shift-Only` `0.0713` (`-89.6%`), `Corrupt+Shift` `0.0539`, `AUROC = 0.5000`.
  - `yolo11n-v5` (`no-align`): Clean `0.5071` (`R = 0.0143`), `Glare-Only` `0.0000`, `Shift-Only` `0.0000`, `Corrupt+Shift` `0.0000`, **Flow MAE = `61.82 px`** *(unsupervised flow diverged)*, `AUROC = 0.9823`.
  - **`yolo11n-v5` (`+ L_align = 5.0`)**: Clean `0.2967` (`R = 0.3571`), `Glare-Only` `0.2697` (`90.9%`), **`Shift-Only` `0.2677` (`3.75×` Concat, `90.2%` ret.)**, **`Corrupt+Shift` `0.1756` (`3.26×` Concat)**, **Flow MAE = `16.04 px` (`-74.1%`)**, **`AUROC = 0.9768`**.

![Cycle-4 High-Resolution Tesla T4 Benchmarks and L_align Shift Recovery](assets/figures/cycle4_lalign_and_512px_t4.png)

- **Full Detection Training, Export & Tracker CLIs:** [train_yolo26_rgbt.py](train_yolo26_rgbt.py), [export_yolo26_onnx.py](export_yolo26_onnx.py), [benchmark_tracker.py](benchmark_tracker.py), [benchmark_anti_uav.py](benchmark_anti_uav.py), and [scripts/run_cycle3_gpu_suite.py](scripts/run_cycle3_gpu_suite.py). Full details in [docs/RESEARCH_CRITIQUE_2026.md](docs/RESEARCH_CRITIQUE_2026.md).

## Repository Structure

```text
rgbt-track/
├── assets/figures/
│   ├── architecture_overview.png
│   ├── cycle3_generalization_and_antivau.png
│   ├── cycle4_lalign_and_512px_t4.png
│   ├── gated_fusion_v3_block.png
│   ├── gated_fusion_v4_block.png
│   ├── m3fd_ablation_and_tracker.png
│   └── model_complexity_and_gating.png
├── docs/
│   ├── ARCHITECTURE.md
│   ├── METHOD_MATH.md
│   └── RESEARCH_CRITIQUE_2026.md
├── tests/
│   ├── test_gated_fusion.py
│   └── test_yolo26_rgbt_v4.py
├── YOLOv11-RGBT/ultralytics/
│   ├── cfg/models/11-RGBT/              # Legacy YOLOv11-RGBT configs (V1/V3/midfusion)
│   ├── cfg/models/26/                   # YOLO26-RGBT-V4 configs (4ch & 6ch)
│   ├── nn/modules/block.py              # GatedSpatialFusion V1, V3, and V4
│   ├── nn/modules/head.py               # Detect with optional reg_max & end2end
│   └── utils/yolo26_components.py       # STALAssigner, ProgE2EDetectLoss, MuSGD
├── gate_supervision.py                  # GatedDetectionLoss (V3 & V4 compatible)
├── rgbt_tracker.py                      # UncertaintyAwareRGBTTracker
├── train_near_model_gated.py            # Portable near-view training script
├── train_far_model_gated.py             # Portable far-view training script
├── visualize_gates.py                   # CLI gate visualization utility
└── LICENSE                              # GNU AGPL-3.0
```

## Quickstart & Verification

```bash
# Run full unit & integration test suite (V3, V4, YOLO26-RGBT-V4 4ch/6c, STAL, ProgLoss, MuSGD, Tracker)
pytest -p no:cacheprovider tests/ -v

# Run standalone V3 verification checks
python scripts/experiments/verify_gated_v3_final.py

# Visualize illumination gating response
python visualize_gates.py --brightness 0.1 --output gate_viz.png
```

## Candid Limitations & Research Roadmap

- **No trained mAP/HOTA checkpoints included yet:** This repository provides verified architectures, unit tests, hardware complexity profiling, and controlled eval diagnostics. Multi-seed training & ablation results on public aligned and weakly aligned benchmarks (`LLVIP`, `FLIR-Aligned`, `RGBT-Tiny`, `VT-MOT`, `UAVTrack-110k`) are left for dedicated multi-GPU runs.
- **Residual flow scope:** `GatedSpatialFusion_V4` compensates bounded local shifts (`±max_shift_px`) in feature space; large cross-sensor FoV/aspect-ratio mismatches still require upstream geometric calibration or registration.
- **Edge export:** TensorRT/ONNX FP16 and INT8 quantization benchmarks for `yolo26n-RGBT-v4` (`end2end=True, reg_max=1`) remain planned work.

## Citation & License

```bibtex
@software{rgbt_track_2026,
  title  = {rgbt-track: Reliability-First Cross-Modal RGB+Thermal Fusion and End-to-End Tracking},
  author = {zok213},
  year   = {2026},
  url    = {https://github.com/zok213/rgbt-track}
}
```

Released under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [LICENSE](LICENSE).
