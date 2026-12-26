# rgbt-track — Dual-Stream RGB-T Object Detection & Tracking (`YOLOv11x-RGBT-Gated-V3`)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-1b4f9c.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-bf4520.svg)](https://pytorch.org/)
[![YOLOv11-RGBT](https://img.shields.io/badge/Backbone-YOLOv11--RGBT-3d4f72.svg)](YOLOv11-RGBT/)
[![Tests](https://img.shields.io/badge/Unit%20Tests-Passing-2e7d32.svg)](tests/test_gated_fusion.py)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-4a6285.svg)](LICENSE)

> **Abstract.** `rgbt-track` provides a reproducible, dual-stream **RGB + Thermal (RGB-T)** mid-fusion object detection and multi-object tracking codebase built on a customized fork of Ultralytics `YOLOv11-RGBT`. Its core fusion module, `GatedSpatialFusion_V3`, dynamically combines visible and thermal pyramid features (`P3/8`, `P4/16`, `P5/32`) via learnable modality-dropout tokens, a single-pass `Dropout2d` deviation proxy, a zero-initialized `1x1` spatial gating bottleneck, and a global RGB illumination estimator with auxiliary gate supervision (`GatedDetectionLoss`). Every architectural parameter, tensor shape, equation, and hardware profile in this repository is verified directly against source code and live PyTorch execution—with zero fabricated benchmark claims.

---

## Table of Contents

- [Motivation & Scope](#motivation--scope)
- [Quantified Engineering Contributions](#quantified-engineering-contributions)
- [System Overview & Architecture](#system-overview--architecture)
- [Mathematical Formulation](#mathematical-formulation)
- [Training & Evaluation Protocol](#training--evaluation-protocol)
- [Verified Architectural & Hardware Benchmarks](#verified-architectural--hardware-benchmarks)
- [Repository Structure](#repository-structure)
- [Reproducible Quickstart](#reproducible-quickstart)
- [Candid Limitations & Future Work](#candid-limitations--future-work)
- [Citation](#citation)
- [License](#license)

---

## Motivation & Scope

Single-spectrum detectors degrade sharply across extreme illumination shifts: visible-light (`RGB`) sensors lose contrast at night, in glare, or through haze, while thermal infrared (`IR`) sensors lack fine color/texture detail and often exhibit lower native resolution or cross-spectral field-of-view mismatch. Naive concatenation mid-fusion treats both streams symmetrically regardless of scene quality and doubles neck input channels.

`rgbt-track` addresses this with **scale-aware gated mid-fusion** (`GatedSpatialFusion_V3`) integrated directly into the `YOLOv11` dual-backbone graph, paired with **illumination-aware auxiliary supervision** (`GatedDetectionLoss`) and **two-stage near-to-far domain adaptation scripts** (`train_near_model_gated.py`, `train_far_model_gated.py`).

---

## Quantified Engineering Contributions

- **Compact, Linear-Complexity Gated Fusion:** The three `GatedSpatialFusion_V3` modules (`L21`–`L23`) add **`3,848,475` parameters (`4.54%` of total)** and yield only **`+751,131` net parameters (`+0.89%`)** and **`+14.50 GFLOPs` (`+4.68%`)** over the same-scale `YOLOv11x` concatenation baseline (`83.93M` params, `309.98 GFLOPs`). Overhead over `GatedSpatialFusion` V1 is exactly **`+4,611` parameters** (learnable modality tokens `E_r`, `E_t` + scalar `alpha_scale` across three scales), scaling as `O(HW * C^2)` rather than quadratic `O((HW)^2 * C)` spatial cross-attention.
- **Autograd & EMA Serialization Integrity:** Fixed a critical bug in `gate_supervision.py` where overriding `nn.Module.__getattr__` raised `AttributeError: model` before delegating to `super().__getattr__`, and kept `active_gate_weights` gradient-attached during `train()` (detached during `eval()`) with guaranteed cleanup in a `finally` block so `GatedDetectionLoss` backpropagates into the gating network without breaking EMA `deepcopy`.
- **Correct Dual-Backbone Freezing & Portable CLI Tooling:** Corrected `train_near_model_gated.py` Phase 1 `freeze_layers` from stale MCF indices (`2..43`, which froze `GatedSpatialFusion_V3` P5 and the detection head) to the actual dual backbones (`L01`–`L20`). Removed hardcoded absolute paths across all tracked configs and scripts and added missing-IR-pair filtering at dataset initialization (`YOLOv11-RGBT/ultralytics/data/base.py`).
- **4-Channel & 6-Channel Visualization & Unit Tests:** Fixed `visualize_gates.py` to supply properly formatted 4-channel RGB+T tensors (resolving the 3-channel `SilenceChannel(3, 4)` crash) and added repeatable unit/integration tests (`tests/test_gated_fusion.py` and `scripts/experiments/verify_gated_v3_final.py`).

---

## System Overview & Architecture

![YOLOv11x-RGBT-Gated-V3 Dual-Stream Architecture Overview](assets/figures/architecture_overview.png)

At `640x640` input resolution with `nc=1`, `YOLOv11x-RGBT-Gated-V3` comprises **`39` modules (`L00`–`L38`)** and **`84,679,918` total parameters** (`162.24 GMACs` / `324.48 GFLOPs`). Under compound scaling `x: [depth=1.00, width=1.50, max_channels=512]`, both backbones output `768`-channel feature maps at `P3/8`, `P4/16`, and `P5/32`. Note that `SilenceChannel(3, 4)` extracts a single thermal channel (`index 3`) for **both** 4-channel `RGBT` and 6-channel `RGBRGB6C` inputs.

| Index | Module | `from` | Output Shape (`640x640`) | Parameters | Share | Role |
|---:|---|---|---|---:|---:|---|
| `0` | `nn.Identity` | `-1` | `(B, 4, 640, 640)` | `0` | `0.00%` | Input multiplexer (`ch=4` or `6`) |
| `1..10` | RGB Backbone (`SilenceChannel(0,3)` + `Conv`/`C3k2`) | `0..-1` | `P3: 768x80x80`, `P4: 768x40x40`, `P5: 768x20x20` | `23,505,696` | `27.76%` | Visible feature encoder |
| `11..20` | IR Backbone (`SilenceChannel(3,4)` + `Conv`/`C3k2`) | `0..-1` | `P3: 768x80x80`, `P4: 768x40x40`, `P5: 768x20x20` | `23,503,968` | `27.76%` | Thermal feature encoder (`1`-ch stem) |
| `21` | `GatedSpatialFusion_V3(1536, 384)` | `[6, 16]` | `(B, 384, 80, 80)` | `1,479,945` | `1.75%` | `P3/8` fusion + `1x1` projection |
| `22` | `GatedSpatialFusion_V3(1536, 768)` | `[8, 18]` | `(B, 768, 40, 40)` | `1,184,265` | `1.40%` | `P4/16` fusion (`Identity` proj.) |
| `23` | `GatedSpatialFusion_V3(1536, 768)` | `[10, 20]` | `(B, 768, 20, 20)` | `1,184,265` | `1.40%` | `P5/32` fusion (`Identity` proj.) |
| `24..37` | `SPPF` + `C2PSA` + PANet Neck | `-1` | `P3: 384`, `P4: 768`, `P5: 768` | `30,675,072` | `36.22%` | Multi-scale aggregation |
| `38` | `Detect(nc=1)` | `[31, 34, 37]` | `(B, 5, 8400)` | `3,146,707` | `3.72%` | Anchor-free decoupled head |
| **Total** | **39 Layers** | — | **`8,400` anchors** | **`84,679,918`** | **`100.00%`** | **`162.24 GMACs` / `324.48 GFLOPs`** |

### Internal Design of `GatedSpatialFusion_V3`

![GatedSpatialFusion_V3 Internal Computation Graph](assets/figures/gated_fusion_v3_block.png)

Unlike earlier README drafts that referenced cross-attention or 20-sample MC-Dropout, the actual module in [`YOLOv11-RGBT/ultralytics/nn/modules/block.py`](YOLOv11-RGBT/ultralytics/nn/modules/block.py) implements a lightweight **four-stage gating block**:
1. **Stochastic Modality Dropout (`p_m = 0.3`):** During training, randomly replaces either the RGB or IR feature map (never both) with learnable broadcast tokens (`E_rgb`, `E_ir`).
2. **Single-Pass `Dropout2d(0.2)` Deviation Proxy:** Replaces expensive 20-sample MC-Dropout with a single perturbation pass producing a per-sample scalar confidence multiplier (reduces to `1.0` in `model.eval()`).
3. **Zero-Initialized `1x1` Spatial Gate:** Computes two-channel pixel-wise modality logits via `Conv1x1(2C -> C) -> Conv1x1(C -> 2) -> softmax(dim=1)` starting from a neutral `0.5 / 0.5` equilibrium.
4. **Global RGB Illumination Modulation:** Estimates scalar scene brightness from `GAP(I_rgb)` (`bias = -2.0`, IR-prior init `~0.119`) and modulates the gates using learnable scalar `illum_scale` (init `0.5`).

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the complete layer-by-layer specification.

---

## Mathematical Formulation

Full derivations and edge cases are documented in [`docs/METHOD_MATH.md`](docs/METHOD_MATH.md).

**1. Modality-Token Dropout (`train` mode only, `p_m = 0.3`):** Given feature maps of shape `(B, C, H, W)` and learnable tokens initialized from `N(0, 0.3^2)`:

```math
\tilde{\mathbf{F}}_r = (1 - \tilde{d}_r)\mathbf{F}_r + \tilde{d}_r\,\mathrm{expand}(\mathbf{E}_r), \qquad
\tilde{\mathbf{F}}_t = (1 - \tilde{d}_t)\mathbf{F}_t + \tilde{d}_t\,\mathrm{expand}(\mathbf{E}_t).
```

**2. Single-Pass Uncertainty Deviation Proxy (`n_samples = 1`):**

```math
u_m = \frac{1}{CHW}\left\|\tilde{\mathbf{F}}_m - \mathrm{Dropout2d}_{0.2}(\tilde{\mathbf{F}}_m)\right\|_1 \in \mathbb{R}^{B}_{\ge 0}, \qquad
c_m = \frac{1}{1 + u_m + \epsilon}, \quad m \in \{r, t\}, \quad \epsilon = 10^{-6}.
```

**3. Illumination-Modulated Spatial Gating & Projection:**

```math
\ell = \sigma\!\left(\mathbf{w}_\ell^\top \mathrm{GAP}(\mathbf{I}_{\mathrm{rgb}}) + b_\ell\right), \qquad
\mathbf{A} = \mathrm{softmax}\!\left(\mathrm{GateConv}([\tilde{\mathbf{F}}_r \,\|\, \tilde{\mathbf{F}}_t]),\,\mathrm{dim}=1\right),
```

```math
\tilde{g}_r = \mathbf{A}_{:,0:1} \odot c_r \odot \ell, \qquad
\tilde{g}_t = \mathbf{A}_{:,1:2} \odot c_t \odot \left(1 - \ell \cdot \alpha_{\mathrm{scale}}\right), \qquad
g_m = \frac{\tilde{g}_m}{\tilde{g}_r + \tilde{g}_t + \epsilon},
```

```math
\mathbf{F}_{\mathrm{fused}} = \mathcal{P}\!\left(g_r \odot \tilde{\mathbf{F}}_r + g_t \odot \tilde{\mathbf{F}}_t\right).
```

**4. Auxiliary Illumination-Aware Gate Supervision (`GatedDetectionLoss`):** With global batch RGB mean intensity $\bar{I} \in [0, 1]$ and $L = 3$ fusion scales:

```math
\hat{\tau}_r = \mathrm{clip}(\bar{I}, 0.05, 0.90), \qquad
\hat{\tau}_t = \mathrm{clip}(1.0 - 0.5\bar{I}, 0.50, 1.00), \qquad
\tau_m = \frac{\hat{\tau}_m}{\hat{\tau}_r + \hat{\tau}_t + \epsilon},
```

```math
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{det}} + \lambda_{\mathrm{gate}} \sum_{l=1}^{L}\left(\|\bar{g}_{l,r} - \tau_r\|_2^2 + \|\bar{g}_{l,t} - \tau_t\|_2^2\right), \qquad \lambda_{\mathrm{gate}} = 0.05.
```

---

## Training & Evaluation Protocol

- **Stage 1 — Near-View Warmup (`train_near_model_gated.py`, Phase 1):** Freezes dual backbones (`layers 1..20`) and warms up `GatedSpatialFusion_V3` (`L21`–`L23`) plus the neck and detection head (`L24`–`L38`) with `AdamW` (`lr0=1e-3`, `20` epochs, `batch=16`, `warmup_epochs=1`, gradient clip `max_norm=10.0`).
- **Stage 2 — Near-View Full Fine-Tuning (`train_near_model_gated.py`, Phase 2):** Unfreezes all `39` layers and fine-tunes with `SGD` (`lr0=5e-4`, cosine `lrf=0.01`, `50` epochs, `mosaic=1.0`, `mixup=0.15`, `copy_paste=0.1`, `scale=0.7`, `close_mosaic=10`).
- **Stage 3 — Far-View Domain Adaptation (`train_far_model_gated.py`):** Transfers from near-view `best.pt` (falling back to FLIR RGB-T weights when absent) and adapts end-to-end with `SGD` (`lr0=5e-3`, cosine `lrf=0.01`, `30` epochs, AMP enabled).
- **Dataset YAML Format:** Portable relative configs live in `configs/data_kust4k.yaml`, `configs/data_vtmot.yaml`, `datasets/vtmot_near/near_view_clean.yaml`, and `datasets/vtmot_far/far_view_clean.yaml`. All scripts resolve paths relative to `Path(__file__).resolve()` or `RGBT_PROJECT_ROOT`.

---

## Verified Architectural & Hardware Benchmarks

All numbers below were **directly measured** via PyTorch `2.5.1+cu121` and `thop` at `640x640`, `batch=1`, `nc=1`, `ch=4`, **FP32** on an **`NVIDIA GeForce MX550`** laptop GPU (`3` warmup + `8` synchronized timed iterations). Full-dataset `VT-MOT` / `KUST4K` `mAP` evaluations are **not reported here** because raw external datasets and trained checkpoints are not bundled in this repository.

| Model Variant | Total Params | Fusion Params | GMACs | GFLOPs (`2x`) | Latency (FP32 ms) | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `yolo11n-RGBT-midfusion` (Concat) | `3,795,091` | `0` | `4.75` | `9.50` | `246.35` | `65.1` |
| `yolo11n-RGBT-gated` (V1) | `3,743,787` | `207,000` | `4.93` | `9.87` | `269.49` | `75.6` |
| `yolo11x-RGBT-midfusion` (Concat) | `83,928,787` | `0` | `154.99` | `309.98` | `3,369.68` | `573.5` |
| `yolo11x-RGBT-gated` (V1) | `84,675,307` | `3,843,864` | `162.24` | `324.48` | `3,580.45` | `557.8` |
| **`yolo11x-RGBT-gated-v3` (V3)** | **`84,679,918`** | **`3,848,475`** | **`162.24`** | **`324.48`** | **`3,641.96`** | **`889.4`** |

![Verified Parameter Footprint and Analytical Gating Curves](assets/figures/model_complexity_and_gating.png)

> *Note on Hardware Context:* The latency figures above reflect an entry-level `2 GB` `NVIDIA GeForce MX550` mobile GPU running unoptimized eager FP32 PyTorch—not TensorRT or a datacenter GPU (`RTX 4090` / `A100`). They are intended strictly for **apples-to-apples architectural overhead comparison** (`+61.51 ms` / `+1.7%` V3 vs. V1, `+272.28 ms` / `+8.1%` V3 vs. Concat).

---

## Repository Structure

```text
rgbt-track/
├── assets/figures/                   # Publication-grade architecture & benchmark PNGs
├── configs/                          # Portable dataset YAMLs (KUST4K, VT-MOT)
├── datasets/                         # Clean split YAMLs (near/far view; images ignored)
├── docs/
│   ├── ARCHITECTURE.md               # Verified layer-by-layer spec & tensor shapes
│   └── METHOD_MATH.md                # Exact equations & O(.) complexity analysis
├── scripts/
│   ├── dataset_utils/                # Conversion, pair audit & split utilities
│   ├── experiments/                  # Verification suite & Kaggle far-view template
│   └── training_archive/             # Legacy ablation training scripts
├── tests/
│   └── test_gated_fusion.py          # Pytest suite (UQ proxy, gating, loss, deepcopy)
├── YOLOv11-RGBT/                     # Modified Ultralytics fork (GatedSpatialFusion V1/V3)
├── gate_supervision.py               # GatedDetectionLoss (illumination-aware aux loss)
├── mcf_utils.py                      # MCFTrainer & bbox_decode device patch
├── train_near_model_gated.py         # Two-phase near-view training CLI
├── train_far_model_gated.py          # Far-view domain adaptation training CLI
├── visualize_gates.py                # Per-scale RGB/IR gate weight visualizer
├── LICENSE                           # GNU AGPL-3.0 (aligned with Ultralytics fork)
└── README.md
```

---

## Reproducible Quickstart

```bash
# 1. Clone repository
git clone https://github.com/zok213/rgbt-track.git
cd rgbt-track

# 2. Install dependencies (editable fork recommended)
pip install -r YOLOv11-RGBT/requirements.txt
pip install -e YOLOv11-RGBT --no-deps

# 3. Run automated unit & integration tests (no external dataset required)
pytest tests/test_gated_fusion.py -v
python scripts/experiments/verify_gated_v3_final.py

# 4. Visualize per-scale gate weights (synthetic dark test or paired images)
python visualize_gates.py --brightness 0.1 --output gate_viz_dark.png
python visualize_gates.py --rgb path/to/rgb.jpg --ir path/to/ir.png --output gate_viz_pair.png

# 5. Train near-view (Phase 1 warmup + Phase 2 fine-tune) & far-view adaptation
python train_near_model_gated.py --data datasets/vtmot_near/near_view_clean.yaml --device 0 --cache disk
python train_far_model_gated.py --data datasets/vtmot_far/far_view_clean.yaml --device 0 --cache disk --batch 16
```

---

## Candid Limitations & Future Work

1. **Inference-Time Uncertainty Proxy Collapse:** Because `estimate_uncertainty` uses `nn.Dropout2d(p=0.2)` directly, `model.eval()` disables dropout and yields `u_m = 0` (`c_m ≈ 1.0`). Replacing it with a deterministic spatial reliability head or learned heteroscedastic variance branch is a high-priority improvement.
2. **Unused Thermal Channels under `RGBRGB6C`:** `SilenceChannel(3, 4)` selects only channel index `3`, discarding channels `4`–`5` when 3-channel false-color or replicated thermal images are loaded. Expanding the IR stem to `3` channels when false-color Ironbow palettes carry encoded intensity gradients could preserve additional signal.
3. **Initialization Sensitivity of `illum_estimator`:** Because `weight ~ N(0, 0.01^2)` and `bias = -2.0`, an untrained `GatedSpatialFusion_V3` module starts slightly IR-biased (`RGB=0.112`, `IR=0.888`) and can exhibit flat or slightly inverted luminance response until `GatedDetectionLoss` trains positive luminance weights.
4. **Cross-Spectral Spatial Misalignment:** Uncalibrated UAV EO/IR rigs routinely exhibit aspect-ratio differences (`16:9` vs. `5:4`), zoom/FoV mismatch, and ~1-second temporal skew between separate H.264 streams. Adding explicit homography registration or deformable cross-modal alignment prior to `GatedSpatialFusion_V3` is essential before field deployment.
5. **External Benchmark Evaluation:** Full-epoch `VT-MOT` and `KUST4K` detection/tracking evaluations (`mAP@50`, `mAP@50:95`, `MOTA`, `IDF1`, `HOTA`) and ablation studies comparing Concat vs. V1 vs. V3 remain to be executed on datacenter GPUs and logged with reproducible CSV artifacts.

---

## Citation

If you use `rgbt-track` or `GatedSpatialFusion_V3` in your research, please cite:

```bibtex
@software{rgbt_track_2026,
  author       = {zok213},
  title        = {rgbt-track: Dual-Stream RGB-T Object Detection with GatedSpatialFusion\_V3},
  year         = {2026},
  url          = {https://github.com/zok213/rgbt-track},
  license      = {AGPL-3.0}
}
```

---

## License

This repository is distributed under the **GNU Affero General Public License v3.0 (`AGPL-3.0`)** — see [`LICENSE`](LICENSE) — matching the bundled Ultralytics `YOLOv11-RGBT` fork (`YOLOv11-RGBT/LICENSE`).
