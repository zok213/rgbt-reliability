# rgbt-reliability: Reliability-First Cross-Modal RGB + Thermal Fusion, Registration & Tracking

[![CI](https://github.com/zok213/rgbt-reliability/actions/workflows/ci.yml/badge.svg)](https://github.com/zok213/rgbt-reliability/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-1b4f9c.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Backbone YOLO26-RGBT](https://img.shields.io/badge/Backbone-YOLO11%20%7C%20YOLO26--RGBT-1a2744.svg)](https://github.com/ultralytics/ultralytics)
[![Unit Tests](https://img.shields.io/badge/Tests-23%2F23%20Passing-0f766e.svg)](tests/)
[![License AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)

## Abstract

`rgbt-reliability` is an open, reproducible research codebase for **cross-modal RGB + Thermal Infrared (IR) object detection, self-supervised shift registration, and online tracking** under glare, smoke, sensor dropout, and weak cross-sensor alignment. It documents a rigorous 4-cycle progression from **`GatedSpatialFusion_V3`** (`YOLOv11-RGBT`) through **`V4`** (deterministic spatial aleatoric uncertainty + bounded residual flow) and **`V5`** (**Reliability-Gated Concatenation + Squeeze-Excitation**), paired with **`YOLO26-RGBT-V5`** (`end2end=True`, DFL-free `reg_max=1` with `nn.Softplus()`, `STALAssigner`, constant-sum `ProgE2EDetectLoss`, `MuSGD`), self-supervised **`L_align`** shift registration, and **`UncertaintyAwareRGBTTracker` (`V1/V2/V3`)**.

Every number, equation, parameter count, latency figure, and failure mode in this repository comes from source code and executed runs, with **no synthetic or fabricated metrics**. Most `mAP` values were scored with a faulty function and are too high; see the correction below.

## Headline Results at a Glance

| Finding | Measured Result | Evidence |
| :--- | :--- | :--- |
| **Eval-Time Corruption Detection** | **`0.9933 ± 0.0050` AUROC** (`yolo26n-v5`, 3-seed `512px`, `Tesla T4`); `Concat` has no uncertainty output, so it has no score to compare | [docs/BENCHMARKS.md](docs/BENCHMARKS.md) |
| **`V5` vs `Concat` on full `M3FD_RGBT` (`yolo26n`, `100ep`, 3 seeds)** | Corrected `mAP@50`: no gain on `Clean` (`−0.4 pp`) or `Glare-Only` (`−0.1 pp`). Higher without RGB (`+6.0 pp`) and under a fixed IR shift (`+4.1 pp`), positive in all 3 seeds. `Concat` with the same modality dropout already gives `+4.6` and `+3.9 pp` of this; a further gain from the fusion module is not clear | [docs/BENCHMARKS.md](docs/BENCHMARKS.md) |
| **Cosine `L_align` (`NIICU_RGBT`, `512px`)** | Four 3-seed runs of `w=5.0 cosine`, corrected `mAP@50`: `Clean` is lower than `Concat` in `11` of `12` matched pairs (mean `−7.3 pp`), with no consistent gain under shift (`+1.6` / `−17.3` / `−6.0` / `−13.7` `pp`). Flow error is `9.5–31.2 px`, worse than predicting no shift (`5.0 px`). Corruption detection holds (`0.978–0.996` AUROC) | [docs/BENCHMARKS.md](docs/BENCHMARKS.md) |
| **E2E Head-Gap Narrowing (`yolo26n-v5`)** | `M3FD` (`240/80` and `400/120`), old `mAP`: `20ep +0.0872` -> `30ep +0.0633` -> `60ep +0.0258`. Full split, `100ep`, 3 seeds, corrected: **`+0.0152`** (`Concat`: `+0.0141`) | [docs/BENCHMARKS.md](docs/BENCHMARKS.md) |
| **Upstream Coarse Registration** | `CoarseRGBTRegistrar`: **`22.59 -> 1.16 px`** (`-94.9%`, `100% <=8px`), homography **`14.42 -> 2.03 px`** (`-86.0%`) | [rgbt_core/registration.py](rgbt_core/registration.py) |
| **`512px` ONNX Quantization (`ORT 1.32`)** | `FP16-w`: **`8.40 MB` (`1.95×`)**, **`131.7 ms` (`1.42×` faster CPU)**, `mAP@50` **`0.4278`** (`+0.0001`); `INT8 QDQ`: **`4.85 MB` (`3.38×`)** | [tools/export_onnx.py](tools/export_onnx.py) |
| **Tracking Under Glare/Smoke** | Crossing (20 seqs): `V2` best **`MOTA 0.6923`**, **`IDSW 341`**; Anti-UAV (5 real seqs): `V3` best **`MOTA 0.5588`** | [rgbt_core/tracker.py](rgbt_core/tracker.py) |

> **Correction (2026-12-27): `mAP` values were too high.** `compute_ap()` in `tools/train.py` drew a straight line from the last detection to recall `1`. For each class this added about `(1 − recall) × precision / 2` to `AP@50` for objects that were never found: finding `1` of `70` objects scored `0.507`. The function now uses the COCO rule, where precision is `0` beyond the highest recall reached.
>
> Unless marked *corrected*, every `mAP` value in this README, its figures and [docs/BENCHMARKS.md](docs/BENCHMARKS.md) comes from the old function and has not been rescored. The difference between two models can change too, even in sign. Precision, recall, AUROC, flow error, latency, registration and tracking results are not affected.

## Table of Contents

- [Motivation & Key Discoveries](#motivation--key-discoveries)
- [Architecture Overview](#architecture-overview)
- [Core Mathematical Formulation](#core-mathematical-formulation)
- [Key Empirical Results](#key-empirical-results)
- [Repository Structure](#repository-structure)
- [Quickstart & Verification](#quickstart--verification)
- [Candid Limitations & Next Steps](#candid-limitations--next-steps)
- [Citation & License](#citation--license)

## Motivation & Key Discoveries

Standard dual-stream RGB-T detectors concatenate features naively (`Concat`), assuming exact pixel alignment and equal sensor reliability across the entire frame. Across four research cycles grounded in live experiments and [docs/RESEARCH_CRITIQUE_2026.md](docs/RESEARCH_CRITIQUE_2026.md), we identified four concrete failure modes. The first three have fixes; the fourth, shift alignment, is still open:

1. **Eval-time uncertainty collapse (`V3`):** Single-pass `Dropout2d` deviation proxies collapse to `0.000000` in `model.eval()`. Replaced with deterministic spatial aleatoric log-variance heads active in both `train()` and `eval()` (`0.980–0.997` AUROC).
2. **Destructive channel addition (`V3/V4`):** Element-wise addition (`2C -> C`) starves gradients and loses modality-specific channels. **`GatedSpatialFusion_V5`** uses unit-gain reliability-gated `Concat` + `Conv1x1` + Squeeze-Excitation (`SE`).
3. **DFL-free box inversion & E2E head gap (`YOLO26-RGBT`):** Direct `reg_max=1` regression required `nn.Softplus()` and constant-sum `ProgE2EDetectLoss` (`w_o2m + w_o2o = 2.0`). Evaluating the same trained checkpoint through `one2many` vs `one2one` isolated the exact E2E head gap (`+0.0872` at 20ep -> `+0.0633` at 30ep).
4. **Shift alignment on tiny aerial UAV targets (`NIICU_RGBT`), not solved:** In a single-seed `320px` ablation, an IR shift (`dx = 6`, `dy = 4` px), not glare, broke `Concat` (`0.6866 -> 0.0713`, old `mAP@50`), and unsupervised `flow_conv` diverged (`61.82 px` MAE). Self-supervised **`L_align`** lowered that error to `16.04 px`, but both values are worse than predicting no shift at all, which scores `5.0 px` on this test. `L_align` therefore does not align the two images yet. The earlier claim of `3.75×` `Concat` under shift used the old `mAP` and was not reproduced at `512px` in four 3-seed runs ([Section 7C](docs/BENCHMARKS.md)).

## Architecture Overview

![Dual-stream RGB-T architecture overview](assets/figures/architecture_overview.png)

| Capability | `GatedSpatialFusion_V3` | `GatedSpatialFusion_V4` | `GatedSpatialFusion_V5` *(Recommended)* |
| :--- | :--- | :--- | :--- |
| **Alignment** | None | Residual flow (`grid_sample`) + `GroupNorm` reliability gate `R` | Same + self-supervised **`L_align`** |
| **Uncertainty Head** | `Dropout2d(0.2)` (`0.0` at `eval()`) | Spatial aleatoric log-variance (active at `train()` & `eval()`) | Same (`0.980–0.997` AUROC) |
| **Illumination Prior** | Global scalar `GAP(RGB)` | Dense spatial `[luminance, local_contrast]` | Same |
| **Aggregation** | Additive `2C -> C` | Additive + zero-init residual | **Unit-gain `Concat` (`2C`) + `Conv1x1` + `SE`** |

![GatedSpatialFusion_V4 module diagram](assets/figures/gated_fusion_v4_block.png)

Full layer-by-layer specifications and model YAML table: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Core Mathematical Formulation

Full line-for-line derivations and complexity bounds ($\mathcal{O}(HW C^2)$ linear in spatial tokens) are documented in [docs/METHOD_MATH.md](docs/METHOD_MATH.md).

- **Unit-Gain Reliability-Gated `Concat + SE` (`V5`):**

```math
\bar{\mathbf{F}}_r = (2\hat{w}_r \odot c_r) \odot \tilde{\mathbf{F}}_r, \qquad
\bar{\mathbf{F}}_t = (2\hat{w}_t \odot c_t) \odot \mathbf{F}_t^{\mathrm{eff}}, \qquad
\mathbf{F}_{\mathrm{fused}}^{(V5)} = \mathrm{SE}\!\Big(\mathrm{Conv}_{1\times 1}([\bar{\mathbf{F}}_r, \bar{\mathbf{F}}_t])\Big).
```

- **Constant-Sum Progressive E2E Loss (`ProgE2EDetectLoss`, `w_o2m + w_o2o = 2.0`):**

```math
w_{\mathrm{o2m}}(p) = 1.4 - 0.8p, \qquad
w_{\mathrm{o2o}}(p) = 0.6 + 0.8p, \qquad
\mathcal{L}_{\mathrm{Prog}}(p) = w_{\mathrm{o2m}}(p)\,\mathcal{L}_{\mathrm{o2m}} + w_{\mathrm{o2o}}(p)\,\mathcal{L}_{\mathrm{o2o}}.
```

- **Self-Supervised Shift Registration Loss (`L_align`, exact `grid_sample` sign):**

```math
(t_x, t_y) = \left(\frac{2\Delta x}{W},\, \frac{2\Delta y}{H}\right), \qquad
\mathcal{L}_{\mathrm{align}} = \frac{\lambda_{\mathrm{align}}}{L}\sum_{\ell=1}^{L}\Big(\mathrm{SmoothL1}(\Delta f_x^{(\ell)}, t_x) + \mathrm{SmoothL1}(\Delta f_y^{(\ell)}, t_y) + 0.05\,\mathbb{I}_{|\Delta x|+|\Delta y|>0}\,\mathrm{BCE}(R^{(\ell)}, 1)\Big).
```

## Key Empirical Results

Complete tables (including hardware profiling, scratch vs. pretrained progression, ONNX parity, and per-sequence tracking metrics) live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### Full `M3FD_RGBT`, `yolo26n`, `512px`, 100 Epochs, 3 Seeds (corrected `mAP`)

`3,780` training and `420` validation images. Both models use the same detector, seeds, training recipe and share of corrupted batches; only the three fusion layers differ, and those of `V5` also apply modality dropout during training.

| Condition (`mAP@50`) | `yolo26n-concat` | `yolo26n-v5` | `V5 − Concat`, seeds `42` / `43` / `44` (pp) | Mean (pp) |
| :--- | :---: | :---: | :---: | :---: |
| `Clean` | `0.7127 ± 0.0021` | `0.7089 ± 0.0082` | `+0.1` / `+0.3` / `−1.6` | `−0.4` |
| `Glare-Only` | `0.6685 ± 0.0026` | `0.6671 ± 0.0062` | `+0.4` / `−0.1` / `−0.7` | `−0.1` |
| `Shift-Only` | `0.5611 ± 0.0172` | `0.6024 ± 0.0197` | `+4.4` / `+3.9` / `+4.1` | **`+4.1`** |
| `Corrupt+Shift` | `0.4092 ± 0.0204` | `0.4268 ± 0.0185` | `+1.0` / `+1.8` / `+2.5` | `+1.8` |
| `Drop-RGB` | `0.5500 ± 0.0219` | `0.6104 ± 0.0142` | `+5.1` / `+9.9` / `+3.1` | **`+6.0`** |
| `Clean`, `mAP@50:95` | `0.4555 ± 0.0053` | `0.4469 ± 0.0044` | `−1.2` / `−1.6` / `+0.1` | `−0.9` |

- **`V5` does not improve `Clean` or `Glare-Only` detection.** It also has `17%` more parameters (`4.56 M` against `3.91 M`).
- **`V5` scores higher without RGB and under a fixed IR shift.** The size of the `Drop-RGB` gain varies a lot between seeds (`+3.1` to `+9.9 pp`). If the seeds are treated as independent, the 95% interval is `[+1.6, +10.5]` for `Drop-RGB` and `[−0.1, +8.3]` for `Shift-Only`, so the second one is borderline.
- **The shift gain does not come from correct alignment.** The flow error (`6.6–6.8 px`) is still worse than predicting no shift (`5.0 px`).
- **These values may be optimistic for new scenes.** In this split, `415` of the `420` validation images have a neighbouring frame number in the training set.

#### Where the gain comes from

`Concat + dropout` is the same `Concat` model trained with the modality dropout of `V5` (3 seeds, not in the repository yet).

| Condition (`mAP@50`) | `Concat` | `Concat + dropout` | `V5` | Gain from dropout (pp) | Further gain from the `V5` module (pp) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Clean` | `0.7127` | `0.7150` | `0.7089` | `+0.2` | `−0.6` |
| `Glare-Only` | `0.6685` | `0.6745` | `0.6671` | `+0.6` | `−0.7` |
| `Shift-Only` | `0.5611` | `0.5998` | `0.6024` | **`+3.9`** | `+0.3` |
| `Corrupt+Shift` | `0.4092` | `0.4306` | `0.4268` | **`+2.1`** | `−0.4` |
| `Drop-RGB` | `0.5500` | `0.5963` | `0.6104` | **`+4.6`** | `+1.4` |
| `Clean`, `mAP@50:95` | `0.4555` | `0.4581` | `0.4469` | `+0.3` | **`−1.1`** |

*Bold: the same sign in all 3 seeds, and a 95% interval over images that excludes `0`.*

- **Modality dropout explains most of the gain.** `Concat + dropout` comes close to `V5` without the extra fusion module.
- **A gain from the module itself is not shown, but not ruled out.** Under `Drop-RGB` it is positive in all 3 seeds (`+1.3` / `+2.9` / `+0.1 pp`), with a 95% image interval of `[−0.2, +3.2]`.
- **Three seeds are few.** With the seeds treated as independent, the intervals of the dropout gains still include `0` (`Drop-RGB`: `[−0.7, +10.0]`).

Intervals, the `yolo11n` pair and the full setup: [docs/BENCHMARKS.md, Section 8](docs/BENCHMARKS.md).

### High-Resolution `512px` Pretrained Benchmarks (`Colab Tesla T4`, `yolo11n.pt`, `seed=42`)

*Old `mAP` values, not yet rescored (see the correction above). The `0.5000` AUROC of `Concat` is a placeholder, because it has no uncertainty output.*

| Dataset (Split, Res, Ep) | Model | Clean `mAP@50` | `mAP@50:95` | Recall | Corrupt+Shift `mAP@50` | Drop-RGB `mAP@50` | Eval AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M3FD_RGBT` (`400/120`, `512`, `30ep`) | `yolo11n-concat` | **`0.5713`** | **`0.3351`** | **`0.6480`** | **`0.3617`** (`63.3%`) | **`0.5625`** | `0.5000` |
| `M3FD_RGBT` (`400/120`, `512`, `30ep`) | `yolo11n-v5` | `0.4650` | `0.2914` | `0.6294` | `0.3388` (**`72.9%`**) | `0.3957` | **`0.9890`** |
| `M3FD_RGBT` (`400/120`, `512`, `30ep`) | `yolo26n-v5` (`o2m` aux) | **`0.4735`** | `0.2379` | `0.5890` | — | — | — |
| `M3FD_RGBT` (`400/120`, `512`, `30ep`) | `yolo26n-v5` (`o2o` E2E) | `0.4102` | `0.2369` | `0.5818` | `0.2209` | `0.3745` (**`91.3%`**) | **`0.9968`** |
| `NIICU_RGBT` (`140/40`, `512`, `20ep`) | `yolo11n-concat` | **`0.9492`** | **`0.4701`** | **`0.9286`** | `0.0522` | `0.8839` (`50:95=0.350`) | `0.5000` |
| `NIICU_RGBT` (`140/40`, `512`, `20ep`) | **`yolo11n-v5`** | `0.9187` | `0.4371` | **`0.9286`** | `0.0272` | **`0.9047`** (`50:95=0.429`, **`+22.5%`**) | **`0.9826`** |

### Cycle-5 3-Seed `512px` Reliability, Cosine `L_align`, Coarse Registration & Quantization

![Cycle-5 Cosine L_align, 3-Seed 512px Reliability, Coarse Registration, and ONNX Quantization](assets/figures/cycle5_multiseed_quant_and_reg.png)

*Panels A, B and D show old `mAP` values. The `Drop-RGB` result of `0.78` in panel A did not replicate.*

### Cycle-4 `512px` T4 Scaling & Decoupled `L_align` Shift Ablation

![Cycle-4 High-Resolution Tesla T4 Benchmarks and L_align Shift Ablation](assets/figures/cycle4_lalign_and_512px_t4.png)

*All `mAP` values here are old. In panel B, both flow errors (`61.8` and `16.0 px`) are worse than the `5.0 px` of predicting no shift, so the `-74.1%` in the figure is not a recovery.*

### Cycle-2 Robustness Ablation & Cycle-3 Real Video Tracking (`Anti-UAV-RGBT`)

![Cycle-2 M3FD_RGBT Robustness Ablation and Uncertainty-Aware Tracker V2](assets/figures/m3fd_ablation_and_tracker.png)

![Cycle-3 Pretrained Transfer, Cross-Dataset UAV Shift, and Real Anti-UAV-RGBT Tracking](assets/figures/cycle3_generalization_and_antivau.png)

## Repository Structure

```text
rgbt-reliability/
├── .github/workflows/ci.yml              # GitHub Actions CI (AST check + pytest)
├── assets/figures/                       # 7 verified publication PNG figures
├── benchmarks/
│   ├── benchmark_anti_uav.py             # Real paired Anti-UAV-RGBT video benchmark
│   ├── benchmark_registration.py         # CoarseRGBTRegistrar 4-scenario real benchmark
│   └── benchmark_tracker.py              # 20-seq crossing tracker benchmark
├── configs/
│   ├── data_kust4k.yaml
│   ├── data_m3fd.yaml
│   ├── data_niicu.yaml
│   └── data_vtmot.yaml
├── docs/
│   ├── ARCHITECTURE.md                   # V3/V4/V5 & YOLO26-RGBT architecture spec
│   ├── BENCHMARKS.md                     # Complete Cycles 1–4 evidence ledger
│   ├── METHOD_MATH.md                    # Line-for-line equations & complexity
│   └── RESEARCH_CRITIQUE_2026.md         # Literature review & honest cycle critiques
├── rgbt_core/
│   ├── gate_supervision.py               # GatedDetectionLoss (V3/V4/V5)
│   ├── mcf_utils.py                      # Legacy MCFTrainer & bbox_decode patch
│   ├── registration.py                   # CoarseRGBTRegistrar (Scharr-ECC + safety gates)
│   └── tracker.py                        # UncertaintyAwareRGBTTracker (V1/V2/V3)
├── tests/
│   ├── test_gated_fusion.py              # V3 fusion & loss tests
│   └── test_yolo26_rgbt_v4.py            # V4/V5, YOLO26, L_align, Tracker V1–V3 tests
├── tools/
│   ├── export_onnx.py                    # ONNX opset=17 export + parity & latency check
│   ├── run_gpu_suite.py                  # Multi-dataset 512px GPU suite runner
│   ├── train.py                          # Portable RGB-T trainer (pretrained + L_align)
│   └── visualize_gates.py                # Per-scale gate visualizer (V3/V4/V5)
├── YOLOv11-RGBT/                         # Vendored Ultralytics-RGBT engine + 26/ configs
├── CONTRIBUTING.md                       # Reviewer & contributor standards
├── LICENSE                               # GNU AGPL-3.0
├── pyproject.toml                        # Project metadata, pytest & ruff config
└── requirements.txt                      # Pinned minimum Python dependencies
```

## Quickstart & Verification

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full unit & integration test suite
pytest -p no:cacheprovider tests/ -v

# 3. Train & evaluate YOLO26-RGBT-V5 with pretrained transfer and cosine L_align
python -u tools/train.py --variant yolo26n-v5 \
  --train-images data/m3fd_sub/train/images --train-labels data/m3fd_sub/train/labels \
  --val-images data/m3fd_sub/val/images --val-labels data/m3fd_sub/val/labels \
  --nc 6 --imgsz 512 --epochs 60 --batch 8 --seed 42 \
  --pretrained weights/yolo11n.pt --dropout-warmup --target-dropout 0.15 \
  --shift-range 8 --align-loss-weight 5.0 --align-schedule cosine \
  --out-dir runs/m3fd_yolo26n_v5

# 4. Export to ONNX (opset=17) + FP16-weight & INT8 QDQ quantization + real val mAP
python -u tools/export_onnx.py --scale n --fusion v5 --ch 4 --nc 6 --imgsz 512 \
  --weights runs/m3fd_yolo26n_v5/best.pt --quantize all \
  --val-images data/m3fd_sub/val/images --val-labels data/m3fd_sub/val/labels \
  --output yolo26n_rgbt_v5_512.onnx

# 5. Reproduce coarse registration, tracking benchmarks & gate visualizations
python benchmarks/benchmark_registration.py --img-dir data/m3fd_sub/val/images --motion homography
python benchmarks/benchmark_tracker.py --n-seq 20 --n-frames 120
python tools/visualize_gates.py --brightness 0.15 --output gate_viz.png
```

## Candid Limitations & Next Steps

- **What the full `M3FD_RGBT` runs do not show:** The `100ep` comparison on the full `3,780/420` split covers one dataset, one detector size and three seeds. Three points stay open:
  - **Fusion module:** most of the gain comes from modality dropout. More seeds are needed to tell whether the `V5` module adds a small gain under `Drop-RGB` or none.
  - **Generality:** on `NIICU_RGBT` with `yolo11n`, `V5` was lower than `Concat` without RGB in all `12` pairs, the opposite of the `M3FD_RGBT` result. With `yolo11n` on `M3FD_RGBT` (one seed), no difference between the two is clear.
  - **Split:** almost every validation image is next to a training frame, and `best.pt` was selected on the same validation set, so a split by scene is needed.
- **Cosine `L_align` has not shown an accuracy gain on `NIICU_RGBT`:** At `140/40`, `512px`, four 3-seed runs of `w=5.0 cosine` give lower corrected `Clean` `mAP@50` than `Concat` in `11` of `12` matched pairs (mean `−7.3 pp`), and `Shift-Only` changes of `+1.6` / `−17.3` / `−6.0` / `−13.7` `pp`. Without RGB, `yolo11n-v5` averages `0.05` against `0.29` for `Concat`, and scored `0.0000` in `5` of `12` trainings, so the earlier single-seed `Drop-RGB 0.7760` (`2.05×` `Concat`) did not replicate. These corrected values were recomputed from the saved precision and recall, which works here because the dataset has one class; on run B they agree with the fixed function to within `0.01`. Repeating the same seed can move `mAP@50` by more than `0.10` on `40` validation images, so the next step is the full `485`-image validation split with deterministic training.
- **Coarse registration noise gate (hardened in `323cd7f`):** `CoarseRGBTRegistrar` (`min_ncc_after = 0.08`) cuts large translation/FoV/homography corner RMSE by `70.3%–94.9%` with **`100.0%` identity fallback** on corrupted/noise IR across all three benchmarks (`M3FD affine`, `M3FD homography`, `NIICU affine`).
- **Hardware-in-the-loop TensorRT SDK:** Single-file `opset=17` (`dynamo=False`) ONNX export plus `FP16-weight` (`1.95×` smaller, `1.42×` faster CPU, zero mAP drop) and static `INT8 QDQ` (`3.38×` smaller) are now verified on `PyTorch 2.5.1` (`320px`) and `PyTorch 2.14.1+cu130` (`512px`). Native `trtexec` / Jetson Orin TensorRT engine profiling remains planned hardware work.

## Citation & License

```bibtex
@software{rgbt_reliability_2026,
  title  = {rgbt-reliability: Reliability-First Cross-Modal RGB+Thermal Fusion, Self-Supervised Registration and Tracking},
  author = {zok213},
  year   = {2026},
  url    = {https://github.com/zok213/rgbt-reliability}
}
```

Released under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [LICENSE](LICENSE).
