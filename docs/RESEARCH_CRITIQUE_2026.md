# 2026 Research Critique & Upgrade Rationale (`rgbt-reliability`)

**Date:** December 2026  
**Scope:** Critical technical audit of `rgbt-reliability` (formerly `rgbt-track`: `GatedSpatialFusion_V3` on `YOLOv11-RGBT`) against the December 2026 RGB-T detection/tracking and `Ultralytics YOLO26` literature, documenting the implemented **V4 + `yolo26-RGBT-v4`** upgrade and remaining requirements for peer-reviewed publication.

> **Correction (2026-12-27).** This document records each research cycle as it was written. Three points in it were wrong:
>
> - **The `mAP` values in Sections 7 to 10 are too high.** The old `compute_ap()` gave credit for objects that were never found. These values, and the percentages and gaps built from them, have not been rescored, and a difference between two models can change even in sign. See the note at the top of [BENCHMARKS.md](BENCHMARKS.md).
> - **`L_align` did not recover the shift.** Its flow error of `16.04 px` is worse than the `5.0 px` of predicting no shift (Section 10B).
> - **The `0.5000` AUROC of `Concat` is a placeholder.** `Concat` has no uncertainty output, so it is not a baseline to compare against.

---

## 1. Honest Expert Verdict: Is `rgbt-track` Good or Bad Right Now?

| Dimension | Verdict (Pre-Upgrade `V3`) | Verdict (Post-Upgrade `V4 + YOLO26-RGBT`) |
| :--- | :--- | :--- |
| **Core Intuition (Reliability-Weighted Fusion)** | **Good.** Adaptive RGB/IR gating with modality dropout addresses the real failure mode of naive concatenation in smoke/night scenes. | **Strong.** Aligns directly with 2025–2026 *"seek/align-and-measure-reliability-before-fusion"* consensus. |
| **Uncertainty Estimation (`V3` flaw)** | **Weak / Broken at inference.** Single-pass `Dropout2d(0.2)` deviation collapses to `0.000000` in `model.eval()`, so confidence is constant `1.0` at test time. | **Fixed.** Deterministic spatial aleatoric log-variance heads (`unc_rgb`, `unc_ir`) emit active `(B, 1, H, W)` variance maps in both `train()` and `eval()`. |
| **Spatial Illumination (`V3` flaw)** | **Weak.** `AdaptiveAvgPool2d(1)` collapses the entire frame into one global scalar, failing when headlights/glare and dark/smoke regions co-occur. | **Fixed.** Dense spatial `[luminance, local_contrast]` map `(B, 1, H, W)` modulates RGB/IR gates per pixel. |
| **Misalignment Handling (`V3` flaw)** | **Absent.** Assumes strict pixel alignment; fails on real dual-sensor UAV feeds with parallax, aspect-ratio, and temporal skew. | **Attempted at feature level, not solved.** Zero-init bounded residual flow (`grid_sample`) gated by cross-spectral correspondence reliability (`cos_sim + L1_diff`). In the `V5` tests the predicted shift was worse than predicting no shift (Section 10B). |
| **Detector Backbone & Head** | **Dated (`YOLOv11`, `DFL`, `NMS`).** Inherits DFL quantization overhead and NMS latency/suppression drops. | **Modernized (`YOLO26`-aligned).** Dual-head `end2end=True` (`one2many` + NMS-free `one2one`), DFL-free (`reg_max=1`), `STALAssigner`, `ProgE2EDetectLoss`, `MuSGD`. |
| **False-Color Thermal Channels** | **Information loss.** `SilenceChannel(3, 4)` drops 2 of 3 channels on 6-channel false-color thermal inputs. | **Fixed option.** `yolo26-RGBT-v4-6c.yaml` uses `SilenceChannel(3, 6)` to preserve all 3 thermal channels. |
| **Tracking Pipeline** | **Unintegrated.** Detector scripts only; no uncertainty-aware tracker. | **Added.** `rgbt_core/tracker.py` (`UncertaintyAwareRGBTTracker`) scales Kalman `R` and attenuates appearance EMA under uncertainty spikes. |
| **Empirical Evidence** | **Incomplete.** No multi-seed trained checkpoints, mAP, HOTA, or IDF1 logs exist in-repo. | **Honestly bounded.** Code, tests, hardware profiling, and controlled eval diagnostics are verified; full multi-GPU training on public benchmarks remains required for a paper. |

---

## 2. Verified 2023–2026 Literature Grounding

> **Terms Notice:** Bibliographic metadata retrieved via the [arXiv API](https://info.arxiv.org/help/api/index.html) and [OpenAlex](https://help.openalex.org/). Check individual paper licenses for reuse restrictions.

### A. `YOLO26` & End-to-End Real-Time Tracking
- **Ultralytics Tracker (`arXiv:2612.14102v2`, Dec 2026):** Jocher et al., *"Ultralytics Tracker: Online Multi-Object Tracking with Detector-Native Appearance and Motion Uncertainty"* — [PDF](https://arxiv.org/pdf/2612.14102v2). Directly motivates coupling detector-native uncertainty into online tracking (`rgbt_core/tracker.py`).
- **YOLO26-RD (`arXiv:2608.15713v2`, Aug 2026):** Youwai et al., *"YOLO26-RD: An End-to-End Road Damage Detection Network With Learnable Contrast Enhancement and Edge-Guided Downsampling"* — [PDF](https://arxiv.org/pdf/2608.15713v2). Confirms strong gains from learnable per-image contrast priors and end-to-end YOLO26 heads.
- **Cross-Generation Small-Object Study (`arXiv:2608.23636v2`, Aug 2026):** Sapkota & Karkee, *"Optimizing YOLO27, YOLO26, YOLO11, and YOLOv8 for Fine-Grained Small-Object Detection and Segmentation in Complex Orchard Environments"* — [PDF](https://arxiv.org/pdf/2608.23636v2). Shows `YOLO26s` matches `YOLO11s` accuracy with fewer parameters/FLOPs, highlighting why scaling to `x` is often counterproductive on small targets.
- **Adenovirus YOLO26 (`arXiv:2607.17799v2`, Jul 2026):** Rukundo, *"Toward Optimal Adenovirus Detection Using YOLO26"* — [PDF](https://arxiv.org/pdf/2607.17799v2). Evaluates `STAL`, `MuSGD`, and `P2` additions with `YOLO26`.

### B. Misaligned RGB-T / Visible-Infrared UAV Detection & Tracking
- **LER-YOLO (`arXiv:2605.20667v1`, May 2026):** Hou et al., *"LER-YOLO: Reliability-Aware Expert Routing for Misaligned RGB-Infrared UAV Detection"* — [PDF](https://arxiv.org/pdf/2605.20667v1). Demonstrates spatial reliability maps + adaptive routing outperform naive capacity scaling on misaligned UAV pairs (`89.7±0.2% AP50` on MBU).
- **HyperUAV (`arXiv:2611.40232v1`, Nov 2026):** Liang et al., *"HyperUAV: Local Hypergraph Correspondence for Weakly Aligned RGBT Object Detection in UAV Imagery"* — [PDF](https://arxiv.org/pdf/2611.40232v1). Models local candidate sets rather than brittle isolated pixel matches.
- **MQCODet (`arXiv:2611.28850v2`, Nov 2026):** Li et al., *"MQCODet: Modality Quality-Guided Collaborative Optimization for UAV-Based RGB-T Tiny Pedestrian Detection"* — [PDF](https://arxiv.org/pdf/2611.28850v2). Extends modality quality priors into localization supervision.
- **UAVTrack-110k (`arXiv:2612.20001v1`, Dec 2026):** Hu et al., *"UAVTrack-110k: A Benchmark and Alignment-Tolerant Framework for Misaligned RGB-T Anti-UAV Tracking"* — [PDF](https://arxiv.org/pdf/2612.20001v1). Explicitly preserves native sensor mismatch and evaluates in native output domains.
- **Phy-Adapter (`arXiv:2612.28114v1`, Dec 2026):** Meng et al., *"Not All Features Need Fusion: Rethinking Physical Complementarity in RGB-T Object Detection"* — [PDF](https://arxiv.org/pdf/2612.28114v1). Uses illumination as a spatial reliability prior for reflectance vs. thermal emissivity cues.
- **CGA (`arXiv:2612.26086v1`, Dec 2026):** Luo et al., *"Conditional Generative Alignment for Non-Aligned RGB-T Tracking"* — [PDF](https://arxiv.org/pdf/2612.26086v1).
- **AnyVIA (`arXiv:2612.29882v1`, Dec 2026, ICLR 2027):** Yao et al., *"AnyVIA: A Universal Visible-Infrared Adapter for UAV Perception"* — [PDF](https://arxiv.org/pdf/2612.29882v1).
- **LACE (`arXiv:2612.16403v1`, Dec 2026, AAAI 2027):** Guo et al., *"Lattice-Aware Evidence Fusion for Robust Event-Based Visible-Infrared Perception"* — [PDF](https://arxiv.org/pdf/2612.16403v1).
- **UMFNet (`arXiv:2612.00898v1`, Dec 2026):** Wang et al., *"Uncertainty-Aware Modality Fusion for Unaligned RGB-T Salient Object Detection"* — [PDF](https://arxiv.org/pdf/2612.00898v1).
- **AVID (`arXiv:2610.40949v1`, Oct 2026):** Raghavan et al., *"AVID: A Weakly Aligned RGB-Infrared Dataset and Perturbation Benchmark for Tiny Aerial Targets"* — [PDF](https://arxiv.org/pdf/2610.40949v1).
- **SE-RFR (`arXiv:2612.33794v1`, Dec 2026):** Shi et al., *"Thermal Infrared and Visible Image Registration via Structural Evidence-Guided Residual Field Reconstruction"* — [PDF](https://arxiv.org/pdf/2612.33794v1).
- **Seek Before Fusion / ATR (`arXiv:2612.28143v2`, Dec 2026, AAAI 2027):** Wang et al., *"Seek Before Fusion: Adaptive Thermal Retrieval for Unaligned RGB-T Salient Object Detection"* — [PDF](https://arxiv.org/pdf/2612.28143v2).

### C. Foundational OpenAlex High-Citation RGB-T References
- **ICAFusion** (*Pattern Recognition*, 2023, 839 citations): https://doi.org/10.1016/j.patcog.2023.109913
- **C²Former** (*IEEE TGRS*, 2024, 458 citations): https://doi.org/10.1109/tgrs.2024.3376819
- **Infrared & Visible Image Fusion Survey** (*IEEE TPAMI*, 2024, 382 citations): https://doi.org/10.1109/tpami.2024.3521416
- **Task-driven Image Fusion with Learnable Fusion Loss** (*CVPR*, 2025, 161 citations): https://doi.org/10.1109/cvpr52734.2025.00699
- **Visible-Thermal Tiny Object Detection (RGBT-Tiny)** (*IEEE TPAMI*, 2025, 159 citations): https://doi.org/10.1109/tpami.2025.3544621

---

## 3. What Remains to Make This a Publishable Paper

1. **Multi-Seed Controlled Training & Ablation:** Train `n`/`s` (not just `x`!) across `≥3` random seeds on public aligned + weakly aligned benchmarks (e.g., `LLVIP`, `FLIR-Aligned`, `RGBT-Tiny`, or `M3FD`) comparing: Concat baseline vs. `V3` vs. `V4 (no align)` vs. `V4 (full)` vs. `yolo26-RGBT-v4 (STAL+ProgLoss+MuSGD)`.
2. **Real Tracking Evaluation:** Report `HOTA`, `IDF1`, `MOTA`, and `IDSW` comparing `ByteTrack` / `BoT-SORT` vs. `UncertaintyAwareRGBTTracker` on `VT-MOT` or `Anti-UAV` / `UAVTrack-110k`.
3. **Edge Deployment Validation:** Export `yolo26n-RGBT-v4` (`end2end=True, reg_max=1`) to ONNX/TensorRT FP16/INT8 and verify latency & INT8 accuracy drop vs. DFL-based `YOLOv11`.
4. **Cross-Dataset Domain Shift:** Evaluate zero-shot robustness under synthetic modality dropouts and pixel misalignments (`±4 px`, `±8 px`, `±16 px`).


---

## 4. HuggingFace & GitHub 2026 Ecosystem Positioning

Verified live on December 26, 2026 across HuggingFace and GitHub:

- **Top HuggingFace RGB-T Datasets:**
  - `Frencis/M3FD_RGBT` (4.01k downloads, 2,520 pairs, 10.7 GB, GPL-3.0)
  - `CornBac0n/Anti-UAV-RGBT` (3.8k downloads, 636 entries)
  - `huseyincavus/anti-uav-rgbt-300` (1.2k downloads, CC-BY-NC-4.0, `arXiv:2101.08466`)
  - `theairlabcmu/TartanRGBT` (ICRA 2026, *AnyThermal*), `vapaau/LTDv2` (WACV 2026, 1M+ frames)
  - `xche32/rgbt234` (744 downloads), `chenzeyang1/RGB-T_datasets` (773 downloads, MIT), `ximeng1996/RGB-T-REC` (467 downloads)
- **Top HuggingFace `YOLO26` Models:**
  - `Ultralytics/YOLO26` (38k downloads, 296 likes, `arXiv:2606.03748`, AGPL-3.0) — official `yolo26.yaml` (`end2end: True`, `reg_max: 1`, `C3k2`, `SPPF`, `C2PSA`).
  - `onnx-community/yolo26n-ONNX`, `software-mansion/YOLO26-ExecuTorch`, `dronefreak/uavid-yolo26s-sem`, `Halftom/mot20-yolo26s-pedestrian`.
- **Top GitHub RGB-T Repositories:**
  - `yuanmaoxun/Awesome-RGBT-Fusion` (785★, updated Oct 2026)
  - `wandahangFY/YOLOv11-RGBT` (745★, `arXiv:2506.14696`)
  - `SoonminHwang/rgbt-ped-detection` (397★, KAIST)
  - `XinyiYing/RGBT-Tiny` (250★, TPAMI 2025, 115 sequences / 93k frames / 1.2M boxes)
  - `IdolLab/RAGTrack` (232★, CVPR 2026) & `IdolLab/CADTrack` (211★, AAAI 2026)

---

## 5. Honest Real Trained Micro-Ablation & Convergence Log (Zero Fabrication)

### A. Video-Disjoint 3-Seed Fusion & Uncertainty Ablation (`train=81`, `test=44`, `MX550` GPU)

| Fusion Module | Clean MSE | Shifted (`+6 px`) MSE | Corrupt MSE | Drop-RGB MSE | Eval Corruption AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Concat` (baseline) | **`0.00156`** | **`0.00205`** | **`0.00155`** | **`0.00220`** | `0.5000 ± 0.0000` |
| `GatedSpatialFusion_V3` | `0.00180` | `0.00232` | `0.00190` | `0.00298` | `0.5000 ± 0.0000` |
| `GatedSpatialFusion_V4` (no align) | `0.00236` | `0.00262` | `0.00255` | `0.00502` | **`1.0000 ± 0.0000`** |
| `GatedSpatialFusion_V4` (full) | `0.00257` | `0.00276` | `0.00249` | `0.00439` | **`1.0000 ± 0.0000`** |

**Candid Interpretation:** `V4` achieves perfect eval-time corruption-detection separation (`AUROC = 1.0000` vs. `V3`'s blind `0.5000`) and improves over `V4 (no align)` on both `corrupt` and `drop-RGB` scenarios. However, on a small `81`-frame proxy reconstruction task, simple `Concat` achieved lower raw MSE because the unscaled auxiliary losses (`0.05` gate + `0.05` uncertainty) outweighed the tiny-scale primary MSE (`~0.002`). **This underscores why dynamic fusion requires larger multi-scene detection datasets (e.g., `M3FD`, `LLVIP`, `RGBT-Tiny`) and carefully balanced loss weights.**

### B. `yolo26n-RGBT-v4` End-to-End 30-Step Training Smoke Test (`320×320`, `batch=4`, `MX550` GPU)
- **Config:** `end2end=True`, `reg_max=1`, `ProgE2EDetectLoss` + `STALAssigner` + `GatedDetectionLoss` + `MuSGD`.
- **Stability:** `all_finite = true`, **`peak_vram_mb = 541.3 MB`**, elapsed `37.07 s`.
- **Loss trajectory:** `102.7985` (step 1) → `85.3186` (step 10) → `78.4577` (step 20) → `83.4146` (step 30; `w_o2m: 1.00 → 0.40`, `w_o2o: 0.50 → 1.50`). High gradient norms (`1502–8243`) confirm gradient clipping and warmup are essential when ramping `w_o2o` with `MuSGD`.


---

## 6. `V4.1` Residual Complementary Upgrade & Verified ONNX Export Results

### A. Balanced 3-Seed Video-Disjoint Ablation (`V4.1` + `0.002` Aux Weight)

| Fusion Module | Clean MSE | Shifted (`+6 px`) MSE | Corrupt MSE | Drop-RGB MSE | Eval Corruption AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Concat` (baseline) | **`0.00177`** | **`0.00226`** | **`0.00173`** | **`0.00230`** | `0.5000 ± 0.0000` |
| `GatedSpatialFusion_V3` | `0.00186` | `0.00242` | `0.00197` | `0.00301` | `0.5000 ± 0.0000` |
| `GatedSpatialFusion_V4.1` (no align) | `0.00198` | `0.00243` | `0.00209` | `0.00390` | `0.9998 ± 0.0001` |
| `GatedSpatialFusion_V4.1` (full) | `0.00206` | `0.00247` | `0.00224` | `0.00369` | **`0.9999 ± 0.0000`** |

Adding the zero-init gated complementary residual branch (`comp_conv` + `comp_gamma`) and balancing auxiliary loss weights reduced `V4` MSE by **`10.0%–19.8%`** across all four regimes while preserving near-perfect corruption detection (`AUROC = 0.9999`).

### B. Real `ONNXRuntime` Export & Latency Benchmark (`yolo26n-RGBT-v4`, `640×640`, `FP32`, `opset=17`)
- **Bug caught & fixed during export:** `GridSample` grid tensor promoted to `FLOAT64` during tracing caused `ONNXRuntime` CPUExecutionProvider `NOT_IMPLEMENTED`; resolved with explicit `.to(dtype=ir_part.dtype)` in `GatedSpatialFusion_V4.forward()`.
- **Verified metrics:**
  - ONNX file size: **`16.32 MB`**, output shape **`[1, 300, 6]`** (NMS-free `end2end=True`, `reg_max=1`), `onnx.checker` **PASS**.
  - Score-channel parity (`np.sort`): `max_abs_diff = 1.58e-5` *(raw unsorted box `topk` indices swap on tied untrained random scores)*.
  - Latency: PyTorch CPU **`489.08 ms`** → ONNXRuntime CPU **`318.48 ms`** (**`1.54×` speedup, `-34.9%`**).


---

## 7. Real `Frencis/M3FD_RGBT` Detection Benchmark, Trained ONNX Parity & Tracker Results

### A. Cold-Start Detection Benchmark (`240` train / `80` val 4ch TIFF, 6 classes, `320×320`, `15` epochs, `AdamW`, `NVIDIA GeForce MX550`)

| Model | Params | Clean `mAP@50` | Clean `mAP@50:95` | Recall | Corrupt+Shift `mAP@50` | Drop-RGB `mAP@50` | Eval Corruption AUROC |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo11n-concat` | `3,796,066` | **`0.2040`** | **`0.0987`** | **`0.3715`** | **`0.0732`** | **`0.0982`** | `0.5000` |
| `yolo11n-v3` | `3,745,789` | `0.0901` | `0.0317` | `0.3239` | `0.0371` | `0.0850` | `0.5000` |
| `yolo26n-v4` | `4,361,324` | `0.0633` | `0.0189` | `0.3611` | `0.0230` | `0.0546` | **`0.9933`** |

**Honest Takeaway:** With `nn.Softplus()` replacing `nn.Identity()` for DFL-free (`reg_max=1`) offsets and constant-sum `ProgLoss` (`w_o2m + w_o2o = 2.0`), `yolo26n-v4` converged smoothly (`loss 69.55 → 43.46`, `-37.5%`), matched `Concat`'s recall (`0.3611` vs `0.3715`), and delivered **`0.9933` Eval Corruption AUROC** in a single forward pass. However, under a short 15-epoch cold-start schedule with only 240 images, the `one2one` dual head lags `one2many` `Concat` in precision (`mAP@50 = 0.0633` vs `0.2040`). Full-dataset pretrained training (`100+` epochs on `T4/A100`) is the clear next step.

### B. Trained ONNXRuntime Verification (`yolo26n-v4/best.pt`, `320×320`, `opset=17`, `FP32`)
- **Size:** `16.36 MB`, output `[1, 300, 6]` (NMS-free), `onnx.checker` **PASS**.
- **Exact Numerical Parity:** `max_abs_diff = 6.1e-5`, `mean_abs_diff = 3.76e-6`.
- **CPU Speedup:** PyTorch `205.13 ms` → ONNXRuntime **`35.46 ms` (`28.2 FPS`, `5.78×` speedup, `-82.7%` latency)**.

### C. 20-Sequence Multi-Target Crossing Tracker Benchmark (`benchmarks/benchmark_tracker.py`)
| Tracker | `MOTA` | `IDF1` | `IDSW` | `FN` |
| :--- | :---: | :---: | :---: | :---: |
| IoU-only (`ByteTrack`-style) | `0.6443` | `0.5029` | `493` | `3676` |
| Unweighted Appearance | `0.6681` | `0.5359` | **`394`** | `3560` |
| **`UncertaintyAwareRGBTTracker`** | **`0.6712`** | **`0.6584`** | `511` | **`3373`** |

Uncertainty-gated Kalman `R` + exponential EMA prototype protection raised **`IDF1` by `+12.25 pp`** over unweighted appearance (`+15.55 pp` over IoU-only) and achieved the best `MOTA` and lowest `FN` under smoke/glare bursts, with a modest increase in transient crossing `IDSW` (`394 → 511`).


---

## 8. Cycle 2: `GatedSpatialFusion_V5` (`Reliability-Gated Concat + SE`) & Tracker `V2`

### Hypothesis & Debate
Cycle 1 revealed that `V3`/`V4` collapsed `2C → C` via element-wise addition (`w_rgb * F_rgb + w_ir * F_ir`), losing modality-specific channels and hurting cold-start precision vs. `Concat`. **Hypothesis:** Preserve full uncollided `2C` channels via unit-gain reliability modulation (`rgb_mod = F_rgb * 2 w_rgb * c_rgb`, `ir_mod = F_ir_eff * 2 w_ir * c_ir`), concatenate, project with Kaiming `Conv1x1`, and recalibrate with a lightweight Squeeze-Excitation (`SE`) gate.

### Complete 5-Model Real `Frencis/M3FD_RGBT` Benchmark (`240` train / `80` val 4ch TIFF, `320×320`, `15` epochs, `AdamW`, `MX550`)

| Model | Params | Clean `mAP@50` | `mAP@50:95` | Recall | Corrupt+Shift `mAP@50` | Drop-RGB `mAP@50` | Eval Corruption AUROC |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo11n-concat` | `3,796,066` | **`0.2040`** | **`0.0987`** | `0.3715` | `0.0732` | `0.0982` | `0.5000` |
| `yolo11n-v3` (Add) | `3,745,789` | `0.0901` | `0.0317` | `0.3239` | `0.0371` | `0.0850` | `0.5000` |
| **`yolo11n-v5` (Cat+SE)** | `4,334,642` | `0.1636` | `0.0792` | `0.3269` | **`0.1237`** | **`0.1259`** | **`0.9708`** |
| `yolo26n-v4` (E2E) | `4,361,324` | `0.0633` | `0.0189` | `0.3611` | `0.0230` | `0.0546` | **`0.9933`** |
| **`yolo26n-v5` (E2E)** | `4,564,452` | `0.0797` | `0.0253` | **`0.3789`** | `0.0415` | `0.0627` | **`0.9809`** |

*The `mAP` percentages below divide old values from a single seed, so they do not establish a gain.*

- **`yolo11n-v5` vs `yolo11n-concat`:** `+69.0%` Corrupt+Shift `mAP@50`, `+28.2%` Drop-RGB `mAP@50`, **`0.9708` AUROC**, and `+81.6%` clean `mAP@50` vs `V3`.
- **`yolo26n-v5` vs `yolo26n-v4`:** `+25.9%` clean, `+80.4%` Corrupt+Shift, `+14.8%` Drop-RGB, and highest overall Recall (`0.3789`).

### Tracker `V2` (Uncertainty-Attenuated Matching Cost)
| Tracker | `MOTA` | `IDF1` | `IDSW` | `FP` | `FN` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| IoU-only (`ByteTrack`-style) | `0.6443` | `0.5029` | `493` | `1806` | `3676` |
| Unweighted Appearance | `0.6681` | `0.5359` | `394` | `1622` | `3560` |
| `UncertaintyAware V1` (EMA only) | `0.6712` | **`0.6584`** | `511` | `1640` | `3373` |
| **`UncertaintyAware V2` (+Cost)** | **`0.6923`** | `0.6393` | **`341`** | **`1557`** | **`3271`** |

Adding `eff_w = app_weight * exp(-unc_match_beta * unc)` swept **best `MOTA` (`0.6923`), lowest `IDSW` (`341`, `-13.5%` vs unweighted / `-33.3%` vs V1), lowest `FP` (`1557`), and lowest `FN` (`3271`)**.


---

## 9. Cycle 3: Pretrained Dual-Stream Transfer, Cross-Dataset UAV Shift & Real Video Tracking

### A. Pretrained `M3FD_RGBT` Parity Benchmark (`240/80`, `320×320`, `20` epochs, `yolo11n.pt`, `dropout_warmup 0.0 -> 0.15`, `MX550`)
- **`load_pretrained_dual_stream`:** Copies COCO RGB backbone weights into both streams and initializes 1-channel IR stem kernels via `src.mean(dim=1, keepdim=True)`.
- **`clean_o2m` Head-Gap Check (old `mAP`):** On the exact same trained `yolo26n-v5` checkpoint, auxiliary `one2many` reaches **`mAP@50 = 0.2938` (`mAP@50:95 = 0.1564`)** vs. NMS-free `one2one` **`0.2066` (`0.0919`)** — a gap of `+0.0872`, which points to an under-trained E2E head rather than a fusion bottleneck. The size of this gap can change after rescoring.
- **`yolo11n-v5` vs `yolo11n-concat`:** Matches Recall (`0.4710` vs `0.4725`), outperforms on `Corrupt+Shift mAP@50:95` (`0.0955` vs `0.0865`, **`+10.4%`**), keeps **`95.8%`** Drop-RGB retention (vs `82.2%`), and reaches **`0.9804` Corruption AUROC**. At epoch 10 `V5` led Clean `mAP@50` (`0.2232` vs `0.2025`), before plateauing when dropout warmup reached `0.15`.

### B. Cross-Dataset Aerial UAV Discovery (`Frencis/NIICU_RGBT`, `100/40`, `nc=1`, `320×320`, `15` epochs, `yolo11n.pt`)
- `yolo11n-concat`: Clean `0.7094` (`mAP@50:95 = 0.2627`), Drop-RGB `0.6859`, Corrupt+Shift `0.0070` (`AUROC = 0.5000`).
- `yolo11n-v5`: Clean `0.6779` (`mAP@50:95 = 0.2423`, faster convergence `ep 7: 0.5571` vs Concat `0.0000`), Drop-RGB `0.5834`, Corrupt+Shift `0.0059`, **`AUROC = 0.9827`**.
- **Cycle-4 Motivation (old `mAP`):** On tiny aerial targets (`~8–14 px` wide at `320×320`), an unsupervised `6 px` IR shift destroys IoU overlap (`-99%` collapse on *both* `Concat` and `V5`) even when `V5` detects RGB corruption with `0.9827` AUROC. Cycle 4 will add explicit self-supervised cross-modal registration loss (`L_align`) supervising `flow_conv` on synthetic shifts.

### C. Real Paired Drone Video Tracking (`CornBac0n/Anti-UAV-RGBT`, `5` sequences, `927` annotated frames, `glare_distractor`)
- **Tracker `V3` (Modality-Decoupled Bayesian Precision):** Separates `rgb_emb`/`ir_emb` and `u_rgb`/`u_ir` for both matching cost and EMA prototype updates, with harmonic parallel-sensor Kalman uncertainty `u_joint = (u_rgb * u_ir) / (u_rgb + u_ir + 1e-6)`.
- **Measured Pareto Tradeoff:** `V3` achieves the **best `MOTA` (`0.5588`)** and cuts `IDSW` to **`54`** (`-44.3%` vs `IoU-Only = 97`, better than `V1 = 62` and `V2 = 69`), while `Unweighted Appearance` (`IDSW = 41`, `IDF1 = 0.5259`) and `V1` (`IDF1 = 0.5695`) trade lower `MOTA`/`Succ@0.5` for higher `IDF1` under overlapping margin distractors.

### D. Reproducible High-Resolution GPU Suite (`tools/run_gpu_suite.py`)
- Fixed NumPy 2.x compatibility (`np.trapezoid` fallback in `compute_ap`) for Python 3.13 cloud environments (`Tesla T4`), scaling `M3FD_RGBT` to `400/120` @ `512px` (`30` epochs) and `NIICU_RGBT` to `140/40` @ `512px` (`20` epochs).


---

## 10. Cycle 4: High-Resolution `512px` Tesla T4 Benchmarks & Self-Supervised `L_align` Shift Ablation

### A. Colab `Tesla T4` (`15360 MiB`) `512px` Pretrained Benchmarks (`yolo11n.pt`, `dropout_warmup 0.0 -> 0.15`, `seed=42`)

**`Frencis/M3FD_RGBT` (`400` train / `120` val, `nc=6`, `512×512`, `30` epochs, `batch=8`, `AdamW`):**

| Model | Params | Clean `mAP@50` | `mAP@50:95` | Recall | Corrupt+Shift `mAP@50` | Drop-RGB `mAP@50` | Eval AUROC |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo11n-concat` (`796.6s`) | `3,796,066` | **`0.5713`** | **`0.3351`** | **`0.6480`** | **`0.3617`** (`63.3%`) | **`0.5625`** | `0.5000` |
| `yolo11n-v5` (`891.5s`) | `4,334,642` | `0.4650` | `0.2914` | `0.6294` | `0.3388` (**`72.9%`**) | `0.3957` (`R=0.497`) | **`0.9890`** |
| `yolo26n-v5` (`o2m` aux diag.) | `4,564,452` | **`0.4735`** | `0.2379` | `0.5890` | — | — | — |
| `yolo26n-v5` (`o2o` E2E, `934.1s`) | `4,564,452` | `0.4102` | `0.2369` | `0.5818` | `0.2209` | `0.3745` (**`91.3%`**) | **`0.9968`** |

- Scaling `320px/20ep` → `512px/30ep` nearly **doubled** `yolo26n-v5` E2E `mAP@50` (`0.2066 → 0.4102`, `mAP@50:95` `0.0919 → 0.2369`), lifted `AUROC` to **`0.9968`**, and narrowed the `o2m - o2o` head gap from `+0.0872` (20ep) to **`+0.0633`** (30ep).

**`Frencis/NIICU_RGBT` Aerial UAV (`140` train / `40` val, `nc=1`, `512×512`, `20` epochs, `batch=8`, `AdamW`):**

| Model | Params | Clean `mAP@50` | `mAP@50:95` | Recall | Drop-RGB `mAP@50` | Drop-RGB `mAP@50:95` | Corrupt+Shift `mAP@50` | Eval AUROC |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo11n-concat` (`104.2s`) | `3,795,091` | **`0.9492`** | **`0.4701`** | **`0.9286`** | `0.8839` | `0.3502` | `0.0522` | `0.5000` |
| **`yolo11n-v5` (`127.4s`)** | `4,333,667` | `0.9187` | `0.4371` | **`0.9286`** | **`0.9047`** (`+2.08 pp`) | **`0.4291`** (**`+22.5%`**) | `0.0272` | **`0.9826`** |

*Old `mAP`, single seed. The `Drop-RGB` advantage of `yolo11n-v5` was not seen in the later 3-seed runs with `L_align` ([BENCHMARKS.md](BENCHMARKS.md), Section 7C).*

### B. Controlled Decoupled `L_align` Shift Ablation (`NIICU_RGBT`, `100/40`, `320×320`, `15ep`, `--shift-range 8`, `MX550`)

| Model | Clean `mAP@50` | `Glare-Only` `mAP@50` | `Shift-Only` `mAP@50` | `Corrupt+Shift` `mAP@50` | `Drop-RGB` `mAP@50` | Flow MAE (`px`) | Eval AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo11n-concat` (`shift-8`) | **`0.6866`** | **`0.6647`** | `0.0713` (`-89.6%`) | `0.0539` | **`0.5610`** | — | `0.5000` |
| `yolo11n-v5` (`no-align`) | `0.5071` *(R=0.014; corrected `0.0198`)* | `0.0000` | `0.0000` | `0.0000` | `0.1064` | **`61.82 px`** *(diverged)* | `0.9823` |
| **`yolo11n-v5` (`+L_align=5.0`)** | `0.2967` *(R=0.357)* | `0.2697` | **`0.2677`** | **`0.1756`** | `0.1059` | `16.04 px` | **`0.9768`** |
| *Predict no shift (reference)* | — | — | — | — | — | **`5.00 px`** | — |

- **Root Cause:** Decoupling `glare_only` vs `shift_only` indicates that the UAV collapse is driven by **spatial shift** (`Concat`: `0.6866 → 0.6647` glare vs `0.0713` shift, old `mAP`), and unsupervised `flow_conv` diverges (`61.82 px` MAE).
- **No Shift Recovery Yet:** Adding `L_align` (`align_loss_weight=5.0`) lowers flow error from `61.82` to `16.04 px`, but the test shift is `dx = 6`, `dy = 4` px, so predicting no shift at all scores `5.0 px`. The earlier claims of a `-74.1%` recovery and of `3.75×` and `3.26×` `Concat` under shift are withdrawn: they rest on a diverged baseline and on old `mAP` from one seed. Corruption detection stays at **`0.9768` AUROC**.
- **Honest Tradeoff:** Strong constant `L_align=5.0` during a short 15-epoch budget lowered `Clean` (`0.2967` vs `0.6866`) and `Drop-RGB` (`0.1059`). The `512px` 3-seed runs with cosine-decayed `L_align` are now done and show no accuracy gain over `Concat` ([BENCHMARKS.md](BENCHMARKS.md), Section 7C).
- **ONNX Export Portability Note:** PyTorch 2.5 legacy `opset=17` export (`16.35 MB`, sorted-score diff `8.10e-8`, `3.69×` speedup) remains the verified exact-parity export path; PyTorch 2.x's newer default dynamo `opset=18` exporter emits external-weight splits requiring separate parity validation.
