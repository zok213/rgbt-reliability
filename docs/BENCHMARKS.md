# Empirical Benchmark & Evidence Ledger

All metrics below come from executed scripts and logged runs. The only recomputed values are those marked *corrected*. Exact dataset split sizes, resolutions, epoch budgets, seeds, and hardware are stated for every table.

> **Correction (2026-12-27): `mAP` values were too high.** `compute_ap()` in `tools/train.py` drew a straight line from the last detection to recall `1`. For each class this added about `(1 − recall) × precision / 2` to `AP@50` for objects that were never found. The function now uses the COCO rule, where precision is `0` beyond the highest recall reached.
>
> - **Old values:** unless marked *corrected*, every `mAP@50` and `mAP@50:95` below, and every ratio or gap built from them, comes from the old function and has not been rescored. A difference between two models can change too, even in sign.
> - **Not affected:** precision, recall, AUROC, flow error, latency, registration and tracking results.
> - **AUROC of `Concat`:** `Concat` has no uncertainty output, so its `0.5000` is a placeholder and not a measured score.

---

## 1. Hardware Complexity Profiling (`NVIDIA GeForce MX550`, `640×640`, `batch=1`, `nc=1`, `FP32`)

| Model Variant | Ch | E2E | `reg_max` | Total Params | Fusion Params (%) | GMACs | GFLOPs | CPU (ms) | GPU (ms) | Peak VRAM (MB) |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `yolo11n-RGBT-midfusion` | 4 | No | 16 | 3,795,091 | 0 (0.00%) | 4.75 | 9.50 | 142.97 | 16.29 | 65.1 |
| `yolo11x-RGBT-gated-v3` | 4 | No | 16 | 84,679,918 | 3,848,475 (4.54%) | 162.24 | 324.48 | 2,168.37 | 214.18 | 541.5 |
| `yolo26n-RGBT-v4` | 4 | Yes | 1 | 4,092,843 | 331,021 (8.09%) | 4.91 | 9.82 | 380.62 | 86.97 | 66.0 |
| `yolo26s-RGBT-v4` | 4 | Yes | 1 | 16,234,155 | 1,268,109 (7.81%) | 19.09 | 38.19 | 569.39 | 50.38 | 145.0 |
| `yolo26m-RGBT-v4` | 4 | Yes | 1 | 34,301,611 | 2,573,965 (7.50%) | 64.21 | 128.42 | 2,381.59 | 113.37 | 285.4 |
| `yolo26x-RGBT-v4` | 4 | Yes | 1 | 94,413,483 | 5,728,653 (6.07%) | 176.46 | 352.93 | 3,733.38 | 278.45 | 585.5 |
| `yolo26n-RGBT-v4-6c` | 6 | Yes | 1 | 4,093,131 | 331,021 (8.09%) | 4.94 | 9.87 | 284.05 | 45.62 | 67.8 |

---

## 2. Eval-Time Diagnostic (`V3` vs. `V4`) & 3-Seed `V4.1` Micro-Ablation

Zero-init `model.eval()` test on a composite half-night (left) / half-day (right) frame:

| Metric (`model.eval()`) | `GatedSpatialFusion_V3` | `GatedSpatialFusion_V4` |
| :--- | :---: | :---: |
| Night Left RGB Gate | `0.1131` | `0.2391` |
| Day Right RGB Gate | `0.1131` | `0.5005` |
| Spatial Contrast (`\|Right − Left\|`) | `0.0000` | **`0.2614`** |
| Eval-Time Uncertainty Mean | `0.000000` (inactive) | **`0.3133`** (`softplus(-1.0)`) |

3-seed video-disjoint micro-ablation (`81` train / `43` unseen test pairs, `MX550`):
- Eval corruption AUROC: `Concat = 0.5000`, `V3 = 0.5000`, **`V4.1 = 0.9999 ± 0.0000`**.
- MSE reduction (`V4 -> V4.1`): clean `-19.8%` (`0.00257 -> 0.00206`), shift `-10.5%`, corrupt `-10.0%`, drop-RGB `-15.9%`.

---

## 3. `Frencis/M3FD_RGBT` Full Scaling Progression (`6` classes)

*Old `mAP`, single seed and small subsets. For the full split with corrected values and 3 seeds, see Section 8.*

### A. Cycle 2 — From Scratch (`240/80`, `320×320`, `15ep`, `seed=42`, `MX550`)

| Model | Params | Clean `mAP@50` | `mAP@50:95` | Recall | Corrupt+Shift `mAP@50` | Drop-RGB `mAP@50` | Eval AUROC |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo11n-concat` | `3,796,066` | **`0.2040`** | **`0.0987`** | `0.3715` | `0.0732` | `0.0982` | `0.5000` |
| `yolo11n-v3` (Add) | `3,745,789` | `0.0901` | `0.0317` | `0.3239` | `0.0371` | `0.0850` | `0.5000` |
| **`yolo11n-v5` (Cat+SE)** | `4,334,642` | `0.1636` | `0.0792` | `0.3269` | **`0.1237`** (`+69.0%`) | **`0.1259`** (`+28.2%`) | **`0.9708`** |
| `yolo26n-v4` (E2E) | `4,361,324` | `0.0633` | `0.0189` | `0.3611` | `0.0230` | `0.0546` | **`0.9933`** |
| **`yolo26n-v5` (E2E)** | `4,564,452` | `0.0797` | `0.0253` | **`0.3789`** | `0.0415` (`+80.4%` vs V4) | `0.0627` | **`0.9809`** |

### B. Cycle 3 — Pretrained `yolo11n.pt` Transfer (`240/80`, `320×320`, `20ep`, `dropout_warmup 0 -> 0.15`, `seed=42`, `MX550`)

| Model | Loaded Params | Clean `mAP@50` | `mAP@50:95` | Recall | Corrupt+Shift `mAP@50` | Corrupt `50:95` | Drop-RGB `mAP@50` | Eval AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo11n-concat` | `50.36%` | **`0.3151`** | **`0.1786`** | `0.4725` | **`0.1924`** | `0.0865` | **`0.2589`** (`82.2%`) | `0.5000` |
| `yolo11n-v5` | `44.10%` | `0.2336` | `0.1456` | `0.4710` | `0.1530` | **`0.0955`** | `0.2237` (**`95.8%`**) | **`0.9804`** |
| `yolo26n-v5` (`o2m` aux) | `60.19%` | **`0.2938`** | **`0.1564`** | `0.4874` | — | — | — | — |
| `yolo26n-v5` (`o2o` E2E) | `60.19%` | `0.2066` | `0.0919` | **`0.4918`** | `0.1161` | `0.0413` | `0.1808` (`87.5%`) | **`0.9503`** |

### C. Cycle 4 — High-Resolution `512px` Pretrained (`400/120`, `512×512`, `30ep`, `dropout_warmup 0 -> 0.15`, `seed=42`, `Tesla T4`)

| Model | Time (s) | Clean `mAP@50` | `mAP@50:95` | Recall | Corrupt+Shift `mAP@50` | Drop-RGB `mAP@50` | Eval AUROC |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo11n-concat` | `796.6` | **`0.5713`** | **`0.3351`** | **`0.6480`** | **`0.3617`** (`63.3%`) | **`0.5625`** | `0.5000` |
| `yolo11n-v5` | `891.5` | `0.4650` | `0.2914` | `0.6294` | `0.3388` (**`72.9%`**) | `0.3957` (`R=0.497`) | **`0.9890`** |
| `yolo26n-v5` (`o2m` aux) | — | **`0.4735`** | `0.2379` | `0.5890` | — | — | — |
| `yolo26n-v5` (`o2o` E2E) | `934.1` | `0.4102` | `0.2369` | `0.5818` | `0.2209` | `0.3745` (**`91.3%`**) | **`0.9968`** |

---

## 4. `Frencis/NIICU_RGBT` Aerial UAV Benchmark (`nc=1`)

### A. High-Resolution `512px` Pretrained (`140/40`, `512×512`, `20ep`, `seed=42`, `Tesla T4`)

| Model | Time (s) | Clean `mAP@50` | `mAP@50:95` | Recall | Drop-RGB `mAP@50` | Drop-RGB `50:95` | Corrupt+Shift `mAP@50` | Eval AUROC |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo11n-concat` | `104.2` | **`0.9492`** | **`0.4701`** | **`0.9286`** | `0.8839` | `0.3502` | `0.0522` | `0.5000` |
| **`yolo11n-v5`** | `127.4` | `0.9187` | `0.4371` | **`0.9286`** | **`0.9047`** (`+2.08 pp`) | **`0.4291`** (**`+22.5%`**) | `0.0272` | **`0.9826`** |

*Old `mAP`, single seed. The `Drop-RGB` advantage of `yolo11n-v5` was not seen in the later 3-seed runs with `L_align`, where it was lower than `Concat` in all `12` pairs (Section 7C).*

### B. Controlled Decoupled `L_align` Shift Ablation (`100/40`, `320×320`, `15ep`, `--shift-range 8`, `seed=42`, `MX550`)

| Model | Clean `mAP@50` | `Glare-Only` | **`Shift-Only` (`6px` IR roll)** | **`Corrupt+Shift`** | `Drop-RGB` | **Flow MAE (`px`)** | Eval AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo11n-concat` (`shift-8`) | **`0.6866`** | **`0.6647`** | `0.0713` (`-89.6%`) | `0.0539` | **`0.5610`** | — | `0.5000` |
| `yolo11n-v5` (`no-align`) | `0.5071` *(R=0.014; corrected `0.0198`)* | `0.0000` | `0.0000` | `0.0000` | `0.1064` | `61.82 px` *(diverged)* | `0.9823` |
| **`yolo11n-v5` (`+ L_align = 5.0`)** | `0.2967` *(R=0.357)* | `0.2697` | **`0.2677`** | **`0.1756`** | `0.1059` | `16.04 px` | **`0.9768`** |
| *Predict no shift (reference)* | — | — | — | — | — | **`5.00 px`** | — |

*Old `mAP`, single seed at `320px` and `15` epochs. The `Shift-Only` and `Corrupt+Shift` advantage over `Concat` was not reproduced at `512px` in four 3-seed runs; see Section 7C.*

- **`L_align` does not align the images yet.** The test shift is `dx = 6`, `dy = 4` px, so predicting no shift at all gives a flow MAE of `5.0 px`. `L_align` lowered the error from `61.82` to `16.04 px`, which is still worse than that reference. The earlier description of this change as a `-74.1%` recovery is withdrawn.
- **The `0.5071` for `no-align` came from the scoring error.** It is exactly what the old function returns when `1` of `70` objects is found with no false positive. The fixed function gives `0.0198`.
- **The ratios to `Concat` under shift (`3.75×`, `3.26×`) are withdrawn.** They divide two old `mAP` values from one seed.

---

## 5. Trained `ONNXRuntime` Parity & CPU Speedup (`PyTorch 2.5`, `opset=17`, `320×320`, `FP32`, NMS-free `[1, 300, 6]`)

| Model | Size (MB) | Parity Check | PyTorch CPU (ms) | ONNXRuntime CPU (ms) | Speedup |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `yolo26n-RGBT-v4` | `16.36` | `max_abs_diff = 6.1e-5` | `205.13` | **`35.46`** (`28.2 FPS`) | **`5.78×`** |
| `yolo26n-RGBT-v5` | `16.35` | `sorted-score diff = 8.10e-8` | `350.11` | **`94.85`** | **`3.69×`** |

---

## 6. Online Tracking Benchmarks (`rgbt_core/tracker.py`)

### A. 20-Sequence Multi-Target Crossing (`benchmarks/benchmark_tracker.py`, `120` frames/seq, smoke/glare bursts)

| Tracker | `MOTA` | `IDF1` | `IDSW` | `FP` | `FN` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| IoU-only (`ByteTrack`-style) | `0.6443` | `0.5029` | `493` | `1806` | `3676` |
| Unweighted Appearance | `0.6681` | `0.5359` | `394` | `1622` | `3560` |
| `UncertaintyAware V1` (EMA only) | `0.6712` | **`0.6584`** | `511` | `1640` | `3373` |
| **`UncertaintyAware V2` (+Match Cost)** | **`0.6923`** | `0.6393` | **`341`** | **`1557`** | **`3271`** |

### B. Real Paired Drone Video (`CornBac0n/Anti-UAV-RGBT`, `5` seqs, `927` annotated frames, `glare_distractor`, non-oracle)

| Tracker | `MOTA` | `IDF1` | `IDSW` | `Succ@0.5` | `Prec@20px` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| IoU-only (`ByteTrack`-style) | `0.5556` | `0.3332` | `97` | **`0.9439`** | **`0.9331`** |
| Unweighted Appearance | `0.5049` | `0.5259` | **`41`** | `0.8803` | `0.8296` |
| `UncertaintyAware V1` (scalar EMA) | `0.4509` | **`0.5695`** | `62` | `0.8652` | `0.7767` |
| `UncertaintyAware V2` (+Match Cost) | `0.5556` | `0.4586` | `69` | `0.9277` | `0.8824` |
| **`UncertaintyAware V3` (Decoupled)** | **`0.5588`** | `0.3988` | `54` (`-44.3%` vs IoU) | `0.9202` | `0.8770` |

---

## 7. Cycle 5 — 3-Seed `512px` `mean ± std`, Cosine `L_align`, Coarse Registration & Quantization

All Cycle-5 runs use commit `739b778` (with `M3FD` `seed=42` from identical hyperparameters on `7d129d2`), `Tesla T4` (`15360 MiB`, `PyTorch 2.14.1+cu130`, `ORT 1.32.0`) unless noted as local CPU/`MX550`. Sample std uses `ddof=1`.

### A. 3-Seed `M3FD_RGBT` (`400/120`, `512×512`, `30ep`, `seeds 42/43/44`, `shift_range=4`)

| Model | Clean `mAP@50` | `mAP@50:95` | Recall | `Glare-Only` (`n=2`)* | `Corrupt+Shift` | `Drop-RGB` | Eval AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo11n-concat` | **`0.5250 ± 0.0401`** | **`0.3128 ± 0.0193`** | **`0.6380 ± 0.0087`** | `0.4287 ± 0.0412` | **`0.3529 ± 0.0136`** | `0.3795 ± 0.1676` | `0.5000 ± 0.0000` |
| **`yolo11n-v5`** | `0.4720 ± 0.0075` | `0.2886 ± 0.0024` | `0.6235 ± 0.0051` | **`0.4526 ± 0.0117`** | `0.3506 ± 0.0147` (`74.3%`) | **`0.4249 ± 0.0380`** | **`0.9852 ± 0.0040`** |
| `yolo26n-v5` (`o2o`) | `0.4162 ± 0.0087` | `0.2293 ± 0.0106` | `0.6132 ± 0.0293` | `0.3767 ± 0.0107` | `0.2594 ± 0.0367` | `0.3671 ± 0.0333` | **`0.9933 ± 0.0050`** |
| `yolo26n-v5` (`o2m` aux) | `0.4599 ± 0.0355` | — | — | — | — | — | — |

*Old `mAP`; Section 8 has corrected 3-seed values on the full split. \*`Glare-Only` and `Shift-Only` decoupled evaluation modes were evaluated on seeds `43` and `44` (`n=2`).*

### B. `yolo26n-v5` Longer-Horizon `o2m -> o2o` Head-Gap Trajectory (`M3FD_RGBT`, `seed=42`, `Tesla T4`)

| Epochs | Res | `o2m` Aux `mAP@50` | `o2o` E2E `mAP@50` | Head Gap (`o2m − o2o`) | `o2o` `50:95` | Recall | `Glare-Only` | `Corrupt+Shift` | `Drop-RGB` | Eval AUROC |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `20` *(C3)* | `320` | `0.2938` | `0.2066` | **`+0.0872`** | `0.0919` | `0.4918` | — | `0.1161` | `0.1808` | `0.9503` |
| `30` *(C4)* | `512` | `0.4735` | `0.4102` | **`+0.0633`** | `0.2369` | `0.5818` | — | `0.2209` | `0.3745` | **`0.9968`** |
| **`60` *(C5)*** | `512` | **`0.4967`** | **`0.4709`** | **`+0.0258` (`-59.2%`)** | **`0.2798`** | **`0.6605`** | **`0.4532`** | **`0.3027`** | **`0.4201`** | **`0.9854`** |

*Old `mAP`. The two heads differ in recall, so the size of the head gap can change after rescoring.*

### C. `NIICU_RGBT` Cosine `L_align` (`140/40`, `512×512`, `20ep`, `--shift-range 8`, `Tesla T4`)

| Setting | Seeds | `mAP@50` | Clean | `Glare-Only` | `Shift-Only` | `Corrupt+Shift` | `Drop-RGB` | Eval AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo11n-concat` *(C5)* | `3` (`42–44`) | old | `0.8946 ± 0.0086` | `0.7489 ± 0.0110` | `0.6987 ± 0.0284` | `0.4773 ± 0.0206` | `0.3876 ± 0.1384` | `0.5000 ± 0.0000` |
| `yolo11n-v5` (`cosine w=2.0`, *C5*) | `3` (`42–44`) | old | `0.8709 ± 0.0376` | `0.7599 ± 0.0422` | `0.5310 ± 0.3140` | `0.3312 ± 0.1811` | `0.2293 ± 0.3972` | `0.9916 ± 0.0107` |
| `yolo11n-concat` *(C6, run A)* | `3` (`42–44`) | corrected | `0.9020 ± 0.0265` | `0.7381 ± 0.0743` | `0.5901 ± 0.1064` | `0.3527 ± 0.0564` | `0.2726 ± 0.1097` | `0.5000 ± 0.0000` |
| `yolo11n-v5` (`cosine w=5.0`, *C6, run A*) | `3` (`42–44`) | corrected | `0.8231 ± 0.0703` | `0.7261 ± 0.1039` | `0.6063 ± 0.1383` | `0.3456 ± 0.1126` | `0.0724 ± 0.1018` | `0.9956 ± 0.0025` |
| `yolo11n-concat` *(C6, run B)* | `3` (`42–44`) | corrected | `0.8888 ± 0.0361` | `0.7360 ± 0.0471` | `0.7072 ± 0.0915` | `0.4187 ± 0.0880` | `0.2775 ± 0.1656` | `0.5000 ± 0.0000` |
| `yolo11n-v5` (`cosine w=5.0`, *C6, run B*) | `3` (`42–44`) | corrected | `0.8285 ± 0.0208` | `0.7402 ± 0.0427` | `0.5344 ± 0.1920` | `0.2886 ± 0.1084` | `0.1193 ± 0.1178` | `0.9868 ± 0.0040` |
| `yolo11n-concat` *(C6, run C)* | `3` (`42–44`) | corrected | `0.8718 ± 0.0381` | `0.7081 ± 0.0658` | `0.6284 ± 0.0864` | `0.3500 ± 0.0825` | `0.2466 ± 0.1361` | `0.5000 ± 0.0000` |
| `yolo11n-v5` (`cosine w=5.0`, *C6, run C*) | `3` (`42–44`) | corrected | `0.8342 ± 0.0870` | `0.6445 ± 0.1266` | `0.5682 ± 0.1471` | `0.3267 ± 0.0592` | `0.0047 ± 0.0082` | `0.9959 ± 0.0035` |
| `yolo11n-concat` *(C6, run D)* | `3` (`42–44`) | corrected | `0.8860 ± 0.0179` | `0.7293 ± 0.0586` | `0.5573 ± 0.1937` | `0.3181 ± 0.0896` | `0.3705 ± 0.1977` | `0.5000 ± 0.0000` |
| `yolo11n-v5` (`cosine w=5.0`, *C6, run D*) | `3` (`42–44`) | corrected | `0.7721 ± 0.0806` | `0.6491 ± 0.1200` | `0.4200 ± 0.0590` | `0.2697 ± 0.0387` | `0.0109 ± 0.0188` | `0.9783 ± 0.0183` |

*Corrected values are recomputed from the saved precision and recall as `mAP@50 − (1 − recall) × precision / 2`, which works here because the dataset has one class. On run B, where the predictions were kept, they agree with the fixed function to within `0.01`. The Cycle-5 rows (`C5`) have no saved precision and keep the old values, so they cannot be compared with the corrected rows.*

**`yolo11n-v5` (`cosine w=5.0`) minus `yolo11n-concat`, in percentage points.** Runs A, B, C and D repeat the setting above with the same commit (`5f00e14`) and the same seeds, which gives `12` matched pairs. Runs A, B and C ran on Colab and run D on Kaggle, all on a `Tesla T4`. The `mAP@50` columns are corrected; `mAP@50:95` cannot be corrected from the saved values.

| Condition | Run A `mAP@50` | Run B `mAP@50` | Run C `mAP@50` | Run D `mAP@50` | Mean of `12` pairs | V5 lower in | Mean `mAP@50:95` *(old)* | V5 lower in *(old)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Clean` | `−7.9` | `−6.0` | `−3.8` | `−11.4` | `−7.3` | `11/12` | `−9.0` | `12/12` |
| `Glare-Only` | `−1.2` | `+0.4` | `−6.4` | `−8.0` | `−3.8` | `6/12` | `−5.8` | `12/12` |
| `Shift-Only` | `+1.6` | `−17.3` | `−6.0` | `−13.7` | `−8.9` | `6/12` | `−4.5` | `8/12` |
| `Corrupt+Shift` | `−0.7` | `−13.0` | `−2.3` | `−4.8` | `−5.2` | `7/12` | `−3.1` | `8/12` |
| `Drop-RGB` | `−20.0` | `−15.8` | `−24.2` | `−36.0` | `−24.0` | `12/12` | `−9.8` | `10/12` |

- **`Clean` accuracy is lower than `Concat` in `11` of `12` pairs.** The mean change is `−7.3 pp` corrected `mAP@50`, and `−9.0 pp` old `mAP@50:95`.
- **No consistent gain under shift or glare.** `Shift-Only` changes sign between runs. `Corrupt+Shift` is lower on average in all four runs, but by only `0.7 pp` in run A, which is within the error of the correction; one of its `7` lower pairs is a tie. All three conditions change sign between seeds.
- **The predicted shift is worse than no prediction.** Flow MAE is `9.5–31.2 px` over the `12` trainings, against `5.0 px` for predicting no shift (Section 4B).
- **Without RGB, `yolo11n-v5` is lower than `Concat` in all `12` pairs**, although one pair differs by only `0.2 pp`, which is within the error of the correction. It averages `0.05` against `0.29` and scored `0.0000` in `5` of `12` trainings, while the lowest `Concat` score is `0.115`.
- **The earlier single-seed `Drop-RGB` result did not replicate.** `seed=42` first gave an old `mAP@50` of `0.7760` (`2.05×` `Concat`) in Cycle 5; repeating that seed on commit `5f00e14` gave corrected values of `0.000` / `0.097` / `0.000` / `0.000`.
- **Corruption detection does replicate:** AUROC `0.9956 ± 0.0025` / `0.9868 ± 0.0040` / `0.9959 ± 0.0035` / `0.9783 ± 0.0183`. `Concat` has no uncertainty output, so there is no score to compare.
- **Repeating one seed moves the scores a lot.** `yolo11n-concat` with `seed=42` gave corrected `Clean` `0.916` / `0.917` / `0.843` / `0.879`, `Shift-Only` `0.574` / `0.785` / `0.599` / `0.707` and `Drop-RGB` `0.146` / `0.455` / `0.115` / `0.584`. GPU training here is not deterministic and the validation subset has only `40` images, so small differences between models should not be read as real effects.

### D. Upstream Coarse Cross-Modal Registration (`CoarseRGBTRegistrar`, `40` real frames each, `320px`)

| Dataset & Motion Model | Scenario | Accept (%) | Corner RMSE Before -> After (`px`) | Median After (`px`) | Reduction | Within `±8 px` | NCC Before -> After | Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M3FD_RGBT` (`affine`) | `large_translation` | `100.0%` | `22.59 ->` **`1.16`** | `0.95` | **`-94.9%`** | `0.0% ->` **`100.0%`** | `0.2071 -> 0.7395` | `50.96` |
| `M3FD_RGBT` (`affine`) | `fov_scale_rot_shift` | `97.5%` | `26.67 ->` **`2.14`** | `0.99` | **`-92.0%`** | `0.0% ->` **`95.0%`** | `0.2364 -> 0.7349` | `53.69` |
| `M3FD_RGBT` (`affine`) | `corrupted_ir_safety` | `0.0%` | — (**`100.0%` fallback**) | — | — | — | `0.0005 -> 0.0030` | `65.47` |
| `M3FD_RGBT` (`homography`) | `projective_homography` | `100.0%` | `14.42 ->` **`2.03`** | `1.67` | **`-86.0%`** | `5.0% ->` **`97.5%`** | `0.3382 -> 0.7406` | `129.53` |
| `M3FD_RGBT` (`homography`) | `corrupted_ir_safety` | `0.0%` | — (**`100.0%` fallback**) | — | — | — | `0.0005 -> 0.0010` | `114.92` |
| `NIICU_RGBT` (`affine`) | `large_translation` | `100.0%` | `22.59 ->` **`2.89`** | `1.15` | **`-87.2%`** | `0.0% ->` **`95.0%`** | `0.1492 -> 0.4296` | `47.46` |
| `NIICU_RGBT` (`affine`) | `fov_scale_rot_shift` | `100.0%` | `26.67 -> 7.91` | `1.31` | **`-70.3%`** | `0.0% -> 82.5%` | `0.1554 -> 0.4090` | `89.47` |
| `NIICU_RGBT` (`affine`) | `corrupted_ir_safety` | `0.0%` | — (**`100.0%` fallback**) | — | — | — | `-0.0005 -> 0.0089` | `47.28` |

### E. `ONNXRuntime` `FP32` vs `FP16-weight` vs Static `INT8 QDQ` (`80` real `M3FD_RGBT` val images, `opset=17`, `dynamo=False`)

| Resolution & Stack | Precision | Size (MB) | Compression | ORT CPU (ms) | FPS | Speedup vs FP32 | Val `mAP@50` | Val `mAP@50:95` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `320px` (`PyTorch 2.5.1`, `ORT 1.24.1`) | `FP32` | `16.35` | `1.00×` | **`41.94`** | **`23.84`** | `1.00×` | `0.2066` | `0.0919` |
| `320px` (`PyTorch 2.5.1`, `ORT 1.24.1`) | `FP16-w` *(Cast)* | `8.33` | `1.96×` | `90.17` | `11.09` | `0.47×` | `0.2065` | `0.0918` |
| `320px` (`PyTorch 2.5.1`, `ORT 1.24.1`) | `INT8 QDQ` (`24` cal) | **`4.79`** | **`3.41×`** | `46.13` | `21.68` | `0.91×` | **`0.2086`** | **`0.0955`** |
| `512px` (`PyTorch 2.14.1`, `ORT 1.32.0`) | `FP32` | `16.42` | `1.00×` | `186.39` | `5.37` | `1.00×` | `0.4277` | `0.2330` |
| `512px` (`PyTorch 2.14.1`, `ORT 1.32.0`) | **`FP16-w` *(Cast)*** | `8.40` | `1.95×` | **`131.70`** | **`7.59`** | **`1.42×`** | **`0.4278`** | **`0.2334`** |
| `512px` (`PyTorch 2.14.1`, `ORT 1.32.0`) | `INT8 QDQ` (`24` cal) | **`4.85`** | **`3.38×`** | `166.68` | `6.00` | `1.12×` | `0.3898` | `0.2201` |

*Old `mAP`. File size and latency are not affected.*

---

## 8. Cycle 6 — Full `M3FD_RGBT`, `512px`, 100 Epochs, Corrected `mAP`

Every `mAP` value in this section is *corrected*: it comes from the fixed `compute_ap()` on stored predictions. The scores of all `12` runs are in [results/m3fd_100ep_corrected.json](results/m3fd_100ep_corrected.json), and `tests/test_benchmark_tables.py` checks the tables below against that file.

**Setup.** `Frencis/M3FD_RGBT` revision `9ccb505`, full split (`3,780` train / `420` val, `6` classes), `512×512`, `100` epochs, `batch=16`, `AdamW`, `lr=1e-3`, `yolo11n.pt` transfer, `--dropout-warmup --target-dropout 0.15 --shift-range 4`, AMP, `Tesla T4`. The first three trainings (`yolo11n-concat`, `yolo11n-v5`, `yolo26n-v5`, all `seed=42`) use commit `5f00e14`; the others use `c598334`, whose training code differs only in `compute_ap()`. Evaluation uses confidence `0.05` and the `one2one` head for `yolo26n`. `Shift-Only` rolls the IR image by `dx = 6`, `dy = 4` px, and the noise conditions are averaged over `3` noise seeds. Sample std uses `ddof=1`.

### A. `V5` against `Concat` on `yolo26n` (seeds `42/43/44`, `mAP@50`)

Both models use the same recipe, including `--align-loss-weight 5.0`, which makes the trainer corrupt `50%` of the batches. `Concat` has no flow output, so its alignment loss is zero. Differences are in percentage points.

| Condition | `yolo26n-concat` | `yolo26n-v5` | `V5 − Concat`, per seed | Mean | 95% interval, paired seeds | 95% interval, independent seeds | Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Clean` | `0.7127 ± 0.0021` | `0.7089 ± 0.0082` | `+0.1` / `+0.3` / `−1.6` | `−0.4` | `[−2.9, +2.2]` | `[−2.3, +1.5]` | not shown |
| `Glare-Only` | `0.6685 ± 0.0026` | `0.6671 ± 0.0062` | `+0.4` / `−0.1` / `−0.7` | `−0.1` | `[−1.5, +1.2]` | `[−1.4, +1.2]` | not shown |
| `Shift-Only` | `0.5611 ± 0.0172` | `0.6024 ± 0.0197` | `+4.4` / `+3.9` / `+4.1` | `+4.1` | `[+3.5, +4.8]` | `[−0.1, +8.3]` | **shown** |
| `Corrupt+Shift` | `0.4092 ± 0.0204` | `0.4268 ± 0.0185` | `+1.0` / `+1.8` / `+2.5` | `+1.8` | `[−0.1, +3.6]` | `[−2.7, +6.2]` | repeated |
| `Drop-RGB` | `0.5500 ± 0.0219` | `0.6104 ± 0.0142` | `+5.1` / `+9.9` / `+3.1` | `+6.0` | `[−2.7, +14.7]` | `[+1.6, +10.5]` | **repeated** |
| `Clean`, `mAP@50:95` | `0.4555 ± 0.0053` | `0.4469 ± 0.0044` | `−1.2` / `−1.6` / `+0.1` | `−0.9` | `[−3.1, +1.4]` | `[−2.0, +0.2]` | not shown |

*Outcome follows a rule fixed before seeds `43` and `44` were trained. **Shown:** the paired-seed interval excludes `0`. **Repeated:** both new seeds have the sign of `seed=42`, and the interval of their mean over blocks of neighbouring images excludes `0`. The independent-seed interval (Welch) was added afterwards as a stricter check of `Shift-Only`. No correction for multiple comparisons was applied.*

- **`Clean` and `Glare-Only`: no gain from `V5`.** The differences are small and change sign between seeds.
- **`Drop-RGB`: `V5` is higher in all three seeds**, by `+3.1` to `+9.9 pp`. Over the two new seeds the image interval is `[+4.2, +9.3]`. The gain also appears in `mAP@50:95` (`+3.1 pp`).
- **`Shift-Only`: `V5` is higher by about `4 pp` in all three seeds** (`+3.4 pp` in `mAP@50:95`), but the independent-seed interval just includes `0`.
- **`Corrupt+Shift`: a small gain** (`+1.8 pp`) with the same sign in all three seeds. It should not be relied on.
- **Flow still does not align the images.** Flow MAE under shift is `6.56` / `6.64` / `6.76 px`, against `5.0 px` for predicting no shift.
- **Corruption detection is near perfect on this test** (`0.9996–0.9998` AUROC), but the test uses the same kind of half-frame noise as training. It does not show detection of other faults.
- **Head gap:** `one2many` minus `one2one` `Clean` `mAP@50` is `+0.65` / `+1.19` / `+2.72 pp` for `V5` and `+1.48` / `+1.78` / `+0.98 pp` for `Concat`, so `V5` does not narrow it.
- **Cost:** `V5` has `4,564,452` parameters against `3,909,980` (`+17%`), and training took about `35%` longer (seeds `43` and `44`, two trainings sharing one machine).

### B. Modality Dropout or Fusion Module? (`yolo26n`, seeds `42/43/44`, `mAP@50`)

`V5` trains with modality dropout and the plain `Concat` model does not. A third model, `Concat + dropout`, adds the modality dropout of `V5` to the three `Concat` layers and changes nothing else. During training, each layer replaces the RGB or the IR features of a batch with a learnable vector. The probability rises from `0` to `0.15` over the first `35%` of the epochs, and a layer never drops both streams at once. This adds `1,024` parameters (`3,911,004` in total). In `eval()` the model is a plain `Concat` model.

| Condition | `Concat` | `Concat + dropout` | `V5` |
| :--- | :---: | :---: | :---: |
| `Clean` | `0.7127 ± 0.0021` | `0.7150 ± 0.0045` | `0.7089 ± 0.0082` |
| `Glare-Only` | `0.6685 ± 0.0026` | `0.6745 ± 0.0050` | `0.6671 ± 0.0062` |
| `Shift-Only` | `0.5611 ± 0.0172` | `0.5998 ± 0.0180` | `0.6024 ± 0.0197` |
| `Corrupt+Shift` | `0.4092 ± 0.0204` | `0.4306 ± 0.0147` | `0.4268 ± 0.0185` |
| `Drop-RGB` | `0.5500 ± 0.0219` | `0.5963 ± 0.0025` | `0.6104 ± 0.0142` |
| `Clean`, `mAP@50:95` | `0.4555 ± 0.0053` | `0.4581 ± 0.0010` | `0.4469 ± 0.0044` |

The lead of `V5` over `Concat` is split into two steps. **Dropout** is `Concat + dropout` minus `Concat`. **Module** is `V5` minus `Concat + dropout`, so it covers the fusion layers and their auxiliary losses.

| Condition | Step | Per seed (pp) | Mean | 95% interval, images | 95% interval, independent seeds | Outcome |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Clean` | dropout | `+0.3` / `+0.8` / `−0.4` | `+0.2` | `[−1.2, +1.5]` | `[−0.7, +1.2]` | not clear |
| `Clean` | module | `−0.2` / `−0.5` / `−1.1` | `−0.6` | `[−1.6, +0.4]` | `[−2.3, +1.1]` | not clear |
| `Glare-Only` | dropout | `+1.0` / `+0.5` / `+0.4` | `+0.6` | `[−0.9, +2.0]` | `[−0.4, +1.6]` | not clear |
| `Glare-Only` | module | `−0.6` / `−0.6` / `−1.1` | `−0.7` | `[−2.0, +0.6]` | `[−2.0, +0.5]` | not clear |
| `Shift-Only` | dropout | `+4.5` / `+5.5` / `+1.6` | `+3.9` | `[+1.5, +5.9]` | `[−0.1, +7.9]` | **clear** |
| `Shift-Only` | module | `−0.1` / `−1.6` / `+2.5` | `+0.3` | `[−1.3, +1.9]` | `[−4.0, +4.5]` | not clear |
| `Corrupt+Shift` | dropout | `+2.0` / `+3.5` / `+1.0` | `+2.1` | `[+0.4, +3.8]` | `[−2.1, +6.3]` | **clear** |
| `Corrupt+Shift` | module | `−1.0` / `−1.7` / `+1.5` | `−0.4` | `[−2.0, +1.1]` | `[−4.2, +3.5]` | not clear |
| `Drop-RGB` | dropout | `+3.9` / `+7.0` / `+3.0` | `+4.6` | `[+2.7, +6.9]` | `[−0.7, +10.0]` | **clear** |
| `Drop-RGB` | module | `+1.3` / `+2.9` / `+0.1` | `+1.4` | `[−0.2, +3.2]` | `[−2.0, +4.8]` | not clear |
| `Clean`, `mAP@50:95` | dropout | `−0.1` / `−0.1` / `+0.9` | `+0.3` | `[−0.6, +1.3]` | `[−1.0, +1.5]` | not clear |
| `Clean`, `mAP@50:95` | module | `−1.1` / `−1.5` / `−0.8` | `−1.1` | `[−2.1, −0.1]` | `[−2.1, −0.1]` | **clear** (lower) |

*The rule was fixed before the `Concat + dropout` models were trained, but after the `V5` and `Concat` scores were known. **Clear:** the same sign in all three seeds, and the interval of the three-seed mean over blocks of neighbouring images excludes `0`. `Drop-RGB` is the main condition. No correction for multiple comparisons was applied.*

- **Modality dropout explains most of the `V5` lead in these runs.** It gives `+4.6` of the `+6.0 pp` under `Drop-RGB` and `+3.9` of the `+4.1 pp` under `Shift-Only`.
- **There is no clear gain from the fusion module.** This does not mean that its effect is zero. Under `Drop-RGB` it is positive in all three seeds, and the image interval allows up to about `+3 pp`.
- **Three seeds are few.** The independent-seed intervals of the three clear dropout steps still include `0`, so the size of the dropout gain is uncertain.
- **`Clean` `mAP@50:95` is lower with `V5`** than with `Concat + dropout` (`−1.1 pp`). This is a secondary result and only just passes the rule.

### C. Single-Seed Runs (`seed=42`, `mAP@50`)

| Model | Corrupted batches | `Clean` | `Glare-Only` | `Shift-Only` | `Corrupt+Shift` | `Drop-RGB` | `Clean` `mAP@50:95` | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo11n-concat` | `35%` | `0.6594` | `0.6211` | `0.5704` | `0.4455` | `0.5157` | `0.4387` | `0.7539` |
| `yolo11n-v5` | `50%` | `0.6577` | `0.6217` | `0.5877` | `0.4370` | `0.5345` | `0.4321` | `0.7592` |
| `yolo26n-concat` | `35%` | `0.7037` | `0.6637` | `0.5973` | `0.4489` | `0.5720` | `0.4518` | `0.8211` |

- **On `yolo11n`, no difference between `V5` and `Concat` is clear.** The intervals over images are `[−2.6, +2.5]` for `Clean`, `[−0.5, +4.9]` for `Shift-Only` and `[−0.5, +3.7]` for `Drop-RGB`. The two runs also differ in the share of corrupted batches.
- **The `Clean` lead of `yolo26n-v5` over `yolo11n-concat` (`+5.3 pp`, `seed=42`) comes from the detector.** With `Concat` and `35%` corrupted batches in both, `yolo26n` is higher than `yolo11n` by `+4.4 pp` `[+1.4, +8.3]` on `Clean`, `+4.3 pp` `[+1.0, +8.0]` on `Glare-Only` and `+5.6 pp` `[+2.5, +9.0]` on `Drop-RGB`. This includes the backbone, the NMS-free head, the loss and the share of pretrained weights (`70%` against `50%`).
- **The old function was too high by `5.7–10.1 pp` here.** It gave `0.7562` / `0.7586` / `0.7690` `Clean` `mAP@50` for `yolo11n-concat`, `yolo11n-v5` and `yolo26n-v5` (`seed=42`), against `0.6594` / `0.6577` / `0.7124` after the fix.

### D. Limits

- **Near-duplicate frames.** `415` of the `420` validation images have a neighbouring frame number (`±1`) in the training set. In a local sample, thermal frames one or two numbers apart had a median correlation of `0.90` (`17` pairs), against `0.40` for random pairs. The split comes with the dataset; scores on new scenes may be lower.
- **Model selection.** `best.pt` was chosen on the same `420` images, with the old `compute_ap()` in every run.
- **Mechanism.** Part B separates modality dropout from the rest of `V5`. It does not separate the gate, the flow, the channel attention and the auxiliary losses from each other.
- **Training corruption matters.** The `yolo26n-concat` run with `35%` corrupted batches scored `0.5973` under `Shift-Only` and `0.5720` under `Drop-RGB`, higher than the `50%` run with the same seed (`0.5743` and `0.5606`). Part of the gap to `V5` may depend on this setting.
- **Not general.** On `NIICU_RGBT` (Section 7C), `yolo11n-v5` was lower than `Concat` under `Drop-RGB` in all `12` pairs.

### E. Reproduction

```bash
python -u tools/train.py --variant yolo26n-v5 \
  --train-images data/m3fd_full/train/images --train-labels data/m3fd_full/train/labels \
  --val-images data/m3fd_full/val/images --val-labels data/m3fd_full/val/labels \
  --nc 6 --imgsz 512 --epochs 100 --batch 16 --lr 0.001 --seed 42 --optimizer adamw \
  --pretrained weights/yolo11n.pt --dropout-warmup --target-dropout 0.15 --shift-range 4 \
  --align-loss-weight 5.0 --align-schedule cosine --align-min-ratio 0.05 --align-hold-frac 0.20 \
  --workers 2 --cache-ram --amp --eval-interval 10 --out-dir runs/m3fd_full_yolo26n_v5
```

The `Concat` runs use the same command with `--variant yolo26n-concat`. Its model file, `yolo26-RGBT-concat.yaml`, is `yolo26-RGBT-v5.yaml` with only the three fusion layers (`25`–`27`) replaced by `Concat`.

The `Concat + dropout` runs correspond to `--variant yolo26n-concat-dropout`. They were trained with a script that added the same layer at commit `c598334`; the variant was added to `tools/train.py` afterwards. It loads the three trained models and reproduces their stored detections on the `40` images checked, but a new training with the same seed will not give identical weights.

The `yolo11n-concat` run used `--align-loss-weight 0.0`, which corrupts `35%` of the batches. A current checkout selects `best.pt` with the fixed `compute_ap()`, so the chosen epoch can differ from the runs above.

---

## 9. Exact Reproduction Commands

```bash
# Unit & integration tests
pytest -p no:cacheprovider tests/ -v

# Full pretrained 512px GPU suite (M3FD_RGBT + NIICU_RGBT + ONNX)
python -u tools/run_gpu_suite.py --out-dir runs/gpu_suite --imgsz 512 --batch 8

# Cycle-4 decoupled L_align ablation on NIICU_RGBT
python -u tools/train.py --variant yolo11n-v5 \
  --train-images data/niicu_sub/train/images --train-labels data/niicu_sub/train/labels \
  --val-images data/niicu_sub/val/images --val-labels data/niicu_sub/val/labels \
  --nc 1 --imgsz 320 --epochs 15 --batch 8 --seed 42 \
  --pretrained weights/yolo11n.pt --dropout-warmup --target-dropout 0.15 \
  --shift-range 8 --align-loss-weight 5.0 --out-dir runs/niicu_v5_lalign

# ONNX export & parity verification (single-file opset=17)
python -u tools/export_onnx.py --scale n --fusion v5 --ch 4 --nc 6 --imgsz 320 \
  --weights runs/m3fd_yolo26n-v5/best.pt --output yolo26n_rgbt_v5.onnx

# Tracking benchmarks
python benchmarks/benchmark_tracker.py --n-seq 20 --n-frames 120
python benchmarks/benchmark_anti_uav.py --data-dir data/anti_uav_sub --protocol glare_distractor
```
