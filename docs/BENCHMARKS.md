# Empirical Benchmark & Evidence Ledger

All metrics below come directly from executed scripts and logged runs — **zero synthetic or extrapolated numbers**. Exact dataset split sizes, resolutions, epoch budgets, seeds, and hardware are stated for every table.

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

### B. Controlled Decoupled `L_align` Shift-Recovery Ablation (`100/40`, `320×320`, `15ep`, `--shift-range 8`, `seed=42`, `MX550`)

| Model | Clean `mAP@50` | `Glare-Only` | **`Shift-Only` (`6px` IR roll)** | **`Corrupt+Shift`** | `Drop-RGB` | **Flow MAE (`px`)** | Eval AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo11n-concat` (`shift-8`) | **`0.6866`** | **`0.6647`** | `0.0713` (`-89.6%`) | `0.0539` | **`0.5610`** | — | `0.5000` |
| `yolo11n-v5` (`no-align`) | `0.5071` *(R=0.014)* | `0.0000` | `0.0000` | `0.0000` | `0.1064` | `61.82 px` *(diverged)* | `0.9823` |
| **`yolo11n-v5` (`+ L_align = 5.0`)** | `0.2967` *(R=0.357)* | `0.2697` (`90.9%`) | **`0.2677` (`3.75×`, `90.2%` ret.)** | **`0.1756` (`3.26×`)** | `0.1059` | **`16.04 px` (`-74.1%`)** | **`0.9768`** |

*Single seed at `320px` and `15` epochs. The `Shift-Only` and `Corrupt+Shift` advantage over `Concat` was not reproduced at `512px` in four 3-seed runs; see Section 7C.*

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

*\*`Glare-Only` and `Shift-Only` decoupled evaluation modes were evaluated on seeds `43` and `44` (`n=2`).*

### B. `yolo26n-v5` Longer-Horizon `o2m -> o2o` Head-Gap Trajectory (`M3FD_RGBT`, `seed=42`, `Tesla T4`)

| Epochs | Res | `o2m` Aux `mAP@50` | `o2o` E2E `mAP@50` | Head Gap (`o2m − o2o`) | `o2o` `50:95` | Recall | `Glare-Only` | `Corrupt+Shift` | `Drop-RGB` | Eval AUROC |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `20` *(C3)* | `320` | `0.2938` | `0.2066` | **`+0.0872`** | `0.0919` | `0.4918` | — | `0.1161` | `0.1808` | `0.9503` |
| `30` *(C4)* | `512` | `0.4735` | `0.4102` | **`+0.0633`** | `0.2369` | `0.5818` | — | `0.2209` | `0.3745` | **`0.9968`** |
| **`60` *(C5)*** | `512` | **`0.4967`** | **`0.4709`** | **`+0.0258` (`-59.2%`)** | **`0.2798`** | **`0.6605`** | **`0.4532`** | **`0.3027`** | **`0.4201`** | **`0.9854`** |

### C. `NIICU_RGBT` Cosine `L_align` (`140/40`, `512×512`, `20ep`, `--shift-range 8`, `Tesla T4`)

| Setting | Seeds | Clean `mAP@50` | `Glare-Only` | `Shift-Only` | `Corrupt+Shift` | `Drop-RGB` | Eval AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo11n-concat` *(C5)* | `3` (`42–44`) | `0.8946 ± 0.0086` | `0.7489 ± 0.0110` | `0.6987 ± 0.0284` | `0.4773 ± 0.0206` | `0.3876 ± 0.1384` | `0.5000 ± 0.0000` |
| `yolo11n-v5` (`cosine w=2.0`, *C5*) | `3` (`42–44`) | `0.8709 ± 0.0376` | `0.7599 ± 0.0422` | `0.5310 ± 0.3140` | `0.3312 ± 0.1811` | `0.2293 ± 0.3972` | `0.9916 ± 0.0107` |
| `yolo11n-concat` *(C6, run A)* | `3` (`42–44`) | `0.9282 ± 0.0200` | `0.7812 ± 0.0605` | `0.6597 ± 0.0989` | `0.4243 ± 0.0622` | `0.4991 ± 0.0292` | `0.5000 ± 0.0000` |
| `yolo11n-v5` (`cosine w=5.0`, *C6, run A*) | `3` (`42–44`) | `0.8622 ± 0.0589` | `0.7761 ± 0.0891` | `0.6828 ± 0.1136` | `0.4302 ± 0.1043` | `0.2589 ± 0.2700` | `0.9956 ± 0.0025` |
| `yolo11n-concat` *(C6, run B)* | `3` (`42–44`) | `0.9218 ± 0.0272` | `0.7748 ± 0.0460` | `0.7802 ± 0.0818` | `0.4867 ± 0.1017` | `0.4307 ± 0.0889` | `0.5000 ± 0.0000` |
| `yolo11n-v5` (`cosine w=5.0`, *C6, run B*) | `3` (`42–44`) | `0.8660 ± 0.0126` | `0.7733 ± 0.0403` | `0.6112 ± 0.1635` | `0.3525 ± 0.1041` | `0.4440 ± 0.0953` | `0.9868 ± 0.0040` |
| `yolo11n-concat` *(C6, run C)* | `3` (`42–44`) | `0.9139 ± 0.0233` | `0.7607 ± 0.0561` | `0.7102 ± 0.0835` | `0.4250 ± 0.0766` | `0.4143 ± 0.0689` | `0.5000 ± 0.0000` |
| `yolo11n-v5` (`cosine w=5.0`, *C6, run C*) | `3` (`42–44`) | `0.8657 ± 0.0726` | `0.7004 ± 0.1055` | `0.6468 ± 0.1311` | `0.4084 ± 0.0598` | `0.1690 ± 0.2928` | `0.9959 ± 0.0035` |
| `yolo11n-concat` *(C6, run D)* | `3` (`42–44`) | `0.9181 ± 0.0175` | `0.7780 ± 0.0532` | `0.6329 ± 0.1831` | `0.3973 ± 0.0897` | `0.5856 ± 0.0615` | `0.5000 ± 0.0000` |
| `yolo11n-v5` (`cosine w=5.0`, *C6, run D*) | `3` (`42–44`) | `0.8168 ± 0.0618` | `0.6994 ± 0.1146` | `0.5064 ± 0.0553` | `0.3419 ± 0.0434` | `0.0906 ± 0.1570` | `0.9783 ± 0.0183` |

**`yolo11n-v5` (`cosine w=5.0`) minus `yolo11n-concat`, in percentage points.** Runs A, B, C and D repeat the setting above with the same commit (`5f00e14`) and the same seeds, which gives `12` matched pairs. Runs A, B and C ran on Colab and run D on Kaggle, all on a `Tesla T4`.

| Condition | Run A `mAP@50` | Run B `mAP@50` | Run C `mAP@50` | Run D `mAP@50` | Mean of `12` pairs | V5 lower in | Mean `mAP@50:95` | V5 lower in |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Clean` | `−6.6` | `−5.6` | `−4.8` | `−10.1` | `−6.8` | `12/12` | `−9.0` | `12/12` |
| `Glare-Only` | `−0.5` | `−0.1` | `−6.0` | `−7.9` | `−3.6` | `6/12` | `−5.8` | `12/12` |
| `Shift-Only` | `+2.3` | `−16.9` | `−6.3` | `−12.6` | `−8.4` | `7/12` | `−4.5` | `8/12` |
| `Corrupt+Shift` | `+0.6` | `−13.4` | `−1.7` | `−5.5` | `−5.0` | `6/12` | `−3.1` | `8/12` |
| `Drop-RGB` | `−24.0` | `+1.3` | `−24.5` | `−49.5` | `−24.2` | `9/12` | `−9.8` | `10/12` |

- **`Clean` accuracy is lower than `Concat` in all `12` pairs.** The mean change is `−6.8 pp` `mAP@50` and `−9.0 pp` `mAP@50:95`.
- **No consistent gain under shift or glare.** `Shift-Only` and `Corrupt+Shift` change sign between runs, and `Glare-Only` changes sign between seeds.
- **The earlier single-seed `Drop-RGB` result did not replicate.** `seed=42` first gave `0.7760` (`2.05×` `Concat`) in Cycle 5; repeating that seed on commit `5f00e14` gave `0.0000` / `0.4906` / `0.0000` / `0.0000`. `yolo11n-v5` scored `0.0000` without RGB in `5` of `12` trainings, while `Concat` never scored below `0.3614`.
- **Corruption detection does replicate:** AUROC `0.9956 ± 0.0025` / `0.9868 ± 0.0040` / `0.9959 ± 0.0035` / `0.9783 ± 0.0183`, against `0.5000` for `Concat`.
- **Repeating one seed moves the scores a lot.** `yolo11n-concat` with `seed=42` gave `Clean` `0.9374` / `0.9468` / `0.9031` / `0.9081`, `Shift-Only` `0.6540` / `0.8579` / `0.7124` / `0.7700` and `Drop-RGB` `0.5324` / `0.5309` / `0.3877` / `0.6540`. GPU training here is not deterministic and the validation subset has only `40` images, so small differences between models should not be read as real effects.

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

---

## 8. Exact Reproduction Commands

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
