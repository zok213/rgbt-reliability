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

## 7. Exact Reproduction Commands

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
