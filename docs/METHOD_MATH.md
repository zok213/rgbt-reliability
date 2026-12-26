# Mathematical Formulation & Complexity Analysis

Every equation below matches the exact implementation line-for-line:
- Fusion modules: [`YOLOv11-RGBT/ultralytics/nn/modules/block.py`](../YOLOv11-RGBT/ultralytics/nn/modules/block.py)
- Auxiliary losses: [`rgbt_core/gate_supervision.py`](../rgbt_core/gate_supervision.py)
- Coarse geometric registration: [`rgbt_core/registration.py`](../rgbt_core/registration.py)
- YOLO26-aligned components: [`YOLOv11-RGBT/ultralytics/utils/yolo26_components.py`](../YOLOv11-RGBT/ultralytics/utils/yolo26_components.py)
- Detection head: [`YOLOv11-RGBT/ultralytics/nn/modules/head.py`](../YOLOv11-RGBT/ultralytics/nn/modules/head.py)
- Tracker (`V1/V2/V3`): [`rgbt_core/tracker.py`](../rgbt_core/tracker.py)
- Trainer & cosine `L_align`: [`tools/train.py`](../tools/train.py)

---

## 1. Dual-Stream Input & Stochastic Modality Token Dropout

Given a multi-spectral tensor $\mathbf{X} \in \mathbb{R}^{B \times C_{\mathrm{in}} \times H_0 \times W_0}$ ($C_{\mathrm{in}} \in \{4, 6\}$), channel slicers extract $\mathbf{I}_{\mathrm{rgb}} = \mathbf{X}_{:,0:3} \in \mathbb{R}^{B \times 3 \times H_0 \times W_0}$ and thermal input $\mathbf{I}_{\mathrm{ir}} = \mathbf{X}_{:,3:4}$ (4-channel) or $\mathbf{X}_{:,3:6}$ (6-channel false-color). At pyramid scale $\ell \in \{P_3, P_4, P_5\}$ with spatial size $(H, W)$ and per-stream width $C = c_1 / 2$, the independent RGB and IR encoders yield $\mathbf{F}_r, \mathbf{F}_t \in \mathbb{R}^{B \times C \times H \times W}$.

During training (`self.training == True`), modality dropout rate $p_m$ (default `0.30` in `V3`, `0.25` in `V4/V5`, or warmed up `0.0 -> 0.15` via `--dropout-warmup`) samples batch-level indicators $d_r, d_t \sim \mathrm{Bernoulli}(p_m)$. If $d_r = d_t = 1$, one stream is restored uniformly at random so both streams are never dropped simultaneously. Dropped streams are replaced with broadcast **learnable modality tokens** $\mathbf{E}_r, \mathbf{E}_t \in \mathbb{R}^{1 \times C \times 1 \times 1}$ initialized from $\mathcal{N}(0, 0.3^2)$:

```math
\tilde{\mathbf{F}}_r = (1 - \tilde{d}_r)\mathbf{F}_r + \tilde{d}_r\,\mathrm{expand}(\mathbf{E}_r), \qquad
\tilde{\mathbf{F}}_t = (1 - \tilde{d}_t)\mathbf{F}_t + \tilde{d}_t\,\mathrm{expand}(\mathbf{E}_t).
```

---

## 2. `GatedSpatialFusion_V3` (Legacy Baseline)

`V3` computes a single-pass `Dropout2d(p=0.2)` deviation proxy per stream:

```math
u_m = \frac{1}{CHW}\sum_{c,h,w}\left|\tilde{\mathbf{F}}_{m,:,c,h,w} - \mathrm{Dropout2d}_{0.2}(\tilde{\mathbf{F}}_m)_{:,c,h,w}\right|, \qquad c_m = \frac{1}{1 + u_m + \epsilon}.
```

> **Verified defect at inference:** In `model.eval()`, `nn.Dropout2d` is the identity operator, so $u_m \equiv 0$ and $c_m \approx 1$. Likewise, global scalar brightness $\ell = \sigma(\mathbf{w}_\ell^\top \mathrm{GAP}(\mathbf{I}_{\mathrm{rgb}}) + b_\ell)$ cannot distinguish bright glare from dark regions inside the same frame.

---

## 3. `GatedSpatialFusion_V4` & `GatedSpatialFusion_V5`

### 3.1 Bounded Residual Flow & Shared-Space Correspondence Reliability

Zero-initialized residual flow predicts normalized `grid_sample` offsets bounded by $\pm s_{\max}$ image-equivalent pixels (default `max_shift_px = 8.0`):

```math
\Delta \mathbf{f}_x = \frac{2\,s_{\max}}{\max(W, 1)} \tanh\!\big(\mathrm{FlowConv}_x([\tilde{\mathbf{F}}_r, \tilde{\mathbf{F}}_t])\big), \qquad
\Delta \mathbf{f}_y = \frac{2\,s_{\max}}{\max(H, 1)} \tanh\!\big(\mathrm{FlowConv}_y([\tilde{\mathbf{F}}_r, \tilde{\mathbf{F}}_t])\big),
```

```math
\mathbf{F}_t^{\mathrm{al}} = \mathrm{grid\_sample}\!\left(\tilde{\mathbf{F}}_t,\, (\mathbf{g} + \Delta\mathbf{f}).\mathrm{to}(\mathrm{dtype}(\tilde{\mathbf{F}}_t));\ \mathrm{padding}=\text{border},\ \mathrm{align\_corners}=\mathrm{False}\right).
```

To score RGB–IR feature correspondence without assuming raw cross-modal channel identity, both streams are projected into a shared space via `Conv1x1 + GroupNorm(8)` before computing cosine similarity and mean $L_1$ difference:

```math
\mathbf{P}_r = \mathrm{GN}(\mathrm{Conv}_{1\times 1}(\tilde{\mathbf{F}}_r)), \qquad
\mathbf{P}_t = \mathrm{GN}(\mathrm{Conv}_{1\times 1}(\mathbf{F}_t^{\mathrm{al}})),
```

```math
\mathbf{R} = \sigma\!\Big(\mathrm{RelConv}\big([\cos(\mathbf{P}_r, \mathbf{P}_t),\; \|\mathbf{P}_r - \mathbf{P}_t\|_1]\big)\Big), \qquad
\mathbf{F}_t^{\mathrm{eff}} = \mathbf{R} \odot \mathbf{F}_t^{\mathrm{al}} + (1 - \mathbf{R}) \odot \tilde{\mathbf{F}}_t.
```

### 3.2 Deterministic Inference-Active Spatial Aleatoric Uncertainty

Independent `DWConv(3x3) + BN + SiLU + Conv(1x1)` heads (bias initialized to `-1.0`) emit clamped log-variances active in **both** `train()` and `eval()`:

```math
\hat{\ell}_m = \mathrm{clamp}(\log \hat{\sigma}_m^2, -4, 4), \qquad
v_m = \mathrm{softplus}(\hat{\ell}_m), \qquad
c_m = \exp\!\big(-|\alpha_m| \, v_m\big), \quad m \in \{r, t\}.
```

### 3.3 Spatial Luminance & Local Contrast Prior

From RGB luminance $L = 0.299R + 0.587G + 0.114B$, local spatial mean $\bar{L}$ and local standard deviation $\sigma_L$ are computed at feature resolution $(H, W)$:

```math
\sigma_L = \sqrt{\mathrm{clamp}\big(\mathrm{Pool}(L^2) - \mathrm{Pool}(L)^2,\, 10^{-6}\big)}, \qquad
\mathbf{I}(x, y) = \sigma\!\big(w_1 \bar{L}(x, y) + w_2 \sigma_L(x, y) + b\big).
```

### 3.4 Spatial Reliability Gating

```math
\mathbf{A} = \mathrm{softmax}\!\big(\mathrm{GateConv}([\tilde{\mathbf{F}}_r, \mathbf{F}_t^{\mathrm{eff}}]),\, \mathrm{dim}=1\big),
```

```math
\tilde{w}_r = \mathbf{A}_{:,0:1} \odot c_r \odot \mathbf{I}, \qquad
\tilde{w}_t = \mathbf{A}_{:,1:2} \odot c_t \odot (1 - s \cdot \mathbf{I}) \odot (0.5 + 0.5\,\mathbf{R}), \qquad
\hat{w}_m = \frac{\tilde{w}_m}{\tilde{w}_r + \tilde{w}_t + \epsilon},
```

with $s = \mathrm{clamp}(\alpha_{\mathrm{scale}}, 0, 1)$.

### 3.5 `V4` Additive Residual vs. `V5` Reliability-Gated Concat + SE

- **`GatedSpatialFusion_V4` (additive + zero-init complementary residual):**
  ```math
  \mathbf{F}_{\mathrm{fused}}^{(V4)} = \mathcal{P}\!\Big(\hat{w}_r \odot \tilde{\mathbf{F}}_r + \hat{w}_t \odot \mathbf{F}_t^{\mathrm{eff}} + \gamma\,(\mathbf{R} \odot c_r \odot c_t) \odot \mathrm{CompConv}([\tilde{\mathbf{F}}_r, \mathbf{F}_t^{\mathrm{eff}}])\Big).
  ```
- **`GatedSpatialFusion_V5` (unit-gain reliability-gated concatenation + Squeeze-Excitation):**
  Eliminates destructive $2C \to C$ channel addition; at neutral $\hat{w}_r = \hat{w}_t = 0.5$ initialization, $2\hat{w}_m = 1.0$ preserves unit gain:
  ```math
  \bar{\mathbf{F}}_r = (2\hat{w}_r \odot c_r) \odot \tilde{\mathbf{F}}_r, \qquad
  \bar{\mathbf{F}}_t = (2\hat{w}_t \odot c_t) \odot \mathbf{F}_t^{\mathrm{eff}},
  ```
  ```math
  \mathbf{Y} = \mathrm{Conv}_{1\times 1}([\bar{\mathbf{F}}_r, \bar{\mathbf{F}}_t]), \qquad
  \mathbf{F}_{\mathrm{fused}}^{(V5)} = \mathbf{Y} \odot \sigma\!\big(W_2\,\mathrm{SiLU}(W_1\,\mathrm{GAP}(\mathbf{Y}))\big).
  ```

---

## 4. YOLO26-Aligned Head, `STAL`, Constant-Sum `ProgLoss` & `MuSGD`

- **DFL-Free Positive Offset Decode (`reg_max = 1`):** Replaces 16-bin DFL softmax with `nn.Softplus()` in `Detect` (`head.py:66`) and `F.softplus(pred_dist)` in `v8DetectionLoss.bbox_decode`, preventing negative LTRB box inversions during cold-start training.
- **`STALAssigner`:** Expands interior anchor masks with a minimum spatial center-distance radius ($r_{\min} = 12\,\mathrm{px}$) for small targets ($\mathrm{area} < 32^2\,\mathrm{px}^2$).
- **`ProgE2EDetectLoss` (constant-sum schedule):** For normalized progress $p = \mathrm{clamp}(\mathrm{epoch} / \max(\mathrm{epochs}-1, 1), 0, 1)$, weights satisfy $w_{\mathrm{o2m}}(p) + w_{\mathrm{o2o}}(p) = 2.0$:

```math
w_{\mathrm{o2m}}(p) = 1.4 - 0.8 p \quad (1.4 \to 0.6), \qquad
w_{\mathrm{o2o}}(p) = 0.6 + 0.8 p \quad (0.6 \to 1.4), \qquad
\mathcal{L}_{\mathrm{Prog}}(p) = w_{\mathrm{o2m}}(p)\,\mathcal{L}_{\mathrm{o2m}} + w_{\mathrm{o2o}}(p)\,\mathcal{L}_{\mathrm{o2o}}.
```

- **`MuSGD`:** Applies norm-preserving Newton-Schulz orthogonalized momentum (combined with SGD via `muon_ratio = 0.5`) to 2D/4D weight tensors and standard momentum SGD to 1D/bias/norm tensors.

---

## 5. Auxiliary Supervision Losses (`GatedDetectionLoss` & `L_align`)

### 5.1 Illumination Gate, Calibrated Uncertainty & Flow TV Smoothness

With dropped-stream indicator $m_d \in \{0, 1\}$ (`active_drop_mask`) and active indicator $m_a = 1 - m_d$, `_calibrated_unc_loss` in `rgbt_core/gate_supervision.py` computes:

```math
\mathcal{L}_{\mathrm{drop}} = \frac{\sum m_d (\hat{\ell}_m - 2.0)^2}{\max(\sum m_d,\, 1)}, \qquad
\mathcal{L}_{\mathrm{active}} = \frac{\sum m_a \big(0.5(e^{-\hat{\ell}_m} r^2 + \hat{\ell}_m) + 0.1(\hat{\ell}_m + 1.0)^2\big)}{\max(\sum m_a,\, 1)},
```

where $r^2 = (\hat{w}_m - \mathrm{AvgPool}_{3\times 3}(\hat{w}_m))^2$ (detached local gate disagreement proxy). Total wrapper loss:

```math
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{det}} + \lambda_g \sum_{\ell}\big(\mathrm{MSE}(\hat{w}_r^{(\ell)}, t_r) + \mathrm{MSE}(\hat{w}_t^{(\ell)}, t_t)\big) + \lambda_u \sum_{\ell}(\mathcal{L}_{\mathrm{drop}}^{(\ell)} + \mathcal{L}_{\mathrm{active}}^{(\ell)}) + \lambda_f \sum_{\ell}\mathrm{TV}(\Delta\mathbf{f}^{(\ell)}).
```

*(Note: All `active_*` buffers are cleared in a `finally` block so EMA `deepcopy` never retains autograd graphs.)*

### 5.2 Self-Supervised Shift Registration Loss (`L_align`) & Cosine Decay Schedule

Rolling an IR tensor by integer pixel shift $(\Delta y, \Delta x)$ moves features to $(y + \Delta y,\, x + \Delta x)$. To sample back at the original coordinate under normalized `grid_sample` coordinates in $[-1, 1]$, the exact target normalized offset is $(t_x, t_y) = (2\Delta x / W,\, 2\Delta y / H)$ (anchored at $(0, 0)$ on unshifted batches):

```math
\mathcal{L}_{\mathrm{align}}(e) = \frac{\lambda_{\mathrm{align}}(e)}{L}\sum_{\ell=1}^{L}\Big(\mathrm{SmoothL1}(\Delta f_x^{(\ell)}, t_x) + \mathrm{SmoothL1}(\Delta f_y^{(\ell)}, t_y) + 0.05\,\mathbb{I}_{|\Delta x|+|\Delta y|>0}\,\mathrm{BCE}(R^{(\ell)}, 1)\Big).
```

To prevent constant high $\lambda_{\mathrm{align}}$ from over-regularizing `Clean` and `Drop-RGB` gradients after `flow_conv` converges, `compute_align_weight` (`tools/train.py`) implements a hold-and-cosine decay schedule with progress $p = e / \max(E - 1, 1)$, hold fraction $h$ (default `0.20`), and floor ratio $r_{\min}$ (default `0.05`):

```math
\lambda_{\mathrm{align}}(e) = \begin{cases}
\lambda_0, & p \le h, \\[4pt]
\lambda_0 \!\left(r_{\min} + (1 - r_{\min})\,\dfrac{1 + \cos\!\big(\pi\,\frac{p - h}{1 - h}\big)}{2}\right), & p > h.
\end{cases}
```

### 5.3 Upstream Coarse Cross-Modal Registration (`CoarseRGBTRegistrar`)

Because `GatedSpatialFusion_V5` compensates bounded feature-level translations ($\pm s_{\max}$), large FoV/scale/rotation/homography mismatches are aligned upstream in `rgbt_core/registration.py` via polarity-invariant Scharr gradient magnitude maps:

```math
\mathbf{E}(\mathbf{I}) = \mathrm{clip}\!\left(\frac{\sqrt{(\nabla_x \mathbf{G}_\sigma * \mathbf{I})^2 + (\nabla_y \mathbf{G}_\sigma * \mathbf{I})^2}}{P_{99}},\; 0,\; 1\right).
```

An optional Hann-windowed `cv2.phaseCorrelate` translation seed initializes multi-scale `cv2.findTransformECC` ($\mathrm{scales} \in \{0.25, 0.5, 1.0\}$) with motion model $\mathbf{W} \in \{\text{translation}, \text{euclidean}, \text{affine}, \text{homography}\}$. Under OpenCV's inverse-map convention ($\mathbf{W}$ maps template RGB $\to$ input IR), resampling IR into RGB coordinates uses `cv2.WARP_INVERSE_MAP`. Estimated warps are accepted **only** when:
1. Edge energy satisfies $\sigma(\mathbf{E}_{\mathrm{rgb}}) \ge \tau_e$ and $\sigma(\mathbf{E}_{\mathrm{ir}}) \ge \tau_e$ (`min_edge_std = 1e-3`).
2. Geometric plausibility holds: $|\det(\mathbf{W}_{2\times 2})| \in [0.45, 2.2]$ and max corner displacement $\le 0.35\,\max(H, W)$.
3. Masked zero-mean edge NCC strictly improves **and** clears the noise floor: $\mathrm{NCC}(\mathbf{E}_{\mathrm{rgb}}, \mathcal{W}^{-1}(\mathbf{E}_{\mathrm{ir}})) \ge \max(\mathrm{NCC}_{\mathrm{before}} + \delta_{\mathrm{ncc}},\; \tau_{\mathrm{ncc}})$ (`min_ncc_gain = 0.01`, `min_ncc_after = 0.08`); otherwise the module falls back cleanly to the identity matrix.

---

## 6. Uncertainty-Aware Online Tracking (`Tracker V1 / V2 / V3`)

- **`V1` (Scalar EMA protection):**
  $$R_k = R_{\mathrm{base}}(1 + \kappa_R u_k), \qquad \alpha_k = \alpha_0 \exp(-\beta u_k).$$
- **`V2` (+Uncertainty-attenuated matching cost):**
  $$C_{\mathrm{match}}(t, d) = (1 - \omega(u_d))\,C_{\mathrm{IoU}}(t, d) + \omega(u_d)\,C_{\mathrm{cos}}(t, d), \qquad \omega(u_d) = \omega_0 \exp(-\beta_m u_d).$$
- **`V3` (Modality-decoupled Bayesian precision):** Given independent $(e_r, u_r)$ and $(e_t, u_t)$, reliability weights $r_m = \exp(-\beta_m \max(0, u_m))$ isolate RGB-only glare from clean IR identity, and Kalman noise uses exact parallel-sensor harmonic uncertainty:

```math
d_{\mathrm{app}} = \frac{r_r\,d_{\mathrm{cos}}(t_r, e_r) + r_t\,d_{\mathrm{cos}}(t_t, e_t)}{r_r + r_t + \epsilon}, \qquad
\omega_{\mathrm{eff}} = \omega_0 \max(r_r, r_t), \qquad
u_{\mathrm{joint}} = \frac{u_r\,u_t}{u_r + u_t + \epsilon}.
```

---

## 7. Computational Complexity per Fusion Layer

For feature map size $(H, W)$, per-stream width $C = c_1 / 2$, and output width $c_2$:
- `GateConv` + `1x1` projections: $\mathcal{O}(HW C^2)$ MACs.
- Flow + reliability + uncertainty heads (`DWConv3x3 + 1x1`): $\mathcal{O}(HW C)$ MACs.
- **Total overhead is strictly linear in spatial tokens $HW$**, avoiding the quadratic $\mathcal{O}((HW)^2 C)$ bottleneck of dense cross-attention at `P3` ($80 \times 80 = 6{,}400$ tokens).
