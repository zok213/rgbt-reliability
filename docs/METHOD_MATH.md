# Mathematical Formulation & Complexity Analysis

All equations below match [`GatedSpatialFusion_V3`](../YOLOv11-RGBT/ultralytics/nn/modules/block.py#L1663) and [`GatedDetectionLoss`](../gate_supervision.py) line-for-line.

## 1. Dual-Stream Input & Modality Token Dropout

Given multi-spectral input $\mathbf{X} \in \mathbb{R}^{B \times C_{\mathrm{in}} \times H_0 \times W_0}$ ($C_{\mathrm{in}} \in \{4, 6\}$), channel slicers isolate $\mathbf{I}_{\mathrm{rgb}} = \mathbf{X}_{:,0:3} \in \mathbb{R}^{B \times 3 \times H_0 \times W_0}$ and $\mathbf{I}_{\mathrm{ir}} = \mathbf{X}_{:,3:4} \in \mathbb{R}^{B \times 1 \times H_0 \times W_0}$. At pyramid scale $l \in \{P_3, P_4, P_5\}$ with spatial size $(H, W)$ and per-stream width $C = c_1 / 2$, the RGB and IR encoders produce $\mathbf{F}_r, \mathbf{F}_t \in \mathbb{R}^{B \times C \times H \times W}$.

During training (`self.training == True`), stochastic modality dropout with rate $p_m = 0.3$ samples independent batch-level indicators $d_r, d_t \sim \mathrm{Bernoulli}(p_m)$. If $d_r = d_t = 1$, one modality is restored uniformly at random so both streams are never dropped simultaneously. Dropped streams are replaced with broadcast **learnable modality tokens** $\mathbf{E}_r, \mathbf{E}_t \in \mathbb{R}^{1 \times C \times 1 \times 1}$ initialized from $\mathcal{N}(0, 0.3^2)$:

```math
\tilde{\mathbf{F}}_r = (1 - \tilde{d}_r)\mathbf{F}_r + \tilde{d}_r\,\mathrm{expand}(\mathbf{E}_r), \qquad
\tilde{\mathbf{F}}_t = (1 - \tilde{d}_t)\mathbf{F}_t + \tilde{d}_t\,\mathrm{expand}(\mathbf{E}_t).
```

## 2. Single-Pass Dropout Deviation Proxy

Rather than multi-sample MC-Dropout (`n_samples = 20`, removed to avoid $120$ extra forward passes per batch and leaf-view autograd conflicts), `estimate_uncertainty` computes a single `Dropout2d(p=0.2)` perturbation deviation per stream:

```math
u_m = \frac{1}{C H W} \sum_{c=1}^{C}\sum_{h=1}^{H}\sum_{w=1}^{W} \left| \tilde{\mathbf{F}}_{m,:,c,h,w} - \mathrm{Dropout2d}_{0.2}(\tilde{\mathbf{F}}_m)_{:,c,h,w} \right| \in \mathbb{R}^{B}_{\ge 0}, \qquad m \in \{r, t\}.
```

Each scalar uncertainty maps to a bounded confidence multiplier:

```math
c_m = \frac{1}{1 + u_m + \epsilon} \in (0, 1], \qquad \epsilon = 10^{-6}.
```

> **Eval-time note:** In `model.eval()`, `nn.Dropout2d` is an identity map, so $u_m = 0$ and $c_m = (1 + \epsilon)^{-1} \approx 1$. Thus $c_m$ acts as a training-time perturbation penalty rather than a test-time epistemic variance estimator.

## 3. Illumination Estimation & Gated Spatial Fusion

When `with_illum=True` and $\mathbf{I}_{\mathrm{rgb}}$ is provided, a global $1 \times 1$ estimator produces a scene brightness scalar $\ell \in (0, 1)^B$:

```math
\ell = \sigma\!\left(\mathbf{w}_\ell^\top \,\mathrm{GAP}(\mathbf{I}_{\mathrm{rgb}}) + b_\ell\right),
```

initialized with $b_\ell = -2.0$ ($\sigma(-2.0) \approx 0.119$) and $\mathbf{w}_\ell \sim \mathcal{N}(0, 0.01^2)$ to establish an IR-biased prior under darkness before training.

Concatenated features $\mathbf{Z} = [\tilde{\mathbf{F}}_r \,\|\, \tilde{\mathbf{F}}_t] \in \mathbb{R}^{B \times 2C \times H \times W}$ pass through a zero-initialized two-layer $1 \times 1$ gating network (`Conv(2C -> C) -> Conv(C -> 2)`):

```math
\mathbf{A} = \mathrm{softmax}\!\left(\mathrm{GateConv}(\mathbf{Z}),\,\mathrm{dim}=1\right) \in [0, 1]^{B \times 2 \times H \times W}.
```

Modulating $\mathbf{A}$ by stream confidence and learnable illumination scaling parameter $\alpha_{\mathrm{scale}} \in \mathbb{R}$ (initialized at $0.5$):

```math
\tilde{g}_r = \mathbf{A}_{:,0:1} \odot c_r \odot \ell, \qquad
\tilde{g}_t = \mathbf{A}_{:,1:2} \odot c_t \odot \left(1 - \ell \cdot \alpha_{\mathrm{scale}}\right),
```

```math
g_r = \frac{\tilde{g}_r}{\tilde{g}_r + \tilde{g}_t + \epsilon}, \qquad
g_t = \frac{\tilde{g}_t}{\tilde{g}_r + \tilde{g}_t + \epsilon}, \qquad
\mathbf{F}_{\mathrm{fused}} = \mathcal{P}\!\left(g_r \odot \tilde{\mathbf{F}}_r + g_t \odot \tilde{\mathbf{F}}_t\right),
```

where $\mathcal{P}$ is `Conv(C -> c_2, k=1)` when $C \neq c_2$ (`P3`: $768 \to 384$) and `Identity` when $C = c_2$ (`P4, P5`: $768 \to 768$).

## 4. Auxiliary Illumination-Aware Gate Supervision Loss

`GatedDetectionLoss` augments the Ultralytics detection loss $\mathcal{L}_{\mathrm{det}} = \lambda_{\mathrm{box}}\mathcal{L}_{\mathrm{CIoU}} + \lambda_{\mathrm{cls}}\mathcal{L}_{\mathrm{BCE}} + \lambda_{\mathrm{dfl}}\mathcal{L}_{\mathrm{DFL}}$ with a spatial-mean MSE objective across the $L = 3$ fusion scales. Let $\bar{I}_b = \frac{1}{3 H_0 W_0}\sum_{c,h,w} (\mathbf{I}_{\mathrm{rgb}})_{b,c,h,w}$ be the batch RGB mean intensity:

```math
\hat{\tau}_r = \mathrm{clip}(\bar{I}, 0.05, 0.90), \qquad
\hat{\tau}_t = \mathrm{clip}(1.0 - 0.5\bar{I}, 0.50, 1.00), \qquad
\tau_m = \frac{\hat{\tau}_m}{\hat{\tau}_r + \hat{\tau}_t + \epsilon}.
```

Let $\bar{g}_{l,m} = \frac{1}{H_l W_l}\sum_{h,w} (g_{l,m})_{:,:,h,w} \in \mathbb{R}^{B \times 1}$ denote the spatial mean gate weight at scale $l$:

```math
\mathcal{L}_{\mathrm{gate}} = \sum_{l=1}^{L} \left( \left\| \bar{g}_{l,r} - \tau_r \right\|_2^2 + \left\| \bar{g}_{l,t} - \tau_t \right\|_2^2 \right), \qquad
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{det}} + \lambda_{\mathrm{gate}}\,\mathcal{L}_{\mathrm{gate}}, \quad \lambda_{\mathrm{gate}} = 0.05.
```

## 5. Computational Complexity per Fusion Layer

For a feature map of spatial size $H \times W$, per-stream channel width $C$, and output width $c_2$:
- `GateConv` (`1x1` convolutions `2C -> C -> 2`): $\mathcal{O}\!\left(HW(2C^2 + 2C)\right)$ MACs.
- Uncertainty & Illumination estimation: $\mathcal{O}(HW C + H_0 W_0)$ elementwise/pooling operations.
- Optional projection $\mathcal{P}$ (`1x1` conv when $C \neq c_2$): $\mathcal{O}(HW C c_2)$ MACs.
- **Spatial Overhead:** Linear $\mathcal{O}(HW C^2)$ in pixel count $HW$ — avoiding the quadratic $\mathcal{O}((HW)^2 C)$ memory and compute bottleneck of spatial cross-attention at `P3` ($80 \times 80 = 6{,}400$ tokens).


---

## `GatedSpatialFusion_V4`, `STAL`, `ProgLoss`, `MuSGD`, and Tracker Equations

### 1. Bounded Residual Flow & Correspondence Reliability
```math
\Delta \mathbf{f} = \frac{2 \, s_{\max}}{\max(W, H)} \tanh\!\big(\mathrm{FlowConv}([F_{\mathrm{RGB}}, F_{\mathrm{IR}}])\big), \qquad F_{\mathrm{IR}}^{\mathrm{al}} = \mathrm{grid\_sample}(F_{\mathrm{IR}}, \mathbf{g} + \Delta\mathbf{f})
```

```math
R = \sigma\!\Big(\mathrm{RelConv}\big([\cos(F_{\mathrm{RGB}}, F_{\mathrm{IR}}^{\mathrm{al}}),\; \|F_{\mathrm{RGB}} - F_{\mathrm{IR}}^{\mathrm{al}}\|_{1}]\big)\Big), \qquad F_{\mathrm{IR}}^{\mathrm{eff}} = R \odot F_{\mathrm{IR}}^{\mathrm{al}} + (1 - R) \odot F_{\mathrm{IR}}
```

### 2. Inference-Active Spatial Aleatoric Uncertainty
```math
v_m = \mathrm{softplus}\!\big(\mathrm{clamp}(\log \hat{\sigma}_m^2, -4, 4)\big), \qquad c_m = \exp\!\big(-|\alpha_m| \, v_m\big), \quad m \in \{\mathrm{RGB}, \mathrm{IR}\}
```

### 3. Spatial Luminance & Local Contrast Prior
```math
\sigma_L = \sqrt{\mathrm{clamp}\big(\mathrm{Pool}(L^2) - \mathrm{Pool}(L)^2,\, 10^{-6}\big)}, \qquad I(x, y) = \sigma\!\big(w_1 \bar{L}(x, y) + w_2 \sigma_L(x, y) + b\big)
```

### 4. Progressive End-to-End Loss & Auxiliary Regularization
```math
\mathcal{L}_{\mathrm{Prog}}(p) = (1.0 - 0.6 p)\,\mathcal{L}_{\mathrm{o2m}} + (0.5 + 1.0 p)\,\mathcal{L}_{\mathrm{o2o}}, \qquad p = \mathrm{clamp}\!\left(\frac{\mathrm{epoch}}{\mathrm{max\_epochs}}, 0, 1\right)
```

```math
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{Prog}} + \lambda_g \sum_{\ell} \big(\mathrm{MSE}(\hat{w}_{\mathrm{RGB}}^{(\ell)}, t_{\mathrm{RGB}}) + \mathrm{MSE}(\hat{w}_{\mathrm{IR}}^{(\ell)}, t_{\mathrm{IR}})\big) + \lambda_u \sum_{\ell} (\bar{v}^{(\ell)} - 0.3)^2 + \lambda_f \sum_{\ell} \mathrm{TV}(\Delta\mathbf{f}^{(\ell)})
```

### 5. Uncertainty-Aware Kalman & Appearance EMA Update
```math
R_k = R_{\mathrm{base}} \cdot (1 + \kappa_R \, u_k), \qquad \alpha_k = \alpha_0 \exp(-\beta \, u_k)
```


### 6. `GatedSpatialFusion_V5` (`Reliability-Gated Concat + SE`) & Tracker `V2`
```math
\tilde{F}_{\mathrm{RGB}} = (2 \hat{w}_{\mathrm{RGB}} \odot c_{\mathrm{RGB}}) \odot F_{\mathrm{RGB}}, \qquad \tilde{F}_{\mathrm{IR}} = (2 \hat{w}_{\mathrm{IR}} \odot c_{\mathrm{IR}}) \odot F_{\mathrm{IR}}^{\mathrm{eff}}
```

```math
Y = \mathrm{Conv}_{1\times 1}\!\big([\tilde{F}_{\mathrm{RGB}},\, \tilde{F}_{\mathrm{IR}}]\big), \qquad F_{\mathrm{fused}} = Y \odot \sigma\!\big(W_2\,\mathrm{SiLU}(W_1\,\mathrm{GAP}(Y))\big)
```

```math
C_{\mathrm{match}}(t, d) = \big(1 - \omega(u_d)\big)\,C_{\mathrm{IoU}}(t, d) + \omega(u_d)\,C_{\mathrm{cos}}(t, d), \qquad \omega(u_d) = \omega_0 \exp(-\beta_m u_d)
```

### 7. Modality-Decoupled Bayesian Precision Tracking (`Tracker V3`) & Self-Supervised Shift Registration (`L_align`)
When per-modality embeddings and uncertainties $(e_{\mathrm{RGB}}, u_{\mathrm{RGB}})$ and $(e_{\mathrm{IR}}, u_{\mathrm{IR}})$ are available, `Tracker V3` decouples reliability weights $r_m = \exp(-\beta_m \max(0, u_m))$ so RGB-only glare suppresses *only* the corrupted RGB stream while preserving clean IR identity and tight parallel-sensor Kalman measurement precision:

```math
d_{\mathrm{app}} = \frac{r_{\mathrm{RGB}}\,d_{\mathrm{cos}}(t_{\mathrm{RGB}}, e_{\mathrm{RGB}}) + r_{\mathrm{IR}}\,d_{\mathrm{cos}}(t_{\mathrm{IR}}, e_{\mathrm{IR}})}{r_{\mathrm{RGB}} + r_{\mathrm{IR}} + \varepsilon}, \qquad u_{\mathrm{joint}} = \frac{u_{\mathrm{RGB}}\,u_{\mathrm{IR}}}{u_{\mathrm{RGB}} + u_{\mathrm{IR}} + \varepsilon}
```

For cross-modal feature alignment inside `GatedSpatialFusion_V4/V5`, rolling an IR tensor by pixel shift $(\Delta y, \Delta x)$ moves its features to $(y + \Delta y,\, x + \Delta x)$. To sample the original location via normalized `grid_sample` coordinates in $[-1, 1]$, the exact ground-truth normalized offset is $(t_x, t_y) = (2\Delta x / W,\, 2\Delta y / H)$ (anchored at $(0, 0)$ on unshifted batches):

```math
\mathcal{L}_{\mathrm{align}} = \lambda_{\mathrm{align}} \cdot \frac{1}{L}\sum_{\ell=1}^{L}\Big(\mathrm{SmoothL1}(\Delta f_x^{(\ell)}, t_x) + \mathrm{SmoothL1}(\Delta f_y^{(\ell)}, t_y) + 0.05\,\mathbb{I}_{|\Delta x|+|\Delta y|>0}\,\mathrm{BCE}(r_{\mathrm{rel}}^{(\ell)}, 1)\Big)
```
