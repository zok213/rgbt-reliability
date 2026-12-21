# rgbt-track — Multi-Modal RGBT Target Tracking (VT-MOT)

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-red.svg)](https://pytorch.org/)
[![Ultralytics YOLOv11](https://img.shields.io/badge/YOLO-v11-yellow.svg)](https://github.com/ultralytics/ultralytics)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

## Overview
Multi-object tracking for **RGB + Thermal (RGBT)** imagery built on Ultralytics YOLOv11 using **Gated Spatial Fusion V3**. By weighting spectral features dynamically with MC-Dropout uncertainty estimation and learnable illumination scaling, the pipeline preserves target identity under low-light, smoke, and occluded conditions.

## Architecture: Gated Spatial Fusion V3
```mermaid
graph TD
    subgraph Input
        RGB[RGB Frame]
        T[Thermal Frame]
    end
    subgraph Feature Extraction
        R_Feat[RGB CNN Backbone]
        T_Feat[Thermal CNN Backbone]
    end
    subgraph Gated Spatial Fusion V3
        CrossAtt[Dual-Branch Cross Attention]
        Uncertainty[MC-Dropout Uncertainty Est.]
        Illum[Learnable Illumination Scaling]
    end
    RGB --> R_Feat --> CrossAtt
    T --> T_Feat --> CrossAtt
    R_Feat --> Uncertainty
    T_Feat --> Uncertainty
    CrossAtt --> Illum
    Uncertainty --> Illum
```

## Quick Start
```bash
git clone https://github.com/zok213/rgbt-track.git
cd rgbt-track
pip install -r requirements.txt
```

## License
Licensed under the MIT License.