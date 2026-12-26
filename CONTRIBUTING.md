# Contributing & Reviewer Guide

Thank you for reviewing or contributing to **`rgbt-reliability`**.

## Core Engineering & Research Standards

1. **Truth from Code & Logs Only:** Every metric, parameter count, tensor shape, and equation in public docs must match the exact source code and measured run outputs. Do not report synthetic curves as experimental results.
2. **Portable Paths & Zero Secrets:** Use `Path(__file__).resolve()` relative to the repository root. Never commit hardcoded local paths, API keys, raw datasets (`data/`), or model checkpoints (`*.pt`, `*.onnx`).
3. **100% English Public Surface:** Keep all tracked code, docstrings, figures, and documentation in clear technical English.

## Running Verification Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full unit & integration test suite
pytest -p no:cacheprovider tests/ -v

# 3. Quick CLI smoke tests
python tools/train.py --help
python tools/export_onnx.py --help
python tools/visualize_gates.py --brightness 0.15 --output gate_viz.png
python benchmarks/benchmark_tracker.py --n-seq 5 --n-frames 40
```

## Layout Overview

- `rgbt_core/`: Core reusable modules (`gate_supervision.py`, `tracker.py`, `mcf_utils.py`).
- `tools/`: Training, ONNX export, multi-dataset GPU suite runner, and gate visualization CLIs.
- `benchmarks/`: Reproducible tracking benchmarks (synthetic crossing + real `Anti-UAV-RGBT`).
- `configs/`: Dataset YAML definitions (`data_m3fd.yaml`, `data_niicu.yaml`, `data_kust4k.yaml`, `data_vtmot.yaml`).
- `docs/`: Architecture, line-by-line mathematical formulation, full benchmark ledger, and 2026 literature critique.
- `tests/`: Automated unit & integration tests covering `V3`/`V4`/`V5` fusion, `YOLO26-RGBT`, `STAL`, `ProgLoss`, `MuSGD`, `L_align`, pretrained transfer, and `Tracker V1–V3`.

## License

Contributions are submitted under the repository's **GNU Affero General Public License v3.0 (AGPL-3.0)**. See [LICENSE](LICENSE).
