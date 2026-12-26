"""
Reproducible Multi-Seed GPU Benchmark Suite for rgbt-reliability.

Supports single-seed and multi-seed (`--seeds 42 43 44`) controlled pretrained
dual-stream ablations across two public 4-channel RGB-T datasets:
1. Frencis/M3FD_RGBT (street/road, 6 classes):
   yolo11n-concat vs yolo11n-v5 vs yolo26n-v5 (+ clean_o2m & ONNX opset=17)
2. Frencis/NIICU_RGBT (aerial UAV drone, 1 class):
   yolo11n-concat vs yolo11n-v5 (with cosine-decayed L_align schedule)

Zero secrets required. Saves incremental JSON checkpoints after every seed.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
YOLO11N_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"


def ensure_yolo11n_weights(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size < 1_000_000:
        print(f"Downloading pretrained weights -> {path}")
        urllib.request.urlretrieve(YOLO11N_URL, path)
    print(f"Weights ready: {path} ({path.stat().st_size / 1e6:.2f} MB)")
    return path


def prepare_m3fd(out_dir: Path, n_train: int, n_val: int) -> Path:
    if (out_dir / "train/images").exists() and len(list((out_dir / "train/images").glob("*.tiff"))) >= n_train:
        print(f"M3FD subset cached at {out_dir}")
        return out_dir
    api = HfApi()
    all_files = api.list_repo_files("Frencis/M3FD_RGBT", repo_type="dataset")
    all_set = set(all_files)
    tr_all = sorted(f for f in all_files if f.startswith("train/images/") and f.endswith(".tiff"))
    va_all = sorted(f for f in all_files if f.startswith("val/images/") and f.endswith(".tiff"))
    sel_tr = [tr_all[i] for i in np.linspace(0, len(tr_all) - 1, min(n_train, len(tr_all)), dtype=int)]
    sel_va = [va_all[i] for i in np.linspace(0, len(va_all) - 1, min(n_val, len(va_all)), dtype=int)]
    items = []
    for split, arr in [("train", sel_tr), ("val", sel_va)]:
        (out_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / split / "labels").mkdir(parents=True, exist_ok=True)
        for f in arr:
            items.append((f, f"{split}/images"))
            lf = f.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            if lf in all_set:
                items.append((lf, f"{split}/labels"))

    def _dl(pair: tuple[str, str]) -> None:
        rf, dst_sub = pair
        dst = out_dir / dst_sub / Path(rf).name
        if not dst.exists():
            shutil.copy2(hf_hub_download("Frencis/M3FD_RGBT", rf, repo_type="dataset"), dst)

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_dl, items))
    print(f"Prepared M3FD: {len(sel_tr)} train / {len(sel_va)} val")
    return out_dir


def prepare_niicu(out_dir: Path, n_train: int, n_val: int, resize_px: int = 512) -> Path:
    if (out_dir / "train/images").exists() and len(list((out_dir / "train/images").glob("*.png"))) >= n_train:
        print(f"NIICU subset cached at {out_dir}")
        return out_dir
    api = HfApi()
    all_files = api.list_repo_files("Frencis/NIICU_RGBT", repo_type="dataset")
    tr_all = sorted(f for f in all_files if f.startswith("train/images/") and f.endswith(".tiff"))
    va_all = sorted(f for f in all_files if f.startswith("val/images/") and f.endswith(".tiff"))
    sel_tr = [tr_all[i] for i in np.linspace(0, len(tr_all) - 1, min(n_train, len(tr_all)), dtype=int)]
    sel_va = [va_all[i] for i in np.linspace(0, len(va_all) - 1, min(n_val, len(va_all)), dtype=int)]
    for split, arr in [("train", sel_tr), ("val", sel_va)]:
        idir, ldir = out_dir / split / "images", out_dir / split / "labels"
        idir.mkdir(parents=True, exist_ok=True)
        ldir.mkdir(parents=True, exist_ok=True)

        def _dl_one(img_fn: str) -> None:
            stem = Path(img_fn).stem
            dst_i, dst_l = idir / f"{stem}.png", ldir / f"{stem}.txt"
            lbl_fn = img_fn.replace("/images/", "/labels/").replace(".tiff", ".txt")
            if not dst_l.exists():
                shutil.copy2(hf_hub_download("Frencis/NIICU_RGBT", lbl_fn, repo_type="dataset"), dst_l)
            if not dst_i.exists():
                ip = hf_hub_download("Frencis/NIICU_RGBT", img_fn, repo_type="dataset")
                im = cv2.imread(ip, cv2.IMREAD_UNCHANGED)
                im = cv2.resize(im, (resize_px, resize_px), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(dst_i), im)

        with ThreadPoolExecutor(max_workers=6) as ex:
            list(ex.map(_dl_one, arr))
    print(f"Prepared NIICU: {len(sel_tr)} train / {len(sel_va)} val ({resize_px}px PNG)")
    return out_dir


def _extract_nested(d: dict, path: tuple[str, ...]):
    cur = d
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def aggregate_multiseed(seed_runs: list[dict]) -> dict:
    """Compute mean and sample std (ddof=1 when n>=2) across multiple seed metric dicts."""
    keys = [
        ("clean.mAP50", ("clean", "mAP50")),
        ("clean.mAP50_95", ("clean", "mAP50_95")),
        ("clean.recall", ("clean", "recall")),
        ("clean_o2m.mAP50", ("clean_o2m", "mAP50")),
        ("glare_only.mAP50", ("glare_only", "mAP50")),
        ("shift_only.mAP50", ("shift_only", "mAP50")),
        ("shift_only.shift_flow_mae_px", ("shift_only", "shift_flow_mae_px")),
        ("corrupt_shift.mAP50", ("corrupt_shift", "mAP50")),
        ("corrupt_shift.corruption_auroc", ("corrupt_shift", "corruption_auroc")),
        ("drop_rgb.mAP50", ("drop_rgb", "mAP50")),
    ]
    stats: dict[str, dict] = {}
    for label, path in keys:
        vals = [float(v) for r in seed_runs if (v := _extract_nested(r, path)) is not None]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        std = float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0
        stats[label] = {
            "mean": round(float(np.mean(arr)), 4),
            "std": round(std, 4),
            "values": [round(float(x), 4) for x in vals],
        }
    return {
        "n_seeds": len(seed_runs),
        "seeds": [r.get("seed") for r in seed_runs],
        "stats": stats,
    }


def run_variant(
    variant: str,
    data_dir: Path,
    nc: int,
    imgsz: int,
    epochs: int,
    batch: int,
    seed: int,
    weights: Path,
    out_dir: Path,
    shift_range: int = 4,
    align_loss_weight: float = 0.0,
    align_schedule: str = "cosine",
    align_min_ratio: float = 0.05,
    align_hold_frac: float = 0.20,
) -> dict:
    print(
        f"\n========== [{data_dir.name}] {variant} seed={seed} ({epochs}ep @ {imgsz}px, "
        f"shift={shift_range}, L_align={align_loss_weight}/{align_schedule}) ==========",
        flush=True,
    )
    cmd = [
        sys.executable,
        "-u",
        str(ROOT / "tools" / "train.py"),
        "--variant",
        variant,
        "--train-images",
        str(data_dir / "train/images"),
        "--train-labels",
        str(data_dir / "train/labels"),
        "--val-images",
        str(data_dir / "val/images"),
        "--val-labels",
        str(data_dir / "val/labels"),
        "--nc",
        str(nc),
        "--imgsz",
        str(imgsz),
        "--epochs",
        str(epochs),
        "--batch",
        str(batch),
        "--lr",
        "0.001",
        "--seed",
        str(seed),
        "--optimizer",
        "adamw",
        "--pretrained",
        str(weights),
        "--dropout-warmup",
        "--target-dropout",
        "0.15",
        "--shift-range",
        str(shift_range),
        "--align-loss-weight",
        str(align_loss_weight),
        "--align-schedule",
        str(align_schedule),
        "--align-min-ratio",
        str(align_min_ratio),
        "--align-hold-frac",
        str(align_hold_frac),
        "--out-dir",
        str(out_dir),
    ]
    subprocess.run(cmd, check=True)
    return json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))


def print_multiseed_summary(title: str, aggregated: dict[str, dict]) -> None:
    print(f"\n=== MULTI-SEED SUMMARY: {title} ===")
    for v, agg in aggregated.items():
        st = agg["stats"]
        def _fmt(k: str) -> str:
            if k not in st:
                return "-"
            return f"{st[k]['mean']:.4f}±{st[k]['std']:.4f}"
        print(
            f"{v:15s} (n={agg['n_seeds']}) | clean={_fmt('clean.mAP50')} "
            f"| shift={_fmt('shift_only.mAP50')} | corrupt={_fmt('corrupt_shift.mAP50')} "
            f"| dropRGB={_fmt('drop_rgb.mAP50')} | AUROC={_fmt('corrupt_shift.corruption_auroc')}"
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Run single- or multi-seed GPU benchmark suite on M3FD and NIICU.")
    p.add_argument("--out-dir", type=Path, default=Path("runs/gpu_suite"))
    p.add_argument("--work-dir", type=Path, default=Path("/tmp/rgbt_reliability_data"))
    p.add_argument("--m3fd-train", type=int, default=400)
    p.add_argument("--m3fd-val", type=int, default=120)
    p.add_argument("--m3fd-epochs", type=int, default=30)
    p.add_argument("--m3fd-variants", nargs="+", default=["yolo11n-concat", "yolo11n-v5", "yolo26n-v5"])
    p.add_argument("--niicu-train", type=int, default=140)
    p.add_argument("--niicu-val", type=int, default=40)
    p.add_argument("--niicu-epochs", type=int, default=20)
    p.add_argument("--niicu-variants", nargs="+", default=["yolo11n-concat", "yolo11n-v5"])
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--shift-range", type=int, default=4)
    p.add_argument("--niicu-shift-range", type=int, default=8)
    p.add_argument("--align-loss-weight", type=float, default=0.0)
    p.add_argument("--niicu-align-loss-weight", type=float, default=2.0)
    p.add_argument("--align-schedule", default="cosine", choices=["constant", "cosine"])
    p.add_argument("--align-min-ratio", type=float, default=0.05)
    p.add_argument("--align-hold-frac", type=float, default=0.20)
    p.add_argument("--skip-m3fd", action="store_true", default=False)
    p.add_argument("--skip-niicu", action="store_true", default=False)
    p.add_argument("--quantize-onnx", action="store_true", default=False)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    weights = ensure_yolo11n_weights(args.work_dir / "yolo11n.pt")
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()

    if not args.skip_m3fd:
        m3fd_dir = prepare_m3fd(args.work_dir / "m3fd_sub", args.m3fd_train, args.m3fd_val)
        m3fd_res: dict = {
            "repo_commit": commit,
            "dataset": "Frencis/M3FD_RGBT",
            "n_train": args.m3fd_train,
            "n_val": args.m3fd_val,
            "imgsz": args.imgsz,
            "epochs": args.m3fd_epochs,
            "batch": args.batch,
            "seeds": args.seeds,
            "pretrained": "yolo11n.pt",
            "dropout_warmup": True,
            "target_dropout": 0.15,
            "shift_range": args.shift_range,
            "align_loss_weight": args.align_loss_weight,
            "align_schedule": args.align_schedule,
            "runs_by_variant": {v: [] for v in args.m3fd_variants},
            "aggregated": {},
        }
        out_json = args.out_dir / "m3fd_gpu_results.json"
        for seed in args.seeds:
            for v in args.m3fd_variants:
                w_align = args.align_loss_weight if "v5" in v else 0.0
                r_dir = args.out_dir / f"m3fd_{v}_s{seed}"
                metrics = run_variant(
                    v, m3fd_dir, 6, args.imgsz, args.m3fd_epochs, args.batch, seed, weights, r_dir,
                    shift_range=args.shift_range,
                    align_loss_weight=w_align,
                    align_schedule=args.align_schedule,
                    align_min_ratio=args.align_min_ratio,
                    align_hold_frac=args.align_hold_frac,
                )
                m3fd_res["runs_by_variant"][v].append(metrics)
                m3fd_res["aggregated"][v] = aggregate_multiseed(m3fd_res["runs_by_variant"][v])
                out_json.write_text(json.dumps(m3fd_res, indent=2), encoding="utf-8")

        if "yolo26n-v5" in args.m3fd_variants and args.seeds:
            first_seed = args.seeds[0]
            onnx_out = args.out_dir / f"yolo26n_rgbt_v5_m3fd_{args.imgsz}.onnx"
            onnx_rep = args.out_dir / f"onnx_v5_m3fd_{args.imgsz}_report.json"
            cmd = [
                sys.executable, "-u", str(ROOT / "tools" / "export_onnx.py"),
                "--scale", "n", "--fusion", "v5", "--ch", "4", "--nc", "6",
                "--imgsz", str(args.imgsz),
                "--weights", str(args.out_dir / f"m3fd_yolo26n-v5_s{first_seed}" / "best.pt"),
                "--output", str(onnx_out),
                "--json-out", str(onnx_rep),
            ]
            if args.quantize_onnx:
                cmd += [
                    "--quantize", "all",
                    "--val-images", str(m3fd_dir / "val/images"),
                    "--val-labels", str(m3fd_dir / "val/labels"),
                ]
            subprocess.run(cmd, check=True)
            m3fd_res["onnx_export"] = json.loads(onnx_rep.read_text(encoding="utf-8"))
            out_json.write_text(json.dumps(m3fd_res, indent=2), encoding="utf-8")
        print_multiseed_summary("M3FD_RGBT", m3fd_res["aggregated"])

    if not args.skip_niicu:
        niicu_dir = prepare_niicu(args.work_dir / "niicu_sub", args.niicu_train, args.niicu_val, resize_px=max(512, args.imgsz))
        niicu_res: dict = {
            "repo_commit": commit,
            "dataset": "Frencis/NIICU_RGBT",
            "n_train": args.niicu_train,
            "n_val": args.niicu_val,
            "imgsz": args.imgsz,
            "epochs": args.niicu_epochs,
            "batch": args.batch,
            "seeds": args.seeds,
            "pretrained": "yolo11n.pt",
            "dropout_warmup": True,
            "target_dropout": 0.15,
            "shift_range": args.niicu_shift_range,
            "align_loss_weight": args.niicu_align_loss_weight,
            "align_schedule": args.align_schedule,
            "runs_by_variant": {v: [] for v in args.niicu_variants},
            "aggregated": {},
        }
        out_json = args.out_dir / "niicu_gpu_results.json"
        for seed in args.seeds:
            for v in args.niicu_variants:
                w_align = args.niicu_align_loss_weight if "v5" in v else 0.0
                r_dir = args.out_dir / f"niicu_{v}_s{seed}"
                metrics = run_variant(
                    v, niicu_dir, 1, args.imgsz, args.niicu_epochs, args.batch, seed, weights, r_dir,
                    shift_range=args.niicu_shift_range,
                    align_loss_weight=w_align,
                    align_schedule=args.align_schedule,
                    align_min_ratio=args.align_min_ratio,
                    align_hold_frac=args.align_hold_frac,
                )
                niicu_res["runs_by_variant"][v].append(metrics)
                niicu_res["aggregated"][v] = aggregate_multiseed(niicu_res["runs_by_variant"][v])
                out_json.write_text(json.dumps(niicu_res, indent=2), encoding="utf-8")
        print_multiseed_summary("NIICU_RGBT", niicu_res["aggregated"])


if __name__ == "__main__":
    main()
