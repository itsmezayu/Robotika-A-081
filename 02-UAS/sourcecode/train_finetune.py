"""Fine-tune YOLO26n on a custom YOLO-format dataset.

This script is provided so the pipeline is complete and reproducible, but it was
NOT run for the reported results: no annotated dataset of the robot's own scenes
was available. The report therefore presents pretrained-model evaluation only.
If you do train, record the settings printed below alongside the results.

Usage:
    python train.py --data path/to/data.yaml
    python train.py --data datasets/bnu/data.yaml --epochs 80 --imgsz 640 --batch 16 --device 0
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLO26n",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", help="JSON config file")
    parser.add_argument("--data", required=True, help="dataset yaml (YOLO format)")
    parser.add_argument("--model", default="yolo26n.pt", help="starting weights")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu", help='cpu, 0, or "auto"')
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=20, help="early-stop patience")
    parser.add_argument("--optimizer", default="auto", help="auto, SGD, AdamW, ...")
    parser.add_argument("--lr0", type=float, default=0.01, help="initial learning rate")
    parser.add_argument("--name", default="bnu_yolo26n", help="run name")
    parser.add_argument("--project", default="runs/train", help="output project directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="resume the last run")
    args = parser.parse_args(argv)

    data_path = Path(args.data)
    if not data_path.is_file():
        raise SystemExit(f"dataset yaml not found: {data_path}")
    if not Path(args.model).is_file():
        raise SystemExit(f"starting weights not found: {args.model}")

    from ultralytics import YOLO

    model = YOLO(args.model)

    run_config = {
        "model": args.model,
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "patience": args.patience,
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "seed": args.seed,
        "pretrained": True,
        "run_name": args.name,
    }

    print("=== training configuration ===")
    for key, value in run_config.items():
        print(f"  {key:12s} {value}")

    started = time.time()
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        optimizer=args.optimizer,
        lr0=args.lr0,
        seed=args.seed,
        pretrained=True,
        project=args.project,
        name=args.name,
        exist_ok=True,
        resume=args.resume,
        plots=True,
        val=True,
    )
    duration = time.time() - started

    run_dir = Path(getattr(results, "save_dir", Path(args.project) / args.name))
    run_dir.mkdir(parents=True, exist_ok=True)

    try:
        metrics = results.results_dict
    except Exception:
        metrics = {}

    summary = {
        "config": run_config,
        "duration_seconds": round(duration, 1),
        "duration_human": f"{duration / 60:.1f} min",
        "metrics": {
            k: (float(v) if isinstance(v, (int, float)) else v)
            for k, v in (metrics or {}).items()
        },
        "best_weights": str(run_dir / "weights" / "best.pt"),
        "last_weights": str(run_dir / "weights" / "last.pt"),
        "note": "Record these settings verbatim in the report if training is run.",
    }

    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n[done] trained for {duration / 60:.1f} min")
    print(f"[out]  {run_dir}")
    for key, value in summary["metrics"].items():
        print(f"  {key:24s} {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
