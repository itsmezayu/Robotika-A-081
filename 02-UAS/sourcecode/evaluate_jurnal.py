"""Evaluate YOLO26n and produce the metric tables and figures for the report.

What this measures: the detection accuracy of the pretrained weights against
COCO val2017 ground truth for the four target classes. The model was *not*
trained on this data, so results are reported as pretrained-model evaluation and
never as training results.

Outputs (all under the chosen --out directory):
    metrics.json            all numbers in one place
    per_class_metrics.csv   precision, recall, F1, mAP50, mAP50-95 per class
    confusion_matrix.png
    confusion_matrix.csv
    pr_curve.png
    sample_predictions.png

Usage:
    python evaluate.py
    python evaluate.py --data path/to/data.yaml --conf 0.001
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from config import load_config

TARGET_COCO_IDS = {"person": 0, "bottle": 39, "chair": 56, "potted plant": 58}


def _require(path: Path, what: str) -> Path:
    if not path.exists():
        raise SystemExit(f"{what} not found: {path}")
    return path


def compute_metrics(cfg, data_yaml: str, out_dir: Path, split: str) -> dict:
    """Run ultralytics validation and collect every number we report."""
    from ultralytics import YOLO

    model = YOLO(cfg.model_path)
    names = model.names
    name_to_id = {v: k for k, v in names.items()}

    missing = [c for c in cfg.target_classes if c not in name_to_id]
    if missing:
        raise SystemExit(f"Target classes missing from weights: {missing}")
    class_ids = [name_to_id[c] for c in cfg.target_classes]

    out_dir.mkdir(parents=True, exist_ok=True)

    results = model.val(
        data=data_yaml,
        split=split,
        imgsz=int(cfg.img_size),
        batch=8,
        device=cfg.device,
        conf=0.001,          # low threshold so the PR curve is complete
        iou=0.6,             # COCO-style NMS IoU for evaluation
        classes=class_ids,
        plots=True,
        save_json=False,
        project=str(out_dir),
        name="val",
        exist_ok=True,
        verbose=False,
    )

    # Map class index -> (precision, recall, mAP50, mAP50-95)
    ap_class_index = list(results.box.ap_class_index)
    per_class = []
    for slot, cls_id in enumerate(ap_class_index):
        cls_id = int(cls_id)
        cls_name = names[cls_id]
        precision = float(results.box.p[slot])
        recall = float(results.box.r[slot])
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        per_class.append({
            "class": cls_name,
            "coco_id": cls_id,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "map50": round(float(results.box.ap50[slot]), 4),
            "map50_95": round(float(results.box.ap[slot]), 4),
        })

    # Ground-truth instance counts, straight from the validator's tallies.
    nt_per_class = getattr(results.box, "nt_per_class", None)
    if nt_per_class is None:
        nt_per_class = getattr(results, "nt_per_class", None)
    instances: dict[str, int] = {}
    if nt_per_class is not None:
        for i, cls_id in enumerate(ap_class_index):
            cls_id = int(cls_id)
            if i < len(nt_per_class):
                instances[names[cls_id]] = int(nt_per_class[i])

    metrics = {
        "model": str(cfg.model_path),
        "data": str(data_yaml),
        "split": split,
        "imgsz": int(cfg.img_size),
        "confidence_floor": 0.001,
        "iou_nms": 0.6,
        "device": cfg.device,
        "overall": {
            "precision": round(float(results.box.mp), 4),
            "recall": round(float(results.box.mr), 4),
            "f1": round(
                2 * results.box.mp * results.box.mr / (results.box.mp + results.box.mr), 4
            ) if (results.box.mp + results.box.mr) > 0 else 0.0,
            "map50": round(float(results.box.map50), 4),
            "map50_95": round(float(results.box.map), 4),
        },
        "per_class": per_class,
        "instances_per_class": instances,
        "note": (
            "Pretrained COCO weights evaluated against COCO val2017 ground truth. "
            "The model was not trained on this data; these are not training results."
        ),
    }

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    csv_lines = ["class,coco_id,precision,recall,f1,map50,map50_95"]
    for row in per_class:
        csv_lines.append(
            f"{row['class']},{row['coco_id']},{row['precision']},{row['recall']},"
            f"{row['f1']},{row['map50']},{row['map50_95']}"
        )
    (out_dir / "per_class_metrics.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    return metrics, results, names, class_ids


def export_plots(results, out_dir: Path) -> None:
    """Copy the confusion matrix and PR curve that the validator produced."""
    import shutil

    val_dir = out_dir / "val"
    wanted = {
        "confusion_matrix.png": out_dir / "confusion_matrix.png",
        "confusion_matrix_normalized.png": out_dir / "confusion_matrix_normalized.png",
        "BoxPR_curve.png": out_dir / "pr_curve.png",
        "BoxF1_curve.png": out_dir / "f1_curve.png",
    }
    for src_name, dst in wanted.items():
        src = val_dir / src_name
        if src.exists():
            shutil.copy2(src, dst)
            print(f"[figure] {dst.name}")


def export_confusion_csv(results, out_dir: Path, names: dict) -> None:
    """Write the raw confusion-matrix counts as CSV for the report table."""
    matrix = getattr(results, "confusion_matrix", None)
    if matrix is None or getattr(matrix, "matrix", None) is None:
        print("[warn] no confusion matrix available")
        return

    data = np.asarray(matrix.matrix)
    labels = list(matrix.names.values()) if hasattr(matrix, "names") else []
    header = ["actual\\predicted"] + labels
    lines = [",".join(header)]
    for i, label in enumerate(labels):
        row = data[i].tolist() if i < data.shape[0] else []
        lines.append(",".join([str(label)] + [str(int(v)) for v in row]))
    (out_dir / "confusion_matrix.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[figure] confusion_matrix.csv")


def export_samples(cfg, data_yaml: str, out_dir: Path, class_ids: list[int], limit: int = 8) -> None:
    """Render a grid of real detections on evaluation images for the report."""
    import cv2
    from ultralytics import YOLO

    data_path = Path(data_yaml)
    root = data_path.parent
    image_dir = root / "images"
    images = sorted(image_dir.glob("*.jpg"))[:limit]
    if not images:
        print("[warn] no images for sample grid")
        return

    model = YOLO(cfg.model_path)
    tiles = []
    for img_path in images:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        result = model.predict(
            frame, imgsz=int(cfg.img_size), conf=cfg.confidence_threshold,
            classes=class_ids, verbose=False, device=cfg.device,
        )[0]

        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            cls_name = model.names[int(box.cls[0])]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
            label = f"{cls_name} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, max(0, y1 - th - 5)), (x1 + tw + 3, y1), (0, 200, 0), -1)
            cv2.putText(frame, label, (x1 + 2, max(th, y1 - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        tile = cv2.resize(frame, (320, 240))
        tiles.append(tile)

    if not tiles:
        return

    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    while len(tiles) < rows * cols:
        tiles.append(np.zeros_like(tiles[0]))

    grid = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)])
    out = out_dir / "sample_predictions.png"
    cv2.imwrite(str(out), grid)
    print(f"[figure] {out.name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate YOLO26n on the target classes")
    parser.add_argument("--config", help="JSON config file")
    parser.add_argument("--model", help="weights to evaluate")
    parser.add_argument("--data", help="dataset yaml")
    parser.add_argument("--out", default="eval_output", help="output directory")
    parser.add_argument("--imgsz", type=int, help="inference size")
    parser.add_argument("--split", default="val", help="dataset split to evaluate")
    parser.add_argument("--device", help="cpu or cuda index")
    args = parser.parse_args(argv)

    overrides = {
        "model_path": args.model,
        "img_size": args.imgsz,
        "device": args.device,
    }
    cfg = load_config(args.config, {k: v for k, v in overrides.items() if v is not None})

    data_yaml = args.data or "assets/dataset/coco_eval_4cls/data.yaml"
    _require(Path(data_yaml), "Dataset yaml")
    _require(Path(cfg.model_path), "Model weights")

    out_dir = Path(args.out)
    print(f"[eval] model={cfg.model_path} data={data_yaml} imgsz={cfg.img_size} split={args.split}")

    metrics, results, names, class_ids = compute_metrics(cfg, data_yaml, out_dir, args.split)
    export_plots(results, out_dir)
    export_confusion_csv(results, out_dir, names)
    export_samples(cfg, data_yaml, out_dir, class_ids)

    print("\n=== overall ===")
    for key, value in metrics["overall"].items():
        print(f"  {key:10s} {value}")
    print("\n=== per class ===")
    print(f"  {'class':16s} {'P':>8s} {'R':>8s} {'F1':>8s} {'mAP50':>8s} {'mAP50-95':>9s}")
    for row in metrics["per_class"]:
        print(
            f"  {row['class']:16s} {row['precision']:8.4f} {row['recall']:8.4f} "
            f"{row['f1']:8.4f} {row['map50']:8.4f} {row['map50_95']:9.4f}"
        )
    print(f"\n[out] {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
