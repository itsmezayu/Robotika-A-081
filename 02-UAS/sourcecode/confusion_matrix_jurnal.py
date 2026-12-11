"""Build a readable confusion matrix for the four target classes.

Ultralytics renders an 81x81 matrix for COCO weights, which is unreadable in a
report. This script recomputes a 5x5 matrix (four target classes plus
background) by matching predictions to ground truth at a fixed IoU and
confidence, which is also the matrix a reader can actually check by hand.

Matching follows the standard convention used for detection confusion matrices:
  - Prediction matched to a ground-truth box of the same class -> that diagonal cell.
  - Prediction matched to a ground-truth box of another class -> that off-diagonal cell.
  - Prediction matching nothing -> column "background" (a false positive).
  - Ground-truth box matched by nothing -> row "background" (a missed object).

Usage:
    python confusion_matrix_4cls.py --out <dir> [--conf 0.25] [--iou 0.5]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TARGET_NAMES = ["person", "bottle", "chair", "potted plant"]
COCO_IDS = {"person": 0, "bottle": 39, "chair": 56, "potted plant": 58}
LABELS = TARGET_NAMES + ["background"]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between two sets of xyxy boxes."""
    if a.size == 0 or b.size == 0:
        return np.zeros((len(a), len(b)))

    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def load_ground_truth(label_path: Path, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Read a YOLO label file back into xyxy pixels and COCO class ids."""
    boxes, classes = [], []
    if not label_path.exists():
        return np.zeros((0, 4)), np.zeros((0,), dtype=int)

    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls, cx, cy, w, h = int(parts[0]), *map(float, parts[1:])
        boxes.append([
            (cx - w / 2) * width, (cy - h / 2) * height,
            (cx + w / 2) * width, (cy + h / 2) * height,
        ])
        classes.append(cls)

    return np.array(boxes).reshape(-1, 4), np.array(classes, dtype=int)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="dataset yaml")
    parser.add_argument("--model", required=True, help="weights")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--limit", type=int, default=0, help="0 means all images")
    args = parser.parse_args(argv)

    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ultralytics import YOLO

    data_root = Path(args.data).parent
    image_paths = sorted((data_root / "images").glob("*.jpg"))
    if args.limit:
        image_paths = image_paths[: args.limit]
    if not image_paths:
        raise SystemExit(f"no images under {data_root / 'images'}")

    model = YOLO(args.model)
    class_ids = [COCO_IDS[n] for n in TARGET_NAMES]
    id_to_index = {cid: i for i, cid in enumerate(class_ids)}

    size = len(LABELS)
    matrix = np.zeros((size, size), dtype=int)
    bg_index = size - 1

    for image_path in image_paths:
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue
        height, width = frame.shape[:2]

        gt_boxes, gt_classes = load_ground_truth(
            data_root / "labels" / f"{image_path.stem}.txt", width, height
        )
        # Ground truth is restricted to target classes only.
        keep = np.isin(gt_classes, class_ids)
        gt_boxes, gt_classes = gt_boxes[keep], gt_classes[keep]

        result = model.predict(
            frame, imgsz=args.imgsz, conf=args.conf, classes=class_ids, verbose=False
        )[0]

        pred_boxes = result.boxes.xyxy.cpu().numpy() if len(result.boxes) else np.zeros((0, 4))
        pred_classes = (
            result.boxes.cls.cpu().numpy().astype(int) if len(result.boxes) else np.zeros((0,), dtype=int)
        )

        ious = iou_matrix(pred_boxes, gt_boxes)
        gt_used = np.zeros(len(gt_boxes), dtype=bool)

        for p_idx in range(len(pred_boxes)):
            row = id_to_index[pred_classes[p_idx]]
            best_gt, best_iou = -1, args.iou
            for g_idx in range(len(gt_boxes)):
                if gt_used[g_idx]:
                    continue
                if ious[p_idx, g_idx] >= best_iou:
                    best_gt, best_iou = g_idx, ious[p_idx, g_idx]

            if best_gt >= 0:
                gt_used[best_gt] = True
                matrix[id_to_index[gt_classes[best_gt]], row] += 1
            else:
                # False positive: predicted something with no ground truth.
                matrix[bg_index, row] += 1

        # Ground-truth objects nobody predicted: a missed detection.
        for g_idx in range(len(gt_boxes)):
            if not gt_used[g_idx]:
                matrix[id_to_index[gt_classes[g_idx]], bg_index] += 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Raw counts and row-normalised rates, both written out.
    np.savetxt(out_dir / "confusion_matrix_4cls.csv", matrix, fmt="%d", delimiter=",")
    with (out_dir / "confusion_matrix_4cls_labelled.csv").open("w", encoding="utf-8") as fh:
        fh.write("actual\\predicted," + ",".join(LABELS) + "\n")
        for i, label in enumerate(LABELS):
            fh.write(label + "," + ",".join(str(int(v)) for v in matrix[i]) + "\n")

    row_sums = matrix.sum(axis=1, keepdims=True)
    normalised = np.divide(
        matrix, row_sums, out=np.zeros_like(matrix, dtype=float), where=row_sums > 0
    )

    fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=200)
    im = ax.imshow(normalised, cmap="Blues", vmin=0, vmax=1)

    ax.set_xticks(range(size), LABELS, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(size), LABELS, fontsize=9)
    ax.set_xlabel("Predicted", fontsize=10)
    ax.set_ylabel("Actual", fontsize=10)
    ax.set_title(
        f"Confusion matrix, 4 classes (conf={args.conf}, IoU={args.iou}, n={len(image_paths)} images)",
        fontsize=10, pad=12,
    )

    for i in range(size):
        for j in range(size):
            value = normalised[i, j]
            if matrix[i, j] == 0:
                continue
            ax.text(
                j, i, f"{value:.2f}\n({matrix[i, j]})",
                ha="center", va="center", fontsize=7.5,
                color="white" if value > 0.55 else "black",
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Fraction of actual class")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix_4cls.png", bbox_inches="tight")
    plt.close(fig)

    # Summary measures derived straight from the matrix.
    stats = {"conf": args.conf, "iou": args.iou, "images": len(image_paths), "per_class": {}}
    for i, label in enumerate(TARGET_NAMES):
        tp = int(matrix[i, i])
        fn = int(matrix[i, bg_index])
        fp = int(matrix[bg_index, i])
        # Wrong-class predictions also count against precision for this class.
        fp += int(sum(matrix[i, j] for j in range(len(TARGET_NAMES)) if j != i))
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        stats["per_class"][label] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    (out_dir / "confusion_matrix_4cls_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )

    print("=== confusion matrix (rows actual, cols predicted) ===")
    print(f"{'':16s}" + "".join(f"{lab:>15s}" for lab in LABELS))
    for i, label in enumerate(LABELS):
        print(f"{label:16s}" + "".join(f"{int(v):15d}" for v in matrix[i]))
    print("\n=== derived rates ===")
    for label, row in stats["per_class"].items():
        print(
            f"  {label:14s} TP={row['tp']:5d} FP={row['fp']:5d} FN={row['fn']:5d} "
            f"P={row['precision']:.4f} R={row['recall']:.4f} F1={row['f1']:.4f}"
        )
    print(f"\n[out] {out_dir / 'confusion_matrix_4cls.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
