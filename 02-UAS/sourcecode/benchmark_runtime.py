"""Benchmark YOLO26n runtime on this machine and write the measured numbers.

Measures, for each image size and each inference head:
  - inference latency (mean / median / p95) for preloaded frames
  - end-to-end webcam frame rate over a fixed duration
  - detections found per frame

Everything is timed with perf_counter on real frames. Nothing is estimated.

Usage:
    python benchmark_runtime.py --out <dir> [--seconds 20]
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np


def hardware_profile() -> dict:
    """Record what the numbers were measured on."""
    import cv2
    import torch

    profile = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": __import__("os").cpu_count(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cv2": cv2.__version__,
    }
    try:
        import ultralytics

        profile["ultralytics"] = ultralytics.__version__
    except Exception:
        pass
    try:
        import serial

        profile["pyserial"] = serial.__version__
    except Exception:
        pass
    try:
        import psutil

        profile["ram_gb"] = round(psutil.virtual_memory().total / 1024**3, 1)
    except Exception:
        pass
    profile["cpu_name"] = _cpu_name()
    return profile


def _cpu_name() -> str:
    try:
        import subprocess

        out = subprocess.run(
            ["wmic", "cpu", "get", "name"], capture_output=True, text=True, timeout=10
        ).stdout
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        return lines[1] if len(lines) > 1 else "unknown"
    except Exception:
        return "unknown"


def grab_frames(camera_index: int, count: int, width: int, height: int, backend: int):
    """Capture real webcam frames to benchmark against, not synthetic noise."""
    import cv2

    cap = cv2.VideoCapture(camera_index, backend)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {camera_index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    frames = []
    for _ in range(count + 5):  # discard the first frames while exposure settles
        ok, frame = cap.read()
        if not ok:
            continue
        frames.append(frame)
    cap.release()

    if len(frames) < 5:
        raise SystemExit("could not read enough frames from the camera")
    return frames[5:count + 5]


def bench_predict_block(model, frames, imgsz: int, nms: bool, repeats: int = 3) -> dict:
    """Time one configuration as a contiguous block.

    Configurations are timed in contiguous blocks rather than interleaved per
    frame: switching image size or head on every frame makes Ultralytics rebuild
    its preprocessing and head state each time, which dominated the measurement
    and produced nonsensical results (a larger input appearing faster).

    Each block warms up at its own image size and discards the first round so
    lazy compilation and CPU clock ramp-up are not billed to the result.
    """
    for frame in frames[:3]:
        model.predict(frame, imgsz=imgsz, conf=0.4, verbose=False, nms=nms, device="cpu")

    latencies: list[float] = []
    detection_counts: list[int] = []

    for round_index in range(repeats):
        round_times: list[float] = []
        for frame in frames:
            started = time.perf_counter()
            results = model.predict(
                frame, imgsz=imgsz, conf=0.4, verbose=False, nms=nms, device="cpu"
            )
            round_times.append((time.perf_counter() - started) * 1000.0)
            boxes = results[0].boxes
            detection_counts.append(0 if boxes is None else len(boxes))
        if round_index == 0:
            continue  # discard the first round of this block
        latencies.extend(round_times)

    arr = np.array(latencies if latencies else round_times)
    return {
        "imgsz": imgsz,
        "nms": nms,
        "samples": len(arr),
        "mean_ms": round(float(arr.mean()), 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "min_ms": round(float(arr.min()), 2),
        "max_ms": round(float(arr.max()), 2),
        "stdev_ms": round(float(arr.std()), 2),
        "mean_detections": round(float(np.mean(detection_counts)), 2),
        "fps_from_mean_latency": round(1000.0 / float(arr.mean()), 2),
    }


def bench_live_loop(model, camera_index: int, imgsz: int, nms: bool,
                    width: int, height: int, backend: int, seconds: float) -> dict:
    """Measure the frame rate of the actual capture-and-detect loop."""
    import cv2

    cap = cv2.VideoCapture(camera_index, backend)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {camera_index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    model.predict(np.zeros((height, width, 3), dtype=np.uint8),
                  imgsz=imgsz, conf=0.4, verbose=False, nms=nms, device="cpu")

    frames = 0
    infer_times: list[float] = []
    loop_times: list[float] = []
    started = time.perf_counter()

    while time.perf_counter() - started < seconds:
        loop_start = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        model.predict(frame, imgsz=imgsz, conf=0.4, verbose=False, nms=nms, device="cpu")
        infer_times.append((time.perf_counter() - t0) * 1000.0)
        frames += 1
        loop_times.append((time.perf_counter() - loop_start) * 1000.0)

    elapsed = time.perf_counter() - started
    cap.release()

    return {
        "imgsz": imgsz,
        "nms": nms,
        "seconds": round(elapsed, 2),
        "frames": frames,
        "measured_fps": round(frames / elapsed, 2) if elapsed > 0 else 0.0,
        "mean_infer_ms": round(float(np.mean(infer_times)), 2) if infer_times else 0.0,
        "mean_loop_ms": round(float(np.mean(loop_times)), 2) if loop_times else 0.0,
        "p95_loop_ms": round(float(np.percentile(loop_times, 95)), 2) if loop_times else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark YOLO26n runtime")
    parser.add_argument("--model", default="yolo26n.pt")
    parser.add_argument("--out", default=".")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--frames", type=int, default=30, help="frames used for latency timing")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=20.0, help="seconds per live FPS run")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args(argv)

    import cv2
    from ultralytics import YOLO

    if not Path(args.model).is_file():
        raise SystemExit(f"weights not found: {args.model}")

    model = YOLO(args.model)
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY

    print(f"[bench] capturing {args.frames} frames from camera {args.camera}")
    frames = grab_frames(args.camera, args.frames, args.width, args.height, backend)
    actual_h, actual_w = frames[0].shape[:2]
    print(f"[bench] measured frame size {actual_w}x{actual_h}")

    configs = [(imgsz, nms) for imgsz in (320, 480, 640) for nms in (True, False)]
    latencies = []
    for imgsz, nms in configs:
        result = bench_predict_block(model, frames, imgsz, nms, args.repeats)
        latencies.append(result)
        print(
            f"  imgsz={result['imgsz']:3d} nms={str(result['nms']):5s} "
            f"mean={result['mean_ms']:7.2f}ms median={result['median_ms']:7.2f}ms "
            f"p95={result['p95_ms']:7.2f}ms det={result['mean_detections']:.1f}"
        )

    live = []
    for imgsz in (320, 640):
        result = bench_live_loop(
            model, args.camera, imgsz, True, args.width, args.height, backend, args.seconds
        )
        live.append(result)
        print(
            f"  live imgsz={imgsz:3d} frames={result['frames']} "
            f"fps={result['measured_fps']:.2f} mean_infer={result['mean_infer_ms']:.2f}ms"
        )

    payload = {
        "hardware": hardware_profile(),
        "model": args.model,
        "weights_bytes": Path(args.model).stat().st_size,
        "camera": {
            "index": args.camera,
            "requested": [args.width, args.height],
            "actual": [actual_w, actual_h],
        },
        "latency": latencies,
        "live_loop": live,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "runtime_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[out] {out_dir / 'runtime_benchmark.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
