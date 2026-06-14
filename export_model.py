#!/usr/bin/env python3
"""
Export YOLO11m Best Weights → ONNX
====================================
Converts the best trained weights to ONNX format for CPU-portable inference.
The resulting .onnx file runs on any system without PyTorch or ROCm.

Run:
    python export_model.py
"""

from pathlib import Path
from ultralytics import YOLO

WEIGHTS_PATH = "runs/detect/IndianTraffic/runs/indian_traffic_v2-2/weights/best.pt"  # update if needed
IMGSZ        = 640


def main():
    weights = Path(WEIGHTS_PATH)
    if not weights.exists():
        print(f"❌  Weights not found: {weights}")
        print("    Train the model first with:  python train.py")
        return

    print(f"\n🔄  Loading weights: {weights}")
    model = YOLO(str(weights))

    print(f"📦  Exporting to ONNX (imgsz={IMGSZ}, simplify=True) …")
    export_path = model.export(
        format   = "onnx",
        imgsz    = IMGSZ,
        simplify = True,
        dynamic  = False,
    )

    print(f"\n✅  Export complete!")
    print(f"    Output : {export_path}")
    print(f"    Classes: {list(model.names.values())}")
    print(f"    Input  : [1, 3, {IMGSZ}, {IMGSZ}]  (NCHW, float32, 0–1 normalised)")
    print("\n  The .onnx file runs on CPU/CUDA/ROCm via onnxruntime — no PyTorch needed.\n")


if __name__ == "__main__":
    main()
