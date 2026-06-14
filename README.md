# 🚗 Indian Traffic — YOLO11m Detection

<div align="center">

![YOLO](https://img.shields.io/badge/YOLO-11m-blue?style=for-the-badge&logo=pytorch&logoColor=white)
![ROCm](https://img.shields.io/badge/AMD-ROCm%206.3-red?style=for-the-badge&logo=amd&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.13-yellow?style=for-the-badge&logo=python&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4-green?style=for-the-badge)
![ONNX](https://img.shields.io/badge/Export-ONNX-grey?style=for-the-badge&logo=onnx&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-purple?style=for-the-badge)

**Real-time Indian number plate detection + vehicle classification from CCTV footage.**  
Trained on AMD RX 9070 XT via ROCm. Exported to ONNX for CPU-portable inference anywhere.

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Detected Classes](#-detected-classes)
- [Project Structure](#-project-structure)
- [System Requirements](#-system-requirements)
- [Quick Start](#-quick-start)
- [Training](#-training)
- [Export to ONNX](#-export-to-onnx)
- [Inference](#-inference)
- [Dataset](#-dataset)
- [Hyperparameters](#-hyperparameters)
- [Troubleshooting](#-troubleshooting)

---

## 🔍 Overview

This project trains a **YOLO11m** object detection model to:

1. 🔢 **Detect Indian number plates** from CCTV footage (low & high resolution)
2. 🚙 **Classify vehicle types** — Car, Bus, Truck, Auto, Two-Wheeler

The model is trained on an AMD GPU using ROCm and exported to **ONNX** format, making it runnable on any system — CPU, CUDA, or ROCm — without needing PyTorch installed.

---

## 🏷️ Detected Classes

| ID | Class | Description |
|----|-------|-------------|
| 0 | 🚗 Car | Passenger cars & sedans |
| 1 | 🚌 Bus | City & intercity buses |
| 2 | 🚛 Truck | Goods & heavy vehicles |
| 3 | 🛺 Auto | Auto-rickshaws (tuk-tuks) |
| 4 | 🏍️ Two-Wheeler | Motorcycles & scooters |
| 5 | 🔢 NumberPlate | Indian vehicle number plates |

---

## 📁 Project Structure

```
yolo-training/
├── 📄 train.py                  # Training script with live Rich dashboard
├── 📄 export_model.py           # Export best.pt → ONNX
├── 📄 remap_vehicle.py          # Remaps 17 raw classes → 5 vehicle types
├── 📄 extract_plate_labels.py   # Extracts plate labels from parquet data
├── 📄 pyproject.toml            # Project dependencies
│
├── 📂 IndianTraffic/
│   ├── 📄 dataset.yaml          # Dataset config (paths, class names)
│   ├── 🤖 yolo11m.pt            # YOLO11m pretrained weights
│   └── 📂 dataset/
│       ├── 📂 images/
│       │   ├── train/           # 6,785 training images
│       │   └── val/             # 1,929 validation images
│       └── 📂 labels/
│           ├── train/           # YOLO-format .txt labels
│           └── val/
│
└── 📂 runs/
    └── detect/
        └── IndianTraffic/runs/
            └── indian_traffic_v2-2/
                └── weights/
                    ├── best.pt  # Best checkpoint
                    ├── last.pt  # Last checkpoint
                    └── best.onnx  # Portable ONNX export
```

---

## 💻 System Requirements

### Training (AMD ROCm)

| Component | Spec |
|-----------|------|
| **CPU** | AMD Ryzen 9 9950X (32 threads) |
| **GPU** | AMD Radeon RX 9070 XT — 16 GB VRAM |
| **RAM** | 60 GB |
| **OS** | Linux (Ubuntu/Arch with ROCm 6.3) |
| **Python** | 3.13 |
| **PyTorch** | 2.9.1+rocm6.3 |

### Inference (any system)

| Component | Minimum |
|-----------|---------|
| **Python** | 3.8+ |
| **RAM** | 4 GB |
| **Package** | `onnxruntime` (CPU) or `onnxruntime-gpu` (CUDA) |

---

## ⚡ Quick Start

### 1. Clone & set up the environment

```bash
git clone <your-repo-url>
cd yolo-training

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install ROCm PyTorch (AMD GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.3

# Install remaining dependencies
pip install ultralytics rich onnx onnxruntime onnxslim pandas pillow
```

> **CUDA users:** Replace the PyTorch install with:
> ```bash
> pip install torch torchvision
> ```

> **CPU only:** Same as CUDA — `pip install torch torchvision`

---

## 🏋️ Training

### Run training with live dashboard

```bash
python train.py
```

The terminal will show a live Rich dashboard updating every epoch:

```
─────────────────── YOLO11m — Indian Traffic Training ───────────────────
┏━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━┓
┃ Metric          ┃ Value      ┃ Metric          ┃ Value               ┃
┡━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━┩
│ Epoch           │ 42 / 100   │ Elapsed         │ 2:58:14             │
│ Box Loss        │ 0.4821     │ mAP50           │ 0.8734              │
│ Cls Loss        │ 0.3102     │ mAP50-95        │ 0.6219              │
│ DFL Loss        │ 0.9874     │ ETA             │ 4:01:33             │
│ LR              │ 1.23e-04   │ Device          │ cuda:0 (ROCm)       │
└─────────────────┴────────────┴─────────────────┴─────────────────────┘
```

### Training configuration

Key hyperparameters (edit at the top of `train.py`):

| Parameter | Value | Notes |
|-----------|-------|-------|
| `EPOCHS` | 100 | Total training epochs |
| `IMGSZ` | 640 | Input image size |
| `BATCH` | 16 | Batch size (reduce to 8 if OOM) |
| `DEVICE` | 0 | GPU device index |
| `WORKERS` | 8 | DataLoader workers |
| `cos_lr` | True | Cosine LR schedule |
| `patience` | 20 | Early stopping patience |
| `amp` | True | Mixed precision (faster) |

### Output

Best weights are saved to:
```
IndianTraffic/runs/detect/indian_traffic_v2/weights/best.pt
```

---

## 📦 Export to ONNX

After training completes, export the best weights to a portable ONNX model:

```bash
python export_model.py
```

This produces `best.onnx` (~77 MB) that runs on **any system** without PyTorch or ROCm.

---

## 🔎 Inference

### Using ONNX Runtime (recommended — no PyTorch needed)

```bash
pip install onnxruntime  # CPU
# or
pip install onnxruntime-gpu  # CUDA GPU
```

```python
import onnxruntime as ort
import numpy as np
from PIL import Image

# Load model
session = ort.InferenceSession("best.onnx")

# Prepare image
img = Image.open("test.jpg").resize((640, 640))
x = np.array(img, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0

# Run inference
outputs = session.run(None, {"images": x})
print(outputs[0].shape)  # (1, 10, 8400) — 4 box coords + 6 class scores
```

### Output format

The model outputs a tensor of shape `(1, 10, 8400)`:
- **10** = 4 bounding box coordinates + 6 class confidence scores
- **8400** = number of detection anchors
- Classes (in order): `Car`, `Bus`, `Truck`, `Auto`, `Two-Wheeler`, `NumberPlate`

### Using Ultralytics (requires PyTorch)

```python
from ultralytics import YOLO

model = YOLO("best.pt")  # or best.onnx
results = model("test.jpg")
results[0].show()
```

---

## 📊 Dataset

| Split | Images | Labels |
|-------|--------|--------|
| Train | 6,785 | YOLO `.txt` format |
| Val | 1,929 | YOLO `.txt` format |
| **Total** | **8,714** | |

Dataset is stored at `IndianTraffic/dataset/` with YOLO-format annotations.  
Each label file contains: `class_id cx cy width height` (normalised 0–1).

---

## ⚙️ Hyperparameters

Full training args are logged to `runs/detect/.../args.yaml` after each run.

```yaml
model: IndianTraffic/yolo11m.pt
data: IndianTraffic/dataset.yaml
epochs: 100
imgsz: 640
batch: 16
device: 0
workers: 8
amp: true
cos_lr: true
patience: 20
plots: true
```

---

## 🛠️ Troubleshooting

### `ModuleNotFoundError: No module named 'rich'` / `ultralytics`

You're using the system Python instead of the venv:

```bash
source .venv/bin/activate
python train.py
# or explicitly:
.venv/bin/python train.py
```

### ROCm: `Unsupported gfx` error

Uncomment this line at the top of `train.py`:

```python
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.0")
```

Or prepend it to the command:

```bash
HSA_OVERRIDE_GFX_VERSION=11.0.0 python train.py
```

### Out of Memory (OOM) during training

Reduce batch size in `train.py`:

```python
BATCH = 8   # down from 16
```

### ONNX export fails: `No module named 'onnx'`

```bash
.venv/bin/python -m pip install onnx onnxslim onnxruntime
```

### Verify GPU is detected

```bash
.venv/bin/python -c "
import torch
print('ROCm available:', torch.cuda.is_available())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f'  Device {i}: {p.name} — {p.total_memory // 1024**2} MB')
"
```

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Commit your changes: `git commit -m 'Add my feature'`
4. Push to the branch: `git push origin feature/my-feature`
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License.

---

<div align="center">

Made with ❤️ for Indian traffic analysis · Powered by [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) · Runs on [AMD ROCm](https://rocm.docs.amd.com/)

</div>
