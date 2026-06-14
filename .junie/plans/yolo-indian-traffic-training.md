---
sessionId: session-260614-172119-3h7w
---

# Requirements

### Overview & Goals
Train a YOLO11 model from scratch on your local AMD RoCM system to:
1. **Primary**: Detect Indian number plates from CCTV footage (low & high resolution)
2. **Secondary**: Classify vehicle types (Car, Bus, Truck, Auto, Two-Wheeler)

The trained model weights must be portable and runnable on any system (CPU/CUDA/ROCm).

### Current State
- Dataset is already prepared at `IndianTraffic/dataset/` (6785 train / 1929 val images)
- `dataset.yaml` exists but points to `/home/labeeb/...` — needs path fix
- A previous 1-epoch run exists at `IndianTraffic/runs/detect/indian_traffic_v1/`
- Installed PyTorch `2.11.0+cu130` — **wrong build for ROCm**, needs replacement
- Ultralytics `8.4.41` is installed
- Model weights `yolo11m.pt` and `yolo26n.pt` are present

### Scope
**In Scope:**
- Fix `dataset.yaml` path to use current machine's paths
- Replace CUDA PyTorch with ROCm-compatible PyTorch build
- Create a `train.py` script with live terminal progress (rich/tqdm)
- Resume or restart training with proper hyperparameters for the AMD GPU
- Export final weights to ONNX for portability

**Out of Scope:**
- Re-collecting or augmenting the dataset
- Deploying inference on a server
- Multi-GPU training (RX 9070 XT only; integrated GPU excluded)

### Non-Functional Requirements
- Training must use AMD RX 9070 XT via ROCm (HSA/HIP)
- Live terminal dashboard showing epoch, loss, mAP, ETA
- Final model must run on CPU (no ROCm required at inference time)

# Technical Design

### Current Implementation
 File | Role |
---|---|
 `IndianTraffic/dataset.yaml` | Dataset config — path hardcoded to `/home/labeeb/...` |
 `IndianTraffic/dataset/images/{train,val}/` | 8714 images total |
 `IndianTraffic/dataset/labels/{train,val}/` | YOLO-format `.txt` labels |
 `remap_vehicle.py` | Remaps 17 vehicle classes → 5 + skip |
 `extract_plate_labels.py` | Extracts plate crops from parquet → class 5 |
 `IndianTraffic/runs/detect/indian_traffic_v1/` | Previous 1-epoch run (stale, different machine) |
 `IndianTraffic/yolo11m.pt` | YOLO11-medium pretrained weights |

### Key Decisions

**1. ROCm PyTorch Installation**
The current `torch 2.11.0+cu130` is a CUDA build — it will fall back to CPU on AMD hardware. We must reinstall with the ROCm wheel:
```
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.3
```
ROCm 6.x supports the RX 9070 XT (gfx1201 / RDNA4). If the wheel doesn't support gfx1201 natively, we set `HSA_OVERRIDE_GFX_VERSION=11.0.0` as a workaround.

**2. Model Choice: YOLO11m (medium)**
`yolo11m.pt` is already present. Medium is a good balance for 60 GB RAM + 16 GB VRAM. We train from the pretrained weights (transfer learning), not truly from scratch, which is the correct approach for small datasets.

**3. Training Script with Live Dashboard**
Ultralytics' built-in `verbose=True` prints per-epoch tables. We wrap this with a `rich` live panel that shows:
- Current epoch / total
- Train losses (box, cls, dfl)
- Val mAP50 / mAP50-95
- ETA

This is done via Ultralytics **callbacks** (`on_train_epoch_end`) so we don't break the training loop.

**4. Batch Size & Image Size**
With 16 GB VRAM and YOLO11m:
- `imgsz=640` (standard, handles both low/high-res via letterboxing)
- `batch=16` (safe for 16 GB; previous run used 8 — we can increase)
- `workers=8` (matches Ryzen 9 9950X core count)

**5. Export for Portability**
After training, export `best.pt` to ONNX so the model runs anywhere without PyTorch/ROCm.

### Proposed Changes

#### `IndianTraffic/dataset.yaml` — fix path
```yaml
path: /home/najm/PycharmProjects/yolo-training/IndianTraffic/dataset
```

#### New file: `train.py`
Main training entry point:
```python
from ultralytics import YOLO
from rich.live import Live
from rich.table import Table

# ... callbacks for live dashboard

model = YOLO('IndianTraffic/yolo11m.pt')
model.train(
    data='IndianTraffic/dataset.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    device=0,          # ROCm exposes as device 0
    workers=8,
    project='IndianTraffic/runs',
    name='indian_traffic_v2',
    exist_ok=False,
    amp=True,
    cos_lr=True,
    patience=20,
    plots=True,
)
```

#### New file: `export_model.py`
Exports best weights to ONNX:
```python
from ultralytics import YOLO
model = YOLO('IndianTraffic/runs/detect/indian_traffic_v2/weights/best.pt')
model.export(format='onnx', imgsz=640, simplify=True)
```

#### Updated `pyproject.toml`
Add runtime dependencies:
```toml
dependencies = [
    "ultralytics>=8.4",
    "rich>=13",
    "pandas",
    "pillow",
]
```

### File Structure
```
yolo-training/
├── IndianTraffic/
│   ├── dataset.yaml          ← MODIFIED (fix path)
│   ├── dataset/              (unchanged)
│   ├── yolo11m.pt            (unchanged)
│   └── runs/
│       └── detect/
│           └── indian_traffic_v2/   ← NEW (training output)
├── train.py                  ← NEW
├── export_model.py           ← NEW
├── pyproject.toml            ← MODIFIED
├── remap_vehicle.py          (unchanged)
└── extract_plate_labels.py   (unchanged)
```

### Architecture Diagram
```mermaid
graph TD
    A[dataset.yaml] --> C[train.py]
    B[yolo11m.pt pretrained] --> C
    C --> D[Ultralytics YOLO11m Training]
    D --> E[ROCm PyTorch on RX 9070 XT]
    D --> F[Rich Live Dashboard in Terminal]
    D --> G[runs/detect/indian_traffic_v2/weights/best.pt]
    G --> H[export_model.py]
    H --> I[best.onnx - portable]
```

### Risks
 Risk | Mitigation |
---|---|
 RX 9070 XT (gfx1201) not in ROCm wheel | Set `HSA_OVERRIDE_GFX_VERSION=11.0.0` env var |
 OOM with batch=16 | Reduce to batch=8 or enable gradient checkpointing |
 ROCm wheel not available for Python 3.13 | Use `python_requires` override or test with 3.11 venv |
 Previous run cache files stale | Delete `labels/*.cache` before retraining |

# ROCm Setup Guide

### Step-by-Step ROCm Setup for RX 9070 XT

#### 1. Verify ROCm is installed on the system
```bash
rocminfo | grep gfx

# Expected: gfx1201 (RDNA4 / RX 9070 XT)

```
If ROCm is not installed:
```bash

# Ubuntu/Debian

wget https://repo.radeon.com/amdgpu-install/6.3.3/ubuntu/noble/amdgpu-install_6.3.60303-1_all.deb
sudo dpkg -i amdgpu-install_6.3.60303-1_all.deb
sudo amdgpu-install --usecase=rocm
sudo usermod -aG render,video $USER

# Reboot required

```

#### 2. Replace CUDA PyTorch with ROCm build
```bash
cd /home/najm/PycharmProjects/yolo-training
source .venv/bin/activate

# Uninstall CUDA build

uv pip uninstall torch torchvision torchaudio

# Install ROCm 6.3 build

uv pip install torch torchvision \
  --index-url https://download.pytorch.org/whl/rocm6.3
```

#### 3. Verify GPU is detected
```bash
python -c "
import torch
print('ROCm available:', torch.cuda.is_available())
print('GPU:', torch.cuda.get_device_name(0))
"
```

#### 4. If gfx1201 is not supported (ROCm fallback)
```bash

# Add to ~/.bashrc or prepend to train command:

export HSA_OVERRIDE_GFX_VERSION=11.0.0
export ROCR_VISIBLE_DEVICES=0  # Use only discrete GPU
```

#### 5. Install remaining dependencies
```bash
uv pip install rich pandas pillow
```

#### 6. Clean stale cache files
```bash
rm -f IndianTraffic/dataset/labels/train.cache
rm -f IndianTraffic/dataset/labels/val.cache
```

#### 7. Run training
```bash
HSA_OVERRIDE_GFX_VERSION=11.0.0 python train.py
```

# Delivery Steps

### ✓ Step 1: Fix dataset.yaml path and update pyproject.toml dependencies
dataset.yaml points to the correct local path and pyproject.toml lists all required packages.

- Update `IndianTraffic/dataset.yaml`: change `path:` from `/home/labeeb/Projects/IndianTraffic/dataset` to `/home/najm/PycharmProjects/yolo-training/IndianTraffic/dataset`
- Update `pyproject.toml` dependencies to include `ultralytics>=8.4`, `rich>=13`, `pandas`, `pillow`
- Delete stale label cache files (`labels/train.cache`, `labels/val.cache`) so YOLO rebuilds them cleanly

### ✓ Step 2: Replace CUDA PyTorch with ROCm build and verify GPU detection
The venv has the correct ROCm-compatible PyTorch and `torch.cuda.is_available()` returns True on the RX 9070 XT.

- Uninstall `torch 2.11.0+cu130` (CUDA build) from the venv
- Install `torch` + `torchvision` from `https://download.pytorch.org/whl/rocm6.3`
- Install `rich` for the terminal dashboard
- Add `HSA_OVERRIDE_GFX_VERSION=11.0.0` handling in a `.env` / shell note for gfx1201 (RDNA4) compatibility
- Verify with a quick Python snippet that `torch.cuda.get_device_name(0)` returns the RX 9070 XT

### ✓ Step 3: Create train.py with live Rich terminal dashboard
A `train.py` script exists that launches YOLO11m training and shows a live per-epoch dashboard in the terminal.

- Create `train.py` at project root
- Register Ultralytics callbacks (`on_train_epoch_end`, `on_val_end`) to capture metrics
- Use `rich.live` + `rich.table` to render a live table showing: epoch, box/cls/dfl loss, mAP50, mAP50-95, ETA
- Configure training: `model=yolo11m.pt`, `data=IndianTraffic/dataset.yaml`, `epochs=100`, `imgsz=640`, `batch=16`, `device=0`, `workers=8`, `project=IndianTraffic/runs`, `name=indian_traffic_v2`, `cos_lr=True`, `patience=20`, `amp=True`
- Set `HSA_OVERRIDE_GFX_VERSION` env var at the top of the script as a fallback for gfx1201

### ✓ Step 4: Create export_model.py for portable ONNX export
An `export_model.py` script exists that converts the best trained weights to ONNX format for CPU-portable inference.

- Create `export_model.py` at project root
- Load `IndianTraffic/runs/detect/indian_traffic_v2/weights/best.pt`
- Export to ONNX with `imgsz=640`, `simplify=True`, `dynamic=False`
- Print the output path and a quick validation summary (class names, input shape)