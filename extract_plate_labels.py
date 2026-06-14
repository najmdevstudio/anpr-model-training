#!/usr/bin/env python3
"""
Number Plate Parquet -> YOLO Labels Extractor
=============================================

"""

import os
import io
import random
import pandas as pd
from pathlib import Path
from PIL import Image

# ============================================================
PARQUET_FILE  = Path.home() / "Desktop" / "Indian_Number plate.parquet"
OUTPUT_DIR    = Path.home() / "Projects" / "IndianTraffic" / "dataset"
PLATE_CLASS   = 5       # NumberPlate class ID
TRAIN_RATIO   = 0.8     # 80% train, 20% val
RANDOM_SEED   = 42
# ============================================================

def main():
    print(f"\n🚀 Extracting Number Plate Labels via Parquet...\n")

    # Load parquet
    print(f"📂 Loading: {PARQUET_FILE}")
    df = pd.read_parquet(PARQUET_FILE)
    print(f"   Total rows: {len(df)}\n")

    # Shuffle + split
    indices = list(range(len(df)))
    random.seed(RANDOM_SEED)
    random.shuffle(indices)
    split_idx  = int(len(indices) * TRAIN_RATIO)
    train_idxs = set(indices[:split_idx])
    val_idxs   = set(indices[split_idx:])

    # Create output dirs
    for split in ["train", "val"]:
        (OUTPUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    train_count = 0
    val_count   = 0
    skipped     = 0

    for i, row in df.iterrows():
        try:
            # Get image bytes
            img_bytes = row["image"]["bytes"]
            img = Image.open(io.BytesIO(img_bytes))

            # Convert to RGB if needed (PNG with alpha etc.)
            if img.mode != "RGB":
                img = img.convert("RGB")

            # Decide split
            split = "train" if i in train_idxs else "val"

            # Filename: use orig_filename if available, else index
            orig_name = row.get("orig_filename", "")
            if orig_name and isinstance(orig_name, str):
                stem = Path(orig_name).stem
                # Clean stem
                stem = stem.replace(" ", "_").replace("/", "_")
            else:
                stem = f"plate_{i:05d}"

            img_filename = f"plate_{stem}.jpg"
            lbl_filename = f"plate_{stem}.txt"

            img_dst = OUTPUT_DIR / "images" / split / img_filename
            lbl_dst = OUTPUT_DIR / "labels" / split / lbl_filename

            # Save image as JPEG
            img.save(img_dst, "JPEG", quality=95)

            # YOLO label: full image = class 5, center (0.5, 0.5), size (1.0, 1.0)
            lbl_dst.write_text(f"{PLATE_CLASS} 0.5 0.5 1.0 1.0\n")

            if split == "train":
                train_count += 1
            else:
                val_count += 1

        except Exception as e:
            print(f"  ⚠️  Row {i} skip: {e}")
            skipped += 1

    print(f"✅ Extraction Complete!")
    print(f"   Train plates: {train_count}")
    print(f"   Val plates:   {val_count}")
    print(f"   Skipped:      {skipped}")
    print(f"\n📁 Saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
