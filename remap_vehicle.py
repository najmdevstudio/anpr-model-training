#!/usr/bin/env python3
"""
Vehicle Dataset Class Remapping Script
17 original classes -> 6 target classes
"""

import os
import shutil
from pathlib import Path

VEHICLE_SRC = Path.home() / "Desktop" / "Indian Vehicle Classification.v4i.yolov11"
OUTPUT_DIR  = Path.home() / "Projects" / "IndianTraffic" / "dataset"

CLASS_REMAP = {
    0:  -1,  # Ambulance       -> SKIP
    1:   3,  # Auto Rickshaw   -> Auto
    2:   1,  # Bus -2 axle     -> Bus
    3:   1,  # Bus -3 axle     -> Bus
    4:   0,  # Car             -> Car
    5:   2,  # Dumper-2 axle   -> Truck
    6:   2,  # Dumper-3 axle   -> Truck
    7:   2,  # Dumper-4 axle   -> Truck
    8:   3,  # E-Rickshaw      -> Auto
    9:  -1,  # Mini Loading    -> SKIP
    10:  4,  # Motor Cycle     -> Two-Wheeler
    11:  4,  # Scooty          -> Two-Wheeler
    12:  2,  # Truck -2 axle   -> Truck
    13:  2,  # Truck -3 axle   -> Truck
    14:  2,  # Truck -4 axle   -> Truck
    15:  2,  # Truck -5 axle   -> Truck
    16:  2,  # Truck -6 axle   -> Truck
}

SPLIT_MAP = {
    "train": "train",
    "valid": "val",
}

def process_label_file(src_label: Path, dst_label: Path) -> int:
    lines = src_label.read_text().strip().splitlines()
    new_lines = []
    for line in lines:
        parts = line.strip().split()
        if not parts:
            continue
        old_class = int(parts[0])
        new_class = CLASS_REMAP.get(old_class, -1)
        if new_class == -1:
            continue
        parts[0] = str(new_class)
        new_lines.append(" ".join(parts))
    if new_lines:
        dst_label.write_text("\n".join(new_lines) + "\n")
        return len(new_lines)
    return 0

def process_split(src_split_name: str, dst_split_name: str):
    img_src = VEHICLE_SRC / src_split_name / "images"
    lbl_src = VEHICLE_SRC / src_split_name / "labels"
    img_dst = OUTPUT_DIR / "images" / dst_split_name
    lbl_dst = OUTPUT_DIR / "labels" / dst_split_name
    img_dst.mkdir(parents=True, exist_ok=True)
    lbl_dst.mkdir(parents=True, exist_ok=True)
    copied = skipped_no_label = skipped_empty = 0
    for img_file in img_src.glob("*.[jpJP][pnPN][gG]*"):
        lbl_file = lbl_src / (img_file.stem + ".txt")
        if not lbl_file.exists():
            skipped_no_label += 1
            continue
        dst_lbl = lbl_dst / lbl_file.name
        kept = process_label_file(lbl_file, dst_lbl)
        if kept > 0:
            shutil.copy2(img_file, img_dst / img_file.name)
            copied += 1
        else:
            skipped_empty += 1
    print(f"  ✅ {src_split_name}: {copied} copied | {skipped_no_label} no-label | {skipped_empty} all-skipped")

def main():
    print("\nVehicle Dataset Remapping Start \n")
    for src, dst in SPLIT_MAP.items():
        src_path = VEHICLE_SRC / src
        if src_path.exists():
            print(f"\n--- {src.upper()} -> {dst.upper()} ---")
            process_split(src, dst)
        else:
            print(f"  ⚠️ '{src}' folder not found, skip")
    print("\n Vehicle remapping complete!\n")

if __name__ == "__main__":
    main()
