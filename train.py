#!/usr/bin/env -S /home/najm/PycharmProjects/yolo-training/.venv/bin/python
"""
YOLO11m Training Script — Indian Traffic Detection
===================================================
Trains on IndianTraffic/dataset with a live Rich terminal dashboard.
Uses AMD RX 9070 XT via ROCm (device 0).

Run:
    python train.py
"""

import os
import time

# ROCm workaround: RX 9070 XT reports as gfx1100 — no override needed,
# but keep HSA_OVERRIDE_GFX_VERSION unset unless you hit unsupported arch errors.
# Uncomment the line below if training fails with "Unsupported gfx" errors:
# os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.0")

from datetime import datetime, timedelta
from ultralytics import YOLO
from rich.console import Console
from rich.live import Live
from rich.table import Table
from rich.panel import Panel
from rich.text import Text

console = Console()

# ── Training config ──────────────────────────────────────────────────────────
MODEL_PATH   = "IndianTraffic/yolo11m.pt"
DATA_YAML    = "IndianTraffic/dataset.yaml"
EPOCHS       = 100
IMGSZ        = 640
BATCH        = 16
DEVICE       = 0        # ROCm device 0 = RX 9070 XT (16 GB VRAM)
WORKERS      = 8
PROJECT      = "IndianTraffic/runs"
RUN_NAME     = "indian_traffic_v2"
# ─────────────────────────────────────────────────────────────────────────────

# Shared state updated by callbacks
_state = {
    "epoch":        0,
    "total_epochs": EPOCHS,
    "box_loss":     "-",
    "cls_loss":     "-",
    "dfl_loss":     "-",
    "map50":        "-",
    "map50_95":     "-",
    "lr":           "-",
    "start_time":   None,
    "epoch_times":  [],
}


def _make_table() -> Table:
    """Build the Rich table from current _state."""
    state = _state
    epoch     = state["epoch"]
    total     = state["total_epochs"]
    elapsed   = time.time() - state["start_time"] if state["start_time"] else 0

    # ETA estimate
    times = state["epoch_times"]
    if times and epoch > 0:
        avg_epoch = sum(times) / len(times)
        remaining = avg_epoch * (total - epoch)
        eta_str   = str(timedelta(seconds=int(remaining)))
    else:
        eta_str = "calculating…"

    elapsed_str = str(timedelta(seconds=int(elapsed)))

    table = Table(title="🚗  Indian Traffic — YOLO11m Training", expand=True)
    table.add_column("Metric",    style="bold cyan",   no_wrap=True)
    table.add_column("Value",     style="bold yellow",  no_wrap=True)
    table.add_column("Metric",    style="bold cyan",   no_wrap=True)
    table.add_column("Value",     style="bold green",  no_wrap=True)

    table.add_row(
        "Epoch",        f"{epoch} / {total}",
        "Elapsed",      elapsed_str,
    )
    table.add_row(
        "Box Loss",     str(state["box_loss"]),
        "mAP50",        str(state["map50"]),
    )
    table.add_row(
        "Cls Loss",     str(state["cls_loss"]),
        "mAP50-95",     str(state["map50_95"]),
    )
    table.add_row(
        "DFL Loss",     str(state["dfl_loss"]),
        "ETA",          eta_str,
    )
    table.add_row(
        "LR",           str(state["lr"]),
        "Device",       f"cuda:{DEVICE} (ROCm)",
    )
    return table


# ── Ultralytics callbacks ─────────────────────────────────────────────────────

def on_train_start(trainer):
    _state["start_time"]   = time.time()
    _state["total_epochs"] = trainer.epochs


def on_train_epoch_end(trainer):
    epoch_time = trainer.epoch_time if hasattr(trainer, "epoch_time") else None
    _state["epoch"]      = trainer.epoch + 1
    if epoch_time is not None:
        _state["epoch_times"].append(float(epoch_time))

    loss_items = trainer.loss_items if hasattr(trainer, "loss_items") else {}
    if hasattr(trainer, "tloss") and trainer.tloss is not None:
        losses = trainer.tloss
        if hasattr(losses, "__len__") and len(losses) >= 3:
            _state["box_loss"] = f"{float(losses[0]):.4f}"
            _state["cls_loss"] = f"{float(losses[1]):.4f}"
            _state["dfl_loss"] = f"{float(losses[2]):.4f}"

    # Learning rate
    if hasattr(trainer, "optimizer") and trainer.optimizer:
        lrs = [pg["lr"] for pg in trainer.optimizer.param_groups]
        _state["lr"] = f"{lrs[0]:.2e}"


def on_val_end(validator):
    metrics = validator.metrics if hasattr(validator, "metrics") else None
    if metrics:
        map50    = getattr(metrics, "map50",    None)
        map50_95 = getattr(metrics, "map",      None)
        if map50    is not None: _state["map50"]    = f"{float(map50):.4f}"
        if map50_95 is not None: _state["map50_95"] = f"{float(map50_95):.4f}"


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    console.rule("[bold blue]YOLO11m — Indian Traffic Training")
    console.print(f"  Model  : [cyan]{MODEL_PATH}[/]")
    console.print(f"  Data   : [cyan]{DATA_YAML}[/]")
    console.print(f"  Epochs : [cyan]{EPOCHS}[/]   Batch: [cyan]{BATCH}[/]   imgsz: [cyan]{IMGSZ}[/]")
    console.print(f"  Device : [cyan]cuda:{DEVICE}[/] (AMD RX 9070 XT via ROCm)\n")

    model = YOLO(MODEL_PATH)

    # Register callbacks
    model.add_callback("on_train_start",      on_train_start)
    model.add_callback("on_train_epoch_end",  on_train_epoch_end)
    model.add_callback("on_val_end",          on_val_end)

    with Live(_make_table(), refresh_per_second=2, console=console) as live:

        def _refresh_live(trainer=None):
            live.update(_make_table())

        model.add_callback("on_train_epoch_end", _refresh_live)
        model.add_callback("on_val_end",         _refresh_live)

        model.train(
            data       = DATA_YAML,
            epochs     = EPOCHS,
            imgsz      = IMGSZ,
            batch      = BATCH,
            device     = DEVICE,
            workers    = WORKERS,
            project    = PROJECT,
            name       = RUN_NAME,
            exist_ok   = False,
            amp        = True,
            cos_lr     = True,
            patience   = 20,
            plots      = True,
            verbose    = False,   # suppress per-batch noise; dashboard shows progress
        )

    console.rule("[bold green]Training Complete")
    best = f"{PROJECT}/detect/{RUN_NAME}/weights/best.pt"
    console.print(f"\n  Best weights saved to: [bold cyan]{best}[/]")
    console.print("  Run [bold]python export_model.py[/] to export to ONNX.\n")


if __name__ == "__main__":
    main()
