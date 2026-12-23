"""Train single-class YOLOv11s (`player`) on the 70-clip 80-20 pseudo-labeled dataset.

Logs Ultralytics native TensorBoard events plus an explicit F1/Precision/Recall/mAP/Loss
SummaryWriter callback, saves periodic checkpoints (`save_period=5`) + `best.pt`,
and writes a summary report & chart upon completion.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import matplotlib
import pandas as pd
import torch
from torch.utils.tensorboard import SummaryWriter
from ultralytics import YOLO

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

PIPELINE_DIR = Path(r"D:\real_video_project\tennis_dinov2_pipeline")
DATA_YAML = PIPELINE_DIR / "yolo_player_dataset" / "data.yaml"
RUNS_DIR = PIPELINE_DIR / "runs"
RUN_NAME = "yolo11s_tennis_player"
WEIGHTS_LOCAL = PIPELINE_DIR / "yolo11s.pt"

EPOCHS = 50
PATIENCE = 15
IMGSZ = 640
BATCH = 4
WORKERS = 2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="Resume from weights/last.pt")
    args = parser.parse_args()

    assert DATA_YAML.exists(), f"Missing dataset config: {DATA_YAML}"
    device = "0" if torch.cuda.is_available() else "cpu"
    run_dir = RUNS_DIR / RUN_NAME
    last_ckpt = run_dir / "weights" / "last.pt"
    logger.info("Starting YOLOv11s training on device=%s, resume=%s", device, args.resume)

    tb_custom_dir = run_dir / "tb_metrics"
    tb_custom_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(tb_custom_dir))

    if args.resume and last_ckpt.exists():
        model = YOLO(str(last_ckpt))
    else:
        model = YOLO(str(WEIGHTS_LOCAL) if WEIGHTS_LOCAL.exists() else "yolo11s.pt")

    def on_fit_epoch_end(trainer) -> None:
        epoch = trainer.epoch + 1
        metrics = trainer.metrics or {}
        prec = float(metrics.get("metrics/precision(B)", 0.0))
        rec = float(metrics.get("metrics/recall(B)", 0.0))
        map50 = float(metrics.get("metrics/mAP50(B)", 0.0))
        map5095 = float(metrics.get("metrics/mAP50-95(B)", 0.0))
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        writer.add_scalar("Metrics/Precision", prec, epoch)
        writer.add_scalar("Metrics/Recall", rec, epoch)
        writer.add_scalar("Metrics/F1", f1, epoch)
        writer.add_scalar("Metrics/mAP50", map50, epoch)
        writer.add_scalar("Metrics/mAP50-95", map5095, epoch)

        if hasattr(trainer, "tloss") and trainer.tloss is not None:
            if isinstance(trainer.tloss, dict):
                for lk, lv in trainer.tloss.items():
                    val = float(lv.detach().item() if hasattr(lv, "detach") else lv)
                    writer.add_scalar(f"Loss_Train/{lk}", val, epoch)
            elif hasattr(trainer.tloss, "detach"):
                tloss = trainer.tloss.detach().cpu().numpy()
                if len(tloss) >= 3:
                    writer.add_scalar("Loss_Train/box_loss", float(tloss[0]), epoch)
                    writer.add_scalar("Loss_Train/cls_loss", float(tloss[1]), epoch)
                    writer.add_scalar("Loss_Train/dfl_loss", float(tloss[2]), epoch)

        for k, v in metrics.items():
            if k.startswith("val/"):
                writer.add_scalar(f"Loss_Val/{k.split('/', 1)[1]}", float(v), epoch)
        writer.flush()

    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    start_t = time.time()
    if args.resume and last_ckpt.exists():
        model.train(resume=True)
    else:
        model.train(
            data=str(DATA_YAML),
            epochs=EPOCHS,
            patience=PATIENCE,
            imgsz=IMGSZ,
            batch=BATCH,
            workers=WORKERS,
            device=device,
            amp=True,
            save=True,
            save_period=5,
            plots=True,
            project=str(RUNS_DIR),
            name=RUN_NAME,
            exist_ok=True,
        )
    writer.close()

    elapsed = round(time.time() - start_t, 1)
    results_csv = run_dir / "results.csv"
    assert results_csv.exists(), f"Missing {results_csv}"
    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]

    p = df["metrics/precision(B)"]
    r = df["metrics/recall(B)"]
    df["F1"] = (2 * p * r / (p + r)).fillna(0.0)

    # Best checkpoint in Ultralytics uses fitness (0.1 * mAP50 + 0.9 * mAP50-95)
    df["fitness"] = 0.1 * df["metrics/mAP50(B)"] + 0.9 * df["metrics/mAP50-95(B)"]
    best_row = df.loc[df["fitness"].idxmax()]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    ep = df["epoch"]
    axes[0].plot(ep, df["metrics/precision(B)"], label="Precision")
    axes[0].plot(ep, df["metrics/recall(B)"], label="Recall")
    axes[0].plot(ep, df["F1"], label="F1", linewidth=2)
    axes[0].axvline(best_row["epoch"], color="green", linestyle="--", label=f"best (ep {int(best_row['epoch'])})")
    axes[0].set_title("Validation Precision / Recall / F1")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(ep, df["metrics/mAP50(B)"], label="mAP@50", linewidth=2)
    axes[1].plot(ep, df["metrics/mAP50-95(B)"], label="mAP@50-95", linewidth=2)
    axes[1].axvline(best_row["epoch"], color="green", linestyle="--", label=f"best (ep {int(best_row['epoch'])})")
    axes[1].set_title("Validation mAP")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    axes[2].plot(ep, df["train/box_loss"], label="train_box_loss")
    axes[2].plot(ep, df["val/box_loss"], label="val_box_loss")
    axes[2].plot(ep, df["train/cls_loss"], label="train_cls_loss")
    axes[2].plot(ep, df["val/cls_loss"], label="val_cls_loss")
    axes[2].axvline(best_row["epoch"], color="green", linestyle="--", label=f"best (ep {int(best_row['epoch'])})")
    axes[2].set_title("Train vs Val Losses")
    axes[2].set_xlabel("Epoch")
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    summary_png = run_dir / "yolo11s_training_summary.png"
    fig.savefig(summary_png, dpi=140)
    plt.close(fig)

    summary = {
        "run_dir": str(run_dir),
        "best_weights": str(run_dir / "weights" / "best.pt"),
        "last_weights": str(run_dir / "weights" / "last.pt"),
        "tensorboard_dir": str(run_dir),
        "summary_plot": str(summary_png),
        "epochs_completed": int(df["epoch"].max()),
        "elapsed_sec": elapsed,
        "best_epoch": int(best_row["epoch"]),
        "best_precision": round(float(best_row["metrics/precision(B)"]), 4),
        "best_recall": round(float(best_row["metrics/recall(B)"]), 4),
        "best_f1": round(float(best_row["F1"]), 4),
        "best_mAP50": round(float(best_row["metrics/mAP50(B)"]), 4),
        "best_mAP50_95": round(float(best_row["metrics/mAP50-95(B)"]), 4),
    }
    (run_dir / "yolo11s_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Training complete! Summary: %s", summary)


if __name__ == "__main__":
    main()
