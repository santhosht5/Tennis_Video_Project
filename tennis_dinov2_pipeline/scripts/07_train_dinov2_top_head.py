"""Train a binary classification top head on top of frozen DINOv2 embeddings.

Takes the clip-level 80-20 split created by `06_prepare_80_20_dataset.py`,
trains a lightweight MLP top head (`384 -> 128 -> 2`) on GPU/CPU with
class-balanced CrossEntropyLoss, saves the best checkpoint (`best val F1`) to
`models/dinov2_player_head.pt`, and writes metrics + training curves.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path
from typing import Dict

import matplotlib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from embedder_utils import DINOv2TopHead, get_device

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

PIPELINE_DIR = Path(r"D:\real_video_project\tennis_dinov2_pipeline")
DATASET_DIR = PIPELINE_DIR / "cls_dataset"
MODEL_DIR = PIPELINE_DIR / "models"

EPOCHS = 35
BATCH_SIZE = 256
LR = 1e-3
WEIGHT_DECAY = 1e-2
HIDDEN_DIM = 128
DROPOUT = 0.25
SEED = 42


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Compute accuracy, precision, recall, F1, ROC-AUC, and confusion counts."""
    y_pred = (y_prob >= threshold).astype(np.int64)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    acc = (tp + tn) / max(1, len(y_true))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # Exact ROC-AUC via rank statistic (Mann-Whitney U)
    pos_scores = y_prob[y_true == 1]
    neg_scores = y_prob[y_true == 0]
    if len(pos_scores) > 0 and len(neg_scores) > 0:
        order = np.argsort(y_prob)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(y_prob) + 1)
        pos_ranks = ranks[y_true == 1].sum()
        n_pos = len(pos_scores)
        n_neg = len(neg_scores)
        roc_auc = float((pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
    else:
        roc_auc = float("nan")

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = get_device()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_X = np.load(DATASET_DIR / "train_embeddings.npy")
    train_y = np.load(DATASET_DIR / "train_labels.npy")
    val_X = np.load(DATASET_DIR / "val_embeddings.npy")
    val_y = np.load(DATASET_DIR / "val_labels.npy")

    in_dim = train_X.shape[1]
    n_neg = int((train_y == 0).sum())
    n_pos = int((train_y == 1).sum())
    # Balanced class weights so player vs not_player are weighted equally
    w_neg = len(train_y) / (2.0 * max(1, n_neg))
    w_pos = len(train_y) / (2.0 * max(1, n_pos))
    class_weights = torch.tensor([w_neg, w_pos], dtype=torch.float32, device=device)

    train_ds = TensorDataset(torch.from_numpy(train_X), torch.from_numpy(train_y))
    val_ds = TensorDataset(torch.from_numpy(val_X), torch.from_numpy(val_y))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    head = DINOv2TopHead(in_dim=in_dim, hidden_dim=HIDDEN_DIM, dropout=DROPOUT).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    logger.info(
        "Training DINOv2TopHead on %s: train=%d (pos=%d, neg=%d), val=%d (pos=%d, neg=%d)",
        device,
        len(train_y),
        n_pos,
        n_neg,
        len(val_y),
        int((val_y == 1).sum()),
        int((val_y == 0).sum()),
    )

    history = []
    best_f1 = -1.0
    best_val_loss = float("inf")
    best_metrics: Dict[str, float] = {}
    best_epoch = 0
    ckpt_path = MODEL_DIR / "dinov2_player_head.pt"
    ep_ckpts_dir = MODEL_DIR / "checkpoints"
    ep_ckpts_dir.mkdir(parents=True, exist_ok=True)
    tb_root = MODEL_DIR / "tb_logs"
    if tb_root.exists():
        shutil.rmtree(tb_root)
    tb_run_dir = tb_root / "dinov2_top_head"
    writer = SummaryWriter(log_dir=str(tb_run_dir))

    start_t = time.time()

    for epoch in range(1, EPOCHS + 1):
        head.train()
        train_loss_sum = 0.0
        for bx, by in train_loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad()
            logits = head(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(by)
        scheduler.step()
        train_loss = train_loss_sum / len(train_y)

        head.eval()
        train_probs = []
        with torch.no_grad():
            for bx, _ in DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False):
                logits = head(bx.to(device))
                train_probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        train_metrics = compute_binary_metrics(train_y, np.concatenate(train_probs))

        val_loss_sum = 0.0
        val_probs = []
        with torch.no_grad():
            for bx, by in val_loader:
                bx = bx.to(device)
                by = by.to(device)
                logits = head(bx)
                loss = criterion(logits, by)
                val_loss_sum += float(loss.item()) * len(by)
                probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                val_probs.append(probs)

        val_loss = val_loss_sum / len(val_y)
        val_prob_arr = np.concatenate(val_probs)
        metrics = compute_binary_metrics(val_y, val_prob_arr)
        metrics["epoch"] = epoch
        metrics["train_loss"] = round(train_loss, 4)
        metrics["val_loss"] = round(val_loss, 4)
        metrics["train_accuracy"] = train_metrics["accuracy"]
        metrics["train_precision"] = train_metrics["precision"]
        metrics["train_recall"] = train_metrics["recall"]
        metrics["train_f1"] = train_metrics["f1"]
        history.append(metrics)

        writer.add_scalars("Accuracy", {"train": metrics["train_accuracy"], "val": metrics["accuracy"]}, epoch)
        writer.add_scalars("F1", {"train": metrics["train_f1"], "val": metrics["f1"]}, epoch)
        writer.add_scalars("Loss", {"train": metrics["train_loss"], "val": metrics["val_loss"]}, epoch)
        writer.add_scalar("ROC_AUC/val", metrics["roc_auc"], epoch)

        ep_payload = {
            "head_state_dict": head.state_dict(),
            "in_dim": in_dim,
            "hidden_dim": HIDDEN_DIM,
            "dropout": DROPOUT,
            "backbone_model": "facebook/dinov2-small",
            "resize_to": 224,
            "class_names": ["not_player", "player"],
            "epoch": epoch,
            "metrics": metrics,
        }
        torch.save(ep_payload, ep_ckpts_dir / f"epoch_{epoch:02d}.pt")

        if (metrics["f1"] > best_f1) or (metrics["f1"] == best_f1 and val_loss < best_val_loss):
            best_f1 = metrics["f1"]
            best_val_loss = val_loss
            best_metrics = dict(metrics)
            best_epoch = epoch
            torch.save(
                {
                    **ep_payload,
                    "best_epoch": best_epoch,
                    "best_val_metrics": best_metrics,
                },
                ckpt_path,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
            logger.info(
                "Epoch %02d/%02d | train_acc=%.4f val_acc=%.4f | train_f1=%.4f val_f1=%.4f | train_loss=%.4f val_loss=%.4f | auc=%.4f",
                epoch,
                EPOCHS,
                metrics["train_accuracy"],
                metrics["accuracy"],
                metrics["train_f1"],
                metrics["f1"],
                train_loss,
                val_loss,
                metrics["roc_auc"],
            )

    writer.flush()
    writer.close()
    elapsed = round(time.time() - start_t, 2)

    # Save TensorBoard-style comparison graphs (Train vs Val Accuracy, F1, Loss)
    epochs_x = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].plot(epochs_x, [h["train_accuracy"] for h in history], label="train_accuracy", linewidth=2)
    axes[0].plot(epochs_x, [h["accuracy"] for h in history], label="val_accuracy", linewidth=2)
    axes[0].axvline(best_epoch, color="green", linestyle="--", label=f"best_ckpt (ep {best_epoch})")
    axes[0].set_title("Accuracy: Train vs Validation")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylim(0.95, 1.005)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(epochs_x, [h["train_f1"] for h in history], label="train_f1", linewidth=2)
    axes[1].plot(epochs_x, [h["f1"] for h in history], label="val_f1", linewidth=2)
    axes[1].axvline(best_epoch, color="green", linestyle="--", label=f"best_ckpt (ep {best_epoch})")
    axes[1].set_title("F1 Score: Train vs Validation")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.90, 1.005)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    axes[2].plot(epochs_x, [h["train_loss"] for h in history], label="train_loss", linewidth=2)
    axes[2].plot(epochs_x, [h["val_loss"] for h in history], label="val_loss", linewidth=2)
    axes[2].axvline(best_epoch, color="green", linestyle="--", label=f"best_ckpt (ep {best_epoch})")
    axes[2].set_title("Weighted Loss: Train vs Validation")
    axes[2].set_xlabel("Epoch")
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    curves_path = MODEL_DIR / "training_curves.png"
    fig.savefig(curves_path, dpi=140)
    plt.close(fig)

    report = {
        "checkpoint": str(ckpt_path),
        "epoch_checkpoints_dir": str(ep_ckpts_dir),
        "tensorboard_logdir": str(tb_root),
        "curves_plot": str(curves_path),
        "device_used": device,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "elapsed_sec": elapsed,
        "best_epoch": best_epoch,
        "best_val_metrics": best_metrics,
        "history": history,
    }
    report_path = MODEL_DIR / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("TensorBoard logs written to %s", tb_root)
    logger.info("Best checkpoint (epoch %d): %s -> %s", best_epoch, ckpt_path, best_metrics)


if __name__ == "__main__":
    main()
