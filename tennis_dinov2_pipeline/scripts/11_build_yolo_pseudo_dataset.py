"""Extract & auto-annotate a 70-clip 80-20 YOLO dataset using YOLOv11x + DINOv2TopHead.

Supports `--resume-from <clip_stem_prefix>` so an interrupted run can finish
only the remaining clips without reprocessing completed clips, then builds
`data.yaml`, `per_clip_counts.csv`, `dataset_summary.json`, and copies to Desktop.

Split (80-20 at clip AND YouTube video_id level, zero overlap):
- Train (56 clips): tennis_001..tennis_039, tennis_050 (40) + extra_001..extra_016 (16)
- Val   (14 clips): tennis_040..tennis_049 (10) + extra_017..extra_020 (4)
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import logging
import math
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from embedder_utils import DINOv2TopHead, PatchEmbedder, get_device

dl_base = importlib.import_module("01_download_tennis_clips")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

PIPELINE_DIR = Path(r"D:\real_video_project\tennis_dinov2_pipeline")
CLIPS_50_DIR = PIPELINE_DIR / "clips"
CLIPS_20_DIR = PIPELINE_DIR / "extra_singles_20"
MANIFEST_50 = PIPELINE_DIR / "clips_manifest.csv"
MANIFEST_20 = PIPELINE_DIR / "extra_singles_20_manifest.csv"

YOLO_WEIGHTS = PIPELINE_DIR / "yolo11x.pt"
CKPT_PATH = PIPELINE_DIR / "models" / "dinov2_player_head.pt"

OUT_DATASET_DIR = PIPELINE_DIR / "yolo_player_dataset"
DESKTOP_DATASET_DIR = Path(r"C:\Users\santh\Downloads\tennis_player_pipeline\yolo_player_dataset_70clips")

SAMPLE_FPS = 2.0
YOLO_IMGSZ = 832
YOLO_CONF = 0.20
PLAYER_PROB_THRESHOLD = 0.30
BATCH_FRAMES = 8
MAX_NEG_RATIO = 0.12


def compute_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def box_center_dist(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax, ay = (a[0] + a[2]) * 0.5, (a[1] + a[3]) * 0.5
    bx, by = (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5
    return math.hypot(ax - bx, ay - by)


def to_yolo_line(bbox: Tuple[int, int, int, int], img_w: int, img_h: int) -> str:
    x1, y1, x2, y2 = bbox
    cx = ((x1 + x2) * 0.5) / img_w
    cy = ((y1 + y2) * 0.5) / img_h
    bw = (x2 - x1) / img_w
    bh = (y2 - y1) / img_h
    return f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def build_clip_split() -> List[Dict[str, object]]:
    """Build deterministic 80-20 clip list (56 train / 14 val) across 70 clips."""
    clips: List[Dict[str, object]] = []
    with open(MANIFEST_50, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = row["clip_name"]
            num = int(name.split("_")[1])
            split = "val" if 40 <= num <= 49 else "train"
            clips.append({
                "split": split,
                "clip_path": CLIPS_50_DIR / name,
                "clip_stem": Path(name).stem,
                "video_id": row["video_id"],
                "title": row["title"],
            })
    with open(MANIFEST_20, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = row["clip_name"]
            num = int(name.split("_")[1])
            split = "val" if 17 <= num <= 20 else "train"
            clips.append({
                "split": split,
                "clip_path": CLIPS_20_DIR / name,
                "clip_stem": Path(name).stem,
                "video_id": row["video_id"],
                "title": row["title"],
            })

    train_vids = {c["video_id"] for c in clips if c["split"] == "train"}
    val_vids = {c["video_id"] for c in clips if c["split"] == "val"}
    assert len(clips) == 70, f"Expected 70 clips, got {len(clips)}"
    assert not (train_vids & val_vids), f"Overlap in video_ids: {train_vids & val_vids}"
    return clips


def draw_review_boxes(
    frame: np.ndarray, boxes: List[Tuple[Tuple[int, int, int, int], float]]
) -> np.ndarray:
    vis = frame.copy()
    if not boxes:
        return vis
    for (x1, y1, x2, y2), prob in boxes:
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 230, 0), 2)
        cv2.putText(
            vis,
            f"player {prob:.2f}",
            (x1, max(16, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 230, 0),
            1,
            cv2.LINE_AA,
        )
    return vis


def summarize_from_disk(clips: List[Dict[str, object]], elapsed_sec: float) -> Dict[str, object]:
    """Compute exact per-clip and per-split counts from files saved on disk."""
    per_clip_rows = []
    totals = {
        "train": {"pos_2p_frames": 0, "neg_0p_frames": 0, "total_exported_frames": 0, "boxes": 0},
        "val": {"pos_2p_frames": 0, "neg_0p_frames": 0, "total_exported_frames": 0, "boxes": 0},
    }
    for clip_info in clips:
        split = str(clip_info["split"])
        clip_stem = str(clip_info["clip_stem"])
        lbl_files = sorted((OUT_DATASET_DIR / "labels" / split).glob(f"{clip_stem}__f*.txt"))
        pos_f = 0
        neg_f = 0
        boxes = 0
        for lf in lbl_files:
            lines = [ln for ln in lf.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                pos_f += 1
                boxes += len(lines)
            else:
                neg_f += 1
        tot_f = pos_f + neg_f
        totals[split]["pos_2p_frames"] += pos_f
        totals[split]["neg_0p_frames"] += neg_f
        totals[split]["total_exported_frames"] += tot_f
        totals[split]["boxes"] += boxes

        per_clip_rows.append({
            "split": split,
            "clip_stem": clip_stem,
            "video_id": clip_info["video_id"],
            "pos_2player_frames": pos_f,
            "hard_neg_frames": neg_f,
            "total_exported_frames": tot_f,
            "player_boxes": boxes,
        })

    pd.DataFrame(per_clip_rows).to_csv(OUT_DATASET_DIR / "per_clip_counts.csv", index=False)

    summary = {
        "teacher_yolo": str(YOLO_WEIGHTS),
        "teacher_head": str(CKPT_PATH),
        "sample_fps": SAMPLE_FPS,
        "yolo_imgsz": YOLO_IMGSZ,
        "yolo_conf": YOLO_CONF,
        "player_prob_threshold": PLAYER_PROB_THRESHOLD,
        "train_clips": 56,
        "val_clips": 14,
        "train_exported_frames": totals["train"]["total_exported_frames"],
        "val_exported_frames": totals["val"]["total_exported_frames"],
        "total_exported_frames": (
            totals["train"]["total_exported_frames"] + totals["val"]["total_exported_frames"]
        ),
        "splits": totals,
        "elapsed_sec": round(elapsed_sec, 1),
    }
    (OUT_DATASET_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-from", type=str, default="", help="Clip stem prefix to resume from")
    args = parser.parse_args()

    device = get_device()
    if not args.resume_from and OUT_DATASET_DIR.exists():
        shutil.rmtree(OUT_DATASET_DIR)

    for split in ("train", "val"):
        (OUT_DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DATASET_DIR / "annotated_review" / split).mkdir(parents=True, exist_ok=True)

    clips = build_clip_split()
    start_idx = 0
    if args.resume_from:
        matches = [i for i, c in enumerate(clips) if str(c["clip_stem"]).startswith(args.resume_from)]
        assert matches, f"No clip matched --resume-from {args.resume_from}"
        start_idx = matches[0]
        # Clean partial files from start_idx onward so resumed clips are clean
        for c in clips[start_idx:]:
            sp = str(c["split"])
            st = str(c["clip_stem"])
            for sub in ("images", "labels", "annotated_review"):
                for p in (OUT_DATASET_DIR / sub / sp).glob(f"{st}*"):
                    p.unlink(missing_ok=True)
        logger.info("Resuming from clip %d/70 (%s)", start_idx + 1, clips[start_idx]["clip_stem"])

    yolo_model = YOLO(str(YOLO_WEIGHTS) if YOLO_WEIGHTS.exists() else "yolo11x.pt")
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    head = DINOv2TopHead(
        in_dim=ckpt["in_dim"],
        hidden_dim=ckpt["hidden_dim"],
        dropout=ckpt["dropout"],
    ).to(device)
    head.load_state_dict(ckpt["head_state_dict"])
    head.eval()
    embedder = PatchEmbedder(ckpt["backbone_model"], device, ckpt["resize_to"])

    start_t = time.time()

    for ci in range(start_idx, len(clips)):
        clip_info = clips[ci]
        split = str(clip_info["split"])
        clip_path = Path(clip_info["clip_path"])  # type: ignore[arg-type]
        clip_stem = str(clip_info["clip_stem"])

        cap = cv2.VideoCapture(str(clip_path))
        if not cap.isOpened():
            logger.warning("[Skip] unreadable %s", clip_path)
            continue

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        stride = max(1, round(fps / SAMPLE_FPS))

        sampled: List[Tuple[int, np.ndarray]] = []
        fidx = 0
        while fidx < total_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if fidx % stride == 0:
                sampled.append((fidx, frame))
            fidx += 1
        cap.release()

        clip_pos_frames = 0
        review_saved_pos = False
        neg_candidates: List[Tuple[int, np.ndarray]] = []

        for b_start in range(0, len(sampled), BATCH_FRAMES):
            batch_items = sampled[b_start : b_start + BATCH_FRAMES]
            batch_imgs = [item[1] for item in batch_items]
            results = yolo_model.predict(
                batch_imgs, classes=[0], imgsz=YOLO_IMGSZ, conf=YOLO_CONF, verbose=False
            )

            all_crops: List[np.ndarray] = []
            crop_refs: List[Tuple[int, Tuple[int, int, int, int]]] = []

            for bi, res in enumerate(results):
                img = batch_imgs[bi]
                ih, iw = img.shape[:2]
                if res.boxes is not None:
                    for box in res.boxes:
                        xyxy = box.xyxy[0].cpu().numpy().astype(int)
                        x1, y1 = max(0, int(xyxy[0])), max(0, int(xyxy[1]))
                        x2, y2 = min(iw, int(xyxy[2])), min(ih, int(xyxy[3]))
                        if (x2 - x1) < 12 or (y2 - y1) < 12:
                            continue
                        crop = img[y1:y2, x1:x2]
                        if crop.size == 0:
                            continue
                        all_crops.append(crop)
                        crop_refs.append((bi, (x1, y1, x2, y2)))

            per_frame_players: List[List[Tuple[Tuple[int, int, int, int], float]]] = [
                [] for _ in batch_items
            ]
            if all_crops:
                vecs = embedder.embed_batch(all_crops, batch_size=32)
                with torch.no_grad():
                    logits = head(torch.from_numpy(vecs).to(device))
                    probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                for (bi, bbox), prob in zip(crop_refs, probs):
                    if prob >= PLAYER_PROB_THRESHOLD:
                        per_frame_players[bi].append((bbox, float(prob)))

            for bi, (frame_num, frame) in enumerate(batch_items):
                ih, iw = frame.shape[:2]
                cands = sorted(per_frame_players[bi], key=lambda item: item[1], reverse=True)
                kept: List[Tuple[Tuple[int, int, int, int], float]] = []
                for bbox, prob in cands:
                    if all(
                        compute_iou(bbox, k[0]) < 0.30 and box_center_dist(bbox, k[0]) >= 40.0
                        for k in kept
                    ):
                        kept.append((bbox, prob))
                    if len(kept) == 2:
                        break

                if len(kept) == 2:
                    out_stem = f"{clip_stem}__f{frame_num:06d}"
                    cv2.imwrite(
                        str(OUT_DATASET_DIR / "images" / split / f"{out_stem}.jpg"),
                        frame,
                        [cv2.IMWRITE_JPEG_QUALITY, 95],
                    )
                    lbl_lines = [to_yolo_line(b, iw, ih) for b, _ in kept]
                    (OUT_DATASET_DIR / "labels" / split / f"{out_stem}.txt").write_text(
                        "\n".join(lbl_lines) + "\n", encoding="utf-8"
                    )
                    clip_pos_frames += 1

                    if not review_saved_pos:
                        vis = draw_review_boxes(frame, kept)
                        cv2.imwrite(
                            str(OUT_DATASET_DIR / "annotated_review" / split / f"{out_stem}.jpg"),
                            vis,
                            [cv2.IMWRITE_JPEG_QUALITY, 95],
                        )
                        review_saved_pos = True

                elif len(kept) == 0 and not dl_base.has_court_surface(frame):
                    neg_candidates.append((frame_num, frame))

        max_negs = max(1, int(round(clip_pos_frames * MAX_NEG_RATIO))) if clip_pos_frames > 0 else 0
        if neg_candidates and max_negs > 0:
            step = max(1, len(neg_candidates) // max_negs)
            for frame_num, frame in neg_candidates[::step][:max_negs]:
                out_stem = f"{clip_stem}__f{frame_num:06d}"
                cv2.imwrite(
                    str(OUT_DATASET_DIR / "images" / split / f"{out_stem}.jpg"),
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )
                (OUT_DATASET_DIR / "labels" / split / f"{out_stem}.txt").write_text("", encoding="utf-8")

        logger.info(
            "[Clip %d/70] %s (%s): pos=%d, neg=%d elapsed=%.0fs",
            ci + 1,
            clip_stem,
            split,
            clip_pos_frames,
            min(len(neg_candidates), max_negs),
            time.time() - start_t,
        )

    data_yaml = (
        f"path: {OUT_DATASET_DIR.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: 1\n"
        f"names:\n"
        f"  0: player\n"
    )
    (OUT_DATASET_DIR / "data.yaml").write_text(data_yaml, encoding="utf-8")

    summary = summarize_from_disk(clips, time.time() - start_t)

    if DESKTOP_DATASET_DIR.exists():
        shutil.rmtree(DESKTOP_DATASET_DIR)
    shutil.copytree(OUT_DATASET_DIR, DESKTOP_DATASET_DIR)
    logger.info("Copied complete extracted dataset to Desktop: %s", DESKTOP_DATASET_DIR)
    logger.info("Done! Summary: %s", summary)


if __name__ == "__main__":
    main()
