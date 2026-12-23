"""End-to-end validation inference: YOLOv11n person boxes -> DINOv2 + trained top head.

Runs on sample frames from the 10 unseen validation clips (`tennis_040`..`tennis_049`),
detects person bounding boxes with `yolo11n.pt`, extracts frozen DINOv2 CLS embeddings,
classifies each box with the trained `DINOv2TopHead` (`player` vs `not_player`),
and saves annotated preview images to `runs/val_annotated_previews/`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from embedder_utils import DINOv2TopHead, PatchEmbedder, get_device

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

PIPELINE_DIR = Path(r"D:\real_video_project\tennis_dinov2_pipeline")
CLIPS_DIR = PIPELINE_DIR / "clips"
CKPT_PATH = PIPELINE_DIR / "models" / "dinov2_player_head.pt"
YOLO_WEIGHTS = PIPELINE_DIR / "yolo11n.pt"
OUT_DIR = PIPELINE_DIR / "runs" / "val_annotated_previews"


def main() -> None:
    device = get_device()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*.jpg"):
        old.unlink()

    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    head = DINOv2TopHead(
        in_dim=ckpt["in_dim"],
        hidden_dim=ckpt["hidden_dim"],
        dropout=ckpt["dropout"],
    ).to(device)
    head.load_state_dict(ckpt["head_state_dict"])
    head.eval()

    yolo_model = YOLO(str(YOLO_WEIGHTS) if YOLO_WEIGHTS.exists() else "yolo11n.pt")
    embedder = PatchEmbedder(ckpt["backbone_model"], device, ckpt["resize_to"])

    val_clips = sorted(
        p for p in CLIPS_DIR.glob("*.mp4") if any(p.name.startswith(f"tennis_{i:03d}_") for i in range(40, 50))
    )
    assert val_clips, "No validation clips found"

    total_boxes = 0
    total_players = 0

    for clip_path in val_clips:
        cap = cv2.VideoCapture(str(clip_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        target_frame = max(0, total_frames // 2)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            continue

        img_h, img_w = frame.shape[:2]
        res = yolo_model.predict(frame, classes=[0], conf=0.25, verbose=False)
        boxes_xyxy: List[tuple[int, int, int, int]] = []
        crops: List[np.ndarray] = []

        if res and res[0].boxes is not None:
            for box in res[0].boxes:
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                x1, y1 = max(0, int(xyxy[0])), max(0, int(xyxy[1]))
                x2, y2 = min(img_w, int(xyxy[2])), min(img_h, int(xyxy[3]))
                if (x2 - x1) < 12 or (y2 - y1) < 12:
                    continue
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                boxes_xyxy.append((x1, y1, x2, y2))
                crops.append(crop)

        vis = frame.copy()
        if crops:
            vecs = embedder.embed_batch(crops)
            with torch.no_grad():
                logits = head(torch.from_numpy(vecs).to(device))
                probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

            for (x1, y1, x2, y2), p_player in zip(boxes_xyxy, probs):
                total_boxes += 1
                is_player = p_player >= 0.5
                if is_player:
                    total_players += 1
                color = (0, 220, 0) if is_player else (140, 140, 140)
                label = f"player {p_player:.2f}" if is_player else f"non-player {p_player:.2f}"
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2 if is_player else 1)
                cv2.putText(
                    vis,
                    label,
                    (x1, max(14, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA,
                )

        out_img = OUT_DIR / f"{clip_path.stem}__f{target_frame:05d}.jpg"
        cv2.imwrite(str(out_img), vis, [cv2.IMWRITE_JPEG_QUALITY, 95])

    logger.info(
        "End-to-end validation preview complete: %d clips, %d YOLO person boxes -> %d classified as player, %d as not_player",
        len(val_clips),
        total_boxes,
        total_players,
        total_boxes - total_players,
    )
    logger.info("Annotated previews saved in %s", OUT_DIR)


if __name__ == "__main__":
    main()
