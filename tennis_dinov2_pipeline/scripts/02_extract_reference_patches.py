"""Extract 20-30 reference player patches from the annotated tennis dataset.

Uses YOLOv11n (`yolo11n.pt`, COCO class 0 = person) on clean training images
and matches detections against the ground-truth `player` (0) and
`active_player` (1) annotations in `dataset/labels/train` so only actual
on-court players (not umpires, ballkids, or spectators) are saved into a
single `query_patches/player/` folder.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(r"D:\real_video_project")
IMAGES_DIR = PROJECT_ROOT / "dataset" / "images" / "train"
LABELS_DIR = PROJECT_ROOT / "dataset" / "labels" / "train"
PIPELINE_DIR = PROJECT_ROOT / "tennis_dinov2_pipeline"
OUT_PLAYER_DIR = PIPELINE_DIR / "query_patches" / "player"
MANIFEST_PATH = PIPELINE_DIR / "query_patches" / "reference_manifest.csv"
YOLO_WEIGHTS = PIPELINE_DIR / "yolo11n.pt"

TARGET_SAMPLES_PER_ROLE = 15  # 15 near-court (player) + 15 far-court (active_player) = 30 total
MIN_BOX_SIZE = 12
MIN_IOU = 0.30
YOLO_CONF = 0.20


def yolo_norm_to_xyxy(
    cx: float, cy: float, w: float, h: float, img_w: int, img_h: int
) -> Tuple[int, int, int, int]:
    """Convert normalized YOLO (cx, cy, w, h) to pixel (x1, y1, x2, y2)."""
    x1 = max(0, int(round((cx - w / 2.0) * img_w)))
    y1 = max(0, int(round((cy - h / 2.0) * img_h)))
    x2 = min(img_w, int(round((cx + w / 2.0) * img_w)))
    y2 = min(img_h, int(round((cy + h / 2.0) * img_h)))
    return x1, y1, x2, y2


def compute_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    """Compute intersection-over-union between two xyxy boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_gt_boxes(label_path: Path, img_w: int, img_h: int) -> List[Tuple[int, Tuple[int, int, int, int]]]:
    """Load ground-truth (class_id, xyxy) boxes from a YOLO label file."""
    boxes: List[Tuple[int, Tuple[int, int, int, int]]] = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(parts[0])
        cx, cy, w, h = map(float, parts[1:5])
        boxes.append((cls_id, yolo_norm_to_xyxy(cx, cy, w, h, img_w, img_h)))
    return boxes


def main() -> None:
    OUT_PLAYER_DIR.mkdir(parents=True, exist_ok=True)
    for old_jpg in OUT_PLAYER_DIR.glob("*.jpg"):
        old_jpg.unlink()

    image_paths = sorted(IMAGES_DIR.glob("*.jpg"))
    assert image_paths, f"No images found in {IMAGES_DIR}"

    model = YOLO(str(YOLO_WEIGHTS) if YOLO_WEIGHTS.exists() else "yolo11n.pt")
    logger.info("Loaded YOLOv11n model; scanning %d dataset frames...", len(image_paths))

    # Evenly spaced candidate indices across all 1000 frames
    step = max(1, len(image_paths) // 60)
    candidate_indices = list(range(0, len(image_paths), step))

    role_names = {0: "player", 1: "active_player"}
    saved_counts: Dict[int, int] = {0: 0, 1: 0}
    manifest_rows: List[Dict[str, object]] = []

    for idx in candidate_indices:
        if all(saved_counts[c] >= TARGET_SAMPLES_PER_ROLE for c in (0, 1)):
            break

        img_path = image_paths[idx]
        label_path = LABELS_DIR / f"{img_path.stem}.txt"
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        img_h, img_w = frame.shape[:2]
        gt_boxes = load_gt_boxes(label_path, img_w, img_h)
        if not gt_boxes:
            continue

        results = model.predict(frame, classes=[0], conf=YOLO_CONF, verbose=False)
        det_boxes: List[Tuple[Tuple[int, int, int, int], float]] = []
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                x1 = max(0, int(xyxy[0]))
                y1 = max(0, int(xyxy[1]))
                x2 = min(img_w, int(xyxy[2]))
                y2 = min(img_h, int(xyxy[3]))
                conf = float(box.conf[0].cpu().item())
                det_boxes.append(((x1, y1, x2, y2), conf))

        for gt_cls, gt_xyxy in gt_boxes:
            if gt_cls not in (0, 1):
                continue
            if saved_counts[gt_cls] >= TARGET_SAMPLES_PER_ROLE:
                continue

            best_iou = 0.0
            best_det: Tuple[Tuple[int, int, int, int], float] | None = None
            for det_xyxy, det_conf in det_boxes:
                iou = compute_iou(gt_xyxy, det_xyxy)
                if iou > best_iou:
                    best_iou = iou
                    best_det = (det_xyxy, det_conf)

            if best_det is None or best_iou < MIN_IOU:
                continue

            crop_xyxy, det_conf = best_det
            x1, y1, x2, y2 = crop_xyxy
            if (x2 - x1) < MIN_BOX_SIZE or (y2 - y1) < MIN_BOX_SIZE:
                continue

            patch = frame[y1:y2, x1:x2]
            if patch.size == 0:
                continue

            saved_counts[gt_cls] += 1
            role = role_names[gt_cls]
            out_name = f"{img_path.stem}__{role}__n{saved_counts[gt_cls]:02d}.jpg"
            out_path = OUT_PLAYER_DIR / out_name
            cv2.imwrite(str(out_path), patch, [cv2.IMWRITE_JPEG_QUALITY, 95])

            manifest_rows.append({
                "patch_file": out_name,
                "source_frame": img_path.name,
                "annotated_role": role,
                "yolo_conf": round(det_conf, 4),
                "gt_iou": round(best_iou, 4),
                "bbox_xyxy": f"{x1},{y1},{x2},{y2}",
                "width": x2 - x1,
                "height": y2 - y1,
            })

    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "patch_file",
                "source_frame",
                "annotated_role",
                "yolo_conf",
                "gt_iou",
                "bbox_xyxy",
                "width",
                "height",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    total_saved = sum(saved_counts.values())
    logger.info(
        "Saved %d reference player patches to %s (player=%d, active_player=%d)",
        total_saved,
        OUT_PLAYER_DIR,
        saved_counts[0],
        saved_counts[1],
    )
    logger.info("Manifest written to %s", MANIFEST_PATH)


if __name__ == "__main__":
    main()
