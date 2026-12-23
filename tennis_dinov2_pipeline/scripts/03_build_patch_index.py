"""Build a YOLOv11-person + DINOv2 patch embedding index across all tennis clips.

Adapted from `041-build-clip-frame-index.py`:
- Walks every `.mp4` clip in `CONFIG.clips_dir`.
- Samples frames at `CONFIG.sample_fps` (default 2.0 fps).
- Runs base YOLOv11n (`yolo11n.pt`, COCO class 0 = person) on each sampled frame.
- Crops each detected person patch and embeds it with frozen DINOv2 (`facebook/dinov2-small`).
- Saves `embeddings.npy`, `metadata.jsonl`, and `build_config.json`.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from ultralytics import YOLO

from embedder_utils import PatchEmbedder, get_device

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class Config:
    clips_dir: Path
    index_dir: Path
    yolo_weights: Path
    embed_model_name: str = "facebook/dinov2-small"
    sample_fps: float = 2.0
    resize_to: int = 224
    yolo_conf: float = 0.25
    min_box_size: int = 12
    batch_size: int = 32
    checkpoint_every_clips: int = 10

    def replace(self, **kwargs) -> "Config":
        return replace(self, **kwargs)


PIPELINE_DIR = Path(r"D:\real_video_project\tennis_dinov2_pipeline")
CONFIG = Config(
    clips_dir=PIPELINE_DIR / "clips",
    index_dir=PIPELINE_DIR / "index",
    yolo_weights=PIPELINE_DIR / "yolo11n.pt",
)


def main() -> None:
    device = get_device()
    CONFIG.index_dir.mkdir(parents=True, exist_ok=True)
    clip_paths = sorted(CONFIG.clips_dir.glob("*.mp4"))
    assert clip_paths, f"No .mp4 files found in {CONFIG.clips_dir}"

    logger.info(
        "Inputs: %d clips in %s, sample_fps=%s, device=%s",
        len(clip_paths),
        CONFIG.clips_dir,
        CONFIG.sample_fps,
        device,
    )

    yolo_model = YOLO(str(CONFIG.yolo_weights) if CONFIG.yolo_weights.exists() else "yolo11n.pt")
    embedder = PatchEmbedder(CONFIG.embed_model_name, device, CONFIG.resize_to)
    logger.info("[Models] YOLOv11n + %s ready on %s", CONFIG.embed_model_name, device)

    emb_path = CONFIG.index_dir / "embeddings.npy"
    meta_path = CONFIG.index_dir / "metadata.jsonl"

    all_embeddings: List[np.ndarray] = []
    patch_idx = 0
    sampled_frames_total = 0
    start_time = time.time()

    with open(meta_path, "w", encoding="utf-8") as meta_file:
        for ci, clip_path in enumerate(clip_paths):
            cap = cv2.VideoCapture(str(clip_path))
            if not cap.isOpened():
                logger.warning("[Skip] could not open %s", clip_path)
                continue

            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            stride = max(1, round(fps / CONFIG.sample_fps))

            frame_idx = 0
            while frame_idx < total_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % stride == 0:
                    sampled_frames_total += 1
                    img_h, img_w = frame.shape[:2]
                    results = yolo_model.predict(
                        frame, classes=[0], conf=CONFIG.yolo_conf, verbose=False
                    )
                    crops: List[np.ndarray] = []
                    crop_meta: List[Dict[str, object]] = []
                    if results and results[0].boxes is not None:
                        for det_i, box in enumerate(results[0].boxes):
                            xyxy = box.xyxy[0].cpu().numpy().astype(int)
                            x1 = max(0, int(xyxy[0]))
                            y1 = max(0, int(xyxy[1]))
                            x2 = min(img_w, int(xyxy[2]))
                            y2 = min(img_h, int(xyxy[3]))
                            if (x2 - x1) < CONFIG.min_box_size or (y2 - y1) < CONFIG.min_box_size:
                                continue
                            crop = frame[y1:y2, x1:x2]
                            if crop.size == 0:
                                continue
                            crops.append(crop)
                            crop_meta.append({
                                "video": clip_path.stem,
                                "video_path": str(clip_path),
                                "frame_idx": frame_idx,
                                "timestamp": round(frame_idx / fps, 3),
                                "det_idx": det_i,
                                "bbox_xyxy": [x1, y1, x2, y2],
                                "yolo_conf": round(float(box.conf[0].cpu().item()), 4),
                            })

                    if crops:
                        vecs = embedder.embed_batch(crops, batch_size=CONFIG.batch_size)
                        for vec, meta_row in zip(vecs, crop_meta):
                            all_embeddings.append(vec)
                            meta_row["embedding_idx"] = patch_idx
                            meta_file.write(json.dumps(meta_row) + "\n")
                            patch_idx += 1

                frame_idx += 1

            cap.release()
            meta_file.flush()

            if ((ci + 1) % CONFIG.checkpoint_every_clips == 0 or (ci + 1) == len(clip_paths)) and all_embeddings:
                np.save(emb_path, np.stack(all_embeddings))
                logger.info(
                    "[Progress] %d/%d clips, %d sampled frames, %d person patches embedded, elapsed=%.0fs",
                    ci + 1,
                    len(clip_paths),
                    sampled_frames_total,
                    patch_idx,
                    time.time() - start_time,
                )

    assert patch_idx > 0, "No person patches were embedded -- check clips_dir and yolo_conf"

    build_config = {
        "clips_dir": str(CONFIG.clips_dir),
        "index_dir": str(CONFIG.index_dir),
        "yolo_weights": str(CONFIG.yolo_weights),
        "embed_model_name": CONFIG.embed_model_name,
        "sample_fps": CONFIG.sample_fps,
        "resize_to": CONFIG.resize_to,
        "yolo_conf": CONFIG.yolo_conf,
        "device_used": device,
        "sampled_frames": sampled_frames_total,
        "index_rows": patch_idx,
        "index_videos": len(clip_paths),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    build_config_path = CONFIG.index_dir / "build_config.json"
    build_config_path.write_text(json.dumps(build_config, indent=2), encoding="utf-8")
    logger.info(
        "Outputs: embeddings=%s (%d x %d) metadata=%s config=%s",
        emb_path,
        patch_idx,
        all_embeddings[0].shape[0],
        meta_path,
        build_config_path,
    )


if __name__ == "__main__":
    main()
