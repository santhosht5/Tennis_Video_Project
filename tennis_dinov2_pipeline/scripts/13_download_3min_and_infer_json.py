"""Download an unseen 3.5-minute (210s) 1v1 singles tennis clip, run trained yolo11s
`best.pt` on every frame, and save both master JSONs and per-frame JSON files.
"""

from __future__ import annotations

import csv
import importlib
import json
import logging
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Set

import cv2
import torch
from ultralytics import YOLO

dl_base = importlib.import_module("01_download_tennis_clips")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

PIPELINE_DIR = Path(r"D:\real_video_project\tennis_dinov2_pipeline")
MANIFEST_50 = PIPELINE_DIR / "clips_manifest.csv"
MANIFEST_20 = PIPELINE_DIR / "extra_singles_20_manifest.csv"
BEST_WEIGHTS = PIPELINE_DIR / "runs" / "yolo11s_tennis_player" / "weights" / "best.pt"
YOLO11N_WEIGHTS = PIPELINE_DIR / "yolo11n.pt"
FFMPEG_EXE = Path(r"D:\real_video_project\.venv_yolo\Scripts\ffmpeg.exe")

OUT_DIR = PIPELINE_DIR / "test_3min"
TMP_DIR = OUT_DIR / "tmp"

CLIP_START_SEC = 45
CLIP_DURATION_SEC = 210  # 3.5 minutes (between 3 and 4 minutes)

QUERIES = [
    "ATP Masters 1000 tennis match highlights",
    "US Open tennis match highlights",
    "Australian Open tennis match highlights",
    "WTA tennis match highlights",
    "Roland Garros tennis match highlights",
]


def load_all_existing_ids() -> Set[str]:
    ids: Set[str] = set()
    for mf in (MANIFEST_50, MANIFEST_20):
        if mf.exists():
            with open(mf, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row.get("video_id"):
                        ids.add(row["video_id"])
    return ids


def ensure_h264_mp4(src_path: Path, dst_path: Path) -> None:
    """Re-encode downloaded segment to standard H.264 MP4 for browser compatibility."""
    cmd = [
        str(FFMPEG_EXE),
        "-y",
        "-i",
        str(src_path),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dst_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def download_unseen_3min_clip() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    existing_mp4s = sorted(OUT_DIR.glob("test_3min_*.mp4"))
    if existing_mp4s:
        logger.info("Using existing 3-min clip: %s", existing_mp4s[0])
        return existing_mp4s[0]

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = dl_base.ensure_ffmpeg_exe()
    verify_yolo = YOLO(str(YOLO11N_WEIGHTS) if YOLO11N_WEIGHTS.exists() else "yolo11n.pt")

    excluded_ids = load_all_existing_ids()
    logger.info("Excluding %d existing video_ids", len(excluded_ids))

    # Reuse already-downloaded valid temp clip if present
    tmp_existing = sorted(TMP_DIR.glob("tmp_*_45_255.mp4"))
    for dl_path in tmp_existing:
        vid = dl_path.stem.split("_")[1]
        final_mp4 = OUT_DIR / f"test_3min_{vid}_45s_255s.mp4"
        ensure_h264_mp4(dl_path, final_mp4)
        ok, info = dl_base.verify_court_clip(
            final_mp4, verify_yolo, min_dur=175.0, max_dur=245.0, yolo_device="cpu"
        )
        if ok:
            dl_path.unlink(missing_ok=True)
            shutil.rmtree(TMP_DIR, ignore_errors=True)
            meta = {"clip_name": final_mp4.name, "video_id": vid, "section": "45-255", **info}
            (OUT_DIR / "clip_info.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            logger.info("Reused & verified 3.5-min clip: %s (%s)", final_mp4.name, info)
            return final_mp4
        final_mp4.unlink(missing_ok=True)
        dl_path.unlink(missing_ok=True)

    candidates = dl_base.search_candidate_videos(max_per_query=15, queries=QUERIES)
    min_video_dur = CLIP_START_SEC + CLIP_DURATION_SEC + 25  # >= 280s

    for cand in candidates:
        vid = str(cand["video_id"])
        dur = float(cand["duration"])
        title = str(cand["title"])
        if vid in excluded_ids or dur < min_video_dur:
            continue

        st = CLIP_START_SEC
        en = st + CLIP_DURATION_SEC
        tmp_stem = TMP_DIR / f"tmp_{vid}_{st}_{en}"
        dl_path = dl_base.download_segment(str(cand["url"]), st, en, tmp_stem, ffmpeg_exe)
        if dl_path is None:
            continue

        final_mp4 = OUT_DIR / f"test_3min_{vid}_{st}s_{en}s.mp4"
        ensure_h264_mp4(dl_path, final_mp4)
        dl_path.unlink(missing_ok=True)

        ok, info = dl_base.verify_court_clip(
            final_mp4, verify_yolo, min_dur=175.0, max_dur=245.0, yolo_device="cpu"
        )
        if not ok:
            logger.info("[Reject] %s failed court check (%s) | %s", vid, info, title[:60])
            final_mp4.unlink(missing_ok=True)
            continue

        shutil.rmtree(TMP_DIR, ignore_errors=True)

        meta = {
            "clip_name": final_mp4.name,
            "video_id": vid,
            "title": title,
            "url": cand["url"],
            "section": f"{st}-{en}",
            **info,
        }
        (OUT_DIR / "clip_info.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        logger.info("Downloaded & verified 3.5-min clip: %s (%s)", final_mp4.name, info)
        return final_mp4

    raise RuntimeError("Could not find/download a valid 3-4 minute singles clip")


def _extract_boxes_from_result(res_item, width: int, height: int) -> List[Dict[str, object]]:
    boxes_25: List[Dict[str, object]] = []
    if res_item.boxes is None:
        return boxes_25
    for box in res_item.boxes:
        xyxy = box.xyxy[0].cpu().numpy().astype(int)
        x1, y1 = max(0, int(xyxy[0])), max(0, int(xyxy[1]))
        x2, y2 = min(width, int(xyxy[2])), min(height, int(xyxy[3]))
        if (x2 - x1) < 8 or (y2 - y1) < 8:
            continue
        conf = round(float(box.conf[0].cpu().item()), 4)
        boxes_25.append({
            "class_id": 0,
            "class_name": "player",
            "confidence": conf,
            "bbox_xyxy": [x1, y1, x2, y2],
            "bbox_norm": [
                round(x1 / width, 5),
                round(y1 / height, 5),
                round(x2 / width, 5),
                round(y2 / height, 5),
            ],
        })
    boxes_25.sort(key=lambda b: float(b["confidence"]), reverse=True)
    return boxes_25


def export_yolo_jsons(video_path: Path) -> None:
    assert BEST_WEIGHTS.exists(), f"Missing trained weights: {BEST_WEIGHTS}"
    if torch.cuda.is_available():
        # Avoid Windows WDDM cuDNN workspace allocation failures on 4GB GPUs
        torch.backends.cudnn.enabled = False
        device = "0"
        batch_size = 4
    else:
        device = "cpu"
        batch_size = 8
    model = YOLO(str(BEST_WEIGHTS))

    per_frame_dir = OUT_DIR / "per_frame_json"
    if per_frame_dir.exists():
        shutil.rmtree(per_frame_dir)
    per_frame_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), f"Failed to open {video_path}"
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    logger.info(
        "Running yolo11s best.pt on %s (%d frames, %.2f fps, %dx%d) on device=%s batch=%d",
        video_path.name,
        total_frames,
        fps,
        width,
        height,
        device,
        batch_size,
    )

    frames_all: List[Dict[str, object]] = []
    frames_conf50: List[Dict[str, object]] = []
    start_t = time.time()
    frame_idx = 0
    total_boxes_25 = 0
    total_boxes_50 = 0

    def _run_batch(batch_frames: List) -> List:
        nonlocal device
        try:
            return model.predict(
                batch_frames, imgsz=640, batch=len(batch_frames), conf=0.25, device=device, verbose=False
            )
        except Exception as exc:
            if device != "cpu":
                logger.warning("GPU predict failed (%s); falling back to CPU", exc)
                torch.cuda.empty_cache()
                device = "cpu"
                return model.predict(
                    batch_frames, imgsz=640, batch=len(batch_frames), conf=0.25, device="cpu", verbose=False
                )
            raise

    def _record_batch(batch_frames: List) -> None:
        nonlocal frame_idx, total_boxes_25, total_boxes_50
        results = _run_batch(batch_frames)
        for res_item in results:
            boxes_25 = _extract_boxes_from_result(res_item, width, height)
            boxes_50 = [b for b in boxes_25 if float(b["confidence"]) >= 0.50][:2]
            total_boxes_25 += len(boxes_25)
            total_boxes_50 += len(boxes_50)

            ts = round(frame_idx / fps, 3)
            frames_all.append({"frame_idx": frame_idx, "timestamp": ts, "boxes": boxes_25})
            frames_conf50.append({"frame_idx": frame_idx, "timestamp": ts, "boxes": boxes_50})

            (per_frame_dir / f"frame_{frame_idx:06d}.json").write_text(
                json.dumps(
                    {
                        "video_name": video_path.name,
                        "frame_idx": frame_idx,
                        "timestamp": ts,
                        "width": width,
                        "height": height,
                        "boxes": boxes_25,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            frame_idx += 1
            if frame_idx % 1000 == 0:
                logger.info(
                    "[Progress] %d/%d frames inferred (boxes@0.25=%d, boxes@0.50_top2=%d) elapsed=%.1fs",
                    frame_idx,
                    total_frames,
                    total_boxes_25,
                    total_boxes_50,
                    time.time() - start_t,
                )

    batch_buf: List = []
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        batch_buf.append(frame)
        if len(batch_buf) >= batch_size:
            _record_batch(batch_buf)
            batch_buf.clear()
    if batch_buf:
        _record_batch(batch_buf)
        batch_buf.clear()

    cap.release()

    base_meta = {
        "video_name": video_path.name,
        "video_path": str(video_path),
        "fps": round(fps, 3),
        "width": width,
        "height": height,
        "total_frames": frame_idx,
        "model_weights": str(BEST_WEIGHTS),
    }

    master_25 = OUT_DIR / f"{video_path.stem}_detections_conf025.json"
    master_25.write_text(
        json.dumps({**base_meta, "conf_threshold": 0.25, "top_k": None, "frames": frames_all}),
        encoding="utf-8",
    )

    master_50 = OUT_DIR / f"{video_path.stem}_detections_conf050_top2.json"
    master_50.write_text(
        json.dumps({**base_meta, "conf_threshold": 0.50, "top_k": 2, "frames": frames_conf50}),
        encoding="utf-8",
    )

    logger.info(
        "JSON export complete (%d frames in %.1fs): %s, %s, and %d files in %s",
        frame_idx,
        time.time() - start_t,
        master_25.name,
        master_50.name,
        frame_idx,
        per_frame_dir,
    )


def main() -> None:
    video_path = download_unseen_3min_clip()
    export_yolo_jsons(video_path)


if __name__ == "__main__":
    main()
