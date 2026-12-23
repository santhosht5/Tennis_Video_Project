"""Render a temporally smoothed player overlay video using YOLOv11n + DINOv2TopHead.

Processes every frame of an unseen 1-minute singles clip:
1. Detects `person` bounding boxes with YOLOv11n (`yolo11n.pt`, `imgsz=960`).
2. Classifies every person crop with frozen `facebook/dinov2-small` + trained
   `dinov2_player_head.pt` (Epoch 9).
3. Keeps up to the top 2 boxes with `p_player >= 0.22`.
4. Applies scene-cut-aware temporal track persistence + EMA box smoothing:
   - Matches detected players to existing court tracks (max 2 slots).
   - Smooths box coordinates (`EMA alpha=0.65`) to eliminate jitter.
   - Holds a player's bounding box across YOLO/classifier flicker gaps
     (up to `MAX_HOLD_FRAMES=30` frames within the same camera shot) until
     the next detection arrives, and resets tracks on camera scene cuts.
5. Transcodes to H.264 `.mp4` and copies to Desktop.
"""

from __future__ import annotations

import logging
import math
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from embedder_utils import DINOv2TopHead, PatchEmbedder, get_device

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

PIPELINE_DIR = Path(r"D:\real_video_project\tennis_dinov2_pipeline")
DEFAULT_VIDEO = PIPELINE_DIR / "extra_singles_20" / "extra_001_HyszCvj2v54_45s_105s.mp4"
CKPT_PATH = PIPELINE_DIR / "models" / "dinov2_player_head.pt"
YOLO_WEIGHTS = PIPELINE_DIR / "yolo11x.pt"
OUT_DIR = PIPELINE_DIR / "runs" / "overlay_videos"
FFMPEG_EXE = Path(r"D:\real_video_project\.venv_yolo\Scripts\ffmpeg.exe")
DESKTOP_OUT = Path(r"C:\Users\santh\Downloads\tennis_player_pipeline\extra_001_player_overlay.mp4")

PLAYER_PROB_THRESHOLD = 0.22
TOP_K_PLAYERS = 2
YOLO_CONF = 0.18
YOLO_IMGSZ = 960

MAX_HOLD_FRAMES = 30
MAX_MATCH_DIST_PX = 140.0
EMA_ALPHA = 0.65
SCENE_CUT_MAD_THRESHOLD = 22.0


@dataclass
class PlayerTrack:
    """Tracked on-court player state for flicker-free bounding boxes."""

    bbox: Tuple[float, float, float, float]
    prob: float
    missed: int = 0

    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    def int_bbox(self) -> Tuple[int, int, int, int]:
        return tuple(int(round(v)) for v in self.bbox)  # type: ignore[return-value]


def box_center_dist(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax, ay = (a[0] + a[2]) * 0.5, (a[1] + a[3]) * 0.5
    bx, by = (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5
    return math.hypot(ax - bx, ay - by)


def update_tracks(
    tracks: List[PlayerTrack],
    detections: List[Tuple[Tuple[int, int, int, int], float]],
) -> List[PlayerTrack]:
    """Match new detections to active player tracks and hold missed ones briefly."""
    det_boxes = [tuple(float(v) for v in d[0]) for d in detections]
    det_probs = [d[1] for d in detections]

    matched_track_idx = set()
    matched_det_idx = set()

    # Greedy nearest-center assignment between existing tracks and current detections
    pairs: List[Tuple[float, int, int]] = []
    for ti, tr in enumerate(tracks):
        for di, db in enumerate(det_boxes):
            dist = box_center_dist(tr.bbox, db)  # type: ignore[arg-type]
            if dist <= MAX_MATCH_DIST_PX:
                pairs.append((dist, ti, di))
    pairs.sort(key=lambda item: item[0])

    for _, ti, di in pairs:
        if ti in matched_track_idx or di in matched_det_idx:
            continue
        matched_track_idx.add(ti)
        matched_det_idx.add(di)
        old_b = tracks[ti].bbox
        new_b = det_boxes[di]
        smoothed = tuple(EMA_ALPHA * nb + (1.0 - EMA_ALPHA) * ob for ob, nb in zip(old_b, new_b))
        tracks[ti].bbox = smoothed  # type: ignore[assignment]
        tracks[ti].prob = det_probs[di]
        tracks[ti].missed = 0

    next_tracks: List[PlayerTrack] = []
    for ti, tr in enumerate(tracks):
        if ti in matched_track_idx:
            next_tracks.append(tr)
        else:
            tr.missed += 1
            if tr.missed <= MAX_HOLD_FRAMES:
                next_tracks.append(tr)

    # Add any unmatched detections (up to TOP_K_PLAYERS active tracks)
    for di, (db, dp) in enumerate(zip(det_boxes, det_probs)):
        if di not in matched_det_idx and len(next_tracks) < TOP_K_PLAYERS:
            next_tracks.append(PlayerTrack(bbox=db, prob=dp, missed=0))  # type: ignore[arg-type]

    return next_tracks[:TOP_K_PLAYERS]


def draw_player_box(
    frame: np.ndarray, bbox: Tuple[int, int, int, int], prob: float
) -> None:
    """Draw a green bounding box and readable label badge for a detected player."""
    x1, y1, x2, y2 = bbox
    green = (0, 230, 0)
    cv2.rectangle(frame, (x1, y1), (x2, y2), green, 2)
    label = f"player {prob:.2f}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    by1 = max(0, y1 - th - 6)
    cv2.rectangle(frame, (x1, by1), (x1 + tw + 6, y1), green, -1)
    cv2.putText(
        frame,
        label,
        (x1 + 3, max(th + 2, y1 - 3)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )


def main() -> None:
    device = get_device()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    head = DINOv2TopHead(
        in_dim=ckpt["in_dim"],
        hidden_dim=ckpt["hidden_dim"],
        dropout=ckpt["dropout"],
    ).to(device)
    head.load_state_dict(ckpt["head_state_dict"])
    head.eval()

    yolo_model = YOLO(str(YOLO_WEIGHTS) if YOLO_WEIGHTS.exists() else "yolo11x.pt")
    if not YOLO_WEIGHTS.exists() and Path("yolo11x.pt").exists():
        shutil.move("yolo11x.pt", str(YOLO_WEIGHTS))
    embedder = PatchEmbedder(ckpt["backbone_model"], device, ckpt["resize_to"])

    cap = cv2.VideoCapture(str(DEFAULT_VIDEO))
    assert cap.isOpened(), f"Could not open {DEFAULT_VIDEO}"
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    raw_mp4 = OUT_DIR / f"{DEFAULT_VIDEO.stem}__raw.mp4"
    final_mp4 = OUT_DIR / f"{DEFAULT_VIDEO.stem}__player_overlay.mp4"
    writer = cv2.VideoWriter(
        str(raw_mp4),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    logger.info(
        "Rendering smoothed overlay for %s (%d frames, %.2f fps, %dx%d) on %s",
        DEFAULT_VIDEO.name,
        total_frames,
        fps,
        width,
        height,
        device,
    )

    start_t = time.time()
    frame_idx = 0
    frames_with_2_players = 0
    frames_with_1_player = 0
    total_marked_players = 0
    held_box_draws = 0
    sample_indices = {int(total_frames * 0.25), int(total_frames * 0.50), int(total_frames * 0.75)}

    prev_small_gray: np.ndarray | None = None
    active_tracks: List[PlayerTrack] = []

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        small_gray = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
        if prev_small_gray is not None:
            mad = float(np.mean(np.abs(small_gray.astype(np.float32) - prev_small_gray.astype(np.float32))))
            if mad > SCENE_CUT_MAD_THRESHOLD:
                active_tracks = []
        prev_small_gray = small_gray

        res = yolo_model.predict(frame, classes=[0], imgsz=YOLO_IMGSZ, conf=YOLO_CONF, verbose=False)
        boxes_xyxy: List[Tuple[int, int, int, int]] = []
        crops: List[np.ndarray] = []

        if res and res[0].boxes is not None:
            for box in res[0].boxes:
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                x1, y1 = max(0, int(xyxy[0])), max(0, int(xyxy[1]))
                x2, y2 = min(width, int(xyxy[2])), min(height, int(xyxy[3]))
                if (x2 - x1) < 12 or (y2 - y1) < 12:
                    continue
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                boxes_xyxy.append((x1, y1, x2, y2))
                crops.append(crop)

        detections: List[Tuple[Tuple[int, int, int, int], float]] = []
        if crops:
            vecs = embedder.embed_batch(crops, batch_size=32)
            with torch.no_grad():
                logits = head(torch.from_numpy(vecs).to(device))
                probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

            candidates = [
                (bbox, float(p))
                for bbox, p in zip(boxes_xyxy, probs)
                if p >= PLAYER_PROB_THRESHOLD
            ]
            candidates.sort(key=lambda item: item[1], reverse=True)
            detections = candidates[:TOP_K_PLAYERS]

        active_tracks = update_tracks(active_tracks, detections)

        vis = frame.copy()
        for tr in active_tracks:
            draw_player_box(vis, tr.int_bbox(), tr.prob)
            if tr.missed > 0:
                held_box_draws += 1

        n_sel = len(active_tracks)
        total_marked_players += n_sel
        if n_sel == 2:
            frames_with_2_players += 1
        elif n_sel == 1:
            frames_with_1_player += 1

        if frame_idx in sample_indices:
            cv2.imwrite(str(OUT_DIR / f"preview_f{frame_idx:05d}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 95])

        writer.write(vis)
        frame_idx += 1
        if frame_idx % 300 == 0:
            logger.info(
                "[Progress] %d/%d frames rendered (2-player=%d, 1-player=%d, held=%d) elapsed=%.0fs",
                frame_idx,
                total_frames,
                frames_with_2_players,
                frames_with_1_player,
                held_box_draws,
                time.time() - start_t,
            )

    cap.release()
    writer.release()

    if FFMPEG_EXE.exists():
        cmd = [
            str(FFMPEG_EXE),
            "-y",
            "-i",
            str(raw_mp4),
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
            str(final_mp4),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        raw_mp4.unlink(missing_ok=True)
    else:
        shutil.move(str(raw_mp4), str(final_mp4))

    if DESKTOP_OUT.parent.exists():
        shutil.copy2(final_mp4, DESKTOP_OUT)

    logger.info(
        "Smoothed overlay ready: %s (%d frames, 2-player frames=%d, 1-player frames=%d, total boxes=%d, held=%d, elapsed=%.1fs)",
        final_mp4,
        frame_idx,
        frames_with_2_players,
        frames_with_1_player,
        total_marked_players,
        held_box_draws,
        time.time() - start_t,
    )


if __name__ == "__main__":
    main()
