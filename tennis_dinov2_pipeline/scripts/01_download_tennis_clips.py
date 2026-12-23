"""Download >= 50 on-court tennis match clips (30-40s each) from YouTube via yt-dlp.

Each candidate clip is downloaded as a 35-second segment from full-match or
tournament highlight videos, then verified with OpenCV + YOLOv11n (`yolo11n.pt`)
plus a court-surface check so only genuine on-court tennis clips are kept.
"""

from __future__ import annotations

import csv
import logging
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Set, Tuple

import cv2
import numpy as np
import static_ffmpeg
import yt_dlp
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

PIPELINE_DIR = Path(r"D:\real_video_project\tennis_dinov2_pipeline")
CLIPS_DIR = PIPELINE_DIR / "clips"
TMP_DIR = PIPELINE_DIR / "tmp_downloads"
MANIFEST_PATH = PIPELINE_DIR / "clips_manifest.csv"
YOLO_WEIGHTS = PIPELINE_DIR / "yolo11n.pt"

TARGET_CLIPS = 50
CLIP_DURATION_SEC = 35
MAX_CLIPS_PER_VIDEO = 2

SEARCH_QUERIES = [
    "US Open tennis match highlights",
    "Wimbledon tennis match highlights",
    "Australian Open tennis match highlights",
    "Roland Garros tennis match highlights",
    "ATP Masters 1000 tennis highlights",
    "WTA tennis match highlights",
    "ATP Tour tennis full match",
    "Davis Cup tennis match highlights",
    "United Cup tennis match highlights",
    "ATP Finals tennis highlights",
    "Indian Wells tennis highlights",
    "Miami Open tennis highlights",
    "Monte Carlo tennis highlights",
    "Madrid Open tennis highlights",
    "Italian Open Rome tennis highlights",
]

EXCLUDED_KEYWORDS = (
    "interview",
    "press conference",
    "podcast",
    "vlog",
    "tutorial",
    "lesson",
    "drill",
    "tips",
    "workout",
    "warm up",
    "warmup",
    "practice",
    "reaction",
    "documentary",
    "street",
    "table tennis",
    "ping pong",
    "pickleball",
    "padel",
    "golf",
    "mario",
    "wii",
    "top spin",
    "ps5",
    "xbox",
    "gameplay",
    "animation",
    "unboxing",
    "review",
    "ceremony",
    "trophy",
    "speech",
    "#shorts",
    "shorts",
    "breakdown",
    "analysis",
    "doubles",
    "trick shot",
    "one point slam",
    "compilation",
    "best of",
    "top 10",
    "top 5",
)


def ensure_ffmpeg_exe() -> Path:
    """Ensure both `ffmpeg.exe` and `ffprobe.exe` exist in the venv Scripts directory."""
    scripts_dir = Path(r"D:\real_video_project\.venv_yolo\Scripts")
    scripts_ffmpeg = scripts_dir / "ffmpeg.exe"
    scripts_ffprobe = scripts_dir / "ffprobe.exe"
    ff_src, fp_src = static_ffmpeg.run.get_or_fetch_platform_executables_else_raise()
    shutil.copy2(ff_src, scripts_ffmpeg)
    shutil.copy2(fp_src, scripts_ffprobe)
    os.environ["PATH"] = f"{scripts_dir}{os.pathsep}{os.environ.get('PATH', '')}"
    logger.info("Configured ffmpeg and ffprobe in %s", scripts_dir)
    return scripts_ffmpeg


def is_valid_match_title(title: str, duration: float | None) -> bool:
    """Filter for 1v1 singles tennis match videos long enough for 35s mid-match cuts."""
    if not title or duration is None:
        return False
    if duration < 140 or duration > 18000:
        return False
    lower = title.lower()
    if any(bad in lower for bad in EXCLUDED_KEYWORDS):
        return False
    # Require explicit 1v1 matchup ("vs" or " v ") and avoid team/doubles slash notation ("/")
    has_vs = (" vs " in lower) or (" vs. " in lower) or (" v " in lower)
    if not has_vs or "/" in lower:
        return False
    return True


def search_candidate_videos(
    max_per_query: int = 12, queries: List[str] | None = None
) -> List[Dict[str, object]]:
    """Use yt-dlp flat search across queries to collect unique match video candidates."""
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "skip_download": True,
        "ignoreerrors": True,
    }
    candidates: List[Dict[str, object]] = []
    seen_ids: Set[str] = set()

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        for query in (queries or SEARCH_QUERIES):
            logger.info("[Search] %s", query)
            try:
                info = ydl.extract_info(f"ytsearch{max_per_query}:{query}", download=False)
            except Exception as exc:
                logger.warning("[Search] failed for %r: %s", query, exc)
                continue
            entries = (info or {}).get("entries") or []
            for entry in entries:
                if not entry:
                    continue
                vid = entry.get("id")
                title = entry.get("title") or ""
                duration = entry.get("duration")
                if not vid or vid in seen_ids:
                    continue
                if not is_valid_match_title(title, duration):
                    continue
                seen_ids.add(vid)
                candidates.append({
                    "video_id": vid,
                    "title": title,
                    "duration": float(duration),
                    "url": f"https://www.youtube.com/watch?v={vid}",
                })
    logger.info("Collected %d unique match video candidates", len(candidates))
    return candidates


def compute_segments(duration: float) -> List[Tuple[int, int]]:
    """Choose up to 2 non-overlapping 35s mid-video segments avoiding intro/outro."""
    segments: List[Tuple[int, int]] = []
    usable_end = max(0, int(duration) - 25)
    # Candidate start offsets in seconds
    starts = [45, 115, 200]
    for st in starts:
        en = st + CLIP_DURATION_SEC
        if en <= usable_end:
            segments.append((st, en))
        if len(segments) >= MAX_CLIPS_PER_VIDEO:
            break
    return segments


def has_court_surface(frame_bgr: np.ndarray) -> bool:
    """Heuristic check for green/blue hard/grass or clay court colors in central ROI."""
    h, w = frame_bgr.shape[:2]
    roi = frame_bgr[int(h * 0.20) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    hue = hsv[:, :, 0]

    # Blue court (90..130), green court (35..89), or clay court (5..22) with decent saturation
    valid_sv = (sat >= 35) & (val >= 40)
    court_mask = valid_sv & (((hue >= 35) & (hue <= 130)) | ((hue >= 5) & (hue <= 22)))
    ratio = float(court_mask.mean())
    return ratio >= 0.25


def verify_court_clip(
    clip_path: Path,
    yolo_model: YOLO,
    min_dur: float = 25.0,
    max_dur: float = 45.0,
    yolo_device: str | None = None,
) -> Tuple[bool, Dict[str, object]]:
    """Verify clip duration, readability, court surface, and person detections."""
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return False, {"reason": "unreadable"}

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_s = total_frames / fps if fps > 0 else 0.0

    if total_frames < 100 or duration_s < min_dur or duration_s > max_dur:
        cap.release()
        return False, {"reason": f"bad_duration_{duration_s:.1f}s"}

    sample_indices = np.linspace(int(total_frames * 0.1), int(total_frames * 0.9), 6, dtype=int)
    court_ok_frames = 0
    person_ok_frames = 0

    for fidx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        if has_court_surface(frame):
            court_ok_frames += 1
        # COCO classes: 0=person, 38=tennis racket
        res = yolo_model.predict(
            frame, classes=[0, 38], conf=0.25, device=yolo_device, verbose=False
        )
        n_persons = 0
        if res and res[0].boxes is not None:
            cls_ids = res[0].boxes.cls.cpu().numpy().astype(int)
            n_persons = int((cls_ids == 0).sum())
        if n_persons >= 2:
            person_ok_frames += 1

    cap.release()
    passed = court_ok_frames >= 4 and person_ok_frames >= 3
    return passed, {
        "duration_s": round(duration_s, 2),
        "fps": round(fps, 2),
        "resolution": f"{width}x{height}",
        "court_frames": court_ok_frames,
        "person_frames": person_ok_frames,
    }


def download_segment(
    url: str,
    start_s: int,
    end_s: int,
    out_stem: Path,
    ffmpeg_exe: Path,
) -> Path | None:
    """Download a single 35s segment with yt-dlp and return the output mp4 path."""
    for stale in out_stem.parent.glob(f"{out_stem.name}*"):
        stale.unlink(missing_ok=True)

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "format": "bestvideo[height<=480][ext=mp4]/best[height<=480][ext=mp4]/best[height<=480]/best",
        "merge_output_format": "mp4",
        "outtmpl": f"{out_stem}.%(ext)s",
        "ffmpeg_location": str(ffmpeg_exe.parent),
        "download_ranges": yt_dlp.utils.download_range_func(None, [(start_s, end_s)]),
        "force_keyframes_at_cuts": True,
        "retries": 2,
        "socket_timeout": 20,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
    except Exception as exc:
        logger.warning("[Download] error for %s (%d-%d): %s", url, start_s, end_s, exc)
        return None

    mp4_path = out_stem.with_suffix(".mp4")
    if mp4_path.exists() and mp4_path.stat().st_size > 100_000:
        return mp4_path
    candidates = list(out_stem.parent.glob(f"{out_stem.name}.*"))
    return candidates[0] if candidates else None


def main() -> None:
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    ffmpeg_exe = ensure_ffmpeg_exe()
    yolo_model = YOLO(str(YOLO_WEIGHTS) if YOLO_WEIGHTS.exists() else "yolo11n.pt")
    if not YOLO_WEIGHTS.exists():
        # Save downloaded weight copy inside pipeline folder for clarity
        local_default = Path("yolo11n.pt")
        if local_default.exists():
            shutil.copy2(local_default, YOLO_WEIGHTS)

    existing_clips = sorted(CLIPS_DIR.glob("*.mp4"))
    manifest_rows: List[Dict[str, object]] = []
    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            manifest_rows = list(csv.DictReader(f))

    used_keys: Set[str] = {
        f"{row.get('video_id', '')}_{row.get('section', '')}" for row in manifest_rows
    }
    clip_counter = len(existing_clips)
    logger.info("Existing verified clips: %d / target %d", clip_counter, TARGET_CLIPS)

    if clip_counter >= TARGET_CLIPS:
        logger.info("Target already met (%d clips). Nothing to download.", clip_counter)
        return

    candidates = search_candidate_videos(max_per_query=12)
    start_ts = time.time()

    tasks: List[Tuple[str, str, str, int, int]] = []
    for cand in candidates:
        vid = str(cand["video_id"])
        url = str(cand["url"])
        title = str(cand["title"])
        for st, en in compute_segments(float(cand["duration"])):
            key = f"{vid}_{st}-{en}"
            if key not in used_keys:
                tasks.append((vid, url, title, st, en))

    lock = threading.Lock()
    stop_event = threading.Event()

    def process_task(task: Tuple[str, str, str, int, int]) -> None:
        nonlocal clip_counter
        if stop_event.is_set():
            return
        vid, url, title, st, en = task
        sec_str = f"{st}-{en}"
        tmp_stem = TMP_DIR / f"tmp_{vid}_{st}_{en}"
        dl_path = download_segment(url, st, en, tmp_stem, ffmpeg_exe)
        if dl_path is None:
            return
        if stop_event.is_set():
            dl_path.unlink(missing_ok=True)
            return

        with lock:
            if clip_counter >= TARGET_CLIPS:
                stop_event.set()
                dl_path.unlink(missing_ok=True)
                return

            ok, info = verify_court_clip(dl_path, yolo_model)
            if not ok:
                logger.info(
                    "[Reject] %s (%s) failed verification: %s | %s",
                    vid,
                    sec_str,
                    info,
                    title[:60],
                )
                dl_path.unlink(missing_ok=True)
                return

            clip_counter += 1
            final_name = f"tennis_{clip_counter:03d}_{vid}_{st}s_{en}s.mp4"
            final_path = CLIPS_DIR / final_name
            shutil.move(str(dl_path), str(final_path))
            used_keys.add(f"{vid}_{sec_str}")

            manifest_rows.append({
                "clip_name": final_name,
                "video_id": vid,
                "title": title,
                "url": url,
                "section": sec_str,
                "duration_s": info["duration_s"],
                "fps": info["fps"],
                "resolution": info["resolution"],
                "court_frames": info["court_frames"],
                "person_frames": info["person_frames"],
            })

            with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "clip_name",
                        "video_id",
                        "title",
                        "url",
                        "section",
                        "duration_s",
                        "fps",
                        "resolution",
                        "court_frames",
                        "person_frames",
                    ],
                )
                writer.writeheader()
                writer.writerows(manifest_rows)

            logger.info(
                "[Verified %d/%d] %s (%ss, %s, court=%s/6, person=%s/6) elapsed=%.0fs",
                clip_counter,
                TARGET_CLIPS,
                final_name,
                info["duration_s"],
                info["resolution"],
                info["court_frames"],
                info["person_frames"],
                time.time() - start_ts,
            )
            if clip_counter >= TARGET_CLIPS:
                stop_event.set()

    # Submit batches of download tasks to 4 parallel workers
    with ThreadPoolExecutor(max_workers=4) as executor:
        batch_size = 20
        for start_i in range(0, len(tasks), batch_size):
            if stop_event.is_set() or clip_counter >= TARGET_CLIPS:
                break
            batch = tasks[start_i : start_i + batch_size]
            futures = [executor.submit(process_task, t) for t in batch]
            for fut in as_completed(futures):
                fut.result()

    shutil.rmtree(TMP_DIR, ignore_errors=True)
    logger.info("Download finished: %d verified clips in %s", clip_counter, CLIPS_DIR)


if __name__ == "__main__":
    main()
