"""Download 20 additional ~1-minute (60s) 1v1 singles tennis clips from YouTube.

Strictly excludes all YouTube video IDs already present in `clips_manifest.csv`
and verifies court surface + YOLOv11n person detections for every downloaded clip.
"""

from __future__ import annotations

import csv
import importlib
import logging
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Set, Tuple

from ultralytics import YOLO

dl_base = importlib.import_module("01_download_tennis_clips")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

PIPELINE_DIR = Path(r"D:\real_video_project\tennis_dinov2_pipeline")
EXISTING_MANIFEST = PIPELINE_DIR / "clips_manifest.csv"
OUT_DIR = PIPELINE_DIR / "extra_singles_20"
TMP_DIR = PIPELINE_DIR / "tmp_downloads_extra20"
MANIFEST_PATH = PIPELINE_DIR / "extra_singles_20_manifest.csv"
YOLO_WEIGHTS = PIPELINE_DIR / "yolo11n.pt"

TARGET_CLIPS = 20
CLIP_DURATION_SEC = 60

EXTRA_SEARCH_QUERIES = [
    "ATP Masters 1000 tennis highlights",
    "WTA tennis match highlights",
    "Indian Wells tennis match highlights",
    "Miami Open tennis match highlights",
    "Cincinnati Open tennis highlights",
    "Canadian Open tennis highlights",
    "Shanghai Masters tennis highlights",
    "Paris Masters tennis highlights",
    "ATP Finals tennis highlights",
    "WTA Finals tennis highlights",
    "Roland Garros tennis match highlights",
    "Monte Carlo tennis match highlights",
    "Madrid Open tennis match highlights",
    "Italian Open Rome tennis highlights",
    "US Open tennis singles highlights",
    "Australian Open tennis singles highlights",
]


def load_excluded_video_ids() -> Set[str]:
    """Return all video_ids already downloaded in the 50-clip corpus."""
    if not EXISTING_MANIFEST.exists():
        return set()
    with open(EXISTING_MANIFEST, "r", encoding="utf-8") as f:
        return {row["video_id"] for row in csv.DictReader(f) if row.get("video_id")}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    ffmpeg_exe = dl_base.ensure_ffmpeg_exe()
    yolo_model = YOLO(str(YOLO_WEIGHTS) if YOLO_WEIGHTS.exists() else "yolo11n.pt")

    excluded_ids = load_excluded_video_ids()
    logger.info("Excluding %d existing YouTube video_ids", len(excluded_ids))

    manifest_rows: List[Dict[str, object]] = []
    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            manifest_rows = list(csv.DictReader(f))
            excluded_ids.update(r["video_id"] for r in manifest_rows if r.get("video_id"))

    clip_counter = len(list(OUT_DIR.glob("*.mp4")))
    logger.info("Existing extra clips: %d / target %d", clip_counter, TARGET_CLIPS)
    if clip_counter >= TARGET_CLIPS:
        return

    candidates = dl_base.search_candidate_videos(max_per_query=15, queries=EXTRA_SEARCH_QUERIES)
    fresh_candidates = [
        c for c in candidates
        if str(c["video_id"]) not in excluded_ids and float(c["duration"]) >= 170.0
    ]
    logger.info("Fresh unseen 1v1 singles candidates (>=170s): %d", len(fresh_candidates))

    tasks: List[Tuple[str, str, str, int, int]] = []
    for cand in fresh_candidates:
        vid = str(cand["video_id"])
        url = str(cand["url"])
        title = str(cand["title"])
        st = 45
        en = st + CLIP_DURATION_SEC
        if en <= int(float(cand["duration"])) - 20:
            tasks.append((vid, url, title, st, en))

    lock = threading.Lock()
    stop_event = threading.Event()
    start_ts = time.time()

    def process_task(task: Tuple[str, str, str, int, int]) -> None:
        nonlocal clip_counter
        if stop_event.is_set():
            return
        vid, url, title, st, en = task
        tmp_stem = TMP_DIR / f"tmp_{vid}_{st}_{en}"
        dl_path = dl_base.download_segment(url, st, en, tmp_stem, ffmpeg_exe)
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

            ok, info = dl_base.verify_court_clip(dl_path, yolo_model, min_dur=50.0, max_dur=70.0)
            if not ok:
                logger.info("[Reject] %s failed verification: %s | %s", vid, info, title[:60])
                dl_path.unlink(missing_ok=True)
                return

            clip_counter += 1
            final_name = f"extra_{clip_counter:03d}_{vid}_{st}s_{en}s.mp4"
            final_path = OUT_DIR / final_name
            shutil.move(str(dl_path), str(final_path))
            excluded_ids.add(vid)

            manifest_rows.append({
                "clip_name": final_name,
                "video_id": vid,
                "title": title,
                "url": url,
                "section": f"{st}-{en}",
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

    with ThreadPoolExecutor(max_workers=4) as executor:
        batch_size = 16
        for start_i in range(0, len(tasks), batch_size):
            if stop_event.is_set() or clip_counter >= TARGET_CLIPS:
                break
            batch = tasks[start_i : start_i + batch_size]
            futures = [executor.submit(process_task, t) for t in batch]
            for fut in as_completed(futures):
                fut.result()

    shutil.rmtree(TMP_DIR, ignore_errors=True)
    logger.info("Extra 20 download finished: %d verified 1-min clips in %s", clip_counter, OUT_DIR)


if __name__ == "__main__":
    main()
