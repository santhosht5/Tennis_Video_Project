"""Organize extracted player patches into one subfolder per video (all 50 clips)
and generate a per-video summary CSV inside that folder.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

PIPELINE_DIR = Path(r"D:\real_video_project\tennis_dinov2_pipeline")
CLIPS_DIR = PIPELINE_DIR / "clips"
INDEX_META_PATH = PIPELINE_DIR / "index" / "metadata.jsonl"
REF_MANIFEST_PATH = PIPELINE_DIR / "query_patches" / "reference_manifest.csv"
RUN_DIR = PIPELINE_DIR / "runs" / "run-001"
MATCHES_PATH = RUN_DIR / "matches.csv"
PER_VIDEO_DIR = RUN_DIR / "per_video_patches"


def main() -> None:
    if PER_VIDEO_DIR.exists():
        shutil.rmtree(PER_VIDEO_DIR)
    PER_VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    clip_stems = sorted(p.stem for p in CLIPS_DIR.glob("*.mp4"))
    assert len(clip_stems) == 50, f"Expected 50 clips, found {len(clip_stems)}"

    index_meta = pd.read_json(INDEX_META_PATH, lines=True)
    ref_df = pd.read_csv(REF_MANIFEST_PATH)
    matches_df = pd.read_csv(MATCHES_PATH)
    matches_df = matches_df.merge(
        ref_df[["patch_file", "annotated_role"]],
        left_on="best_query",
        right_on="patch_file",
        how="left",
    )

    summary_rows = []
    copied_total = 0

    for video_stem in clip_stems:
        vid_dir = PER_VIDEO_DIR / video_stem
        vid_dir.mkdir(parents=True, exist_ok=True)

        idx_sub = index_meta[index_meta["video"] == video_stem]
        sampled_frames = int(idx_sub["frame_idx"].nunique())
        detected_patches = int(len(idx_sub))

        m_sub = matches_df[matches_df["video"] == video_stem]
        extracted_patches = int(len(m_sub))
        distinct_matched_frames = int(m_sub["frame_idx"].nunique())
        n_player = int((m_sub["annotated_role"] == "player").sum())
        n_active_player = int((m_sub["annotated_role"] == "active_player").sum())

        for _, row in m_sub.iterrows():
            src = Path(str(row["out_path"]))
            if src.exists():
                shutil.copy2(src, vid_dir / src.name)
                copied_total += 1

        summary_rows.append({
            "video": video_stem,
            "sampled_frames_2fps": sampled_frames,
            "detected_person_patches": detected_patches,
            "extracted_player_patches": extracted_patches,
            "distinct_matched_frames": distinct_matched_frames,
            "player_role_patches": n_player,
            "active_player_role_patches": n_active_player,
            "folder_path": str(vid_dir),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = PER_VIDEO_DIR / "per_video_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    logger.info(
        "Created %d per-video folders under %s (%d patches copied total)",
        len(clip_stems),
        PER_VIDEO_DIR,
        copied_total,
    )
    logger.info("Summary CSV written to %s", summary_csv)


if __name__ == "__main__":
    main()
