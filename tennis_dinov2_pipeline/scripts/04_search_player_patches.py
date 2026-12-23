"""Search the YOLOv11+DINOv2 person patch index using stored reference player patches.

Adapted from `042-search-query-frames.py`:
- Loads `embeddings.npy` + `metadata.jsonl` from `03_build_patch_index.py`.
- Embeds reference patches under `CONFIG.query_root/<class>/*.jpg` (`player`).
- Computes cosine similarity against every detected person patch across all clips.
- Extracts every matched person bounding-box patch from the original clip and saves
  to `RUN_DIR/<class>/`, plus `matches.csv`, `class_counts.csv`,
  `threshold_sweep.csv`, `similarity_distribution.png`, and `run_config.json`.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from embedder_utils import PatchEmbedder, get_device

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class Config:
    index_dir: Path
    query_root: Path
    runs_root: Path
    sim_threshold: float = 0.74
    dedup_best_class: bool = True
    extract: bool = True
    jpeg_quality: int = 95
    embed_model_name: str = "facebook/dinov2-small"
    resize_to: int = 224

    def replace(self, **kwargs) -> "Config":
        return replace(self, **kwargs)


PIPELINE_DIR = Path(r"D:\real_video_project\tennis_dinov2_pipeline")
CONFIG = Config(
    index_dir=PIPELINE_DIR / "index",
    query_root=PIPELINE_DIR / "query_patches",
    runs_root=PIPELINE_DIR / "runs",
)


def main() -> None:
    device = get_device()
    assert CONFIG.index_dir.exists(), f"Missing index_dir {CONFIG.index_dir} -- run 03 first"
    assert CONFIG.query_root.exists(), f"Missing query_root {CONFIG.query_root} -- run 02 first"

    existing_runs = (
        sorted(int(p.name.split("-")[1]) for p in CONFIG.runs_root.glob("run-*") if p.is_dir())
        if CONFIG.runs_root.exists()
        else []
    )
    run_number = (existing_runs[-1] + 1) if existing_runs else 1
    run_dir = CONFIG.runs_root / f"run-{run_number:03d}"
    run_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Inputs: index_dir=%s query_root=%s sim_threshold=%.2f device=%s",
        CONFIG.index_dir,
        CONFIG.query_root,
        CONFIG.sim_threshold,
        device,
    )

    index_embeddings = np.load(CONFIG.index_dir / "embeddings.npy")
    index_meta = pd.read_json(CONFIG.index_dir / "metadata.jsonl", lines=True)
    assert len(index_embeddings) == len(index_meta)
    logger.info(
        "[Index] %d person patches across %d videos",
        len(index_meta),
        index_meta["video"].nunique(),
    )

    embedder = PatchEmbedder(CONFIG.embed_model_name, device, CONFIG.resize_to)

    classes = sorted(d.name for d in CONFIG.query_root.iterdir() if d.is_dir())
    assert classes, f"No class subfolders found under {CONFIG.query_root}"

    query_embeddings: Dict[str, np.ndarray] = {}
    query_filenames: Dict[str, List[str]] = {}
    for cls in classes:
        files = sorted((CONFIG.query_root / cls).glob("*.jpg"))
        imgs = []
        names = []
        for f in files:
            img = cv2.imread(str(f))
            if img is not None:
                imgs.append(img)
                names.append(f.name)
        assert imgs, f"No readable query jpgs in {CONFIG.query_root / cls}"
        query_embeddings[cls] = embedder.embed_batch(imgs)
        query_filenames[cls] = names
        logger.info("[Queries] %-20s %d reference patches", cls, len(imgs))

    n_query_patches = sum(len(v) for v in query_filenames.values())

    best_sim_per_class = np.zeros((len(index_embeddings), len(classes)), dtype=np.float32)
    best_query_per_class: List[List[str]] = [[] for _ in classes]
    for ci, cls in enumerate(classes):
        sims = index_embeddings @ query_embeddings[cls].T
        best_idx = sims.argmax(axis=1)
        best_sim_per_class[:, ci] = sims[np.arange(len(index_embeddings)), best_idx]
        best_query_per_class[ci] = [query_filenames[cls][j] for j in best_idx]

    rows: List[Dict[str, object]] = []
    for fi in range(len(index_embeddings)):
        class_hits = [
            (classes[ci], float(best_sim_per_class[fi, ci]), best_query_per_class[ci][fi])
            for ci in range(len(classes))
            if best_sim_per_class[fi, ci] >= CONFIG.sim_threshold
        ]
        if not class_hits:
            continue
        if CONFIG.dedup_best_class:
            class_hits = [max(class_hits, key=lambda h: h[1])]
        meta_row = index_meta.iloc[fi]
        for cls, sim, best_query in class_hits:
            rows.append({
                "row": fi,
                "video": meta_row["video"],
                "video_path": meta_row["video_path"],
                "frame_idx": int(meta_row["frame_idx"]),
                "timestamp": float(meta_row["timestamp"]),
                "det_idx": int(meta_row["det_idx"]),
                "bbox_xyxy": meta_row["bbox_xyxy"],
                "yolo_conf": float(meta_row["yolo_conf"]),
                "query_class": cls,
                "similarity": sim,
                "best_query": best_query,
                "out_path": "",
            })

    matches_df = pd.DataFrame(rows)
    logger.info(
        "[Search] %d matching patches at threshold %.2f",
        len(matches_df),
        CONFIG.sim_threshold,
    )

    n_extracted = 0
    if CONFIG.extract and not matches_df.empty:
        for cls in classes:
            (run_dir / cls).mkdir(parents=True, exist_ok=True)

        for video_path, group in matches_df.groupby("video_path"):
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                logger.warning("[Skip] could not open %s", video_path)
                continue
            for _, match in group.iterrows():
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(match["frame_idx"]))
                ok, frame = cap.read()
                if not ok:
                    continue
                x1, y1, x2, y2 = [int(v) for v in match["bbox_xyxy"]]
                img_h, img_w = frame.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(img_w, x2), min(img_h, y2)
                patch = frame[y1:y2, x1:x2]
                if patch.size == 0:
                    continue

                out_name = (
                    f"{match['video']}__f{int(match['frame_idx']):06d}"
                    f"__d{int(match['det_idx']):02d}__sim{match['similarity']:.3f}.jpg"
                )
                out_path = run_dir / str(match["query_class"]) / out_name
                cv2.imwrite(str(out_path), patch, [cv2.IMWRITE_JPEG_QUALITY, CONFIG.jpeg_quality])
                matches_df.loc[match.name, "out_path"] = str(out_path)
                n_extracted += 1
            cap.release()
        logger.info("[Extract] %d matched person patches written under %s", n_extracted, run_dir)

    matches_path = run_dir / "matches.csv"
    matches_df.to_csv(matches_path, index=False)

    if not matches_df.empty:
        class_counts = (
            matches_df.groupby("query_class")
            .agg(
                n_extracted=("row", "size"),
                n_clips=("video", "nunique"),
                min_sim=("similarity", "min"),
                max_sim=("similarity", "max"),
            )
            .reindex(classes)
            .fillna(0)
        )
        class_counts.insert(0, "n_query_patches", [len(query_filenames[c]) for c in classes])
    else:
        class_counts = pd.DataFrame(
            {
                "n_query_patches": [len(query_filenames[c]) for c in classes],
                "n_extracted": 0,
                "n_clips": 0,
                "min_sim": np.nan,
                "max_sim": np.nan,
            },
            index=classes,
        )
    class_counts.to_csv(run_dir / "class_counts.csv")

    sweep_thresholds = [0.65, 0.70, 0.74, 0.78, 0.80, 0.85, 0.90]
    sweep_rows = []
    for ci, cls in enumerate(classes):
        sims = best_sim_per_class[:, ci]
        sweep_rows.append({
            "query_class": cls,
            "n_queries": len(query_filenames[cls]),
            "max_sim": float(sims.max()) if len(sims) else float("nan"),
            **{f"n@{t}": int((sims >= t).sum()) for t in sweep_thresholds},
        })
    pd.DataFrame(sweep_rows).to_csv(run_dir / "threshold_sweep.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    for ci, cls in enumerate(classes):
        ax.hist(best_sim_per_class[:, ci], bins=50, histtype="step", label=cls)
    ax.axvline(
        CONFIG.sim_threshold,
        color="black",
        linestyle="--",
        label=f"threshold={CONFIG.sim_threshold}",
    )
    ax.set_xlabel("similarity to nearest reference player patch")
    ax.set_ylabel("detected person patch count")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(run_dir / "similarity_distribution.png", dpi=120)
    plt.close(fig)

    run_config = {
        "index_dir": str(CONFIG.index_dir),
        "query_root": str(CONFIG.query_root),
        "runs_root": str(CONFIG.runs_root),
        "sim_threshold": CONFIG.sim_threshold,
        "dedup_best_class": CONFIG.dedup_best_class,
        "extract": CONFIG.extract,
        "jpeg_quality": CONFIG.jpeg_quality,
        "run_dir": str(run_dir),
        "index_rows": len(index_meta),
        "index_videos": int(index_meta["video"].nunique()),
        "n_query_patches": n_query_patches,
        "n_classes": len(classes),
        "n_extracted": n_extracted,
        "device_used": device,
        "ran_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (run_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    logger.info("Run complete: %s", run_dir)


if __name__ == "__main__":
    main()
