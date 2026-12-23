"""Build a clip-level 80-20 train/val dataset from the 50 tennis clips.

- Train split: 40 clips (tennis_001..tennis_039 and tennis_050)
- Val split  : 10 clips (tennis_040..tennis_049) -- no clip or match overlap
- Labels     : 1 = player (max cosine similarity >= 0.74 to reference players)
               0 = not_player (max cosine similarity < 0.62, e.g. spectators/umpire/ballkids)
- Shuffles strictly *within* train and *within* val (zero leakage across clips).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from embedder_utils import PatchEmbedder

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

PIPELINE_DIR = Path(r"D:\real_video_project\tennis_dinov2_pipeline")
INDEX_DIR = PIPELINE_DIR / "index"
QUERY_DIR = PIPELINE_DIR / "query_patches" / "player"
OUT_DIR = PIPELINE_DIR / "cls_dataset"

POS_THRESHOLD = 0.74
NEG_THRESHOLD = 0.62
SEED = 42


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    emb = np.load(INDEX_DIR / "embeddings.npy")
    meta = pd.read_json(INDEX_DIR / "metadata.jsonl", lines=True)
    assert len(emb) == len(meta)

    embedder = PatchEmbedder("facebook/dinov2-small")
    q_files = sorted(QUERY_DIR.glob("*.jpg"))
    assert q_files, f"No reference patches in {QUERY_DIR}"
    q_imgs = [cv2.imread(str(f)) for f in q_files]
    q_vecs = embedder.embed_batch([img for img in q_imgs if img is not None])

    sims = emb @ q_vecs.T
    meta["max_sim"] = sims.max(axis=1)

    val_prefixes = tuple(f"tennis_{i:03d}_" for i in range(40, 50))
    is_val = meta["video"].str.startswith(val_prefixes)

    # Keep clear positives (>= 0.74) and clear negatives (< 0.62)
    is_pos = meta["max_sim"] >= POS_THRESHOLD
    is_neg = meta["max_sim"] < NEG_THRESHOLD
    labeled_mask = is_pos | is_neg

    meta = meta.copy()
    meta["label"] = np.where(is_pos, 1, np.where(is_neg, 0, -1))
    meta["class_name"] = np.where(meta["label"] == 1, "player", "not_player")

    train_df = meta[(~is_val) & labeled_mask].copy()
    val_df = meta[is_val & labeled_mask].copy()

    # Shuffle independently inside train and inside val
    train_perm = rng.permutation(len(train_df))
    val_perm = rng.permutation(len(val_df))
    train_df = train_df.iloc[train_perm].reset_index(drop=True)
    val_df = val_df.iloc[val_perm].reset_index(drop=True)

    train_X = emb[train_df["embedding_idx"].to_numpy()].astype(np.float32)
    train_y = train_df["label"].to_numpy(dtype=np.int64)
    val_X = emb[val_df["embedding_idx"].to_numpy()].astype(np.float32)
    val_y = val_df["label"].to_numpy(dtype=np.int64)

    np.save(OUT_DIR / "train_embeddings.npy", train_X)
    np.save(OUT_DIR / "train_labels.npy", train_y)
    np.save(OUT_DIR / "val_embeddings.npy", val_X)
    np.save(OUT_DIR / "val_labels.npy", val_y)

    train_df.to_csv(OUT_DIR / "train_manifest.csv", index=False)
    val_df.to_csv(OUT_DIR / "val_manifest.csv", index=False)

    summary = {
        "seed": SEED,
        "pos_threshold": POS_THRESHOLD,
        "neg_threshold": NEG_THRESHOLD,
        "train_clips": int(train_df["video"].nunique()),
        "val_clips": int(val_df["video"].nunique()),
        "train_clip_names": sorted(train_df["video"].unique().tolist()),
        "val_clip_names": sorted(val_df["video"].unique().tolist()),
        "train_total": int(len(train_df)),
        "train_player": int((train_y == 1).sum()),
        "train_not_player": int((train_y == 0).sum()),
        "val_total": int(len(val_df)),
        "val_player": int((val_y == 1).sum()),
        "val_not_player": int((val_y == 0).sum()),
    }
    (OUT_DIR / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    logger.info(
        "Train (40 clips, shuffled): %d samples (player=%d, not_player=%d)",
        summary["train_total"],
        summary["train_player"],
        summary["train_not_player"],
    )
    logger.info(
        "Val   (10 clips, shuffled): %d samples (player=%d, not_player=%d)",
        summary["val_total"],
        summary["val_player"],
        summary["val_not_player"],
    )
    logger.info("Saved 80-20 dataset under %s", OUT_DIR)


if __name__ == "__main__":
    main()
