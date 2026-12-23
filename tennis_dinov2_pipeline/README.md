# Tennis Player Detection — DINOv2 Teacher Auto-Labeling + YOLOv11s Finetuning

End-to-end pipeline to detect **only on-court tennis players** (suppressing umpires, ballkids, line judges, and spectators) by distilling a two-stage **YOLOv11x + DINOv2** Teacher into a fast single-stage **YOLOv11s** (`nc: 1`, `player`) Student, served via a Streamlit video upload app.

## Architecture Overview

```
Stage 1 (Reference Search & DINOv2 Top Head)
  Annotated seed frames (30 player patches) + 50 YouTube singles clips (2 FPS)
    └─► yolo11n.pt (person crops) ─► facebook/dinov2-small (384-d CLS embeddings)
    └─► 80-20 clip-level split (40 train / 10 val) ─► Train DINOv2TopHead (Epoch 9 best)

Stage 2 (Teacher Auto-Annotation across 70 Singles Clips)
  70 YouTube singles clips (50 × 35s + 20 × 60s, 2 FPS)
    └─► Teacher: yolo11x.pt (imgsz=832) + frozen DINOv2 + Epoch 9 DINOv2TopHead
    └─► Keep complete 2-player court frames + off-court hard negatives
    └─► 80-20 clip/match split (56 train clips / 14 val clips, zero video_id overlap)

Stage 3 (Student Finetuning & Inference App)
  1,550 auto-annotated frames (3,024 player boxes, single class: player)
    └─► Finetune yolo11s.pt (50 epochs, imgsz=640) ─► best.pt (Epoch 48, 5.2 ms/frame)
    └─► Streamlit upload UI + optional top-2 singles filter & temporal smoothing
```

---

## Setup

Python environment used: `D:\real_video_project\.venv_yolo` (PyTorch `2.7.1+cu118`, CUDA RTX 2050).

Key packages:
- `ultralytics` (`8.4.229`)
- `transformers` (`5.27.0`, for `facebook/dinov2-small`)
- `torch`, `torchvision`, `opencv-python`, `numpy`, `pandas`, `matplotlib`
- `yt-dlp`, `static-ffmpeg` (supplies `ffmpeg.exe` + `ffprobe.exe` for partial clip downloads & H.264 transcoding)
- `tensorboard`, `streamlit`

---

## Quick Start (End-to-End Pipeline)

Run from `D:\real_video_project\tennis_dinov2_pipeline\scripts\` using `D:\real_video_project\.venv_yolo\Scripts\python.exe`:

1. **Download 50 singles clips (35s each):**
   `python 01_download_tennis_clips.py`
2. **Extract 30 reference player patches from annotated dataset:**
   `python 02_extract_reference_patches.py`
3. **Build YOLOv11n + DINOv2 patch index (`2.0` FPS across 50 clips):**
   `python 03_build_patch_index.py`
4. **Search & extract matching player patches + per-video folders:**
   `python 04_search_player_patches.py`
   `python 05_organize_per_video.py`
5. **Prepare 80–20 clip-level split & train `DINOv2TopHead`:**
   `python 06_prepare_80_20_dataset.py`
   `python 07_train_dinov2_top_head.py`
   `python 08_eval_yolo_dinov2_end2end.py`
6. **Download 20 additional unseen 1-minute (`60s`) singles clips:**
   `python 09_download_extra_20_singles.py`
7. **Auto-annotate all 70 clips (`80–20` split) using `YOLOv11x + DINOv2TopHead`:**
   `python 11_build_yolo_pseudo_dataset.py`
8. **Finetune single-class `yolo11s.pt` (`player`):**
   `python 12_train_yolo11s_player.py`
9. **Launch Streamlit detection UI:**
   `D:\real_video_project\.venv_yolo\Scripts\streamlit.exe run D:\real_video_project\tennis_dinov2_pipeline\app_streamlit.py --server.port 8501`

---

## Project Layout & Data Format

```
D:\real_video_project\tennis_dinov2_pipeline\
├── clips\                          # 50 verified 1v1 singles clips (35s each, <=480p)
├── extra_singles_20\               # 20 unseen 1v1 singles clips (60s each, zero overlap)
├── clips_manifest.csv              # Metadata & verification scores for the 50 clips
├── extra_singles_20_manifest.csv   # Metadata & verification scores for the 20 clips
├── query_patches\
│   ├── player\                     # 30 reference patches (15 player + 15 active_player)
│   └── reference_manifest.csv
├── index\
│   ├── embeddings.npy              # 20,651 x 384 L2-normalized DINOv2 CLS vectors
│   ├── metadata.jsonl              # Clip, frame_idx, timestamp, bbox_xyxy, yolo_conf
│   └── build_config.json
├── cls_dataset\                    # 50-clip 80-20 split (40 train / 10 val clips)
│   ├── train_embeddings.npy        # 14,143 patches (1,012 player, 13,131 not_player)
│   ├── val_embeddings.npy          # 3,537 patches (374 player, 3,163 not_player)
│   ├── train_manifest.csv / val_manifest.csv
│   └── split_summary.json
├── models\
│   ├── dinov2_player_head.pt       # Best DINOv2TopHead checkpoint (Epoch 9)
│   ├── checkpoints\                # epoch_01.pt .. epoch_35.pt
│   ├── tb_logs\                    # TensorBoard logs (Accuracy, F1, Loss, ROC-AUC)
│   ├── training_curves.png
│   └── training_report.json
├── yolo_player_dataset\            # 70-clip 80-20 YOLO dataset (56 train / 14 val clips)
│   ├── images\train\*.jpg          # 1,193 frames (1,167 2-player + 26 hard negatives)
│   ├── images\val\*.jpg            # 357 frames (345 2-player + 12 hard negatives)
│   ├── labels\train\*.txt          # YOLO format: `0 cx cy w h` (empty .txt for hard negs)
│   ├── labels\val\*.txt
│   ├── annotated_review\           # 66 visual check frames with green player overlays
│   ├── data.yaml
│   ├── per_clip_counts.csv
│   └── dataset_summary.json
├── runs\
│   ├── run-001\                    # DINOv2 similarity search (1,386 patches + per_video_patches\)
│   ├── val_annotated_previews\     # End-to-end Teacher check on 10 unseen val clips
│   ├── overlay_videos\             # Full-frame smoothed overlay video (extra_001)
│   ├── yolo11s_tennis_player\      # YOLOv11s training outputs, TensorBoard, best.pt
│   └── streamlit_outputs\          # H.264 overlay .mp4 files generated via Streamlit UI
├── scripts\                        # Numbered pipeline scripts (01..12 + embedder_utils.py)
└── app_streamlit.py                # Upload-and-detect Streamlit web app
```

### YOLO Dataset Configuration (`yolo_player_dataset/data.yaml`)

```yaml
path: D:/real_video_project/tennis_dinov2_pipeline/yolo_player_dataset
train: images/train
val: images/val
nc: 1
names:
  0: player
```

---

## Models & Training Details

### Stage 1: Frozen DINOv2 + `DINOv2TopHead` (`07_train_dinov2_top_head.py`)
- **Backbone:** `facebook/dinov2-small` (`384`-dim L2-normalized CLS token, `resize_to=224`, frozen)
- **Head (`embedder_utils.py:DINOv2TopHead`):** `Linear(384 -> 128) -> LayerNorm(128) -> GELU -> Dropout(0.25) -> Linear(128 -> 2)` (`not_player`, `player`)
- **Labeling for Split (`06_prepare_80_20_dataset.py`):**
  - Positive (`1: player`): cosine similarity `>= 0.74` against the 30 reference patches
  - Negative (`0: not_player`): cosine similarity `< 0.62` (umpires, ballkids, line judges, spectators)
  - Clip-level `80–20` split: `40` train clips (`23` YouTube matches) vs. `10` unseen val clips (`5` separate YouTube matches)
- **Hyperparameters:** `epochs=35`, `batch_size=256`, `AdamW(lr=1e-3, weight_decay=1e-2)`, `CosineAnnealingLR`, class-weighted `CrossEntropyLoss`
- **Best Checkpoint (`Epoch 9` — `models/dinov2_player_head.pt`):**
  - `val_accuracy = 0.9986` | `val_precision = 0.9894` | `val_recall = 0.9973` | `val_f1 = 0.9933` | `val_roc_auc = 1.0000` (`TP=373, FP=4, TN=3159, FN=1`)

### Stage 2: Teacher Auto-Annotation (`11_build_yolo_pseudo_dataset.py`)
- **Teacher:** `yolo11x.pt` (`classes=[0]` person, `imgsz=832`, `conf=0.20`) + `DINOv2TopHead` (`p_player >= 0.30`)
- **Sampling & Quality Rules (`sample_fps=2.0` across 70 clips):**
  - Keeps **only complete 2-player court frames** (two non-overlapping detections: `IoU < 0.30`, `center_dist >= 40 px`); skips partial 1-player court frames so unlabeled players never act as false negatives
  - Adds up to `12%` off-court / close-up hard-negative frames (`0` players, empty `.txt` labels)
  - Strict `80–20` clip & YouTube `video_id` split (`0` overlap):
    - **Train (`56` clips):** `1,193` frames (`1,167` 2-player frames + `26` hard negatives = `2,334` boxes)
    - **Val (`14` clips):** `357` frames (`345` 2-player frames + `12` hard negatives = `690` boxes)

### Stage 3: Single-Class `yolo11s.pt` Finetuning (`12_train_yolo11s_player.py`)
- **Base Weights:** `yolo11s.pt` (`nc: 1`, `player`)
- **Hyperparameters:** `epochs=50`, `patience=15`, `imgsz=640`, `batch=4`, `workers=2`, `amp=True`, `save_period=5`, `close_mosaic=10`, `AdamW`
- **Best Checkpoint (`Epoch 48` — `runs/yolo11s_tennis_player/weights/best.pt`):**
  - **Precision:** `0.967` (`96.7%`)
  - **Recall:** `0.970` (`97.0%`)
  - **F1:** `0.968` (`0.97` peak at `conf = 0.547`)
  - **mAP@50:** `0.975` (`97.5%`)
  - **mAP@50-95:** `0.865` (`86.5%`)
  - **Inference Speed:** `5.2 ms/frame` on RTX 2050 (`~30×` faster than the two-stage Teacher)

---

## Monitoring & Deployment

### TensorBoard Logs
View `DINOv2TopHead` metrics (`Accuracy`, `F1`, `Loss`, `ROC_AUC`):
```powershell
D:\real_video_project\.venv_yolo\Scripts\tensorboard.exe --logdir D:\real_video_project\tennis_dinov2_pipeline\models\tb_logs
```

View `yolo11s.pt` training metrics (`Precision`, `Recall`, `F1`, `mAP50`, `mAP50-95`, train/val losses):
```powershell
D:\real_video_project\.venv_yolo\Scripts\tensorboard.exe --logdir D:\real_video_project\tennis_dinov2_pipeline\runs\yolo11s_tennis_player
```

### Offline Overlay Video Rendering (`10_render_overlay_video.py`)
Includes scene-cut detection (`SCENE_CUT_MAD_THRESHOLD = 22.0`), EMA box smoothing (`EMA_ALPHA = 0.65`), and track persistence across flicker gaps (`MAX_HOLD_FRAMES = 30`), encoding to H.264 `.mp4`.

### Streamlit Web App (`app_streamlit.py`)
Upload any tennis clip (`.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`), tune confidence (`0.35` default), `imgsz` (`640`/`832`), top-2 singles filter, and temporal smoothing, then preview and download the green-box overlay `.mp4`.
```powershell
D:\real_video_project\.venv_yolo\Scripts\streamlit.exe run D:\real_video_project\tennis_dinov2_pipeline\app_streamlit.py --server.port 8501
```

---

## Output Artifacts

- **Best YOLOv11s Student Weights:** `runs/yolo11s_tennis_player/weights/best.pt`
- **Last YOLOv11s Weights & Periodic Checkpoints:** `runs/yolo11s_tennis_player/weights/last.pt`, `epoch0.pt`..`epoch45.pt`
- **Metrics & Curves:** `runs/yolo11s_tennis_player/results.csv`, `yolo11s_training_summary.png`, `BoxF1_curve.png`, `val_batch0_pred.jpg`, `yolo11s_summary.json`
- **Best DINOv2 Top Head Weights:** `models/dinov2_player_head.pt`
