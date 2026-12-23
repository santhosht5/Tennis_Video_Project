# Tennis Video Player & Active-Player Detection

Two complementary deep-learning pipelines and interactive web applications for detecting **on-court tennis players** (while suppressing ball kids, line judges, umpires, spectators, and court-side logos) across unseen broadcast tennis footage:

1. **DINOv2 + YOLOv11x Teacher -> YOLOv11s Student + Streamlit UI** (`tennis_dinov2_pipeline/`) — Single-class (`player`) detector distilled across 70 singles clips (`50` x 35s + `20` x 60s) with temporal box smoothing & H.264 video annotation.
2. **YOLOv8n (`player` / `active_player`) + 3-Stage Post-Processing + Chainlit UI** (`chainlit_app/`) — Two-class action-aware detector (`player` vs `active_player`) with containment suppression, symmetric court-geometry broadcast verification, and diagnostic comparison modes.

---

## Repository Structure

```text
Tennis_Video_Project/
├── README.md
├── requirements.txt
├── .gitignore
├── yolo_dataset_corrected/
│   └── data.yaml                                  # 2-class schema (player, active_player)
├── runs/
│   └── yolov8n_tennis_corrected_v1/
│       ├── weights/best.pt                        # Trained YOLOv8n checkpoint (6.5 MB)
│       ├── results.csv, args.yaml, *.png, *.jpg   # Training curves & validation visuals
├── chainlit_app/                                  # Chainlit interactive web app & diagnostics
│   ├── app.py                                     # UI, chat settings, comparison modes
│   ├── inference.py                               # YOLOv8n inference + 3-stage post-processing
│   ├── chainlit.md
│   ├── README.md
│   ├── .chainlit/config.toml
│   ├── diagnostics_stage1/                        # agnostic_nms=False vs True reports & grids
│   └── diagnostics_postproc/                      # Baseline vs 3-stage post-proc reports & samples
└── tennis_dinov2_pipeline/                        # DINOv2 + YOLOv11s end-to-end pipeline
    ├── README.md                                  # Detailed pipeline & training documentation
    ├── Tennis_Player_Detection_Complete_Guide.pdf
    ├── app_streamlit.py                           # Upload video -> YOLOv11s + H.264 overlay UI
    ├── app_json_overlay.py                        # Interactive JSON + video frame overlay renderer
    ├── clips_manifest.csv
    ├── extra_singles_20_manifest.csv
    ├── scripts/                                   # Numbered pipeline scripts (01..13 + embedder_utils.py)
    ├── models/
    │   ├── dinov2_player_head.pt                  # Trained DINOv2TopHead classifier (0.2 MB)
    │   ├── training_curves.png
    │   └── training_report.json
    ├── yolo_player_dataset/
    │   ├── data.yaml                              # 1-class schema (player)
    │   ├── dataset_summary.json
    │   └── per_clip_counts.csv
    └── runs/yolo11s_tennis_player/
        ├── weights/best.pt                        # Trained YOLOv11s checkpoint (19.2 MB)
        ├── yolo11s_summary.json, results.csv, *.png, *.jpg
```

---

## Pipelines & Results

### 1. DINOv2 + YOLOv11s Pipeline (`tennis_dinov2_pipeline/`)
- **Stage 1 (`07_train_dinov2_top_head.py`)**: Frozen `facebook/dinov2-small` (`384`-d CLS embeddings) + `DINOv2TopHead` MLP trained on `40` train / `10` unseen validation clips (`Epoch 9` best: `val_accuracy = 0.9986`, `val_f1 = 0.9933`, `val_roc_auc = 1.0000`).
- **Stage 2 (`11_build_yolo_pseudo_dataset.py`)**: Two-stage Teacher (`yolo11x.pt` at `imgsz=832` + `DINOv2TopHead`) auto-annotates `70` singles clips (`56` train clips: `1,193` frames / `2,334` boxes; `14` val clips: `357` frames / `690` boxes) keeping complete 2-player frames plus off-court hard negatives.
- **Stage 3 (`12_train_yolo11s_player.py`)**: Single-class `yolo11s.pt` Student (`50` epochs, `imgsz=640`) achieves on validation (`Epoch 48` best):
  - **Precision**: `0.9667` (`96.67%`)
  - **Recall**: `0.9696` (`96.96%`)
  - **F1**: `0.9681`
  - **mAP@50**: `0.9753` (`97.53%`)
  - **mAP@50-95**: `0.8639` (`86.39%`)
  - **Speed**: `~5.2 ms/frame` on NVIDIA RTX 2050
- **Apps**:
  - `app_streamlit.py`: Video upload -> YOLOv11s inference -> optional top-2 singles filter + scene-cut-aware EMA smoothing (`10_render_overlay_video.py`) -> H.264 `.mp4` playback & download.
  - `app_json_overlay.py`: Frame-accurate inspection and rendering from pre-computed detection JSONs.

### 2. YOLOv8n (`player` / `active_player`) + 3-Stage Post-Processing (`chainlit_app/`)
- **Classes**: `0: player` (green), `1: active_player` (red), trained on `yolo_dataset_corrected` (`670` train / `144` val / `150` test frames).
- **3-Stage Post-Processing (`chainlit_app/inference.py`)**:
  1. **Stage 1 — Containment & Overlap Suppression**: Suppresses pairs with `IoU > 0.50` or `IoMin >= 0.55`, keeping the full-body box whenever `area_large >= 1.35 * area_small`.
  2. **Stage 2 — Conditional Broadcast Court Filtering**: Identifies wide-court broadcast geometry via top-hat white court-line extraction + `HoughLinesP` (symmetric converging sidelines + far/near baselines) and removes stationary back-wall ball boys, clipped bottom-edge line judges, and outer-sideline staff **only** on wide-court frames (bypassing close-ups and replays).
  3. **Stage 3 — Label Preservation**: Preserves predicted `player` and `active_player` classes without forcing one `active_player` per frame or truncating to top-2 confidence boxes.
- **1-Minute Multi-Match Benchmark (`1,799` frames, `640×360`, `conf=0.25`, `iou=0.60`, `agnostic_nms=True`)**:
  - Wide-court `3+` detection frames reduced from `197` (`21.8%`) -> **`5`** (`0.55%`, `-97.5%`).
  - Duplicate (`IoU >= 0.50`) and nested (`IoMin >= 0.55`) pairs reduced from `41` and `91` -> **`0`** and **`0`** (`87` Stage 1 suppressions, `543` Stage 2 off-court removals).
  - Non-wide close-up/replay frames untouched by Stage 2 (`0 / 890` Stage 2 drops).
  - Labeled `val` (`144` frames, `288` GT) & `test` (`150` frames, `300` GT) player-location recall preserved **100%** (`280/288 = 97.22%` val, `231/300 = 77.00%` test, `0` genuine GT boxes removed).

---

## Quick Start

### 1. Environment Setup
```powershell
python -m venv .venv_yolo
.\.venv_yolo\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Note**: Both apps currently reference local Windows checkpoint paths under `D:\real_video_project\...` in `chainlit_app/inference.py` (`MODEL_PATH`) and `tennis_dinov2_pipeline/app_streamlit.py` (`PIPELINE_DIR`). Update those constants if cloning to a different directory or OS.

### 2. Run the Streamlit Tennis Annotator (YOLOv11s)
```powershell
streamlit run tennis_dinov2_pipeline/app_streamlit.py --server.port 8501
```
*(Optional JSON + video overlay viewer: `streamlit run tennis_dinov2_pipeline/app_json_overlay.py --server.port 8502`)*

### 3. Run the Chainlit App (YOLOv8n + 3-Stage Post-Processing)
```powershell
cd chainlit_app
chainlit run app.py --host 127.0.0.1 --port 8000
```
Open the Chainlit settings icon to toggle `postproc`, `agnostic_nms`, **Compare Baseline vs 3-Stage Post-Processing** (`diagnostics_postproc/`), or **Compare `agnostic_nms=False` vs `True`** (`diagnostics_stage1/`).
