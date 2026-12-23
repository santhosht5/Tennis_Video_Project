"""Streamlit web app for single-stage YOLOv11s tennis player detection.

Upload a tennis video -> runs our trained `yolo11s_tennis_player/weights/best.pt`
model -> applies optional top-2 singles filtering and scene-cut-aware temporal
smoothing -> renders and plays back the green-box overlay `.mp4` with download.
"""

from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import streamlit as st
import torch
from ultralytics import YOLO

PIPELINE_DIR = Path(r"D:\real_video_project\tennis_dinov2_pipeline")
SCRIPTS_DIR = PIPELINE_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

overlay_mod = importlib.import_module("10_render_overlay_video")

BEST_WEIGHTS = PIPELINE_DIR / "runs" / "yolo11s_tennis_player" / "weights" / "best.pt"
README_PATH = PIPELINE_DIR / "README.md"
FFMPEG_EXE = Path(r"D:\real_video_project\.venv_yolo\Scripts\ffmpeg.exe")
OUTPUT_RUNS_DIR = PIPELINE_DIR / "runs" / "streamlit_outputs"


@st.cache_resource
def load_yolo_model(weights_path: str) -> YOLO:
    """Load and cache the trained YOLOv11s tennis player model."""
    return YOLO(weights_path)


def transcode_h264(raw_mp4: Path, final_mp4: Path) -> None:
    """Transcode OpenCV mp4v output to browser-playable H.264 MP4."""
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


def process_video(
    input_path: Path,
    output_path: Path,
    model: YOLO,
    conf_thresh: float,
    imgsz: int,
    top_k_2: bool,
    smooth_boxes: bool,
) -> dict:
    """Run frame-by-frame player detection and write the annotated H.264 video."""
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open uploaded video: {input_path.name}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    raw_mp4 = output_path.with_name(f"{output_path.stem}_raw.mp4")
    writer = cv2.VideoWriter(
        str(raw_mp4),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    progress_bar = st.progress(0.0, text="Processing frames...")
    status_text = st.empty()

    device = "0" if torch.cuda.is_available() else "cpu"
    prev_small_gray: np.ndarray | None = None
    active_tracks: List[overlay_mod.PlayerTrack] = []

    frame_idx = 0
    two_player_frames = 0
    one_player_frames = 0
    total_boxes = 0
    start_t = time.time()

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        if smooth_boxes:
            small_gray = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
            if prev_small_gray is not None:
                mad = float(
                    np.mean(np.abs(small_gray.astype(np.float32) - prev_small_gray.astype(np.float32)))
                )
                if mad > overlay_mod.SCENE_CUT_MAD_THRESHOLD:
                    active_tracks = []
            prev_small_gray = small_gray

        res = model.predict(
            frame,
            imgsz=imgsz,
            conf=conf_thresh,
            device=device,
            verbose=False,
        )

        detections: List[Tuple[Tuple[int, int, int, int], float]] = []
        if res and res[0].boxes is not None:
            for box in res[0].boxes:
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                x1, y1 = max(0, int(xyxy[0])), max(0, int(xyxy[1]))
                x2, y2 = min(width, int(xyxy[2])), min(height, int(xyxy[3]))
                if (x2 - x1) < 8 or (y2 - y1) < 8:
                    continue
                conf = float(box.conf[0].cpu().item())
                detections.append(((x1, y1, x2, y2), conf))

        detections.sort(key=lambda item: item[1], reverse=True)
        if top_k_2:
            detections = detections[:2]

        vis = frame.copy()
        if smooth_boxes:
            active_tracks = overlay_mod.update_tracks(active_tracks, detections)
            for tr in active_tracks:
                overlay_mod.draw_player_box(vis, tr.int_bbox(), tr.prob)
            n_drawn = len(active_tracks)
        else:
            for bbox, conf in detections:
                overlay_mod.draw_player_box(vis, bbox, conf)
            n_drawn = len(detections)

        total_boxes += n_drawn
        if n_drawn >= 2:
            two_player_frames += 1
        elif n_drawn == 1:
            one_player_frames += 1

        writer.write(vis)
        frame_idx += 1

        if frame_idx % 20 == 0 or frame_idx == total_frames:
            frac = min(1.0, frame_idx / total_frames)
            elapsed = max(0.01, time.time() - start_t)
            progress_bar.progress(
                frac,
                text=f"Processed {frame_idx}/{total_frames} frames ({frame_idx / elapsed:.1f} FPS)",
            )

    cap.release()
    writer.release()

    status_text.info("Encoding browser-ready H.264 MP4...")
    transcode_h264(raw_mp4, output_path)
    progress_bar.progress(1.0, text="Done!")
    status_text.empty()

    elapsed = max(0.01, time.time() - start_t)
    return {
        "frames": frame_idx,
        "two_player_frames": two_player_frames,
        "one_player_frames": one_player_frames,
        "total_boxes": total_boxes,
        "elapsed_sec": round(elapsed, 2),
        "avg_fps": round(frame_idx / elapsed, 1),
        "device": "CUDA (GPU)" if device == "0" else "CPU",
    }


def main() -> None:
    st.set_page_config(
        page_title="Tennis Player Detector (YOLOv11s)",
        page_icon="🎾",
        layout="wide",
    )

    st.title("🎾 Tennis Player Detection (YOLOv11s)")
    st.caption(
        "Upload a tennis match video to detect on-court players using your trained "
        "`yolo11s` student model (`best.pt`), with optional top-2 singles filtering and temporal smoothing."
    )

    if not BEST_WEIGHTS.exists():
        st.error(f"Trained weights not found at `{BEST_WEIGHTS}`.")
        st.stop()

    with st.sidebar:
        st.header("Detection Settings")
        conf_thresh = st.slider("Confidence Threshold", 0.10, 0.85, 0.35, 0.05)
        imgsz = st.selectbox("Inference Resolution (imgsz)", [640, 832], index=0)
        top_k_2 = st.checkbox("Keep Top 2 Players Only (Singles)", value=True)
        smooth_boxes = st.checkbox("Temporal Smoothing & Anti-Flicker", value=True)
        st.divider()
        st.markdown(f"**Model:** `yolo11s` (`best.pt`)")
        st.markdown(f"**Compute:** `{'CUDA GPU' if torch.cuda.is_available() else 'CPU'}`")
        st.divider()
        if README_PATH.exists():
            st.download_button(
                label="📄 Download README.md",
                data=README_PATH.read_bytes(),
                file_name="README.md",
                mime="text/markdown",
            )
        if BEST_WEIGHTS.exists():
            st.download_button(
                label="📦 Download Trained Model (best.pt)",
                data=BEST_WEIGHTS.read_bytes(),
                file_name="yolo11s_tennis_player_best.pt",
                mime="application/octet-stream",
            )

    model = load_yolo_model(str(BEST_WEIGHTS))

    uploaded = st.file_uploader(
        "Upload a tennis video (.mp4, .mov, .avi, .mkv, .webm)",
        type=["mp4", "mov", "avi", "mkv", "webm"],
    )

    if uploaded is not None:
        col_in, col_out = st.columns(2)
        with col_in:
            st.subheader("Uploaded Video")
            st.video(uploaded)

        if st.button("🚀 Detect Tennis Players", type="primary"):
            OUTPUT_RUNS_DIR.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory() as tmpdir:
                in_path = Path(tmpdir) / uploaded.name
                in_path.write_bytes(uploaded.getbuffer())

                stem = Path(uploaded.name).stem
                ts = time.strftime("%Y%m%d_%H%M%S")
                out_path = OUTPUT_RUNS_DIR / f"{stem}__detected_{ts}.mp4"

                stats = process_video(
                    input_path=in_path,
                    output_path=out_path,
                    model=model,
                    conf_thresh=conf_thresh,
                    imgsz=int(imgsz),
                    top_k_2=top_k_2,
                    smooth_boxes=smooth_boxes,
                )

            st.session_state["last_out_path"] = str(out_path)
            st.session_state["last_stats"] = stats

        if "last_out_path" in st.session_state and Path(st.session_state["last_out_path"]).exists():
            out_file = Path(st.session_state["last_out_path"])
            stats = st.session_state["last_stats"]
            with col_out:
                st.subheader("Detected Output Video")
                video_bytes = out_file.read_bytes()
                st.video(video_bytes)
                st.download_button(
                    label="⬇️ Download Detected Video (.mp4)",
                    data=video_bytes,
                    file_name=out_file.name,
                    mime="video/mp4",
                )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Frames Processed", stats["frames"])
            m2.metric("2-Player Frames", stats["two_player_frames"])
            m3.metric("Total Player Boxes", stats["total_boxes"])
            m4.metric("Processing Speed", f"{stats['avg_fps']} FPS ({stats['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
