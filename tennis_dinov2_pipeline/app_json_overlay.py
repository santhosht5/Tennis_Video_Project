"""Streamlit JSON + Video Overlay Viewer & Renderer.

Select or upload a tennis video AND its detection JSON(s) (either a master
multi-frame JSON or a folder / multi-file set of per-frame JSONs), inspect any
frame interactively in the viewport with its matching JSON player boxes drawn on
top, and render/download a full H.264 overlay video matched frame-by-frame.
"""

from __future__ import annotations

import importlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import streamlit as st

PIPELINE_DIR = Path(r"D:\real_video_project\tennis_dinov2_pipeline")
SCRIPTS_DIR = PIPELINE_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

overlay_mod = importlib.import_module("10_render_overlay_video")

TEST_3MIN_DIR = PIPELINE_DIR / "test_3min"
FFMPEG_EXE = Path(r"D:\real_video_project\.venv_yolo\Scripts\ffmpeg.exe")
OUT_OVERLAY_DIR = PIPELINE_DIR / "runs" / "json_overlay_outputs"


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


def parse_json_payloads(
    raw_items: List[Tuple[str, bytes]],
) -> Tuple[Dict[int, List[dict]], dict]:
    """Parse either a single master JSON or multiple per-frame JSON files.

    Returns
    -------
    frame_map : dict[int, list[dict]]
        Mapping from `frame_idx` to list of detection box dicts.
    meta : dict
        Summary metadata (video_name, total_frames, source_kind).
    """
    frame_map: Dict[int, List[dict]] = {}
    meta: dict = {"source_kind": "unknown", "json_files": len(raw_items)}

    if len(raw_items) == 1:
        name, payload = raw_items[0]
        data = json.loads(payload.decode("utf-8"))
        if isinstance(data, dict) and "frames" in data:
            meta["source_kind"] = f"master JSON ({name})"
            meta["video_name"] = data.get("video_name", "")
            meta["total_frames"] = data.get("total_frames", len(data["frames"]))
            meta["conf_threshold"] = data.get("conf_threshold")
            for fr in data["frames"]:
                fidx = int(fr["frame_idx"])
                frame_map[fidx] = list(fr.get("boxes", []))
            return frame_map, meta

    # Multi-file or single per-frame JSON
    meta["source_kind"] = f"per-frame JSONs ({len(raw_items)} files)"
    for name, payload in raw_items:
        data = json.loads(payload.decode("utf-8"))
        if "frame_idx" in data:
            fidx = int(data["frame_idx"])
        else:
            m = re.search(r"(\d+)", Path(name).stem)
            if not m:
                continue
            fidx = int(m.group(1))
        frame_map[fidx] = list(data.get("boxes", []))
        if "video_name" in data and "video_name" not in meta:
            meta["video_name"] = data["video_name"]
    meta["total_frames"] = len(frame_map)
    return frame_map, meta


@st.cache_data(show_spinner=False)
def load_disk_json_bundle(source_path_str: str) -> Tuple[Dict[int, List[dict]], dict]:
    """Load a master JSON file or a directory of per-frame JSON files from disk."""
    p = Path(source_path_str)
    if p.is_dir():
        files = sorted(p.glob("*.json"))
        items = [(f.name, f.read_bytes()) for f in files]
        return parse_json_payloads(items)
    return parse_json_payloads([(p.name, p.read_bytes())])


def draw_json_boxes_on_frame(
    frame_bgr: np.ndarray,
    boxes: List[dict],
    min_conf: float,
    top_k_2: bool,
) -> Tuple[np.ndarray, List[dict]]:
    """Draw matching JSON boxes onto a BGR frame and return annotated copy + kept boxes."""
    ih, iw = frame_bgr.shape[:2]
    filtered = [b for b in boxes if float(b.get("confidence", 1.0)) >= min_conf]
    filtered.sort(key=lambda b: float(b.get("confidence", 1.0)), reverse=True)
    if top_k_2:
        filtered = filtered[:2]

    vis = frame_bgr.copy()
    for b in filtered:
        if "bbox_xyxy" in b and len(b["bbox_xyxy"]) == 4:
            x1, y1, x2, y2 = [int(v) for v in b["bbox_xyxy"]]
        elif "bbox_norm" in b and len(b["bbox_norm"]) == 4:
            nx1, ny1, nx2, ny2 = [float(v) for v in b["bbox_norm"]]
            x1, y1 = int(round(nx1 * iw)), int(round(ny1 * ih))
            x2, y2 = int(round(nx2 * iw)), int(round(ny2 * ih))
        else:
            continue
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(iw, x2), min(ih, y2)
        prob = float(b.get("confidence", 1.0))
        overlay_mod.draw_player_box(vis, (x1, y1, x2, y2), prob)

    return vis, filtered


def get_video_info(video_path: Path) -> Tuple[int, float, int, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return total_frames, fps, w, h


def read_single_frame(video_path: Path, frame_idx: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def render_full_json_overlay(
    video_path: Path,
    frame_map: Dict[int, List[dict]],
    output_path: Path,
    min_conf: float,
    top_k_2: bool,
) -> dict:
    """Overlay JSON boxes onto every matching frame of the video and save H.264 MP4."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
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

    progress_bar = st.progress(0.0, text="Overlaying JSON boxes onto video frames...")
    status_box = st.empty()
    start_t = time.time()

    frame_idx = 0
    matched_frames = 0
    two_player_frames = 0
    total_boxes = 0

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        boxes = frame_map.get(frame_idx, [])
        if frame_idx in frame_map:
            matched_frames += 1

        vis, drawn = draw_json_boxes_on_frame(frame, boxes, min_conf=min_conf, top_k_2=top_k_2)
        total_boxes += len(drawn)
        if len(drawn) >= 2:
            two_player_frames += 1

        writer.write(vis)
        frame_idx += 1
        if frame_idx % 100 == 0 or frame_idx == total_frames:
            progress_bar.progress(
                min(1.0, frame_idx / total_frames),
                text=f"Rendered {frame_idx}/{total_frames} frames...",
            )

    cap.release()
    writer.release()

    status_box.info("Encoding browser-ready H.264 MP4...")
    transcode_h264(raw_mp4, output_path)
    progress_bar.progress(1.0, text="Overlay rendering complete!")
    status_box.empty()

    return {
        "video_frames": frame_idx,
        "json_matched_frames": matched_frames,
        "two_player_frames": two_player_frames,
        "total_boxes_drawn": total_boxes,
        "elapsed_sec": round(time.time() - start_t, 2),
    }


def encode_frame_jpeg(vis_bgr: np.ndarray, quality: int = 85) -> bytes:
    """Encode BGR frame to compact JPEG bytes for smooth Streamlit playback."""
    ok, buf = cv2.imencode(".jpg", vis_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        return buf.tobytes()
    return b""


def _pause_playback() -> None:
    st.session_state["vp_playing"] = False
    st.session_state["_sync_slider_from_play"] = True


def _on_slider_change() -> None:
    st.session_state["vp_playing"] = False
    st.session_state["_sync_slider_from_play"] = False
    st.session_state["vp_current_frame"] = int(st.session_state["vp_frame_idx"])


def main() -> None:
    st.set_page_config(
        page_title="Tennis Video + JSON Overlay Viewer",
        page_icon="🎯",
        layout="wide",
    )

    st.title("🎯 Tennis Video + Per-Frame JSON Overlay Viewer")
    st.caption(
        "Choose (or upload) a tennis video and its YOLOv11s detection JSON(s) to inspect "
        "and play every frame continuously in the viewport with its matching JSON player boxes."
    )

    with st.sidebar:
        st.header("1. Choose Input Source")
        source_mode = st.radio(
            "Input Mode",
            ["Select from test_3min / workspace", "Upload Video + JSON(s)"],
            index=0,
        )

        st.divider()
        st.header("2. Overlay Filter")
        min_conf = st.slider("Min JSON Confidence", 0.0, 0.95, 0.35, 0.05)
        top_k_2 = st.checkbox("Keep Top 2 Players Only (Singles)", value=True)

        st.divider()
        st.header("3. Playback Settings")
        playback_speed = st.select_slider(
            "Playback Speed",
            options=[0.25, 0.5, 1.0, 1.5, 2.0],
            value=1.0,
        )
        loop_playback = st.checkbox("Loop Video at End", value=True)

    video_path: Path | None = None
    frame_map: Dict[int, List[dict]] = {}
    json_meta: dict = {}
    temp_dir_holder: tempfile.TemporaryDirectory | None = None

    if source_mode == "Select from test_3min / workspace":
        available_videos = (
            [p for p in sorted(TEST_3MIN_DIR.glob("*.mp4")) if "_json_overlay" not in p.stem]
            if TEST_3MIN_DIR.exists()
            else []
        )
        available_jsons: List[Path] = []
        if TEST_3MIN_DIR.exists():
            available_jsons.extend(sorted(TEST_3MIN_DIR.glob("*detections*.json")))
            pf_dir = TEST_3MIN_DIR / "per_frame_json"
            if pf_dir.exists():
                available_jsons.append(pf_dir)

        if not available_videos or not available_jsons:
            st.warning(
                "No 3-minute test video/JSONs found yet under `test_3min/`. "
                "Switch to **Upload Video + JSON(s)** or wait for generation to finish."
            )
            st.stop()

        c1, c2 = st.columns(2)
        with c1:
            selected_vid = st.selectbox(
                "Choose Video (.mp4)",
                available_videos,
                format_func=lambda p: p.name,
            )
            video_path = selected_vid
        with c2:
            selected_json = st.selectbox(
                "Choose JSON (Master JSON or per_frame_json folder)",
                available_jsons,
                format_func=lambda p: f"[Folder] {p.name}/ ({len(list(p.glob('*.json')))} files)"
                if p.is_dir()
                else p.name,
            )
            frame_map, json_meta = load_disk_json_bundle(str(selected_json))

    else:
        c1, c2 = st.columns(2)
        with c1:
            up_vid = st.file_uploader(
                "Upload Video (.mp4, .mov, .avi, .mkv, .webm)",
                type=["mp4", "mov", "avi", "mkv", "webm"],
            )
        with c2:
            up_jsons = st.file_uploader(
                "Upload Master JSON or Multiple Per-Frame JSONs",
                type=["json"],
                accept_multiple_files=True,
            )

        if up_vid is not None and up_jsons:
            temp_dir_holder = tempfile.TemporaryDirectory()
            td_path = Path(temp_dir_holder.name)
            video_path = td_path / up_vid.name
            video_path.write_bytes(up_vid.getbuffer())
            raw_items = [(f.name, bytes(f.getbuffer())) for f in up_jsons]
            frame_map, json_meta = parse_json_payloads(raw_items)

    if video_path is None or not frame_map:
        st.info("Select or upload both a video and its matching JSON(s) to view the overlay.")
        st.stop()

    total_frames, fps, vid_w, vid_h = get_video_info(video_path)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Video Frames", total_frames)
    m2.metric("JSON Frames Loaded", len(frame_map))
    m3.metric("Resolution / FPS", f"{vid_w}x{vid_h} @ {fps:.1f}")
    m4.metric("JSON Source", str(json_meta.get("source_kind", "")))

    if json_meta.get("video_name") and json_meta["video_name"] != video_path.name:
        st.warning(
            f"Note: JSON metadata video_name `{json_meta['video_name']}` differs from "
            f"selected video `{video_path.name}` — matching frames by `frame_idx`."
        )

    st.divider()
    st.subheader("Frame-by-Frame Viewport (Video + JSON Overlay)")

    if "vp_playing" not in st.session_state:
        st.session_state["vp_playing"] = False
    if "vp_current_frame" not in st.session_state:
        st.session_state["vp_current_frame"] = 0
    if "vp_frame_idx" not in st.session_state:
        st.session_state["vp_frame_idx"] = 0

    if st.session_state["vp_current_frame"] >= total_frames:
        st.session_state["vp_current_frame"] = 0
        st.session_state["vp_frame_idx"] = 0

    is_playing = bool(st.session_state["vp_playing"])

    b_play, b_pause, b_restart, b1, b2, b3, b4, b_status = st.columns([1.1, 1.1, 1.2, 0.9, 0.9, 0.9, 0.9, 2.0])
    if b_play.button("▶️ Play", type="primary", disabled=is_playing, use_container_width=True):
        st.session_state["vp_playing"] = True
        st.rerun()
    if b_pause.button("⏸️ Pause", disabled=not is_playing, use_container_width=True):
        _pause_playback()
        st.session_state["vp_frame_idx"] = int(st.session_state["vp_current_frame"])
        st.rerun()
    if b_restart.button("⏮️ Restart", use_container_width=True):
        st.session_state["vp_playing"] = False
        st.session_state["vp_current_frame"] = 0
        st.session_state["vp_frame_idx"] = 0
        st.rerun()
    if b1.button("⏪ -25", use_container_width=True):
        st.session_state["vp_playing"] = False
        nxt = max(0, int(st.session_state["vp_current_frame"]) - 25)
        st.session_state["vp_current_frame"] = nxt
        st.session_state["vp_frame_idx"] = nxt
        st.rerun()
    if b2.button("◀️ -1", use_container_width=True):
        st.session_state["vp_playing"] = False
        nxt = max(0, int(st.session_state["vp_current_frame"]) - 1)
        st.session_state["vp_current_frame"] = nxt
        st.session_state["vp_frame_idx"] = nxt
        st.rerun()
    if b3.button("▶️ +1", use_container_width=True):
        st.session_state["vp_playing"] = False
        nxt = min(total_frames - 1, int(st.session_state["vp_current_frame"]) + 1)
        st.session_state["vp_current_frame"] = nxt
        st.session_state["vp_frame_idx"] = nxt
        st.rerun()
    if b4.button("⏩ +25", use_container_width=True):
        st.session_state["vp_playing"] = False
        nxt = min(total_frames - 1, int(st.session_state["vp_current_frame"]) + 25)
        st.session_state["vp_current_frame"] = nxt
        st.session_state["vp_frame_idx"] = nxt
        st.rerun()

    if st.session_state.pop("_sync_slider_from_play", False):
        st.session_state["vp_frame_idx"] = int(st.session_state["vp_current_frame"])

    frame_idx = st.slider(
        "Frame Index",
        min_value=0,
        max_value=max(0, total_frames - 1),
        key="vp_frame_idx",
        on_change=_on_slider_change,
    )

    if st.session_state["vp_playing"]:
        b_status.success(f"Playing ({playback_speed}x)")
    else:
        b_status.info(f"Paused @ Frame {frame_idx}")

    vc1, vc2 = st.columns([2, 1])
    with vc1:
        image_slot = st.empty()
    with vc2:
        json_header_slot = st.empty()
        json_slot = st.empty()

    if st.session_state["vp_playing"]:
        target_dt = 1.0 / max(1.0, fps * float(playback_speed))
        idx = int(st.session_state["vp_current_frame"])
        cap = cv2.VideoCapture(str(video_path))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            while st.session_state.get("vp_playing", False):
                t0 = time.perf_counter()
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    if loop_playback:
                        idx = 0
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame_bgr = cap.read()
                    if not ok or frame_bgr is None:
                        st.session_state["vp_playing"] = False
                        st.session_state["_sync_slider_from_play"] = True
                        break

                st.session_state["vp_current_frame"] = idx
                st.session_state["_sync_slider_from_play"] = True

                raw_boxes = frame_map.get(idx, [])
                vis_bgr, kept_boxes = draw_json_boxes_on_frame(
                    frame_bgr, raw_boxes, min_conf=min_conf, top_k_2=top_k_2
                )
                jpg_bytes = encode_frame_jpeg(vis_bgr)
                image_slot.image(
                    jpg_bytes if jpg_bytes else cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB),
                    caption=(
                        f"PLAYING | Frame {idx}/{total_frames - 1} "
                        f"(t={idx / fps:.2f}s) — {len(kept_boxes)} player box(es) drawn"
                    ),
                    use_container_width=True,
                )
                json_header_slot.markdown(f"**Matching JSON for Frame `{idx}`**")
                json_slot.code(
                    json.dumps(
                        {
                            "frame_idx": idx,
                            "timestamp": round(idx / fps, 3),
                            "boxes_shown": kept_boxes,
                        },
                        indent=2,
                    ),
                    language="json",
                )

                idx += 1
                if idx >= total_frames:
                    if loop_playback:
                        idx = 0
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    else:
                        st.session_state["vp_playing"] = False
                        st.session_state["_sync_slider_from_play"] = True
                        break

                elapsed = time.perf_counter() - t0
                if elapsed < target_dt:
                    time.sleep(target_dt - elapsed)
        finally:
            cap.release()
        st.rerun()
    else:
        st.session_state["vp_current_frame"] = int(frame_idx)
        frame_bgr = read_single_frame(video_path, frame_idx)
        if frame_bgr is not None:
            raw_boxes = frame_map.get(frame_idx, [])
            vis_bgr, kept_boxes = draw_json_boxes_on_frame(
                frame_bgr, raw_boxes, min_conf=min_conf, top_k_2=top_k_2
            )
            vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
            image_slot.image(
                vis_rgb,
                caption=f"Frame {frame_idx} (t={frame_idx / fps:.2f}s) — {len(kept_boxes)} player box(es) drawn",
                use_container_width=True,
            )
            json_header_slot.markdown(f"**Matching JSON for Frame `{frame_idx}`**")
            json_slot.json({
                "frame_idx": frame_idx,
                "timestamp": round(frame_idx / fps, 3),
                "boxes_shown": kept_boxes,
            })

    st.divider()
    st.subheader("Render & Play Full JSON-Overlaid Video")

    if st.button("🎬 Render Full JSON Overlay Video", type="primary"):
        OUT_OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_mp4 = OUT_OVERLAY_DIR / f"{video_path.stem}__json_overlay_{ts}.mp4"
        render_stats = render_full_json_overlay(
            video_path=video_path,
            frame_map=frame_map,
            output_path=out_mp4,
            min_conf=min_conf,
            top_k_2=top_k_2,
        )
        st.session_state["json_overlay_out"] = str(out_mp4)
        st.session_state["json_overlay_stats"] = render_stats

    if "json_overlay_out" in st.session_state and Path(st.session_state["json_overlay_out"]).exists():
        out_file = Path(st.session_state["json_overlay_out"])
        rstats = st.session_state["json_overlay_stats"]
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Video Frames", rstats["video_frames"])
        r2.metric("JSON-Matched Frames", rstats["json_matched_frames"])
        r3.metric("2-Player Frames", rstats["two_player_frames"])
        r4.metric("Render Time", f"{rstats['elapsed_sec']}s")

        v_bytes = out_file.read_bytes()
        st.video(v_bytes)
        st.download_button(
            label="⬇️ Download JSON Overlay Video (.mp4)",
            data=v_bytes,
            file_name=out_file.name,
            mime="video/mp4",
        )


if __name__ == "__main__":
    main()
