import json
import os
import subprocess
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from ultralytics import YOLO

# Read-only trained checkpoint path
MODEL_PATH = r"D:\real_video_project\runs\yolov8n_tennis_corrected_v1\weights\best.pt"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

CLASS_NAMES = {0: "player", 1: "active_player"}
CLASS_COLORS = {
    0: (0, 255, 0),   # Green (BGR) for player
    1: (0, 0, 255),   # Red (BGR) for active_player
}

_CACHED_MODEL: Optional[YOLO] = None


def get_device() -> Tuple[object, str]:
    """Return GPU 0 if CUDA is available, otherwise CPU."""
    if torch.cuda.is_available():
        return 0, f"CUDA:0 ({torch.cuda.get_device_name(0)})"
    return "cpu", "CPU"


def load_model() -> YOLO:
    """Load the trained YOLOv8n best.pt checkpoint once for read-only inference."""
    global _CACHED_MODEL
    if _CACHED_MODEL is not None:
        return _CACHED_MODEL
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Trained model checkpoint not found: {MODEL_PATH}")
    _CACHED_MODEL = YOLO(MODEL_PATH)
    return _CACHED_MODEL


def _box_geom(box_a: np.ndarray, box_b: np.ndarray) -> Tuple[float, float, float, float]:
    """Compute (IoU, IoMin, area_a, area_b) between two [x1, y1, x2, y2] boxes."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    if inter <= 0.0:
        return 0.0, 0.0, area_a, area_b
    union = area_a + area_b - inter
    min_area = min(area_a, area_b)
    iou = inter / union if union > 0.0 else 0.0
    iomin = inter / min_area if min_area > 0.0 else 0.0
    return iou, iomin, area_a, area_b


def _iou_xyxy(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    return _box_geom(box_a, box_b)[0]


def _count_overlap_pairs(boxes: np.ndarray, iou_thresh: float = 0.5, iomin_thresh: Optional[float] = None) -> int:
    """Count overlapping box pairs exceeding iou_thresh (or iomin_thresh when provided)."""
    n = len(boxes)
    if n < 2:
        return 0
    pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            iou, iomin, _, _ = _box_geom(boxes[i], boxes[j])
            if iomin_thresh is not None:
                if iomin >= iomin_thresh:
                    pairs += 1
            elif iou >= iou_thresh:
                pairs += 1
    return pairs


def _count_duplicate_pairs(boxes: np.ndarray, iou_thresh: float = 0.5) -> int:
    """Count overlapping box pairs (e.g., cross-class duplicates) above iou_thresh."""
    return _count_overlap_pairs(boxes, iou_thresh=iou_thresh)


def detect_wide_broadcast_court(frame: np.ndarray) -> Tuple[bool, Dict]:
    """
    Identify wide-court tennis broadcast frames via white court-line geometry:
    horizontal lines in far/near baseline bands plus symmetric converging sidelines.
    """
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    _, mask = cv2.threshold(tophat, 28, 255, cv2.THRESH_BINARY)
    lines = cv2.HoughLinesP(mask, 1, np.pi / 180, threshold=45, minLineLength=int(0.14 * w), maxLineGap=18)
    if lines is None:
        return False, {"far_y": None, "near_y": None, "sym_sides": False}

    far_h_ys: List[float] = []
    near_h_ys: List[float] = []
    left_sides: List[Tuple[float, float, float]] = []
    right_sides: List[Tuple[float, float, float]] = []

    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx, dy = float(x2 - x1), float(y2 - y1)
        length = (dx * dx + dy * dy) ** 0.5
        ang = abs(np.degrees(np.arctan2(dy, dx)))
        if ang > 90.0:
            ang = 180.0 - ang
        ym = 0.5 * (y1 + y2) / h
        xm = 0.5 * (x1 + x2) / w

        if ang <= 6.0 and length >= 0.16 * w and 0.14 <= xm <= 0.86:
            if 0.16 <= ym <= 0.31:
                far_h_ys.append(ym * h)
            elif 0.70 <= ym <= 0.88:
                near_h_ys.append(ym * h)
        elif 44.0 <= ang <= 78.0 and length >= 0.16 * h and 0.30 <= ym <= 0.72 and abs(dx) > 1e-3:
            sl = dy / dx
            if 0.15 <= xm <= 0.42 and -4.2 <= sl <= -1.05:
                left_sides.append((xm, ym, sl))
            elif 0.58 <= xm <= 0.85 and 1.05 <= sl <= 4.2:
                right_sides.append((xm, ym, sl))

    has_sym_sides = False
    for lx, _, lsl in left_sides:
        for rx, _, rsl in right_sides:
            if abs(abs(lsl) - abs(rsl)) <= 0.75 and abs((lx + rx) - 1.0) <= 0.16:
                has_sym_sides = True
                break
        if has_sym_sides:
            break

    is_wide = has_sym_sides and bool(far_h_ys) and bool(near_h_ys)
    info = {
        "far_y": round(float(np.median(far_h_ys)), 1) if far_h_ys else None,
        "near_y": round(float(np.median(near_h_ys)), 1) if near_h_ys else None,
        "sym_sides": has_sym_sides,
    }
    return is_wide, info


def stage1_containment_suppress(
    boxes: np.ndarray,
    clss: np.ndarray,
    confs: np.ndarray,
    iou_thr: float = 0.50,
    iomin_thr: float = 0.55,
    prefer_larger_factor: float = 1.35,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """
    Stage 1: Suppress overlapping duplicates and nested body-part boxes (IoU > iou_thr or
    IoMin >= iomin_thr), preferring the full-body box when it substantially encloses a fragment.
    """
    n = len(boxes)
    stats = {"suppressed": 0, "swapped_to_larger": 0, "class_mismatch": 0}
    if n < 2:
        return boxes, clss, confs, stats

    areas = np.array([max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1])) for b in boxes])
    suppressed = set()
    order = list(np.argsort(-confs))

    for idx_i in range(len(order)):
        i = order[idx_i]
        if i in suppressed:
            continue
        for idx_j in range(idx_i + 1, len(order)):
            j = order[idx_j]
            if j in suppressed:
                continue
            iou, iomin, _, _ = _box_geom(boxes[i], boxes[j])
            if iou > iou_thr or iomin >= iomin_thr:
                keep, drop = i, j
                # Preserve full-body framing if a smaller nested torso/leg box scored slightly higher.
                if iomin >= iomin_thr and areas[j] >= prefer_larger_factor * areas[i]:
                    keep, drop = j, i
                    stats["swapped_to_larger"] += 1
                if int(clss[keep]) != int(clss[drop]):
                    stats["class_mismatch"] += 1
                suppressed.add(drop)
                stats["suppressed"] += 1
                if keep != i:
                    break

    keep_idx = [k for k in range(n) if k not in suppressed]
    return boxes[keep_idx], clss[keep_idx], confs[keep_idx], stats


def stage2_offcourt_filter(
    boxes: np.ndarray,
    clss: np.ndarray,
    confs: np.ndarray,
    width: int,
    height: int,
    court_info: Dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """
    Stage 2: Filter stationary off-court personnel (back-wall ball boys, bottom-edge
    line judges, outer-sideline staff) strictly inside verified wide broadcast frames.
    """
    reasons = {"above_far_baseline": 0, "bottom_edge_personnel": 0, "outer_sideline": 0}
    if len(boxes) == 0:
        return boxes, clss, confs, reasons

    far_y = court_info.get("far_y")
    near_y = court_info.get("near_y")
    far_cut = min(0.192 * height, max(0.180 * height, far_y - 2.0)) if far_y is not None else 0.188 * height

    keep_idx: List[int] = []
    for idx, b in enumerate(boxes):
        x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        bh = y2 - y1
        if y2 <= far_cut:
            reasons["above_far_baseline"] += 1
        elif y2 >= 0.97 * height and (
            (y1 >= 0.85 * height and bh <= 0.16 * height)
            or (near_y is not None and y1 >= near_y + 0.03 * height and (x2 < 0.22 * width or x1 > 0.75 * width))
        ):
            reasons["bottom_edge_personnel"] += 1
        elif (x2 < 0.08 * width or x1 > 0.92 * width) and bh < 0.25 * height:
            reasons["outer_sideline"] += 1
        else:
            keep_idx.append(idx)

    return boxes[keep_idx], clss[keep_idx], confs[keep_idx], reasons


def apply_staged_postproc(
    frame: np.ndarray,
    boxes: np.ndarray,
    clss: np.ndarray,
    confs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Apply Stage 1 containment suppression, conditional Stage 2 court filtering, and Stage 3 class preservation."""
    h, w = frame.shape[:2]
    b1, c1, cf1, s1_stats = stage1_containment_suppress(boxes, clss, confs)
    is_wide, court_info = detect_wide_broadcast_court(frame)
    if is_wide:
        b2, c2, cf2, s2_reasons = stage2_offcourt_filter(b1, c1, cf1, w, h, court_info)
    else:
        b2, c2, cf2 = b1, c1, cf1
        s2_reasons = {"above_far_baseline": 0, "bottom_edge_personnel": 0, "outer_sideline": 0}
    return b2, c2, cf2, {
        "is_wide_court": is_wide,
        "stage1": s1_stats,
        "stage2": s2_reasons,
    }


def draw_detections(
    frame: np.ndarray,
    boxes_xyxy: np.ndarray,
    clss: np.ndarray,
    confs: np.ndarray,
) -> np.ndarray:
    """Draw green/red bounding boxes and class/confidence labels on a frame copy."""
    h, w = frame.shape[:2]
    vis = frame.copy()

    for (x1, y1, x2, y2), cid, cf in zip(boxes_xyxy, clss, confs):
        cid = int(cid)
        ix1 = max(0, int(round(x1)))
        iy1 = max(0, int(round(y1)))
        ix2 = min(w - 1, int(round(x2)))
        iy2 = min(h - 1, int(round(y2)))

        color = CLASS_COLORS.get(cid, (255, 255, 255))
        cls_name = CLASS_NAMES.get(cid, str(cid))
        label = f"{cls_name} {float(cf):.2f}"

        cv2.rectangle(vis, (ix1, iy1), (ix2, iy2), color, 2)

        font_scale = 0.38 if (iy2 - iy1) < 50 else 0.48
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        if iy1 >= th + 6:
            by1, by2 = iy1 - th - 5, iy1
        else:
            by1, by2 = iy2, min(h - 1, iy2 + th + 5)
        bx1 = max(0, min(w - 1 - (tw + 6), ix1))
        bx2 = min(w - 1, bx1 + tw + 6)

        cv2.rectangle(vis, (bx1, by1), (bx2, by2), color, -1)
        txt_col = (0, 0, 0) if cid == 0 else (255, 255, 255)
        cv2.putText(
            vis,
            label,
            (bx1 + 3, by2 - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            txt_col,
            1,
            cv2.LINE_AA,
        )
    return vis


def run_image_inference(
    input_path: str,
    output_path: str,
    conf: float = 0.25,
    iou: float = 0.6,
    agnostic_nms: bool = True,
    postproc: bool = False,
) -> Dict:
    """Run YOLOv8n inference on a single uploaded image and save the annotated result."""
    ext = os.path.splitext(input_path)[1].lower()
    if ext not in IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image format '{ext}'. Supported: {sorted(IMAGE_EXTENSIONS)}")

    img = cv2.imread(input_path)
    if img is None:
        raise ValueError("Could not decode the uploaded image file (corrupt or unsupported encoding).")

    h, w = img.shape[:2]
    device, device_label = get_device()
    model = load_model()

    t0 = time.perf_counter()
    res = model.predict(
        source=img,
        imgsz=640,
        conf=conf,
        iou=iou,
        agnostic_nms=agnostic_nms,
        device=device,
        verbose=False,
    )[0]

    boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None and len(res.boxes) > 0 else np.zeros((0, 4))
    clss = res.boxes.cls.cpu().numpy().astype(int) if res.boxes is not None and len(res.boxes) > 0 else np.zeros((0,), dtype=int)
    confs = res.boxes.conf.cpu().numpy() if res.boxes is not None and len(res.boxes) > 0 else np.zeros((0,))

    pp_info = {
        "is_wide_court": detect_wide_broadcast_court(img)[0],
        "stage1": {"suppressed": 0, "swapped_to_larger": 0, "class_mismatch": 0},
        "stage2": {"above_far_baseline": 0, "bottom_edge_personnel": 0, "outer_sideline": 0},
    }
    if postproc:
        boxes, clss, confs, pp_info = apply_staged_postproc(img, boxes, clss, confs)
    elapsed = time.perf_counter() - t0

    annotated = draw_detections(img, boxes, clss, confs)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    if not cv2.imwrite(output_path, annotated):
        raise RuntimeError(f"Failed to write annotated image to {output_path}")

    counts = {"player": 0, "active_player": 0}
    det_list: List[Dict] = []
    for box, cid, cf in zip(boxes, clss, confs):
        cname = CLASS_NAMES.get(int(cid), str(cid))
        if cname in counts:
            counts[cname] += 1
        det_list.append({
            "class": cname,
            "confidence": round(float(cf), 4),
            "bbox_xyxy": [int(round(v)) for v in box.tolist()],
        })

    dup_pairs = _count_duplicate_pairs(boxes, iou_thresh=0.50)
    nested_pairs = _count_overlap_pairs(boxes, iomin_thresh=0.55)

    return {
        "output_path": output_path,
        "width": w,
        "height": h,
        "imgsz": 640,
        "conf": float(conf),
        "iou": float(iou),
        "agnostic_nms": bool(agnostic_nms),
        "postproc": bool(postproc),
        "wide_court_detected": bool(pp_info["is_wide_court"]),
        "total_detections": len(det_list),
        "class_counts": counts,
        "duplicate_pairs_iou50": dup_pairs,
        "nested_pairs_iomin55": nested_pairs,
        "excess_detections_over_2": max(0, len(det_list) - 2),
        "multi_active": counts["active_player"] >= 2,
        "stage1_suppressed": pp_info["stage1"]["suppressed"],
        "stage1_swapped_to_larger": pp_info["stage1"]["swapped_to_larger"],
        "stage1_class_mismatch": pp_info["stage1"]["class_mismatch"],
        "stage2_dropped_total": sum(pp_info["stage2"].values()),
        "stage2_dropped_reasons": pp_info["stage2"],
        "detections": det_list,
        "elapsed_sec": round(elapsed, 3),
        "device": device_label,
    }


def _transcode_browser_mp4(raw_video: str, src_video: str, final_video: str) -> None:
    """Re-encode OpenCV mp4v output to browser-playable H.264 MP4 (preserving audio if present)."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    # Try preserving audio from original upload; fall back to video-only if no audio stream exists
    cmd_with_audio = [
        ffmpeg_exe, "-y",
        "-i", raw_video,
        "-i", src_video,
        "-map", "0:v:0",
        "-map", "1:a:0?",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "128k",
        "-movflags", "+faststart",
        "-shortest",
        final_video,
    ]
    proc = subprocess.run(cmd_with_audio, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0 or not os.path.exists(final_video) or os.path.getsize(final_video) == 0:
        raise RuntimeError(f"FFmpeg transcoding failed: {proc.stderr[-500:]}")


def run_video_inference(
    input_path: str,
    output_path: str,
    conf: float = 0.25,
    iou: float = 0.6,
    agnostic_nms: bool = True,
    postproc: bool = False,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Dict:
    """Process an uploaded video frame-by-frame and produce a browser-playable annotated MP4."""
    ext = os.path.splitext(input_path)[1].lower()
    if ext not in VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported video format '{ext}'. Supported: {sorted(VIDEO_EXTENSIONS)}")

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError("Could not open the uploaded video file (corrupt or unsupported codec).")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or np.isnan(fps):
        fps = 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if w <= 0 or h <= 0:
        cap.release()
        raise ValueError("Uploaded video has invalid frame dimensions.")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    raw_tmp = output_path[:-4] + "_raw_tmp.mp4" if output_path.lower().endswith(".mp4") else output_path + "_raw_tmp.mp4"
    writer = cv2.VideoWriter(raw_tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Failed to initialize temporary video writer.")

    device, device_label = get_device()
    model = load_model()

    frames_processed = 0
    total_dets = 0
    counts = {"player": 0, "active_player": 0}
    frames_with_2plus = 0
    zero_det_frames = 0
    one_det_frames = 0
    two_det_frames = 0
    three_plus_frames = 0
    excess_detections_over_2 = 0
    duplicate_overlap_frames_iou50 = 0
    total_duplicate_pairs_iou50 = 0
    nested_overlap_frames_iomin55 = 0
    total_nested_pairs_iomin55 = 0
    multi_active_frames = 0
    wide_court_frames = 0
    non_wide_frames = 0
    wide_box_hist: Dict[str, int] = {"0": 0, "1": 0, "2": 0, "3+": 0}
    non_wide_box_hist: Dict[str, int] = {"0": 0, "1": 0, "2": 0, "3+": 0}
    s1_suppressed = 0
    s1_swapped = 0
    s1_class_mismatch = 0
    s2_reasons_total = {"above_far_baseline": 0, "bottom_edge_personnel": 0, "outer_sideline": 0}
    confs_player: List[float] = []
    confs_active: List[float] = []
    t0 = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            res = model.predict(
                source=frame,
                imgsz=640,
                conf=conf,
                iou=iou,
                agnostic_nms=agnostic_nms,
                device=device,
                verbose=False,
            )[0]

            boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None and len(res.boxes) > 0 else np.zeros((0, 4))
            clss = res.boxes.cls.cpu().numpy().astype(int) if res.boxes is not None and len(res.boxes) > 0 else np.zeros((0,), dtype=int)
            confs = res.boxes.conf.cpu().numpy() if res.boxes is not None and len(res.boxes) > 0 else np.zeros((0,))

            if postproc:
                boxes, clss, confs, pp_info = apply_staged_postproc(frame, boxes, clss, confs)
                is_wide = bool(pp_info["is_wide_court"])
                s1_suppressed += pp_info["stage1"]["suppressed"]
                s1_swapped += pp_info["stage1"]["swapped_to_larger"]
                s1_class_mismatch += pp_info["stage1"]["class_mismatch"]
                for k_r, v_r in pp_info["stage2"].items():
                    s2_reasons_total[k_r] += v_r
            else:
                is_wide = detect_wide_broadcast_court(frame)[0]

            n_box = len(clss)
            bucket = "3+" if n_box >= 3 else str(n_box)
            if is_wide:
                wide_court_frames += 1
                wide_box_hist[bucket] += 1
            else:
                non_wide_frames += 1
                non_wide_box_hist[bucket] += 1

            total_dets += n_box
            if n_box == 0:
                zero_det_frames += 1
            elif n_box == 1:
                one_det_frames += 1
            elif n_box == 2:
                two_det_frames += 1
            else:
                three_plus_frames += 1
                excess_detections_over_2 += (n_box - 2)

            if n_box >= 2:
                frames_with_2plus += 1

            dup_pairs = _count_duplicate_pairs(boxes, iou_thresh=0.50)
            if dup_pairs > 0:
                duplicate_overlap_frames_iou50 += 1
                total_duplicate_pairs_iou50 += dup_pairs

            nest_pairs = _count_overlap_pairs(boxes, iomin_thresh=0.55)
            if nest_pairs > 0:
                nested_overlap_frames_iomin55 += 1
                total_nested_pairs_iomin55 += nest_pairs

            frame_active = 0
            for cid, cf in zip(clss, confs):
                ic = int(cid)
                cname = CLASS_NAMES.get(ic)
                if cname in counts:
                    counts[cname] += 1
                if ic == 0:
                    confs_player.append(float(cf))
                elif ic == 1:
                    frame_active += 1
                    confs_active.append(float(cf))
            if frame_active >= 2:
                multi_active_frames += 1

            annotated = draw_detections(frame, boxes, clss, confs)
            writer.write(annotated)
            frames_processed += 1

            if progress_cb and (frames_processed % 60 == 0 or frames_processed == total_meta):
                progress_cb(frames_processed, total_meta)
    finally:
        cap.release()
        writer.release()

    if frames_processed == 0:
        if os.path.exists(raw_tmp):
            os.remove(raw_tmp)
        raise ValueError("Uploaded video contained 0 readable frames.")

    try:
        _transcode_browser_mp4(raw_tmp, input_path, output_path)
    finally:
        if os.path.exists(raw_tmp):
            os.remove(raw_tmp)

    elapsed = time.perf_counter() - t0
    return {
        "output_path": output_path,
        "frames_processed": frames_processed,
        "fps": round(fps, 3),
        "width": w,
        "height": h,
        "imgsz": 640,
        "conf": float(conf),
        "iou": float(iou),
        "agnostic_nms": bool(agnostic_nms),
        "postproc": bool(postproc),
        "duration_sec": round(frames_processed / fps, 2),
        "total_detections": total_dets,
        "class_counts": counts,
        "frames_with_2plus_detections": frames_with_2plus,
        "zero_det_frames": zero_det_frames,
        "one_det_frames": one_det_frames,
        "two_det_frames": two_det_frames,
        "three_plus_frames": three_plus_frames,
        "excess_detections_over_2": excess_detections_over_2,
        "duplicate_overlap_frames_iou50": duplicate_overlap_frames_iou50,
        "total_duplicate_pairs_iou50": total_duplicate_pairs_iou50,
        "nested_overlap_frames_iomin55": nested_overlap_frames_iomin55,
        "total_nested_pairs_iomin55": total_nested_pairs_iomin55,
        "multi_active_frames": multi_active_frames,
        "wide_court_frames": wide_court_frames,
        "non_wide_frames": non_wide_frames,
        "wide_frame_box_hist": wide_box_hist,
        "non_wide_frame_box_hist": non_wide_box_hist,
        "stage1_suppressed": s1_suppressed,
        "stage1_swapped_to_larger": s1_swapped,
        "stage1_class_mismatch": s1_class_mismatch,
        "stage2_dropped_total": sum(s2_reasons_total.values()),
        "stage2_dropped_reasons": s2_reasons_total,
        "mean_conf_player": round(float(np.mean(confs_player)), 3) if confs_player else None,
        "mean_conf_active": round(float(np.mean(confs_active)), 3) if confs_active else None,
        "elapsed_sec": round(elapsed, 2),
        "avg_fps": round(frames_processed / max(elapsed, 1e-6), 2),
        "device": device_label,
    }


def _compute_comparison_deltas(res_before: Dict, res_after: Dict, is_image: bool) -> Dict:
    """Compute metric deltas (after - before) shared across NMS and post-processing comparisons."""
    if is_image:
        return {
            "total_detections": res_after["total_detections"] - res_before["total_detections"],
            "player": res_after["class_counts"]["player"] - res_before["class_counts"]["player"],
            "active_player": res_after["class_counts"]["active_player"] - res_before["class_counts"]["active_player"],
            "duplicate_pairs_iou50": res_after["duplicate_pairs_iou50"] - res_before["duplicate_pairs_iou50"],
            "nested_pairs_iomin55": res_after["nested_pairs_iomin55"] - res_before["nested_pairs_iomin55"],
            "excess_detections_over_2": res_after["excess_detections_over_2"] - res_before["excess_detections_over_2"],
        }
    return {
        "total_detections": res_after["total_detections"] - res_before["total_detections"],
        "player": res_after["class_counts"]["player"] - res_before["class_counts"]["player"],
        "active_player": res_after["class_counts"]["active_player"] - res_before["class_counts"]["active_player"],
        "zero_det_frames": res_after["zero_det_frames"] - res_before["zero_det_frames"],
        "one_det_frames": res_after["one_det_frames"] - res_before["one_det_frames"],
        "two_det_frames": res_after["two_det_frames"] - res_before["two_det_frames"],
        "three_plus_frames": res_after["three_plus_frames"] - res_before["three_plus_frames"],
        "wide_court_3plus_frames": (
            res_after["wide_frame_box_hist"]["3+"] - res_before["wide_frame_box_hist"]["3+"]
        ),
        "excess_detections_over_2": res_after["excess_detections_over_2"] - res_before["excess_detections_over_2"],
        "duplicate_overlap_frames_iou50": (
            res_after["duplicate_overlap_frames_iou50"] - res_before["duplicate_overlap_frames_iou50"]
        ),
        "total_duplicate_pairs_iou50": (
            res_after["total_duplicate_pairs_iou50"] - res_before["total_duplicate_pairs_iou50"]
        ),
        "nested_overlap_frames_iomin55": (
            res_after["nested_overlap_frames_iomin55"] - res_before["nested_overlap_frames_iomin55"]
        ),
        "multi_active_frames": res_after["multi_active_frames"] - res_before["multi_active_frames"],
    }


def run_nms_comparison(
    input_path: str,
    diag_dir: str,
    run_id: str,
    conf: float = 0.25,
    iou: float = 0.6,
) -> Dict:
    """Run identical inference twice (agnostic_nms=False vs True) into a diagnostic folder."""
    ext = os.path.splitext(input_path)[1].lower()
    if ext not in IMAGE_EXTENSIONS and ext not in VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported file format '{ext}'.")

    os.makedirs(diag_dir, exist_ok=True)
    is_image = ext in IMAGE_EXTENSIONS
    out_ext = ".jpg" if is_image else ".mp4"
    out_false = os.path.join(diag_dir, f"{run_id}_agn_false{out_ext}")
    out_true = os.path.join(diag_dir, f"{run_id}_agn_true{out_ext}")
    report_path = os.path.join(diag_dir, f"{run_id}_comparison.json")

    runner = run_image_inference if is_image else run_video_inference
    res_false = runner(input_path, out_false, conf=conf, iou=iou, agnostic_nms=False, postproc=False)
    res_true = runner(input_path, out_true, conf=conf, iou=iou, agnostic_nms=True, postproc=False)
    deltas = _compute_comparison_deltas(res_false, res_true, is_image)

    comparison = {
        "media_type": "image" if is_image else "video",
        "input_path": input_path,
        "report_path": report_path,
        "shared_settings": {
            "model_path": MODEL_PATH,
            "imgsz": 640,
            "conf": float(conf),
            "iou": float(iou),
        },
        "metric_notes": {
            "missed_detections_proxy": "zero_det_frames (0 boxes) and one_det_frames (1 box on 2-player court) for unlabeled videos.",
            "duplicate_boxes": "overlapping box pairs in the same frame with IoU >= 0.50.",
            "false_positives_proxy": "three_plus_frames (>=3 boxes) and excess_detections_over_2 (extra boxes beyond 2 per frame) for unlabeled videos.",
        },
        "agnostic_nms_false": res_false,
        "agnostic_nms_true": res_true,
        "deltas_true_minus_false": deltas,
    }
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(comparison, fh, indent=2)
    return comparison


def run_postproc_comparison(
    input_path: str,
    diag_dir: str,
    run_id: str,
    conf: float = 0.25,
    iou: float = 0.6,
    agnostic_nms: bool = True,
) -> Dict:
    """Compare raw YOLO predictions (postproc=False) vs 3-stage post-processing (postproc=True)."""
    ext = os.path.splitext(input_path)[1].lower()
    if ext not in IMAGE_EXTENSIONS and ext not in VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported file format '{ext}'.")

    os.makedirs(diag_dir, exist_ok=True)
    is_image = ext in IMAGE_EXTENSIONS
    out_ext = ".jpg" if is_image else ".mp4"
    out_base = os.path.join(diag_dir, f"{run_id}_baseline{out_ext}")
    out_post = os.path.join(diag_dir, f"{run_id}_postproc{out_ext}")
    report_path = os.path.join(diag_dir, f"{run_id}_postproc_comparison.json")

    runner = run_image_inference if is_image else run_video_inference
    res_base = runner(input_path, out_base, conf=conf, iou=iou, agnostic_nms=agnostic_nms, postproc=False)
    res_post = runner(input_path, out_post, conf=conf, iou=iou, agnostic_nms=agnostic_nms, postproc=True)
    deltas = _compute_comparison_deltas(res_base, res_post, is_image)

    comparison = {
        "media_type": "image" if is_image else "video",
        "input_path": input_path,
        "report_path": report_path,
        "shared_settings": {
            "model_path": MODEL_PATH,
            "imgsz": 640,
            "conf": float(conf),
            "iou": float(iou),
            "agnostic_nms": bool(agnostic_nms),
        },
        "postproc_rules": {
            "stage1": "Suppress pairs with IoU > 0.50 or IoMin >= 0.55; keep full-body box if area >= 1.35x nested box.",
            "stage2": "Wide-court broadcast check (symmetric sidelines + far/near horizontal court lines) -> filter back-wall, bottom-edge, and outer-sideline FPs.",
            "stage3": "Preserve predicted player / active_player classes without forced active count or top-2 truncation.",
        },
        "baseline": res_base,
        "postproc": res_post,
        "deltas_postproc_minus_baseline": deltas,
    }
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(comparison, fh, indent=2)
    return comparison
