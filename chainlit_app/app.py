import os
import re
import shutil
import time
import uuid

import chainlit as cl
from chainlit.input_widget import Slider, Switch

from inference import (
    IMAGE_EXTENSIONS,
    MODEL_PATH,
    VIDEO_EXTENSIONS,
    get_device,
    load_model,
    run_image_inference,
    run_nms_comparison,
    run_postproc_comparison,
    run_video_inference,
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOADS_DIR = os.path.join(APP_DIR, "uploads")
OUTPUTS_DIR = os.path.join(APP_DIR, "outputs")
DIAG_DIR = os.path.join(APP_DIR, "diagnostics_stage1")
DIAG_POSTPROC_DIR = os.path.join(APP_DIR, "diagnostics_postproc")
os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)
os.makedirs(DIAG_DIR, exist_ok=True)
os.makedirs(DIAG_POSTPROC_DIR, exist_ok=True)


def _safe_filename(name: str) -> str:
    base = os.path.basename(name or "upload")
    return re.sub(r"[^A-Za-z0-9._-]", "_", base)


def _fmt_delta(val: int) -> str:
    return f"+{val}" if val > 0 else str(val)


def _format_image_comparison(orig_name: str, comp: dict) -> str:
    rf = comp["agnostic_nms_false"]
    rt = comp["agnostic_nms_true"]
    d = comp["deltas_true_minus_false"]
    s = comp["shared_settings"]
    return (
        f"### Stage 1 NMS Comparison (Image): `{orig_name}`\n"
        f"- **Shared Settings**: `imgsz={s['imgsz']}`, `conf={s['conf']:.2f}`, `iou={s['iou']:.2f}` | **Device**: `{rf['device']}`\n"
        f"- **Resolution**: `{rf['width']}×{rf['height']}` | **Saved Folder**: `diagnostics_stage1/`\n\n"
        "| Metric | `agnostic_nms=False` | `agnostic_nms=True` | Delta (`True - False`) |\n"
        "| :--- | :---: | :---: | :---: |\n"
        f"| Total detections | `{rf['total_detections']}` | `{rt['total_detections']}` | `{_fmt_delta(d['total_detections'])}` |\n"
        f"| `player` (green) | `{rf['class_counts']['player']}` | `{rt['class_counts']['player']}` | `{_fmt_delta(d['player'])}` |\n"
        f"| `active_player` (red) | `{rf['class_counts']['active_player']}` | `{rt['class_counts']['active_player']}` | `{_fmt_delta(d['active_player'])}` |\n"
        f"| Duplicate pairs (`IoU ≥ 0.50`) | `{rf['duplicate_pairs_iou50']}` | `{rt['duplicate_pairs_iou50']}` | `{_fmt_delta(d['duplicate_pairs_iou50'])}` |\n"
        f"| Excess detections (`> 2` boxes, FP proxy) | `{rf['excess_detections_over_2']}` | `{rt['excess_detections_over_2']}` | `{_fmt_delta(d['excess_detections_over_2'])}` |\n"
        f"| Processing time (`s`) | `{rf['elapsed_sec']}` | `{rt['elapsed_sec']}` | — |\n\n"
        f"- **Outputs**: `{os.path.basename(rf['output_path'])}` (`False`) | `{os.path.basename(rt['output_path'])}` (`True`)"
    )


def _format_postproc_image_comparison(orig_name: str, comp: dict) -> str:
    rb = comp["baseline"]
    rp = comp["postproc"]
    d = comp["deltas_postproc_minus_baseline"]
    s = comp["shared_settings"]
    s2 = rp["stage2_dropped_reasons"]
    return (
        f"### Post-Processing Comparison (Image): `{orig_name}`\n"
        f"- **Shared Settings**: `imgsz={s['imgsz']}`, `conf={s['conf']:.2f}`, `iou={s['iou']:.2f}`, "
        f"`agnostic_nms={s['agnostic_nms']}` | **Wide Court**: `{rp['wide_court_detected']}`\n"
        f"- **Saved Folder**: `diagnostics_postproc/`\n\n"
        "| Metric | Baseline (`postproc=False`) | 3-Stage PostProc (`True`) | Delta |\n"
        "| :--- | :---: | :---: | :---: |\n"
        f"| Total detections | `{rb['total_detections']}` | `{rp['total_detections']}` | `{_fmt_delta(d['total_detections'])}` |\n"
        f"| `player` (green) | `{rb['class_counts']['player']}` | `{rp['class_counts']['player']}` | `{_fmt_delta(d['player'])}` |\n"
        f"| `active_player` (red) | `{rb['class_counts']['active_player']}` | `{rp['class_counts']['active_player']}` | `{_fmt_delta(d['active_player'])}` |\n"
        f"| Duplicate pairs (`IoU >= 0.50`) | `{rb['duplicate_pairs_iou50']}` | `{rp['duplicate_pairs_iou50']}` | `{_fmt_delta(d['duplicate_pairs_iou50'])}` |\n"
        f"| Nested pairs (`IoMin >= 0.55`) | `{rb['nested_pairs_iomin55']}` | `{rp['nested_pairs_iomin55']}` | `{_fmt_delta(d['nested_pairs_iomin55'])}` |\n"
        f"| Excess detections (`> 2`) | `{rb['excess_detections_over_2']}` | `{rp['excess_detections_over_2']}` | `{_fmt_delta(d['excess_detections_over_2'])}` |\n\n"
        f"- **Stage 1 Suppressed**: `{rp['stage1_suppressed']}` (`larger_kept={rp['stage1_swapped_to_larger']}`) | "
        f"**Stage 2 Filtered**: `{rp['stage2_dropped_total']}` (`far_wall={s2['above_far_baseline']}`, "
        f"`bottom_edge={s2['bottom_edge_personnel']}`, `sideline={s2['outer_sideline']}`)"
    )


def _format_postproc_video_comparison(orig_name: str, comp: dict) -> str:
    rb = comp["baseline"]
    rp = comp["postproc"]
    d = comp["deltas_postproc_minus_baseline"]
    s = comp["shared_settings"]
    s2 = rp["stage2_dropped_reasons"]
    n = rb["frames_processed"]
    wb, wp = rb["wide_frame_box_hist"], rp["wide_frame_box_hist"]
    return (
        f"### Post-Processing Comparison (Video): `{orig_name}`\n"
        f"- **Shared Settings**: `imgsz={s['imgsz']}`, `conf={s['conf']:.2f}`, `iou={s['iou']:.2f}`, "
        f"`agnostic_nms={s['agnostic_nms']}`\n"
        f"- **Video Info**: `{n}` frames (`{rp['wide_court_frames']}` wide-court, `{rp['non_wide_frames']}` close-up/other), "
        f"`{rb['width']}×{rb['height']}`, `{rb['fps']} fps` | **Device**: `{rb['device']}`\n\n"
        "| Metric | Baseline (`postproc=False`) | 3-Stage PostProc (`True`) | Delta |\n"
        "| :--- | :---: | :---: | :---: |\n"
        f"| Total detections | `{rb['total_detections']}` | `{rp['total_detections']}` | `{_fmt_delta(d['total_detections'])}` |\n"
        f"| `player` (green) | `{rb['class_counts']['player']}` | `{rp['class_counts']['player']}` | `{_fmt_delta(d['player'])}` |\n"
        f"| `active_player` (red) | `{rb['class_counts']['active_player']}` | `{rp['class_counts']['active_player']}` | `{_fmt_delta(d['active_player'])}` |\n"
        f"| All `3+` detection frames | `{rb['three_plus_frames']}` | `{rp['three_plus_frames']}` | `{_fmt_delta(d['three_plus_frames'])}` |\n"
        f"| Wide-court `3+` frames | `{wb['3+']}` | `{wp['3+']}` | `{_fmt_delta(d['wide_court_3plus_frames'])}` |\n"
        f"| Wide-court `2` / `1` / `0` frames | `{wb['2']}` / `{wb['1']}` / `{wb['0']}` | `{wp['2']}` / `{wp['1']}` / `{wp['0']}` | — |\n"
        f"| Excess boxes (`> 2` per frame) | `{rb['excess_detections_over_2']}` | `{rp['excess_detections_over_2']}` | `{_fmt_delta(d['excess_detections_over_2'])}` |\n"
        f"| Duplicate frames (`IoU >= 0.50`) | `{rb['duplicate_overlap_frames_iou50']}` | `{rp['duplicate_overlap_frames_iou50']}` | `{_fmt_delta(d['duplicate_overlap_frames_iou50'])}` |\n"
        f"| Nested frames (`IoMin >= 0.55`) | `{rb['nested_overlap_frames_iomin55']}` | `{rp['nested_overlap_frames_iomin55']}` | `{_fmt_delta(d['nested_overlap_frames_iomin55'])}` |\n"
        f"| Frames with `>= 2 active_player` | `{rb['multi_active_frames']}` | `{rp['multi_active_frames']}` | `{_fmt_delta(d['multi_active_frames'])}` |\n"
        f"| Processing time (`s`) / FPS | `{rb['elapsed_sec']}s` (`{rb['avg_fps']}`) | `{rp['elapsed_sec']}s` (`{rp['avg_fps']}`) | — |\n\n"
        f"- **Stage 1 Suppressed**: `{rp['stage1_suppressed']}` (`larger_kept={rp['stage1_swapped_to_larger']}`, "
        f"`cls_diff={rp['stage1_class_mismatch']}`) | "
        f"**Stage 2 Filtered (wide-court only)**: `{rp['stage2_dropped_total']}` (`far_wall={s2['above_far_baseline']}`, "
        f"`bottom_edge={s2['bottom_edge_personnel']}`, `sideline={s2['outer_sideline']}`)\n"
        f"- **Outputs (`diagnostics_postproc/`)**: `{os.path.basename(rb['output_path'])}` | `{os.path.basename(rp['output_path'])}` | `{os.path.basename(comp['report_path'])}`"
    )


def _format_video_comparison(orig_name: str, comp: dict) -> str:
    rf = comp["agnostic_nms_false"]
    rt = comp["agnostic_nms_true"]
    d = comp["deltas_true_minus_false"]
    s = comp["shared_settings"]
    n = rf["frames_processed"]
    return (
        f"### Stage 1 NMS Comparison (Video): `{orig_name}`\n"
        f"- **Shared Settings**: `imgsz={s['imgsz']}`, `conf={s['conf']:.2f}`, `iou={s['iou']:.2f}` (only `agnostic_nms` changed)\n"
        f"- **Video Info**: `{n}` frames, `{rf['width']}×{rf['height']}`, `{rf['fps']} fps` (`{rf['duration_sec']} s`) | **Device**: `{rf['device']}`\n\n"
        "| Metric | `agnostic_nms=False` | `agnostic_nms=True` | Delta (`True - False`) |\n"
        "| :--- | :---: | :---: | :---: |\n"
        f"| Total detections | `{rf['total_detections']}` | `{rt['total_detections']}` | `{_fmt_delta(d['total_detections'])}` |\n"
        f"| `player` (green) | `{rf['class_counts']['player']}` | `{rt['class_counts']['player']}` | `{_fmt_delta(d['player'])}` |\n"
        f"| `active_player` (red) | `{rf['class_counts']['active_player']}` | `{rt['class_counts']['active_player']}` | `{_fmt_delta(d['active_player'])}` |\n"
        f"| `0`-detection frames *(missed both proxy)* | `{rf['zero_det_frames']}` | `{rt['zero_det_frames']}` | `{_fmt_delta(d['zero_det_frames'])}` |\n"
        f"| `1`-detection frames *(missed 1 player proxy)* | `{rf['one_det_frames']}` | `{rt['one_det_frames']}` | `{_fmt_delta(d['one_det_frames'])}` |\n"
        f"| `2`-detection frames *(expected court count)* | `{rf['two_det_frames']}` | `{rt['two_det_frames']}` | `{_fmt_delta(d['two_det_frames'])}` |\n"
        f"| `3+` detection frames *(extra/FP proxy)* | `{rf['three_plus_frames']}` | `{rt['three_plus_frames']}` | `{_fmt_delta(d['three_plus_frames'])}` |\n"
        f"| Excess boxes (`> 2` per frame, FP proxy) | `{rf['excess_detections_over_2']}` | `{rt['excess_detections_over_2']}` | `{_fmt_delta(d['excess_detections_over_2'])}` |\n"
        f"| Duplicate frames (`IoU ≥ 0.50`) | `{rf['duplicate_overlap_frames_iou50']}` | `{rt['duplicate_overlap_frames_iou50']}` | `{_fmt_delta(d['duplicate_overlap_frames_iou50'])}` |\n"
        f"| Duplicate overlapping box pairs (`IoU ≥ 0.50`) | `{rf['total_duplicate_pairs_iou50']}` | `{rt['total_duplicate_pairs_iou50']}` | `{_fmt_delta(d['total_duplicate_pairs_iou50'])}` |\n"
        f"| Frames with `≥ 2 active_player` | `{rf['multi_active_frames']}` | `{rt['multi_active_frames']}` | `{_fmt_delta(d['multi_active_frames'])}` |\n"
        f"| Processing time (`s`) / FPS | `{rf['elapsed_sec']}s` (`{rf['avg_fps']}`) | `{rt['elapsed_sec']}s` (`{rt['avg_fps']}`) | — |\n\n"
        "_Note: Because uploaded videos have no ground-truth labels, `0`/`1`-detection frames estimate missed-player frequency and `3+` detection / excess boxes (`>2`/frame) estimate potential false positives + splits._\n"
        f"- **Diagnostic Outputs (`diagnostics_stage1/`)**: `{os.path.basename(rf['output_path'])}` (`False`) | `{os.path.basename(rt['output_path'])}` (`True`) | `{os.path.basename(comp['report_path'])}`"
    )


def _build_comparison_elements(res_a: dict, res_b: dict, rep_path: str, label_a: str, label_b: str, is_image: bool) -> list:
    out_a = res_a["output_path"]
    out_b = res_b["output_path"]
    media_cls = cl.Image if is_image else cl.Video
    return [
        media_cls(name=f"{label_a}_{os.path.basename(out_a)}", path=out_a, display="inline"),
        media_cls(name=f"{label_b}_{os.path.basename(out_b)}", path=out_b, display="inline"),
        cl.File(name=os.path.basename(out_a), path=out_a, display="inline"),
        cl.File(name=os.path.basename(out_b), path=out_b, display="inline"),
        cl.File(name=os.path.basename(rep_path), path=rep_path, display="inline"),
    ]


@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("conf", 0.25)
    cl.user_session.set("agnostic_nms", True)
    cl.user_session.set("postproc", True)
    cl.user_session.set("compare_nms", False)
    cl.user_session.set("compare_postproc", False)

    await cl.ChatSettings([
        Slider(
            id="conf",
            label="Confidence Threshold",
            initial=0.25,
            min=0.05,
            max=0.90,
            step=0.05,
        ),
        Switch(
            id="agnostic_nms",
            label="Class-Agnostic NMS (for single-run & post-processing modes)",
            initial=True,
        ),
        Switch(
            id="postproc",
            label="Enable 3-Stage Post-Processing (Containment + Wide-Court Off-Court Filter)",
            initial=True,
        ),
        Switch(
            id="compare_postproc",
            label="Compare Baseline vs 3-Stage Post-Processing (saves to diagnostics_postproc/)",
            initial=False,
        ),
        Switch(
            id="compare_nms",
            label="Compare agnostic_nms=False vs True (saves both to diagnostics_stage1/)",
            initial=False,
        ),
    ]).send()

    try:
        await cl.make_async(load_model)()
        _, device_label = get_device()
        status_line = f"Model loaded on **{device_label}**"
    except Exception as exc:
        status_line = f"Model load warning: `{exc}`"

    await cl.Message(
        content=(
            "### Tennis Player & Active Player Detection (YOLOv8n)\n"
            f"- **Checkpoint**: `{MODEL_PATH}`\n"
            f"- **Status**: {status_line}\n"
            "- **Classes**: `player` (**green** box) | `active_player` (**red** box)\n"
            "- **Default Mode**: Single-run inference (`conf=0.25`, `iou=0.60`, `agnostic_nms=True`, `postproc=True`).\n"
            "- **Comparison Modes** (via settings gear icon): compare **Baseline vs 3-Stage Post-Processing** (`diagnostics_postproc/`) "
            "or **agnostic_nms=False vs True** (`diagnostics_stage1/`).\n\n"
            "Upload any tennis **image** (`.jpg`, `.png`, `.bmp`, `.webp`) or **video** "
            "(`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`) using the attachment icon below."
        )
    ).send()


@cl.on_settings_update
async def on_settings_update(settings: dict):
    cl.user_session.set("conf", float(settings.get("conf", 0.25)))
    cl.user_session.set("agnostic_nms", bool(settings.get("agnostic_nms", True)))
    cl.user_session.set("postproc", bool(settings.get("postproc", True)))
    cl.user_session.set("compare_nms", bool(settings.get("compare_nms", False)))
    cl.user_session.set("compare_postproc", bool(settings.get("compare_postproc", False)))
    await cl.Message(
        content=(
            f"Updated inference settings: `conf={cl.user_session.get('conf'):.2f}`, "
            f"`agnostic_nms={cl.user_session.get('agnostic_nms')}`, "
            f"`postproc={cl.user_session.get('postproc')}`, "
            f"`compare_postproc={cl.user_session.get('compare_postproc')}`, "
            f"`compare_nms={cl.user_session.get('compare_nms')}`."
        )
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    if not message.elements:
        await cl.Message(
            content=(
                "Please attach a tennis **image** (`.jpg`, `.png`, `.bmp`, `.webp`) or "
                "**video** (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`) to run detection."
            )
        ).send()
        return

    conf = float(cl.user_session.get("conf", 0.25))
    agnostic_nms = bool(cl.user_session.get("agnostic_nms", True))
    postproc = bool(cl.user_session.get("postproc", True))
    compare_nms = bool(cl.user_session.get("compare_nms", False))
    compare_postproc = bool(cl.user_session.get("compare_postproc", False))

    for elem in message.elements:
        src_path = getattr(elem, "path", None)
        orig_name = getattr(elem, "name", None) or (os.path.basename(src_path) if src_path else "file")
        if not src_path or not os.path.exists(src_path):
            await cl.Message(content=f"Could not access uploaded file `{orig_name}`.").send()
            continue

        ext = os.path.splitext(orig_name)[1].lower()
        if not ext:
            ext = os.path.splitext(src_path)[1].lower()

        if ext not in IMAGE_EXTENSIONS and ext not in VIDEO_EXTENSIONS:
            await cl.Message(
                content=(
                    f"Unsupported file `{orig_name}` (`{ext or 'no extension'}`).\n"
                    f"- Supported images: `{', '.join(sorted(IMAGE_EXTENSIONS))}`\n"
                    f"- Supported videos: `{', '.join(sorted(VIDEO_EXTENSIONS))}`"
                )
            ).send()
            continue

        run_id = f"{int(time.time())}_{uuid.uuid4().hex[:6]}"
        safe_name = _safe_filename(orig_name)
        stem = os.path.splitext(safe_name)[0]
        saved_upload = os.path.join(UPLOADS_DIR, f"{run_id}_{safe_name}")
        shutil.copy2(src_path, saved_upload)
        is_image = ext in IMAGE_EXTENSIONS

        if compare_postproc:
            status_msg = await cl.Message(
                content=(
                    f"Running Baseline vs 3-Stage Post-Processing comparison on `{orig_name}` "
                    f"(`conf={conf:.2f}`, `iou=0.60`, `agnostic_nms={agnostic_nms}`)..."
                )
            ).send()
            diag_run_id = f"{run_id}_{stem}"
            try:
                comp = await cl.make_async(run_postproc_comparison)(
                    saved_upload, DIAG_POSTPROC_DIR, diag_run_id, conf=conf, iou=0.6, agnostic_nms=agnostic_nms
                )
            except Exception as exc:
                status_msg.content = f"Post-processing comparison failed for `{orig_name}`: `{exc}`"
                await status_msg.update()
                continue

            status_msg.content = (
                _format_postproc_image_comparison(orig_name, comp)
                if is_image
                else _format_postproc_video_comparison(orig_name, comp)
            )
            status_msg.elements = _build_comparison_elements(
                comp["baseline"], comp["postproc"], comp["report_path"], "baseline", "postproc", is_image
            )
            await status_msg.update()
            continue

        if compare_nms:
            status_msg = await cl.Message(
                content=(
                    f"Running Stage 1 comparison on `{orig_name}` "
                    f"(`conf={conf:.2f}`, `iou=0.60`, `agnostic_nms=False` vs `True`)..."
                )
            ).send()
            diag_run_id = f"{run_id}_{stem}"
            try:
                comp = await cl.make_async(run_nms_comparison)(
                    saved_upload, DIAG_DIR, diag_run_id, conf=conf, iou=0.6
                )
            except Exception as exc:
                status_msg.content = f"Comparison inference failed for `{orig_name}`: `{exc}`"
                await status_msg.update()
                continue

            status_msg.content = (
                _format_image_comparison(orig_name, comp)
                if is_image
                else _format_video_comparison(orig_name, comp)
            )
            status_msg.elements = _build_comparison_elements(
                comp["agnostic_nms_false"], comp["agnostic_nms_true"], comp["report_path"], "agn_false", "agn_true", is_image
            )
            await status_msg.update()
            continue

        if is_image:
            status_msg = await cl.Message(content=f"Running YOLOv8n image inference on `{orig_name}`...").send()
            out_name = f"{run_id}_{stem}_pred.jpg"
            out_path = os.path.join(OUTPUTS_DIR, out_name)

            try:
                info = await cl.make_async(run_image_inference)(
                    saved_upload, out_path, conf=conf, iou=0.6, agnostic_nms=agnostic_nms, postproc=postproc
                )
            except Exception as exc:
                status_msg.content = f"Image inference failed for `{orig_name}`: `{exc}`"
                await status_msg.update()
                continue

            det_lines = [
                f"  - `{d['class']}` (`{d['confidence']:.2f}`) at `{d['bbox_xyxy']}`"
                for d in info["detections"]
            ]
            det_block = "\n".join(det_lines) if det_lines else "  - None"

            status_msg.content = (
                f"**Image Inference Complete:** `{orig_name}`\n"
                f"- **Resolution**: `{info['width']}×{info['height']}` | **Wide Court**: `{info['wide_court_detected']}` | **Device**: `{info['device']}`\n"
                f"- **Detections**: **{info['total_detections']}** "
                f"(`player`: `{info['class_counts']['player']}`, `active_player`: `{info['class_counts']['active_player']}`)\n"
                f"- **Duplicate Pairs (`IoU ≥ 0.50`)**: `{info['duplicate_pairs_iou50']}` | **Nested (`IoMin ≥ 0.55`)**: `{info['nested_pairs_iomin55']}` | **Excess (`>2`)**: `{info['excess_detections_over_2']}`\n"
                f"- **PostProc**: `{postproc}` (Stage 1 suppressed: `{info['stage1_suppressed']}`, Stage 2 filtered: `{info['stage2_dropped_total']}`)\n"
                f"- **Processing Time**: `{info['elapsed_sec']} s` (`conf={conf:.2f}`, `agnostic_nms={agnostic_nms}`)\n"
                f"{det_block}"
            )
            status_msg.elements = [
                cl.Image(name=out_name, path=out_path, display="inline"),
                cl.File(name=out_name, path=out_path, display="inline"),
            ]
            await status_msg.update()

        else:
            status_msg = await cl.Message(
                content=f"Processing video `{orig_name}` (this may take a few seconds depending on length)..."
            ).send()
            out_name = f"{run_id}_{stem}_pred.mp4"
            out_path = os.path.join(OUTPUTS_DIR, out_name)

            try:
                info = await cl.make_async(run_video_inference)(
                    saved_upload, out_path, conf=conf, iou=0.6, agnostic_nms=agnostic_nms, postproc=postproc
                )
            except Exception as exc:
                status_msg.content = f"Video inference failed for `{orig_name}`: `{exc}`"
                await status_msg.update()
                continue

            wb = info["wide_frame_box_hist"]
            status_msg.content = (
                f"**Video Inference Complete:** `{orig_name}`\n"
                f"- **Video Info**: `{info['frames_processed']}` frames (`{info['wide_court_frames']}` wide-court), "
                f"`{info['width']}×{info['height']}`, `{info['fps']} fps` (`{info['duration_sec']} s`) | **Device**: `{info['device']}`\n"
                f"- **Total Detections**: **{info['total_detections']}** "
                f"(`player`: `{info['class_counts']['player']}`, `active_player`: `{info['class_counts']['active_player']}`)\n"
                f"- **All Frames Breakdown**: `0`: `{info['zero_det_frames']}` | `1`: `{info['one_det_frames']}` | "
                f"`2`: `{info['two_det_frames']}` | `3+`: `{info['three_plus_frames']}` "
                f"(Wide-court `3+`: `{wb['3+']}`, `2`: `{wb['2']}`)\n"
                f"- **PostProc**: `{postproc}` (Stage 1 suppressed: `{info['stage1_suppressed']}`, "
                f"Stage 2 filtered: `{info['stage2_dropped_total']}`) | **≥2 Active Frames**: `{info['multi_active_frames']}`\n"
                f"- **Processing Time**: `{info['elapsed_sec']} s` (`{info['avg_fps']} fps`, `conf={conf:.2f}`, `agnostic_nms={agnostic_nms}`)"
            )
            status_msg.elements = [
                cl.Video(name=out_name, path=out_path, display="inline"),
                cl.File(name=out_name, path=out_path, display="inline"),
            ]
            await status_msg.update()
