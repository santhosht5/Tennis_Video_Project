# Tennis YOLOv8n Chainlit Interface

Simple local web interface for testing `D:\real_video_project\runs\yolov8n_tennis_corrected_v1\weights\best.pt` on unseen tennis images and videos.

## Classes
- **Class `0` (`player`)**: Green bounding box
- **Class `1` (`active_player`)**: Red bounding box

## Launch Locally

From `D:\real_video_project\chainlit_app`:

```powershell
D:\real_video_project\.venv_yolo\Scripts\chainlit.exe run app.py --host 127.0.0.1 --port 8000
```

Then open: `http://127.0.0.1:8000`

## Folders
- `uploads/` — Uploaded raw images/videos
- `outputs/` — Generated annotated predictions (`.jpg` / browser-playable H.264 `.mp4`)
