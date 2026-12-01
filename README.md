# AI Vehicle Detection & Counting

**Outcome:** annotated video with bounding boxes on every vehicle + a live count
(total, per class, and in/out direction), plus a CSV log of each counted vehicle.

## Pipeline
1. **Detect** – YOLOv8 finds cars, motorcycles, buses, trucks in each frame.
2. **Track** – ByteTrack gives each vehicle a persistent ID across frames.
3. **Count** – a vehicle is counted once when its centre crosses the virtual line.

## Setup
```bash
pip install -r requirements.txt
```

## Web Dashboard (Frontend)
Launch the interactive web UI:
```bash
python -m streamlit run app.py
```
Open **`http://localhost:8501`** in your browser. Features:
- Dropdown to pick workspace videos, upload new files, or switch to webcam.
- Visual counting line calibration with instant preview on Frame 0.
- Real-time video player with bounding boxes, tracking IDs, and HUD.
- Live KPI cards, class distribution bar chart, and rolling event table.
- One-click download for `vehicle_counts.csv`.

## CLI Run
```bash
python vehicle_counter.py --source traffic.mp4 --show
python vehicle_counter.py --source 0                         # webcam
python vehicle_counter.py --source 18437773-uhd_3840_2160_50fps.mp4 --line 0.1,0.80,0.95,0.80 --scale 0.5
python vehicle_counter.py --source traffic.mp4 --model yolov8s.pt --conf 0.4
```

| Option | Meaning |
|---|---|
| `--model` | `yolov8n` (fastest) → `yolov8x` (most accurate) |
| `--line` | counting line `x1,y1,x2,y2` as 0–1 fractions of the frame |
| `--scale` | frame scale factor (e.g. `0.5` converts 4K to 1080p for fast CPU processing) |
| `--max-frames` | max frames to process (`0` for all) |
| `--conf` | detection confidence threshold |
| `--show` | live preview; press `q` to quit |

Outputs: `output.mp4` (annotated video) and `counts.csv` (frame, time, id, class, direction).

## Tips for accuracy
- Place the line where vehicles are clearly visible and not overlapping heavily.
- Use a fixed, elevated camera angle; use `yolov8s/m` for dense traffic.
- Lower `--conf` if vehicles are missed; raise it if there are false detections.
- For better results on your own roads, fine-tune on a custom dataset
  (`yolo train data=your.yaml model=yolov8n.pt epochs=50`).

## Ideas to extend
Speed estimation, lane-wise counting, number-plate recognition, a Streamlit dashboard.
