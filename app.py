"""
AI Vehicle Detection & Counting - Streamlit Dashboard
----------------------------------------------------
Real-time dashboard for YOLOv8 + ByteTrack vehicle detection,
persistent ID tracking, line crossing detection, and analytics.
"""

import os
import glob
import time
import tempfile
from collections import defaultdict
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

# ----------------- PAGE CONFIG -----------------
st.set_page_config(
    page_title="AI Vehicle Counter Dashboard",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------- CUSTOM CSS -----------------
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
        color: #1E293B;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .metric-title {
        font-size: 0.85rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
    }
    .metric-val {
        font-size: 1.8rem;
        font-weight: 700;
        color: #0F172A;
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- CONSTANTS -----------------
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
COLORS = {
    "car": (0, 200, 0),        # Green
    "motorcycle": (0, 165, 255),# Orange
    "bus": (255, 120, 0),       # Blue
    "truck": (0, 0, 255)        # Red
}

def side_of_line(pt, a, b):
    """2D cross-product to determine which side of line a->b the point is on."""
    return (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0])


def draw_hud(frame, unique_totals, line_totals, directions, current_fps):
    """Draws a semi-transparent HUD panel on top-left of the frame."""
    lines = [
        f"TOTAL DETECTED: {sum(unique_totals.values())}",
        f"Cars: {unique_totals['car']} | Buses: {unique_totals['bus']}",
        f"Trucks: {unique_totals['truck']} | Moto: {unique_totals['motorcycle']}",
        f"Crossed Line: {sum(line_totals.values())} (IN:{directions['in']} OUT:{directions['out']})",
        f"FPS: {current_fps:.1f}"
    ]
    h = 26 * len(lines) + 14
    overlay = frame.copy()
    cv2.rectangle(overlay, (12, 12), (320, 12 + h), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    for i, text in enumerate(lines):
        color = (255, 255, 255)
        if i == 0:
            color = (0, 255, 255)
        elif i == 3:
            color = (0, 200, 255)
        cv2.putText(frame, text, (22, 36 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62, color, 2, cv2.LINE_AA)


# ----------------- SIDEBAR -----------------
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/traffic-jam.png", width=64)
    st.title("Settings")

    # 1. Source Selection
    st.subheader("1. Video Source")
    existing_videos = glob.glob("*.mp4") + glob.glob("*.avi") + glob.glob("*.mov")
    source_type = st.radio("Choose input source:", ["Existing File", "Upload Video", "Webcam"])

    video_path = None
    if source_type == "Existing File":
        if existing_videos:
            chosen_file = st.selectbox("Select a video file:", existing_videos)
            video_path = chosen_file
        else:
            st.warning("No video files found in workspace folder.")
    elif source_type == "Upload Video":
        uploaded_file = st.file_uploader("Upload video file", type=["mp4", "avi", "mov", "mkv"])
        if uploaded_file is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded_file.read())
            video_path = tfile.name
    else:
        cam_idx = st.number_input("Webcam Device Index", min_value=0, max_value=5, value=0)
        video_path = int(cam_idx)

    # 2. Model & Inference Settings
    st.subheader("2. Model & Performance")
    model_choice = st.selectbox("Model Weights", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"], index=0)
    conf_thresh = st.slider("Confidence Threshold", 0.10, 0.90, 0.35, 0.05)
    scale_factor = st.slider("Resolution Scale Factor", 0.25, 1.0, 0.50, 0.05, 
                             help="0.5 scales 4K down to 1080p for much faster processing on CPU.")
    max_frames = st.number_input("Max Frames (0 for entire video)", min_value=0, max_value=100000, value=0, step=100)

    # 3. Virtual Counting Line
    st.subheader("3. Virtual Counting Line")
    st.markdown("Coordinates as fraction of frame (0.0 to 1.0):")
    c1, c2 = st.columns(2)
    with c1:
        lx1 = st.slider("Start X", 0.0, 1.0, 0.10, 0.02)
        ly1 = st.slider("Start Y", 0.0, 1.0, 0.80, 0.02)
    with c2:
        lx2 = st.slider("End X", 0.0, 1.0, 0.95, 0.02)
        ly2 = st.slider("End Y", 0.0, 1.0, 0.80, 0.02)


# ----------------- MAIN AREA -----------------
st.markdown('<div class="main-header">🚗 AI Vehicle Detection & Counting</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Multi-class vehicle detection with YOLOv8, ByteTrack ID persistence, and virtual line-crossing analytics.</div>', unsafe_allow_html=True)

# Preview Line Overlay Tab / Expander
if video_path is not None and source_type != "Webcam":
    with st.expander("📍 Preview & Calibrate Counting Line on Frame 0", expanded=False):
        cap_preview = cv2.VideoCapture(video_path)
        ret, prev_frame = cap_preview.read()
        cap_preview.release()
        if ret:
            H, W = prev_frame.shape[:2]
            pA = (int(lx1 * W), int(ly1 * H))
            pB = (int(lx2 * W), int(ly2 * H))
            preview_img = prev_frame.copy()
            cv2.line(preview_img, pA, pB, (0, 255, 255), max(3, int(W / 400)))
            cv2.circle(preview_img, pA, max(6, int(W / 250)), (0, 165, 255), -1)
            cv2.circle(preview_img, pB, max(6, int(W / 250)), (0, 165, 255), -1)
            cv2.putText(preview_img, "COUNTING LINE", (pA[0], max(pA[1] - 15, 30)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
            preview_rgb = cv2.cvtColor(preview_img, cv2.COLOR_BGR2RGB)
            st.image(preview_rgb, caption=f"Video Resolution: {W}x{H} | Line: ({pA[0]},{pA[1]}) -> ({pB[0]},{pB[1]})", use_container_width=True)
        else:
            st.error("Unable to read preview frame from video.")

# Action Buttons
btn_col1, btn_col2, _ = st.columns([1, 1, 3])
with btn_col1:
    start_btn = st.button("▶️ Start Processing", type="primary")
with btn_col2:
    stop_btn = st.button("⏹️ Stop")

if "stop_processing" not in st.session_state:
    st.session_state["stop_processing"] = False

if stop_btn:
    st.session_state["stop_processing"] = True

# Dashboard Layout
metrics_placeholder = st.empty()
with metrics_placeholder.container():
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Total Detected", 0)
    m2.metric("🚗 Cars", 0)
    m3.metric("🚌 Buses", 0)
    m4.metric("🚚 Trucks", 0)
    m5.metric("🏁 Crossed Line", 0)
    m6.metric("Active on Screen", 0)

st.info("💡 **How Counting Works:** **Total Detected** registers all unique vehicles tracked by AI. **Crossed Line** triggers when a vehicle physically drives over the yellow virtual line (traffic in this video is stopped at a red light for the first ~11 seconds).")

content_col1, content_col2 = st.columns([1.6, 1])

with content_col1:
    st.subheader("Live Video Stream")
    video_placeholder = st.empty()
    progress_bar = st.progress(0.0)
    status_text = st.empty()

with content_col2:
    st.subheader("Real-Time Analytics")
    chart_placeholder = st.empty()
    st.subheader("Event Log")
    table_placeholder = st.empty()

# Run Inference Loop
if start_btn and video_path is not None:
    st.session_state["stop_processing"] = False
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        st.error(f"Cannot open video source: {video_path}")
        st.stop()

    W_orig = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H_orig = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_orig = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    W = int(W_orig * scale_factor)
    H = int(H_orig * scale_factor)

    A = (int(lx1 * W), int(ly1 * H))
    B = (int(lx2 * W), int(ly2 * H))

    output_video_path = "output_processed.mp4"
    writer = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_orig, (W, H))

    try:
        model = YOLO(model_choice)
    except Exception as e:
        st.error(f"Error loading YOLO model: {e}")
        st.stop()

    prev_side = {}
    counted = set()
    unique_seen = {}                 # track_id -> class
    unique_totals = defaultdict(int) # class -> count of unique IDs seen
    line_totals = defaultdict(int)   # class -> count crossed line
    for k in VEHICLE_CLASSES.values():
        unique_totals[k] = 0
        line_totals[k] = 0
    directions = {"in": 0, "out": 0}
    event_logs = []

    frame_no = 0
    t0 = time.time()
    last_ui_update = 0

    limit = max_frames if max_frames > 0 else (total_frames if total_frames > 0 else None)

    while True:
        if st.session_state.get("stop_processing", False):
            st.warning("Processing stopped by user.")
            break

        if limit and frame_no >= limit:
            break

        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1

        if scale_factor != 1.0:
            frame = cv2.resize(frame, (W, H))

        res = model.track(frame, persist=True, tracker="bytetrack.yaml",
                          classes=list(VEHICLE_CLASSES), conf=conf_thresh,
                          verbose=False)[0]

        active_classes = defaultdict(int)
        active_count = 0
        if res.boxes is not None and res.boxes.id is not None:
            boxes = res.boxes.xyxy.cpu().numpy().astype(int)
            ids = res.boxes.id.cpu().numpy().astype(int)
            clss = res.boxes.cls.cpu().numpy().astype(int)
            active_count = len(boxes)

            for (x1, y1, x2, y2), tid, c in zip(boxes, ids, clss):
                name = VEHICLE_CLASSES[c]
                active_classes[name] += 1
                color = COLORS[name]
                center = ((x1 + x2) // 2, (y1 + y2) // 2)

                # Register every unique vehicle detected
                if tid not in unique_seen:
                    unique_seen[tid] = name
                    unique_totals[name] += 1

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{name} #{tid}", (x1, max(y1 - 6, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
                cv2.circle(frame, center, 4, color, -1)

                # Line crossing logic
                s = side_of_line(center, A, B)
                if tid in prev_side and tid not in counted and prev_side[tid] * s < 0:
                    dir_label = "in" if s > 0 else "out"
                    counted.add(tid)
                    line_totals[name] += 1
                    directions[dir_label] += 1
                    event_logs.append({
                        "frame": frame_no,
                        "time_s": round(frame_no / fps_orig, 2),
                        "track_id": int(tid),
                        "class": name,
                        "direction": dir_label
                    })
                prev_side[tid] = s

        # Draw counting line & HUD
        cv2.line(frame, A, B, (0, 255, 255), 3)
        cur_elapsed = time.time() - t0
        cur_fps = frame_no / max(cur_elapsed, 1e-6)
        draw_hud(frame, unique_totals, line_totals, directions, cur_fps)
        writer.write(frame)

        # Update UI every few frames for fluid display without lagging Streamlit
        now = time.time()
        if now - last_ui_update > 0.05 or frame_no == limit:
            last_ui_update = now

            # Metrics (updates cleanly in place)
            total_detected = sum(unique_totals.values())
            total_crossed = sum(line_totals.values())
            with metrics_placeholder.container():
                m1, m2, m3, m4, m5, m6 = st.columns(6)
                m1.metric("Total Detected", total_detected)
                m2.metric("🚗 Cars", unique_totals["car"], delta=f"{active_classes['car']} visible" if active_classes['car'] else None)
                m3.metric("🚌 Buses", unique_totals["bus"], delta=f"{active_classes['bus']} visible" if active_classes['bus'] else None)
                m4.metric("🚚 Trucks", unique_totals["truck"])
                m5.metric("🏁 Crossed Line", total_crossed, delta=f"{directions['in']} IN / {directions['out']} OUT" if total_crossed else None)
                m6.metric("Active on Screen", active_count)

            # Live frame
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

            # Progress
            if limit:
                pct = min(1.0, frame_no / limit)
                progress_bar.progress(pct)
                status_text.markdown(f"**Frame:** {frame_no}/{limit} ({pct*100:.1f}%) | **Speed:** {cur_fps:.1f} FPS | **Elapsed:** {cur_elapsed:.1f}s")
            else:
                status_text.markdown(f"**Frame:** {frame_no} | **Speed:** {cur_fps:.1f} FPS | **Elapsed:** {cur_elapsed:.1f}s")

            # Chart: Breakdown of detected vs crossed
            df_chart = pd.DataFrame({
                "Class": list(unique_totals.keys()),
                "Total Detected": list(unique_totals.values()),
                "Crossed Line": [line_totals[k] for k in unique_totals.keys()]
            })
            chart_placeholder.bar_chart(df_chart.set_index("Class"))

            # Table
            if event_logs:
                df_logs = pd.DataFrame(event_logs).tail(10)
                table_placeholder.dataframe(df_logs, use_container_width=True)

    cap.release()
    writer.release()

    st.success(f"Processing complete! Detected {sum(unique_totals.values())} unique vehicles ({sum(line_totals.values())} crossed line) across {frame_no} frames.")

    # CSV Download
    if event_logs:
        df_all = pd.DataFrame(event_logs)
        csv_data = df_all.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Counts CSV Log",
            data=csv_data,
            file_name="vehicle_counts.csv",
            mime="text/csv",
            type="primary"
        )
