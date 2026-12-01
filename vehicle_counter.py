"""
AI-based Vehicle Detection and Counting
---------------------------------------
Detection : YOLOv8 (COCO-pretrained) -> car, motorcycle, bus, truck
Tracking  : ByteTrack (built into Ultralytics) -> stable ID per vehicle
Counting  : virtual line; a vehicle is counted once when its centre crosses it

Usage:
    python vehicle_counter.py --source traffic.mp4 --show
    python vehicle_counter.py --source 0                      # webcam
    python vehicle_counter.py --source traffic.mp4 --line 0,0.5,1,0.5 --model yolov8s.pt
"""
import argparse
import csv
import time
from collections import defaultdict

import cv2
import numpy as np
from ultralytics import YOLO

# COCO class ids -> labels
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
COLORS = {"car": (0, 200, 0), "motorcycle": (0, 165, 255),
          "bus": (255, 120, 0), "truck": (0, 0, 255)}


def parse_args():
    p = argparse.ArgumentParser(description="Vehicle detection & counting")
    p.add_argument("--source", default="0", help="video path, or webcam index")
    p.add_argument("--model", default="yolov8n.pt", help="yolov8n/s/m/l/x .pt")
    p.add_argument("--conf", type=float, default=0.35, help="confidence threshold")
    p.add_argument("--line", default="0,0.6,1,0.6",
                   help="counting line as fractions x1,y1,x2,y2 (0-1)")
    p.add_argument("--output", default="output.mp4", help="annotated video path")
    p.add_argument("--csv", default="counts.csv", help="per-vehicle event log")
    p.add_argument("--scale", type=float, default=1.0, help="scale factor for video frames (e.g. 0.5 for 1080p from 4k)")
    p.add_argument("--max-frames", type=int, default=0, help="max frames to process (0 = all)")
    p.add_argument("--show", action="store_true", help="live preview window")
    return p.parse_args()


def side_of_line(pt, a, b):
    """Sign tells which side of line a->b the point is on."""
    return (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0])


def draw_panel(frame, totals, unique_totals, directions):
    lines = [f"DETECTED: {sum(unique_totals.values())} (Crossed: {sum(totals.values())})"]
    lines += [f"{name}: {unique_totals[name]} (Crossed: {totals[name]})" for name in VEHICLE_CLASSES.values()]
    lines += [f"IN: {directions['in']}   OUT: {directions['out']}"]
    h = 28 * len(lines) + 12
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (320, 10 + h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (20, 38 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2, cv2.LINE_AA)


def main():
    args = parse_args()
    source = int(args.source) if args.source.isdigit() else args.source

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source: {args.source}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if args.scale != 1.0:
        W = int(W * args.scale)
        H = int(H * args.scale)

    fx1, fy1, fx2, fy2 = map(float, args.line.split(","))
    A, B = (int(fx1 * W), int(fy1 * H)), (int(fx2 * W), int(fy2 * H))

    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    model = YOLO(args.model)

    prev_side = {}                   # track_id -> last side-of-line sign
    counted = set()                  # track ids already counted
    totals = defaultdict(int)        # class name -> line count
    unique_seen = {}                 # track_id -> class name
    unique_totals = defaultdict(int) # class name -> unique detected count
    for k in VEHICLE_CLASSES.values():
        totals[k] = 0
        unique_totals[k] = 0
    directions = {"in": 0, "out": 0}
    log = open(args.csv, "w", newline="")
    csv_w = csv.writer(log)
    csv_w.writerow(["frame", "time_s", "track_id", "class", "direction"])

    limit_frames = args.max_frames if args.max_frames > 0 else (total_frames if total_frames > 0 else None)
    print(f"Starting vehicle detection on '{args.source}'...")
    print(f"Resolution: {W}x{H} | FPS: {fps:.1f} | Total frames to process: {limit_frames or 'continuous'}")
    print(f"Counting line: {A} -> {B}")

    frame_no, t0 = 0, time.time()
    while True:
        if args.max_frames > 0 and frame_no >= args.max_frames:
            break
        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1

        if args.scale != 1.0:
            frame = cv2.resize(frame, (W, H))

        res = model.track(frame, persist=True, tracker="bytetrack.yaml",
                          classes=list(VEHICLE_CLASSES), conf=args.conf,
                          verbose=False)[0]

        if res.boxes is not None and res.boxes.id is not None:
            boxes = res.boxes.xyxy.cpu().numpy().astype(int)
            ids = res.boxes.id.cpu().numpy().astype(int)
            clss = res.boxes.cls.cpu().numpy().astype(int)

            for (x1, y1, x2, y2), tid, c in zip(boxes, ids, clss):
                name = VEHICLE_CLASSES[c]
                color = COLORS[name]
                center = ((x1 + x2) // 2, (y1 + y2) // 2)

                if tid not in unique_seen:
                    unique_seen[tid] = name
                    unique_totals[name] += 1

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{name} #{tid}", (x1, max(y1 - 6, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
                cv2.circle(frame, center, 4, color, -1)

                # --- line-crossing logic ---
                s = side_of_line(center, A, B)
                if tid in prev_side and tid not in counted and prev_side[tid] * s < 0:
                    direction = "in" if s > 0 else "out"
                    counted.add(tid)
                    totals[name] += 1
                    directions[direction] += 1
                    csv_w.writerow([frame_no, round(frame_no / fps, 2), tid, name, direction])
                prev_side[tid] = s

        cv2.line(frame, A, B, (0, 255, 255), 3)
        draw_panel(frame, totals, unique_totals, directions)
        writer.write(frame)

        if frame_no % 25 == 0 or (limit_frames and frame_no == limit_frames):
            cur_elapsed = time.time() - t0
            cur_fps = frame_no / max(cur_elapsed, 1e-6)
            progress_pct = f"({(frame_no / limit_frames * 100):.1f}%)" if limit_frames else ""
            print(f"\rProgress: {frame_no}/{limit_frames or '?'} {progress_pct} | {cur_fps:.1f} FPS | Detected: {sum(unique_totals.values())} (Crossed: {sum(totals.values())})", end="", flush=True)

        if args.show:
            cv2.imshow("Vehicle Counter (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    writer.release()
    log.close()
    if args.show:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

    elapsed = time.time() - t0
    print("\n===== RESULT =====")
    for name in VEHICLE_CLASSES.values():
        print(f"{name:<11}: {unique_totals[name]} detected ({totals[name]} crossed line)")
    print(f"TOTAL UNIQUE DETECTED: {sum(unique_totals.values())}")
    print(f"TOTAL CROSSED LINE   : {sum(totals.values())}")
    print(f"IN: {directions['in']} | OUT: {directions['out']}")
    print(f"Processed {frame_no} frames in {elapsed:.1f}s ({frame_no / max(elapsed, 1e-6):.1f} FPS)")
    print(f"Video saved to {args.output}, log saved to {args.csv}")


if __name__ == "__main__":
    main()
