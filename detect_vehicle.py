import math
import cv2
import numpy as np
from collections import defaultdict, Counter, deque
from ultralytics import YOLO

# KONFIGURASI 4-POINT HOMOGRAPHY (Menggunakan referensi terkalibrasi 7 x 10 m)
HOMOGRAPHY_POINTS = [[305, 295], [780, 205], [1060, 335], [340, 510]]
ZONE_WIDTH_METERS = 7.0
ZONE_LENGTH_METERS = 10.0

# Garis hitung virtual di tengah jalan
LINE_START = (340, 510)
LINE_END = (1060, 335)

# Parameter akurasi & smoothing (seperti video referensi)
MIN_TRACK_FRAMES = 4
SPEED_HISTORY_LEN = 12
MIN_PLAUSIBLE_KPH = 3.0
MAX_PLAUSIBLE_KPH = 180.0
SPEED_GREEN = 60.0
SPEED_YELLOW = 100.0

# Bangun matriks Perspective Transform
src_pts = np.float32(HOMOGRAPHY_POINTS)
dst_pts = np.float32([
    [0.0, 0.0],
    [ZONE_WIDTH_METERS, 0.0],
    [ZONE_WIDTH_METERS, ZONE_LENGTH_METERS],
    [0.0, ZONE_LENGTH_METERS],
])
HOMOGRAPHY_MATRIX = cv2.getPerspectiveTransform(src_pts, dst_pts)

# Menyimpan posisi & riwayat kecepatan kendaraan berdasarkan ID
track_positions = {}
track_frames = defaultdict(int)
world_history = defaultdict(lambda: deque(maxlen=20))
speed_samples = defaultdict(lambda: deque(maxlen=SPEED_HISTORY_LEN))
counted_ids = set()
vehicle_speeds = {}


def pixel_to_world(x, y):
    pt = np.array([[[float(x), float(y)]]], dtype=np.float32)
    transformed = cv2.perspectiveTransform(pt, HOMOGRAPHY_MATRIX)
    return float(transformed[0][0][0]), float(transformed[0][0][1])


def find_ref_point(history, now_sec, min_dt=0.25, target_dt=0.60):
    best = None
    for entry in history:
        dt = now_sec - entry[0]
        if dt >= min_dt:
            best = entry
            if dt <= target_dt:
                return best
    return best


def speed_color(kph):
    if kph is None or kph < SPEED_GREEN:
        return (0, 220, 0)
    if kph < SPEED_YELLOW:
        return (0, 200, 255)
    return (0, 50, 255)


def draw_label(frame, text, pos, color, font_scale=0.5, thickness=1):
    (tw, th), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_DUPLEX, font_scale, thickness
    )
    x, y = int(pos[0]), max(int(pos[1]), th + 8)
    pad = 4
    cv2.rectangle(
        frame,
        (x, y - th - pad),
        (x + tw + pad * 2, y + baseline),
        (20, 20, 20),
        -1,
    )
    cv2.putText(
        frame,
        text,
        (x + pad, y - 2),
        cv2.FONT_HERSHEY_DUPLEX,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def get_crossing_direction(previous, current, line_start=LINE_START, line_end=LINE_END):
    ax, ay = line_start
    bx, by = line_end

    px, py = previous
    qx, qy = current

    rx = qx - px
    ry = qy - py
    sx = bx - ax
    sy = by - ay

    denominator = rx * sy - ry * sx
    if denominator == 0:
        return None

    t = ((ax - px) * sy - (ay - py) * sx) / denominator
    u = ((ax - px) * ry - (ay - py) * rx) / denominator

    if 0 <= t <= 1 and 0 <= u <= 1:
        previous_side = sx * (py - ay) - sy * (px - ax)
        current_side = sx * (qy - ay) - sy * (qx - ax)

        if previous_side > 0 and current_side < 0:
            return "SIDE_1_TO_2"
        if previous_side < 0 and current_side > 0:
            return "SIDE_2_TO_1"

    return None


print("Memuat model YOLOv8n...")
model = YOLO("yolov8n.pt")

print("Membuka video CCTV")
cap = cv2.VideoCapture("cctv_pagi_20261205.mp4")

if not cap.isOpened():
    print("Video tidak dapat dibuka!")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
if not fps or fps <= 0:
    fps = 25.0

print("StreetVision AI aktif! (Homography Full Road)")
print("ByteTrack aktif!")
print("Tekan Q untuk keluar.")

frame_number = 0
track_class_votes = defaultdict(Counter)
crossing_counts = {
    "SIDE_1_TO_2": Counter(),
    "SIDE_2_TO_1": Counter(),
}

vehicle_names = ["car", "motorcycle", "bus", "truck"]

class_conf_thresholds = {
    "car": 0.25,
    "motorcycle": 0.16,
    "bus": 0.32,
    "truck": 0.35,
}

while True:
    ret, frame = cap.read()
    if not ret:
        print("Video selesai diproses!")
        break

    results = model.track(
        frame,
        persist=True,
        tracker="custom_bytetrack.yaml",
        conf=0.12,
        iou=0.50,
        imgsz=640,
        classes=[2, 3, 5, 7],
        verbose=False,
    )

    annotated_frame = frame.copy()
    h, w = annotated_frame.shape[:2]
    boxes = results[0].boxes
    now_sec = frame_number / fps

    if boxes is not None and boxes.id is not None:
        track_ids = boxes.id.int().cpu().tolist()

        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            detected_name = model.names[class_id]

            if detected_name not in vehicle_names:
                continue
            if confidence < class_conf_thresholds[detected_name]:
                continue

            track_frames[track_id] += 1
            track_class_votes[track_id][detected_name] += 1
            stable_name = track_class_votes[track_id].most_common(1)[0][0]

            center_x = int((x1 + x2) / 2)
            bottom_y = y2
            current_position = (center_x, bottom_y)

            # Hitung kecepatan kontinu via Homography di area jalan aktif
            wx, wy = pixel_to_world(center_x, bottom_y)
            in_zone = (
                -2.0 <= wx <= ZONE_WIDTH_METERS + 2.0
                and -15.0 <= wy <= ZONE_LENGTH_METERS + 12.0
            )
            if in_zone:
                history = world_history[track_id]
                history.append((now_sec, wx, wy))
                ref = find_ref_point(history, now_sec)
                if ref is not None:
                    old_t, old_wx, old_wy = ref
                    dt = now_sec - old_t
                    dist_m = math.hypot(wx - old_wx, wy - old_wy)
                    instant_kmh = (dist_m / dt) * 3.6
                    if MIN_PLAUSIBLE_KPH <= instant_kmh <= MAX_PLAUSIBLE_KPH:
                        speed_samples[track_id].append(instant_kmh)
                        vehicle_speeds[track_id] = float(np.median(speed_samples[track_id]))

            # Cek perpotongan garis hitung
            previous_position = track_positions.get(track_id)
            if previous_position is not None:
                direction = get_crossing_direction(previous_position, current_position)
                if direction is not None and track_id not in counted_ids:
                    counted_ids.add(track_id)
                    crossing_counts[direction][stable_name] += 1
                    spd = vehicle_speeds.get(track_id)
                    spd_text = f" | Kecepatan: {spd:.1f} km/jam" if spd is not None else ""
                    print(
                        f"KENDARAAN MELINTASI GARIS | "
                        f"ID: {track_id} | Arah: {direction} | Jenis: {stable_name}{spd_text}"
                    )

            track_positions[track_id] = current_position

            kph = vehicle_speeds.get(track_id)
            show_speed = kph is not None and track_frames[track_id] >= MIN_TRACK_FRAMES
            color = speed_color(kph) if show_speed else (0, 220, 0)

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(annotated_frame, current_position, 4, (0, 0, 255), -1)

            if show_speed:
                label = f"ID:{track_id} {stable_name} ({kph:.0f} km/h)"
            else:
                label = f"ID:{track_id} {stable_name}"

            draw_label(annotated_frame, label, (x1, y1 - 4), color)

            if show_speed:
                bar_frac = min(kph / SPEED_YELLOW, 1.0)
                bar_len = max(int((x2 - x1) * bar_frac), 2)
                cv2.rectangle(
                    annotated_frame,
                    (x1, y2 + 2),
                    (x1 + bar_len, y2 + 6),
                    color,
                    -1,
                )

    # Panel informasi
    cv2.rectangle(annotated_frame, (10, 10), (350, 185), (25, 25, 25), -1)
    line_counts = crossing_counts["SIDE_1_TO_2"] + crossing_counts["SIDE_2_TO_1"]
    panel_labels = [
        "STREETVISION AI - LIVE",
        f"Car: {line_counts['car']}",
        f"Motorcycle: {line_counts['motorcycle']}",
        f"Bus: {line_counts['bus']}",
        f"Truck: {line_counts['truck']}",
    ]
    for i, p_label in enumerate(panel_labels):
        cv2.putText(
            annotated_frame,
            p_label,
            (20, 38 + i * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255) if i == 0 else (255, 255, 255),
            2,
        )

    # Legenda warna kecepatan di pojok kiri bawah
    legend_items = [
        ("< 60 km/h", (0, 220, 0)),
        ("60-100 km/h", (0, 200, 255)),
        ("> 100 km/h", (0, 50, 255)),
    ]
    for i, (l_text, l_col) in enumerate(legend_items):
        ly = h - 75 + i * 24
        cv2.rectangle(annotated_frame, (12, ly - 14), (26, ly), l_col, -1)
        draw_label(annotated_frame, l_text, (32, ly), (240, 240, 240), font_scale=0.45)

    frame_number += 1

    cv2.imshow("StreetVision AI - YOLOv8 + ByteTrack", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

print("\n===== HASIL VIRTUAL LINE =====")
for direction, counts in crossing_counts.items():
    print(f"\nArah: {direction}")
    for name in vehicle_names:
        print(f"{name}: {counts[name]}")

if vehicle_speeds:
    avg_speed = sum(vehicle_speeds.values()) / len(vehicle_speeds)
    print(f"\nRata-rata kecepatan ({len(vehicle_speeds)} kendaraan): {avg_speed:.1f} km/jam")

cap.release()
cv2.destroyAllWindows()
