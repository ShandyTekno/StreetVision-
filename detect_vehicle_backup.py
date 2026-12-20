
import cv2
from collections import defaultdict, Counter
from ultralytics import YOLO

print("Memuat model YOLOv8...")
model = YOLO("yolov8n.pt")

print("Membuka video CCTV Gacoan Urip...")
cap = cv2.VideoCapture("cctv_depan_gereja.mp4")

if not cap.isOpened():
    print("Video tidak dapat dibuka!")
    exit()

print("StreetVision AI aktif!")
print("Full Frame Detection aktif!")
print("ByteTrack aktif!")
print("Tekan Q untuk keluar.")

frame_number = 0

# Menyimpan riwayat kelas setiap ID
track_class_votes = defaultdict(Counter)

# Kelas kendaraan
vehicle_names = [
    "car",
    "motorcycle",
    "bus",
    "truck"
]

# Ambang confidence per kelas kendaraan
class_conf_thresholds = {
    "car": 0.45,
    "motorcycle": 0.30,
    "bus": 0.50,
    "truck": 0.65
}

while True:
    ret, frame = cap.read()

    if not ret:
        print("Video selesai diproses!")
        break

    # YOLOv8 + ByteTrack
    results = model.track(
        frame,
        persist=True,
        tracker="custom_bytetrack.yaml",
        conf=0.10,
        imgsz=960,
        classes=[2, 3, 5, 7],
        verbose=False
    )

    annotated_frame = frame.copy()
    boxes = results[0].boxes

    if boxes is not None and boxes.id is not None:

        track_ids = boxes.id.int().cpu().tolist()

        for box, track_id in zip(boxes, track_ids):

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].cpu().numpy()
            )

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            detected_name = model.names[class_id]

            if detected_name not in vehicle_names:
                continue

            if confidence < class_conf_thresholds[detected_name]:
                continue

            # Simpan riwayat klasifikasi berdasarkan ID
            track_class_votes[track_id][detected_name] += 1

            # Tentukan kelas berdasarkan suara terbanyak
            stable_name = track_class_votes[track_id].most_common(1)[0][0]

            # Warna bounding box
            color = (0, 255, 0)

            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            label = (
                f"ID:{track_id} "
                f"{stable_name} "
                f"{confidence:.2f}"
            )

            cv2.putText(
                annotated_frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

    # Hitung ID unik berdasarkan kelas mayoritas
    vehicle_counts = Counter()

    for track_id, votes in track_class_votes.items():
        if votes:
            stable_name = votes.most_common(1)[0][0]
            vehicle_counts[stable_name] += 1

    # Panel informasi
    cv2.rectangle(
        annotated_frame,
        (10, 10),
        (370, 205),
        (30, 30, 30),
        -1
    )

    panel_labels = [
        "STREETVISION AI",
        f"Car: {vehicle_counts['car']}",
        f"Motorcycle: {vehicle_counts['motorcycle']}",
        f"Bus: {vehicle_counts['bus']}",
        f"Truck: {vehicle_counts['truck']}"
    ]

    for i, label in enumerate(panel_labels):
        cv2.putText(
            annotated_frame,
            label,
            (20, 38 + i * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255) if i == 0 else (255, 255, 255),
            2
        )

    frame_number += 1

    if frame_number % 30 == 0:
        print(
            f"TRACKING ID UNIK | "
            f"Car: {vehicle_counts['car']} | "
            f"Motorcycle: {vehicle_counts['motorcycle']} | "
            f"Bus: {vehicle_counts['bus']} | "
            f"Truck: {vehicle_counts['truck']}"
        )

    cv2.imshow(
        "StreetVision AI - YOLOv8 + ByteTrack",
        annotated_frame
    )

    if cv2.waitKey(20) & 0xFF == ord("q"):
        break

# Hasil akhir
print("\n===== HASIL TRACKING =====")

for name in vehicle_names:
    print(f"{name}: {vehicle_counts[name]}")

cap.release()
cv2.destroyAllWindows()
