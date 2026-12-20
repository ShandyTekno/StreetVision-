
import cv2

VIDEO_PATH = "cctv_depan_gereja.mp4"

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Video tidak dapat dibuka!")
    exit()

ret, frame = cap.read()

if not ret:
    print("Gagal mengambil frame!")
    exit()

def show_coordinates(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"Koordinat: x={x}, y={y}")

cv2.namedWindow("Konfigurasi Virtual Line")
cv2.setMouseCallback("Konfigurasi Virtual Line", show_coordinates)

print("Klik pada layar untuk membaca koordinat.")
print("Tekan Q untuk keluar.")

while True:
    cv2.imshow("Konfigurasi Virtual Line", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
