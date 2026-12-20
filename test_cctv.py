
import cv2

url = "https://seribuwajah.bandarlampungkota.go.id/cctv_300/main_stream.m3u8"

cap = cv2.VideoCapture(url)

if not cap.isOpened():
    print("Gagal mengakses CCTV!")
else:
    print("CCTV berhasil terhubung!")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Frame tidak berhasil dibaca")
            break

        cv2.imshow("StreetVision AI - CCTV Bandar Lampung", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
