
import cv2

print("OpenCV Version:", cv2.__version__)

info = cv2.getBuildInformation()

if "FFMPEG:                      YES" in info:
    print("FFmpeg: AKTIF")
else:
    print("FFmpeg: Perlu diperiksa")

print("\nInformasi Video I/O:")
start = info.find("Video I/O")
print(info[start:start+700])
