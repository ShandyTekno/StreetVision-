import math
import subprocess
import time
import threading
from collections import defaultdict, Counter, deque
from datetime import datetime
import cv2
import numpy as np
from ultralytics import YOLO

from auto_calibrator import AITrafficAutoCalibrator

VEHICLE_NAMES = ["car", "motorcycle", "bus", "truck"]

CLASS_CONF_THRESHOLDS = {
    "car": 0.25,
    "motorcycle": 0.16,
    "bus": 0.32,
    "truck": 0.35,
}

# Referensi lebar rata-rata mobil (meter) untuk mode Auto-Scale
AVG_CAR_WIDTH_METERS = 2.0

MIN_TRACK_FRAMES = 3
SPEED_HISTORY_LEN = 10
MIN_PLAUSIBLE_KPH = 8.0
MAX_PLAUSIBLE_KPH = 160.0
MIN_MOVEMENT_PX_720P = 10.0
SPEED_GREEN = 60.0
SPEED_YELLOW = 100.0


def speed_color(kph):
    """Return BGR color based on vehicle speed."""
    if kph is None or kph < SPEED_GREEN:
        return (0, 220, 0)
    if kph < SPEED_YELLOW:
        return (0, 200, 255)
    return (0, 50, 255)


def draw_label(frame, text, pos, color, font_scale=0.5, thickness=1):
    """Draw crisp text with a dark background box for readability."""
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


def point_line_side(pt, line_start, line_end):
    """Return signed cross product indicating which side of line_start->line_end pt lies on."""
    ax, ay = line_start
    bx, by = line_end
    return (bx - ax) * (pt[1] - ay) - (by - ay) * (pt[0] - ax)


def get_crossing_direction(previous, current, line_start, line_end, prev_nonzero_side=0.0):
    """
    Return crossing direction if vehicle crosses line_start->line_end (with 8% edge margin),
    robustly handling points that land exactly on the line (side == 0).
    """
    ax, ay = line_start
    bx, by = line_end
    px, py = previous
    qx, qy = current

    prev_side = point_line_side(previous, line_start, line_end)
    if prev_side == 0:
        prev_side = prev_nonzero_side
    curr_side = point_line_side(current, line_start, line_end)

    if prev_side == 0 or curr_side == 0:
        return None
    if (prev_side > 0 and curr_side > 0) or (prev_side < 0 and curr_side < 0):
        return None

    # Compute intersection parameter u along the counting line
    rx, ry = qx - px, qy - py
    sx, sy = bx - ax, by - ay
    denom = rx * sy - ry * sx
    if denom == 0:
        return None

    u = ((ax - px) * ry - (ay - py) * rx) / denom
    if -0.08 <= u <= 1.08:
        if prev_side > 0 and curr_side < 0:
            return "SIDE_1_TO_2"
        if prev_side < 0 and curr_side > 0:
            return "SIDE_2_TO_1"

    return None


class CameraProcessor:
    """Runs YOLOv8 + ByteTrack + Homography or Auto-Scale speed estimation for a single camera."""

    def __init__(self, cam_id: str, config: dict, model_path: str = "yolov8n.pt"):
        self.cam_id = cam_id
        self.config = config
        self.model_path = model_path
        self.model = None

        self._lock = threading.Lock()
        self._running = False
        self._thread = None

        self.latest_jpeg = None
        self.raw_jpeg = None
        self.status = "idle"
        self.show_overlay = True
        self.current_fps = 0.0
        self._fps_last_time = time.time()
        self._fps_frame_count = 0
        self.frame_width = 1280
        self.frame_height = 720
        self._live_frame_lock = threading.Lock()
        self._latest_live_frame = None
        self.auto_calibrator = AITrafficAutoCalibrator(min_tracks=8, refine_milestones=(16, 30))
        self.auto_calibrated = False

        self._build_calibration()
        self._reset_tracking_state()

    def _apply_homography(self, pts, w_m: float, l_m: float):
        self.zone_width_meters = float(w_m)
        self.zone_length_meters = float(l_m)
        self.homography_pts = np.array(pts, dtype=np.int32)

        src = np.float32(pts)
        dst = np.float32([[0.0, 0.0], [self.zone_width_meters, 0.0], [self.zone_width_meters, self.zone_length_meters], [0.0, self.zone_length_meters]])
        self.homography_matrix = cv2.getPerspectiveTransform(src, dst)

        tl, tr, br, bl = pts
        self.count_line_start = (int((tl[0] + bl[0]) / 2), int((tl[1] + bl[1]) / 2))
        self.count_line_end = (int((tr[0] + br[0]) / 2), int((tr[1] + br[1]) / 2))

    def _build_calibration(self):
        self.calibration_mode = self.config.get("calibration_mode", "auto")
        self.auto_calibrated = False
        if self.calibration_mode == "homography" and "homography_points" in self.config:
            pts = self.config["homography_points"]
            w_m = float(self.config.get("zone_width_meters", 7.0))
            l_m = float(self.config.get("zone_length_meters", 10.0))
            self._apply_homography(pts, w_m, l_m)
        else:
            self.calibration_mode = "auto"
            self.zone_width_meters = 0.0
            self.zone_length_meters = 0.0
            self.homography_pts = None
            self.homography_matrix = None
            self.count_line_start = (int(0.1 * self.frame_width), int(0.62 * self.frame_height))
            self.count_line_end = (int(0.9 * self.frame_width), int(0.62 * self.frame_height))
            # If AI auto-calibrator already learned this camera, apply it immediately
            if self.auto_calibrator.result is not None:
                res = self.auto_calibrator.result
                self._apply_homography(
                    res["homography_points"],
                    res["zone_width_meters"],
                    res["zone_length_meters"],
                )
                self.auto_calibrated = True

    def _pixel_to_world(self, x: int, y: int):
        pt = np.array([[[float(x), float(y)]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self.homography_matrix)
        return float(transformed[0][0][0]), float(transformed[0][0][1])

    def _estimate_px_per_meter(self, y: int) -> float:
        """Estimate local pixels-per-meter at vertical position y using nearby detected cars."""
        if not self.auto_scale_samples:
            return max(self.frame_width / 14.0, 20.0)

        # Weight samples closer to the vehicle's y-coordinate to account for perspective
        weighted_sum = 0.0
        total_weight = 0.0
        for sample_y, px_per_m in self.auto_scale_samples:
            weight = 1.0 / (abs(y - sample_y) + 40.0)
            weighted_sum += px_per_m * weight
            total_weight += weight

        return weighted_sum / total_weight if total_weight > 0 else max(self.frame_width / 14.0, 20.0)

    def _find_ref_point(self, history, now_sec: float, min_dt: float = 0.35, target_dt: float = 0.75):
        """Pick a reference point ~0.35-0.75s ago from history so speed stays responsive at any FPS."""
        best = None
        for entry in history:
            dt = now_sec - entry[0]
            if dt >= min_dt:
                best = entry
                if dt <= target_dt:
                    return best
        return best

    def _reset_tracking_state(self):
        self.frame_number = 0
        self.track_frames = defaultdict(int)
        self.track_class_votes = defaultdict(Counter)
        self.track_positions = {}
        self.track_last_side = {}
        self.world_history = defaultdict(lambda: deque(maxlen=25))
        self.pixel_history = defaultdict(lambda: deque(maxlen=25))
        self.speed_samples = defaultdict(lambda: deque(maxlen=SPEED_HISTORY_LEN))
        self.auto_scale_samples = deque(maxlen=80)
        self.counted_ids = set()
        self.vehicle_speeds = {}
        self.vehicle_speed_ts = {}
        self.recent_moving_speeds = deque(maxlen=50)
        self.crossing_counts = {
            "SIDE_1_TO_2": Counter(),
            "SIDE_2_TO_1": Counter(),
        }
        self.recent_events = deque(maxlen=25)

    def update_config(
        self,
        calibration_mode: str = "homography",
        homography_points=None,
        zone_width_meters: float = 7.0,
        zone_length_meters: float = 10.0,
    ):
        with self._lock:
            self.config["calibration_mode"] = calibration_mode
            if calibration_mode == "homography" and homography_points is not None:
                self.config["homography_points"] = homography_points
                self.config["zone_width_meters"] = float(zone_width_meters)
                self.config["zone_length_meters"] = float(zone_length_meters)
            self._build_calibration()
            self._reset_tracking_state()

    def set_show_overlay(self, show: bool):
        with self._lock:
            self.show_overlay = bool(show)

    def run_ai_auto_calibrate(self, force: bool = True) -> dict:
        """Compute AI trajectory + vanishing-point 4-point homography on demand."""
        with self._lock:
            res = self.auto_calibrator.try_calibrate(force=force)
            status = self.auto_calibrator.get_status()
            if res is not None and self.calibration_mode == "auto":
                self._apply_homography(
                    res["homography_points"],
                    res["zone_width_meters"],
                    res["zone_length_meters"],
                )
                self.auto_calibrated = True
                self.world_history.clear()
                self.speed_samples.clear()
                self.vehicle_speeds.clear()
            return {"result": res, "status": status}

    def reset_ai_auto_calibrate(self):
        """Clear learned trajectories so AI auto-calibration re-learns (e.g. after PTZ move)."""
        with self._lock:
            self.auto_calibrator.reset()
            self.auto_calibrated = False
            if self.calibration_mode == "auto":
                self._build_calibration()
                self._reset_tracking_state()

    def ensure_running(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def _is_live_stream(self, source: str) -> bool:
        return isinstance(source, str) and (
            source.startswith("http://")
            or source.startswith("https://")
            or source.startswith("rtsp://")
        )

    def _run_ffmpeg_live_loop(self, source: str):
        """Read live HLS/HTTP stream via FFmpeg with normal segment buffering for smooth 1x playback."""
        cmd = [
            "ffmpeg",
            "-loglevel", "error",
            "-re",
            "-allowed_extensions", "ALL",
            "-extension_picky", "0",
            "-user_agent", "Mozilla/5.0",
        ]
        if "seribuwajah.bandarlampungkota.go.id" in source:
            cmd.extend(["-referer", "https://seribuwajah.bandarlampungkota.go.id/map"])
        cmd.extend([
            "-i", source,
            "-an",
            "-f", "image2pipe",
            "-vcodec", "mjpeg",
            "-q:v", "6",
            "pipe:1",
        ])
        while self._running:
            self.status = "connecting"
            with self._live_frame_lock:
                self._latest_live_frame = None

            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=0,
                )
            except FileNotFoundError:
                self.status = "ffmpeg not found"
                time.sleep(3.0)
                continue

            reader_active = True

            def _drain_stdout():
                buf = bytearray()
                while self._running and reader_active:
                    chunk = proc.stdout.read(16384)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    last_jpg = None
                    while True:
                        start = buf.find(b"\xff\xd8")
                        end = buf.find(b"\xff\xd9", start + 2) if start != -1 else -1
                        if start == -1 or end == -1:
                            break
                        last_jpg = bytes(buf[start : end + 2])
                        del buf[: end + 2]

                    if last_jpg is not None:
                        with self._live_frame_lock:
                            self._latest_live_frame = (last_jpg, time.time())

            reader_thread = threading.Thread(target=_drain_stdout, daemon=True)
            reader_thread.start()

            got_frame = False
            last_processed_ts = 0.0

            try:
                while self._running and reader_thread.is_alive():
                    item = None
                    with self._live_frame_lock:
                        if self._latest_live_frame is not None:
                            jpg_bytes, ts = self._latest_live_frame
                            if ts > last_processed_ts:
                                item = (jpg_bytes, ts)
                                last_processed_ts = ts

                    if item is None:
                        time.sleep(0.01)
                        continue

                    frame = cv2.imdecode(np.frombuffer(item[0], np.uint8), cv2.IMREAD_COLOR)
                    if frame is None:
                        continue

                    if not got_frame:
                        got_frame = True
                        self.status = "running"

                    self._process_frame(frame, is_live=True, fps=25.0, capture_time=item[1])
            finally:
                reader_active = False
                proc.terminate()
                try:
                    _, err_bytes = proc.communicate(timeout=2)
                    err_msg = err_bytes.decode(errors="ignore").strip()
                    if err_msg:
                        print(f"[FFmpeg {self.cam_id}] {err_msg}")
                except subprocess.TimeoutExpired:
                    proc.kill()

            if self._running:
                self.status = "reconnecting"
                time.sleep(2.0)

    def _process_frame(self, frame, is_live: bool, fps: float, capture_time: float = None):
        h, w = frame.shape[:2]
        if w != self.frame_width or h != self.frame_height:
            self.frame_width = w
            self.frame_height = h
            if self.calibration_mode == "auto" and not self.auto_calibrated:
                self.count_line_start = (int(0.1 * w), int(0.62 * h))
                self.count_line_end = (int(0.9 * w), int(0.62 * h))

        ok_raw, buf_raw = cv2.imencode(".jpg", frame)

        # Feed EMA background every 10 frames (lightweight 320x180) so AI sees pure road asphalt
        if self.frame_number % 10 == 0:
            self.auto_calibrator.update_background(frame)

        results = self.model.track(
            frame,
            persist=True,
            tracker="custom_bytetrack.yaml",
            conf=0.18,
            iou=0.45,
            imgsz=640,
            classes=[2, 3, 5, 7],
            verbose=False,
        )

        annotated_frame = frame.copy()
        boxes = results[0].boxes

        with self._lock:
            now_sec = (capture_time if capture_time is not None else time.time()) if is_live else (self.frame_number / fps)

            if boxes is not None and boxes.id is not None:
                track_ids = boxes.id.int().cpu().tolist()

                for box, track_id in zip(boxes, track_ids):
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    detected_name = self.model.names[class_id]

                    if detected_name not in VEHICLE_NAMES:
                        continue
                    if confidence < CLASS_CONF_THRESHOLDS[detected_name]:
                        continue

                    self.track_frames[track_id] += 1
                    self.track_class_votes[track_id][detected_name] += 1
                    stable_name = self.track_class_votes[track_id].most_common(1)[0][0]

                    center_x = int((x1 + x2) / 2)
                    bottom_y = y2
                    current_pos = (center_x, bottom_y)
                    prev_pos = self.track_positions.get(track_id)

                    # Feed online AI Auto-Calibrator on every tracked vehicle
                    self.auto_calibrator.add_observation(
                        track_id=track_id,
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        vehicle_type=stable_name,
                        frame_w=w,
                        frame_h=h,
                    )

                    min_move_px = MIN_MOVEMENT_PX_720P * (h / 720.0)

                    if self.homography_matrix is not None:
                        wx, wy = self._pixel_to_world(center_x, bottom_y)
                        in_zone = (
                            -3.5 <= wx <= self.zone_width_meters + 3.5
                            and -self.zone_length_meters * 1.5 <= wy <= self.zone_length_meters * 2.2
                        )
                        if in_zone:
                            history = self.world_history[track_id]
                            history.append((now_sec, wx, wy, center_x, bottom_y))
                            ref = self._find_ref_point(history, now_sec, min_dt=0.25, target_dt=0.70)
                            if ref is not None:
                                old_t, old_wx, old_wy, old_px, old_py = ref
                                dt = now_sec - old_t
                                px_disp = math.hypot(center_x - old_px, bottom_y - old_py)
                                if px_disp >= min_move_px and dt > 0.05:
                                    dist_m = math.hypot(wx - old_wx, wy - old_wy)
                                    instant_kmh = (dist_m / dt) * 3.6
                                    if MIN_PLAUSIBLE_KPH <= instant_kmh <= MAX_PLAUSIBLE_KPH:
                                        self.speed_samples[track_id].append(instant_kmh)
                                        med_kph = float(np.median(self.speed_samples[track_id]))
                                        self.vehicle_speeds[track_id] = med_kph
                                        self.vehicle_speed_ts[track_id] = now_sec
                                elif px_disp < min_move_px * 0.45:
                                    # Stationary/parked vehicle: clear jitter speed so it does not pollute avg speed
                                    self.vehicle_speeds.pop(track_id, None)
                    else:
                        box_w = x2 - x1
                        if stable_name == "car" and box_w >= 25:
                            self.auto_scale_samples.append((bottom_y, box_w / AVG_CAR_WIDTH_METERS))

                        phist = self.pixel_history[track_id]
                        phist.append((now_sec, center_x, bottom_y))
                        ref = self._find_ref_point(phist, now_sec, min_dt=0.25, target_dt=0.70)
                        if ref is not None:
                            old_t, old_x, old_y = ref
                            dt = now_sec - old_t
                            px_disp = math.hypot(center_x - old_x, bottom_y - old_y)
                            if px_disp >= min_move_px and dt > 0.05:
                                px_per_m = self._estimate_px_per_meter(int((bottom_y + old_y) / 2))
                                dx_m = (center_x - old_x) / px_per_m
                                dy_m = ((bottom_y - old_y) * 2.0) / px_per_m
                                dist_m = math.hypot(dx_m, dy_m)
                                instant_kmh = (dist_m / dt) * 3.6
                                if MIN_PLAUSIBLE_KPH <= instant_kmh <= MAX_PLAUSIBLE_KPH:
                                    self.speed_samples[track_id].append(instant_kmh)
                                    med_kph = float(np.median(self.speed_samples[track_id]))
                                    self.vehicle_speeds[track_id] = med_kph
                                    self.vehicle_speed_ts[track_id] = now_sec
                            elif px_disp < min_move_px * 0.45:
                                self.vehicle_speeds.pop(track_id, None)

                    if prev_pos is not None:
                        prev_nz_side = self.track_last_side.get(track_id, 0.0)
                        direction = get_crossing_direction(
                            prev_pos, current_pos, self.count_line_start, self.count_line_end, prev_nz_side
                        )
                        if direction is not None and track_id not in self.counted_ids:
                            self.counted_ids.add(track_id)
                            self.crossing_counts[direction][stable_name] += 1

                            speed_val = self.vehicle_speeds.get(track_id)
                            if speed_val is not None and speed_val >= MIN_PLAUSIBLE_KPH:
                                self.recent_moving_speeds.append(speed_val)
                            self.recent_events.appendleft({
                                "id": track_id,
                                "type": stable_name,
                                "direction": direction,
                                "speed_kmh": round(speed_val, 1) if speed_val is not None else None,
                                "time": datetime.now().strftime("%H:%M:%S"),
                            })

                    cur_side = point_line_side(current_pos, self.count_line_start, self.count_line_end)
                    if cur_side != 0:
                        self.track_last_side[track_id] = cur_side
                    self.track_positions[track_id] = current_pos

                    kph = self.vehicle_speeds.get(track_id)
                    show_speed = kph is not None and self.track_frames[track_id] >= MIN_TRACK_FRAMES
                    color = speed_color(kph) if show_speed else (0, 220, 0)

                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                    cv2.circle(annotated_frame, current_pos, 4, (0, 0, 255), -1)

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

            # Trigger automatic AI Homography calibration when enough moving tracks are observed
            if self.calibration_mode == "auto" and self.auto_calibrator.should_auto_update():
                ai_res = self.auto_calibrator.try_calibrate(force=False)
                if ai_res is not None:
                    self._apply_homography(
                        ai_res["homography_points"],
                        ai_res["zone_width_meters"],
                        ai_res["zone_length_meters"],
                    )
                    self.auto_calibrated = True
                    # Clear speed histories so new speeds use the calibrated homography,
                    # while keeping existing crossing counts & recent_events intact
                    self.world_history.clear()
                    self.speed_samples.clear()
                    self.vehicle_speeds.clear()

            if self.show_overlay:
                if self.homography_pts is not None:
                    poly_col = (80, 230, 120) if self.calibration_mode == "auto" else (255, 255, 0)
                    cv2.polylines(annotated_frame, [self.homography_pts], True, poly_col, 2)
                cv2.line(annotated_frame, self.count_line_start, self.count_line_end, (0, 255, 255), 2)
                if self.calibration_mode == "auto":
                    ai_st = self.auto_calibrator.get_status()
                    hud_y = max(h - 102, 56)
                    if self.auto_calibrated:
                        conf_pct = int(round(ai_st["confidence"] * 100))
                        hud = f"AI Auto-Homography: {self.zone_width_meters:.1f}x{self.zone_length_meters:.1f}m ({conf_pct}%)"
                        draw_label(annotated_frame, hud, (12, hud_y), (80, 230, 120), font_scale=0.50)
                    else:
                        hud = f"AI Auto-Calibrating: {ai_st['tracks_collected']}/{ai_st['tracks_needed']} tracks ({ai_st['progress_pct']}%)"
                        draw_label(annotated_frame, hud, (12, hud_y), (0, 200, 255), font_scale=0.50)

            # Legenda warna kecepatan di pojok kiri bawah (seperti video referensi)
            legend_items = [
                ("< 60 km/h", (0, 220, 0)),
                ("60-100 km/h", (0, 200, 255)),
                ("> 100 km/h", (0, 50, 255)),
            ]
            for i, (l_text, l_col) in enumerate(legend_items):
                ly = h - 75 + i * 24
                cv2.rectangle(annotated_frame, (12, ly - 14), (26, ly), l_col, -1)
                draw_label(annotated_frame, l_text, (32, ly), (240, 240, 240), font_scale=0.45)

            self.frame_number += 1
            self._fps_frame_count += 1
            now_fps = time.time()
            elapsed_fps = now_fps - self._fps_last_time
            if elapsed_fps >= 1.0:
                self.current_fps = round(self._fps_frame_count / elapsed_fps, 1)
                self._fps_frame_count = 0
                self._fps_last_time = now_fps

        ok_ann, buf_ann = cv2.imencode(".jpg", annotated_frame)
        with self._lock:
            if ok_ann:
                self.latest_jpeg = buf_ann.tobytes()
            if ok_raw:
                self.raw_jpeg = buf_raw.tobytes()

    def _run_loop(self):
        if self.model is None:
            self.status = "loading model"
            self.model = YOLO(self.model_path)

        source = self.config["source"]
        is_live = self._is_live_stream(source)

        if is_live and (source.startswith("http://") or source.startswith("https://")):
            self._run_ffmpeg_live_loop(source)
            return

        while self._running:
            self.status = "connecting"
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                self.status = "reconnecting"
                time.sleep(2.0)
                continue

            fps = cap.get(cv2.CAP_PROP_FPS)
            if not fps or fps <= 0:
                fps = 25.0

            self.status = "running"

            while self._running:
                ret, frame = cap.read()
                if not ret:
                    if is_live:
                        self.status = "reconnecting"
                        break
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    with self._lock:
                        self._reset_tracking_state()
                    continue

                self._process_frame(frame, is_live=is_live, fps=fps)

                if not is_live:
                    time.sleep(1.0 / fps)

            cap.release()
            if self._running:
                time.sleep(2.0)

    def get_latest_jpeg(self):
        with self._lock:
            return self.latest_jpeg

    def get_raw_jpeg(self):
        with self._lock:
            return self.raw_jpeg

    def get_stats(self) -> dict:
        with self._lock:
            total = self.crossing_counts["SIDE_1_TO_2"] + self.crossing_counts["SIDE_2_TO_1"]
            now_t = time.time()
            # Prefer recent moving crossing speeds; fall back to recently active moving vehicles
            active_speeds = [
                v for tid, v in self.vehicle_speeds.items()
                if v >= MIN_PLAUSIBLE_KPH and (now_t - self.vehicle_speed_ts.get(tid, now_t)) <= 45.0
            ]
            speeds_for_avg = list(self.recent_moving_speeds) if self.recent_moving_speeds else active_speeds
            avg_speed = round(sum(speeds_for_avg) / len(speeds_for_avg), 1) if speeds_for_avg else 0.0
            ai_status = self.auto_calibrator.get_status()
            active_pts = (
                self.homography_pts.tolist()
                if self.homography_pts is not None
                else self.config.get("homography_points", [])
            )
            return {
                "cam_id": self.cam_id,
                "name": self.config["name"],
                "status": self.status,
                "fps": self.current_fps,
                "show_overlay": self.show_overlay,
                "calibration_mode": self.calibration_mode,
                "auto_calibrated": self.auto_calibrated,
                "auto_calibration": ai_status,
                "frame_width": self.frame_width,
                "frame_height": self.frame_height,
                "zone_width_meters": self.zone_width_meters,
                "zone_length_meters": self.zone_length_meters,
                "homography_points": active_pts,
                "counts": {name: total[name] for name in VEHICLE_NAMES},
                "avg_speed_kmh": avg_speed,
                "speed_sample_count": len(speeds_for_avg),
                "recent_events": list(self.recent_events),
            }
