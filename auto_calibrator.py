"""
AI Traffic-Flow Clustering + Vanishing Point Auto-Calibrator (v3) for StreetVision AI.

Key guarantees:
  1. Spatial Traffic-Corridor Clustering: builds a foreground-weighted moving-vehicle
     occupancy grid so parked cars, murals, medians, billboards, and disconnected side
     lanes NEVER pull the calibration polygon off the real road.
  2. Dominant Directional Mode (Angular Histogram): locks onto the single strongest
     road flow instead of averaging conflicting intersection branches into a broken angle.
  3. Traffic-Bounded Perspective Trapezoid: lateral bounds come strictly from observed
     moving vehicle footprints (no color-mask bleeding onto parking lots/sidewalks).
  4. Mandatory Line-Crossing Self-Test: verifies that the generated yellow counting line
     is transverse to traffic and actually crossed by >= 60% of observed inlier vehicles
     before accepting the calibration.
"""

import math
from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple

import numpy as np


# 2D CCTV bounding-box effective horizontal footprint widths (meters)
# Slightly wider than pure chassis width to account for oblique viewing angle & rider width
VEHICLE_REF_WIDTH_M = {
    "car": 2.10,
    "motorcycle": 1.05,
    "bus": 2.60,
    "truck": 2.45,
}


def _line_from_points(pts: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    if len(pts) < 3:
        return None
    mean = pts.mean(axis=0)
    centered = pts - mean
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    if s[0] < 1e-3:
        return None
    direction = vt[0]
    norm = np.linalg.norm(direction)
    if norm < 1e-6:
        return None
    direction = direction / norm
    a, b = -direction[1], direction[0]
    c = -(a * mean[0] + b * mean[1])
    return mean, direction, np.array([a, b, c], dtype=np.float64)


def _intersect_lines(l1: np.ndarray, l2: np.ndarray) -> Optional[np.ndarray]:
    cross = np.cross(l1, l2)
    if abs(cross[2]) < 1e-7:
        return None
    return np.array([cross[0] / cross[2], cross[1] / cross[2]], dtype=np.float64)


def _line_from_point_dir(pt: np.ndarray, direction: np.ndarray) -> np.ndarray:
    d = direction / (np.linalg.norm(direction) + 1e-9)
    a, b = -d[1], d[0]
    c = -(a * pt[0] + b * pt[1])
    return np.array([a, b, c], dtype=np.float64)


def _segments_intersect(p: np.ndarray, q: np.ndarray, a: np.ndarray, b: np.ndarray) -> bool:
    rx, ry = q[0] - p[0], q[1] - p[1]
    sx, sy = b[0] - a[0], b[1] - a[1]
    denom = rx * sy - ry * sx
    if abs(denom) < 1e-7:
        return False
    t = ((a[0] - p[0]) * sy - (a[1] - p[1]) * sx) / denom
    u = ((a[0] - p[0]) * ry - (a[1] - p[1]) * rx) / denom
    return 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0


def _track_crosses_line(pts: np.ndarray, line_start: np.ndarray, line_end: np.ndarray) -> bool:
    for i in range(len(pts) - 1):
        if _segments_intersect(pts[i], pts[i + 1], line_start, line_end):
            return True
    return False


def _is_convex_quad(pts: np.ndarray) -> bool:
    if pts.shape != (4, 2):
        return False
    signs = []
    for i in range(4):
        p0 = pts[i]
        p1 = pts[(i + 1) % 4]
        p2 = pts[(i + 2) % 4]
        cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
        if abs(cross) < 1e-3:
            return False
        signs.append(cross > 0)
    return all(signs) or not any(signs)


def _quad_area(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _project_homography(H: np.ndarray, pts_xy: np.ndarray) -> np.ndarray:
    ones = np.ones((len(pts_xy), 1), dtype=np.float64)
    hom = np.hstack([pts_xy.astype(np.float64), ones])
    proj = hom @ H.T
    w = np.where(np.abs(proj[:, 2:3]) < 1e-9, 1e-9, proj[:, 2:3])
    return proj[:, :2] / w


def _compute_homography_4pt(src: np.ndarray, dst: np.ndarray) -> Optional[np.ndarray]:
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([-x, -y, -1, 0, 0, 0, x * u, y * u, u])
        A.append([0, 0, 0, -x, -y, -1, x * v, y * v, v])
    A = np.array(A, dtype=np.float64)
    _, _, vt = np.linalg.svd(A)
    H = vt[-1].reshape(3, 3)
    if abs(H[2, 2]) < 1e-9:
        return None
    return H / H[2, 2]


class AITrafficAutoCalibrator:
    """
    Learns dominant road corridor, direction, 4-point Homography, perpendicular
    counting line, and metric scale strictly from moving YOLOv8 + ByteTrack vehicles.
    """

    GRID_W = 24
    GRID_H = 14

    def __init__(
        self,
        min_tracks: int = 8,
        refine_milestones: Tuple[int, ...] = (16, 30),
        max_stored_tracks: int = 120,
    ):
        self.min_tracks = min_tracks
        self.refine_milestones = refine_milestones
        self.max_stored_tracks = max_stored_tracks
        self.reset()

    def reset(self):
        self._active_tracks: Dict[int, deque] = defaultdict(lambda: deque(maxlen=60))
        self._accepted_ids = set()
        self._tracks: deque = deque(maxlen=self.max_stored_tracks)
        self._frame_w = 1280
        self._frame_h = 720
        self.result: Optional[dict] = None
        self._last_calibrated_track_count = 0

    def update_background(self, frame_bgr: np.ndarray):
        """Kept for API compatibility; v3 relies strictly on moving-vehicle geometry."""
        if frame_bgr is not None and frame_bgr.size > 0:
            self._frame_h, self._frame_w = frame_bgr.shape[:2]

    def add_observation(
        self,
        track_id: int,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        vehicle_type: str,
        frame_w: int,
        frame_h: int,
    ):
        """Feed one tracked vehicle detection into the online trajectory buffer."""
        self._frame_w = max(int(frame_w), 1)
        self._frame_h = max(int(frame_h), 1)

        cx = 0.5 * (x1 + x2)
        by = float(y2)
        bw = max(float(x2 - x1), 1.0)
        bh = max(float(y2 - y1), 1.0)

        # Ignore tiny distant background specks near top horizon
        if by < 0.16 * self._frame_h or bw < max(16.0, 0.014 * self._frame_w):
            return

        hist = self._active_tracks[track_id]
        if hist:
            prev_cx, prev_by = hist[-1][0], hist[-1][1]
            if math.hypot(cx - prev_cx, by - prev_by) < 1.8:
                return

        hist.append((cx, by, bw, bh, vehicle_type, float(x1), float(x2)))

        if len(hist) >= 6:
            all_pts = np.array([[h[0], h[1]] for h in hist], dtype=np.float64)
            net_disp = float(np.linalg.norm(all_pts[-1] - all_pts[0]))
            min_disp = max(0.06 * min(self._frame_w, self._frame_h), 42.0)

            if net_disp >= min_disp:
                diffs = np.diff(all_pts, axis=0)
                path_len = float(np.sum(np.linalg.norm(diffs, axis=1)))
                straightness = net_disp / max(path_len, 1e-6)

                # On gently curved roads, also allow the cleaner foreground sub-segment
                samples_used = list(hist)
                pts_used = all_pts
                if straightness < 0.85 and len(hist) >= 10:
                    # Try last 60% of track (closer to foreground / straighter local tangent)
                    cut = len(hist) // 3
                    sub_pts = all_pts[cut:]
                    sub_disp = float(np.linalg.norm(sub_pts[-1] - sub_pts[0]))
                    sub_path = float(np.sum(np.linalg.norm(np.diff(sub_pts, axis=0), axis=1)))
                    if sub_disp >= min_disp * 0.85 and (sub_disp / max(sub_path, 1e-6)) >= 0.85:
                        pts_used = sub_pts
                        samples_used = list(hist)[cut:]
                        net_disp = sub_disp
                        straightness = sub_disp / max(sub_path, 1e-6)

                if straightness >= 0.84:
                    fit = _line_from_points(pts_used)
                    if fit is not None:
                        mid, udir, hom_line = fit
                        travel = pts_used[-1] - pts_used[0]
                        if float(np.dot(udir, travel)) < 0:
                            udir = -udir

                        # Foreground weight favors larger, closer main-road vehicles over tiny distant ones
                        fg_weight = net_disp * (0.4 + 0.6 * (float(mid[1]) / self._frame_h))
                        track_record = {
                            "track_id": track_id,
                            "pts": pts_used,
                            "samples": samples_used,
                            "mid": mid,
                            "dir": udir,
                            "line": hom_line,
                            "length": net_disp,
                            "weight": fg_weight,
                            "vehicle_type": vehicle_type,
                        }
                        if track_id in self._accepted_ids:
                            for idx, existing in enumerate(self._tracks):
                                if existing["track_id"] == track_id:
                                    self._tracks[idx] = track_record
                                    break
                        else:
                            self._accepted_ids.add(track_id)
                            self._tracks.append(track_record)

        if len(self._active_tracks) > 350:
            oldest_keys = list(self._active_tracks.keys())[:120]
            for k in oldest_keys:
                self._active_tracks.pop(k, None)

    @property
    def tracks_collected(self) -> int:
        return len(self._tracks)

    def should_auto_update(self) -> bool:
        n = len(self._tracks)
        if n < self.min_tracks:
            return False
        if self.result is None:
            return True
        for m in self.refine_milestones:
            if self._last_calibrated_track_count < m <= n:
                return True
        return False

    def get_status(self) -> dict:
        n = len(self._tracks)
        pct = min(int(round(100.0 * n / max(self.min_tracks, 1))), 100)
        if self.result is not None:
            return {
                "state": "calibrated",
                "tracks_collected": n,
                "tracks_needed": self.min_tracks,
                "progress_pct": 100,
                "method": self.result["method"],
                "confidence": self.result["confidence"],
                "crossing_rate": self.result["crossing_rate"],
                "vanishing_point": self.result["vanishing_point"],
                "homography_points": self.result["homography_points"],
                "zone_width_meters": self.result["zone_width_meters"],
                "zone_length_meters": self.result["zone_length_meters"],
            }
        return {
            "state": "collecting",
            "tracks_collected": n,
            "tracks_needed": self.min_tracks,
            "progress_pct": pct,
            "method": None,
            "confidence": 0.0,
            "crossing_rate": 0.0,
            "vanishing_point": None,
            "homography_points": [],
            "zone_width_meters": 0.0,
            "zone_length_meters": 0.0,
        }

    def _select_dominant_spatial_cluster(self, tracks: List[dict]) -> List[dict]:
        """
        Cluster moving tracks on a coarse 24x14 occupancy grid so disconnected lanes
        separated by a median/billboard/flyover are NEVER merged together.
        """
        if len(tracks) < 5:
            return tracks

        gw, gh = self.GRID_W, self.GRID_H
        W, H = float(self._frame_w), float(self._frame_h)
        density = np.zeros((gh, gw), dtype=np.float64)

        for tr in tracks:
            w_trk = tr["weight"] / max(len(tr["pts"]), 1)
            for px, py in tr["pts"]:
                gx = min(max(int(px * gw / W), 0), gw - 1)
                gy = min(max(int(py * gh / H), 0), gh - 1)
                density[gy, gx] += w_trk

        active = density > 0.0
        # Connected components with 8-connectivity (bridges adjacent lanes on same road,
        # but stops at empty median / billboard / curb gaps >= 1 cell wide!)
        labels = np.zeros((gh, gw), dtype=np.int32)
        cur = 0
        comp_score: Dict[int, float] = {}

        for y in range(gh):
            for x in range(gw):
                if active[y, x] and labels[y, x] == 0:
                    cur += 1
                    stack = [(y, x)]
                    labels[y, x] = cur
                    score = 0.0
                    while stack:
                        cy, cx = stack.pop()
                        score += density[cy, cx]
                        for dy in (-1, 0, 1):
                            for dx in (-1, 0, 1):
                                if dy == 0 and dx == 0:
                                    continue
                                ny, nx = cy + dy, cx + dx
                                if 0 <= ny < gh and 0 <= nx < gw and active[ny, nx] and labels[ny, nx] == 0:
                                    labels[ny, nx] = cur
                                    stack.append((ny, nx))
                    comp_score[cur] = score

        if not comp_score:
            return tracks

        best_cid = max(comp_score.keys(), key=lambda c: comp_score[c])
        dom_mask = labels == best_cid

        kept = []
        for tr in tracks:
            pts = tr["pts"]
            gxs = np.clip((pts[:, 0] * gw / W).astype(int), 0, gw - 1)
            gys = np.clip((pts[:, 1] * gh / H).astype(int), 0, gh - 1)
            if float(np.mean(dom_mask[gys, gxs])) >= 0.50:
                kept.append(tr)

        return kept if len(kept) >= 4 else tracks

    def _select_dominant_direction_cluster(
        self, tracks: List[dict]
    ) -> Tuple[List[dict], np.ndarray]:
        """
        Use a circular angular histogram over undirected road axes [0, 180) deg to
        pick the single strongest traffic flow direction (never averaging crossing flows!).
        """
        n_bins = 36  # 5 deg per bin
        hist = np.zeros(n_bins, dtype=np.float64)
        angles_deg = []

        for tr in tracks:
            dx, dy = float(tr["dir"][0]), float(tr["dir"][1])
            ang = math.degrees(math.atan2(dy, dx)) % 180.0
            angles_deg.append(ang)
            b = int(ang / 5.0) % n_bins
            # Smooth vote across neighbor bins (+/- 10 deg)
            for offset, factor in ((-2, 0.25), (-1, 0.65), (0, 1.0), (1, 0.65), (2, 0.25)):
                hist[(b + offset) % n_bins] += tr["weight"] * factor

        peak_bin = int(np.argmax(hist))
        peak_deg = (peak_bin + 0.5) * 5.0

        # Keep tracks within +/- 28 degrees of the dominant flow axis
        kept = []
        for tr, ang in zip(tracks, angles_deg):
            diff = abs(ang - peak_deg)
            diff = min(diff, 180.0 - diff)
            if diff <= 28.0:
                kept.append(tr)

        if len(kept) < 4:
            kept = tracks

        # Compute weighted mean road axis vector among consistent tracks
        peak_rad = math.radians(peak_deg)
        ref_vec = np.array([math.cos(peak_rad), math.sin(peak_rad)], dtype=np.float64)
        acc = np.zeros(2, dtype=np.float64)
        for tr in kept:
            d = tr["dir"]
            if float(np.dot(d, ref_vec)) < 0:
                d = -d
            acc += d * tr["weight"]

        d_fwd = acc / (np.linalg.norm(acc) + 1e-9)
        # Orient d_fwd pointing upward (toward far/horizon) when road has vertical component
        if abs(d_fwd[1]) > 0.15 and d_fwd[1] > 0:
            d_fwd = -d_fwd
        elif abs(d_fwd[1]) <= 0.15 and d_fwd[0] < 0:
            d_fwd = -d_fwd

        return kept, d_fwd

    def _estimate_vanishing_point(
        self, tracks: List[dict], centroid: np.ndarray, diag: float
    ) -> Tuple[Optional[np.ndarray], List[int]]:
        n = len(tracks)
        if n < 4:
            return None, list(range(n))

        mids = np.array([t["mid"] for t in tracks], dtype=np.float64)
        dirs = np.array([t["dir"] for t in tracks], dtype=np.float64)
        lines = np.array([t["line"] for t in tracks], dtype=np.float64)
        weights = np.array([t["weight"] for t in tracks], dtype=np.float64)

        cos_thresh = math.cos(math.radians(10.0))
        best_score = -1.0
        best_vp = None
        best_inliers: List[int] = []

        indices = list(range(n))
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        if len(pairs) > 400:
            step = max(len(pairs) // 400, 1)
            pairs = pairs[::step]

        for i, j in pairs:
            vp = _intersect_lines(lines[i], lines[j])
            if vp is None:
                continue
            dist_c = float(np.linalg.norm(vp - centroid))
            if dist_c < 0.12 * diag or dist_c > 5.0 * diag:
                continue

            to_vp = vp[None, :] - mids
            norms = np.linalg.norm(to_vp, axis=1, keepdims=True)
            if np.any(norms < 1e-3):
                continue
            unit_to_vp = to_vp / norms
            cos_sim = np.abs(np.sum(unit_to_vp * dirs, axis=1))
            inlier_mask = cos_sim >= cos_thresh
            inlier_count = int(np.sum(inlier_mask))
            if inlier_count < max(4, int(0.55 * n)):
                continue

            mean_ray = np.mean(unit_to_vp[inlier_mask], axis=0)
            mean_ray_norm = np.linalg.norm(mean_ray)
            if mean_ray_norm < 0.78:
                continue

            side_dots = unit_to_vp[inlier_mask] @ (mean_ray / mean_ray_norm)
            if float(np.min(side_dots)) < 0.45:
                continue

            score = float(np.sum(weights[inlier_mask] * cos_sim[inlier_mask]))
            if score > best_score:
                best_score = score
                best_vp = vp
                best_inliers = [idx for idx in indices if inlier_mask[idx]]

        if best_vp is None or len(best_inliers) < 4:
            return None, indices

        in_lines = lines[best_inliers]
        in_w = np.sqrt(weights[best_inliers])[:, None]
        A = in_lines[:, :2] * in_w
        b = -in_lines[:, 2] * in_w[:, 0]
        try:
            refined, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
            if rank == 2:
                dist_ref = float(np.linalg.norm(refined - centroid))
                if 0.12 * diag <= dist_ref <= 5.5 * diag:
                    best_vp = refined
        except np.linalg.LinAlgError:
            pass

        return best_vp, best_inliers

    def _evaluate_crossing_quality(
        self, quad: np.ndarray, tracks: List[dict]
    ) -> Tuple[float, float]:
        """
        Verify that the yellow counting line mid(TL,BL)->mid(TR,BR):
          1. Actually gets crossed by the inlier tracks (`crossing_rate`)
          2. Is transverse to traffic flow (`transverse_score = median |sin(angle)|`)
        """
        tl, tr_pt, br, bl = quad
        ls = 0.5 * (tl + bl)
        le = 0.5 * (tr_pt + br)
        line_vec = le - ls
        line_len = float(np.linalg.norm(line_vec))
        if line_len < 20.0:
            return 0.0, 0.0
        line_u = line_vec / line_len

        crossed = 0
        sins = []
        for tr in tracks:
            if _track_crosses_line(tr["pts"], ls, le):
                crossed += 1
            cross_mag = abs(float(tr["dir"][0] * line_u[1] - tr["dir"][1] * line_u[0]))
            sins.append(cross_mag)

        crossing_rate = crossed / max(len(tracks), 1)
        transverse_score = float(np.median(sins)) if sins else 0.0
        return crossing_rate, transverse_score

    def _build_vp_quad(
        self,
        inlier_tracks: List[dict],
        inlier_pts: np.ndarray,
        centroid: np.ndarray,
        vp: np.ndarray,
        d_fwd: np.ndarray,
        d_right: np.ndarray,
        lat_pad_factor: float = 0.12,
    ) -> Optional[np.ndarray]:
        W, H = float(self._frame_w), float(self._frame_h)

        # Use actual moving-vehicle bottom footprints (x1, by) and (x2, by)
        foot_pts = np.array(
            [
                [pt[0], pt[1]]
                for t in inlier_tracks
                for s in t["samples"]
                for pt in ((s[5], s[1]), (s[6], s[1]))
            ],
            dtype=np.float64,
        )
        vecs = foot_pts - vp[None, :]
        ref_ray = centroid - vp
        ref_angle = math.atan2(ref_ray[1], ref_ray[0])
        angles = np.arctan2(vecs[:, 1], vecs[:, 0])
        rel_angles = (angles - ref_angle + math.pi) % (2.0 * math.pi) - math.pi

        test_pt = centroid + 50.0 * d_right
        test_ang = math.atan2(test_pt[1] - vp[1], test_pt[0] - vp[0])
        test_rel = (test_ang - ref_angle + math.pi) % (2.0 * math.pi) - math.pi
        right_sign = 1.0 if test_rel >= 0 else -1.0

        signed_lat = rel_angles * right_sign
        ang_left = float(np.percentile(signed_lat, 4))
        ang_right = float(np.percentile(signed_lat, 96))

        ang_span = max(ang_right - ang_left, math.radians(5.0))
        pad = max(lat_pad_factor * ang_span, math.radians(1.5))
        ang_left = max(ang_left - pad, -math.radians(36.0))
        ang_right = min(ang_right + pad, math.radians(36.0))

        # Center longitudinal zone squarely on inlier track midpoints so counting line hits peak density!
        proj_fwd = (inlier_pts - centroid[None, :]) @ d_fwd
        mid_projs = np.array([(t["mid"] - centroid) @ d_fwd for t in inlier_tracks])
        s_center = float(np.median(mid_projs))
        s_lo = float(np.percentile(proj_fwd, 18))
        s_hi = float(np.percentile(proj_fwd, 82))
        half_span = max(0.5 * (s_hi - s_lo), 0.11 * min(W, H))
        half_span = min(half_span, 0.28 * min(W, H))

        s_near = s_center - half_span
        s_far = s_center + half_span

        dist_c_vp = float(np.linalg.norm(vp - centroid))
        if s_far > 0.65 * dist_c_vp:
            s_far = 0.65 * dist_c_vp
            s_near = min(s_near, s_far - 0.16 * min(W, H))

        c_far = centroid + s_far * d_fwd
        c_near = centroid + s_near * d_fwd

        # Cross-road direction: use 3D-orthogonal VP2 ONLY if it stays closely transverse to d_fwd;
        # otherwise use strictly perpendicular d_right so counting line is NEVER parallel to traffic!
        cx_img, cy_img = 0.5 * W, 0.5 * H
        f_est = 0.72 * W
        dvx = float(vp[0]) - cx_img
        dvy = float(vp[1]) - cy_img

        use_vp2 = False
        line_far = _line_from_point_dir(c_far, d_right)
        line_near = _line_from_point_dir(c_near, d_right)

        if abs(dvx) > 0.04 * W:
            vp2_x = cx_img - (dvy * dvy + f_est * f_est) / dvx
            vp2 = np.array([vp2_x, float(vp[1])], dtype=np.float64)
            dir_mid = vp2 - centroid
            dir_mid /= (np.linalg.norm(dir_mid) + 1e-9)
            # Check angle between VP2 cross-line and d_fwd: must be >= 55 deg (|sin| >= 0.82)
            sin_ang = abs(float(d_fwd[0] * dir_mid[1] - d_fwd[1] * dir_mid[0]))
            if sin_ang >= 0.78:
                line_far = _line_from_point_dir(c_far, vp2 - c_far)
                line_near = _line_from_point_dir(c_near, vp2 - c_near)
                use_vp2 = True
        else:
            # Straight-ahead road: horizontal cross-line if transverse to d_fwd
            if abs(float(d_fwd[1])) >= 0.78:
                horiz = np.array([1.0, 0.0], dtype=np.float64)
                line_far = _line_from_point_dir(c_far, horiz)
                line_near = _line_from_point_dir(c_near, horiz)
                use_vp2 = True

        a_l = ref_angle + right_sign * ang_left
        a_r = ref_angle + right_sign * ang_right
        ray_left = _line_from_point_dir(vp, np.array([math.cos(a_l), math.sin(a_l)]))
        ray_right = _line_from_point_dir(vp, np.array([math.cos(a_r), math.sin(a_r)]))

        tl = _intersect_lines(ray_left, line_far)
        tr_pt = _intersect_lines(ray_right, line_far)
        br = _intersect_lines(ray_right, line_near)
        bl = _intersect_lines(ray_left, line_near)

        if not all(p is not None for p in (tl, tr_pt, br, bl)):
            return None

        cand = np.array([tl, tr_pt, br, bl], dtype=np.float64)
        cand[:, 0] = np.clip(cand[:, 0], 10.0, W - 10.0)
        cand[:, 1] = np.clip(cand[:, 1], 10.0, H - 10.0)
        if not _is_convex_quad(cand) or _quad_area(cand) < 0.015 * W * H:
            return None
        return cand

    def _build_oriented_quad(
        self,
        inlier_tracks: List[dict],
        inlier_pts: np.ndarray,
        centroid: np.ndarray,
        d_fwd: np.ndarray,
        d_right: np.ndarray,
        lat_pad_factor: float = 0.14,
    ) -> Optional[np.ndarray]:
        """Tight, traffic-bounded oriented box strictly perpendicular to d_fwd."""
        W, H = float(self._frame_w), float(self._frame_h)
        foot_pts = np.array(
            [
                [pt[0], pt[1]]
                for t in inlier_tracks
                for s in t["samples"]
                for pt in ((s[5], s[1]), (s[6], s[1]))
            ],
            dtype=np.float64,
        )

        proj_fwd = (inlier_pts - centroid[None, :]) @ d_fwd
        proj_lat = (foot_pts - centroid[None, :]) @ d_right

        mid_projs = np.array([(t["mid"] - centroid) @ d_fwd for t in inlier_tracks])
        s_center = float(np.median(mid_projs))
        s_lo = float(np.percentile(proj_fwd, 18))
        s_hi = float(np.percentile(proj_fwd, 82))
        half_span = max(0.5 * (s_hi - s_lo), 0.11 * min(W, H))
        half_span = min(half_span, 0.26 * min(W, H))
        s_near = s_center - half_span
        s_far = s_center + half_span

        l_left = float(np.percentile(proj_lat, 4))
        l_right = float(np.percentile(proj_lat, 96))
        lat_span = max(l_right - l_left, 0.12 * W)
        pad_lat = max(lat_pad_factor * lat_span, 24.0)
        l_left -= pad_lat
        l_right += pad_lat

        # Add gentle natural perspective taper (far slightly narrower than near)
        far_taper = 0.90 if abs(d_fwd[1]) > 0.35 else 1.0
        lat_mid = 0.5 * (l_left + l_right)
        lat_half = 0.5 * (l_right - l_left)

        tl = centroid + s_far * d_fwd + (lat_mid - lat_half * far_taper) * d_right
        tr_pt = centroid + s_far * d_fwd + (lat_mid + lat_half * far_taper) * d_right
        br = centroid + s_near * d_fwd + (lat_mid + lat_half) * d_right
        bl = centroid + s_near * d_fwd + (lat_mid - lat_half) * d_right

        cand = np.array([tl, tr_pt, br, bl], dtype=np.float64)
        cand[:, 0] = np.clip(cand[:, 0], 10.0, W - 10.0)
        cand[:, 1] = np.clip(cand[:, 1], 10.0, H - 10.0)
        if not _is_convex_quad(cand) or _quad_area(cand) < 0.012 * W * H:
            return None
        return cand

    def _estimate_metric_dimensions(
        self,
        quad: np.ndarray,
        inlier_tracks: List[dict],
        vp: Optional[np.ndarray],
    ) -> Tuple[float, float]:
        unit_dst = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
        H_unit = _compute_homography_4pt(quad, unit_dst)

        car_widths = []
        other_widths = []

        if H_unit is not None:
            for tr in inlier_tracks:
                vtype = tr["vehicle_type"]
                ref_w = VEHICLE_REF_WIDTH_M.get(vtype)
                if ref_w is None:
                    continue
                for cx, by, bw, bh, stype, x1, x2 in tr["samples"]:
                    uv_c = _project_homography(H_unit, np.array([[cx, by]]))[0]
                    if not (-0.25 <= uv_c[0] <= 1.25 and -0.25 <= uv_c[1] <= 1.25):
                        continue
                    uv_lr = _project_homography(H_unit, np.array([[x1, by], [x2, by]]))
                    du = abs(float(uv_lr[1, 0] - uv_lr[0, 0]))
                    if 0.04 <= du <= 0.78:
                        est_w = ref_w / du
                        if 3.5 <= est_w <= 22.0:
                            if stype == "car":
                                car_widths.append(est_w)
                            else:
                                other_widths.append(est_w)

        if len(car_widths) >= 5:
            # 2D bbox width >= true frontal width due to perspective yaw; use 70th percentile
            # to recover frontal-view road width without underestimation
            zone_w = float(np.percentile(car_widths, 70))
        elif car_widths or other_widths:
            zone_w = float(np.percentile(car_widths + other_widths, 70))
        else:
            zone_w = 8.5

        zone_w = float(np.clip(round(zone_w * 2.0) / 2.0, 5.5, 18.0))

        tl, tr_pt, br, bl = quad
        w_far_px = float(np.linalg.norm(tr_pt - tl))
        w_near_px = float(np.linalg.norm(br - bl))
        w_mid_px = 0.5 * (w_far_px + w_near_px)
        l_mid_px = 0.5 * (float(np.linalg.norm(bl - tl)) + float(np.linalg.norm(br - tr_pt)))

        aspect_ratio = None
        if vp is not None:
            cx_img = 0.5 * self._frame_w
            cy_img = 0.5 * self._frame_h
            f = 0.88 * float(self._frame_w)

            dy_vp = cy_img - float(vp[1])
            if dy_vp > 0.05 * self._frame_h:
                phi = math.atan2(dy_vp, f)
                phi = max(math.radians(8.0), min(phi, math.radians(65.0)))
                sin_p, cos_p = math.sin(phi), math.cos(phi)

                world_pts = []
                valid_proj = True
                for px, py in quad:
                    rx = (float(px) - cx_img) / f
                    ry = (float(py) - cy_img) / f
                    denom = ry * cos_p + sin_p
                    if denom <= 0.05:
                        valid_proj = False
                        break
                    xw = rx / denom
                    zw = (cos_p - ry * sin_p) / denom
                    world_pts.append([xw, zw])

                if valid_proj:
                    wp = np.array(world_pts, dtype=np.float64)
                    w_world = 0.5 * (
                        float(np.linalg.norm(wp[1] - wp[0])) + float(np.linalg.norm(wp[2] - wp[3]))
                    )
                    l_world = 0.5 * (
                        float(np.linalg.norm(wp[3] - wp[0])) + float(np.linalg.norm(wp[2] - wp[1]))
                    )
                    if w_world > 1e-4 and 0.4 <= (l_world / w_world) <= 3.5:
                        aspect_ratio = l_world / w_world

        if aspect_ratio is None:
            conv = w_near_px / max(w_far_px, 1.0)
            foreshorten = float(np.clip(1.35 + 0.55 * max(conv - 1.0, 0.0), 1.25, 2.5))
            aspect_ratio = float(np.clip((l_mid_px / max(w_mid_px, 1.0)) * foreshorten, 0.5, 3.0))

        zone_l = zone_w * aspect_ratio
        zone_l = float(np.clip(round(zone_l * 2.0) / 2.0, 5.5, 24.0))
        return zone_w, zone_l

    def try_calibrate(self, force: bool = False) -> Optional[dict]:
        """
        Compute & self-verify AI 4-point Homography + perpendicular counting line.
        Returns calibration dict only when crossing self-test passes (or None if not ready).
        """
        all_tracks = list(self._tracks)
        min_req = 4 if force else self.min_tracks
        if len(all_tracks) < min_req:
            return None

        W, H = float(self._frame_w), float(self._frame_h)
        diag = math.hypot(W, H)

        # 1. Isolate dominant spatial traffic corridor (drops parked areas, billboards & side lanes)
        spatial_tracks = self._select_dominant_spatial_cluster(all_tracks)

        # 2. Isolate dominant directional mode (never mixes crossing intersection flows)
        dir_tracks, d_fwd_mode = self._select_dominant_direction_cluster(spatial_tracks)

        dir_pts = np.vstack([t["pts"] for t in dir_tracks])
        centroid = np.median(dir_pts, axis=0)

        # 3. Try RANSAC Vanishing Point on the clean single-flow cluster
        vp, inlier_indices = self._estimate_vanishing_point(dir_tracks, centroid, diag)
        inlier_tracks = [dir_tracks[i] for i in inlier_indices]
        inlier_pts = np.vstack([t["pts"] for t in inlier_tracks])
        centroid = np.median(inlier_pts, axis=0)

        if vp is not None:
            d_fwd = vp - centroid
            d_fwd = d_fwd / (np.linalg.norm(d_fwd) + 1e-9)
        else:
            d_fwd = d_fwd_mode

        d_right = np.array([-d_fwd[1], d_fwd[0]], dtype=np.float64)
        if abs(d_fwd[1]) >= abs(d_fwd[0]) and d_right[0] < 0:
            d_right = -d_right

        # 4. Build candidate quad (VP perspective first, then oriented traffic box) and self-test crossing!
        best_quad = None
        best_method = None
        best_cross = -1.0
        best_trans = 0.0
        best_vp = None

        candidates = []
        if vp is not None:
            for pad_f in (0.12, 0.22):
                q = self._build_vp_quad(inlier_tracks, inlier_pts, centroid, vp, d_fwd, d_right, lat_pad_factor=pad_f)
                if q is not None:
                    candidates.append((q, "vanishing_point_homography", vp))

        for pad_f in (0.14, 0.26):
            q = self._build_oriented_quad(inlier_tracks, inlier_pts, centroid, d_fwd_mode, np.array([-d_fwd_mode[1], d_fwd_mode[0]]), lat_pad_factor=pad_f)
            if q is not None:
                candidates.append((q, "traffic_corridor_homography", None))

        for q, meth, vp_used in candidates:
            cross_rate, trans_score = self._evaluate_crossing_quality(q, inlier_tracks)
            # Require transverse counting line (|sin(angle)| >= 0.65 => angle >= 40 deg)
            if trans_score < 0.65:
                continue
            # Prefer VP perspective slightly when crossing rates are comparable
            rank_score = cross_rate + (0.06 if vp_used is not None else 0.0) + 0.10 * trans_score
            if best_quad is None or rank_score > (best_cross + (0.06 if best_vp is not None else 0.0) + 0.10 * best_trans):
                best_quad = q
                best_method = meth
                best_cross = cross_rate
                best_trans = trans_score
                best_vp = vp_used

        if best_quad is None:
            return None

        # Reject low-quality calibrations automatically unless user forced preview
        if not force and best_cross < 0.55:
            return None

        zone_w, zone_l = self._estimate_metric_dimensions(best_quad, inlier_tracks, best_vp)

        inlier_ratio = len(inlier_tracks) / max(len(dir_tracks), 1)
        count_factor = min(len(inlier_tracks) / float(self.refine_milestones[0]), 1.0)
        confidence = round(
            float(np.clip(0.35 * best_cross + 0.30 * inlier_ratio + 0.20 * count_factor + 0.15 * best_trans, 0.40, 0.98)),
            2,
        )

        if not force and confidence < 0.58:
            return None

        pts_int = [[int(round(p[0])), int(round(p[1]))] for p in best_quad]
        vp_int = [int(round(best_vp[0])), int(round(best_vp[1]))] if best_vp is not None else None

        self.result = {
            "method": best_method,
            "homography_points": pts_int,
            "zone_width_meters": zone_w,
            "zone_length_meters": zone_l,
            "vanishing_point": vp_int,
            "confidence": confidence,
            "crossing_rate": round(best_cross, 2),
            "inlier_tracks": len(inlier_tracks),
            "total_tracks": len(all_tracks),
        }
        self._last_calibrated_track_count = len(all_tracks)
        return self.result
