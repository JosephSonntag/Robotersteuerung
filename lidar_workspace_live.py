#!/usr/bin/env python3
import math
import threading
import numpy as np
import cv2
import random
from collections import deque

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import PointStamped, PoseArray, Pose
from moveit_msgs.msg import CollisionObject
from shape_msgs.msg import SolidPrimitive


#  CONFIG 
WORKSPACE = {"xmin": 0.0, "xmax": 0.7, "ymin": -0.54, "ymax": 0.44}

IGNORE_CENTER = (0.7, -0.54)
IGNORE_RADIUS = 0.04  # m

LIDAR_CENTER = (0.0, 0.0)
LIDAR_RADIUS = 0.05  # m

MIN_POINTS_FOR_OBJECT = 8
CLUSTER_MAX_GAP = 0.035  # m

RANSAC_ITERS = 80
INLIER_TOL = 0.010  # m
MIN_INLIERS = 10

RADIUS_MIN = 0.02  # m
RADIUS_MAX = 0.10  # m

SMOOTH_N = 20

# tracking
ASSOC_GATE = 0.06
TRACK_TTL_SEC = 0.6

IMG_W = 800
PANEL_W = 400
TOTAL_W = IMG_W + PANEL_W
IMG_H = 1000

BG_COLOR = (33, 35, 89)
WS_BORDER_COLOR = (255, 150, 0)
POINT_COLOR = (0, 0, 255)

LIDAR_COLOR = (150, 150, 150)
IGNORE_COLOR = (150, 150, 150)

CIRCLE_COLOR = (0, 255, 0)
CENTER_COLOR = (0, 255, 255)

POINT_RADIUS_PX = 2

#  LIDAR->FRANKA 2D AFFINE TRANSFORM 
A11, A12, TX = 0.9999144419, 0.0130808629, -1.1203697693
A21, A22, TY = -0.0130808629, 0.9999144419, +0.0075867354

FRANKA_FRAME_ID = "base"
CYLINDER_HEIGHT = 0.10  # m
COLLISION_FRAME_ID = FRANKA_FRAME_ID
COLLISION_PUBLISH_PERIOD = 2.0  # seconds

def lidar_to_franka_xy(x_l: float, y_l: float):
    x_f = A11 * x_l + A12 * y_l + TX
    y_f = A21 * x_l + A22 * y_l + TY
    return x_f, y_f

def compensate_radial_bias(cx, cy):
    lx, ly = LIDAR_CENTER
    dx = cx - lx
    dy = cy - ly
    d = math.hypot(dx, dy)

    if d < 1e-6:
        return cx, cy

    ux = dx / d
    uy = dy / d

    # einfache lineare Korrektur
    corr = 0.0
    if d > 0.20:
        corr = 0.01 * (d - 0.20)

    cx_corr = cx + ux * corr
    cy_corr = cy + uy * corr
    return cx_corr, cy_corr

def scan_to_xy_with_index(scan: LaserScan):
    ranges = np.array(scan.ranges, dtype=np.float32)
    valid = (ranges > 0.0) & (ranges >= scan.range_min) & (ranges <= scan.range_max)

    idx = np.nonzero(valid)[0]
    if idx.size == 0:
        return (
            np.array([], dtype=np.int32),
            np.array([], dtype=np.float32),
            np.array([], dtype=np.float32),
        )

    angles = scan.angle_min + idx * scan.angle_increment
    rs = ranges[idx]
    xs = rs * np.cos(angles)
    ys = rs * np.sin(angles)
    return idx.astype(np.int32), xs.astype(np.float32), ys.astype(np.float32)


def filter_workspace(idx, xs, ys):
    if xs.size == 0:
        return idx, xs, ys
    m = (
        (xs >= WORKSPACE["xmin"]) & (xs <= WORKSPACE["xmax"]) &
        (ys >= WORKSPACE["ymin"]) & (ys <= WORKSPACE["ymax"])
    )
    return idx[m], xs[m], ys[m]


def filter_ignore_circle(idx, xs, ys, cx, cy, r):
    if xs.size == 0:
        return idx, xs, ys
    dx = xs - cx
    dy = ys - cy
    m = (dx * dx + dy * dy) > (r * r)
    return idx[m], xs[m], ys[m]


def world_to_pixel(x, y):
    xmin, xmax = WORKSPACE["xmin"], WORKSPACE["xmax"]
    ymin, ymax = WORKSPACE["ymin"], WORKSPACE["ymax"]
    u = (x - xmin) / (xmax - xmin)
    v = (y - ymin) / (ymax - ymin)
    px = int(u * (IMG_W - 1))
    py = int((1.0 - v) * (IMG_H - 1))
    return px, py


def meters_to_pixels_length(m):
    scale = (IMG_W - 1) / (WORKSPACE["xmax"] - WORKSPACE["xmin"])
    return int(round(m * scale))


def cluster_by_scan_order(idx, pts, max_gap):
    if pts.shape[0] == 0:
        return []

    order = np.argsort(idx)
    pts_s = pts[order]

    clusters = []
    cur = [pts_s[0]]

    for i in range(1, pts_s.shape[0]):
        d = np.linalg.norm(pts_s[i] - pts_s[i - 1])
        if d <= max_gap:
            cur.append(pts_s[i])
        else:
            clusters.append(np.asarray(cur, dtype=np.float32))
            cur = [pts_s[i]]

    clusters.append(np.asarray(cur, dtype=np.float32))
    return clusters


def circle_from_3pts(p1, p2, p3):
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    x3, y3 = float(p3[0]), float(p3[1])

    a = x1 * (y2 - y3) - y1 * (x2 - x3) + x2 * y3 - x3 * y2
    if abs(a) < 1e-10:
        return None

    b = (
        (x1 * x1 + y1 * y1) * (y3 - y2)
        + (x2 * x2 + y2 * y2) * (y1 - y3)
        + (x3 * x3 + y3 * y3) * (y2 - y1)
    )
    c = (
        (x1 * x1 + y1 * y1) * (x2 - x3)
        + (x2 * x2 + y2 * y2) * (x3 - x1)
        + (x3 * x3 + y3 * y3) * (x1 - x2)
    )
    d = (
        (x1 * x1 + y1 * y1) * (x3 * y2 - x2 * y3)
        + (x2 * x2 + y2 * y2) * (x1 * y3 - x3 * y1)
        + (x3 * x3 + y3 * y3) * (x2 * y1 - x1 * y2)
    )

    cx = -b / (2 * a)
    cy = -c / (2 * a)
    r2 = (b * b + c * c - 4 * a * d) / (4 * a * a)

    if r2 <= 0.0:
        return None

    return (cx, cy, math.sqrt(r2))


def least_squares_circle(pts):
    if pts.shape[0] < 3:
        return None

    x = pts[:, 0].astype(np.float64)
    y = pts[:, 1].astype(np.float64)

    A = np.column_stack([x, y, np.ones_like(x)])
    b = -(x * x + y * y)

    try:
        D, E, F = np.linalg.lstsq(A, b, rcond=None)[0]
    except np.linalg.LinAlgError:
        return None

    cx = -D / 2.0
    cy = -E / 2.0
    r2 = cx * cx + cy * cy - F

    if r2 <= 0.0:
        return None

    return (float(cx), float(cy), float(np.sqrt(r2)))


def ransac_circle(pts, iters=80, tol=0.01, min_inliers=10):
    n = pts.shape[0]
    if n < 3:
        return None

    best_model = None
    best_inliers = None
    best_count = 0

    for _ in range(iters):
        i1, i2, i3 = random.sample(range(n), 3)
        model = circle_from_3pts(pts[i1], pts[i2], pts[i3])
        if model is None:
            continue

        cx, cy, r = model
        d = np.sqrt((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2)
        inliers = np.abs(d - r) < tol
        count = int(np.sum(inliers))

        if count > best_count:
            best_count = count
            best_model = model
            best_inliers = inliers

    if best_model is None or best_count < min_inliers:
        return None

    inlier_pts = pts[best_inliers]
    refined = least_squares_circle(inlier_pts)
    if refined is None:
        return None

    cx, cy, r = refined
    return (cx, cy, r, inlier_pts)


class Track:
    def __init__(self, track_id: int, smooth_n: int):
        self.id = track_id
        self.cx = deque(maxlen=smooth_n)
        self.cy = deque(maxlen=smooth_n)
        self.r = deque(maxlen=smooth_n)
        self.last_update_time = 0.0

    def update(self, cx, cy, r, now_sec: float):
        self.cx.append(float(cx))
        self.cy.append(float(cy))
        self.r.append(float(r))
        self.last_update_time = now_sec

    def mean(self):
        if len(self.cx) == 0:
            return None
        return (
            float(np.mean(self.cx)),
            float(np.mean(self.cy)),
            float(np.mean(self.r)),
        )


class LidarWorkspaceLiveCV2(Node):
    def __init__(self):
        super().__init__("lidar_workspace_live_cv2_multi")

        self.create_subscription(LaserScan, "/scan", self.on_scan, 10)

        # publish in LIDAR frame
        self.centers_pub = self.create_publisher(PoseArray, "/detected_circle_centers", 10)
        self.center_pub = self.create_publisher(PointStamped, "/detected_circle_center", 10)

        # publish transformed to FRANKA frame
        self.centers_pub_franka = self.create_publisher(PoseArray, "/detected_circle_centers_franka", 10)
        self.center_pub_franka = self.create_publisher(PointStamped, "/detected_circle_center_franka", 10)

        # publish collision objects
        self.collision_pub = self.create_publisher(CollisionObject, "/collision_object", 10)

        self.create_timer(1.0, self._startup_clear_once)
        self._did_startup_clear = False

        self._lock = threading.Lock()
        self._obj_pts = np.empty((0, 2), dtype=np.float32)
        self._have_scan = False

        self._circles_smoothed = []            # list[(cx, cy, r)] for rendering
        self._circles_for_collision = []       # list[(tid, fx, fy, r)] in base frame
        self._published_collision_ids = set()  # ids currently known by MoveIt

        self._frame_id = "lms_link"
        self._last_stamp = None

        self._tracks = {}
        self._next_track_id = 1

        self.create_timer(0.05, self.render)  # 20 Hz render
        self.create_timer(COLLISION_PUBLISH_PERIOD, self.publish_collision_objects)

        cv2.namedWindow("workspace", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("workspace", TOTAL_W, IMG_H)

        self.get_logger().info("Subscribed to /scan. OpenCV window: 'workspace'")
        self.get_logger().info("Publishing centers (lidar):  /detected_circle_centers (PoseArray)")
        self.get_logger().info("Publishing centers (franka): /detected_circle_centers_franka (PoseArray)")
        self.get_logger().info(
            f"Publishing collision cylinders in frame '{COLLISION_FRAME_ID}' every {COLLISION_PUBLISH_PERIOD:.1f}s"
        )

    def _now_sec(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _associate_and_update_tracks(self, detections, now_sec: float):
        stale = [
            tid for tid, tr in self._tracks.items()
            if (now_sec - tr.last_update_time) > TRACK_TTL_SEC
        ]
        for tid in stale:
            del self._tracks[tid]

        track_ids = list(self._tracks.keys())
        track_means = {tid: self._tracks[tid].mean() for tid in track_ids}
        track_used = set()

        for (cx, cy, r, _inliers) in detections:
            best_tid = None
            best_d = float("inf")

            for tid in track_ids:
                if tid in track_used:
                    continue
                m = track_means.get(tid)
                if m is None:
                    continue
                mx, my, _mr = m
                d = math.hypot(cx - mx, cy - my)
                if d < best_d:
                    best_d = d
                    best_tid = tid

            if best_tid is not None and best_d <= ASSOC_GATE:
                self._tracks[best_tid].update(cx, cy, r, now_sec)
                track_used.add(best_tid)
            else:
                tid = self._next_track_id
                self._next_track_id += 1
                tr = Track(tid, SMOOTH_N)
                tr.update(cx, cy, r, now_sec)
                self._tracks[tid] = tr
                track_ids.append(tid)
                track_means[tid] = tr.mean()
                track_used.add(tid)

        circles = []
        for tid, tr in self._tracks.items():
            m = tr.mean()
            if m is not None:
                cx, cy, r = m
                circles.append((tid, cx, cy, r))
        return circles

    def create_cylinder_collision(self, object_id: str, x: float, y: float, radius: float, height: float):
        msg = CollisionObject()
        msg.header.frame_id = COLLISION_FRAME_ID
        msg.id = object_id

        primitive = SolidPrimitive()
        primitive.type = SolidPrimitive.CYLINDER
        primitive.dimensions = [float(height), float(radius)]  # [height, radius]

        pose = Pose()
        pose.position.x = float(x)
        pose.position.y = float(y)
        pose.position.z = float(height / 2.0)
        pose.orientation.w = 1.0

        msg.primitives.append(primitive)
        msg.primitive_poses.append(pose)
        msg.operation = CollisionObject.ADD
        return msg

    def create_remove_collision(self, object_id: str):
        msg = CollisionObject()
        msg.header.frame_id = COLLISION_FRAME_ID
        msg.id = object_id
        msg.operation = CollisionObject.REMOVE
        return msg

    def clear_all_collision_objects(self):
        msg = CollisionObject()
        msg.header.frame_id = COLLISION_FRAME_ID
        msg.id = ""
        msg.operation = CollisionObject.REMOVE
        self.collision_pub.publish(msg)
        self.get_logger().info("Requested removal of all collision objects from planning scene.")

    def _startup_clear_once(self):
        if self._did_startup_clear:
            return
        self.clear_all_collision_objects()
        self._published_collision_ids = set()
        self._did_startup_clear = True

    def publish_collision_objects(self):
        with self._lock:
            circles_for_collision = list(self._circles_for_collision)

        active_collision_ids = set()

        for (tid, fx, fy, r) in circles_for_collision:
            object_id = f"detected_cylinder_{tid}"
            active_collision_ids.add(object_id)

            msg = self.create_cylinder_collision(
                object_id=object_id,
                x=fx,
                y=fy,
                radius=r,
                height=CYLINDER_HEIGHT,
            )
            self.collision_pub.publish(msg)

        disappeared_ids = self._published_collision_ids - active_collision_ids
        for object_id in disappeared_ids:
            rm_msg = self.create_remove_collision(object_id)
            self.collision_pub.publish(rm_msg)

        self._published_collision_ids = active_collision_ids

    def on_scan(self, scan: LaserScan):
        self._frame_id = scan.header.frame_id if scan.header.frame_id else "lms_link"
        self._last_stamp = scan.header.stamp

        idx, xs, ys = scan_to_xy_with_index(scan)

        idx, xs, ys = filter_workspace(idx, xs, ys)
        idx, xs, ys = filter_ignore_circle(
            idx, xs, ys,
            IGNORE_CENTER[0], IGNORE_CENTER[1], IGNORE_RADIUS
        )

        pts_all = np.stack([xs, ys], axis=1) if xs.size else np.empty((0, 2), dtype=np.float32)

        detections = []
        pts_for_display = pts_all

        if pts_all.shape[0] >= MIN_POINTS_FOR_OBJECT:
            clusters = cluster_by_scan_order(idx, pts_all, CLUSTER_MAX_GAP)
            clusters = [c for c in clusters if c.shape[0] >= MIN_POINTS_FOR_OBJECT]

            for c in clusters:
                fit = ransac_circle(
                    c,
                    iters=RANSAC_ITERS,
                    tol=INLIER_TOL,
                    min_inliers=MIN_INLIERS
                )
                if fit is None:
                    continue

                cx, cy, r, inlier_pts = fit
                cx, cy = compensate_radial_bias(cx, cy)
                if not (RADIUS_MIN <= r <= RADIUS_MAX):
                    continue

                detections.append((cx, cy, r, inlier_pts))

            if detections:
                pts_for_display = np.concatenate([d[3] for d in detections], axis=0)

        now_sec = self._now_sec()
        circles_smoothed = self._associate_and_update_tracks(detections, now_sec)

        # publish LIDAR PoseArray
        pa = PoseArray()
        pa.header = scan.header
        pa.header.frame_id = self._frame_id
        for (_tid, cx, cy, _r) in circles_smoothed:
            p = Pose()
            p.position.x = float(cx)
            p.position.y = float(cy)
            p.position.z = 0.0
            p.orientation.w = 1.0
            pa.poses.append(p)
        self.centers_pub.publish(pa)

        # publish FRANKA PoseArray
        pa_f = PoseArray()
        pa_f.header = scan.header
        pa_f.header.frame_id = FRANKA_FRAME_ID
        for (_tid, cx, cy, _r) in circles_smoothed:
            fx, fy = lidar_to_franka_xy(float(cx), float(cy))
            p = Pose()
            p.position.x = float(fx)
            p.position.y = float(fy)
            p.position.z = 0.0
            p.orientation.w = 1.0
            pa_f.poses.append(p)
        self.centers_pub_franka.publish(pa_f)

        # publish single center: closest to lidar
        if circles_smoothed:
            best = min(
                circles_smoothed,
                key=lambda t: math.hypot(t[1] - LIDAR_CENTER[0], t[2] - LIDAR_CENTER[1])
            )

            _tid, bx, by, _br = best

            msg = PointStamped()
            msg.header = scan.header
            msg.header.frame_id = self._frame_id
            msg.point.x = float(bx)
            msg.point.y = float(by)
            msg.point.z = 0.0
            self.center_pub.publish(msg)

            fx, fy = lidar_to_franka_xy(float(bx), float(by))
            msgf = PointStamped()
            msgf.header = scan.header
            msgf.header.frame_id = FRANKA_FRAME_ID
            msgf.point.x = float(fx)
            msgf.point.y = float(fy)
            msgf.point.z = 0.0
            self.center_pub_franka.publish(msgf)

        # prepare data for rendering + throttled collision publish
        circles_for_collision = []
        for (tid, cx, cy, r) in circles_smoothed:
            fx, fy = lidar_to_franka_xy(float(cx), float(cy))
            circles_for_collision.append((tid, float(fx), float(fy), float(r)))

        with self._lock:
            self._obj_pts = pts_for_display
            self._circles_smoothed = [(cx, cy, r) for (_tid, cx, cy, r) in circles_smoothed]
            self._circles_for_collision = circles_for_collision
            self._have_scan = True

    def render(self):
        img = np.full((IMG_H, IMG_W + PANEL_W, 3), BG_COLOR, dtype=np.uint8)
        ws = img[:, :IMG_W]
        panel = img[:, IMG_W:]

        cv2.rectangle(ws, (0, 0), (IMG_W - 1, IMG_H - 1), WS_BORDER_COLOR, 2)

        lx, ly = LIDAR_CENTER
        if (WORKSPACE["xmin"] <= lx <= WORKSPACE["xmax"]) and (WORKSPACE["ymin"] <= ly <= WORKSPACE["ymax"]):
            lpx, lpy = world_to_pixel(lx, ly)
            lr = meters_to_pixels_length(LIDAR_RADIUS)
            cv2.circle(ws, (lpx, lpy), lr, LIDAR_COLOR, -1)

        icx, icy = IGNORE_CENTER
        if (WORKSPACE["xmin"] <= icx <= WORKSPACE["xmax"]) and (WORKSPACE["ymin"] <= icy <= WORKSPACE["ymax"]):
            ipx, ipy = world_to_pixel(icx, icy)
            ir = meters_to_pixels_length(IGNORE_RADIUS)
            cv2.circle(ws, (ipx, ipy), ir, IGNORE_COLOR, -1)

        with self._lock:
            if not self._have_scan:
                cv2.imshow("workspace", img)
                cv2.waitKey(1)
                return

            pts = self._obj_pts.copy()
            circles = list(self._circles_smoothed)

        for x, y in pts:
            px, py = world_to_pixel(float(x), float(y))
            cv2.circle(ws, (px, py), POINT_RADIUS_PX, POINT_COLOR, -1)

        for (cx, cy, r) in circles:
            cpx, cpy = world_to_pixel(cx, cy)
            rr = meters_to_pixels_length(r)
            cv2.circle(ws, (cpx, cpy), max(1, rr), CIRCLE_COLOR, 2)
            cv2.circle(ws, (cpx, cpy), 4, CENTER_COLOR, -1)

        cv2.rectangle(panel, (0, 0), (PANEL_W - 1, IMG_H - 1), (100, 100, 100), -1)
        cv2.rectangle(panel, (80, 60), (280, 160), (50, 66, 17), -1)
        cv2.rectangle(panel, (80, 700), (280, 800), (50, 66, 17), -1)

        try:
            _lpy = lpy
        except NameError:
            _lpy = IMG_H // 2

        cv2.circle(panel, (200, _lpy), 40, (200, 200, 200), -1)

        cv2.putText(
            panel,
            f"tracks: {len(circles)}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (30, 30, 30),
            2,
            cv2.LINE_AA
        )

        cv2.imshow("workspace", img)
        cv2.waitKey(1)


def main():
    rclpy.init()
    node = LidarWorkspaceLiveCV2()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()