#!/usr/bin/env python3
import numpy as np
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseArray, Pose
from visualization_msgs.msg import Marker, MarkerArray

from scipy.optimize import linear_sum_assignment


class Track:
    def __init__(self, track_id: int, x: np.ndarray, P: np.ndarray):
        self.id = track_id
        self.x = x  # state [x, y, vx, vy]
        self.P = P  # covariance 4x4
        self.age = 0
        self.hits = 1
        self.misses = 0

    def predict(self, F, Q):
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.age += 1

    def update(self, z, H, R):
        # z: [x, y]
        y = z - (H @ self.x)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(self.P.shape[0])
        self.P = (I - K @ H) @ self.P
        self.hits += 1
        self.misses = 0


class MotTracker(Node):
    def __init__(self):
        super().__init__("mot_tracker")

        # Topics
        self.declare_parameter("meas_topic", "/fusion/centroids_pose")
        self.declare_parameter("tracks_topic", "/tracks/poses")
        self.declare_parameter("markers_topic", "/tracks/markers")

        # Tracking params
        self.declare_parameter("gating_dist_m", 5.0)   # association threshold
        self.declare_parameter("max_misses", 5)        # delete after this many misses
        self.declare_parameter("min_hits", 2)          # only publish "confirmed" tracks
        self.declare_parameter("process_var", 5.0)     # KF process noise scaling
        self.declare_parameter("meas_var", 1.0)        # measurement noise variance (m^2)

        self.meas_topic = self.get_parameter("meas_topic").value
        self.tracks_topic = self.get_parameter("tracks_topic").value
        self.markers_topic = self.get_parameter("markers_topic").value

        self.gating = float(self.get_parameter("gating_dist_m").value)
        self.max_misses = int(self.get_parameter("max_misses").value)
        self.min_hits = int(self.get_parameter("min_hits").value)
        self.q_var = float(self.get_parameter("process_var").value)
        self.r_var = float(self.get_parameter("meas_var").value)

        self.sub_meas = self.create_subscription(PoseArray, self.meas_topic, self.on_meas, 10)
        self.pub_tracks = self.create_publisher(PoseArray, self.tracks_topic, 10)
        self.pub_markers = self.create_publisher(MarkerArray, self.markers_topic, 10)

        self.tracks = []
        self.next_id = 1
        self.last_time = None

        self.get_logger().info("MOT tracker ready.")

    def _kf_mats(self, dt: float):
        # State: [x, y, vx, vy]
        F = np.array([
            [1, 0, dt, 0 ],
            [0, 1, 0,  dt],
            [0, 0, 1,  0 ],
            [0, 0, 0,  1 ],
        ], dtype=np.float32)

        # Measurement: [x, y]
        H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float32)

        # Process noise (constant-velocity model)
        q = self.q_var
        dt2 = dt*dt
        dt3 = dt2*dt
        dt4 = dt2*dt2
        Q = q * np.array([
            [dt4/4, 0,     dt3/2, 0    ],
            [0,     dt4/4, 0,     dt3/2],
            [dt3/2, 0,     dt2,   0    ],
            [0,     dt3/2, 0,     dt2  ],
        ], dtype=np.float32)

        R = self.r_var * np.eye(2, dtype=np.float32)
        return F, H, Q, R

    def _posearray_to_measurements(self, msg: PoseArray):
        zs = []
        for p in msg.poses:
            zs.append([p.position.x, p.position.y])
        if len(zs) == 0:
            return np.zeros((0, 2), dtype=np.float32)
        return np.array(zs, dtype=np.float32)

    def _associate(self, tracks_xy: np.ndarray, meas_xy: np.ndarray):
        """
        Returns:
          matches: list of (ti, mi)
          unmatched_tracks: list of track indices
          unmatched_meas: list of measurement indices
        """
        nt = tracks_xy.shape[0]
        nm = meas_xy.shape[0]
        if nt == 0:
            return [], [], list(range(nm))
        if nm == 0:
            return [], list(range(nt)), []

        # cost = euclidean distance
        d = np.linalg.norm(tracks_xy[:, None, :] - meas_xy[None, :, :], axis=2)  # nt x nm

        # Hungarian assignment
        ti, mi = linear_sum_assignment(d)

        matches = []
        unmatched_tracks = set(range(nt))
        unmatched_meas = set(range(nm))

        for t_idx, m_idx in zip(ti, mi):
            if d[t_idx, m_idx] <= self.gating:
                matches.append((t_idx, m_idx))
                unmatched_tracks.discard(t_idx)
                unmatched_meas.discard(m_idx)

        return matches, sorted(list(unmatched_tracks)), sorted(list(unmatched_meas))

    def on_meas(self, msg: PoseArray):
        now = self.get_clock().now()
        if self.last_time is None:
            dt = 0.5  # assume ~2 Hz initially
        else:
            dt = (now - self.last_time).nanoseconds * 1e-9
            dt = max(1e-3, min(dt, 1.0))  # clamp
        self.last_time = now

        F, H, Q, R = self._kf_mats(dt)

        # Predict all tracks
        for trk in self.tracks:
            trk.predict(F, Q)

        # Measurements
        Z = self._posearray_to_measurements(msg)

        # Association
        tracks_xy = np.array([[t.x[0], t.x[1]] for t in self.tracks], dtype=np.float32) if self.tracks else np.zeros((0, 2), dtype=np.float32)
        matches, unmatched_t, unmatched_m = self._associate(tracks_xy, Z)

        # Update matched tracks
        for ti, mi in matches:
            z = Z[mi].astype(np.float32)
            self.tracks[ti].update(z, H, R)

        # Increase misses for unmatched tracks
        for ti in unmatched_t:
            self.tracks[ti].misses += 1

        # Create new tracks for unmatched measurements
        for mi in unmatched_m:
            z = Z[mi]
            x0 = np.array([z[0], z[1], 0.0, 0.0], dtype=np.float32)
            P0 = np.diag([4.0, 4.0, 25.0, 25.0]).astype(np.float32)
            self.tracks.append(Track(self.next_id, x0, P0))
            self.next_id += 1

        # Prune dead tracks
        kept = []
        for t in self.tracks:
            # If not confirmed yet, kill quickly when it misses
            if t.hits < self.min_hits:
                if t.misses >= 2:
                    continue
            # Confirmed tracks use normal max_misses
            if t.misses <= self.max_misses:
                kept.append(t)

        self.tracks = kept


        # Publish outputs
        self._publish_tracks(msg.header.frame_id if msg.header.frame_id else "ego_vehicle")

    def _publish_tracks(self, frame_id: str):
        stamp = self.get_clock().now().to_msg()

        # PoseArray of confirmed tracks
        out = PoseArray()
        out.header.stamp = stamp
        out.header.frame_id = frame_id

        markers = MarkerArray()

        tidx = 0
        for t in self.tracks:
            if t.hits < self.min_hits:
                continue
            if np.linalg.norm(t.x[:2]) > 60.0:
                continue

            p = Pose()
            p.position.x = float(t.x[0])
            p.position.y = float(t.x[1])
            p.position.z = 0.0
            p.orientation.w = 1.0
            out.poses.append(p)

            # Sphere marker
            m = Marker()
            m.header.stamp = stamp
            m.header.frame_id = frame_id
            m.ns = "tracks"
            m.id = t.id
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = float(t.x[0])
            m.pose.position.y = float(t.x[1])
            m.pose.position.z = 0.5
            m.pose.orientation.w = 1.0
            m.scale.x = 1.0
            m.scale.y = 1.0
            m.scale.z = 1.0
            m.color.a = 1.0
            m.color.r = 0.2
            m.color.g = 1.0
            m.color.b = 0.2
            m.lifetime.sec = 0
            markers.markers.append(m)

            # Arrowmarker
            arrow = Marker()
            arrow.header = m.header
            arrow.ns = "track_vel"
            arrow.id = 20000 + t.id
            arrow.type = Marker.ARROW
            arrow.action = Marker.ADD

            arrow.pose.position.x = float(t.x[0])
            arrow.pose.position.y = float(t.x[1])
            arrow.pose.position.z = 0.5
            arrow.pose.orientation.w = 1.0

            arrow.scale.x = 0.5   # shaft diameter
            arrow.scale.y = 0.8
            arrow.scale.z = 0.8

            vx, vy = t.x[2], t.x[3]
            speed = np.sqrt(vx**2 + vy**2)

            arrow.points = []
            from geometry_msgs.msg import Point
            p_start = Point()
            p_start.x = float(t.x[0])
            p_start.y = float(t.x[1])
            p_start.z = 0.5

            p_end = Point()
            p_end.x = float(t.x[0] + vx)
            p_end.y = float(t.x[1] + vy)
            p_end.z = 0.5

            arrow.points.append(p_start)
            arrow.points.append(p_end)

            arrow.color.a = 1.0
            arrow.color.r = 0.0
            arrow.color.g = 0.6
            arrow.color.b = 1.0

            markers.markers.append(arrow)


            # ID text marker
            txt = Marker()
            txt.header = m.header
            txt.ns = "track_ids"
            txt.id = 10000 + t.id
            txt.type = Marker.TEXT_VIEW_FACING
            txt.action = Marker.ADD
            txt.pose.position.x = float(t.x[0])
            txt.pose.position.y = float(t.x[1])
            txt.pose.position.z = 2.0
            txt.pose.orientation.w = 1.0
            txt.scale.z = 1.0
            txt.color.a = 1.0
            txt.color.r = 1.0
            txt.color.g = 1.0
            txt.color.b = 1.0
            txt.text = f"ID {t.id}"
            txt.lifetime.sec = 0
            markers.markers.append(txt)

            tidx += 1

        self.pub_tracks.publish(out)
        self.pub_markers.publish(markers)


def main():
    rclpy.init()
    node = MotTracker()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
