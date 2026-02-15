#!/usr/bin/env python3
import math
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from sensor_msgs.msg import PointCloud2, CameraInfo, Image
from vision_msgs.msg import Detection2DArray
from visualization_msgs.msg import Marker, MarkerArray
from cv_bridge import CvBridge
from tf2_ros import Buffer, TransformListener
from geometry_msgs.msg import PoseArray, Pose




def pointcloud2_to_xyz(msg: PointCloud2) -> np.ndarray:
    # Assumes fields x,y,z are float32 and point_step >= 12 (your publisher uses exactly 12)
    npts = msg.width * msg.height
    if npts == 0:
        return np.zeros((0, 3), dtype=np.float32)
    data = np.frombuffer(msg.data, dtype=np.float32)
    pts = data.reshape(-1, 3)  # because point_step = 12 bytes => 3 float32
    return pts


def tf_to_matrix(tf_msg) -> np.ndarray:
    # geometry_msgs/TransformStamped -> 4x4
    t = tf_msg.transform.translation
    q = tf_msg.transform.rotation  # xyzw in ROS message
    x, y, z = float(t.x), float(t.y), float(t.z)
    qx, qy, qz, qw = float(q.x), float(q.y), float(q.z), float(q.w)

    # quaternion to rotation matrix
    # (standard formula)
    R = np.array([
        [1 - 2*(qy*qy + qz*qz),     2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
        [    2*(qx*qy + qz*qw), 1 - 2*(qx*qx + qz*qz),     2*(qy*qz - qx*qw)],
        [    2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw), 1 - 2*(qx*qx + qy*qy)],
    ], dtype=np.float32)

    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R
    T[:3, 3] = np.array([x, y, z], dtype=np.float32)
    return T


class CentroidFusion(Node):
    def __init__(self):
        super().__init__("centroid_fusion")

        self.declare_parameter("lidar_topic", "/lidar/points")
        self.declare_parameter("detections_topic", "/yolo/detections2d")
        self.declare_parameter("caminfo_topic", "/camera/camera_info")
        self.declare_parameter("marker_topic", "/fusion/centroids")
        self.declare_parameter("target_frame", "ego_vehicle")  # publish markers in ego frame
        self.declare_parameter("max_points", 30000)            # downsample for speed
        self.declare_parameter("min_points_in_box", 20)
        self.declare_parameter("image_topic", "/camera/image_raw")
        self.declare_parameter("overlay_topic", "/fusion/overlay")
        self.declare_parameter("box_padding_px", 5)      # slightly expand bbox for more lidar points
        self.declare_parameter("publish_overlay", True)


        self.lidar_topic = self.get_parameter("lidar_topic").value
        self.det_topic = self.get_parameter("detections_topic").value
        self.caminfo_topic = self.get_parameter("caminfo_topic").value
        self.marker_topic = self.get_parameter("marker_topic").value
        self.target_frame = self.get_parameter("target_frame").value
        self.max_points = int(self.get_parameter("max_points").value)
        self.min_points_in_box = int(self.get_parameter("min_points_in_box").value)
        self.image_topic = self.get_parameter("image_topic").value
        self.overlay_topic = self.get_parameter("overlay_topic").value
        self.box_pad = int(self.get_parameter("box_padding_px").value)
        self.publish_overlay = bool(self.get_parameter("publish_overlay").value)

        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        self.bridge = CvBridge()
        self.last_img = None
        self.last_img_header = None
        self.sub_img = self.create_subscription(Image, self.image_topic, self.on_img, qos_sensor)
        self.pub_overlay = self.create_publisher(Image, self.overlay_topic, 5) if self.publish_overlay else None

        

        self.sub_pc = self.create_subscription(PointCloud2, self.lidar_topic, self.on_pc, qos_sensor)
        self.sub_det = self.create_subscription(Detection2DArray, self.det_topic, self.on_det, 10)
        self.sub_caminfo = self.create_subscription(CameraInfo, self.caminfo_topic, self.on_caminfo, 10)

        self.pub_markers = self.create_publisher(MarkerArray, self.marker_topic, 10)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.last_pc = None
        self.last_pc_stamp = None
        self.last_pc_frame = None

        self.fx = self.fy = self.cx = self.cy = None
        self.img_w = self.img_h = None

        self.get_logger().info("Centroid fusion node ready.")

        self.pub_centroids = self.create_publisher(PoseArray, "/fusion/centroids_pose", 10)


    def on_caminfo(self, msg: CameraInfo):
        self.fx = msg.k[0]
        self.fy = msg.k[4]
        self.cx = msg.k[2]
        self.cy = msg.k[5]
        self.img_w = msg.width
        self.img_h = msg.height

    def on_pc(self, msg: PointCloud2):
        self.last_pc = msg
        self.last_pc_stamp = msg.header.stamp
        self.last_pc_frame = msg.header.frame_id

    def on_img(self, msg: Image):
        self.last_img = msg
        self.last_img_header = msg.header


    def on_det(self, msg: Detection2DArray):
        # Need image + lidar + intrinsics
        if self.publish_overlay and self.last_img is None:
            return
        if self.last_pc is None or self.fx is None:
            return

        # Prepare overlay image ONCE
        overlay_img = None
        if self.publish_overlay and self.last_img is not None:
            try:
                overlay_img = self.bridge.imgmsg_to_cv2(self.last_img, desired_encoding="bgr8").copy()
            except Exception as e:
                self.get_logger().warning(f"overlay cv_bridge failed: {e}")
                overlay_img = None

        # TF lookups
        try:
            tf_target_from_lidar = self.tf_buffer.lookup_transform(
                self.target_frame, self.last_pc_frame, rclpy.time.Time()
            )
            cam_frame = msg.header.frame_id if msg.header.frame_id else "cam_front"
            tf_cam_from_target = self.tf_buffer.lookup_transform(
                cam_frame, self.target_frame, rclpy.time.Time()
            )
        except Exception as e:
            self.get_logger().warning(f"TF lookup failed: {e}")
            return

        T_t_l = tf_to_matrix(tf_target_from_lidar)   # target <- lidar
        T_c_t = tf_to_matrix(tf_cam_from_target)     # cam <- target

        pts_l = pointcloud2_to_xyz(self.last_pc)
        if pts_l.shape[0] == 0:
            return

        # Downsample for speed
        if pts_l.shape[0] > self.max_points:
            idx = np.random.choice(pts_l.shape[0], self.max_points, replace=False)
            pts_l = pts_l[idx]

        # lidar -> target (ego)
        ones = np.ones((pts_l.shape[0], 1), dtype=np.float32)
        pts_l_h = np.hstack([pts_l.astype(np.float32), ones])
        pts_t_h = (T_t_l @ pts_l_h.T).T
        pts_t = pts_t_h[:, :3]

        # target -> cam
        pts_t_h = np.hstack([pts_t, ones])
        pts_c_h = (T_c_t @ pts_t_h.T).T
        pts_c = pts_c_h[:, :3]  # in camera frame

        # Points in front of camera
        z = pts_c[:, 2]
        valid = z > 0.1
        pts_c = pts_c[valid]
        pts_t = pts_t[valid]

        if pts_c.shape[0] == 0:
            # Still publish overlay image (no lidar points in view)
            if self.publish_overlay and overlay_img is not None and self.pub_overlay is not None:
                out = self.bridge.cv2_to_imgmsg(overlay_img, encoding="bgr8")
                out.header = self.last_img_header
                self.pub_overlay.publish(out)
            return

        # Project to image plane
        u = (self.fx * (pts_c[:, 0] / pts_c[:, 2])) + self.cx
        v = (self.fy * (pts_c[:, 1] / pts_c[:, 2])) + self.cy

        # Image bounds
        in_img = (u >= 0) & (u < self.img_w) & (v >= 0) & (v < self.img_h)
        u = u[in_img]
        v = v[in_img]
        pts_t = pts_t[in_img]

        markers = MarkerArray()
        now = self.get_clock().now().to_msg()

        poses = PoseArray()
        poses.header.stamp = now
        poses.header.frame_id = self.target_frame


        mid = 0
        for det in msg.detections:
            cx = det.bbox.center.position.x
            cy = det.bbox.center.position.y
            w = det.bbox.size_x
            h = det.bbox.size_y

            # bbox corners
            x1 = cx - w / 2.0
            y1 = cy - h / 2.0
            x2 = cx + w / 2.0
            y2 = cy + h / 2.0

            # pad bbox for better lidar association
            x1p = max(0.0, x1 - self.box_pad)
            y1p = max(0.0, y1 - self.box_pad)
            x2p = min(float(self.img_w - 1), x2 + self.box_pad)
            y2p = min(float(self.img_h - 1), y2 + self.box_pad)

            # ALWAYS draw bbox on overlay (even if lidar missing)
            if overlay_img is not None:
                cv2.rectangle(
                    overlay_img,
                    (int(x1p), int(y1p)),
                    (int(x2p), int(y2p)),
                    (0, 165, 255), 2
                )

            inside = (u >= x1p) & (u <= x2p) & (v >= y1p) & (v <= y2p)
            pts_obj = pts_t[inside]

            if pts_obj.shape[0] < self.min_points_in_box:
                if overlay_img is not None:
                    cv2.putText(
                        overlay_img, "no lidar",
                        (int(x1p), max(int(y1p) - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 165, 255), 2, cv2.LINE_AA
                    )
                continue

            ranges = np.linalg.norm(pts_obj, axis=1)

            r_near = np.percentile(ranges, 10)   # nearer surface
            gate = 2.0                           # meters (tune 1.5–3.0)
            pts_obj = pts_obj[(ranges >= r_near) & (ranges <= r_near + gate)]


            if pts_obj.shape[0] < self.min_points_in_box:
                continue
            
            pts_obj = pts_obj[pts_obj[:, 2] > -1.2]

            # Robust centroid + distance
            centroid = np.median(pts_obj, axis=0)
            p = Pose()
            p.position.x = float(centroid[0])
            p.position.y = float(centroid[1])
            p.position.z = float(centroid[2])
            p.orientation.w = 1.0
            poses.poses.append(p)

            dist = float(np.linalg.norm(centroid))

            # Draw distance text on overlay
            if overlay_img is not None:
                cv2.putText(
                    overlay_img, f"{dist:.1f} m",
                    (int(x1p), max(int(y1p) - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 165, 255), 2, cv2.LINE_AA
                )

            # 3D marker sphere
            m = Marker()
            m.header.stamp = now
            m.header.frame_id = self.target_frame
            m.ns = "centroids"
            m.id = mid
            mid += 1
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = float(centroid[0])
            m.pose.position.y = float(centroid[1])
            m.pose.position.z = float(centroid[2])
            m.pose.orientation.w = 1.0
            m.scale.x = 1.2
            m.scale.y = 1.2
            m.scale.z = 1.2
            m.color.a = 1.0
            m.color.r = 1.0
            m.color.g = 0.3
            m.color.b = 0.0
            m.lifetime.sec = 0
            m.lifetime.nanosec = 0
            markers.markers.append(m)

            # 3D label marker
            t = Marker()
            t.header = m.header
            t.ns = "labels"
            t.id = 1000 + m.id
            t.type = Marker.TEXT_VIEW_FACING
            t.action = Marker.ADD
            t.pose.position.x = float(centroid[0])
            t.pose.position.y = float(centroid[1])
            t.pose.position.z = float(centroid[2] + 1.0)
            t.pose.orientation.w = 1.0
            t.scale.z = 1.2
            t.color.a = 1.0
            t.color.r = 1.0
            t.color.g = 1.0
            t.color.b = 1.0
            t.text = f"{dist:.1f} m"
            t.lifetime.sec = 0
            t.lifetime.nanosec = 0
            markers.markers.append(t)

        # Publish markers
        self.pub_markers.publish(markers)
        self.pub_centroids.publish(poses)


        # Publish overlay image (with boxes/text)
        if self.publish_overlay and overlay_img is not None and self.pub_overlay is not None:
            out = self.bridge.cv2_to_imgmsg(overlay_img, encoding="bgr8")
            out.header = self.last_img_header
            self.pub_overlay.publish(out)



def main():
    rclpy.init()
    node = CentroidFusion()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
