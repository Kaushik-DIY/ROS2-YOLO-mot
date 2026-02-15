#!/usr/bin/env python3
import os
from typing import Optional

import numpy as np

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2, PointField
from std_msgs.msg import Header, String
from cv_bridge import CvBridge

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud

from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster

from sensor_msgs.msg import CameraInfo



def make_pointcloud2(points_xyz: np.ndarray, stamp, frame_id: str) -> PointCloud2:
    msg = PointCloud2()
    msg.header = Header()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id

    msg.height = 1
    msg.width = int(points_xyz.shape[0])

    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = True
    msg.data = points_xyz.astype(np.float32).tobytes()
    return msg


class NuScenesPlayer(Node):
    def __init__(self):
        super().__init__("nuscenes_player")

        self.declare_parameter("dataroot", os.environ.get("NUSCENES_ROOT", ""))
        self.declare_parameter("version", "v1.0-mini")
        self.declare_parameter("scene_index", 0)
        self.declare_parameter("rate_hz", 2.0)
        self.declare_parameter("camera_channel", "CAM_FRONT")
        self.declare_parameter("lidar_channel", "LIDAR_TOP")
        self.declare_parameter("loop", True)

        dataroot = self.get_parameter("dataroot").get_parameter_value().string_value
        version = self.get_parameter("version").get_parameter_value().string_value
        self.scene_index = self.get_parameter("scene_index").get_parameter_value().integer_value
        self.rate_hz = self.get_parameter("rate_hz").get_parameter_value().double_value
        self.camera_channel = self.get_parameter("camera_channel").get_parameter_value().string_value
        self.lidar_channel = self.get_parameter("lidar_channel").get_parameter_value().string_value
        self.loop = self.get_parameter("loop").get_parameter_value().bool_value

        # TF broadcasters
        self.tf_broadcaster = TransformBroadcaster(self)
        self.tf_static_broadcaster = StaticTransformBroadcaster(self)
        self.world_frame = "world"
        self.ego_frame = "ego_vehicle"
        self.lidar_frame = "lidar_top"
        self.cam_frame = "cam_front"

        if not dataroot or not os.path.isdir(dataroot):
            raise RuntimeError(
                f"Invalid dataroot '{dataroot}'. "
                f"Set env NUSCENES_ROOT or pass --ros-args -p dataroot:=..."
            )

        self.get_logger().info(f"Loading nuScenes: version={version}, dataroot={dataroot}")
        self.nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)

        if self.scene_index < 0 or self.scene_index >= len(self.nusc.scene):
            raise RuntimeError(f"scene_index out of range: {self.scene_index}")

        self.scene = self.nusc.scene[self.scene_index]
        self.first_sample_token = self.scene["first_sample_token"]

        # Publish static transforms using calibration of the first sample
        first_sample = self.nusc.get("sample", self.first_sample_token)

        # Get sample_data tokens for camera and lidar (first frame)
        cam_sd_token = first_sample["data"][self.camera_channel]
        lidar_sd_token = first_sample["data"][self.lidar_channel]

        cam_sd = self.nusc.get("sample_data", cam_sd_token)
        lidar_sd = self.nusc.get("sample_data", lidar_sd_token)

        cam_cs = self.nusc.get("calibrated_sensor", cam_sd["calibrated_sensor_token"])
        K = cam_cs.get("camera_intrinsic", None)
        if K is not None:
            self.cam_K = K  # 3x3 list

        lidar_cs = self.nusc.get("calibrated_sensor", lidar_sd["calibrated_sensor_token"])

        static_msgs = []

        # ego_vehicle -> lidar_top
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = self.ego_frame
        t.child_frame_id = self.lidar_frame
        t.transform.translation.x = float(lidar_cs["translation"][0])
        t.transform.translation.y = float(lidar_cs["translation"][1])
        t.transform.translation.z = float(lidar_cs["translation"][2])
        t.transform.rotation.w = float(lidar_cs["rotation"][0])
        t.transform.rotation.x = float(lidar_cs["rotation"][1])
        t.transform.rotation.y = float(lidar_cs["rotation"][2])
        t.transform.rotation.z = float(lidar_cs["rotation"][3])
        static_msgs.append(t)

        # ego_vehicle -> cam_front
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = self.ego_frame
        t.child_frame_id = self.cam_frame
        t.transform.translation.x = float(cam_cs["translation"][0])
        t.transform.translation.y = float(cam_cs["translation"][1])
        t.transform.translation.z = float(cam_cs["translation"][2])
        t.transform.rotation.w = float(cam_cs["rotation"][0])
        t.transform.rotation.x = float(cam_cs["rotation"][1])
        t.transform.rotation.y = float(cam_cs["rotation"][2])
        t.transform.rotation.z = float(cam_cs["rotation"][3])
        static_msgs.append(t)

        self.tf_static_broadcaster.sendTransform(static_msgs)
        self.get_logger().info("Published TF_STATIC: ego_vehicle -> (lidar_top, cam_front)")

        

        self.cur_sample_token: Optional[str] = self.first_sample_token

        self.bridge = CvBridge()
        self.pub_img = self.create_publisher(Image, "/camera/image_raw", 5)
        self.pub_pc = self.create_publisher(PointCloud2, "/lidar/points", 5)

        period = 1.0 / max(self.rate_hz, 0.1)
        self.timer = self.create_timer(period, self.on_timer)

        self.pub_caminfo = self.create_publisher(CameraInfo, "/camera/camera_info", 5)
        self.cam_K = None
        self.cam_K = cam_cs.get("camera_intrinsic", None)
        self.pub_sample_token = self.create_publisher(String, "/nuscenes/sample_token", 10)



    def on_timer(self):
        # If token is empty, we reached the end.
        if not self.cur_sample_token:
            if self.loop:
                self.get_logger().info("End of scene reached. Looping to start.")
                self.cur_sample_token = self.first_sample_token
                return
            else:
                self.get_logger().info("End of scene reached. Stopping.")
                self.timer.cancel()
                return

        # Normal playback (publish current frame)
        sample = self.nusc.get("sample", self.cur_sample_token)
        msg_tok = String()
        msg_tok.data = self.cur_sample_token
        self.pub_sample_token.publish(msg_tok)


        # Camera sample_data
        cam_token = sample["data"][self.camera_channel]
        cam_sd = self.nusc.get("sample_data", cam_token)
        cam_path = os.path.join(self.nusc.dataroot, cam_sd["filename"])

        # LiDAR sample_data
        lidar_token = sample["data"][self.lidar_channel]
        lidar_sd = self.nusc.get("sample_data", lidar_token)
        lidar_path = os.path.join(self.nusc.dataroot, lidar_sd["filename"])


        # Use one consistent timestamp for TF + sensor messages
        stamp = self.get_clock().now().to_msg()

        # Get ego pose from lidar sample_data
        ego_pose = self.nusc.get("ego_pose", lidar_sd["ego_pose_token"])

        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = self.world_frame       # "world"
        tf.child_frame_id = self.ego_frame          # "ego_vehicle"
        tf.transform.translation.x = float(ego_pose["translation"][0])
        tf.transform.translation.y = float(ego_pose["translation"][1])
        tf.transform.translation.z = float(ego_pose["translation"][2])
        tf.transform.rotation.w = float(ego_pose["rotation"][0])
        tf.transform.rotation.x = float(ego_pose["rotation"][1])
        tf.transform.rotation.y = float(ego_pose["rotation"][2])
        tf.transform.rotation.z = float(ego_pose["rotation"][3])

        self.tf_broadcaster.sendTransform(tf)

        # Publish image
        import cv2
        img_bgr = cv2.imread(cam_path, cv2.IMREAD_COLOR)
        if self.cam_K is not None:
            h, w = img_bgr.shape[:2]
            caminfo = CameraInfo()
            caminfo.header.stamp = stamp
            caminfo.header.frame_id = self.cam_frame
            caminfo.width = w
            caminfo.height = h

            # K is 3x3
            caminfo.k = [
                float(self.cam_K[0][0]), float(self.cam_K[0][1]), float(self.cam_K[0][2]),
                float(self.cam_K[1][0]), float(self.cam_K[1][1]), float(self.cam_K[1][2]),
                float(self.cam_K[2][0]), float(self.cam_K[2][1]), float(self.cam_K[2][2]),
            ]
            caminfo.p = [
                caminfo.k[0], caminfo.k[1], caminfo.k[2], 0.0,
                caminfo.k[3], caminfo.k[4], caminfo.k[5], 0.0,
                caminfo.k[6], caminfo.k[7], caminfo.k[8], 0.0,
            ]
            self.pub_caminfo.publish(caminfo)


        if img_bgr is not None:
            msg_img = self.bridge.cv2_to_imgmsg(img_bgr, encoding="bgr8")
            msg_img.header.stamp = stamp
            msg_img.header.frame_id = self.cam_frame
            self.pub_img.publish(msg_img)
        else:
            self.get_logger().warning(f"Failed to read image: {cam_path}")

        # Publish point cloud (XYZ)
        pc = LidarPointCloud.from_file(lidar_path)
        pts = pc.points[:3, :].T
        msg_pc = make_pointcloud2(pts, stamp, frame_id=self.lidar_frame)
        self.pub_pc.publish(msg_pc)

        # Advance to next keyframe sample
        self.cur_sample_token = sample["next"]


def main():
    rclpy.init()
    node = NuScenesPlayer()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()