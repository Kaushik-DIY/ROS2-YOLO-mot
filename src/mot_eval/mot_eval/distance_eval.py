#!/usr/bin/env python3
import os
import numpy as np

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import PoseArray

from scipy.optimize import linear_sum_assignment
from nuscenes.nuscenes import NuScenes


# -------------------------
# Rigid transform utilities
# nuScenes rotation is [w, x, y, z]
# -------------------------
def quat_wxyz_to_R(q):
    qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    R = np.array([
        [1 - 2*(qy*qy + qz*qz),     2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
        [    2*(qx*qy + qz*qw), 1 - 2*(qx*qx + qz*qz),     2*(qy*qz - qx*qw)],
        [    2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw), 1 - 2*(qx*qx + qy*qy)],
    ], dtype=np.float32)
    return R


def T_from_tr(translation, rotation_wxyz):
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = quat_wxyz_to_R(rotation_wxyz)
    T[:3, 3] = np.array(translation, dtype=np.float32)
    return T


class NuScenesDistanceEval(Node):
    """
    Distance sanity-check evaluator:
    - Matches fused centroids (ego frame) to nuScenes GT centers (ego frame)
    - Prints center error statistics (median/mean/p90) in meters
    - No MOT metrics (no ID switches, no MOTA)
    """

    def __init__(self):
        super().__init__("nuscenes_distance_eval")

        # nuScenes
        self.declare_parameter("dataroot", os.path.expanduser("~/datasets/nuscenes/v1.0-mini"))
        self.declare_parameter("version", "v1.0-mini")
        self.declare_parameter("cam_channel", "CAM_FRONT")

        # ROS topics
        self.declare_parameter("sample_token_topic", "/nuscenes/sample_token")
        self.declare_parameter("pred_pose_topic", "/fusion/centroids_pose")  # PoseArray in ego frame

        # Filters / matching
        self.declare_parameter("match_dist_m", 5.0)     # gating threshold for matching
        self.declare_parameter("max_range_m", 60.0)
        self.declare_parameter("front_only", True)      # ego x > 0
        self.declare_parameter("print_every_n", 25)

        self.dataroot = self.get_parameter("dataroot").value
        self.version = self.get_parameter("version").value
        self.cam_channel = self.get_parameter("cam_channel").value

        self.sample_token_topic = self.get_parameter("sample_token_topic").value
        self.pred_pose_topic = self.get_parameter("pred_pose_topic").value

        self.match_dist = float(self.get_parameter("match_dist_m").value)
        self.max_range = float(self.get_parameter("max_range_m").value)
        self.front_only = bool(self.get_parameter("front_only").value)
        self.print_every = int(self.get_parameter("print_every_n").value)

        self.get_logger().info(f"Loading nuScenes {self.version} from {self.dataroot}")
        self.nusc = NuScenes(version=self.version, dataroot=self.dataroot, verbose=False)

        # Class filter aligned with COCO-YOLO realism
        self.keep_exact = {
            "vehicle.car",
            "vehicle.truck",
            "vehicle.motorcycle",
            "vehicle.bicycle",
        }
        self.keep_prefix = [
            "vehicle.bus.",         # bendy + rigid
            "human.pedestrian.",    # adult/child/worker/police
        ]
        self.drop_exact = {"vehicle.trailer", "vehicle.construction"}

        # latest predictions (ego frame)
        self.last_pred_xy = None  # Nx2
        self.frames = 0
        self.err_all = []  # accumulate matched errors over time

        self.create_subscription(PoseArray, self.pred_pose_topic, self.on_pred, 10)
        self.create_subscription(String, self.sample_token_topic, self.on_token, 10)

        self.get_logger().info("Distance evaluator ready.")

    def on_pred(self, msg: PoseArray):
        if len(msg.poses) == 0:
            self.last_pred_xy = np.zeros((0, 2), dtype=np.float32)
            return

        xy = []
        for p in msg.poses:
            xy.append([float(p.position.x), float(p.position.y)])
        self.last_pred_xy = np.array(xy, dtype=np.float32)

    def _filter_xy(self, xy: np.ndarray) -> np.ndarray:
        if xy.shape[0] == 0:
            return xy
        r = np.linalg.norm(xy, axis=1)
        keep = r <= self.max_range
        if self.front_only:
            keep = keep & (xy[:, 0] > 0.0)
        return xy[keep]

    def _gt_centers_ego_visible_cam(self, sample_token: str):
        """
        Returns GT xy centers in ego frame for objects that are:
        - in selected classes
        - projected inside CAM_FRONT image
        - within range/front filters (in ego)
        """
        sample = self.nusc.get("sample", sample_token)

        cam_sd_token = sample["data"][self.cam_channel]
        cam_sd = self.nusc.get("sample_data", cam_sd_token)

        calib_cam = self.nusc.get("calibrated_sensor", cam_sd["calibrated_sensor_token"])
        K = np.array(calib_cam["camera_intrinsic"], dtype=np.float32)

        ego_pose_cam = self.nusc.get("ego_pose", cam_sd["ego_pose_token"])
        T_global_from_ego = T_from_tr(ego_pose_cam["translation"], ego_pose_cam["rotation"])
        T_ego_from_global = np.linalg.inv(T_global_from_ego)

        # sensor->ego (nuScenes), so ego<-cam; invert to get cam<-ego
        T_ego_from_cam = T_from_tr(calib_cam["translation"], calib_cam["rotation"])
        T_cam_from_ego = np.linalg.inv(T_ego_from_cam)

        img_w = cam_sd["width"]
        img_h = cam_sd["height"]

        gt_xy = []

        for ann_token in sample["anns"]:
            ann = self.nusc.get("sample_annotation", ann_token)
            cat = ann["category_name"]

            if cat in self.drop_exact:
                continue
            keep = (cat in self.keep_exact) or any(cat.startswith(p) for p in self.keep_prefix)
            if not keep:
                continue

            # center in global
            c_g = np.array([ann["translation"][0], ann["translation"][1], ann["translation"][2], 1.0], dtype=np.float32)

            # global -> ego
            c_e = (T_ego_from_global @ c_g)[:3]

            # ego -> cam (for visibility test)
            c_c = (T_cam_from_ego @ np.array([c_e[0], c_e[1], c_e[2], 1.0], dtype=np.float32))[:3]
            if c_c[2] <= 0.1:
                continue

            # project
            u = (K[0, 0] * (c_c[0] / c_c[2])) + K[0, 2]
            v = (K[1, 1] * (c_c[1] / c_c[2])) + K[1, 2]
            if not (0.0 <= u < img_w and 0.0 <= v < img_h):
                continue

            xy = np.array([c_e[0], c_e[1]], dtype=np.float32)
            r = float(np.linalg.norm(xy))
            if r > self.max_range:
                continue
            if self.front_only and c_e[0] <= 0.0:
                continue

            gt_xy.append([float(c_e[0]), float(c_e[1])])

        if len(gt_xy) == 0:
            return np.zeros((0, 2), dtype=np.float32)

        return np.array(gt_xy, dtype=np.float32)

    def on_token(self, msg: String):
        if self.last_pred_xy is None:
            return

        self.frames += 1

        pred_xy = self._filter_xy(self.last_pred_xy.copy())
        gt_xy = self._gt_centers_ego_visible_cam(msg.data)

        # If either empty, just report occasionally
        if pred_xy.shape[0] == 0 or gt_xy.shape[0] == 0:
            if self.frames % self.print_every == 0:
                self.get_logger().info(
                    f"frames={self.frames} | GT={gt_xy.shape[0]} | Pred={pred_xy.shape[0]} | matched=0 | err[m]: n/a"
                )
            return

        # Match with Hungarian + gating
        D = np.linalg.norm(pred_xy[:, None, :] - gt_xy[None, :, :], axis=2)  # Np x Ng
        Dg = D.copy()
        Dg[Dg > self.match_dist] = 1e6

        pi, gi = linear_sum_assignment(Dg)

        errs = []
        for p_i, g_i in zip(pi, gi):
            if D[p_i, g_i] <= self.match_dist:
                errs.append(float(D[p_i, g_i]))

        if len(errs) > 0:
            self.err_all.extend(errs)

        # Print stats occasionally
        if self.frames % self.print_every == 0:
            if len(errs) > 0:
                arr = np.array(errs, dtype=np.float32)
                med = float(np.median(arr))
                mean = float(np.mean(arr))
                p90 = float(np.percentile(arr, 90))
                self.get_logger().info(
                    f"frames={self.frames} | GT={gt_xy.shape[0]} | Pred={pred_xy.shape[0]} | matched={len(errs)} | "
                    f"err[m]: med={med:.2f} mean={mean:.2f} p90={p90:.2f} (gate={self.match_dist:.1f}m)"
                )
            else:
                self.get_logger().info(
                    f"frames={self.frames} | GT={gt_xy.shape[0]} | Pred={pred_xy.shape[0]} | matched=0 | err[m]: n/a "
                    f"(gate={self.match_dist:.1f}m)"
                )


def main():
    rclpy.init()
    node = NuScenesDistanceEval()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
