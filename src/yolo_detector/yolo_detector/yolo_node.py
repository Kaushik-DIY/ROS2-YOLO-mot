#!/usr/bin/env python3
import os
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy

from sensor_msgs.msg import Image
from cv_bridge import CvBridge

from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
from vision_msgs.msg import BoundingBox2D

import numpy as np
import cv2

from ultralytics import YOLO


class YoloDetector(Node):
    def __init__(self):
        super().__init__("yolo_detector")

        # ---------------- Params ----------------
        self.declare_parameter("image_topic", "/camera/image_raw")
        self.declare_parameter("overlay_topic", "/yolo/overlay")
        self.declare_parameter("detections_topic", "/yolo/detections2d")

        self.declare_parameter("model", "yolov8n.pt")   # small + fast
        self.declare_parameter("conf", 0.30)
        self.declare_parameter("imgsz", 640)
        self.declare_parameter("device", -1)        # device: -1 = auto, -2 = cpu, 0/1/... = GPU index
        self.declare_parameter("publish_overlay", True)
        self.declare_parameter("max_fps", 10.0)         # limit compute

        self.image_topic = self.get_parameter("image_topic").value
        self.overlay_topic = self.get_parameter("overlay_topic").value
        self.detections_topic = self.get_parameter("detections_topic").value

        self.model_name = self.get_parameter("model").value
        self.conf = float(self.get_parameter("conf").value)
        self.imgsz = int(self.get_parameter("imgsz").value)
        dev = int(self.get_parameter("device").value)
        if dev == -1:
            self.device = "auto"
        elif dev == -2:
            self.device = "cpu"
        else:
            self.device = str(dev)
        self.publish_overlay = bool(self.get_parameter("publish_overlay").value)
        self.max_fps = float(self.get_parameter("max_fps").value)

        # ---------------- QoS (sensor-friendly) ----------------
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        self.bridge = CvBridge()
        self.sub = self.create_subscription(Image, self.image_topic, self.on_image, qos)

        self.pub_det = self.create_publisher(Detection2DArray, self.detections_topic, 5)
        self.pub_ov = self.create_publisher(Image, self.overlay_topic, 5) if self.publish_overlay else None

        # ---------------- Load model ----------------
        self.get_logger().info(f"Loading YOLO model: {self.model_name}")
        self.model = YOLO(self.model_name)

        # map class index -> name
        self.names = self.model.names

        # simple FPS limiter
        self.min_dt = 1.0 / max(self.max_fps, 0.1)
        self.last_run_t = 0.0

        self.get_logger().info(
            f"YOLO ready. Subscribing: {self.image_topic} | Publishing: {self.detections_topic}"
        )

    def on_image(self, msg: Image):
        now = time.time()
        if (now - self.last_run_t) < self.min_dt:
            return
        self.last_run_t = now

        # Convert ROS Image -> OpenCV BGR
        try:
            img_bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().warning(f"cv_bridge conversion failed: {e}")
            return

        # Run YOLO
        # device: "auto" lets ultralytics choose; you can force cpu or 0 later.
        results = self.model.predict(
            source=img_bgr,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False
        )

        det_array = Detection2DArray()
        det_array.header = msg.header  # keep same time + frame

        overlay = img_bgr.copy()

        # YOLO returns one result per image
        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            self.pub_det.publish(det_array)
            if self.publish_overlay:
                ov_msg = self.bridge.cv2_to_imgmsg(overlay, encoding="bgr8")
                ov_msg.header = msg.header
                self.pub_ov.publish(ov_msg)
            return

        # Boxes are xyxy
        boxes_xyxy = r.boxes.xyxy.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()
        class_ids = r.boxes.cls.cpu().numpy().astype(int)

        for (x1, y1, x2, y2), score, cid in zip(boxes_xyxy, scores, class_ids):
            # vision_msgs expects center + size
            cx = float((x1 + x2) / 2.0)
            cy = float((y1 + y2) / 2.0)
            w = float(x2 - x1)
            h = float(y2 - y1)

            det = Detection2D()
            det.header = msg.header

            bbox = BoundingBox2D()
            bbox.center.position.x = cx
            bbox.center.position.y = cy
            bbox.size_x = w
            bbox.size_y = h
            det.bbox = bbox

            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = str(cid)           # keep numeric id as string
            hyp.hypothesis.score = float(score)
            det.results.append(hyp)

            det_array.detections.append(det)

            # overlay draw
            if self.publish_overlay:
                label = f"{self.names.get(cid, str(cid))}:{score:.2f}"
                cv2.rectangle(overlay, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(overlay, label, (int(x1), max(int(y1) - 5, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

        self.pub_det.publish(det_array)

        if self.publish_overlay:
            ov_msg = self.bridge.cv2_to_imgmsg(overlay, encoding="bgr8")
            ov_msg.header = msg.header
            self.pub_ov.publish(ov_msg)


def main():
    rclpy.init()
    node = YoloDetector()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
