# ROS2 nuScenes YOLO + LiDAR Sensor Fusion Multi-Object Tracking (MOT)

End-to-end perception + tracking demo using **nuScenes**:
- **2D detection** with **YOLOv8 (PyTorch/Ultralytics)**
- **Camera–LiDAR fusion** by projecting LiDAR points into the image and estimating **3D centroids + metric distance**
- **Temporal multi-object tracking** using **Kalman filtering + data association**
- **RViz2 demo** with overlays, 3D markers, track IDs, and distance labels
- **Distance sanity evaluation** against nuScenes GT (median/mean/p90 error)

> Built for: **Ubuntu 22.04 + ROS2 Humble** (simulation-only, no hardware)

---

## Demo
A short output preview of the ROS2 + YOLO + LiDAR fusion multi-object tracking pipeline:

![ROS2 YOLO LiDAR MOT demo](demo.gif)

For the full 14-second video, open: [assets/demo.mp4](demo.mp4)

---

## outputs (topics)
- Camera image: `/camera/image_raw`
- LiDAR pointcloud: `/lidar/points`
- YOLO overlay: `/yolo/overlay`
- Fused overlay (distance): `/fusion/overlay`
- Fused 3D centroids: `/fusion/centroids` (MarkerArray), `/fusion/centroids_pose` (PoseArray)
- Tracked objects: `/tracks/markers`, `/tracks/poses`

---

## Requirements
- Ubuntu 22.04
- ROS2 Humble installed and working (`rviz2` runs)
- Python 3.10
- NVIDIA GPU optional (YOLO can run CPU, GPU recommended)

---

## Dataset: nuScenes mini
This repo does **not** include nuScenes data. You must download it from the official nuScenes website and accept the license.

---

## Installation

### 1) Create & activate Python venv
```bash
python3 -m venv ~/venvs/mot
source ~/venvs/mot/bin/activate
pip install --upgrade pip

pip install nuscenes-devkit pyquaternion opencv-python-headless
pip install ultralytics==8.*  # YOLOv8
pip install torch torchvision  # choose a compatible build for your GPU
```

---

## Run: end-to-end pipeline (5 terminals)

### Terminal 1 — nuScenes player (publishes camera + LiDAR)
```bash
source ~/venvs/mot/bin/activate
source /opt/ros/humble/setup.bash
source ~/ws_mot_nuscenes/install/setup.bash

export NUSCENES_ROOT="$HOME/datasets/nuscenes/v1.0-mini"
export PYTHONPATH="$HOME/ws_mot_nuscenes/src/nuscenes_player:$PYTHONPATH"

python -m nuscenes_player.nuscenes_player_node --ros-args \
  -p dataroot:=$NUSCENES_ROOT \
  -p version:=v1.0-mini \
  -p loop:=true \
  -p rate_hz:=2.0
```
### Terminal 2 - YOLO detector (PyTorch)
```bash
source ~/venvs/mot/bin/activate
source /opt/ros/humble/setup.bash
source ~/ws_mot_nuscenes/install/setup.bash

python -m yolo_detector.yolo_node --ros-args \
  -p image_topic:=/camera/image_raw \
  -p overlay_topic:=/yolo/overlay \
  -p detections_topic:=/yolo/detections2d \
  -p model:=yolov8n.pt \
  -p conf:=0.30 \
  -p imgsz:=416 \
  -p device:=0 \
  -p max_fps:=8.0
```
Terminal 3 - Fusion node (2D→3D association + distance)
```bash
source /opt/ros/humble/setup.bash
source ~/ws_mot_nuscenes/install/setup.bash

ros2 run yolo_lidar_fusion centroid_fusion --ros-args \
  -p target_frame:=ego_vehicle \
  -p min_points_in_box:=2 \
  -p box_padding_px:=15 \
  -p publish_overlay:=true
```
Terminal 4 - MOT tracker (Kalman + assignment)
```bash
source ~/venvs/mot/bin/activate
source /opt/ros/humble/setup.bash
source ~/ws_mot_nuscenes/install/setup.bash

python -m mot_tracker.tracker_node --ros-args \
  -p gating_dist_m:=6.0 \
  -p max_misses:=10 \
  -p min_hits:=2 \
  -p meas_var:=4.0 \
  -p process_var:=2.0
```
Terminal 5 - Distance evaluation vs NuScenes GT (venv python)
```bash
source ~/venvs/mot/bin/activate
source /opt/ros/humble/setup.bash
source ~/ws_mot_nuscenes/install/setup.bash

python -m mot_eval.distance_eval --ros-args \
  -p match_dist_m:=5.0 \
  -p max_range_m:=60.0 \
  -p front_only:=true
```
---

## Rviz2 display configurations
Fixed frame: ego_vehicle

Image: /fusion/overlay

PointCloud2: /lidar/points

MarkerArray: /tracks/markers

MarkerArray: /fusion/centroids

---

## Notes
If ros2 run ... cannot import nuscenes, run the node as python -m ... in the venv.

nuScenes-mini is short; looping is expected.

YOLO is COCO-pretrained; detection quality varies on nuScenes. This repo focuses on system integration + tracking pipeline.


