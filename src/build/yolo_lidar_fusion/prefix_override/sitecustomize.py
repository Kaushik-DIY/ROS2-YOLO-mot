import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/kaushik/ws_mot_nuscenes/src/install/yolo_lidar_fusion'
