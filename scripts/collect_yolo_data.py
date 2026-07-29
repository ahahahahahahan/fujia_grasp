#!/usr/bin/env python3
"""采集 YOLO 训练数据：腕部相机俯拍零件图像

使用方法:
  1. 运行脚本后机械臂移动到观测位
  2. 在桌面上摆放/移动零件
  3. 按 's' 保存当前帧，按 'q' 退出
  4. 图像保存到 data/yolo_dataset/images/
"""
import sys
import os
import time
import cv2
import yaml
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from modules.robot_client import FrankaClient
from modules.camera import RealSenseCamera


def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    config_path = os.path.join(PROJECT_ROOT, "config", "grasp_config.yaml")
    cfg = load_config(config_path)
    rcfg = cfg["robot"]
    cam_cfg = cfg["camera"]["eye_in_hand"]

    # 输出目录
    save_dir = os.path.join(PROJECT_ROOT, "data", "yolo_dataset", "images")
    os.makedirs(save_dir, exist_ok=True)

    # 统计已有图片数量，编号接续
    existing = [f for f in os.listdir(save_dir) if f.endswith(".png")]
    start_idx = len(existing)
    print("已有 {} 张图片，从编号 {} 开始".format(start_idx, start_idx))

    # 初始化机器人
    robot = FrankaClient(rcfg["server_url"])
    print("[OK] Robot client")

    # 初始化相机
    cam = RealSenseCamera(
        serial_number=cam_cfg["serial_number"],
        resolution=tuple(cam_cfg["resolution"]),
        fps=cam_cfg["fps"],
        exposure=cam_cfg["exposure"],
    )
    print("[OK] Camera (SN: {})".format(cam_cfg["serial_number"]))

    # 移动到观测位
    observe_pose = np.array(rcfg["observe_pose"])
    print("移动到观测位...")
    robot.open_gripper()
    robot.interpolate_move(observe_pose, duration=2.0, hz=rcfg["move_hz"])
    time.sleep(1.0)
    print("到达观测位，开始采集")
    print("=" * 50)
    print("操作说明:")
    print("  's' - 保存当前帧")
    print("  'q' - 退出")
    print("=" * 50)

    idx = start_idx
    while True:
        # 采集一帧
        rgb, depth, _ = cam.capture()
        # 显示 (BGR for OpenCV)
        display = rgb[..., ::-1].copy()
        cv2.putText(display, "Saved: {} | Press 's' to save, 'q' to quit".format(idx - start_idx),
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Capture", display)

        key = cv2.waitKey(30) & 0xFF
        if key == ord('s'):
            fname = "img_{:04d}.png".format(idx)
            fpath = os.path.join(save_dir, fname)
            cv2.imwrite(fpath, rgb[..., ::-1])
            print("  [SAVED] {} ({})".format(fname, idx - start_idx + 1))
            idx += 1
        elif key == ord('q'):
            break

    cv2.destroyAllWindows()
    cam.close()
    print("\n采集完成，共保存 {} 张新图片 (总计 {})".format(idx - start_idx, idx))
    print("图片目录: {}".format(save_dir))
    print("\n下一步: 使用 LabelImg 标注 → 然后运行 train_yolo.py 训练")


if __name__ == "__main__":
    main()
