#!/usr/bin/env python3
"""相机采集测试"""
import sys
import os
import numpy as np
import cv2
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from modules.camera import RealSenseCamera


def get_camera_config(cfg):
    cam_cfg = cfg["camera"]
    mode = cam_cfg.get("mode", "eye_in_hand")
    return mode, cam_cfg[mode]


def main():
    cfg_path = os.path.join(PROJECT_ROOT, "config", "grasp_config.yaml")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    cam_mode, cam_cfg = get_camera_config(cfg)

    print("=" * 40)
    print("RealSense D435 相机测试 ({})".format(cam_mode))
    print("=" * 40)

    # 列出可用设备
    import pyrealsense2 as rs
    ctx = rs.context()
    devices = ctx.devices
    print(f"\n检测到 {len(devices)} 个 RealSense 设备:")
    for d in devices:
        sn = d.get_info(rs.camera_info.serial_number)
        name = d.get_info(rs.camera_info.name)
        print(f"  {name} (SN: {sn})")

    if len(devices) == 0:
        print("[FAIL] 未检测到 RealSense 设备")
        return

    # 使用配置中的序列号，或使用第一个设备
    serial = cam_cfg["serial_number"]
    if serial == "CHANGE_ME":
        serial = devices[0].get_info(rs.camera_info.serial_number)
        print(f"\n配置中未设置序列号，使用第一个设备: {serial}")

    print(f"\n初始化相机 (SN: {serial})...")
    camera = RealSenseCamera(
        serial_number=serial,
        resolution=tuple(cam_cfg["resolution"]),
        fps=cam_cfg["fps"],
        exposure=cam_cfg["exposure"],
    )

    print(f"内参矩阵 K:\n{camera.K}")

    # 采集几帧
    save_dir = os.path.join(PROJECT_ROOT, "data", "debug")
    os.makedirs(save_dir, exist_ok=True)

    print("\n采集 5 帧测试...")
    for i in range(5):
        rgb, depth, K = camera.capture()
        valid = depth[depth > 0]
        print(f"  帧 {i}: RGB {rgb.shape}, Depth range [{valid.min():.3f}, {valid.max():.3f}]m, "
              f"有效率 {(depth > 0).mean()*100:.1f}%")

    # 保存最后一帧
    cv2.imwrite(f"{save_dir}/test_rgb.png", rgb[..., ::-1])
    np.save(f"{save_dir}/test_depth.npy", depth)

    # 深度可视化
    depth_vis = (depth / depth.max() * 255).astype(np.uint8)
    depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
    cv2.imwrite(f"{save_dir}/test_depth_vis.png", depth_color)

    print(f"\n测试图像已保存到 {save_dir}/test_*")

    camera.close()
    print("[DONE] 相机测试完成")


if __name__ == "__main__":
    main()
