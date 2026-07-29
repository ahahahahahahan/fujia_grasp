#!/usr/bin/env python3
"""Eye-in-hand 手眼标定 (D405 腕部相机)

标定板放桌上不动，移动机器人到多个位置拍照，
用 OpenCV calibrateHandEye 求解 T_ee_cam。

用法:
  1. 把标定板放桌上
  2. python scripts/calibrate_eye_in_hand.py
  3. 脚本会自动移动机器人到多个位置拍照标定
"""
import sys
import os
import numpy as np
import yaml
import time
import cv2

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from modules.robot_client import FrankaClient
from modules.camera import RealSenseCamera
from modules.transforms import pose_7d_to_mat

# 棋盘格参数
BOARD_COLS = 11   # 内角点列数
BOARD_ROWS = 8    # 内角点行数
SQUARE_SIZE = 0.025  # 每格 25mm


def detect_checkerboard(rgb, K, dist_coeffs=None):
    """检测棋盘格，返回 rvec, tvec (相机到标定板的位姿)"""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ret, corners = cv2.findChessboardCorners(gray, (BOARD_COLS, BOARD_ROWS), None)
    if not ret:
        return None, None

    # 亚像素精化
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)

    # 3D 角点坐标 (标定板坐标系)
    objp = np.zeros((BOARD_ROWS * BOARD_COLS, 3), np.float32)
    objp[:, :2] = np.mgrid[0:BOARD_COLS, 0:BOARD_ROWS].T.reshape(-1, 2)
    objp *= SQUARE_SIZE

    if dist_coeffs is None:
        dist_coeffs = np.zeros(5)

    ret, rvec, tvec = cv2.solvePnP(objp, corners, K, dist_coeffs)
    if not ret:
        return None, None

    return rvec, tvec


def main():
    with open(os.path.join(PROJECT_ROOT, "config/grasp_config.yaml")) as f:
        cfg = yaml.safe_load(f)

    robot = FrankaClient(
        server_url=cfg["robot"]["server_url"],
        safety_box=cfg["robot"]["safety_box"],
    )

    cam_cfg = cfg["camera"]["eye_in_hand"]
    camera = RealSenseCamera(
        serial_number=cam_cfg["serial_number"],
        resolution=tuple(cam_cfg["resolution"]),
        fps=cam_cfg["fps"],
        exposure=cam_cfg.get("exposure"),
    )

    print("=" * 50)
    print("Eye-in-Hand 手眼标定 (D405)")
    print("棋盘格: {}x{}, 格子大小: {}mm".format(BOARD_COLS, BOARD_ROWS, SQUARE_SIZE * 1000))
    print("=" * 50)

    observe_pose = np.array(cfg["robot"]["observe_pose"])
    sb = cfg["robot"]["safety_box"]
    sb_low = np.array(sb["xyz_low"])
    sb_high = np.array(sb["xyz_high"])

    # 从观测位出发，做平移+旋转偏移
    # 手眼标定需要不同角度的旋转才能解出来
    from scipy.spatial.transform import Rotation

    base_quat = observe_pose[3:7]  # [qx, qy, qz, qw]
    base_R = Rotation.from_quat(base_quat)  # scipy 也是 [qx, qy, qz, qw]

    # 生成偏移：平移 + 绕各轴小角度旋转
    poses_to_try = []

    # 纯平移
    for dx, dy, dz in [
        (0, 0, 0), (0.03, 0, 0), (-0.03, 0, 0),
        (0, 0.03, 0), (0, -0.03, 0), (0, 0, 0.02),
    ]:
        p = observe_pose.copy()
        p[0] += dx; p[1] += dy; p[2] += dz
        poses_to_try.append(p)

    # 平移 + 旋转
    for dx, dy, dz, rx, ry, rz in [
        (0.02, 0, 0, 10, 0, 0),
        (-0.02, 0, 0, -10, 0, 0),
        (0, 0.02, 0, 0, 10, 0),
        (0, -0.02, 0, 0, -10, 0),
        (0.02, 0.02, 0, 5, 5, 0),
        (-0.02, 0.02, 0, -5, 5, 0),
        (0, 0, 0, 0, 0, 10),
        (0, 0, 0, 0, 0, -10),
        (0.02, -0.02, 0, 8, -5, 0),
        (-0.02, -0.02, 0.01, -5, -5, 5),
    ]:
        p = observe_pose.copy()
        p[0] += dx; p[1] += dy; p[2] += dz
        # 叠加旋转
        delta_R = Rotation.from_euler('xyz', [rx, ry, rz], degrees=True)
        new_R = base_R * delta_R
        quat = new_R.as_quat()  # [qx, qy, qz, qw]
        p[3:7] = quat
        poses_to_try.append(p)

    robot.clear_error()

    # 先回观测位
    print("\n移动到观测位...")
    robot.interpolate_move(observe_pose, duration=2.0, hz=cfg["robot"]["move_hz"])
    time.sleep(1.0)

    R_gripper2base_list = []
    t_gripper2base_list = []
    R_target2cam_list = []
    t_target2cam_list = []
    offsets = poses_to_try  # for the loop below

    debug_dir = os.path.join(PROJECT_ROOT, "data/debug/calibration")
    os.makedirs(debug_dir, exist_ok=True)

    for i, pose in enumerate(offsets):
        # 安全检查
        if not (np.all(pose[:3] >= sb_low) and np.all(pose[:3] <= sb_high)):
            print("[{}/{}] 跳过: 超出安全范围".format(i + 1, len(offsets)))
            continue

        print("\n[{}/{}] 位置 [{:.3f}, {:.3f}, {:.3f}]...".format(
            i + 1, len(offsets), *pose[:3]))
        robot.interpolate_move(pose, duration=1.5, hz=cfg["robot"]["move_hz"])
        time.sleep(1.0)

        # 读末端位姿
        ee_pose = robot.get_pos()
        T_base_ee = pose_7d_to_mat(ee_pose)

        # 拍照
        rgb, depth, K = camera.capture()

        # 检测棋盘格
        rvec, tvec = detect_checkerboard(rgb, K)
        if rvec is None:
            print("  未检测到棋盘格，跳过")
            continue

        R_cam_target, _ = cv2.Rodrigues(rvec)

        # 保存
        R_gripper2base_list.append(T_base_ee[:3, :3])
        t_gripper2base_list.append(T_base_ee[:3, 3])
        R_target2cam_list.append(R_cam_target)
        t_target2cam_list.append(tvec.flatten())

        print("  OK! 角点检测成功, 已采集 {} 组数据".format(len(R_gripper2base_list)))

        # 保存调试图
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, (BOARD_COLS, BOARD_ROWS), None)
        vis = rgb.copy()
        cv2.drawChessboardCorners(vis, (BOARD_COLS, BOARD_ROWS), corners, ret)
        cv2.imwrite("{}/calib_{:02d}.png".format(debug_dir, i), vis[..., ::-1])

    # 回观测位
    print("\n回到观测位...")
    robot.interpolate_move(observe_pose, duration=2.0, hz=cfg["robot"]["move_hz"])
    camera.close()

    n = len(R_gripper2base_list)
    print("\n共采集 {} 组有效数据".format(n))

    if n < 3:
        print("[ERROR] 数据不足，至少需要 3 组")
        return

    # 手眼标定
    R_g2b = np.array(R_gripper2base_list)
    t_g2b = np.array(t_gripper2base_list).reshape(-1, 3, 1)
    R_t2c = np.array(R_target2cam_list)
    t_t2c = np.array(t_target2cam_list).reshape(-1, 3, 1)

    # 尝试多种方法，选最好的
    methods = {
        "TSAI": cv2.CALIB_HAND_EYE_TSAI,
        "PARK": cv2.CALIB_HAND_EYE_PARK,
        "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
        "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
        "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
    }

    results = {}
    for name, method in methods.items():
        try:
            R_cam2ee, t_cam2ee = cv2.calibrateHandEye(
                R_g2b, t_g2b, R_t2c, t_t2c, method=method)

            T_ee_cam = np.eye(4)
            # calibrateHandEye 返回的是 T_cam_in_gripper (cam2ee)
            # 即 p_ee = R * p_cam + t, 所以 T_ee_cam = [R|t]
            T_ee_cam[:3, :3] = R_cam2ee
            T_ee_cam[:3, 3] = t_cam2ee.flatten()

            # 验证旋转矩阵合理性
            det = np.linalg.det(R_cam2ee)
            t_norm = np.linalg.norm(t_cam2ee)

            print("\n{}: det(R)={:.4f}, |t|={:.4f}m".format(name, det, t_norm))
            print("  t = [{:.4f}, {:.4f}, {:.4f}]".format(*t_cam2ee.flatten()))

            if abs(det - 1.0) < 0.01 and t_norm < 0.3:
                results[name] = T_ee_cam
        except Exception as e:
            print("\n{}: 失败 - {}".format(name, e))

    if not results:
        print("[ERROR] 所有方法都失败了")
        return

    # 选 TSAI 或第一个成功的
    best_name = "TSAI" if "TSAI" in results else list(results.keys())[0]
    T_ee_cam = results[best_name]

    print("\n" + "=" * 50)
    print("选用 {} 方法".format(best_name))
    print("T_ee_cam:")
    print(T_ee_cam)
    print("\n平移: [{:.4f}, {:.4f}, {:.4f}] m".format(*T_ee_cam[:3, 3]))

    # 保存
    save_path = os.path.join(PROJECT_ROOT, "data/calibration/T_ee_cam.npy")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.save(save_path, T_ee_cam)
    print("已保存: {}".format(save_path))

    # 保存所有方法的结果
    for name, T in results.items():
        np.save(os.path.join(PROJECT_ROOT, "data/calibration/T_ee_cam_{}.npy".format(name.lower())), T)
    print("所有方法结果已保存")
    print("=" * 50)


if __name__ == "__main__":
    main()
