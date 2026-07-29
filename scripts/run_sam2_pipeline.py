#!/usr/bin/env python3
"""基于 SAM2 框分割 + 2D PCA 的无模型开环抓取流水线

流程：
  1. 移动到观测位
  2. 采集 RGB-D（腕部相机）
  3. SAM2 box prompt 分割
  4. 2D PCA 分析 mask → 长轴/短轴方向 + 尺寸
  5. mask 中心深度 → 抓取高度
  6. 结合内参算出相机系下抓取位姿 → 变换到基座系
  7-10. 执行抓取
"""
import sys
import os
import argparse
import numpy as np
import yaml
import time
import cv2
from scipy.spatial.transform import Rotation

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from modules.robot_client import FrankaClient
from modules.camera import RealSenseCamera
from modules.perception import SAM2Segmentor, erode_mask
from modules.transforms import (
    pose_7d_to_mat, mat_to_pose_7d,
    transform_grasp_cam_to_base,
    compute_pre_grasp, angle_from_vertical,
)

try:
    from ultralytics import YOLO as YOLOModel
except ImportError:
    YOLOModel = None


def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def save_debug(debug_dir, rgb, depth, mask=None, info=None):
    """保存调试数据"""
    os.makedirs(debug_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    cv2.imwrite("{}/{}_rgb.png".format(debug_dir, ts), rgb[..., ::-1])
    np.save("{}/{}_depth.npy".format(debug_dir, ts), depth)
    if mask is not None:
        cv2.imwrite("{}/{}_mask.png".format(debug_dir, ts), (mask * 255).astype(np.uint8))
        # mask 叠加到 RGB
        vis = rgb.copy()
        vis[mask] = (vis[mask] * 0.5 + np.array([0, 255, 0]) * 0.5).astype(np.uint8)

        # 画 PCA 信息
        if info is not None:
            cx, cy = int(info["center_px"][0]), int(info["center_px"][1])
            cv2.circle(vis, (cx, cy), 5, (0, 0, 255), -1)

            # 画长轴和短轴
            for axis, length, color in [
                (info["long_axis_px"], info["long_extent_px"] / 2, (255, 0, 0)),
                (info["short_axis_px"], info["short_extent_px"] / 2, (0, 255, 255)),
            ]:
                dx, dy = int(axis[0] * length), int(axis[1] * length)
                cv2.line(vis, (cx - dx, cy - dy), (cx + dx, cy + dy), color, 2)

            # 标注尺寸
            cv2.putText(vis, "short={:.0f}px={:.1f}mm".format(
                info["short_extent_px"], info["short_extent_mm"]),
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.putText(vis, "long={:.0f}px={:.1f}mm".format(
                info["long_extent_px"], info["long_extent_mm"]),
                (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
            cv2.putText(vis, "depth={:.3f}m".format(info["center_depth"]),
                (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        cv2.imwrite("{}/{}_overlay.png".format(debug_dir, ts), vis[..., ::-1])
    print("[DEBUG] saved to {}/{}_*".format(debug_dir, ts))


def compute_grasp_2d(mask, depth, K, gripper_max_width=0.08):
    """通过 2D PCA 分析 mask，结合深度确定抓取位姿

    Args:
        mask: (H, W) bool
        depth: (H, W) float32 米
        K: (3,3) 内参
        gripper_max_width: 最大夹爪开口 (m)

    Returns:
        T_cam_grasp: 4x4 抓取位姿（相机坐标系）
        grasp_width: 建议夹爪开口 (m)
        info: dict 调试信息
    """
    ys, xs = np.where(mask)
    if len(xs) < 100:
        return None, 0, {"error": "mask too small"}

    # 2D PCA（像素坐标）
    cx_px = xs.mean()
    cy_px = ys.mean()
    centered = np.stack([xs - cx_px, ys - cy_px], axis=1)  # (N, 2)
    cov = centered.T @ centered / len(xs)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    # eigh 返回升序: eigenvalues[0] < eigenvalues[1]
    short_axis_px = eigenvectors[:, 0]  # 短轴方向（像素空间）
    long_axis_px = eigenvectors[:, 1]   # 长轴方向

    # 像素空间的投影范围
    proj_short = centered @ short_axis_px
    proj_long = centered @ long_axis_px
    short_extent_px = proj_short.max() - proj_short.min()
    long_extent_px = proj_long.max() - proj_long.min()

    # 中心深度：取 mask 中心区域的中位数深度
    H, W = depth.shape
    cx_int, cy_int = int(cx_px), int(cy_px)
    patch_half = 15
    y1 = max(0, cy_int - patch_half)
    y2 = min(H, cy_int + patch_half)
    x1 = max(0, cx_int - patch_half)
    x2 = min(W, cx_int + patch_half)
    depth_patch = depth[y1:y2, x1:x2]
    valid_depths = depth_patch[(depth_patch > 0.01) & (depth_patch < 1.0)]

    if len(valid_depths) == 0:
        # 中心无有效深度，取整个 mask 的中位数
        mask_depths = depth[mask]
        valid_depths = mask_depths[(mask_depths > 0.01) & (mask_depths < 1.0)]
        if len(valid_depths) == 0:
            return None, 0, {"error": "no valid depth in mask"}

    center_depth = np.median(valid_depths)

    # 用深度和内参将像素尺寸换算为实际尺寸 (mm)
    fx, fy = K[0, 0], K[1, 1]
    # 像素 → 米: pixel_size_m ≈ depth / f
    pixel_size_m = center_depth / ((fx + fy) / 2.0)
    short_extent_m = short_extent_px * pixel_size_m
    long_extent_m = long_extent_px * pixel_size_m

    info = {
        "center_px": np.array([cx_px, cy_px]),
        "center_depth": center_depth,
        "short_axis_px": short_axis_px,
        "long_axis_px": long_axis_px,
        "short_extent_px": short_extent_px,
        "long_extent_px": long_extent_px,
        "short_extent_mm": short_extent_m * 1000,
        "long_extent_mm": long_extent_m * 1000,
    }

    print("  2D PCA: 中心=({:.0f},{:.0f}), 深度={:.3f}m".format(cx_px, cy_px, center_depth))
    print("  短轴: {:.0f}px = {:.1f}mm, 长轴: {:.0f}px = {:.1f}mm".format(
        short_extent_px, short_extent_m * 1000, long_extent_px, long_extent_m * 1000))

    # 确定夹持方向：沿短轴夹持
    grasp_width = short_extent_m
    if grasp_width > gripper_max_width:
        print("  [WARN] 短轴宽度 {:.1f}mm > 夹爪上限 {:.1f}mm".format(
            grasp_width * 1000, gripper_max_width * 1000))
        return None, 0, info

    print("  沿短轴夹持, 宽度 {:.1f}mm".format(grasp_width * 1000))

    # 构建相机坐标系下的抓取位姿
    # 中心点反投影到 3D
    cx_cam = (cx_px - K[0, 2]) * center_depth / K[0, 0]
    cy_cam = (cy_px - K[1, 2]) * center_depth / K[1, 1]
    cz_cam = center_depth
    grasp_center = np.array([cx_cam, cy_cam, cz_cam])

    # approach = 相机 z 轴 [0, 0, 1]（从上方接近）
    approach = np.array([0.0, 0.0, 1.0])

    # 夹爪开合方向：短轴在像素空间的方向 → 转换到相机 xy 平面
    # 像素 (dx_px, dy_px) → 相机 (dx_px/fx * z, dy_px/fy * z)
    grip_dir_cam = np.array([
        short_axis_px[0] / fx * center_depth,
        short_axis_px[1] / fy * center_depth,
        0.0,
    ])
    grip_dir_cam /= np.linalg.norm(grip_dir_cam)

    # 构建抓取坐标系: z=approach, y=grip_dir, x=y×z
    z_axis = approach
    y_axis = grip_dir_cam
    x_axis = np.cross(y_axis, z_axis)
    x_norm = np.linalg.norm(x_axis)
    if x_norm < 1e-6:
        return None, 0, info
    x_axis /= x_norm
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)

    T = np.eye(4)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = grasp_center

    grasp_width_with_margin = grasp_width + 0.005
    return T, grasp_width_with_margin, info


def run_single_grasp(cfg, robot, camera, segmentor, T_ee_cam, yolo_model=None, dry_run=False):
    """执行一次开环抓取"""
    rcfg = cfg["robot"]
    grcfg = cfg["gripper"]
    pcfg = cfg["perception"]
    debug_dir = os.path.join(PROJECT_ROOT, "data", "debug")

    # 1. 移动到观测位
    print("[1/10] 移动到观测位...")
    observe_pose = np.array(rcfg["observe_pose"])
    robot.clear_error()
    robot.interpolate_move(observe_pose, duration=2.0, hz=rcfg["move_hz"])
    time.sleep(1.0)

    # 2. 拍照
    print("[2/10] 采集 RGB-D...")
    rgb, depth, K = camera.capture()
    valid_depth = depth[depth > 0]
    if len(valid_depth) > 0:
        print("  RGB: {}, Depth: [{:.3f}, {:.3f}]m".format(
            rgb.shape, valid_depth.min(), valid_depth.max()))

    # 3. 检测 + SAM2 分割
    print("[3/10] 检测 + SAM2 分割...")
    prompt_cfg = pcfg.get("sam2", {})
    yolo_cfg = pcfg.get("yolo", {})

    mask = None
    box = None

    # 优先用 YOLO 自动检测
    if yolo_model is not None:
        results = yolo_model.predict(rgb[..., ::-1], conf=yolo_cfg.get("conf_threshold", 0.5),
                                      imgsz=640, verbose=False)
        if len(results) > 0 and len(results[0].boxes) > 0:
            best_idx = results[0].boxes.conf.argmax().item()
            xyxy = results[0].boxes.xyxy[best_idx].cpu().numpy().astype(int)
            conf = results[0].boxes.conf[best_idx].item()
            box = xyxy.tolist()
            print("  YOLO 检测: box={}, conf={:.3f}".format(box, conf))
        else:
            print("  [WARN] YOLO 未检测到零件，回退到配置框")

    # 回退到配置中的手动框/点
    if box is None:
        prompt_type = prompt_cfg.get("prompt_type", "box")
        if prompt_type == "box":
            box = prompt_cfg.get("prompt_box")
            if box:
                print("  手动框提示: {}".format(box))
        elif prompt_type == "point":
            px, py = prompt_cfg["prompt_point"]
            print("  点提示: ({}, {})".format(px, py))
            mask = segmentor.segment_with_point(rgb, (px, py))

    # 用 box 做 SAM2 分割
    if box is not None and mask is None:
        mask = segmentor.segment_with_box(rgb, box)

    if mask is None or mask.sum() < 100:
        print("[ABORT] 分割失败 ({} px)".format(0 if mask is None else mask.sum()))
        save_debug(debug_dir, rgb, depth, mask)
        return False

    # 腐蚀去边缘
    erode_px = pcfg.get("mask_erode_pixels", 3)
    if erode_px > 0:
        mask = erode_mask(mask, erode_px)

    print("  分割掩码: {} 像素".format(mask.sum()))

    # 4. 2D PCA 计算抓取位姿
    print("[4/10] 2D PCA 分析...")
    max_width = grcfg.get("open_width", 0.08)
    T_cam_grasp, grasp_width, info = compute_grasp_2d(mask, depth, K,
                                                       gripper_max_width=max_width)

    save_debug(debug_dir, rgb, depth, mask, info)

    if T_cam_grasp is None:
        print("[ABORT] 无法计算抓取位姿")
        return False

    # 5. 变换到基座坐标系（只算位置，姿态保持观测位不变）
    print("[5/10] 变换到基座系...")
    T_base_ee = pose_7d_to_mat(robot.get_pos())
    T_base_grasp = transform_grasp_cam_to_base(T_cam_grasp, T_base_ee, T_ee_cam)

    pos = T_base_grasp[:3, 3]
    # 高度补偿：标定误差导致 z 偏高
    z_offset = rcfg.get("grasp_z_offset", -0.055)
    pos[2] += z_offset

    print("  抓取位置(base): [{:.4f}, {:.4f}, {:.4f}] (z_offset={})".format(*pos, z_offset))
    print("  夹持宽度: {:.1f}mm".format(grasp_width * 1000))

    # 安全检查
    sb = rcfg["safety_box"]
    sb_low = np.array(sb["xyz_low"])
    sb_high = np.array(sb["xyz_high"])

    reasons = []
    if grasp_width > max_width:
        reasons.append("width={:.4f} > {:.4f}".format(grasp_width, max_width))
    if np.any(pos < sb_low) or np.any(pos > sb_high):
        reasons.append("out_of_safety_box pos=[{:.3f},{:.3f},{:.3f}]".format(*pos))

    if reasons:
        print("[ABORT] 抓取被过滤: {}".format(", ".join(reasons)))
        if dry_run:
            print("[DRY RUN] 感知完成，抓取过滤失败")
            return True
        return False

    # 构建抓取 pose_7d：xyz 用计算值，姿态在观测位基础上绕 z 轴旋转最小角度对齐短轴
    grasp_pose = observe_pose.copy()
    grasp_pose[:3] = pos

    # 直接在基座系中构建抓取旋转矩阵
    # 思路: 保持接近方向(z轴)不变，将夹爪开合方向(EE y轴)对齐零件短轴
    R_observe_mat = Rotation.from_quat(observe_pose[3:]).as_matrix()
    z_grasp = R_observe_mat[:, 2]  # 接近方向，保持不变

    # 短轴像素方向 → 基座系方向
    short_px = info["short_axis_px"]
    short_cam_3d = np.array([short_px[0], short_px[1], 0.0])
    short_cam_3d /= np.linalg.norm(short_cam_3d)
    R_base_cam = T_base_ee[:3, :3] @ T_ee_cam[:3, :3]
    short_base = R_base_cam @ short_cam_3d

    # 投影到垂直于接近方向的平面
    short_base -= z_grasp * np.dot(short_base, z_grasp)
    short_base /= (np.linalg.norm(short_base) + 1e-8)

    # 构建抓取旋转: z=approach, x=short_axis(夹爪开合方向), y=z×x
    # 尝试 +short_base 和 -short_base，取旋转角更小的
    q_observe = observe_pose[3:]
    best_q = None
    best_angle = np.inf
    for sign in [1.0, -1.0]:
        x_grasp = short_base * sign
        y_grasp = np.cross(z_grasp, x_grasp)
        y_norm = np.linalg.norm(y_grasp)
        if y_norm < 1e-6:
            continue
        y_grasp /= y_norm
        # 重新正交化 x
        x_grasp = np.cross(y_grasp, z_grasp)
        x_grasp /= np.linalg.norm(x_grasp)
        R_grasp = np.column_stack([x_grasp, y_grasp, z_grasp])
        q_g = Rotation.from_matrix(R_grasp).as_quat()
        # 四元数最短路径
        if np.dot(q_observe, q_g) < 0:
            q_g = -q_g
        angle = (Rotation.from_quat(q_observe).inv() * Rotation.from_quat(q_g)).magnitude()
        if angle < best_angle:
            best_angle = angle
            best_q = q_g

    q_grasp = best_q
    delta_angle = best_angle
    print("  抓取旋转: {:.1f}° (x轴=开合方向对齐短轴)".format(np.degrees(delta_angle)))

    grasp_pose[3:] = q_grasp

    # pre-grasp：从上方直线下降，先到高处再下来
    pre_grasp_pose = grasp_pose.copy()
    pre_grasp_pose[2] += rcfg["pre_grasp_retreat_m"]

    print("  OK! 抓取位置: [{:.4f}, {:.4f}, {:.4f}]".format(*grasp_pose[:3]))

    if dry_run:
        print("[DRY RUN] 跳过执行")
        return True

    # 6. 张开夹爪
    print("[6/10] 张开夹爪...")
    robot.open_gripper()

    # 7. 分步移动：先到 pre-grasp 上方（不旋转）→ 旋转手腕 → 下降抓取
    # 7a. 移动到 pre-grasp 位置，保持观测位姿态（不旋转）
    pre_grasp_no_rot = observe_pose.copy()
    pre_grasp_no_rot[:3] = pre_grasp_pose[:3]
    print("[7a/10] 移动到 pre-grasp (不旋转)...")
    robot.interpolate_move(pre_grasp_no_rot, duration=2.0, hz=rcfg["move_hz"])
    time.sleep(0.3)

    # 7b. 在 pre-grasp 位置旋转手腕到抓取姿态
    # 根据旋转角度动态调整时间，避免大角度旋转太快导致抖动
    rot_duration = max(2.0, np.degrees(delta_angle) / 30.0)  # 至少2s，每30°约1s
    print("[7b/10] 旋转手腕对齐零件 ({:.1f}°, {:.1f}s)...".format(np.degrees(delta_angle), rot_duration))
    robot.interpolate_move(pre_grasp_pose, duration=rot_duration, hz=rcfg["move_hz"])
    time.sleep(0.5)

    # 7c. 慢速下降到抓取位置
    print("[7c/10] 慢速接近...")
    robot.cartesian_approach(grasp_pose, speed_m_per_s=rcfg["approach_speed_m_per_s"])
    time.sleep(0.2)

    # 8. 闭合夹爪
    print("[8/10] 闭合夹爪...")
    robot.close_gripper()
    time.sleep(1.0)

    # 9-10. 抬升 -> 放置
    print("[9/10] 抬升...")
    lift_pose = grasp_pose.copy()
    lift_pose[2] += rcfg["lift_height_m"]
    robot.cartesian_approach(lift_pose, speed_m_per_s=0.05)
    time.sleep(0.3)

    # 抬升后先恢复观测位姿态（只转手腕，不移动）
    lift_no_rot = lift_pose.copy()
    lift_no_rot[3:] = observe_pose[3:]
    robot.interpolate_move(lift_no_rot, duration=1.0, hz=rcfg["move_hz"])
    time.sleep(0.2)

    print("[10/10] 放置...")
    place_pose = np.array(rcfg["place_pose"])
    robot.interpolate_move(place_pose, duration=2.0, hz=rcfg["move_hz"])
    time.sleep(0.3)

    robot.open_gripper()
    time.sleep(0.3)

    robot.interpolate_move(observe_pose, duration=2.0, hz=rcfg["move_hz"])
    print("[SUCCESS] 抓取完成!")
    return True


def main():
    parser = argparse.ArgumentParser(description="SAM2 + 2D PCA 开环抓取")
    parser.add_argument("--config", default=os.path.join(PROJECT_ROOT, "config", "grasp_config.yaml"))
    parser.add_argument("--dry-run", action="store_true", help="只运行感知，不执行抓取")
    parser.add_argument("--loops", type=int, default=1)
    args = parser.parse_args()

    cfg = load_config(args.config)

    print("=" * 50)
    print("SAM2 + 2D PCA 开环抓取")
    print("=" * 50)

    robot = FrankaClient(
        server_url=cfg["robot"]["server_url"],
        safety_box=cfg["robot"]["safety_box"],
    )
    print("[OK] Robot client")

    cam_cfg = cfg["camera"]["eye_in_hand"]
    camera = RealSenseCamera(
        serial_number=cam_cfg["serial_number"],
        resolution=tuple(cam_cfg["resolution"]),
        fps=cam_cfg["fps"],
        exposure=cam_cfg.get("exposure"),
    )
    print("[OK] Camera (SN: {})".format(cam_cfg["serial_number"]))

    sam2_cfg = cfg["perception"]["sam2"]
    segmentor = SAM2Segmentor(
        checkpoint_path=sam2_cfg["checkpoint"],
        model_cfg=sam2_cfg["model_cfg"],
    )
    print("[OK] SAM2 Segmentor")

    T_ee_cam_path = os.path.join(PROJECT_ROOT, cfg["calibration"]["T_ee_cam_path"])
    if os.path.exists(T_ee_cam_path):
        T_ee_cam = np.load(T_ee_cam_path)
        print("[OK] T_ee_cam loaded")
    else:
        print("[WARN] T_ee_cam not found, using identity")
        T_ee_cam = np.eye(4)

    # 加载 YOLO 模型（如有权重）
    yolo_model = None
    yolo_cfg = cfg.get("perception", {}).get("yolo", {})
    yolo_path = os.path.join(PROJECT_ROOT, yolo_cfg.get("weights_path", "data/yolo_best.pt"))
    if os.path.exists(yolo_path) and YOLOModel is not None:
        yolo_model = YOLOModel(yolo_path)
        print("[OK] YOLO 检测模型: {}".format(yolo_path))
    else:
        print("[INFO] 无 YOLO 权重，使用配置框提示")

    print("=" * 50)
    success_count = 0
    for i in range(args.loops):
        print("\n===== 第 {}/{} 次抓取 =====".format(i + 1, args.loops))
        result = run_single_grasp(cfg, robot, camera, segmentor, T_ee_cam,
                                  yolo_model=yolo_model, dry_run=args.dry_run)
        if result:
            success_count += 1
        time.sleep(1.0)

    print("\n===== 完成: {}/{} 次成功 =====".format(success_count, args.loops))
    camera.close()


if __name__ == "__main__":
    main()
