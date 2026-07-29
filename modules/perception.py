"""感知模块：SAM2 分割 + 深度分割 + 点云处理工具"""
import numpy as np
import open3d as o3d
import cv2
import torch


class SAM2Segmentor:
    """SAM2 图像分割器"""

    def __init__(self, checkpoint_path, model_cfg, device="cuda"):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.device = device
        sam2_model = build_sam2(model_cfg, checkpoint_path, device=device)
        self.predictor = SAM2ImagePredictor(sam2_model)

    def segment_with_point(self, rgb, point_xy, label=1):
        """用点提示分割"""
        self.predictor.set_image(rgb)
        point_coords = np.array([[point_xy[0], point_xy[1]]])
        point_labels = np.array([label])
        masks, scores, _ = self.predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=True,
        )
        best_idx = scores.argmax()
        return masks[best_idx].astype(bool)

    def segment_with_box(self, rgb, box_xyxy):
        """用框提示分割"""
        self.predictor.set_image(rgb)
        box = np.array(box_xyxy)
        masks, scores, _ = self.predictor.predict(
            box=box,
            multimask_output=True,
        )
        best_idx = scores.argmax()
        return masks[best_idx].astype(bool)

    def segment_largest_object(self, rgb, depth, depth_range=(0.01, 0.5),
                                grid_points=5):
        """自动找到并分割图像中最大的前景物体"""
        H, W = depth.shape
        valid = (depth > depth_range[0]) & (depth < depth_range[1])

        if valid.sum() < 100:
            return None

        ys, xs = np.where(valid)
        cy, cx = ys.mean(), xs.mean()

        self.predictor.set_image(rgb)
        point_coords = np.array([[int(cx), int(cy)]])
        point_labels = np.array([1])
        masks, scores, _ = self.predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=True,
        )
        best_idx = scores.argmax()
        return masks[best_idx].astype(bool)


def fit_table_plane(depth, K, depth_min=0.10, depth_max=0.60,
                    distance_threshold=0.005, ransac_n=3, num_iterations=2000):
    """用 RANSAC 拟合桌面平面

    相机可能不是完全朝下，桌面在深度图中不是等深度的。
    所以先反投影为3D点云，再做平面拟合。

    Args:
        depth: (H, W) float32 深度图 (米)
        K: (3,3) 相机内参
        depth_min/max: 有效深度范围
        distance_threshold: RANSAC 内点距离阈值 (米)

    Returns:
        plane_eq: (a, b, c, d), ax+by+cz+d=0, normal 朝向相机
        inlier_count: 内点数量
    """
    H, W = depth.shape
    # 全图反投影（下采样加速）
    step = 2
    vs, us = np.mgrid[0:H:step, 0:W:step]
    vs = vs.ravel()
    us = us.ravel()
    z = depth[vs, us]
    valid = (z > depth_min) & (z < depth_max)
    us, vs, z = us[valid], vs[valid], z[valid]

    if len(z) < 500:
        return None, 0

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    x = (us.astype(np.float64) - cx) * z / fx
    y = (vs.astype(np.float64) - cy) * z / fy
    points = np.stack([x, y, z], axis=1)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    plane_model, inliers = pcd.segment_plane(
        distance_threshold=distance_threshold,
        ransac_n=ransac_n,
        num_iterations=num_iterations)

    a, b, c, d = plane_model
    normal = np.array([a, b, c])
    # 确保法向量朝向相机（z分量 < 0 表示朝向相机）
    if normal[2] > 0:
        normal = -normal
        d = -d
        plane_model = [normal[0], normal[1], normal[2], d]

    return plane_model, len(inliers)


def compute_pixel_plane_distance(depth, K, plane_eq):
    """计算每个像素的 3D 点到平面的符号距离

    正值 = 点在平面的相机侧（比桌面更近）= 前景
    负值 = 点在平面的远侧 = 桌面下方

    Args:
        depth: (H, W) float32
        K: (3,3) 内参
        plane_eq: (a, b, c, d)

    Returns:
        dist_map: (H, W) float32, 正值=前景
    """
    H, W = depth.shape
    a, b, c, d = plane_eq

    vs, us = np.mgrid[0:H, 0:W]
    z = depth.astype(np.float64)

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    x = (us.astype(np.float64) - cx) * z / fx
    y = (vs.astype(np.float64) - cy) * z / fy

    # 符号距离: ax+by+cz+d, 法向量朝向相机(z<0)
    # 如果点比平面更近相机 → 值更负（因为 c<0, z更小 → cz更大）
    # 实际上：距离 = -(ax+by+cz+d) 表示"比平面近多少"
    signed_dist = -(a * x + b * y + c * z + d)

    # 无效深度区域设为 0
    signed_dist[depth <= 0] = 0

    return signed_dist.astype(np.float32)


def segment_by_depth(depth, K, table_plane=None,
                     gripper_max_depth=0.12,
                     above_table_min=0.005, above_table_max=0.15,
                     morph_kernel=7, min_area=500, debug_dir=None):
    """基于平面拟合的深度前景分割

    1. RANSAC 拟合桌面平面
    2. 计算每个像素到平面的距离
    3. 前景 = 在桌面上方 above_table_min ~ above_table_max 的区域
    4. 过滤掉夹爪（深度太近的区域）
    5. 形态学清洗 + 最大连通域

    Args:
        depth: (H, W) float32 深度图 (米)
        K: (3,3) 内参矩阵
        table_plane: (a,b,c,d) 预计算的桌面平面, None则自动拟合
        gripper_max_depth: 比这更近的是夹爪 (米)
        above_table_min: 物体至少比桌面高出这么多 (米)
        above_table_max: 物体最多比桌面高出这么多 (米)
        morph_kernel: 形态学核大小
        min_area: 最小连通域面积
        debug_dir: 调试输出目录

    Returns:
        mask: (H, W) bool
        table_plane: (a,b,c,d)
    """
    if table_plane is None:
        table_plane, inlier_count = fit_table_plane(depth, K)
        if table_plane is None:
            return None, None
        print("  桌面平面: [{:.4f}, {:.4f}, {:.4f}, {:.4f}], 内点={}".format(
            *table_plane, inlier_count))

    # 计算每个像素到桌面的距离
    dist_map = compute_pixel_plane_distance(depth, K, table_plane)

    # 前景条件：
    # 1. 在桌面上方 [above_table_min, above_table_max]
    # 2. 深度有效 (depth > 0)
    # 3. 不是夹爪 (depth > gripper_max_depth)
    fg = ((dist_map > above_table_min) &
          (dist_map < above_table_max) &
          (depth > gripper_max_depth) &
          (depth > 0))

    fg_raw_count = fg.sum()

    # 形态学操作
    kernel = np.ones((morph_kernel, morph_kernel), np.uint8)
    fg_uint8 = fg.astype(np.uint8)
    fg_uint8 = cv2.morphologyEx(fg_uint8, cv2.MORPH_CLOSE, kernel, iterations=2)
    fg_uint8 = cv2.morphologyEx(fg_uint8, cv2.MORPH_OPEN, kernel, iterations=1)

    # 连通域分析
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        fg_uint8, connectivity=8)

    if num_labels <= 1:
        return None, table_plane

    areas = stats[1:, cv2.CC_STAT_AREA]
    best_label = areas.argmax() + 1
    best_area = areas[best_label - 1]

    if best_area < min_area:
        return None, table_plane

    mask = (labels == best_label)

    print("  深度分割: 原始前景={} px, 最大连通域={} px".format(fg_raw_count, best_area))

    if debug_dir is not None:
        import os, time as _time
        os.makedirs(debug_dir, exist_ok=True)
        ts = _time.strftime("%Y%m%d_%H%M%S")

        # 距离图可视化
        d_vis = dist_map.copy()
        d_vis = np.clip(d_vis, -0.05, 0.15)
        d_norm = ((d_vis + 0.05) / 0.20 * 255).astype(np.uint8)
        d_color = cv2.applyColorMap(d_norm, cv2.COLORMAP_JET)
        d_color[depth <= 0] = 0
        cv2.imwrite("{}/{}_plane_dist.png".format(debug_dir, ts), d_color)

        # 前景 mask
        cv2.imwrite("{}/{}_depth_fg.png".format(debug_dir, ts),
                     (mask * 255).astype(np.uint8))

    return mask, table_plane


def segment_object_depth_sam2(rgb, depth, K, segmentor, table_plane=None,
                               gripper_max_depth=0.12,
                               above_table_min=0.005, above_table_max=0.15,
                               pad_pixels=20, debug_dir=None):
    """深度平面分割 + SAM2 精细化

    1. RANSAC 拟合桌面 → 找到桌面上方的前景区域
    2. 用前景区域的 bounding box 作为 SAM2 box prompt
    3. 取深度mask和SAM2 mask的并集（互补：深度看透明，SAM2看纹理）

    Args:
        rgb: (H, W, 3) uint8
        depth: (H, W) float32 (米)
        K: (3,3) 内参
        segmentor: SAM2Segmentor
        table_plane: 预计算桌面平面
        gripper_max_depth: 夹爪深度上限
        above_table_min/max: 物体高度范围
        pad_pixels: bbox 外扩像素
        debug_dir: 调试目录

    Returns:
        mask: (H, W) bool
        table_plane: (a,b,c,d)
    """
    depth_mask, table_plane = segment_by_depth(
        depth, K, table_plane=table_plane,
        gripper_max_depth=gripper_max_depth,
        above_table_min=above_table_min,
        above_table_max=above_table_max,
        debug_dir=debug_dir)

    if depth_mask is None:
        print("  深度分割失败，回退到纯 SAM2")
        return None, table_plane

    # 从深度 mask 获取 bounding box
    ys, xs = np.where(depth_mask)
    H, W = depth.shape
    x1 = max(0, xs.min() - pad_pixels)
    y1 = max(0, ys.min() - pad_pixels)
    x2 = min(W, xs.max() + pad_pixels)
    y2 = min(H, ys.max() + pad_pixels)

    print("  深度 bbox: [{}, {}, {}, {}]".format(x1, y1, x2, y2))

    # 用 bbox 提示 SAM2
    sam2_mask = segmentor.segment_with_box(rgb, [x1, y1, x2, y2])

    # 并集：深度看到透明部分，SAM2看到纹理部分
    combined = depth_mask | sam2_mask

    # 连通域分析，只保留与深度前景重叠的连通域
    combined_uint8 = combined.astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        combined_uint8, connectivity=8)

    if num_labels <= 1:
        return depth_mask, table_plane

    final_mask = np.zeros_like(combined)
    for lbl in range(1, num_labels):
        region = (labels == lbl)
        overlap = (region & depth_mask).sum()
        if overlap > 50:
            final_mask |= region

    if final_mask.sum() < 100:
        final_mask = depth_mask

    print("  SAM2 精细化: depth={} px, sam2={} px, final={} px".format(
        depth_mask.sum(), sam2_mask.sum(), final_mask.sum()))

    if debug_dir is not None:
        import os, time as _time
        os.makedirs(debug_dir, exist_ok=True)
        ts = _time.strftime("%Y%m%d_%H%M%S")

        vis = rgb.copy()
        # 深度 mask = 蓝色
        vis[depth_mask] = (vis[depth_mask] * 0.5 + np.array([255, 0, 0]) * 0.5).astype(np.uint8)
        # SAM2 only = 红色
        only_sam2 = sam2_mask & ~depth_mask
        vis[only_sam2] = (vis[only_sam2] * 0.5 + np.array([0, 0, 255]) * 0.5).astype(np.uint8)
        # 最终轮廓 = 绿色
        contours, _ = cv2.findContours(final_mask.astype(np.uint8),
                                        cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.imwrite("{}/{}_depth_sam2_combined.png".format(debug_dir, ts), vis[..., ::-1])

    return final_mask, table_plane


def erode_mask(mask, pixels=5):
    """腐蚀掩码，去除边缘噪点"""
    kernel = np.ones((pixels * 2 + 1, pixels * 2 + 1), np.uint8)
    eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=1)
    return eroded.astype(bool)


def backproject_depth_to_pointcloud(
    depth, mask, K, depth_min=0.1, depth_max=1.0, rgb=None,
):
    """将掩码区域的深度图反投影为相机系下的点云"""
    ys, xs = np.where(mask)
    z = depth[ys, xs]

    valid = (z > depth_min) & (z < depth_max)
    xs, ys, z = xs[valid], ys[valid], z[valid]

    if len(z) == 0:
        return o3d.geometry.PointCloud()

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    x = (xs - cx) * z / fx
    y = (ys - cy) * z / fy
    points = np.stack([x, y, z], axis=1)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    if rgb is not None:
        colors = rgb[ys, xs].astype(np.float64) / 255.0
        pcd.colors = o3d.utility.Vector3dVector(colors)

    return pcd


def clean_pointcloud(pcd, voxel_size=0.002, nb_neighbors=20, std_ratio=2.0):
    """点云清洗：统计离群点去除 + 体素下采样 + 法线估计"""
    if len(pcd.points) == 0:
        return pcd

    pcd, _ = pcd.remove_statistical_outlier(
        nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    pcd = pcd.voxel_down_sample(voxel_size=voxel_size)

    if len(pcd.points) > 0:
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=0.01, max_nn=30))
        pcd.orient_normals_towards_camera_location(
            camera_location=np.zeros(3))

    return pcd
