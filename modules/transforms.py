"""坐标变换工具模块"""
import numpy as np
from scipy.spatial.transform import Rotation as R


def pose_7d_to_mat(pose: np.ndarray) -> np.ndarray:
    """[x, y, z, qx, qy, qz, qw] -> 4x4 齐次变换矩阵"""
    T = np.eye(4)
    T[:3, 3] = pose[:3]
    T[:3, :3] = R.from_quat(pose[3:7]).as_matrix()
    return T


def mat_to_pose_7d(T: np.ndarray) -> np.ndarray:
    """4x4 齐次变换矩阵 -> [x, y, z, qx, qy, qz, qw]"""
    pos = T[:3, 3]
    quat = R.from_matrix(T[:3, :3]).as_quat()  # [qx, qy, qz, qw]
    return np.concatenate([pos, quat])


def transform_grasp_cam_to_base(
    T_cam_grasp: np.ndarray,
    T_base_ee: np.ndarray,
    T_ee_cam: np.ndarray,
) -> np.ndarray:
    """将相机系下的抓取位姿变换到基座系
    T_base_grasp = T_base_ee @ T_ee_cam @ T_cam_grasp
    """
    return T_base_ee @ T_ee_cam @ T_cam_grasp


def compute_pre_grasp(T_grasp: np.ndarray, retreat_m: float) -> np.ndarray:
    """沿抓取接近轴(z轴)回退 retreat_m 计算 pre-grasp 位姿"""
    T_pre = T_grasp.copy()
    approach = T_grasp[:3, 2]  # z轴为接近方向
    T_pre[:3, 3] -= approach * retreat_m
    return T_pre


def angle_from_vertical(approach_vec: np.ndarray) -> float:
    """计算接近向量与竖直向下(-Z)之间的夹角(度)"""
    down = np.array([0.0, 0.0, -1.0])
    cos_angle = np.clip(np.dot(approach_vec, down) / (np.linalg.norm(approach_vec) + 1e-8), -1, 1)
    return np.degrees(np.arccos(cos_angle))
