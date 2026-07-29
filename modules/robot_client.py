"""Franka 机器人 HTTP 客户端，封装 franka_server Flask API"""
import time
import numpy as np
import requests
from scipy.spatial.transform import Rotation as R


class FrankaClient:
    """通过 HTTP 请求控制 Franka 机械臂（与 franka_server.py 通信）"""

    def __init__(self, server_url: str, safety_box: dict = None):
        self.url = server_url.rstrip("/") + "/"
        self.safety_box = safety_box  # {"xyz_low": [...], "xyz_high": [...]}

    # ---- 状态查询 ----

    def get_pos(self) -> np.ndarray:
        """获取当前末端位姿 [x, y, z, qx, qy, qz, qw]"""
        resp = requests.post(self.url + "getpos")
        return np.array(resp.json()["pose"])

    def get_state(self) -> dict:
        """获取完整状态 (pose, vel, force, torque, q, dq, gripper_pos)"""
        resp = requests.post(self.url + "getstate")
        return resp.json()

    def get_gripper_pos(self) -> float:
        """获取归一化夹爪位置"""
        resp = requests.post(self.url + "get_gripper")
        return resp.json()["gripper"]

    # ---- 运动控制 ----

    def send_pose(self, pose_7d: np.ndarray):
        """发送单条位姿指令"""
        arr = np.array(pose_7d).astype(np.float32)
        requests.post(self.url + "pose", json={"arr": arr.tolist()})

    def interpolate_move(self, goal_7d: np.ndarray, duration: float, hz: int = 10):
        """线性插值移动到目标位姿
        
        参考 hil-serl FrankaEnv.interpolate_move() 实现
        """
        current = self.get_pos()
        steps = max(int(duration * hz), 1)
        path = np.linspace(current, goal_7d, steps)
        for p in path:
            p_safe = self.clip_safety_box(p)
            self.send_pose(p_safe)
            time.sleep(1.0 / hz)

    def cartesian_approach(self, target_7d: np.ndarray, speed_m_per_s: float = 0.03, hz: int = 20):
        """沿当前位置到目标的直线慢速接近（用于 pre-grasp -> grasp）"""
        current = self.get_pos()
        distance = np.linalg.norm(target_7d[:3] - current[:3])
        if distance < 1e-4:
            return
        duration = distance / speed_m_per_s
        steps = max(int(duration * hz), 1)
        path = np.linspace(current, target_7d, steps)
        for p in path:
            p_safe = self.clip_safety_box(p)
            self.send_pose(p_safe)
            time.sleep(1.0 / hz)

    # ---- 夹爪控制 ----

    def open_gripper(self):
        """张开夹爪"""
        requests.post(self.url + "open_gripper")
        time.sleep(0.8)

    def close_gripper(self, force: float = 40.0):
        """闭合夹爪"""
        requests.post(self.url + "close_gripper_slow")
        time.sleep(0.8)

    # ---- 系统控制 ----

    def joint_reset(self):
        """关节复位"""
        requests.post(self.url + "jointreset")
        time.sleep(3.0)

    def clear_error(self):
        """清除错误"""
        requests.post(self.url + "clearerr")

    def start_impedance(self):
        """启动阻抗控制器"""
        requests.post(self.url + "startimp")
        time.sleep(3.0)

    def stop_impedance(self):
        """停止阻抗控制器"""
        requests.post(self.url + "stopimp")
        time.sleep(1.0)

    def update_param(self, params: dict):
        """更新顺应性参数"""
        requests.post(self.url + "update_param", json=params)

    # ---- 安全 ----

    def clip_safety_box(self, pose_7d: np.ndarray) -> np.ndarray:
        """将位姿裁剪到安全边界内"""
        pose = pose_7d.copy()
        if self.safety_box is not None:
            pose[:3] = np.clip(
                pose[:3],
                self.safety_box["xyz_low"],
                self.safety_box["xyz_high"],
            )
        return pose
