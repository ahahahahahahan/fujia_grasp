#!/usr/bin/env python3
"""机器人连通性测试"""
import sys
import os
import numpy as np
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from modules.robot_client import FrankaClient


def main():
    cfg_path = os.path.join(PROJECT_ROOT, "config", "grasp_config.yaml")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    robot = FrankaClient(
        server_url=cfg["robot"]["server_url"],
        safety_box=cfg["robot"]["safety_box"],
    )

    print("=" * 40)
    print("Franka 机器人连通性测试")
    print("=" * 40)

    # 1. 读取当前位姿
    print("\n[1] 读取当前位姿...")
    try:
        pos = robot.get_pos()
        print(f"  位置 (xyz): [{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}]")
        print(f"  姿态 (quat): [{pos[3]:.4f}, {pos[4]:.4f}, {pos[5]:.4f}, {pos[6]:.4f}]")
    except Exception as e:
        print(f"  [FAIL] 无法连接: {e}")
        print(f"  请确认 franka_server 是否在 {cfg['robot']['server_url']} 运行")
        return

    # 2. 读取完整状态
    print("\n[2] 读取完整状态...")
    state = robot.get_state()
    print(f"  关节角 q: {np.round(state['q'], 3).tolist()}")
    print(f"  末端力: {np.round(state['force'], 3).tolist()}")
    print(f"  夹爪位置: {state['gripper_pos']:.4f}")

    # 3. 清除错误
    print("\n[3] 清除错误...")
    robot.clear_error()
    print("  OK")

    # 4. 可选：小幅运动测试
    print("\n[4] 小幅运动测试（向上移动 1cm 再回来）")
    ans = input("  是否执行? (y/n): ").strip().lower()
    if ans == "y":
        current = robot.get_pos()
        target = current.copy()
        target[2] += 0.01  # 向上 1cm
        print("  移动中...")
        robot.interpolate_move(target, duration=1.0)
        print(f"  当前位置: {robot.get_pos()[:3].round(4).tolist()}")
        robot.interpolate_move(current, duration=1.0)
        print(f"  回到原位: {robot.get_pos()[:3].round(4).tolist()}")
        print("  OK")

    # 5. 夹爪测试
    print("\n[5] 夹爪测试（开-合-开）")
    ans = input("  是否执行? (y/n): ").strip().lower()
    if ans == "y":
        print("  张开...")
        robot.open_gripper()
        print(f"  夹爪: {robot.get_gripper_pos():.4f}")
        print("  闭合...")
        robot.close_gripper(force=20.0)
        print(f"  夹爪: {robot.get_gripper_pos():.4f}")
        print("  张开...")
        robot.open_gripper()
        print(f"  夹爪: {robot.get_gripper_pos():.4f}")
        print("  OK")

    print("\n[DONE] 所有测试完成")


if __name__ == "__main__":
    main()
