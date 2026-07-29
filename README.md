# Fujia Grasp - Franka 开环零件抓取系统

基于 **腕部 RealSense D405 + 手眼标定** 的开环抓取系统。通过 HTTP 与 Franka 控制服务器通信，抓取流水线本身无需 ROS。

感知路线：**SAM2 框分割 + 2D PCA**，通过 SAM2 box prompt 分割零件 → 2D PCA 估计抓取方向和宽度 → 深度图获取高度 → 计算抓取位姿执行。

## 技术方案

```
[在线] 观测位拍照 → SAM2 分割 → 2D PCA → T_cam_grasp → 手眼变换 → 开环执行
```

**坐标变换（Eye-in-Hand）：**

```
T_base_grasp = T_base_ee @ T_ee_cam @ T_cam_grasp
```

## 硬件

- Franka Emika Panda（FCI License）
- Robotiq 2F 夹爪
- Intel RealSense D405（Eye-in-Hand 腕部相机）
- 手眼标定：11×8 棋盘格，格子 25 mm

## 项目结构

```
fujia_grasp/
├── config/
│   └── grasp_config.yaml              # 全部参数
├── modules/
│   ├── robot_client.py                # Franka HTTP 客户端
│   ├── camera.py                      # RealSense 采集
│   ├── perception.py                  # SAM2 分割、点云处理
│   └── transforms.py                  # 坐标变换
├── scripts/
│   ├── run_sam2_pipeline.py           # ★ SAM2 抓取主流水线
│   ├── calibrate_eye_in_hand.py       # 腕部相机手眼标定
│   ├── collect_yolo_data.py           # YOLO 训练数据采集
│   ├── train_yolo.py                  # YOLO 训练脚本
│   ├── test_robot.py                  # 机器人连通测试
│   └── test_camera.py                 # 相机采集测试
├── data/
│   ├── calibration/
│   │   ├── T_ee_cam.npy               # 手眼标定结果（PARK 方法）
│   │   └── T_ee_cam_park.npy          # 备份
│   ├── yolo_dataset/                  # YOLO 训练数据
│   └── debug/                         # 运行时调试输出
├── stp/                               # CAD 源文件
├── docs/Franka开环零件抓取方案.md
└── requirements.txt
```

## 环境

### Franka 控制端

抓取前需启动 `franka_server`（依赖 ROS，在 `hilrl` 环境）：

```bash
conda activate hilrl
cd /home/liangjun/Desktop/zwy/hil-serl/serl_robot_infra
python robot_servers/franka_server.py     --robot_ip=172.16.0.3     --gripper_type=Robotiq --gripper_ip=192.168.1.114     --flask_port=5001 --ros_port=11311
```

### 抓取流水线环境

```bash
conda activate grounded_sam2
pip install -r requirements.txt
```

SAM2 路线还需 Grounded-SAM-2 环境及 checkpoint（路径见 `grasp_config.yaml` → `perception.sam2`）。

## 快速开始

### 1. 手眼标定（首次或拆装后必做）

1. 将 **11×8、25 mm 格子** 的棋盘格固定在桌面
2. 示教 `observe_pose`（末端悬在标定板/零件上方，相机朝下）
3. 运行标定：

```bash
python scripts/calibrate_eye_in_hand.py
```

结果保存到 `data/calibration/T_ee_cam.npy`。

### 2. 示教观测位 / 放置位

```bash
curl -X POST http://127.0.0.1:5001/getpos
```

将返回的 `[x, y, z, qx, qy, qz, qw]` 写入 `config/grasp_config.yaml` 的 `robot.observe_pose` 和 `robot.place_pose`。

### 3. 执行抓取

```bash
# 测试
python scripts/run_sam2_pipeline.py --dry-run

# 正式执行
python scripts/run_sam2_pipeline.py
```

## YOLO 零件检测训练

训练 YOLO 模型自动检测零件，替代手动标框。

### 第一步：采集数据

在远程机器上带显示器运行：

```bash
cd /home/liangjun/Desktop/zwy/fujia_grasp
conda activate grounded_sam2
python scripts/collect_yolo_data.py
```

- 机械臂移到观测位，实时显示相机画面
- 每次换零件位置/朝向后按 `s` 保存，目标 ~100 张
- 按 `q` 退出

### 第二步：标注

```bash
cd /home/liangjun/Desktop/zwy/fujia_grasp
conda activate grounded_sam2
labelImg data/yolo_dataset/images/ data/yolo_dataset/classes.txt data/yolo_dataset/labels/
```

- 标注格式选 **YOLO**，类别名 `part`
- 标签自动保存到 `data/yolo_dataset/labels/`

### 第三步：训练

```bash
python scripts/train_yolo.py --epochs 100
```

- 自动拆分 train/val (85%/15%)
- 最佳权重保存到 `data/yolo_best.pt`

## 流水线说明

```
1. 移动到观测位
2. 腕部相机采集 RGB-D
3. SAM2 box prompt 分割零件
4. 2D PCA → 长/短轴、抓取宽度、中心深度
5. 构建 T_cam_grasp → 手眼变换到基座系
6. 绕 z 轴最小角度旋转对齐短轴
7. 张开夹爪 → pre-grasp → 慢速接近 → 闭合 → 抬升 → 放置
```

## 配置说明

`config/grasp_config.yaml` 关键参数：

| 参数 | 说明 | 当前默认 |
|------|------|----------|
| `camera.eye_in_hand.serial_number` | 腕部相机 SN | `352122270991` |
| `calibration.T_ee_cam_path` | 手眼标定矩阵 | `data/calibration/T_ee_cam.npy` |
| `robot.observe_pose` | 观测位姿 | 需示教 |
| `robot.place_pose` | 放置位姿 | 需示教 |
| `robot.grasp_z_offset` | 抓取高度补偿 (m) | `-0.055` |
| `robot.safety_box` | 安全工作区 (m) | [0.2,-0.4,0.02]~[0.7,0.4,0.55] |
| `perception.sam2.prompt_box` | SAM2 框提示 | 见配置文件 |
| `perception.yolo.weights_path` | YOLO 权重 | `data/yolo_best.pt` |

## 常见问题

| 问题 | 解决方法 |
|------|----------|
| 连接 franka_server 失败 | 确认 5001 端口服务已启动 |
| SAM2 分割到背景/夹爪 | 调整 `prompt_box` |
| 抓取 z 偏高/偏低 | 调整 `robot.grasp_z_offset` |
| 空抓 | 检查 `T_ee_cam` 标定、调整 SAM2 框 |
| 抓取后掉落 | 使用 `close_gripper_slow` 端点 |

## 参考文档

详细方案见 [`docs/Franka开环零件抓取方案.md`](docs/Franka开环零件抓取方案.md)。
