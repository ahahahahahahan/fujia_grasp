#!/usr/bin/env python3
"""训练 YOLOv8 检测零件

前置步骤:
  1. 用 collect_yolo_data.py 采集图片
  2. 用 LabelImg (YOLO格式) 标注，标签文件保存到 data/yolo_dataset/labels/
  3. 运行本脚本训练

目录结构:
  data/yolo_dataset/
  ├── images/        # 采集的图片
  ├── labels/        # LabelImg 标注的 .txt 文件 (YOLO格式)
  └── dataset.yaml   # 自动生成的数据集配置

使用:
  python scripts/train_yolo.py                    # 训练
  python scripts/train_yolo.py --epochs 200       # 自定义epoch
  python scripts/train_yolo.py --predict img.png  # 单张预测测试
"""
import sys
import os
import argparse
import random
import shutil

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


def split_dataset(dataset_dir, train_ratio=0.85):
    """将数据集拆分为 train/val"""
    img_dir = os.path.join(dataset_dir, "images")
    lbl_dir = os.path.join(dataset_dir, "labels")

    # 找到所有有标注的图片
    all_imgs = []
    for f in sorted(os.listdir(img_dir)):
        if not f.endswith(".png"):
            continue
        lbl_file = os.path.join(lbl_dir, f.replace(".png", ".txt"))
        if os.path.exists(lbl_file):
            all_imgs.append(f)

    if len(all_imgs) == 0:
        print("[ERROR] 没有找到标注数据！")
        print("  图片目录: {}".format(img_dir))
        print("  标签目录: {}".format(lbl_dir))
        print("  请先用 LabelImg 标注图片 (YOLO 格式)")
        sys.exit(1)

    print("找到 {} 张已标注图片".format(len(all_imgs)))

    # 随机拆分
    random.shuffle(all_imgs)
    n_train = int(len(all_imgs) * train_ratio)
    train_imgs = all_imgs[:n_train]
    val_imgs = all_imgs[n_train:]

    print("训练集: {} 张, 验证集: {} 张".format(len(train_imgs), len(val_imgs)))

    # 创建 train/val 目录结构
    for split in ["train", "val"]:
        os.makedirs(os.path.join(dataset_dir, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(dataset_dir, split, "labels"), exist_ok=True)

    # 复制文件
    for split, imgs in [("train", train_imgs), ("val", val_imgs)]:
        for f in imgs:
            src_img = os.path.join(img_dir, f)
            src_lbl = os.path.join(lbl_dir, f.replace(".png", ".txt"))
            dst_img = os.path.join(dataset_dir, split, "images", f)
            dst_lbl = os.path.join(dataset_dir, split, "labels", f.replace(".png", ".txt"))
            shutil.copy2(src_img, dst_img)
            shutil.copy2(src_lbl, dst_lbl)

    return len(train_imgs), len(val_imgs)


def create_dataset_yaml(dataset_dir):
    """生成 dataset.yaml"""
    yaml_path = os.path.join(dataset_dir, "dataset.yaml")
    content = """path: {}
train: train/images
val: val/images

names:
  0: part
""".format(os.path.abspath(dataset_dir))

    with open(yaml_path, "w") as f:
        f.write(content)
    print("数据集配置: {}".format(yaml_path))
    return yaml_path


def train(args):
    from ultralytics import YOLO

    dataset_dir = os.path.join(PROJECT_ROOT, "data", "yolo_dataset")

    # 拆分数据集
    n_train, n_val = split_dataset(dataset_dir)

    # 生成配置
    yaml_path = create_dataset_yaml(dataset_dir)

    # 训练
    model = YOLO("yolov8n.pt")  # nano 版本，速度快，单类足够
    print("\n开始训练 YOLOv8n ...")
    print("  epochs: {}".format(args.epochs))
    print("  imgsz: {}".format(args.imgsz))
    print("  batch: {}".format(args.batch))

    results = model.train(
        data=yaml_path,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        workers=4,
        project=os.path.join(PROJECT_ROOT, "data", "yolo_runs"),
        name="part_detector",
        exist_ok=True,
    )

    # 复制最佳权重
    best_pt = os.path.join(PROJECT_ROOT, "data", "yolo_runs", "part_detector", "weights", "best.pt")
    dst_pt = os.path.join(PROJECT_ROOT, "data", "yolo_best.pt")
    if os.path.exists(best_pt):
        shutil.copy2(best_pt, dst_pt)
        print("\n最佳权重已保存: {}".format(dst_pt))

    print("\n训练完成!")


def predict(args):
    from ultralytics import YOLO

    weights = os.path.join(PROJECT_ROOT, "data", "yolo_best.pt")
    if not os.path.exists(weights):
        print("[ERROR] 未找到训练好的权重: {}".format(weights))
        sys.exit(1)

    model = YOLO(weights)
    results = model.predict(args.predict, conf=0.5, imgsz=args.imgsz)

    for r in results:
        boxes = r.boxes
        print("检测到 {} 个目标:".format(len(boxes)))
        for i, box in enumerate(boxes):
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            conf = box.conf[0].cpu().numpy()
            print("  [{}] box={}, conf={:.3f}".format(i, xyxy.tolist(), conf))

        # 显示结果
        import cv2
        vis = r.plot()
        cv2.imshow("YOLO Detection", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO 零件检测训练")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--predict", type=str, default=None, help="预测单张图片路径")
    args = parser.parse_args()

    if args.predict:
        predict(args)
    else:
        train(args)
