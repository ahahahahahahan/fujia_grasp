#!/usr/bin/env python3
"""用 SAM2 自动标注 YOLO 训练数据

对 data/yolo_dataset/images/ 中的所有图片，
用 SAM2 自动 mask 生成 → 筛选最可能是零件的 mask → 输出 YOLO 格式标签
同时生成可视化图片到 data/yolo_dataset/vis/ 方便检查

筛选策略：取面积在 [min_area, max_area_ratio*图像面积] 内、
且最靠近图像中心的 mask 作为零件。

使用:
  python scripts/auto_annotate.py
  python scripts/auto_annotate.py --min_area 1000 --max_area_ratio 0.5
"""
import sys
import os
import argparse
import cv2
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

GSAM2_ROOT = "/workspace0/home_files/Desktop/ZGJ/Grounded-SAM-2"
sys.path.insert(0, GSAM2_ROOT)

from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator


def mask_to_bbox_yolo(mask, img_w, img_h):
    """从 bool mask 提取 bbox 并转为 YOLO 格式"""
    ys, xs = np.where(mask)
    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()
    cx = (x1 + x2) / 2.0 / img_w
    cy = (y1 + y2) / 2.0 / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    return cx, cy, w, h, (int(x1), int(y1), int(x2), int(y2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min_area", type=int, default=2000,
                        help="最小 mask 面积 (像素)")
    parser.add_argument("--max_area_ratio", type=float, default=0.5,
                        help="最大 mask 面积占图像比例")
    parser.add_argument("--points_per_side", type=int, default=32,
                        help="SAM2 自动生成采样密度")
    args = parser.parse_args()

    img_dir = os.path.join(PROJECT_ROOT, "data", "yolo_dataset", "images")
    lbl_dir = os.path.join(PROJECT_ROOT, "data", "yolo_dataset", "labels")
    vis_dir = os.path.join(PROJECT_ROOT, "data", "yolo_dataset", "vis")
    os.makedirs(lbl_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)

    # 加载 SAM2
    print("加载 SAM2 ...")
    sam2_checkpoint = os.path.join(GSAM2_ROOT, "checkpoints", "sam2.1_hiera_large.pt")
    sam2_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
    sam2_model = build_sam2(sam2_cfg, sam2_checkpoint, device="cuda")
    mask_generator = SAM2AutomaticMaskGenerator(
        model=sam2_model,
        points_per_side=args.points_per_side,
        pred_iou_thresh=0.7,
        stability_score_thresh=0.85,
        min_mask_region_area=args.min_area,
    )
    print("[OK] SAM2 mask generator loaded")

    # 遍历图片
    img_files = sorted([f for f in os.listdir(img_dir) if f.endswith(".png")])
    print("共 {} 张图片".format(len(img_files)))
    print("面积过滤: [{}, {:.0f}% 图像面积]".format(args.min_area, args.max_area_ratio * 100))
    print("=" * 50)

    total = 0
    annotated = 0

    for fname in img_files:
        total += 1
        img_path = os.path.join(img_dir, fname)
        img = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        img_area = h * w
        img_cx, img_cy = w / 2.0, h / 2.0

        # SAM2 自动生成 masks
        masks = mask_generator.generate(img_rgb)

        # 过滤面积
        candidates = []
        for m in masks:
            area = m["area"]
            if area < args.min_area or area > args.max_area_ratio * img_area:
                continue
            # 计算 mask 中心到图像中心的距离
            seg = m["segmentation"]
            ys, xs = np.where(seg)
            mcx, mcy = xs.mean(), ys.mean()
            dist = np.sqrt((mcx - img_cx) ** 2 + (mcy - img_cy) ** 2)
            candidates.append((dist, m))

        if len(candidates) == 0:
            print("  [{}] 无候选 mask (共 {} 个 mask，过滤后为 0)".format(fname, len(masks)))
            with open(os.path.join(lbl_dir, fname.replace(".png", ".txt")), "w") as f:
                pass
            continue

        # 取最靠近中心的
        candidates.sort(key=lambda x: x[0])
        best_mask = candidates[0][1]
        seg = best_mask["segmentation"]

        # 转为 YOLO bbox
        cx, cy, bw, bh, (x1, y1, x2, y2) = mask_to_bbox_yolo(seg, w, h)

        # 保存标签
        lbl_path = os.path.join(lbl_dir, fname.replace(".png", ".txt"))
        with open(lbl_path, "w") as f:
            f.write("0 {:.6f} {:.6f} {:.6f} {:.6f}\n".format(cx, cy, bw, bh))

        # 可视化
        vis = img.copy()
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        # 叠加 mask
        overlay = vis.copy()
        overlay[seg] = (overlay[seg] * 0.5 + np.array([0, 255, 0]) * 0.5).astype(np.uint8)
        cv2.putText(overlay, "area={} ({:.1f}%)".format(best_mask["area"], best_mask["area"] / img_area * 100),
                    (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imwrite(os.path.join(vis_dir, fname), overlay)

        annotated += 1
        if total % 10 == 0 or total <= 5:
            print("  [{}] box=[{},{},{},{}] area={} candidates={}".format(
                fname, x1, y1, x2, y2, best_mask["area"], len(candidates)))

    print("=" * 50)
    print("完成: {}/{} 张已标注".format(annotated, total))
    print("标签目录: {}".format(lbl_dir))
    print("可视化目录: {} (请检查标注质量)".format(vis_dir))
    print("\n如需手动修正，用 LabelImg 打开:")
    print("  labelImg {} {} --autosave".format(img_dir, lbl_dir))


if __name__ == "__main__":
    main()
