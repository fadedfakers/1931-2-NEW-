import os
import cv2
import numpy as np
import torch
import open3d as o3d
import matplotlib.pyplot as plt
from dataset import Projector, parse_calibration_txt # 引用 dataset.py 里的函数
from config import Config

def get_color_by_depth(depths, min_d=2, max_d=60):
    """根据深度生成颜色映射 (彩虹色)"""
    norm_d = np.clip((depths - min_d) / (max_d - min_d), 0, 1)
    cmap = plt.get_cmap('jet')
    # matplotlib 返回 RGBA 0-1, 转换为 BGR 0-255
    colors = (cmap(norm_d)[:, :3] * 255).astype(np.uint8)
    return colors[:, ::-1]

def run_check(scene_path, index_id):
    print(f"[*] 最终验证场景: {os.path.basename(scene_path)} | 帧: {index_id}")
    
    # 1. 模拟 Config 读取
    # 我们直接读取 config.py 里的值，模拟训练环境
    cfg = Config()
    tweak_rpy = cfg.data.alignment_tweak
    tweak_xyz = cfg.data.alignment_tweak_xyz
    print(f"[*] 当前 Config 应用参数: RPY={tweak_rpy}, XYZ={tweak_xyz}")

    # 2. 读取数据 (手动读取，不走 Dataset __getitem__ 以便更灵活调试)
    calib = parse_calibration_txt(os.path.join(scene_path, 'calibration.txt'))
    if not calib: return print("!!! 标定解析失败")

    img_dir = os.path.join(scene_path, 'rgb_center')
    img_files = [f for f in os.listdir(img_dir) if f.startswith(index_id) and f.endswith('.png')]
    if not img_files: return print(f"!!! 找不到图片 {index_id}")
    img = cv2.imread(os.path.join(img_dir, img_files[0]))

    lidar_dir = os.path.join(scene_path, 'lidar')
    pcd_files = [f for f in os.listdir(lidar_dir) if f.startswith(index_id) and f.endswith('.pcd')]
    if not pcd_files: return print(f"!!! 找不到点云 {index_id}")
    pcd = o3d.io.read_point_cloud(os.path.join(lidar_dir, pcd_files[0]))
    points_3d = np.asarray(pcd.points)[::3] # 降采样

    # 3. 初始化 Projector
    projector = Projector(
        intrinsic=calib['rgb_center_intrinsic'],
        extrinsic=calib['rgb_center_extrinsic'],
        distortion=calib.get('rgb_center_distortion'),
        refine_rpy=tweak_rpy, # 传入 Config 值
        refine_xyz=tweak_xyz  # 传入 Config 值
    )

    # 4. 投影 & 绘图
    pts, _, depths = projector.project(torch.from_numpy(points_3d).float())
    if pts is None: return print("!!! 无投影点")

    vis = img.copy()
    pts = pts.numpy().astype(int)
    colors = get_color_by_depth(depths.numpy())

    for i, (u, v) in enumerate(pts):
        if 0 <= u < vis.shape[1] and 0 <= v < vis.shape[0]:
            cv2.circle(vis, (u, v), 1, (int(colors[i][0]), int(colors[i][1]), int(colors[i][2])), -1)

    out_file = f'final_alignment_check_{index_id}.jpg'
    cv2.imwrite(out_file, vis)
    print(f"[*] 结果已保存: {out_file}")
    print("[*] 请确认：红点是否精准贴合铁轨和电线杆？如果是，可以开始训练了。")

if __name__ == "__main__":
    # 请确认你的路径
    DATA_PATH = "/root/autodl-tmp/FOD/data/1_calibration_1.1"
    run_check(DATA_PATH, "012")
