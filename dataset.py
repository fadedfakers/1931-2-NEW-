# 数据加载器 - 处理多模态异物检测数据集的加载和预处理
# 支持RGB、IR、LiDAR、Radar等多种模态数据的统一加载

import torch
from torch.utils.data import Dataset, DataLoader
import json
import os
import re
import numpy as np
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import cv2
from typing import Dict, List, Tuple, Any, Optional
import open3d as o3d
import pandas as pd
from data_processing.data_transforms import DataTransforms
from config import Config

# --- 核心工具函数 (独立出来方便调用) ---
def euler_to_matrix(roll, pitch, yaw):
    """手动实现旋转矩阵 (Roll, Pitch, Yaw 单位为度)"""
    r, p, y = np.radians(roll), np.radians(pitch), np.radians(yaw)
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx

def parse_calibration_txt(txt_path: str) -> Dict[str, Any]:
    """解析 OSDaR23 calibration.txt"""
    if not os.path.exists(txt_path): return {}
    with open(txt_path, 'r') as f: content = f.read()
    calib = {}
    blocks = content.split('################################################################################')
    for block in blocks:
        if 'data_folder:' not in block: continue
        modality = re.search(r'data_folder:\s+(\w+)', block).group(1)
        trans_match = re.search(r'homogeneous transform:\s*\[(.*?)\]', block, re.DOTALL)
        if trans_match:
            vals = np.fromstring(re.sub(r'[^0-9.eE+-]', ' ', trans_match.group(1)), sep=' ')
            if len(vals) == 16: calib[f'{modality}_extrinsic'] = np.linalg.inv(vals.reshape(4, 4))
        cam_match = re.search(r'camera_matrix:\s*\[(.*?)\]', block, re.DOTALL)
        if cam_match:
            vals = np.fromstring(re.sub(r'[^0-9.eE+-]', ' ', cam_match.group(1)), sep=' ')
            if len(vals) == 9: calib[f'{modality}_intrinsic'] = vals.reshape(3, 3)
        dist_match = re.search(r'dist_coeffs:\s*\[(.*?)\]', block, re.DOTALL)
        if dist_match:
            vals = np.fromstring(re.sub(r'[^0-9.eE+-]', ' ', dist_match.group(1)), sep=' ')
            if len(vals) > 0: calib[f'{modality}_distortion'] = vals
    return calib

# --- 投影器类 ---
class Projector:
    def __init__(self, intrinsic: np.ndarray, extrinsic: np.ndarray, 
                 distortion: Optional[np.ndarray] = None,
                 refine_rpy: Optional[List[float]] = None,
                 refine_xyz: Optional[List[float]] = None):
        self.K = torch.from_numpy(intrinsic).float()
        RT_base = torch.from_numpy(extrinsic).float()
        
        # 构建修正矩阵
        refine_mat = np.eye(4)
        if refine_rpy is not None:
            refine_mat[:3, :3] = euler_to_matrix(*refine_rpy)
        if refine_xyz is not None:
            refine_mat[:3, 3] = np.array(refine_xyz)
            
        refine_tensor = torch.from_numpy(refine_mat).float()
        self.RT = torch.matmul(refine_tensor, RT_base) # 左乘修正(相机系)
        self.distortion = torch.from_numpy(distortion).float() if distortion is not None else None
        
        # 轴向修正 (Geo -> Optical)
        self.R_axis = torch.tensor([[0,-1,0,0], [0,0,-1,0], [1,0,0,0], [0,0,0,1]], dtype=torch.float32)

    def project(self, points_3d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = points_3d.device
        if self.K.device != device:
            self.K, self.RT, self.R_axis = self.K.to(device), self.RT.to(device), self.R_axis.to(device)
            if self.distortion is not None: self.distortion = self.distortion.to(device)

        n = points_3d.shape[0]
        points_homo = torch.cat([points_3d, torch.ones((n, 1), device=device)], dim=1)
        
        # 变换链
        points_geo = torch.matmul(self.RT, points_homo.T).T
        points_cam = torch.matmul(self.R_axis, points_geo.T).T

        mask = points_cam[:, 2] > 0.1
        valid_points = points_cam[mask]
        
        if valid_points.shape[0] == 0:
            return torch.zeros((0, 2), device=device), mask, torch.zeros((0,), device=device)

        depths = valid_points[:, 2]
        z = depths.unsqueeze(1)
        x_norm = valid_points[:, 0:1] / (z + 1e-6)
        y_norm = valid_points[:, 1:2] / (z + 1e-6)
        
        # 畸变矫正
        if self.distortion is not None:
            k1, k2, p1, p2, k3 = self.distortion[:5]
            r2 = x_norm**2 + y_norm**2
            radial = 1 + k1*r2 + k2*(r2**2) + k3*(r2**3)
            tan_x = 2*p1*x_norm*y_norm + p2*(r2 + 2*x_norm**2)
            tan_y = p1*(r2 + 2*y_norm**2) + 2*p2*x_norm*y_norm
            x_dist = x_norm*radial + tan_x
            y_dist = y_norm*radial + tan_y
        else:
            x_dist, y_dist = x_norm, y_norm

        points_pixel = torch.matmul(self.K, torch.cat([x_dist, y_dist, torch.ones_like(z)], dim=1).T).T
        return points_pixel[:, :2], mask, depths

# --- 数据集类 ---
class MultiModalFODDataset(Dataset):
    def __init__(self, data_root, split='train', config=None, transforms=None):
        super().__init__()
        self.data_root = data_root
        self.split = split
        self.config = config or Config()
        self.transforms = transforms or DataTransforms(
            image_size=self.config.data.image_size, augment=(split == 'train'), normalize=True
        )
        self.modalities = self.config.data.modalities
        self._img_size_cache = {}
        self.data_samples = self._load_data_index()
        print(f"加载 {split} 数据集: {len(self.data_samples)} 个样本")

    def _load_data_index(self):
        samples = []
        # 尝试读取诊断报告以做场景过滤
        diagnosis_path = os.path.join(self.data_root, 'diagnosis_report.json')
        allowed_scenes = None
        if self.split == 'train' and os.path.exists(diagnosis_path):
            try:
                with open(diagnosis_path, 'r', encoding='utf-8') as f:
                    diagnosis = json.load(f)
                scenes_dict = diagnosis.get('scenes', diagnosis)
                allowed_scenes = set()
                for scene_name, info in scenes_dict.items():
                    eff = None
                    for key in ['效率', '有效率', 'efficiency', 'valid_ratio']:
                        if key in info:
                            eff = info[key]
                            break
                    if isinstance(eff, str):
                        try:
                            eff = float(eff.strip('%')) / 100.0 if '%' in eff else float(eff)
                        except Exception:
                            eff = None
                    if eff is not None and eff >= 0.5:
                        allowed_scenes.add(scene_name)
            except Exception:
                allowed_scenes = None

        for scene_dir in os.listdir(self.data_root):
            scene_path = os.path.join(self.data_root, scene_dir)
            if not os.path.isdir(scene_path): continue
            if allowed_scenes is not None and (scene_dir not in allowed_scenes): continue
            
            label_file = next((os.path.join(scene_path, f) for f in os.listdir(scene_path) if f.endswith('_labels.json')), None)
            if label_file:
                # 直接调用全局函数解析标定
                calib = parse_calibration_txt(os.path.join(scene_path, 'calibration.txt'))
                with open(label_file, 'r', encoding='utf-8') as f:
                    labels_data = json.load(f)
                if 'openlabel' in labels_data:
                    for frame_id, frame_data in labels_data['openlabel'].get('frames', {}).items():
                        modalities = self._discover_modalities(scene_path)
                        if self._check_modality_files_by_frame(scene_path, frame_id, modalities):
                            samples.append({
                                'scene_path': scene_path, 'frame_id': frame_id, 
                                'label_info': frame_data, 'modalities': modalities, 
                                'calibration': calib 
                            })
        return self._split_dataset(samples)

    def _discover_modalities(self, scene_path: str) -> List[str]:
        try: subdirs = [d for d in os.listdir(scene_path) if os.path.isdir(os.path.join(scene_path, d))]
        except: return self.modalities
        detected = [d for d in subdirs if d.startswith(('rgb', 'ir', 'lidar', 'radar', 'novatel'))]
        return detected if detected else self.modalities

    def _check_modality_files_by_frame(self, scene_path: str, frame_id: str, modalities: List[str]) -> bool:
        found_rgb, found_files = 0, 0
        for modality in modalities:
            modality_dir = os.path.join(scene_path, modality)
            if not os.path.exists(modality_dir): continue
            files = os.listdir(modality_dir)
            match = [f for f in files if (f.startswith(f"{frame_id}_") or f == f"{frame_id}.png" or f == f"{frame_id}.pcd")]
            if not match: match = [f for f in files if frame_id in f]
            if match:
                found_files += 1
                if modality.startswith('rgb'): found_rgb += 1
        return (found_rgb >= 1) and (found_files >= max(1, len(modalities) // 2))

    def _split_dataset(self, samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not samples: return samples
        scenes = sorted(list(set(os.path.basename(s['scene_path']) for s in samples)))
        np.random.seed(42)
        if len(scenes) >= 2:
            perm = np.random.permutation(len(scenes))
            train_end, val_end = int(0.7 * len(scenes)), int(0.9 * len(scenes))
            if self.split == 'train': chosen = set(scenes[i] for i in perm[:train_end])
            elif self.split == 'val': chosen = set(scenes[i] for i in perm[train_end:val_end])
            else: chosen = set(scenes[i] for i in perm[val_end:])
            return [s for s in samples if os.path.basename(s['scene_path']) in chosen]
        return samples

    def __len__(self) -> int: return len(self.data_samples)

    def __getitem__(self, idx):
        sample_info = self.data_samples[idx]
        multimodal_data = self._load_multimodal_data(sample_info)
        targets = self._parse_detection_targets(sample_info)
        
        # 读取 Config 中的微调参数
        refine_rpy = getattr(self.config.data, 'alignment_tweak', None)
        refine_xyz = getattr(self.config.data, 'alignment_tweak_xyz', None)
        
        calib = sample_info.get('calibration', {})
        # 虽然 dataset 目前不强制使用 projector，但保留初始化逻辑以便后续生成深度图
        if 'rgb_center_intrinsic' in calib:
            projector = Projector(
                intrinsic=calib['rgb_center_intrinsic'],
                extrinsic=calib['rgb_center_extrinsic'],
                distortion=calib.get('rgb_center_distortion'),
                refine_rpy=refine_rpy,
                refine_xyz=refine_xyz
            )
            
        if self.transforms: multimodal_data = self.transforms(multimodal_data)
        multimodal_tensors = self._convert_to_tensors(multimodal_data)
        
        return {
            'data': multimodal_tensors, 
            'targets': targets, 
            'metadata': {'scene': os.path.basename(sample_info['scene_path']), 'frame_id': sample_info.get('frame_id')}
        }

    def _parse_detection_targets(self, sample_info: Dict[str, Any]) -> Dict[str, torch.Tensor]:
       label_info = sample_info.get('label_info', {})
       target_h, target_w = self.config.data.image_size
       scene_name = os.path.basename(sample_info['scene_path'])
       identifier = sample_info.get('frame_id', sample_info.get('timestamp'))
       
       if scene_name in self._img_size_cache:
           orig_w, orig_h = self._img_size_cache[scene_name]
       else:
           img_dir = os.path.join(sample_info['scene_path'], 'rgb_center')
           if os.path.exists(img_dir):
               img_files = [f for f in os.listdir(img_dir) if f.startswith(identifier) and f.endswith('.png')]
               if img_files:
                   with Image.open(os.path.join(img_dir, img_files[0])) as img:
                       orig_w, orig_h = img.size
                       self._img_size_cache[scene_name] = (orig_w, orig_h)
               else: orig_w, orig_h = 2464, 1600
           else: orig_w, orig_h = 2464, 1600
       
       scale_w, scale_h = target_w / orig_w, target_h / orig_h
       boxes, labels, mask = [], [], torch.zeros((target_h, target_w), dtype=torch.float32)
       category_map = {'person': 1, 'road_vehicle': 2, 'bicycle': 3, 'crowd': 4, 'animal': 5, 'debris': 6, 'obstacle': 7, 'rail_vehicle': 8}
       
       if 'objects' in label_info:
           for obj_id, obj_data in label_info['objects'].items():
               obj_type = obj_id.split('__')[2] if '__' in obj_id else 'unknown'
               if obj_type in category_map:
                   for bbox in obj_data.get('object_data', {}).get('bbox2d', []):
                       val = bbox.get('val', [])
                       if len(val) == 4:
                           x, y, bw, bh = val
                           boxes.append([x * scale_w, y * scale_h, (x + bw) * scale_w, (y + bh) * scale_h])
                           labels.append(category_map[obj_type])
               if obj_type in ['track', 'rail']:
                   for poly in obj_data.get('object_data', {}).get('poly2d', []):
                       points = (np.array(poly.get('val', [])).reshape(-1, 2) * [scale_w, scale_h]).astype(np.int32)
                       cv2.fillPoly(mask.numpy(), [points], 1.0)
                       
       return {'boxes': torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4)),
               'labels': torch.tensor(labels, dtype=torch.long) if labels else torch.zeros((0,), dtype=torch.long),
               'masks': mask}

    def _load_multimodal_data(self, sample_info: Dict[str, Any]) -> Dict[str, Any]:
        data = {}
        frame_id = sample_info['frame_id']
        
        for modality in self.modalities:
            path = os.path.join(sample_info['scene_path'], modality)
            if not os.path.exists(path): continue
            
            # --- 核心修正：使用鲁棒匹配逻辑 ---
            all_files = os.listdir(path)
            # 优先级 1: 严格匹配 (frame_id_... 或 frame_id.png)
            matches = [f for f in all_files if (f.startswith(f"{frame_id}_") or f == f"{frame_id}.png" or f == f"{frame_id}.pcd") and not f.endswith('.tmp')]
            
            # 优先级 2: 模糊匹配 (包含 frame_id 即可)
            if not matches:
                matches = [f for f in all_files if frame_id in f and not f.endswith('.tmp')]
                
            if not matches: continue
            
            full = os.path.join(path, matches[0])
            try:
                if 'rgb' in modality or 'ir' in modality:
                    img = Image.open(full)
                    data[modality] = img.convert('L') if 'ir' in modality else img.convert('RGB')
                elif 'lidar' in modality:
                    pcd = o3d.io.read_point_cloud(full)
                    pts = np.asarray(pcd.points)
                    if pcd.has_colors(): pts = np.concatenate([pts, np.asarray(pcd.colors)], axis=1)
                    data[modality] = pts
                elif 'novatel' in modality:
                    data[modality] = pd.read_csv(full).values
            except Exception as e:
                print(f"加载模态 {modality} 失败: {e}")
        return data

    def _convert_to_tensors(self, data: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        tensors = {}
        for k, v in data.items():
            if isinstance(v, Image.Image):
                import torchvision.transforms as T
                tensors[k] = T.ToTensor()(v)
            elif isinstance(v, np.ndarray): tensors[k] = torch.from_numpy(v).float()
            else: tensors[k] = v
        return tensors

def collate_fn(batch):
    data_batch = {}
    batch_size = len(batch)
    modalities = set().union(*(sample['data'].keys() for sample in batch))
    
    for mod in modalities:
        # 1. 确定该模态的形状和类型
        example_feat = next(s['data'][mod] for s in batch if mod in s['data'])
        if not isinstance(example_feat, torch.Tensor):
            example_feat = torch.from_numpy(example_feat)
        feat_shape = example_feat.shape
        
        # 2. 预分配全零张量作为占位符 (确保 Batch 维度始终正确)
        if 'lidar' in mod:
            target_points = 10000 # 固定点数
            collated = torch.zeros((batch_size, target_points, feat_shape[-1]), dtype=torch.float32)
        else:
            collated = torch.zeros((batch_size, *feat_shape), dtype=example_feat.dtype)
            
        # 3. 填充数据
        for i, sample in enumerate(batch):
            if mod in sample['data']:
                feat = sample['data'][mod]
                if not isinstance(feat, torch.Tensor):
                    feat = torch.from_numpy(feat).float()
                
                if 'lidar' in mod:
                    if len(feat) > 10000:
                        feat = feat[torch.randperm(len(feat))[:10000]]
                    elif len(feat) < 10000:
                        feat = torch.cat([feat, torch.zeros((10000 - len(feat), feat.shape[1]))])
                collated[i] = feat
        
        data_batch[mod] = collated
        
    return {
        'data': data_batch, 
        'targets': {
            'boxes': [s['targets']['boxes'] for s in batch], 
            'labels': [s['targets']['labels'] for s in batch], 
            'masks': torch.stack([s['targets']['masks'] for s in batch])
        }, 
        'metadata': [s['metadata'] for s in batch]
    }

def create_dataloaders(config: Config):
    train_ds = MultiModalFODDataset(config.data.data_root, 'train', config)
    val_ds = MultiModalFODDataset(config.data.data_root, 'val', config)
    test_ds = MultiModalFODDataset(config.data.data_root, 'test', config)
    import platform
    nw = 4 if platform.system() != 'Windows' else 0
    return (DataLoader(train_ds, batch_size=config.data.batch_size, shuffle=True, num_workers=nw, collate_fn=collate_fn),
            DataLoader(val_ds, batch_size=config.data.batch_size, shuffle=False, num_workers=nw, collate_fn=collate_fn),
            DataLoader(test_ds, batch_size=config.data.batch_size, shuffle=False, num_workers=nw, collate_fn=collate_fn))
