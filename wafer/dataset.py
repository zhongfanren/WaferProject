"""
Wafer Map Dataset
支持单标签和多标签分类任务
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class WaferMapDataset(Dataset):
    """
    晶圆缺陷数据集
    
    Args:
        images: numpy array, shape (N, H, W) or (N, H, W, 1)
        labels: numpy array, shape (N,) for single-label or (N, C) for multi-label
        multi_label: bool, 是否为多标签分类
        transform: optional, 数据增强（预留接口）
    """
    
    def __init__(self, images, labels, multi_label=False, transform=None):
        self.images = images
        self.labels = labels
        self.multi_label = multi_label
        self.transform = transform
        
        # 验证数据维度
        if self.images.ndim not in [3, 4]:
            raise ValueError(f"Images should be 3D (N,H,W) or 4D (N,H,W,1), got shape {self.images.shape}")
        
        # 如果是 (N, H, W, 1)，转换为 (N, H, W)
        if self.images.ndim == 4 and self.images.shape[-1] == 1:
            self.images = self.images.squeeze(-1)
        
        # 验证标签维度
        if multi_label:
            if self.labels.ndim != 2:
                raise ValueError(f"Multi-label labels should be 2D (N, C), got shape {self.labels.shape}")
        else:
            if self.labels.ndim != 1:
                raise ValueError(f"Single-label labels should be 1D (N,), got shape {self.labels.shape}")
        
        # 验证样本数量匹配
        if len(self.images) != len(self.labels):
            raise ValueError(f"Number of images ({len(self.images)}) != number of labels ({len(self.labels)})")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        # 获取图像，shape: (H, W)
        img = self.images[idx]
        
        # 转换为 float32
        img = img.astype(np.float32)
        
        # 增加通道维度，shape: (1, H, W)
        img = np.expand_dims(img, axis=0)
        
        # 转换为 PyTorch tensor
        img_tensor = torch.from_numpy(img)
        
        # 获取标签
        label = self.labels[idx]
        
        if self.multi_label:
            # 多标签：转换为 float32
            target = torch.from_numpy(label.astype(np.float32))
        else:
            # 单标签：转换为 long（用于 CrossEntropyLoss）
            target = torch.tensor(label, dtype=torch.long)
        
        # 可选的数据增强
        if self.transform:
            img_tensor = self.transform(img_tensor)
        
        return img_tensor, target


def print_dataset_info(dataset, split_name="Dataset"):
    """打印数据集信息"""
    print(f"\n{split_name} Info:")
    print(f"  Samples: {len(dataset)}")
    
    # 获取一个样本检查维度
    img, label = dataset[0]
    print(f"  Image shape: {img.shape} (dtype: {img.dtype})")
    print(f"  Label shape: {label.shape} (dtype: {label.dtype})")
    
    if dataset.multi_label:
        print(f"  Task: Multi-label classification")
        print(f"  Number of classes: {label.shape[0]}")
    else:
        print(f"  Task: Single-label classification")
        # 统计类别分布
        unique_labels = np.unique([dataset[i][1].item() for i in range(len(dataset))])
        print(f"  Number of classes: {len(unique_labels)}")
