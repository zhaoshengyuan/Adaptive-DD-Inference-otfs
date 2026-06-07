"""
深度学习基线模型数据集 - 支持预划分目录结构

新数据格式 (DeepMIMO - 预划分目录结构):
目录结构:
- data_dir/train/         训练集 (240,000样本)
- data_dir/val/           验证集 (30,000样本)
- data_dir/test_seen/     测试集-已见场景 (30,000样本)
- data_dir/test_unseen/   测试集-未见场景 (30,000样本)

每个子目录包含:
- channels_clean.npy: [N, 4, 4, 64, 128] complex64 - 干净信道
- H_noisy.npy: [N, 4, 4, 64, 128] complex64 - 带噪信道(LS估计)
- labels.npy: [N, 4] - [class_id, speed_kmh, snr_dB, scene_id]
- power_factors.npy: [N] - 功率因子
"""

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Optional, List


class OTFSChannelDataset(Dataset):
    """
    OTFS信道估计数据集 - 支持预划分目录结构
    
    数据参数 (DeepMIMO):
    - 60类 (12个速度 × 5个SNR)
    - SNR: 0, 3, 5, 8, 10 dB
    - 速度: 10-120 km/h (每10km/h)
    """
    
    def __init__(
        self,
        data_dir: str,
        split: str = 'train'
    ):
        """
        Args:
            data_dir: 数据根目录
            split: 'train', 'val', 'test_seen' 或 'test_unseen'
        """
        self.data_dir = data_dir
        self.split = split
        
        # 确定split目录路径
        split_dir = os.path.join(data_dir, split)
        if not os.path.exists(split_dir):
            raise ValueError(f"数据目录不存在: {split_dir}")
        
        # 加载元数据
        metadata_path = os.path.join(data_dir, 'metadata.json')
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        # 获取该split的数据形状
        if isinstance(self.metadata['data_shape'], dict):
            shape = tuple(self.metadata['data_shape'][split])
        else:
            shape = tuple(self.metadata['data_shape'])
        
        self.num_samples = shape[0]
        
        # 加载数据
        print(f"加载数据集: {split}...")
        
        # 加载干净信道
        clean_path = os.path.join(split_dir, 'channels_clean.npy')
        self.H_clean = np.load(clean_path, mmap_mode='r')
        
        # 加载带噪信道 (complex64格式)
        noisy_path = os.path.join(split_dir, 'H_noisy.npy')
        self.H_noisy = np.load(noisy_path, mmap_mode='r')
        
        # 加载标签
        labels_path = os.path.join(split_dir, 'labels.npy')
        self.labels = np.load(labels_path)
        
        # 加载功率因子（用于过滤零功率样本）
        power_path = os.path.join(split_dir, 'power_factors.npy')
        if os.path.exists(power_path):
            self.power_factors = np.load(power_path)
        else:
            self.power_factors = None
        
        # 过滤零功率样本（DeepMIMO数据中约67%是零功率样本）
        if self.power_factors is not None:
            self.indices = np.where(self.power_factors > 1e-8)[0]
            print(f"  {split} 集: {len(self.indices)}/{self.num_samples} 有效样本 ({len(self.indices)/self.num_samples*100:.1f}%)")
        else:
            self.indices = np.arange(self.num_samples)
            print(f"  {split} 集大小: {len(self.indices)}")
    
    def __len__(self) -> int:
        return len(self.indices)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        获取单个样本
        
        Returns:
            H_noisy: [2, 4, 4, 64, 128] float32 - 带噪信道 (实部+虚部，已归一化)
            H_clean: [2, 4, 4, 64, 128] float32 - 干净信道 (实部+虚部，已归一化)
            label: [4] - [class_id, speed, snr, scene_id]
        """
        real_idx = self.indices[idx]
        
        # 获取数据
        h_noisy = self.H_noisy[real_idx].copy()  # [4, 4, 64, 128] complex64
        h_clean = self.H_clean[real_idx].copy()  # [4, 4, 64, 128] complex64
        label = self.labels[real_idx]  # [4]
        
        # 按H_clean功率归一化（使网络学习更稳定）
        h_pwr = np.mean(np.abs(h_clean) ** 2)
        if h_pwr > 1e-10:
            scale = np.sqrt(h_pwr)
            h_noisy = h_noisy / scale
            h_clean = h_clean / scale
        
        # H_noisy转换为实部虚部分离格式 [2, 4, 4, 64, 128]
        h_noisy_real = np.stack([h_noisy.real, h_noisy.imag], axis=0).astype(np.float32)
        
        # H_clean转换为实部虚部分离格式
        h_clean_real = np.stack([h_clean.real, h_clean.imag], axis=0).astype(np.float32)
        
        return (
            torch.from_numpy(h_noisy_real),
            torch.from_numpy(h_clean_real),
            torch.from_numpy(label)
        )


def create_dataloaders(
    data_dir: str,
    batch_size: int = 64,
    num_workers: int = 4,
    test_split: str = 'test_seen'
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    创建训练、验证、测试数据加载器
    
    Args:
        data_dir: 数据根目录
        batch_size: 批次大小
        num_workers: 数据加载进程数
        test_split: 测试集类型 ('test_seen' 或 'test_unseen')
    """
    train_dataset = OTFSChannelDataset(data_dir, split='train')
    val_dataset = OTFSChannelDataset(data_dir, split='val')
    test_dataset = OTFSChannelDataset(data_dir, split=test_split)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True if num_workers > 0 else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )
    
    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    # 测试
    print("Testing OTFSChannelDataset...")
    
    data_dir = '../../data/multiclass'
    
    if os.path.exists(os.path.join(data_dir, 'train')):
        # 测试训练集
        dataset = OTFSChannelDataset(data_dir, split='train')
        print(f"Dataset size: {len(dataset)}")
        
        # 获取一个样本
        h_noisy, h_clean, label = dataset[0]
        print(f"H_noisy shape: {h_noisy.shape}")
        print(f"H_clean shape: {h_clean.shape}")
        print(f"Label: {label}")
        
        # 测试DataLoader
        train_loader, val_loader, test_loader = create_dataloaders(data_dir, batch_size=8)
        print(f"\nTrain batches: {len(train_loader)}")
        print(f"Val batches: {len(val_loader)}")
        print(f"Test batches: {len(test_loader)}")
        
        # 测试一个batch
        for h_noisy, h_clean, labels in train_loader:
            print(f"\nBatch H_noisy shape: {h_noisy.shape}")
            print(f"Batch H_clean shape: {h_clean.shape}")
            print(f"Batch labels shape: {labels.shape}")
            break
        
        # 测试未见场景测试集
        print("\n测试 test_unseen 数据集...")
        test_unseen = OTFSChannelDataset(data_dir, split='test_unseen')
        print(f"Test unseen size: {len(test_unseen)}")
        
        print("\n✓ Dataset test passed!")
    else:
        print(f"Data directory not found: {data_dir}")
