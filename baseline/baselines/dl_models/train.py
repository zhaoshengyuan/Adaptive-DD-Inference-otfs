"""
深度学习基线模型训练脚本
支持 ChannelNet
"""

import os
import sys
import json
import argparse
import time
from datetime import datetime
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import gc
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt

from dataset import OTFSChannelDataset, create_dataloaders
from channelnet import ChannelNet


def plot_training_curves(history: Dict, output_dir: str, model_name: str):
    """
    绘制训练曲线
    
    Args:
        history: 训练历史字典，包含train_loss, val_loss, val_nmse_db, lr
        output_dir: 输出目录
        model_name: 模型名称
    """
    epochs = range(1, len(history['train_loss']) + 1)
    
    # 创建图形
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f'{model_name} Training Progress (Epoch {len(epochs)})', fontsize=16, fontweight='bold')
    
    # 子图1: Training Loss
    ax1 = axes[0]
    ax1.plot(epochs, history['train_loss'], 'b-', linewidth=2, label='Training Loss')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training Loss', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10)
    
    # 子图2: Validation Loss
    ax2 = axes[1]
    ax2.plot(epochs, history['val_loss'], 'r-', linewidth=2, label='Validation Loss')
    best_val_loss = min(history['val_loss'])
    best_epoch = history['val_loss'].index(best_val_loss) + 1
    ax2.plot(best_epoch, best_val_loss, 'r*', markersize=15, label=f'Best: {best_val_loss:.6f}')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.set_title('Validation Loss', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=10)
    
    # 子图3: Validation NMSE
    ax3 = axes[2]
    ax3.plot(epochs, history['val_nmse_db'], 'g-', linewidth=2, label='Val NMSE')
    best_nmse = min(history['val_nmse_db'])
    best_nmse_epoch = history['val_nmse_db'].index(best_nmse) + 1
    ax3.plot(best_nmse_epoch, best_nmse, 'g*', markersize=15, label=f'Best: {best_nmse:.4f} dB')
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('NMSE (dB)', fontsize=12)
    ax3.set_title('Validation NMSE', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=10)
    ax3.axhline(y=0, color='k', linestyle='--', alpha=0.3, linewidth=1)  # 0 dB参考线
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图形
    save_path = os.path.join(output_dir, 'training_curves.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n训练曲线已保存至: {save_path}")


def build_ls_mask(k_max: int = 10, l_max: int = 25, M: int = 64, N: int = 128) -> torch.Tensor:
    """
    构造LS估计窗口的布尔掩码 [M, N]。
    H_ls存储位置: k_h=dk%M (dk∈[-k_max,k_max]), l_h=dl%N (dl∈[0,l_max])
    即 k∈[0,k_max]∪[M-k_max,M-1], l∈[0,l_max]
    """
    mask = torch.zeros(M, N, dtype=torch.bool)
    for dk in range(-k_max, k_max + 1):
        for dl in range(0, l_max + 1):
            mask[dk % M, dl % N] = True
    return mask


def masked_mse_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    只在LS窗口内计算MSE，消除93.3%零bins的梯度稀释效应。
    pred, target: [batch, 2, n_rx, n_tx, M, N]
    mask: [M, N] bool
    """
    # 展开mask到和pred相同的维度
    m = mask.to(pred.device).view(1, 1, 1, 1, mask.shape[0], mask.shape[1])
    diff_sq = (pred - target) ** 2  # [batch, 2, n_rx, n_tx, M, N]
    return diff_sq[m.expand_as(diff_sq)].mean()


def compute_nmse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """计算NMSE (线性)"""
    mse = torch.mean(torch.abs(pred - target) ** 2, dim=(1, 2, 3, 4, 5))
    power = torch.mean(torch.abs(target) ** 2, dim=(1, 2, 3, 4, 5))
    nmse = mse / (power + 1e-10)
    return nmse


def compute_nmse_db(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """计算NMSE (dB)"""
    nmse = compute_nmse(pred, target)
    nmse_db = 10 * torch.log10(nmse + 1e-10)
    return nmse_db


_ONLINE_NOISE_CACHE: dict = {}  # 缓存预计算的索引，避免重复计算


def _get_online_noise_precomputed(k_max, l_max, k_p, l_p, M, N, device):
    """缓存guard掩码、data位置索引、LS提取索引（只算一次）"""
    key = (k_max, l_max, k_p, l_p, M, N)
    if key not in _ONLINE_NOISE_CACHE:
        # Guard掩码（向量化）: dk∈[-2k_max,2k_max], dl∈[-l_max,l_max]
        dk_g = torch.arange(-2*k_max, 2*k_max+1)  # [4k_max+1]
        dl_g = torch.arange(-l_max, l_max+1)       # [2l_max+1]
        kg, lg = torch.meshgrid(
            (k_p + dk_g) % M, (l_p + dl_g) % N, indexing='ij'
        )  # both [4k_max+1, 2l_max+1]
        guard_mask = torch.zeros(M, N, dtype=torch.bool)
        guard_mask[kg.flatten(), lg.flatten()] = True
        data_rows, data_cols = torch.where(~guard_mask)

        # LS提取索引（向量化）: dk∈[-k_max,k_max], dl∈[0,l_max]
        dk_ls = torch.arange(-k_max, k_max+1)  # [2k_max+1]
        dl_ls = torch.arange(0, l_max+1)        # [l_max+1]
        dk2, dl2 = torch.meshgrid(dk_ls, dl_ls, indexing='ij')  # [21,26]
        k_rx_t = (k_p + dk2.flatten()) % M  # where to READ from Y [546]
        l_rx_t = (l_p + dl2.flatten()) % N
        k_h_t  = dk2.flatten() % M          # where to STORE in H_ls [546]
        l_h_t  = dl2.flatten() % N

        _ONLINE_NOISE_CACHE[key] = (guard_mask, data_rows, data_cols,
                                    k_rx_t, l_rx_t, k_h_t, l_h_t)
    gm, dr, dc, k_rx_t, l_rx_t, k_h_t, l_h_t = _ONLINE_NOISE_CACHE[key]
    return (gm.to(device), dr.to(device), dc.to(device),
            k_rx_t.to(device), l_rx_t.to(device),
            k_h_t.to(device),  l_h_t.to(device))


def add_noise_online(h_clean: torch.Tensor, snr_db_batch: torch.Tensor, device: str = 'cuda', snr_jitter: float = 0.0,
                     k_max: int = 10, l_max: int = 25, pilot_position: tuple = (32, 64),
                     pilot_power: float = 1071.0) -> torch.Tensor:
    """
    在线添加噪声并进行LS估计（标准OTFS Embedded Pilot + 2D周期卷积）[向量化版本]
    
    标准OTFS链路 (Raviteja 2019):
    1. 构造发射帧：导频脉冲 + guard置零 + QPSK数据
    2. DD域2D周期循环卷积：Y = IFFT2(FFT2(H) * FFT2(X)) + N
    3. 从guard region提取LS估计（向量化，无Python dk/dl循环）
    
    Args:
        h_clean: 干净信道 [batch, 2, 4, 4, 64, 128] (实部+虚部)
        snr_db_batch: 每个样本的SNR [batch] (dB)
        device: 计算设备
        snr_jitter: SNR抖动范围
        k_max: 信道最大多普勒扩展
        l_max: 信道最大时延扩展
        pilot_position: 导频脉冲位置 (k_p, l_p)
    
    Returns:
        h_ls: LS估计结果 [batch, 2, 4, 4, 64, 128]
    """
    batch_size = h_clean.shape[0]
    k_p, l_p = pilot_position

    # 转换为复数格式
    h_complex = torch.complex(h_clean[:, 0], h_clean[:, 1])  # [batch, 4, 4, 64, 128]
    n_rx, n_tx = h_complex.shape[1], h_complex.shape[2]
    M, N = h_complex.shape[3], h_complex.shape[4]

    # 预计算索引（带缓存，只算一次）
    _, data_rows, data_cols, k_rx_t, l_rx_t, k_h_t, l_h_t = \
        _get_online_noise_precomputed(k_max, l_max, k_p, l_p, M, N, device)
    num_data = data_rows.shape[0]

    # QPSK数据符号 (功率归一化)
    qpsk = torch.tensor([1+1j, 1-1j, -1+1j, -1-1j], dtype=torch.complex64, device=device) / np.sqrt(2)
    x_p_val = float(np.sqrt(pilot_power))
    x_p_inv = 1.0 / x_p_val

    h_ls_list = []
    for i in range(batch_size):
        H = h_complex[i]  # [n_rx, n_tx, M, N]
        snr_db = float(snr_db_batch[i])
        if snr_jitter > 0:
            snr_db += (torch.rand(1, device=device).item() * 2 - 1) * snr_jitter

        # 1. 构造发射帧 X [M, N]
        X = torch.zeros(M, N, dtype=torch.complex64, device=device)
        X[k_p, l_p] = x_p_val
        X[data_rows, data_cols] = qpsk[torch.randint(0, 4, (num_data,), device=device)]

        # 2. 2D周期循环卷积 Y = IFFT2(FFT2(H) * FFT2(X)) + N
        X_fft = torch.fft.fft2(X)
        Y_clean = torch.fft.ifft2(torch.fft.fft2(H) * X_fft.unsqueeze(0).unsqueeze(0))

        # Es/N0 噪声模型
        snr_linear = 10.0 ** (snr_db / 10.0)
        noise_std = float((0.5 / snr_linear) ** 0.5)
        noise = torch.randn(n_rx, n_tx, M, N, dtype=torch.float32, device=device)
        noise = torch.complex(noise, torch.randn_like(noise)).to(torch.complex64) * noise_std
        Y_noisy = Y_clean + noise

        # 3. LS估计（向量化：单次张量索引，无dk/dl Python循环）
        H_ls = torch.zeros(n_rx, n_tx, M, N, dtype=torch.complex64, device=device)
        H_ls[:, :, k_h_t, l_h_t] = Y_noisy[:, :, k_rx_t, l_rx_t] * x_p_inv

        h_ls_list.append(H_ls)

    h_ls_complex = torch.stack(h_ls_list, dim=0)  # [batch, 4, 4, 64, 128]
    return torch.stack([h_ls_complex.real, h_ls_complex.imag], dim=1).float()


def apply_mixup(h_ls: torch.Tensor, h_clean: torch.Tensor, alpha: float = 0.4) -> tuple:
    """
    Mixup数据增强：线性混合两个样本的输入和目标
    创造无穷多新训练对，模型无法记忆特定信道模式
    
    Args:
        h_ls: 带噪输入 [batch, 2, 4, 4, 64, 128]
        h_clean: 干净目标 [batch, 2, 4, 4, 64, 128]
        alpha: Beta分布参数，越小混合越弱
    """
    if alpha <= 0:
        return h_ls, h_clean
    
    lam = np.random.beta(alpha, alpha)
    lam = max(lam, 1 - lam)  # 保证 lam >= 0.5，主样本权重更大
    
    batch_size = h_ls.shape[0]
    index = torch.randperm(batch_size, device=h_ls.device)
    
    h_ls_mixed = lam * h_ls + (1 - lam) * h_ls[index]
    h_clean_mixed = lam * h_clean + (1 - lam) * h_clean[index]
    
    return h_ls_mixed, h_clean_mixed


def apply_patch_masking(h_ls: torch.Tensor, mask_ratio: float = 0.15) -> torch.Tensor:
    """
    随机patch遮挡：随机置零输入的部分空间区域
    迫使模型从局部信息重建，不依赖全局空间模式记忆
    
    Args:
        h_ls: 带噪输入 [batch, 2, 4, 4, 64, 128]
        mask_ratio: 遮挡比例 (0.1~0.2)
    """
    if mask_ratio <= 0:
        return h_ls
    
    B = h_ls.shape[0]
    H, W = h_ls.shape[-2], h_ls.shape[-1]  # 64, 128
    patch_h, patch_w = 8, 16  # 每个patch大小
    nH, nW = H // patch_h, W // patch_w  # 8, 8 = 64个patches
    num_patches = nH * nW
    num_mask = int(num_patches * mask_ratio)
    
    # 对每个样本生成不同的mask
    for i in range(B):
        # 随机选择要遮挡的patch索引
        mask_indices = torch.randperm(num_patches, device=h_ls.device)[:num_mask]
        for idx in mask_indices:
            ph = (idx // nW) * patch_h
            pw = (idx % nW) * patch_w
            h_ls[i, :, :, :, ph:ph+patch_h, pw:pw+patch_w] = 0.0
    
    return h_ls


class Trainer:
    """训练器"""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict,
        output_dir: str,
        device: str = 'cuda',
        model_config: Dict = None,
        online_noise: bool = False,
        augment: bool = False,
        mixup_alpha: float = 0.4,
        snr_jitter: float = 2.0,
        mask_ratio: float = 0.15
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.model_config = model_config or {}  # 保存模型配置
        self.output_dir = output_dir
        self.device = device
        self.online_noise = online_noise
        self.augment = augment
        self.mixup_alpha = mixup_alpha
        self.snr_jitter = snr_jitter
        self.mask_ratio = mask_ratio
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # LS窗口掩码（仅在546/8192有效bins上计算loss，消除梯度稀释）
        self.ls_mask = build_ls_mask()  # [64, 128]
        
        # 损失函数：masked MSE（只在LS窗口内）
        self.criterion = lambda pred, tgt: masked_mse_loss(pred, tgt, self.ls_mask)
        
        # 优化器
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config.get('weight_decay', 1e-5),
            betas=config.get('betas', (0.9, 0.999))
        )
        
        # 学习率调度器
        if config.get('scheduler', 'cosine') == 'cosine':
            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=config['epochs'],
                eta_min=config.get('min_lr', 1e-6)
            )
        else:
            self.scheduler = StepLR(
                self.optimizer,
                step_size=30,
                gamma=0.5
            )
        
        # 训练状态
        self.epoch = 0
        self.best_val_loss = float('inf')
        self.best_nmse = float('inf')
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_nmse_db': [],
            'lr': []
        }
    
    def train_epoch(self) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {self.epoch+1}')
        for batch_idx, (h_ls_offline, h_clean, labels) in enumerate(pbar):
            h_clean = h_clean.to(self.device)
            
            # 在线噪声：每次生成不同的随机噪声，防止模型记忆特定噪声模式
            if self.online_noise:
                snr_db_batch = labels[:, 2]  # [batch] SNR值
                # snr_jitter随online_noise一起生效，不依赖augment标志
                h_ls = add_noise_online(h_clean, snr_db_batch, self.device, snr_jitter=self.snr_jitter)
            else:
                h_ls = h_ls_offline.to(self.device)
            
            # 输入增强（仅训练时）
            if self.augment:
                # 1. Mixup: 混合样本，创造新训练对
                h_ls, h_clean = apply_mixup(h_ls, h_clean, alpha=self.mixup_alpha)
                # 2. 随机patch遮挡
                h_ls = apply_patch_masking(h_ls, mask_ratio=self.mask_ratio)
            
            # 前向传播
            h_est = self.model(h_ls)
            
            # 计算损失
            loss = self.criterion(h_est, h_clean)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.2e}'})
            
            # 每100个batch清理一次显存碎片
            if (batch_idx + 1) % 100 == 0:
                torch.cuda.empty_cache()
        
        # epoch结束后清理显存
        torch.cuda.empty_cache()
        gc.collect()
        
        return total_loss / len(self.train_loader)
    
    @torch.no_grad()
    def validate(self) -> Dict:
        """验证"""
        self.model.eval()
        total_loss = 0
        nmse_list = []
        
        for h_ls_offline, h_clean, labels in self.val_loader:
            h_clean = h_clean.to(self.device)
            
            # 验证始终用离线固定H_ls，保证NMSE指标稳定可比（不受随机噪声影响）
            h_ls = h_ls_offline.to(self.device)
            
            # 前向传播
            h_est = self.model(h_ls)
            
            # 计算损失
            loss = self.criterion(h_est, h_clean)
            total_loss += loss.item()
            
            # 计算NMSE (转回复数计算)
            h_est_complex = torch.complex(h_est[:, 0], h_est[:, 1])
            h_clean_complex = torch.complex(h_clean[:, 0], h_clean[:, 1])
            
            # 展平计算NMSE
            h_est_flat = h_est_complex.view(h_est_complex.shape[0], -1)
            h_clean_flat = h_clean_complex.view(h_clean_complex.shape[0], -1)
            
            mse = torch.mean(torch.abs(h_est_flat - h_clean_flat) ** 2, dim=1)
            power = torch.mean(torch.abs(h_clean_flat) ** 2, dim=1)
            nmse = mse / (power + 1e-10)
            nmse_db = 10 * torch.log10(nmse + 1e-10)
            
            nmse_list.extend(nmse_db.cpu().numpy().tolist())
        
        return {
            'val_loss': total_loss / len(self.val_loader),
            'val_nmse_db': np.mean(nmse_list)
        }
    
    def save_checkpoint(self, filename: str, is_best: bool = False):
        """保存检查点"""
        # 合并训练配置和模型配置
        full_config = {**self.model_config, **self.config}
        
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'best_nmse': self.best_nmse,
            'history': self.history,
            'config': full_config  # 保存完整配置
        }
        
        path = os.path.join(self.output_dir, filename)
        torch.save(checkpoint, path)
        
        if is_best:
            best_path = os.path.join(self.output_dir, 'best_model.pth')
            torch.save(checkpoint, best_path)
    
    def load_checkpoint(self, path: str):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        self.best_nmse = checkpoint['best_nmse']
        self.history = checkpoint['history']
    
    @torch.no_grad()
    def quick_nmse_ber_eval(self, num_samples: int = 40) -> None:
        """
        每5轮快速NMSE+BER推理评估，打印到训练日志。
        使用val集小批量，SIMO-MRC QPSK，OTFS DD域per-bin模型。
        """
        try:
            self.model.eval()
            M, N = 64, 128
            k_max, l_max, k_p, l_p = 10, 25, 32, 64
            x_p = float(np.sqrt(1071.0))
            const = np.array([1+1j, 1-1j, -1+1j, -1-1j], dtype=np.complex64) / np.sqrt(2)

            # 数据区域掩码（排除导频保护区）
            guard = np.zeros((M, N), dtype=bool)
            for dk in range(-2*k_max, 2*k_max+1):
                for dl in range(-l_max, l_max+1):
                    guard[(k_p+dk)%M, (l_p+dl)%N] = True
            data_mask = ~guard
            data_kl = np.argwhere(data_mask)  # [n_data, 2]
            n_data = len(data_kl)

            snr_list = [0, 3, 5, 8, 10]
            ber_est  = {s: [] for s in snr_list}
            ber_ls   = {s: [] for s in snr_list}
            nmse_est = {s: [] for s in snr_list}
            nmse_ls  = {s: [] for s in snr_list}

            # 分层采样：每个SNR各取num_per_snr个样本，保证5个SNR均有数据
            num_per_snr = max(num_samples // len(snr_list), 8)
            snr_buckets = {s: [] for s in snr_list}  # snr -> list of (H_t, H_e, H_l, snr_db)
            for h_ls_off, h_clean, labels in self.val_loader:
                if all(len(v) >= num_per_snr for v in snr_buckets.values()):
                    break
                h_ls_gpu    = h_ls_off.to(self.device)
                h_clean_gpu = h_clean.to(self.device)
                h_est_gpu   = self.model(h_ls_gpu)
                H_t_all = torch.complex(h_clean_gpu[:,0], h_clean_gpu[:,1]).cpu().numpy()
                H_e_all = torch.complex(h_est_gpu[:,0],   h_est_gpu[:,1]).cpu().numpy()
                H_l_all = torch.complex(h_ls_gpu[:,0],    h_ls_gpu[:,1]).cpu().numpy()
                for i in range(H_t_all.shape[0]):
                    snr_db  = float(labels[i, 2])
                    snr_key = min(snr_list, key=lambda x: abs(x - snr_db))
                    if len(snr_buckets[snr_key]) < num_per_snr:
                        snr_buckets[snr_key].append((H_t_all[i], H_e_all[i], H_l_all[i], snr_db))

            count = 0
            for snr_key, samples in snr_buckets.items():
                for (H_t, H_e, H_l, snr_db) in samples:
                    count += 1
                    snr_key_used = snr_key
                    noise_var = 10 ** (-snr_db / 10)
                    ns = float(np.sqrt(noise_var / 2))

                    n_rx, n_tx = H_t.shape[0], H_t.shape[1]

                    # NMSE（全图）
                    pwr = np.mean(np.abs(H_t)**2) + 1e-10
                    nmse_est[snr_key_used].append(np.mean(np.abs(H_e - H_t)**2) / pwr)
                    nmse_ls[snr_key_used].append(np.mean(np.abs(H_l - H_t)**2) / pwr)

                    # BER: SIMO-MRC QPSK, TX0→all RX, OTFS DD域per-bin模型
                    tx_idx = np.random.randint(0, 4, n_data).astype(np.int32)
                    tx_sym = const[tx_idx]

                    X = np.zeros((M, N), dtype=np.complex64)
                    X[k_p, l_p] = x_p
                    X[data_kl[:,0], data_kl[:,1]] = tx_sym
                    X_fft = np.fft.fft2(X)

                    # 模拟接收信号 (TX0)
                    Y = np.zeros((n_rx, M, N), dtype=np.complex64)
                    for rx in range(n_rx):
                        Y[rx] = np.fft.ifft2(np.fft.fft2(H_t[rx, 0]) * X_fft)
                    Y += (np.random.randn(n_rx,M,N)+1j*np.random.randn(n_rx,M,N)).astype(np.complex64)*ns

                    # 提取数据位置并做MRC均衡
                    dk_, dl_ = data_kl[:,0], data_kl[:,1]
                    y_d   = Y[:, dk_, dl_].T       # [n_data, n_rx]
                    h_e_d = H_e[:, 0, dk_, dl_].T  # [n_data, n_rx]
                    h_l_d = H_l[:, 0, dk_, dl_].T

                    x_hat_e = np.sum(np.conj(h_e_d)*y_d,axis=1) / (np.sum(np.abs(h_e_d)**2,axis=1)+noise_var+1e-12)
                    x_hat_l = np.sum(np.conj(h_l_d)*y_d,axis=1) / (np.sum(np.abs(h_l_d)**2,axis=1)+noise_var+1e-12)

                    dec_e = np.argmin(np.abs(x_hat_e[:,None]-const[None,:]),axis=1)
                    dec_l = np.argmin(np.abs(x_hat_l[:,None]-const[None,:]),axis=1)
                    ber_est[snr_key_used].append(float(np.mean(dec_e != tx_idx)))
                    ber_ls[snr_key_used].append(float(np.mean(dec_l != tx_idx)))

            sep = '=' * 70
            lines = [f"\n{sep}",
                     f"[Epoch {self.epoch+1}] NMSE+BER快速评估 ({count}样本, val集, SIMO-MRC QPSK)",
                     f"{'SNR':>5} | {'NMSE_Est':>10} | {'NMSE_LS':>9} | {'增益':>7} | {'BER_Est':>9} | {'BER_LS':>9}"]
            for s in snr_list:
                if not nmse_est[s]:
                    continue
                n_e = 10*np.log10(np.mean(nmse_est[s]) + 1e-10)
                n_l = 10*np.log10(np.mean(nmse_ls[s])  + 1e-10)
                b_e = np.mean(ber_est[s]) if ber_est[s] else float('nan')
                b_l = np.mean(ber_ls[s])  if ber_ls[s]  else float('nan')
                lines.append(f"{s:>3}dB | {n_e:>+9.2f}dB | {n_l:>+8.2f}dB | {n_l-n_e:>+6.2f}dB | {b_e:>9.4f} | {b_l:>9.4f}")
            lines.append(sep)
            print('\n'.join(lines))
            import sys; sys.stdout.flush()
        except Exception as ex:
            print(f"\n[警告] quick_nmse_ber_eval失败: {ex}")
        finally:
            self.model.train()

    def train(self, epochs: int, early_stop_patience: int = 20):
        """完整训练流程"""
        no_improve_count = 0
        
        print(f"\n{'='*60}")
        print(f"开始训练")
        print(f"{'='*60}")
        print(f"模型参数量: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"训练集大小: {len(self.train_loader.dataset)}")
        print(f"验证集大小: {len(self.val_loader.dataset)}")
        print(f"Epochs: {epochs}")
        print(f"Learning rate: {self.config['learning_rate']}")
        print(f"{'='*60}\n")
        
        for epoch in range(self.epoch, epochs):
            self.epoch = epoch
            
            # 训练
            train_loss = self.train_epoch()
            
            # 验证
            val_metrics = self.validate()
            val_loss = val_metrics['val_loss']
            val_nmse = val_metrics['val_nmse_db']
            
            # 更新学习率
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_nmse_db'].append(val_nmse)
            self.history['lr'].append(current_lr)
            
            # 检查是否是最佳模型
            is_best = val_nmse < self.best_nmse
            if is_best:
                self.best_nmse = val_nmse
                self.best_val_loss = val_loss
                no_improve_count = 0
            else:
                no_improve_count += 1
            
            # 打印进度
            print(f"Epoch {epoch+1}/{epochs} | "
                  f"Train Loss: {train_loss:.6f} | "
                  f"Val Loss: {val_loss:.6f} | "
                  f"Val NMSE: {val_nmse:.4f} dB | "
                  f"LR: {current_lr:.2e} | "
                  f"{'★ Best' if is_best else ''}")
            
            # 每5轮保存一次检查点（节省磁盘空间）
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(f'epoch_{epoch+1}.pth')

            # 最佳模型始终保存
            if is_best:
                self.save_checkpoint('best_model.pth', is_best=True)

            # 每5轮进行一次NMSE+BER快速推理评估
            if (epoch + 1) % 5 == 0:
                self.quick_nmse_ber_eval(num_samples=40)

            # 早停
            if no_improve_count >= early_stop_patience:
                print(f"\n早停: {early_stop_patience} epochs 无改进")
                break
        
        # 保存最终模型
        self.save_checkpoint('final_model.pth')
        
        # 保存训练历史
        history_path = os.path.join(self.output_dir, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        # 绘制训练曲线
        plot_training_curves(self.history, self.output_dir, self.config.get('model_name', 'Model'))
        
        print(f"\n{'='*60}")
        print(f"训练完成!")
        print(f"最佳验证NMSE: {self.best_nmse:.4f} dB")
        print(f"模型保存至: {self.output_dir}")
        print(f"{'='*60}")


def create_model(model_name: str, config: Dict) -> nn.Module:
    """创建模型"""
    if model_name.lower() == 'channelnet':
        return ChannelNet(
            in_channels=2,
            out_channels=2,
            dncnn_features=config.get('dncnn_features', 64),
            dncnn_depth=config.get('dncnn_depth', 17),
            use_srcnn=config.get('use_srcnn', False)
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


def main():
    parser = argparse.ArgumentParser(description='深度学习基线模型训练')
    
    # 模型选择
    parser.add_argument('--model', type=str, default='ChannelNet',
                       choices=['ChannelNet'],
                       help='模型名称')
    
    # 数据
    parser.add_argument('--data_dir', type=str, default='../../data/multiclass',
                       help='数据根目录')
    parser.add_argument('--test_split', type=str, default='test_seen',
                       choices=['test_seen', 'test_unseen'],
                       help='测试集类型: test_seen(已见场景) 或 test_unseen(未见场景)')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='批次大小')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='数据加载线程数')
    
    # 训练
    parser.add_argument('--epochs', type=int, default=100,
                       help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='学习率 (归一化数据后建议1e-3)')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='权重衰减 (增大以减少过拟合)')
    parser.add_argument('--early_stop', type=int, default=10,
                       help='早停耐心值')
    
    # 模型配置
    parser.add_argument('--n_resblocks', type=int, default=8,
                       help='残差块数量')
    parser.add_argument('--n_feats', type=int, default=64,
                       help='特征通道数')
    parser.add_argument('--res_scale', type=float, default=1.0,
                       help='残差缩放因子')
    parser.add_argument('--dncnn_depth', type=int, default=17,
                       help='ChannelNet DnCNN深度')
    
    
    # 在线噪声
    parser.add_argument('--online_noise', action='store_true',
                       help='训练时使用在线生成噪声（每次不同，防止记忆噪声模式）')
    
    # 输入增强（防止记忆信道空间模式）
    parser.add_argument('--augment', action='store_true',
                       help='启用输入增强 (Mixup + SNR抖动 + Patch遮挡)')
    parser.add_argument('--mixup_alpha', type=float, default=0.4,
                       help='Mixup Beta分布参数 (越小混合越弱, 默认0.4)')
    parser.add_argument('--snr_jitter', type=float, default=2.0,
                       help='SNR抖动范围 (dB, 默认±2.0)')
    parser.add_argument('--mask_ratio', type=float, default=0.15,
                       help='随机patch遮挡比例 (默认0.15)')
    
    # 设备
    parser.add_argument('--device', type=str, default='cuda',
                       help='计算设备')
    parser.add_argument('--gpu_id', type=int, default=0,
                       help='GPU编号')
    
    # 输出
    parser.add_argument('--output_dir', type=str, default=None,
                       help='输出目录')
    
    # 恢复训练
    parser.add_argument('--resume', type=str, default=None,
                       help='恢复训练的检查点路径')
    
    args = parser.parse_args()
    
    # 设置GPU
    if args.device == 'cuda' and torch.cuda.is_available():
        torch.cuda.set_device(args.gpu_id)
        args.device = f'cuda:{args.gpu_id}'  # 指定具体GPU
        print(f"使用 GPU {args.gpu_id}: {torch.cuda.get_device_name(args.gpu_id)}")
    else:
        args.device = 'cpu'
        print("使用 CPU")
    
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    # 设置输出目录 (模型保存在 data/models/baseline_{model}/)
    if args.output_dir is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        args.output_dir = os.path.join(base_dir, '..', 'data', 'models', f'baseline_{args.model.lower()}')
    
    # 模型配置
    model_config = {
        'model_name': args.model.upper(),
        'n_resblocks': args.n_resblocks,
        'n_feats': args.n_feats,
        'res_scale': args.res_scale,
        'dncnn_features': args.n_feats,
        'dncnn_depth': args.dncnn_depth,
        'use_srcnn': False
    }
    
    # 训练配置
    train_config = {
        'learning_rate': args.lr,
        'weight_decay': args.weight_decay,
        'epochs': args.epochs,
        'save_every': 5,
        'betas': (0.9, 0.999),
        'scheduler': 'cosine',
        'min_lr': 1e-6
    }
    
    # 创建数据加载器（使用预划分的数据集）
    train_loader, val_loader, test_loader = create_dataloaders(
        args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        test_split=args.test_split
    )
    
    # 创建模型
    model = create_model(args.model, model_config)
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=train_config,
        output_dir=args.output_dir,
        device=args.device,
        model_config=model_config,
        online_noise=args.online_noise,
        augment=args.augment,
        mixup_alpha=args.mixup_alpha,
        snr_jitter=args.snr_jitter,
        mask_ratio=args.mask_ratio
    )
    
    if args.online_noise:
        print("\n✓ 在线噪声训练已启用：每次训练生成不同随机噪声")
    if args.augment:
        print(f"✓ 输入增强已启用: Mixup(alpha={args.mixup_alpha}) + SNR抖动(±{args.snr_jitter}dB) + Patch遮挡({args.mask_ratio*100:.0f}%)")
        print("  目的：防止模型记忆信道空间模式，仅学习去噪能力")
    
    # 恢复训练
    if args.resume:
        print(f"从检查点恢复: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    # 开始训练
    trainer.train(
        epochs=args.epochs,
        early_stop_patience=args.early_stop
    )


if __name__ == '__main__':
    main()
