#!/usr/bin/env python3
"""
OTFS信道估计基线模型

包含:
1. LS估计 - 直接使用预计算的H_ls作为估计结果
2. MMSE估计 - 基于LS估计的线性MMSE优化

数据格式 (DeepMIMO):
- channels_clean.npy: [300000, 4, 4, 64, 128] complex64 - 干净信道(Ground Truth)
- H_noisy.npy: [300000, 8, 4, 64, 128] float32 - 带噪信道(实部+虚部拼接)
- labels.npy: [300000, 3] - [class_id, speed_kmh, snr_dB]

数据参数:
- 60类 (5个SNR × 12个速度)
- SNR: 0, 3, 5, 8, 10 dB
- 速度: 10-120 km/h
"""

import numpy as np
import torch
from typing import Tuple, Optional, Dict
from abc import ABC, abstractmethod


class BaselineEstimator(ABC):
    """基线估计器基类"""
    
    def __init__(self, name: str):
        self.name = name
    
    @abstractmethod
    def estimate(self, H_ls: torch.Tensor, snr_db: Optional[float] = None) -> torch.Tensor:
        """
        信道估计
        
        Args:
            H_ls: LS估计 [batch, n_rx, n_tx, n_doppler, n_delay] complex
            snr_db: 信噪比(dB)，某些方法需要
            
        Returns:
            H_est: 估计信道 [batch, n_rx, n_tx, n_doppler, n_delay] complex
        """
        pass
    
    def __repr__(self):
        return f"{self.__class__.__name__}(name='{self.name}')"


class LSEstimator(BaselineEstimator):
    """
    LS估计器 (Least Squares)
    
    最简单的信道估计方法，直接使用预计算的LS估计作为结果。
    这是最基础的基线，所有其他方法都应该优于它。
    
    原理: H_ls = Y / X_pilot (在导频位置)
    """
    
    def __init__(self):
        super().__init__(name="LS")
    
    def estimate(self, H_ls: torch.Tensor, snr_db: Optional[float] = None) -> torch.Tensor:
        """
        LS估计 - 直接返回预计算的LS结果
        
        Args:
            H_ls: 预计算的LS估计 [batch, n_rx, n_tx, n_doppler, n_delay]
            snr_db: 未使用
            
        Returns:
            H_est: LS估计结果（原样返回）
        """
        return H_ls


class MMSEEstimator(BaselineEstimator):
    """
    MMSE估计器 (Minimum Mean Square Error)
    
    基于LS估计进行线性MMSE优化，利用信道统计特性降低噪声。
    
    原理: H_mmse = R_HH @ (R_HH + σ²I)^(-1) @ H_ls
    
    简化实现: 使用Wiener滤波近似
    H_mmse = H_ls * SNR / (SNR + 1)
    
    这等效于假设信道自相关矩阵R_HH = I的情况。
    """
    
    def __init__(self, use_spatial_correlation: bool = False):
        """
        Args:
            use_spatial_correlation: 是否使用空间相关性（更复杂但更准确）
        """
        super().__init__(name="MMSE")
        self.use_spatial_correlation = use_spatial_correlation
    
    def estimate(self, H_ls: torch.Tensor, snr_db: Optional[float] = None) -> torch.Tensor:
        """
        MMSE估计
        
        Args:
            H_ls: LS估计 [batch, n_rx, n_tx, n_doppler, n_delay]
            snr_db: 信噪比(dB)，用于计算MMSE权重
            
        Returns:
            H_est: MMSE估计结果
        """
        if snr_db is None:
            snr_db = 10.0  # 默认SNR
        
        # 转换SNR到线性
        snr_linear = 10 ** (snr_db / 10)
        
        # Wiener滤波系数
        # MMSE权重 = SNR / (SNR + 1) = 信号功率 / (信号功率 + 噪声功率)
        mmse_weight = snr_linear / (snr_linear + 1)
        
        # 应用MMSE滤波
        H_mmse = H_ls * mmse_weight
        
        return H_mmse


class InterpolationMMSEEstimator(BaselineEstimator):
    """
    增强MMSE估计器 - 带时延-多普勒域插值
    
    在时延-多普勒域进行2D低通滤波，利用信道的稀疏性。
    OTFS信道在时延-多普勒域通常是稀疏的（只有少数路径）。
    """
    
    def __init__(self, filter_size: Tuple[int, int] = (3, 3)):
        """
        Args:
            filter_size: 2D滤波器大小 (doppler, delay)
        """
        super().__init__(name="MMSE-Interp")
        self.filter_size = filter_size
    
    def estimate(self, H_ls: torch.Tensor, snr_db: Optional[float] = None) -> torch.Tensor:
        """
        带插值的MMSE估计
        
        Args:
            H_ls: LS估计 [batch, n_rx, n_tx, n_doppler, n_delay]
            snr_db: 信噪比(dB)
            
        Returns:
            H_est: MMSE估计结果
        """
        if snr_db is None:
            snr_db = 10.0
        
        # 先做基础MMSE
        snr_linear = 10 ** (snr_db / 10)
        mmse_weight = snr_linear / (snr_linear + 1)
        H_mmse = H_ls * mmse_weight
        
        # 在时延-多普勒域进行2D平滑滤波
        # 使用均值滤波近似低通滤波
        batch, n_rx, n_tx, n_doppler, n_delay = H_mmse.shape
        
        # 重塑为2D卷积格式: [batch*n_rx*n_tx, 1, n_doppler, n_delay]
        H_flat_real = H_mmse.real.reshape(-1, 1, n_doppler, n_delay)
        H_flat_imag = H_mmse.imag.reshape(-1, 1, n_doppler, n_delay)
        
        # 创建平滑滤波器
        kd, kn = self.filter_size
        kernel = torch.ones(1, 1, kd, kn, device=H_ls.device, dtype=H_ls.real.dtype)
        kernel = kernel / (kd * kn)
        
        # 应用滤波（带padding保持尺寸）
        pad_d, pad_n = kd // 2, kn // 2
        H_smooth_real = torch.nn.functional.conv2d(H_flat_real, kernel, padding=(pad_d, pad_n))
        H_smooth_imag = torch.nn.functional.conv2d(H_flat_imag, kernel, padding=(pad_d, pad_n))
        
        # 重塑回原始形状
        H_smooth_real = H_smooth_real.reshape(batch, n_rx, n_tx, n_doppler, n_delay)
        H_smooth_imag = H_smooth_imag.reshape(batch, n_rx, n_tx, n_doppler, n_delay)
        
        H_est = torch.complex(H_smooth_real, H_smooth_imag)
        
        return H_est


def compute_nmse(H_est: torch.Tensor, H_true: torch.Tensor) -> torch.Tensor:
    """
    计算归一化均方误差(NMSE)
    
    NMSE = E[|H_est - H_true|²] / E[|H_true|²]
    
    Args:
        H_est: 估计信道 [batch, n_rx, n_tx, n_doppler, n_delay]
        H_true: 真实信道 [batch, n_rx, n_tx, n_doppler, n_delay]
        
    Returns:
        nmse: NMSE值 [batch]
    """
    # 计算MSE
    mse = torch.mean(torch.abs(H_est - H_true)**2, dim=(1, 2, 3, 4))
    
    # 计算信道能量
    H_power = torch.mean(torch.abs(H_true)**2, dim=(1, 2, 3, 4))
    
    # NMSE
    nmse = mse / (H_power + 1e-10)
    
    return nmse


def compute_nmse_db(H_est: torch.Tensor, H_true: torch.Tensor) -> torch.Tensor:
    """
    计算NMSE(dB)
    
    Args:
        H_est: 估计信道
        H_true: 真实信道
        
    Returns:
        nmse_db: NMSE(dB)
    """
    nmse_linear = compute_nmse(H_est, H_true)
    nmse_db = 10 * torch.log10(nmse_linear + 1e-10)
    return nmse_db


def compute_cosine_similarity(H_est: torch.Tensor, H_true: torch.Tensor) -> torch.Tensor:
    """
    计算余弦相似度
    
    Args:
        H_est: 估计信道
        H_true: 真实信道
        
    Returns:
        cos_sim: 余弦相似度 [batch]
    """
    # 展平每个样本
    H_est_flat = H_est.reshape(H_est.shape[0], -1)
    H_true_flat = H_true.reshape(H_true.shape[0], -1)
    
    # 计算内积
    inner_prod = torch.sum(H_est_flat.conj() * H_true_flat, dim=1)
    
    # 计算范数
    norm_est = torch.norm(H_est_flat, dim=1)
    norm_true = torch.norm(H_true_flat, dim=1)
    
    # 余弦相似度
    cos_sim = torch.abs(inner_prod) / (norm_est * norm_true + 1e-10)
    
    return cos_sim


class Raviteja2019Estimator(BaselineEstimator):
    """
    OTFS 嵌入式导频阈值检测信道估计 (Raviteja et al., IEEE TVT 2019)

    原理：DD 域信道是稀疏的。在 LS 估计基础上，用硬阈值
    (3σ) 滤除噪声 bin，仅保留有实际路径能量的 DD bin。
    """

    def __init__(self, threshold_sigma: float = 3.0):
        super().__init__(name="Raviteja2019")
        self.threshold_sigma = threshold_sigma

    def estimate(self, H_ls: torch.Tensor, snr_db: Optional[float] = None) -> torch.Tensor:
        if snr_db is None:
            snr_db = 10.0

        snr_linear = 10.0 ** (snr_db / 10.0)
        noise_std = (1.0 / max(snr_linear, 1e-10)) ** 0.5
        threshold = self.threshold_sigma * noise_std

        mask = torch.abs(H_ls) >= threshold
        return H_ls * mask.float()


# 测试代码
if __name__ == "__main__":
    print("\n" + "="*80)
    print("基线模型测试")
    print("="*80)
    
    # 创建测试数据
    batch_size = 4
    n_rx, n_tx = 4, 4
    n_doppler, n_delay = 64, 128
    
    # 生成干净信道
    H_true = torch.randn(batch_size, n_rx, n_tx, n_doppler, n_delay, dtype=torch.cfloat)
    H_true = H_true / torch.sqrt(torch.mean(torch.abs(H_true)**2))
    
    # 模拟LS估计（添加噪声）
    snr_db = 10.0
    snr_linear = 10 ** (snr_db / 10)
    noise_power = 1.0 / snr_linear
    noise = torch.randn_like(H_true) * np.sqrt(noise_power / 2)
    H_ls = H_true + noise
    
    print(f"\n测试参数:")
    print(f"  形状: {H_true.shape}")
    print(f"  SNR: {snr_db} dB")
    
    # 测试各估计器
    estimators = [
        LSEstimator(),
        MMSEEstimator(),
        InterpolationMMSEEstimator(filter_size=(3, 3))
    ]
    
    print("\n估计器性能:")
    for est in estimators:
        H_est = est.estimate(H_ls, snr_db)
        nmse = compute_nmse_db(H_est, H_true)
        print(f"  {est.name}: NMSE = {torch.mean(nmse):.2f} dB")
    
    print("\n✓ 基线模型测试完成！")
