#!/usr/bin/env python3
"""
工具函数模块
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional
import os

def complex_to_real_tensor(x: torch.Tensor) -> torch.Tensor:
    """
    将复数张量转换为实数张量（实部和虚部堆叠）
    
    Args:
        x: 复数张量 [..., H, W]
    
    Returns:
        实数张量 [..., 2, H, W] (通道0=实部, 通道1=虚部)
    """
    real = x.real.unsqueeze(-3)
    imag = x.imag.unsqueeze(-3)
    return torch.cat([real, imag], dim=-3)


def real_to_complex_tensor(x: torch.Tensor) -> torch.Tensor:
    """
    将实数张量转换回复数张量
    
    Args:
        x: 实数张量 [..., 2, H, W]
    
    Returns:
        复数张量 [..., H, W]
    """
    real = x[..., 0, :, :]
    imag = x[..., 1, :, :]
    return real + 1j * imag


def compute_complex_mse(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """计算复数MSE"""
    return torch.mean(torch.abs(x - y) ** 2)


def compute_nmse(x_est: torch.Tensor, x_true: torch.Tensor) -> torch.Tensor:
    """
    计算NMSE
    
    Args:
        x_est: 估计值 [batch, ...]
        x_true: 真实值 [batch, ...]
    
    Returns:
        nmse: [batch]
    """
    mse = torch.mean(torch.abs(x_est - x_true) ** 2, dim=tuple(range(1, x_est.ndim)))
    power = torch.mean(torch.abs(x_true) ** 2, dim=tuple(range(1, x_true.ndim)))
    nmse = mse / (power + 1e-10)
    return nmse


def compute_nmse_db(x_est: torch.Tensor, x_true: torch.Tensor) -> torch.Tensor:
    """计算NMSE(dB)"""
    nmse = compute_nmse(x_est, x_true)
    return 10 * torch.log10(nmse + 1e-10)


def snr_db_to_linear(snr_db: float) -> float:
    """SNR从dB转换为线性"""
    return 10 ** (snr_db / 10)


def snr_linear_to_db(snr_linear: float) -> float:
    """SNR从线性转换为dB"""
    return 10 * np.log10(snr_linear)


class MetricTracker:
    """指标跟踪器"""
    
    def __init__(self):
        self.metrics = {}
    
    def update(self, **kwargs):
        """更新指标"""
        for key, value in kwargs.items():
            if key not in self.metrics:
                self.metrics[key] = []
            self.metrics[key].append(value)
    
    def get_average(self, key: str) -> float:
        """获取平均值"""
        if key in self.metrics:
            return np.mean(self.metrics[key])
        return 0.0
    
    def reset(self):
        """重置"""
        self.metrics = {}
    
    def summary(self) -> dict:
        """获取摘要"""
        return {key: np.mean(values) for key, values in self.metrics.items()}


def plot_channel_comparison(H_true: np.ndarray, H_est: np.ndarray, 
                            H_init: Optional[np.ndarray] = None,
                            save_path: Optional[str] = None):
    """
    绘制信道对比图
    
    Args:
        H_true: 真实信道 [n_doppler, n_delay]
        H_est: 估计信道 [n_doppler, n_delay]
        H_init: 初始估计 [n_doppler, n_delay] (可选)
        save_path: 保存路径
    """
    n_plots = 3 if H_init is not None else 2
    fig, axes = plt.subplots(1, n_plots + 1, figsize=(5*(n_plots+1), 4))
    
    idx = 0
    
    # 真实信道
    im = axes[idx].imshow(np.abs(H_true), cmap='viridis', aspect='auto')
    axes[idx].set_title('True Channel', fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('Delay Bins')
    axes[idx].set_ylabel('Doppler Bins')
    plt.colorbar(im, ax=axes[idx])
    idx += 1
    
    # 初始估计（如果有）
    if H_init is not None:
        im = axes[idx].imshow(np.abs(H_init), cmap='viridis', aspect='auto')
        axes[idx].set_title('Initial Estimate (LS)', fontsize=12, fontweight='bold')
        axes[idx].set_xlabel('Delay Bins')
        axes[idx].set_ylabel('Doppler Bins')
        plt.colorbar(im, ax=axes[idx])
        idx += 1
    
    # 扩散模型估计
    im = axes[idx].imshow(np.abs(H_est), cmap='viridis', aspect='auto')
    axes[idx].set_title('Diffusion Model Estimate', fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('Delay Bins')
    axes[idx].set_ylabel('Doppler Bins')
    plt.colorbar(im, ax=axes[idx])
    idx += 1
    
    # 误差图
    error = np.abs(H_true - H_est)
    im = axes[idx].imshow(error, cmap='hot', aspect='auto')
    axes[idx].set_title('Estimation Error', fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('Delay Bins')
    axes[idx].set_ylabel('Doppler Bins')
    plt.colorbar(im, ax=axes[idx])
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ 图表已保存: {save_path}")
    else:
        plt.show()
    
    plt.close()


def save_numpy_results(results: dict, save_dir: str, prefix: str = 'results'):
    """保存numpy结果"""
    os.makedirs(save_dir, exist_ok=True)
    for key, value in results.items():
        if isinstance(value, (np.ndarray, torch.Tensor)):
            if isinstance(value, torch.Tensor):
                value = value.cpu().numpy()
            save_path = os.path.join(save_dir, f'{prefix}_{key}.npy')
            np.save(save_path, value)
            print(f"✓ 已保存: {save_path}")


def load_checkpoint(model: torch.nn.Module, checkpoint_path: str, 
                   device: str = 'cpu') -> dict:
    """加载模型检查点"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✓ 已加载检查点: {checkpoint_path}")
    return checkpoint


def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    """统计模型参数"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def set_seed(seed: int = 42):
    """设置随机种子"""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


if __name__ == "__main__":
    # 测试工具函数
    print("测试工具函数...")
    
    # 测试复数转换
    x_complex = torch.randn(2, 4, 4, 64, 128, dtype=torch.cfloat)
    x_real = complex_to_real_tensor(x_complex)
    x_recovered = real_to_complex_tensor(x_real)
    
    print(f"复数张量形状: {x_complex.shape}")
    print(f"实数张量形状: {x_real.shape}")
    print(f"恢复后形状: {x_recovered.shape}")
    print(f"转换误差: {torch.max(torch.abs(x_complex - x_recovered))}")
    
    # 测试NMSE计算
    x_true = torch.randn(4, 64, 128, dtype=torch.cfloat)
    x_est = x_true + torch.randn_like(x_true) * 0.1
    nmse = compute_nmse_db(x_est, x_true)
    print(f"\nNMSE (dB): {nmse.mean():.2f}")
    
    print("\n✓ 工具函数测试完成！")
