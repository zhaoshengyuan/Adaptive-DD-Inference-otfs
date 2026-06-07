#!/usr/bin/env python3
"""
OTFS导频图案生成模块 — 标准OTFS Embedded Pilot + Guard Interval

实现标准OTFS嵌入式导频方案 (Raviteja et al., "Embedded Pilot-Aided Channel
Estimation for OTFS in Delay-Doppler Channel," IEEE TVT, 2019):
- 单脉冲导频放置于DD网格的指定位置 (k_p, l_p)
- 周围设置保护区间 (guard interval)，尺寸由信道最大扩展 k_max, l_max 决定
- 数据符号填充在保护区间之外的区域

LS估计直接从guard region读取信道脉冲响应，无需插值。
"""

import numpy as np
import torch
from typing import Tuple, Optional

class OTFSPilotGenerator:
    """OTFS嵌入式导频生成器（标准方案）"""
    
    def __init__(self, n_doppler: int = 64, n_delay: int = 128,
                 pattern: str = 'embedded',
                 pilot_power: float = 1071.0,
                 k_max: int = 10, l_max: int = 25,
                 pilot_position: Tuple[int, int] = (32, 64),
                 # 以下参数保留向后兼容，不再使用
                 density: float = 0.25):
        """
        Args:
            n_doppler: 多普勒维度 (M)
            n_delay: 时延维度 (N)
            pattern: 导频图案类型，'embedded' (标准OTFS)
            pilot_power: 导频功率
            k_max: 信道最大多普勒扩展（整数index）
            l_max: 信道最大时延扩展（整数index）
            pilot_position: 导频脉冲位置 (k_p, l_p)
            density: 已废弃，保留向后兼容
        """
        self.n_doppler = n_doppler
        self.n_delay = n_delay
        self.pattern = pattern
        self.pilot_power = pilot_power
        self.k_max = k_max
        self.l_max = l_max
        self.pilot_position = tuple(pilot_position)
        
        # 生成三区域掩码：pilot / guard / data
        self.pilot_mask, self.guard_mask, self.data_mask = self._generate_masks()
        self.pilot_positions = np.argwhere(self.pilot_mask > 0)
        self.num_pilots = int(np.sum(self.pilot_mask))
        
        # guard区域大小（含pilot本身）
        guard_size = int(np.sum(self.guard_mask))
        data_size = int(np.sum(self.data_mask))
        total = n_doppler * n_delay
        
        print(f"导频图案: {pattern} (Embedded Pilot + Guard Interval)")
        print(f"导频位置: ({self.pilot_position[0]}, {self.pilot_position[1]})")
        print(f"信道扩展: k_max={k_max}, l_max={l_max}")
        print(f"Guard区域: ({4*k_max+1}) × ({2*l_max+1}) = {guard_size} bins ({guard_size/total:.2%})")
        print(f"数据区域: {data_size} bins ({data_size/total:.2%})")
    
    def _generate_masks(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        生成标准OTFS嵌入式导频的三区域掩码
        
        Returns:
            pilot_mask: [M, N] 导频位置为1，其余为0
            guard_mask: [M, N] guard+pilot区域为1，其余为0
            data_mask: [M, N] 数据区域为1，其余为0
        """
        M, N = self.n_doppler, self.n_delay
        pilot_mask = np.zeros((M, N), dtype=np.float64)
        guard_mask = np.zeros((M, N), dtype=np.float64)
        
        k_p, l_p = self.pilot_position
        
        # 导频位置（单脉冲）
        pilot_mask[k_p, l_p] = 1.0
        
        # Guard区域: Doppler维±2*k_max, Delay维±l_max（标准双边对称设计）
        # 开销: (4*k_max+1)×(2*l_max+1) / (M*N) = 41×51/8192 = 25.5%
        for dk in range(-2*self.k_max, 2*self.k_max + 1):
            for dl in range(-self.l_max, self.l_max + 1):
                k = (k_p + dk) % M
                l = (l_p + dl) % N
                guard_mask[k, l] = 1.0
        
        # 数据区域 = 全网格 - guard区域（guard已包含pilot）
        data_mask = 1.0 - guard_mask
        
        return pilot_mask, guard_mask, data_mask
    
    def generate_pilot_symbols(self, batch_size: int,
                              device: str = 'cpu') -> torch.Tensor:
        """
        生成导频符号（单脉冲，已知恒定值）
        
        标准OTFS embedded pilot使用单个已知脉冲 x_p = sqrt(E_p)，
        而非OFDM式的随机QPSK导频。
        
        Args:
            batch_size: 批量大小
            device: 设备
            
        Returns:
            pilot_symbols: [batch_size, n_doppler, n_delay] 复数导频符号
        """
        pilots = torch.zeros(batch_size, self.n_doppler, self.n_delay,
                           dtype=torch.cfloat, device=device)
        
        k_p, l_p = self.pilot_position
        # 单脉冲导频：实数值 sqrt(pilot_power)
        pilots[:, k_p, l_p] = np.sqrt(self.pilot_power) + 0j
        
        return pilots
    
    def get_pilot_mask(self, device: str = 'cpu') -> torch.Tensor:
        """获取导频掩码"""
        return torch.from_numpy(self.pilot_mask).to(device)
    
    def get_guard_mask(self, device: str = 'cpu') -> torch.Tensor:
        """获取guard区域掩码（含pilot）"""
        return torch.from_numpy(self.guard_mask).to(device)
    
    def get_data_mask(self, device: str = 'cpu') -> torch.Tensor:
        """获取数据掩码"""
        return torch.from_numpy(self.data_mask).to(device)
    
    def visualize_pattern(self, save_path: Optional[str] = None):
        """可视化导频图案（三区域：pilot/guard/data）"""
        import matplotlib.pyplot as plt
        
        # 构建可视化矩阵: 0=data, 1=guard, 2=pilot
        vis = np.zeros((self.n_doppler, self.n_delay))
        vis[self.guard_mask > 0] = 1
        vis[self.pilot_mask > 0] = 2
        
        fig, ax = plt.subplots(figsize=(12, 6))
        im = ax.imshow(vis, cmap='RdYlBu_r', aspect='auto',
                      extent=[0, self.n_delay, self.n_doppler, 0],
                      vmin=0, vmax=2)
        ax.set_xlabel('Delay Bins (N)', fontsize=12)
        ax.set_ylabel('Doppler Bins (M)', fontsize=12)
        
        guard_size = int(np.sum(self.guard_mask))
        total = self.n_doppler * self.n_delay
        ax.set_title(f'OTFS Embedded Pilot Pattern '
                    f'(Guard={guard_size}/{total}={guard_size/total:.2%})',
                    fontsize=14, fontweight='bold')
        
        cbar = plt.colorbar(im, ax=ax, ticks=[0, 1, 2])
        cbar.ax.set_yticklabels(['Data', 'Guard', 'Pilot'])
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Pilot pattern saved: {save_path}")
        else:
            plt.show()
        plt.close()


class PilotEstimator:
    """基于嵌入式导频的信道估计器（标准OTFS方案）"""
    
    def __init__(self, pilot_generator: OTFSPilotGenerator):
        self.pilot_gen = pilot_generator
    
    def ls_estimation(self, Y: torch.Tensor, X_pilot: torch.Tensor) -> torch.Tensor:
        """
        标准OTFS Embedded Pilot LS信道估计 (Raviteja 2019)
        
        原理：发射端在(k_p, l_p)放置脉冲导频x_p，经DD域2D周期卷积后，
        guard区域内的接收信号即为信道脉冲响应的直接观测：
            Y[(k_p+k')%M, (l_p+l')%N] = h(k', l') * x_p + noise
        
        因此直接从guard区域读取：
            h_est(k', l') = Y[(k_p+k')%M, (l_p+l')%N] / x_p
        
        无需插值！guard区域直接给出DD域信道的完整稀疏表示。
        超出guard区域的信道分量假设为0（信道扩展有限）。
        
        Args:
            Y: 接收信号 [batch, n_rx, n_tx, n_doppler, n_delay]
            X_pilot: 导频符号 [batch, n_doppler, n_delay]
            
        Returns:
            H_est: 估计的信道 [batch, n_rx, n_tx, n_doppler, n_delay]
        """
        batch_size, n_rx, n_tx, M, N = Y.shape
        H_est = torch.zeros_like(Y)
        
        k_p, l_p = self.pilot_gen.pilot_position
        k_max = self.pilot_gen.k_max
        l_max = self.pilot_gen.l_max
        
        # 导频符号值 [batch]
        x_p = X_pilot[:, k_p, l_p]  # [batch]
        x_p_inv = 1.0 / (x_p.view(batch_size, 1, 1) + 1e-8)  # [batch, 1, 1]
        
        # 从guard区域提取信道脉冲响应: delay support [0, l_max]
        for dk in range(-k_max, k_max + 1):
            for dl in range(0, l_max + 1):
                # 接收信号中对应的位置（周期性边界）
                k_rx = (k_p + dk) % M
                l_rx = (l_p + dl) % N
                
                # 信道响应的DD域索引（周期性映射到 [0, M) × [0, N)）
                k_h = dk % M
                l_h = dl % N
                
                # h_est(dk, dl) = Y[k_rx, l_rx] / x_p
                H_est[:, :, :, k_h, l_h] = Y[:, :, :, k_rx, l_rx] * x_p_inv
        
        # 裁剪极端值，防止数值不稳定
        H_est = torch.clamp(H_est.real, -100, 100) + 1j * torch.clamp(H_est.imag, -100, 100)
        
        return H_est
    
    def mmse_estimation(self, Y: torch.Tensor, X_pilot: torch.Tensor, 
                       snr_db: float = 10.0) -> torch.Tensor:
        """
        MMSE信道估计（基于LS估计 + Wiener滤波）
        
        Args:
            Y: 接收信号 [batch, n_rx, n_tx, n_doppler, n_delay]
            X_pilot: 导频符号 [batch, n_doppler, n_delay]
            snr_db: 信噪比(dB)
            
        Returns:
            H_est: 估计的信道 [batch, n_rx, n_tx, n_doppler, n_delay]
        """
        # 先进行LS估计
        H_ls = self.ls_estimation(Y, X_pilot)
        
        # MMSE Wiener滤波：alpha = SNR / (SNR + 1)
        snr_linear = 10 ** (snr_db / 10)
        alpha = snr_linear / (snr_linear + 1)
        
        H_est = alpha * H_ls
        
        return H_est


# 测试代码
if __name__ == "__main__":
    print("\n" + "="*80)
    print("OTFS嵌入式导频生成器测试")
    print("="*80)
    
    # 测试标准embedded pilot
    print("\n测试 embedded 导频图案:")
    pilot_gen = OTFSPilotGenerator(
        n_doppler=64,
        n_delay=128,
        pattern='embedded',
        k_max=10,
        l_max=25,
        pilot_position=(32, 64)
    )
    
    # 生成导频符号
    pilots = pilot_gen.generate_pilot_symbols(batch_size=4, device='cpu')
    print(f"导频符号形状: {pilots.shape}")
    print(f"导频位置值: {pilots[0, 32, 64]}")
    print(f"Guard区域全零检查: {torch.abs(pilots[0, 33, 65]).item() == 0}")
    
    # 测试LS估计
    print("\n测试LS估计:")
    estimator = PilotEstimator(pilot_gen)
    
    # 构造简单测试: 已知稀疏信道
    M, N = 64, 128
    H_true = torch.zeros(1, 4, 4, M, N, dtype=torch.cfloat)
    H_true[:, :, :, 0, 0] = 1.0 + 0.5j  # 零延迟零多普勒路径
    H_true[:, :, :, 2, 3] = 0.3 - 0.2j  # 另一条路径
    
    X_pilot = pilot_gen.generate_pilot_symbols(1, 'cpu')
    
    # 2D周期循环卷积模拟接收
    X = X_pilot.unsqueeze(1).unsqueeze(1)  # [1, 1, 1, M, N]
    H_fft = torch.fft.fft2(H_true)
    X_fft = torch.fft.fft2(X)
    Y = torch.fft.ifft2(H_fft * X_fft)
    
    # LS估计
    H_est = estimator.ls_estimation(Y, X_pilot)
    error = torch.max(torch.abs(H_est - H_true)).item()
    print(f"LS估计最大误差（无噪声）: {error:.2e}")
    
    print("\n✓ 导频生成器测试完成！")
