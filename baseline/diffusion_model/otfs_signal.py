#!/usr/bin/env python3
"""
OTFS接收信号生成模块

用于训练和推理阶段生成含噪声的接收信号
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Tuple, Optional
from otfs_pilot import OTFSPilotGenerator

class OTFSSignalGenerator:
    """OTFS接收信号生成器"""
    
    def __init__(self, pilot_generator: OTFSPilotGenerator):
        """
        Args:
            pilot_generator: 导频生成器
        """
        self.pilot_gen = pilot_generator
        self.n_doppler = pilot_generator.n_doppler
        self.n_delay = pilot_generator.n_delay
    
    def generate_data_symbols(self, batch_size: int, modulation: str = 'QPSK',
                             device: str = 'cpu') -> torch.Tensor:
        """
        生成数据符号
        
        Args:
            batch_size: 批量大小
            modulation: 调制方式 ('QPSK', 'QAM16')
            device: 设备
            
        Returns:
            data_symbols: [batch_size, n_doppler, n_delay] 复数数据符号
        """
        if modulation == 'QPSK':
            return self._generate_qpsk(batch_size, device)
        elif modulation == 'QAM16':
            return self._generate_qam16(batch_size, device)
        else:
            raise ValueError(f"不支持的调制方式: {modulation}")
    
    def _generate_qpsk(self, batch_size: int, device: str) -> torch.Tensor:
        """生成QPSK符号"""
        # QPSK: {±1±j}/sqrt(2)
        real_part = torch.randint(0, 2, (batch_size, self.n_doppler, self.n_delay), 
                                 device=device) * 2.0 - 1.0  # {-1, 1}
        imag_part = torch.randint(0, 2, (batch_size, self.n_doppler, self.n_delay), 
                                 device=device) * 2.0 - 1.0  # {-1, 1}
        
        symbols = (real_part + 1j * imag_part) / np.sqrt(2)
        return symbols
    
    def _generate_qam16(self, batch_size: int, device: str) -> torch.Tensor:
        """生成16-QAM符号"""
        # 16-QAM: {±1, ±3} + j{±1, ±3}, 归一化
        real_part = torch.randint(0, 4, (batch_size, self.n_doppler, self.n_delay), 
                                 device=device) * 2.0 - 3.0  # {-3, -1, 1, 3}
        imag_part = torch.randint(0, 4, (batch_size, self.n_doppler, self.n_delay), 
                                 device=device) * 2.0 - 3.0  # {-3, -1, 1, 3}
        
        symbols = (real_part + 1j * imag_part) / np.sqrt(10)  # 归一化到单位功率
        return symbols
    
    def generate_transmitted_signal(self, batch_size: int, modulation: str = 'QPSK',
                                   device: str = 'cpu') -> Tuple[torch.Tensor, torch.Tensor]:
        """
        生成发射信号（导频 + guard置零 + 数据）
        
        标准OTFS embedded pilot帧结构：
        - 导频位置 (k_p, l_p): 放置单脉冲 x_p = sqrt(E_p)
        - Guard区域: 全部置零（防止pilot-data干扰）
        - 数据区域: 填充调制数据符号
        
        Args:
            batch_size: 批量大小
            modulation: 调制方式
            device: 设备
            
        Returns:
            X: 发射信号 [batch_size, n_doppler, n_delay]
            X_pilot: 导频符号 [batch_size, n_doppler, n_delay]
        """
        # 生成导频（仅在pilot位置有值）
        X_pilot = self.pilot_gen.generate_pilot_symbols(batch_size, device)
        
        # 生成数据符号
        data_symbols = self.generate_data_symbols(batch_size, modulation, device)
        
        # 获取掩码
        guard_mask = self.pilot_gen.get_guard_mask(device)  # guard+pilot区域
        data_mask = self.pilot_gen.get_data_mask(device)    # 数据区域
        
        # 合并：pilot在pilot位置，guard区域置零，数据在data区域
        # X_pilot已经只在pilot位置有值，guard其余位置为0
        # data_mask = 1 - guard_mask，所以guard区域的数据被mask掉
        X = X_pilot + data_symbols * data_mask
        
        return X, X_pilot
    
    def generate_received_signal(self, H: torch.Tensor, X: torch.Tensor, 
                                snr_db: float, device: str = 'cpu') -> torch.Tensor:
        """
        生成接收信号（标准OTFS DD域2D周期循环卷积 + AWGN噪声）
        
        DD域输入输出关系（标准OTFS）：
            y[k,l] = Σ_{k',l'} h(k',l') · x[(k-k')_M, (l-l')_N] + n[k,l]
        
        等价的FFT高效实现：
            Y = IFFT2(FFT2(H) ⊙ FFT2(X)) + N
        
        对于MIMO系统，每个(rx, tx)天线对独立卷积后在rx维度叠加：
            Y[rx] = Σ_tx IFFT2(FFT2(H[rx,tx]) ⊙ FFT2(X)) + N[rx]
        
        注意：这里保留完整的[batch, n_rx, n_tx, M, N]维度输出，
        与之前接口一致，便于后续信道估计使用。
        
        Args:
            H: DD域信道矩阵 [batch, n_rx, n_tx, n_doppler, n_delay]
            X: DD域发射信号 [batch, n_doppler, n_delay]
            snr_db: 信噪比(dB)
            device: 设备
            
        Returns:
            Y: DD域接收信号 [batch, n_rx, n_tx, n_doppler, n_delay]
        """
        batch_size, n_rx, n_tx, n_doppler, n_delay = H.shape
        
        # 扩展发射信号维度以匹配信道
        X_expanded = X.unsqueeze(1).unsqueeze(1)  # [batch, 1, 1, n_doppler, n_delay]
        
        # 2D周期循环卷积（FFT高效实现）
        # Y_clean[b,rx,tx,k,l] = (h[b,rx,tx] ⊛ x[b])[k,l]
        H_fft = torch.fft.fft2(H)              # [batch, n_rx, n_tx, M, N]
        X_fft = torch.fft.fft2(X_expanded)     # [batch, 1, 1, M, N]
        Y_clean = torch.fft.ifft2(H_fft * X_fft)  # [batch, n_rx, n_tx, M, N]
        
        # Es/N0 噪声模型（与论文公式(1)一致：n[k,l]~CN(0,σ²), σ²固定不依赖信道）
        # SNR = Es/N0, Es = 平均发射符号能量 ≈ 1
        snr_linear = 10 ** (snr_db / 10)
        noise_power = 1.0 / snr_linear
        noise_std = (noise_power / 2) ** 0.5  # 除以2是因为复数噪声的实部和虚部各占一半
        
        # 生成复数高斯噪声
        noise_real = torch.randn_like(Y_clean.real) * noise_std
        noise_imag = torch.randn_like(Y_clean.imag) * noise_std
        noise = noise_real + 1j * noise_imag
        
        # 接收信号 = 信号 + 噪声
        Y = Y_clean + noise
        
        return Y
    
    def compute_nmse(self, H_est: torch.Tensor, H_true: torch.Tensor) -> torch.Tensor:
        """
        计算归一化均方误差(NMSE)
        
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
    
    def compute_nmse_db(self, H_est: torch.Tensor, H_true: torch.Tensor) -> torch.Tensor:
        """计算NMSE(dB)"""
        nmse_linear = self.compute_nmse(H_est, H_true)
        nmse_db = 10 * torch.log10(nmse_linear + 1e-10)
        return nmse_db


class OTFSDataPreprocessor:
    """OTFS数据预处理器（用于训练）"""
    
    def __init__(self, use_power_normalization: bool = True):
        """
        Args:
            use_power_normalization: 是否使用功率归一化（数据集已归一化则为True）
        """
        self.use_power_normalization = use_power_normalization
    
    def preprocess(self, H: torch.Tensor, 
                  power_factors: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        预处理信道数据
        
        Args:
            H: 信道数据 [batch, n_rx, n_tx, n_doppler, n_delay]
            power_factors: 功率因子 [batch] (可选)
            
        Returns:
            H_processed: 处理后的信道
        """
        if self.use_power_normalization:
            # 数据已经归一化，直接返回
            return H
        else:
            # 计算批量统计量并归一化
            mean = torch.mean(H, dim=(1, 2, 3, 4), keepdim=True)
            var_real = torch.mean(H.real**2, dim=(1, 2, 3, 4), keepdim=True) - mean.real**2
            var_imag = torch.mean(H.imag**2, dim=(1, 2, 3, 4), keepdim=True) - mean.imag**2
            std = torch.sqrt(var_real + var_imag + 1e-10)
            
            H_normalized = (H - mean) / std
            return H_normalized
    
    def denormalize(self, H_normalized: torch.Tensor, 
                   power_factors: torch.Tensor) -> torch.Tensor:
        """
        反归一化（恢复原始功率）
        
        Args:
            H_normalized: 归一化的信道 [batch, n_rx, n_tx, n_doppler, n_delay]
            power_factors: 功率因子 [batch]
            
        Returns:
            H: 恢复功率的信道
        """
        # 扩展power_factors维度
        power_factors = power_factors.view(-1, 1, 1, 1, 1)
        H = H_normalized * torch.sqrt(power_factors)
        return H


# 测试代码
if __name__ == "__main__":
    from otfs_pilot import OTFSPilotGenerator
    
    print("\n" + "="*80)
    print("OTFS接收信号生成器测试（2D周期循环卷积）")
    print("="*80)
    
    # 创建导频生成器（标准embedded pilot）
    pilot_gen = OTFSPilotGenerator(
        n_doppler=64, n_delay=128,
        pattern='embedded', k_max=10, l_max=25, pilot_position=(32, 64)
    )
    
    # 创建信号生成器
    signal_gen = OTFSSignalGenerator(pilot_gen)
    
    # 测试参数
    batch_size = 4
    n_rx, n_tx = 4, 4
    device = 'cpu'
    
    # 1. 生成发射信号
    print("\n1. 生成发射信号...")
    X, X_pilot = signal_gen.generate_transmitted_signal(batch_size, modulation='QPSK', device=device)
    print(f"   发射信号形状: {X.shape}")
    print(f"   发射信号功率: {torch.mean(torch.abs(X)**2):.4f}")
    print(f"   Guard区域检查（应为0）: {torch.abs(X[0, 33, 65]).item():.6f}")
    
    # 2. 生成随机稀疏DD域信道
    print("\n2. 生成随机稀疏DD域信道...")
    H_test = torch.zeros(batch_size, n_rx, n_tx, 64, 128, dtype=torch.cfloat)
    # 模拟稀疏多径：几条路径
    H_test[:, :, :, 0, 0] = torch.randn(batch_size, n_rx, n_tx, dtype=torch.cfloat)
    H_test[:, :, :, 1, 2] = torch.randn(batch_size, n_rx, n_tx, dtype=torch.cfloat) * 0.5
    H_test[:, :, :, 63, 1] = torch.randn(batch_size, n_rx, n_tx, dtype=torch.cfloat) * 0.3
    print(f"   信道形状: {H_test.shape}")
    print(f"   信道功率: {torch.mean(torch.abs(H_test)**2):.4f}")
    
    # 3. 生成接收信号（2D周期循环卷积）
    print("\n3. 生成接收信号 (SNR=10dB, 2D周期卷积)...")
    Y = signal_gen.generate_received_signal(H_test, X, snr_db=10.0, device=device)
    print(f"   接收信号形状: {Y.shape}")
    print(f"   接收信号功率: {torch.mean(torch.abs(Y)**2):.4f}")
    
    # 4. 计算NMSE
    print("\n4. 测试NMSE计算...")
    H_est = H_test + torch.randn_like(H_test) * 0.1
    nmse = signal_gen.compute_nmse(H_est, H_test)
    nmse_db = signal_gen.compute_nmse_db(H_est, H_test)
    print(f"   平均NMSE: {torch.mean(nmse):.6f}")
    print(f"   平均NMSE(dB): {torch.mean(nmse_db):.2f} dB")
    
    print("\n✓ 接收信号生成器测试完成！")
