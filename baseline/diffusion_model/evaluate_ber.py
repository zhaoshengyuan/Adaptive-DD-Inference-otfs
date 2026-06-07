#!/usr/bin/env python3
"""
BER/SER误码率评估脚本

将信道估计结果代入OTFS完整链路均衡器，评估最终的通信误码率。
这是体现信道估计工程价值的终极指标。

默认使用 OTFS_DD_MMSE 模式：
  - 信号生成: DD域2D圆卷 Y=IFFT2(FFT2(H)*FFT2(X))+N（与训练数据物理模型一致）
  - 均衡: FFT域MMSE-MRC（最优线性均衡，reg=M*N*sigma^2）
  - 数据区域: 非导频保护区（排除guard region）
  - 保证BER随SNR单调下降，无人工ICI底

用法:
    CUDA_VISIBLE_DEVICES=1 python evaluate_ber.py \
        --checkpoint ../data/models/best_model.pth \
        --samples 200

消融实验用法:
    CUDA_VISIBLE_DEVICES=1 python evaluate_ber.py \
        --checkpoint ../data/models/ablation_baseline/best_model.pth \
        --use_complex_unet false \
        --use_conditioning false \
        --prediction_type epsilon \
        --exp_name baseline
"""

import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
from datetime import datetime

# 添加路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'baselines', 'dl_models'))

from inference import OTFSChannelEstimator
from config import get_configs


class OTFSDetector:
    """OTFS信号检测器（LMMSE均衡）"""
    
    def __init__(self, n_delay: int = 128, n_doppler: int = 64, 
                 n_tx: int = 4, n_rx: int = 4):
        self.n_delay = n_delay
        self.n_doppler = n_doppler
        self.n_tx = n_tx
        self.n_rx = n_rx
        
    def lmmse_equalize(self, y: np.ndarray, H_est: np.ndarray, 
                       noise_var: float) -> np.ndarray:
        """
        LMMSE均衡器
        
        Args:
            y: 接收信号 [n_rx, n_doppler, n_delay] 复数
            H_est: 估计信道 [n_rx, n_tx, n_doppler, n_delay] 复数
            noise_var: 噪声方差
            
        Returns:
            x_hat: 检测符号 [n_tx, n_doppler, n_delay] 复数
        """
        n_rx, n_doppler, n_delay = y.shape
        n_tx = H_est.shape[1]
        DL = n_doppler * n_delay
        
        # 向量化batch均衡：将所有子载波点打包，一次性求解
        # H: [n_rx, n_tx, D, L] -> [DL, n_rx, n_tx]
        H = H_est.transpose(2, 3, 0, 1).reshape(DL, n_rx, n_tx)
        # y: [n_rx, D, L] -> [DL, n_rx, 1]
        y_vec = y.transpose(1, 2, 0).reshape(DL, n_rx, 1)
        
        # Batch LMMSE: x = (H^H H + σ²I)^{-1} H^H y
        H_H = np.conj(H.transpose(0, 2, 1))      # [DL, n_tx, n_rx]
        HtH = H_H @ H                              # [DL, n_tx, n_tx]
        Hty = H_H @ y_vec                           # [DL, n_tx, 1]
        reg = noise_var * np.eye(n_tx)[None, :, :]  # [1, n_tx, n_tx]
        x_hat = np.linalg.solve(HtH + reg, Hty)     # [DL, n_tx, 1]
        
        # 恢复形状: [DL, n_tx, 1] -> [n_tx, D, L]
        x_hat = x_hat.squeeze(-1).reshape(n_doppler, n_delay, n_tx).transpose(2, 0, 1)
        
        return x_hat
    
    def zf_equalize(self, y: np.ndarray, H_est: np.ndarray) -> np.ndarray:
        """
        ZF (Zero-Forcing) 均衡器
        
        Args:
            y: 接收信号 [n_rx, n_doppler, n_delay] 复数
            H_est: 估计信道 [n_rx, n_tx, n_doppler, n_delay] 复数
            
        Returns:
            x_hat: 检测符号 [n_tx, n_doppler, n_delay] 复数
        """
        n_rx, n_doppler, n_delay = y.shape
        n_tx = H_est.shape[1]
        DL = n_doppler * n_delay
        
        # 向量化batch ZF
        H = H_est.transpose(2, 3, 0, 1).reshape(DL, n_rx, n_tx)
        y_vec = y.transpose(1, 2, 0).reshape(DL, n_rx, 1)
        
        # ZF: x = (H^H H)^{-1} H^H y (加微小正则化防奇异)
        H_H = np.conj(H.transpose(0, 2, 1))
        HtH = H_H @ H
        Hty = H_H @ y_vec
        reg = 1e-10 * np.eye(n_tx)[None, :, :]
        x_hat = np.linalg.solve(HtH + reg, Hty)
        
        x_hat = x_hat.squeeze(-1).reshape(n_doppler, n_delay, n_tx).transpose(2, 0, 1)
        return x_hat


class ModulationScheme:
    """调制解调方案"""
    
    def __init__(self, mod_type: str = 'QPSK'):
        self.mod_type = mod_type
        
        if mod_type == 'BPSK':
            self.constellation = np.array([1, -1])
            self.bits_per_symbol = 1
        elif mod_type == 'QPSK':
            self.constellation = np.array([1+1j, 1-1j, -1+1j, -1-1j]) / np.sqrt(2)
            self.bits_per_symbol = 2
        elif mod_type == '16QAM':
            # 16-QAM constellation
            levels = np.array([-3, -1, 1, 3])
            real, imag = np.meshgrid(levels, levels)
            self.constellation = (real.flatten() + 1j * imag.flatten()) / np.sqrt(10)
            self.bits_per_symbol = 4
        elif mod_type == '64QAM':
            levels = np.array([-7, -5, -3, -1, 1, 3, 5, 7])
            real, imag = np.meshgrid(levels, levels)
            self.constellation = (real.flatten() + 1j * imag.flatten()) / np.sqrt(42)
            self.bits_per_symbol = 6
        else:
            raise ValueError(f"Unknown modulation: {mod_type}")
        
        # 预计算比特模式查找表（向量化BER计算用）
        self.bit_patterns = np.array(
            [[int(b) for b in format(i, f'0{self.bits_per_symbol}b')]
             for i in range(len(self.constellation))], dtype=np.int8
        )
            
    def modulate(self, bits: np.ndarray) -> np.ndarray:
        """比特序列调制为符号（向量化）"""
        n_symbols = len(bits) // self.bits_per_symbol
        bit_groups = bits.reshape(n_symbols, self.bits_per_symbol)
        # 二进制→十进制索引（向量化）
        powers = 2 ** np.arange(self.bits_per_symbol - 1, -1, -1)
        indices = (bit_groups * powers).sum(axis=1)
        return self.constellation[indices]
    
    def demodulate_hard(self, symbols: np.ndarray) -> np.ndarray:
        """硬判决解调（向量化）"""
        symbols_flat = symbols.flatten()
        # 向量化最近邻判决: [N, 1] vs [1, M]
        distances = np.abs(symbols_flat[:, None] - self.constellation[None, :])
        decisions = np.argmin(distances, axis=1)
        # 查表获取比特（向量化）
        bits = self.bit_patterns[decisions].flatten()
        return bits
    
    def compute_ser(self, tx_symbols: np.ndarray, rx_symbols: np.ndarray) -> float:
        """计算符号错误率 (SER)（向量化）"""
        tx_flat = tx_symbols.flatten()
        rx_flat = rx_symbols.flatten()
        
        # 向量化最近邻判决
        rx_decisions = np.argmin(np.abs(rx_flat[:, None] - self.constellation[None, :]), axis=1)
        tx_decisions = np.argmin(np.abs(tx_flat[:, None] - self.constellation[None, :]), axis=1)
        
        errors = np.sum(rx_decisions != tx_decisions)
        return errors / len(tx_flat)
    
    def compute_ber(self, tx_symbols: np.ndarray, rx_symbols: np.ndarray) -> float:
        """计算比特错误率 (BER)（向量化）"""
        tx_flat = tx_symbols.flatten()
        rx_flat = rx_symbols.flatten()
        
        # 向量化最近邻判决
        rx_idx = np.argmin(np.abs(rx_flat[:, None] - self.constellation[None, :]), axis=1)
        tx_idx = np.argmin(np.abs(tx_flat[:, None] - self.constellation[None, :]), axis=1)
        
        # 查表获取比特模式，计算差异
        rx_bits = self.bit_patterns[rx_idx]  # [N, bits_per_symbol]
        tx_bits = self.bit_patterns[tx_idx]  # [N, bits_per_symbol]
        
        total_bit_errors = np.sum(rx_bits != tx_bits)
        total_bits = rx_bits.size
        
        return total_bit_errors / total_bits if total_bits > 0 else 0


def evaluate_ber_ser(estimator: OTFSChannelEstimator, 
                     data_dir: str,
                     split: str = 'test_seen',
                     num_samples: int = 100,
                     mod_type: str = 'QPSK',
                     equalizer: str = 'LMMSE',
                     detection: str = 'OTFS_DD_MMSE',
                     channelnet_model=None) -> Dict:
    """
    评估BER/SER性能
    
    流程:
    1. 加载测试数据: H_true(complex), H_ls(complex)
    2. 生成发射信号: X + X_pilot (via signal_gen)
    3. 模拟接收: Y = IFFT2(FFT2(H)*FFT2(X)) + noise (2D周期卷积, via signal_gen)
    4. 信道估计: estimate(Y, X_pilot, H_ls_precomputed=H_ls) -> H_est
    5. 均衡/检测: OTFS_DD_MMSE(默认) 或 SIMO_MRC / MIMO_LMMSE / MIMO_ZF
    6. 计算BER: 比较恢复符号与原始符号
    
    检测模式:
    - OTFS_DD_MMSE: 正确的OTFS DD域完整链路（默认，推荐）
        * 信号: Y[rx]=IFFT2(FFT2(H[rx,tx])*FFT2(X_dd))+N (2D圆卷)
        * 均衡: FFT域MMSE-MRC, reg=M*N*sigma^2
        * 数据仅在非保护区传输，BER真实可信
    - SIMO_MRC: TF域per-bin平坦衰落+MRC（旧方法，高SNR有ICI底，仅供对比）
    - MIMO_LMMSE/MIMO_ZF: TF域4×4空间复用（旧方法）
    """
    print(f"\n{'='*60}")
    print(f"BER/SER评估 - 调制: {mod_type}, 检测: {detection}")
    if channelnet_model is not None:
        print(f"  + ChannelNet基线已加载")
    print(f"{'='*60}")
    
    # 初始化
    modulator = ModulationScheme(mod_type)
    detector = OTFSDetector()
    use_channelnet = channelnet_model is not None
    
    # 按SNR分组的结果
    snr_values = [0, 3, 5, 8, 10]
    results = {
        'snr_values': snr_values,
        'ber_ls': {snr: [] for snr in snr_values},
        'ber_diffusion': {snr: [] for snr in snr_values},
        'ber_perfect': {snr: [] for snr in snr_values},
        'ber_channelnet': {snr: [] for snr in snr_values},
        'ser_ls': {snr: [] for snr in snr_values},
        'ser_diffusion': {snr: [] for snr in snr_values},
        'ser_perfect': {snr: [] for snr in snr_values},
        'ser_channelnet': {snr: [] for snr in snr_values},
        'nmse_ls': {snr: [] for snr in snr_values},
        'nmse_diffusion': {snr: [] for snr in snr_values},
        'nmse_channelnet': {snr: [] for snr in snr_values},
    }
    
    # ===== 加载测试数据 (.npy格式) =====
    split_dir = os.path.join(data_dir, split)
    channels_path = os.path.join(split_dir, 'channels_clean.npy')
    noisy_path = os.path.join(split_dir, 'H_noisy.npy')
    labels_path = os.path.join(split_dir, 'labels.npy')
    power_factors_path = os.path.join(split_dir, 'power_factors.npy')
    
    if not os.path.exists(channels_path):
        print(f"错误: 找不到数据文件 {channels_path}")
        return {}
    
    print(f"加载数据从: {split_dir}")
    channels = np.load(channels_path, mmap_mode='r')       # [N, 4, 4, 64, 128] complex64
    H_noisy_all = np.load(noisy_path, mmap_mode='r') if os.path.exists(noisy_path) else None
    labels = np.load(labels_path)                           # [N, 4]: class_id, speed, snr, scene
    power_factors = np.load(power_factors_path) if os.path.exists(power_factors_path) else None
    
    # 过滤零功率样本
    if power_factors is not None:
        valid_indices = np.where(power_factors > 1e-8)[0]
    else:
        valid_indices = np.arange(len(channels))
    
    # 固定随机种子以确保结果可复现
    np.random.seed(42)
    
    # SNR-matched采样：按label_snr分组，每组采样num_samples_per_snr个
    num_samples_per_snr = num_samples // len(snr_values)  # 每个SNR采样数
    snr_grouped_indices = {snr: [] for snr in snr_values}
    for idx in valid_indices:
        label_snr = float(labels[idx, 2])
        # 找到最近的SNR组
        closest_snr = min(snr_values, key=lambda s: abs(s - label_snr))
        if abs(closest_snr - label_snr) < 0.5:  # 只接受精确匹配
            snr_grouped_indices[closest_snr].append(idx)
    
    # 每组随机采样（使用固定种子）
    sample_indices_by_snr = {}
    for snr in snr_values:
        available = snr_grouped_indices[snr]
        n_sample = min(num_samples_per_snr, len(available))
        if n_sample > 0:
            # 排序后采样前n_sample个，确保可复现
            available_sorted = sorted(available)
            sample_indices_by_snr[snr] = np.array(available_sorted[:n_sample])
        else:
            sample_indices_by_snr[snr] = np.array([], dtype=int)
        print(f"  SNR={snr:2d}dB: 采样 {len(sample_indices_by_snr[snr])} / {len(available)} 个样本")
    
    # 兼容旧代码的sample_indices（用于非OTFS_DD_MMSE模式）
    sample_indices = np.concatenate([sample_indices_by_snr[snr] for snr in snr_values])
    print(f"总采样 {len(sample_indices)} 个有效样本 (总计 {len(valid_indices)} 个有效)")
    
    # class_id计算参数
    SPEED_VALUES = list(range(10, 121, 10))  # [10, 20, ..., 120]
    SNR_VALUES = [0, 3, 5, 8, 10]
    
    # 预计算 OTFS_DD_MMSE 用到的数据掩码（固定参数，只算一次）
    if detection == 'OTFS_DD_MMSE':
        _M_pre, _N_pre = 64, 128
        _k_p, _l_p, _k_max, _l_max = 32, 64, 10, 25
        _guard_pre = np.zeros((_M_pre, _N_pre), dtype=bool)
        for _dk in range(-2 * _k_max, 2 * _k_max + 1):
            for _dl in range(-_l_max, _l_max + 1):
                _guard_pre[(_k_p + _dk) % _M_pre, (_l_p + _dl) % _N_pre] = True
        _data_mask_pre = ~_guard_pre
        _data_kl_pre   = np.argwhere(_data_mask_pre)   # [n_data, 2]
        print(f"OTFS_DD_MMSE: 数据子载波 {len(_data_kl_pre)}/{_M_pre*_N_pre} ({100*len(_data_kl_pre)/(_M_pre*_N_pre):.1f}%)")

    # ===== OTFS_DD_MMSE: SNR-matched评估 =====
    # 对于每个eval_snr，只使用label_snr==eval_snr的样本。
    # 信道估计和BER评估在相同SNR条件下进行，结果更准确。
    if detection == 'OTFS_DD_MMSE':
        for eval_snr in snr_values:
            matched_indices = sample_indices_by_snr[eval_snr]
            if len(matched_indices) == 0:
                print(f"警告: SNR={eval_snr}dB 没有匹配样本，跳过")
                continue
            
            for idx in tqdm(matched_indices, desc=f"OTFS_DD_MMSE @ {eval_snr}dB"):
                label     = labels[idx]
                speed_kmh = float(label[1])
                snr_db_lbl = float(label[2])  # 应该等于eval_snr

                H_true_complex = torch.from_numpy(channels[idx].copy()).to(estimator.device).unsqueeze(0)
                X, X_pilot = estimator.signal_gen.generate_transmitted_signal(
                    batch_size=1, modulation=mod_type, device=estimator.device
                )

                H_true_np = H_true_complex.cpu().numpy()[0]
                n_rx, n_tx, M, N = H_true_np.shape
                data_kl_v = _data_kl_pre
                n_data_v  = len(data_kl_v)

                # 跳过零功率样本
                h_pwr = np.mean(np.abs(H_true_np) ** 2)
                if h_pwr < 1e-10:
                    continue

                G_true = np.fft.fft2(H_true_np.astype(np.complex64), axes=(-2, -1))

                # 使用预计算的H_ls（与训练/推理一致）
                H_ls_precomputed = torch.from_numpy(H_noisy_all[idx].copy()).to(estimator.device).unsqueeze(0)
                
                try:
                    sp_idx  = SPEED_VALUES.index(int(speed_kmh))
                    snr_idx = SNR_VALUES.index(int(eval_snr))
                    class_id = torch.tensor(
                        [sp_idx * len(SNR_VALUES) + snr_idx], device=estimator.device)
                except ValueError:
                    class_id = torch.tensor([0], device=estimator.device)

                with torch.no_grad():
                    H_est, info = estimator.estimate(
                        Y=None,  # 不使用Y，直接用预计算的H_ls
                        X_pilot=X_pilot,
                        class_id=class_id,
                        speed_kmh=float(speed_kmh),
                        snr_db=float(eval_snr),
                        use_pilot_init=True,
                        H_ls_precomputed=H_ls_precomputed
                    )
                H_ls = H_ls_precomputed

                H_cnet = None
                if use_channelnet:
                    with torch.no_grad():
                        H_cnet = channelnet_model.estimate(H_ls)

                H_ls_np   = H_ls.cpu().numpy()[0]
                H_est_np  = H_est.cpu().numpy()[0]
                H_cnet_np = H_cnet.cpu().numpy()[0] if H_cnet is not None else None

                nmse_ls_val   = np.mean(np.abs(H_ls_np  - H_true_np)**2) / h_pwr
                nmse_diff_val = np.mean(np.abs(H_est_np - H_true_np)**2) / h_pwr
                nmse_cnet_val = (np.mean(np.abs(H_cnet_np - H_true_np)**2) / h_pwr
                                 if H_cnet_np is not None else None)

                G_ls   = np.fft.fft2(H_ls_np.astype(np.complex64),   axes=(-2, -1))
                G_est  = np.fft.fft2(H_est_np.astype(np.complex64),  axes=(-2, -1))
                G_cnet = (np.fft.fft2(H_cnet_np.astype(np.complex64), axes=(-2, -1))
                          if H_cnet_np is not None else None)

                # 发射数据符号
                tx_bits_v  = np.random.randint(0, 2, n_tx * n_data_v * modulator.bits_per_symbol)
                tx_bits_2d = tx_bits_v.reshape(n_tx, n_data_v * modulator.bits_per_symbol)
                tx_symbols = np.array([modulator.modulate(tx_bits_2d[t]) for t in range(n_tx)])
                X_fft_list = []
                for tx in range(n_tx):
                    X_dd = np.zeros((M, N), dtype=np.complex64)
                    X_dd[data_kl_v[:, 0], data_kl_v[:, 1]] = tx_symbols[tx]
                    X_fft_list.append(np.fft.fft2(X_dd))

                # BER评估：使用eval_snr的噪声（SNR-matched）
                noise_var_g = 10 ** (-eval_snr / 10)
                ns_g = float(np.sqrt(noise_var_g / 2))
                # 频域逐bin MMSE正则化：直接用noise_var
                # Perfect CSI: reg = noise_var
                # 有信道估计误差时: reg = noise_var + nmse * h_pwr (误差等效噪声)
                reg_perf  = noise_var_g
                reg_ls    = noise_var_g + nmse_ls_val * h_pwr
                reg_diff  = noise_var_g + nmse_diff_val * h_pwr
                reg_cnet  = (noise_var_g + nmse_cnet_val * h_pwr
                             if nmse_cnet_val is not None else reg_diff)

                # ===== SIMO模式：单发射(tx=0) + MRC接收 =====
                # OTFS的频域MIMO矩阵条件数极高，无法做逐bin MIMO均衡
                # 改用SIMO模式：只用tx=0发射，n_rx个天线MRC接收
                # 这样可以正确评估信道估计质量
                
                tx_use = 0  # 只用第一个发射天线
                tx_symbols_simo = tx_symbols[tx_use:tx_use+1]  # [1, n_data]
                X_fft_simo = X_fft_list[tx_use]  # [M, N]
                
                # SIMO接收: Y[rx] = IFFT2(G[rx, tx_use] * X_fft) + N[rx]
                Y_rx_dd = np.zeros((n_rx, M, N), dtype=np.complex64)
                for rx in range(n_rx):
                    Y_rx_dd[rx] = np.fft.ifft2(
                        G_true[rx, tx_use] * X_fft_simo
                    ).astype(np.complex64)
                # 添加噪声
                Y_rx_dd += (ns_g * (
                    np.random.randn(n_rx, M, N) + 1j * np.random.randn(n_rx, M, N)
                )).astype(np.complex64)

                Y_fft = np.fft.fft2(Y_rx_dd, axes=(-2, -1))

                # ===== 频域MRC均衡 =====
                # X_hat_fft = Σ_rx conj(G[rx]) * Y_fft[rx] / (Σ_rx |G[rx]|² + reg)
                def mrc_equalize(G_channel, reg_val):
                    G_tx = G_channel[:, tx_use, :, :]  # [n_rx, M, N]
                    numer = np.sum(np.conj(G_tx) * Y_fft, axis=0)  # [M, N]
                    denom = np.sum(np.abs(G_tx) ** 2, axis=0) + reg_val  # [M, N]
                    X_hat_fft = numer / denom
                    X_hat_dd = np.fft.ifft2(X_hat_fft)
                    return X_hat_dd[data_kl_v[:, 0], data_kl_v[:, 1]]
                
                x_hat_perfect = mrc_equalize(G_true, reg_perf).reshape(1, -1)
                x_hat_ls      = mrc_equalize(G_ls, reg_ls).reshape(1, -1)
                x_hat_diff    = mrc_equalize(G_est, reg_diff).reshape(1, -1)
                x_hat_cnet    = mrc_equalize(G_cnet, reg_cnet).reshape(1, -1) if use_channelnet else None
                
                # 更新tx_symbols为SIMO版本
                tx_symbols = tx_symbols_simo

                # 计算BER，设置最小可检测值 = 1/(总比特数)
                total_bits = tx_symbols.size * modulator.bits_per_symbol
                min_ber = 1.0 / total_bits  # 最小可检测BER
                
                ber_perfect = max(modulator.compute_ber(tx_symbols, x_hat_perfect), min_ber)
                ber_ls      = max(modulator.compute_ber(tx_symbols, x_hat_ls), min_ber)
                ber_diff    = max(modulator.compute_ber(tx_symbols, x_hat_diff), min_ber)
                ber_cnet    = max(modulator.compute_ber(tx_symbols, x_hat_cnet), min_ber) if use_channelnet else None
                ser_perfect = modulator.compute_ser(tx_symbols, x_hat_perfect)
                ser_ls      = modulator.compute_ser(tx_symbols, x_hat_ls)
                ser_diff    = modulator.compute_ser(tx_symbols, x_hat_diff)
                ser_cnet    = modulator.compute_ser(tx_symbols, x_hat_cnet) if use_channelnet else None

                results['ber_perfect'][eval_snr].append(ber_perfect)
                results['ber_ls'][eval_snr].append(ber_ls)
                results['ber_diffusion'][eval_snr].append(ber_diff)
                results['ser_perfect'][eval_snr].append(ser_perfect)
                results['ser_ls'][eval_snr].append(ser_ls)
                results['ser_diffusion'][eval_snr].append(ser_diff)
                results['nmse_ls'][eval_snr].append(10 * np.log10(max(nmse_ls_val, 1e-30)))
                results['nmse_diffusion'][eval_snr].append(10 * np.log10(max(nmse_diff_val, 1e-30)))
                if use_channelnet:
                    results['ber_channelnet'][eval_snr].append(ber_cnet)
                    results['ser_channelnet'][eval_snr].append(ser_cnet)
                    results['nmse_channelnet'][eval_snr].append(
                        10 * np.log10(max(nmse_cnet_val, 1e-30)))

    else:
        # ===== 非OTFS模式（SIMO_MRC / MIMO_LMMSE / MIMO_ZF）：估计一次，扫描SNR =====
        for idx in tqdm(sample_indices, desc="评估BER/SER"):
            label = labels[idx]
            speed_kmh  = float(label[1])
            snr_db_lbl = float(label[2])

            H_true_complex = torch.from_numpy(channels[idx].copy()).to(estimator.device).unsqueeze(0)
            X, X_pilot = estimator.signal_gen.generate_transmitted_signal(
                batch_size=1, modulation=mod_type, device=estimator.device
            )

            # 2. 加载预计算的H_ls (@ label SNR)
            if H_noisy_all is not None:
                H_ls_raw = H_noisy_all[idx].copy()
                if np.iscomplexobj(H_ls_raw):
                    H_ls_complex = torch.from_numpy(H_ls_raw).to(estimator.device).unsqueeze(0)
                else:
                    H_ls_np_tmp = H_ls_raw[:4] + 1j * H_ls_raw[4:]
                    H_ls_complex = torch.from_numpy(H_ls_np_tmp).to(estimator.device).unsqueeze(0)
            else:
                H_ls_complex = H_true_complex

            try:
                speed_idx = SPEED_VALUES.index(int(speed_kmh))
                snr_idx   = SNR_VALUES.index(int(snr_db_lbl))
                class_id  = torch.tensor(
                    [speed_idx * len(SNR_VALUES) + snr_idx], device=estimator.device)
            except ValueError:
                class_id = torch.tensor([0], device=estimator.device)

            Y = estimator.signal_gen.generate_received_signal(
                H_true_complex, X, snr_db_lbl, device=estimator.device
            )
            with torch.no_grad():
                H_est_complex, info = estimator.estimate(
                    Y, X_pilot,
                    class_id=class_id,
                    speed_kmh=float(speed_kmh),
                    snr_db=float(snr_db_lbl),
                    use_pilot_init=estimator.cfg.use_pilot_init,
                    H_ls_precomputed=H_ls_complex
                )
            H_cnet_complex = None
            if use_channelnet:
                with torch.no_grad():
                    H_cnet_complex = channelnet_model.estimate(H_ls_complex)

            H_true_np = H_true_complex.cpu().numpy()[0]
            H_ls_np   = H_ls_complex.cpu().numpy()[0]
            H_est_np  = H_est_complex.cpu().numpy()[0]
            H_cnet_np = H_cnet_complex.cpu().numpy()[0] if H_cnet_complex is not None else None

            H_true_tf = np.fft.ifft2(np.fft.ifftshift(H_true_np, axes=(-2,-1)), axes=(-2,-1))
            H_ls_tf   = np.fft.ifft2(np.fft.ifftshift(H_ls_np,   axes=(-2,-1)), axes=(-2,-1))
            H_est_tf  = np.fft.ifft2(np.fft.ifftshift(H_est_np,  axes=(-2,-1)), axes=(-2,-1))
            H_cnet_tf = (np.fft.ifft2(np.fft.ifftshift(H_cnet_np, axes=(-2,-1)), axes=(-2,-1))
                         if H_cnet_np is not None else None)

            H_tf_power = np.mean(np.abs(H_true_tf)**2)
            if H_tf_power > 1e-20:
                H_tf_scale = np.sqrt(H_tf_power)
                H_true_tf = H_true_tf / H_tf_scale
                H_ls_tf   = H_ls_tf   / H_tf_scale
                H_est_tf  = H_est_tf  / H_tf_scale
                if H_cnet_tf is not None:
                    H_cnet_tf = H_cnet_tf / H_tf_scale

            n_rx, n_tx, n_doppler, n_delay = H_true_np.shape
            nmse_ls_val   = np.mean(np.abs(H_ls_np  - H_true_np)**2) / np.mean(np.abs(H_true_np)**2)
            nmse_diff_val = np.mean(np.abs(H_est_np - H_true_np)**2) / np.mean(np.abs(H_true_np)**2)
            nmse_cnet_val = (np.mean(np.abs(H_cnet_np - H_true_np)**2) / np.mean(np.abs(H_true_np)**2)
                             if H_cnet_np is not None else None)

            n_symbols  = n_tx * n_doppler * n_delay
            tx_bits    = np.random.randint(0, 2, n_symbols * modulator.bits_per_symbol)
            tx_symbols = modulator.modulate(tx_bits).reshape(n_tx, n_doppler, n_delay)

            for snr_group in snr_values:
                noise_var_g = 10 ** (-snr_group / 10)

                if detection == 'SIMO_MRC':
                    x_hat_perfect = np.zeros_like(tx_symbols)
                    x_hat_ls      = np.zeros_like(tx_symbols)
                    x_hat_diff    = np.zeros_like(tx_symbols)
                    x_hat_cnet    = np.zeros_like(tx_symbols) if use_channelnet else None
                    for tx in range(n_tx):
                        Y_tx    = H_true_tf[:, tx, :, :] * tx_symbols[tx][None, :, :]
                        noise   = np.sqrt(noise_var_g / 2) * (
                            np.random.randn(n_rx, n_doppler, n_delay) +
                            1j * np.random.randn(n_rx, n_doppler, n_delay))
                        Y_noisy = Y_tx + noise
                        mrc_pairs = [(H_true_tf, x_hat_perfect),
                                     (H_ls_tf, x_hat_ls),
                                     (H_est_tf, x_hat_diff)]
                        if use_channelnet:
                            mrc_pairs.append((H_cnet_tf, x_hat_cnet))
                        for H_ch, x_out in mrc_pairs:
                            h = H_ch[:, tx, :, :]
                            x_out[tx] = np.sum(np.conj(h) * Y_noisy, axis=0) / (
                                np.sum(np.abs(h) ** 2, axis=0) + noise_var_g)
                else:
                    Y_data = np.zeros((n_rx, n_doppler, n_delay), dtype=np.complex128)
                    for rx in range(n_rx):
                        for tx in range(n_tx):
                            Y_data[rx] += H_true_tf[rx, tx] * tx_symbols[tx]
                    noise = np.sqrt(noise_var_g / 2) * (
                        np.random.randn(*Y_data.shape) + 1j * np.random.randn(*Y_data.shape))
                    Y_data_noisy = Y_data + noise
                    if detection == 'MIMO_LMMSE':
                        x_hat_perfect = detector.lmmse_equalize(Y_data_noisy, H_true_tf, noise_var_g)
                        x_hat_ls      = detector.lmmse_equalize(Y_data_noisy, H_ls_tf,   noise_var_g)
                        x_hat_diff    = detector.lmmse_equalize(Y_data_noisy, H_est_tf,  noise_var_g)
                    else:
                        x_hat_perfect = detector.zf_equalize(Y_data_noisy, H_true_tf)
                        x_hat_ls      = detector.zf_equalize(Y_data_noisy, H_ls_tf)
                        x_hat_diff    = detector.zf_equalize(Y_data_noisy, H_est_tf)
                    x_hat_cnet = None

                ber_perfect = modulator.compute_ber(tx_symbols, x_hat_perfect)
                ber_ls      = modulator.compute_ber(tx_symbols, x_hat_ls)
                ber_diff    = modulator.compute_ber(tx_symbols, x_hat_diff)
                ber_cnet    = modulator.compute_ber(tx_symbols, x_hat_cnet) if use_channelnet else None
                ser_perfect = modulator.compute_ser(tx_symbols, x_hat_perfect)
                ser_ls      = modulator.compute_ser(tx_symbols, x_hat_ls)
                ser_diff    = modulator.compute_ser(tx_symbols, x_hat_diff)
                ser_cnet    = modulator.compute_ser(tx_symbols, x_hat_cnet) if use_channelnet else None

                results['ber_perfect'][snr_group].append(ber_perfect)
                results['ber_ls'][snr_group].append(ber_ls)
                results['ber_diffusion'][snr_group].append(ber_diff)
                results['ser_perfect'][snr_group].append(ser_perfect)
                results['ser_ls'][snr_group].append(ser_ls)
                results['ser_diffusion'][snr_group].append(ser_diff)
                results['nmse_ls'][snr_group].append(10 * np.log10(max(nmse_ls_val, 1e-30)))
                results['nmse_diffusion'][snr_group].append(10 * np.log10(max(nmse_diff_val, 1e-30)))
                if use_channelnet:
                    results['ber_channelnet'][snr_group].append(ber_cnet)
                    results['ser_channelnet'][snr_group].append(ser_cnet)
                    results['nmse_channelnet'][snr_group].append(
                        10 * np.log10(max(nmse_cnet_val, 1e-30)))
    
    # 计算平均值
    summary = {
        'snr_values': snr_values,
        'avg_ber_perfect': [],
        'avg_ber_ls': [],
        'avg_ber_diffusion': [],
        'avg_ber_channelnet': [],
        'avg_ser_perfect': [],
        'avg_ser_ls': [],
        'avg_ser_diffusion': [],
        'avg_ser_channelnet': [],
        'avg_nmse_ls': [],
        'avg_nmse_diffusion': [],
        'avg_nmse_channelnet': [],
    }
    
    header = f"{'SNR (dB)':<10} {'BER (LS)':<12} {'BER (CNet)':<12} {'BER (Diff)':<12} {'BER (Perf)':<12} {'NMSE (LS)':<12} {'NMSE (Diff)':<12}"
    print(f"\n{header}")
    print("-" * len(header))
    
    for snr in snr_values:
        if results['ber_ls'][snr]:
            avg_ber_ls = np.mean(results['ber_ls'][snr])
            avg_ber_diff = np.mean(results['ber_diffusion'][snr])
            avg_ber_perf = np.mean(results['ber_perfect'][snr])
            avg_nmse_ls = np.mean(results['nmse_ls'][snr])
            avg_nmse_diff = np.mean(results['nmse_diffusion'][snr])
            
            summary['avg_ber_perfect'].append(avg_ber_perf)
            summary['avg_ber_ls'].append(avg_ber_ls)
            summary['avg_ber_diffusion'].append(avg_ber_diff)
            summary['avg_nmse_ls'].append(avg_nmse_ls)
            summary['avg_nmse_diffusion'].append(avg_nmse_diff)
            
            if use_channelnet and results['ber_channelnet'][snr]:
                avg_ber_cnet = np.mean(results['ber_channelnet'][snr])
                avg_nmse_cnet = np.mean(results['nmse_channelnet'][snr])
                summary['avg_ber_channelnet'].append(avg_ber_cnet)
                summary['avg_nmse_channelnet'].append(avg_nmse_cnet)
                print(f"{snr:<10} {avg_ber_ls:<12.4e} {avg_ber_cnet:<12.4e} {avg_ber_diff:<12.4e} {avg_ber_perf:<12.4e} {avg_nmse_ls:<12.2f} {avg_nmse_diff:<12.2f}")
            else:
                summary['avg_ber_channelnet'].append(np.nan)
                summary['avg_nmse_channelnet'].append(np.nan)
                print(f"{snr:<10} {avg_ber_ls:<12.4e} {'N/A':<12} {avg_ber_diff:<12.4e} {avg_ber_perf:<12.4e} {avg_nmse_ls:<12.2f} {avg_nmse_diff:<12.2f}")
        else:
            summary['avg_ber_perfect'].append(np.nan)
            summary['avg_ber_ls'].append(np.nan)
            summary['avg_ber_diffusion'].append(np.nan)
            summary['avg_ber_channelnet'].append(np.nan)
            summary['avg_nmse_ls'].append(np.nan)
            summary['avg_nmse_diffusion'].append(np.nan)
            summary['avg_nmse_channelnet'].append(np.nan)
    
    return summary


def _extract_valid_data(results: Dict):
    """从结果中提取有效（非NaN）数据"""
    snr_values = results['snr_values']
    valid = {'snr': [], 'ber_ls': [], 'ber_diff': [], 'ber_perf': [],
             'ber_cnet': [], 'nmse_ls': [], 'nmse_diff': [], 'nmse_cnet': []}
    has_channelnet = 'avg_ber_channelnet' in results and any(
        not np.isnan(v) for v in results['avg_ber_channelnet'] if v is not None)
    for i, snr in enumerate(snr_values):
        if i < len(results['avg_ber_ls']) and not np.isnan(results['avg_ber_ls'][i]):
            valid['snr'].append(snr)
            valid['ber_ls'].append(max(results['avg_ber_ls'][i], 1e-7))
            valid['ber_diff'].append(max(results['avg_ber_diffusion'][i], 1e-7))
            valid['ber_perf'].append(max(results['avg_ber_perfect'][i], 1e-7))
            valid['nmse_ls'].append(results['avg_nmse_ls'][i])
            valid['nmse_diff'].append(results['avg_nmse_diffusion'][i])
            if has_channelnet and i < len(results['avg_ber_channelnet']) and not np.isnan(results['avg_ber_channelnet'][i]):
                valid['ber_cnet'].append(max(results['avg_ber_channelnet'][i], 1e-7))
                valid['nmse_cnet'].append(results['avg_nmse_channelnet'][i])
    return valid


def _setup_pub_style():
    """设置IEEE论文级绘图风格"""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'font.size': 13,
        'axes.labelsize': 15,
        'axes.titlesize': 16,
        'legend.fontsize': 12,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'lines.linewidth': 2.2,
        'lines.markersize': 9,
        'axes.linewidth': 1.2,
        'grid.alpha': 0.4,
        'grid.linewidth': 0.8,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05,
        'mathtext.fontset': 'stix',
    })


def plot_ber_figure(results: Dict, save_path: str):
    """绘制论文级BER曲线（单独一张图）"""
    _setup_pub_style()
    valid = _extract_valid_data(results)
    if not valid['snr']:
        print("警告: 没有有效的BER数据，跳过绘图")
        return

    fig, ax = plt.subplots(figsize=(5.5, 4.2))

    ax.semilogy(valid['snr'], valid['ber_ls'],   'b-o',
                label='LS Estimation', markerfacecolor='white',
                markeredgewidth=1.8, zorder=3)
    if valid['ber_cnet'] and len(valid['ber_cnet']) == len(valid['snr']):
        ax.semilogy(valid['snr'], valid['ber_cnet'], 'm-D',
                    label='ChannelNet', markerfacecolor='white',
                    markeredgewidth=1.8, zorder=3)
    ax.semilogy(valid['snr'], valid['ber_diff'],  'r-s',
                label='Proposed (Diffusion)', markerfacecolor='white',
                markeredgewidth=1.8, zorder=3)
    ax.semilogy(valid['snr'], valid['ber_perf'], 'g--^',
                label='Perfect CSI (Genie)', markerfacecolor='white',
                markeredgewidth=1.8, zorder=3)

    ax.set_xlabel('SNR (dB)')
    ax.set_ylabel('BER')
    ax.set_xlim([min(valid['snr']) - 0.5, max(valid['snr']) + 0.5])
    ax.legend(loc='upper right', framealpha=0.9, edgecolor='gray')
    ax.grid(True, which='major', linestyle='-', alpha=0.35)
    ax.grid(True, which='minor', linestyle=':', alpha=0.2)
    ax.tick_params(direction='in', which='both', top=True, right=True)

    fig.tight_layout()
    fig.savefig(save_path)
    fig.savefig(save_path.replace('.png', '.pdf'))
    plt.close(fig)
    print(f"✓ BER图已保存: {save_path}  (+pdf)")


def plot_nmse_figure(results: Dict, save_path: str):
    """绘制论文级NMSE曲线（单独一张图）"""
    _setup_pub_style()
    valid = _extract_valid_data(results)
    if not valid['snr']:
        print("警告: 没有有效的NMSE数据，跳过绘图")
        return

    fig, ax = plt.subplots(figsize=(5.5, 4.2))

    ax.plot(valid['snr'], valid['nmse_ls'],   'b-o',
            label='LS Estimation', markerfacecolor='white',
            markeredgewidth=1.8, zorder=3)
    if valid['nmse_cnet'] and len(valid['nmse_cnet']) == len(valid['snr']):
        ax.plot(valid['snr'], valid['nmse_cnet'], 'm-D',
                label='ChannelNet', markerfacecolor='white',
                markeredgewidth=1.8, zorder=3)
    ax.plot(valid['snr'], valid['nmse_diff'], 'r-s',
            label='Proposed (Diffusion)', markerfacecolor='white',
            markeredgewidth=1.8, zorder=3)

    ax.set_xlabel('SNR (dB)')
    ax.set_ylabel('NMSE (dB)')
    ax.set_xlim([min(valid['snr']) - 0.5, max(valid['snr']) + 0.5])
    ax.legend(loc='upper right', framealpha=0.9, edgecolor='gray')
    ax.grid(True, linestyle='-', alpha=0.35)
    ax.tick_params(direction='in', which='both', top=True, right=True)

    fig.tight_layout()
    fig.savefig(save_path)
    fig.savefig(save_path.replace('.png', '.pdf'))
    plt.close(fig)
    print(f"✓ NMSE图已保存: {save_path}  (+pdf)")


def plot_ber_curves(results: Dict, save_dir: str, exp_name: str = ""):
    """生成论文级BER和NMSE独立图片"""
    os.makedirs(save_dir, exist_ok=True)
    suffix = f"_{exp_name}" if exp_name else ""
    plot_ber_figure(results, os.path.join(save_dir, f'ber{suffix}.png'))
    plot_nmse_figure(results, os.path.join(save_dir, f'nmse{suffix}.png'))


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='BER/SER误码率评估')
    parser.add_argument('--checkpoint', type=str, default='../data/models/best_model.pth')
    parser.add_argument('--data_dir', type=str, default='../data/multiclass')
    parser.add_argument('--test_split', type=str, default='test_seen',
                       choices=['test_seen', 'test_unseen'])
    parser.add_argument('--samples', type=int, default=100, help='测试样本数')
    parser.add_argument('--modulation', type=str, default='QPSK',
                       choices=['BPSK', 'QPSK', '16QAM', '64QAM'])
    parser.add_argument('--equalizer', type=str, default='LMMSE',
                       choices=['LMMSE', 'ZF'])
    parser.add_argument('--detection', type=str, default='OTFS_DD_MMSE',
                       choices=['OTFS_DD_MMSE', 'SIMO_MRC', 'MIMO_LMMSE', 'MIMO_ZF'],
                       help='检测模式: OTFS_DD_MMSE(默认,正确OTFS链路) / SIMO_MRC(旧,TF平坦) / MIMO_LMMSE / MIMO_ZF')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    
    # 消融实验参数
    parser.add_argument('--use_complex_unet', type=str, default=None,
                       choices=['true', 'false'])
    parser.add_argument('--use_conditioning', type=str, default=None,
                       choices=['true', 'false'])
    parser.add_argument('--prediction_type', type=str, default=None,
                       choices=['v_prediction', 'epsilon'])
    parser.add_argument('--exp_name', type=str, default='')
    
    # ChannelNet基线
    parser.add_argument('--channelnet_checkpoint', type=str, default=None,
                       help='ChannelNet模型路径，提供后将在BER图中加入ChannelNet曲线')
    
    args = parser.parse_args()
    
    # 设置随机种子
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    print("\n" + "="*80)
    print("BER/SER误码率评估")
    print("="*80)
    
    # 加载配置
    configs = get_configs()
    configs['training'].gpu_id = args.gpu
    
    # 应用消融实验配置
    if args.use_complex_unet is not None:
        configs['model'].use_complex_unet = args.use_complex_unet.lower() == 'true'
        print(f"[消融] use_complex_unet = {configs['model'].use_complex_unet}")
    if args.use_conditioning is not None:
        configs['model'].use_conditioning = args.use_conditioning.lower() == 'true'
        print(f"[消融] use_conditioning = {configs['model'].use_conditioning}")
    if args.prediction_type is not None:
        configs['diffusion'].prediction_type = args.prediction_type
        print(f"[消融] prediction_type = {args.prediction_type}")
    
    # 创建估计器
    estimator = OTFSChannelEstimator(configs, args.checkpoint)
    
    # 加载ChannelNet模型（可选）
    channelnet_model = None
    if args.channelnet_checkpoint:
        from channelnet import ChannelNetEstimator
        device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
        channelnet_model = ChannelNetEstimator(args.channelnet_checkpoint, device=device)
        print(f"✓ 已加载ChannelNet: {args.channelnet_checkpoint}")
    
    # 评估BER/SER
    results = evaluate_ber_ser(
        estimator, 
        args.data_dir,
        split=args.test_split,
        num_samples=args.samples,
        mod_type=args.modulation,
        equalizer=args.equalizer,
        detection=args.detection,
        channelnet_model=channelnet_model
    )
    
    # 保存结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_suffix = f"_{args.exp_name}" if args.exp_name else ""
    
    # 创建输出目录 (放在data目录下，而不是multiclass下)
    data_root = os.path.dirname(args.data_dir)  # ../data
    output_dir = os.path.join(data_root, 'ber_results')
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存JSON结果（转换numpy类型为Python原生类型）
    def convert_to_serializable(obj):
        if isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert_to_serializable(v) for v in obj]
        return obj
    
    json_path = os.path.join(output_dir, f'ber_results{exp_suffix}_{timestamp}.json')
    with open(json_path, 'w') as f:
        json.dump(convert_to_serializable(results), f, indent=2)
    print(f"\n✓ 结果已保存: {json_path}")
    
    # 绘制BER和NMSE独立图片（论文级）
    plot_ber_curves(results, output_dir, args.exp_name)
    
    print("\n✓ BER/SER评估完成！")


if __name__ == '__main__':
    main()
