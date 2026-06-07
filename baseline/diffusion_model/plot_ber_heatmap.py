"""
Per-Subcarrier BER Heatmap 分析

绘制64×128 Delay-Doppler网格上每个位置的BER热力图
用于分析：是否少数DD位置拉高了整体BER（物理现象 vs Bug）

用法:
    cd diffusion_model
    CUDA_VISIBLE_DEVICES=0 python plot_ber_heatmap.py \
        --checkpoint ../data/models/best_model.pth \
        --data_dir ../data/multiclass \
        --split test_seen \
        --n_samples 200 \
        --snr_list 0 3 5 8 10

输出:
    plots/ber_heatmap_snr{SNR}.png - 每个SNR的BER热力图
    plots/ber_heatmap_comparison.png - 多SNR对比图
"""

import os
import sys
import argparse
import numpy as np
import torch
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.serif'] = ['TeX Gyre Termes', 'Nimbus Roman', 'Times New Roman']
matplotlib.rcParams['mathtext.fontset'] = 'stix'
from tqdm import tqdm
from typing import List, Dict, Tuple

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from inference import OTFSChannelEstimator
from config import get_configs

# 基线模型导入（按需加载，避免无依赖时报错）
def _load_channelnet_estimator(ckpt_path, device='cuda'):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'baselines'))
    from dl_models.channelnet import ChannelNetEstimator
    return ChannelNetEstimator(ckpt_path, device=device)

def _load_unet_baseline(ckpt_path, configs, device='cuda'):
    from inference_baseline import BaselineChannelEstimator
    return BaselineChannelEstimator(configs, ckpt_path)


class PerSubcarrierBERAnalyzer:
    """Per-Subcarrier BER分析器"""
    
    def __init__(
        self,
        checkpoint_path: str,
        data_dir: str,
        gpu_id: int = 0
    ):
        # 获取配置
        configs = get_configs()
        configs['training'].gpu_id = gpu_id
        configs['training'].data_dir = data_dir
        configs['inference'].num_inference_steps = 5  # 5步即可
        
        # 创建估计器（内部加载模型）
        self.estimator = OTFSChannelEstimator(configs, checkpoint_path)
        self.device = self.estimator.device
        
        print(f"✓ 模型加载完成")
        
        # OTFS参数
        self.M = 64   # Doppler bins
        self.N = 128  # Delay bins
        self.n_rx = 4
        self.n_tx = 4
        
        # Guard和数据区域
        self.k_max = 10
        self.l_max = 25
        self.guard_dk = 2 * self.k_max  # ±20
        self.guard_dl = self.l_max      # ±25
        
        # 构建数据位置mask
        self.data_mask = self._build_data_mask()
        print(f"数据符号位置: {self.data_mask.sum()} / {self.M * self.N}")
    
    def _build_data_mask(self) -> np.ndarray:
        """构建数据符号位置mask (排除Guard区域)"""
        mask = np.ones((self.M, self.N), dtype=bool)
        
        # Guard区域中心在 (M//2, N//2) = (32, 64)
        pilot_k, pilot_l = self.M // 2, self.N // 2
        
        # 标记Guard区域为False
        for dk in range(-self.guard_dk, self.guard_dk + 1):
            for dl in range(-self.guard_dl, self.guard_dl + 1):
                k = (pilot_k + dk) % self.M
                l = (pilot_l + dl) % self.N
                mask[k, l] = False
        
        return mask
    
    def _generate_data_symbols_simo(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        生成QPSK数据符号（SIMO模式，只用tx=0）
        
        与evaluate_ber.py保持一致：只用第一个发射天线
        """
        n_data = self.data_mask.sum()
        
        # QPSK符号
        qpsk_symbols = np.array([1+1j, 1-1j, -1+1j, -1-1j]) / np.sqrt(2)
        
        # 随机选择 [batch, n_data]
        indices = np.random.randint(0, 4, (batch_size, n_data))
        tx_symbols = qpsk_symbols[indices]
        
        # 构建DD网格 [batch, M, N]
        X_dd = np.zeros((batch_size, self.M, self.N), dtype=np.complex64)
        for b in range(batch_size):
            X_dd[b, self.data_mask] = tx_symbols[b]
        
        return X_dd, tx_symbols
    
    def _otfs_transmit_and_receive_simo(
        self,
        X_dd: np.ndarray,
        H_dd: np.ndarray,
        snr_db: float,
        tx_use: int = 0
    ) -> np.ndarray:
        """
        OTFS传输模型 - SIMO模式（与evaluate_ber.py保持一致）
        
        只用第tx_use个发射天线，n_rx个接收天线MRC接收
        
        Args:
            X_dd: [batch, M, N] DD域发射信号
            H_dd: [batch, n_rx, n_tx, M, N] DD域信道
            snr_db: 信噪比
            tx_use: 使用的发射天线索引
        Returns:
            Y_dd: [batch, n_rx, M, N] DD域接收信号
        """
        batch_size = X_dd.shape[0]
        
        # X_fft = fft2(X_dd)
        X_fft = np.fft.fft2(X_dd, axes=(-2, -1))  # [batch, M, N]
        
        # G = fft2(H_dd) - 频域信道
        G = np.fft.fft2(H_dd, axes=(-2, -1))  # [batch, n_rx, n_tx, M, N]
        
        # SIMO: Y[rx] = ifft2(G[rx, tx_use] * X_fft)
        Y_dd = np.zeros((batch_size, self.n_rx, self.M, self.N), dtype=np.complex64)
        for r in range(self.n_rx):
            Y_dd[:, r] = np.fft.ifft2(G[:, r, tx_use] * X_fft, axes=(-2, -1))
        
        # 添加噪声
        noise_var = 10 ** (-snr_db / 10)
        noise = np.sqrt(noise_var / 2) * (
            np.random.randn(*Y_dd.shape) + 1j * np.random.randn(*Y_dd.shape)
        )
        Y_dd = (Y_dd + noise).astype(np.complex64)
        
        return Y_dd
    
    def _freq_domain_mrc_equalize_simo(
        self,
        Y_dd: np.ndarray,
        H_dd_est: np.ndarray,
        snr_db: float,
        nmse: float = 0.0,
        tx_use: int = 0
    ) -> np.ndarray:
        """
        频域MRC均衡 - SIMO模式（与evaluate_ber.py保持一致）
        
        Args:
            Y_dd: [batch, n_rx, M, N] DD域接收信号
            H_dd_est: [batch, n_rx, n_tx, M, N] 估计的DD域信道
            snr_db: SNR
            nmse: 信道估计误差（用于正则化）
            tx_use: 使用的发射天线索引
        Returns:
            X_hat_dd: [batch, M, N] 均衡后的DD域信号
        """
        batch_size = Y_dd.shape[0]
        
        # 转换到频域
        Y_fft = np.fft.fft2(Y_dd, axes=(-2, -1))  # [batch, n_rx, M, N]
        G_est = np.fft.fft2(H_dd_est, axes=(-2, -1))  # [batch, n_rx, n_tx, M, N]
        
        # 正则化参数
        noise_var = 10 ** (-snr_db / 10)
        h_pwr = np.mean(np.abs(H_dd_est) ** 2)
        reg = noise_var + nmse * h_pwr
        
        # SIMO MRC均衡（只用tx_use）
        G_tx = G_est[:, :, tx_use, :, :]  # [batch, n_rx, M, N]
        
        # MRC: X_hat = sum_r(G_r^* Y_r) / (sum_r(|G_r|^2) + reg)
        numer = np.sum(np.conj(G_tx) * Y_fft, axis=1)  # [batch, M, N]
        denom = np.sum(np.abs(G_tx) ** 2, axis=1) + reg  # [batch, M, N]
        X_hat_fft = numer / denom
        
        # 转回DD域
        X_hat_dd = np.fft.ifft2(X_hat_fft, axes=(-2, -1))
        
        return X_hat_dd
    
    def _qpsk_demodulate(self, X_hat: np.ndarray) -> np.ndarray:
        """QPSK硬判决"""
        # 判决规则: real>0 -> +1, real<0 -> -1
        bits_real = (np.real(X_hat) > 0).astype(int)
        bits_imag = (np.imag(X_hat) > 0).astype(int)
        return bits_real * 2 + bits_imag  # 0,1,2,3
    
    def _count_errors_per_position_simo(
        self, 
        tx_bits: np.ndarray, 
        rx_bits: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        统计每个DD位置的错误数和总数（SIMO模式）
        
        Args:
            tx_bits, rx_bits: [batch, n_data] QPSK判决结果
        """
        batch_size = tx_bits.shape[0]
        
        # 初始化统计
        error_count = np.zeros((self.M, self.N), dtype=np.int64)
        total_count = np.zeros((self.M, self.N), dtype=np.int64)
        
        # 获取数据位置索引
        data_positions = np.where(self.data_mask)  # (k_indices, l_indices)
        n_data = len(data_positions[0])
        
        for b in range(batch_size):
            for i in range(n_data):
                k, l = data_positions[0][i], data_positions[1][i]
                total_count[k, l] += 1
                if tx_bits[b, i] != rx_bits[b, i]:
                    error_count[k, l] += 1
        
        return error_count, total_count
    
    def set_mode(self, mode: str, baseline_ckpt: str = None):
        """设置估计模式和加载对应的基线模型"""
        self.mode = mode
        self.channelnet_estimator = None
        self.unet_baseline = None
        
        if mode == 'channelnet':
            assert baseline_ckpt, "ChannelNet需要--baseline_ckpt参数"
            self.channelnet_estimator = _load_channelnet_estimator(
                baseline_ckpt, device=str(self.device))
            print(f"✓ ChannelNet加载完成: {baseline_ckpt}")
        elif mode == 'unet':
            assert baseline_ckpt, "UNet需要--baseline_ckpt参数"
            configs = get_configs()
            configs['training'].gpu_id = int(str(self.device).split(':')[-1]) if 'cuda' in str(self.device) else 0
            self.unet_baseline = _load_unet_baseline(
                baseline_ckpt, configs, device=str(self.device))
            print(f"✓ UNet基线加载完成: {baseline_ckpt}")
    
    def _estimate_with_mmse(self, H_ls_batch: np.ndarray, snr_db: float) -> np.ndarray:
        """MMSE估计: H_mmse = H_ls * SNR / (SNR + 1)"""
        snr_linear = 10 ** (snr_db / 10)
        mmse_weight = snr_linear / (snr_linear + 1)
        return (H_ls_batch * mmse_weight).astype(np.complex64)
    
    def _estimate_with_channelnet(self, H_ls_batch: np.ndarray, snr_db: float) -> np.ndarray:
        """使用ChannelNet进行信道估计"""
        H_ls_tensor = torch.from_numpy(H_ls_batch).to(self.device)
        H_est = self.channelnet_estimator.estimate(H_ls_tensor, snr_db=snr_db)
        return H_est.cpu().numpy().astype(np.complex64)
    
    def _estimate_with_unet(self, H_ls_batch: np.ndarray, snr_db: float) -> np.ndarray:
        """使用UNet基线进行信道估计"""
        H_ls_tensor = torch.from_numpy(H_ls_batch).to(self.device)
        speed_dummy = 60.0  # UNet基线不用条件信息
        H_est, _ = self.unet_baseline.estimate(
            Y=torch.zeros_like(H_ls_tensor),
            X_pilot=torch.zeros(H_ls_batch.shape[0], self.M, self.N, 
                               dtype=torch.complex64, device=self.device),
            snr_db=snr_db,
            use_pilot_init=True,
            H_ls_precomputed=H_ls_tensor
        )
        return H_est.cpu().numpy().astype(np.complex64)
    
    def _dispatch_estimate(self, H_ls_batch: np.ndarray, H_true_batch: np.ndarray, 
                           snr_db: float) -> np.ndarray:
        """根据当前mode分发信道估计"""
        mode = getattr(self, 'mode', 'diffusion')
        if mode == 'perfect':
            return H_true_batch.copy()
        elif mode == 'ls':
            return H_ls_batch.copy()
        elif mode == 'mmse':
            return self._estimate_with_mmse(H_ls_batch, snr_db)
        elif mode == 'channelnet':
            return self._estimate_with_channelnet(H_ls_batch, snr_db)
        elif mode == 'unet':
            return self._estimate_with_unet(H_ls_batch, snr_db)
        elif mode == 'diffusion':
            return self._estimate_with_diffusion(H_ls_batch, snr_db)
        else:
            raise ValueError(f"未知mode: {mode}")

    def compute_all_snr_ber_maps(
        self,
        data_dir: str,
        split: str,
        snr_list: list,
        n_samples: int = 100,
        use_diffusion: bool = True,
        use_perfect_csi: bool = False
    ) -> Dict[float, np.ndarray]:
        """SNR-matched + per-sample NMSE/reg方法计算BER热力图
        
        与evaluate_ber.py完全一致的信号链：
        1. 对每个eval_snr，只用label_snr==eval_snr的样本
        2. 每个样本独立计算NMSE和正则化
        3. 离群保护：diffusion NMSE > LS NMSE时回退到LS
        
        Returns:
            dict: {snr: ber_map}
        """
        split_dir = os.path.join(data_dir, split)
        channels = np.load(os.path.join(split_dir, 'channels_clean.npy'), mmap_mode='r')
        H_noisy = np.load(os.path.join(split_dir, 'H_noisy.npy'), mmap_mode='r')
        labels = np.load(os.path.join(split_dir, 'labels.npy'))
        power_factors = np.load(os.path.join(split_dir, 'power_factors.npy'))
        
        mode = getattr(self, 'mode', 'diffusion' if use_diffusion else ('perfect' if use_perfect_csi else 'ls'))
        mode_display = mode.upper()
        print(f"\nSNR-matched模式 [{mode_display}]: eval SNRs={snr_list}")
        
        data_positions = np.where(self.data_mask)
        n_data = len(data_positions[0])
        qpsk = np.array([1+1j, 1-1j, -1+1j, -1-1j]) / np.sqrt(2)
        tx_use = 0
        
        ber_maps = {}
        nmse_threshold = 0.5  # -3dB
        batch_size = 10
        
        # ========== Phase 1: 预扫描 — 估计信道 + 识别离群样本 ==========
        print(f"\n--- Phase 1: 预扫描NMSE (阈值={nmse_threshold}) ---")
        cached = {}
        
        for eval_snr in snr_list:
            snr_mask = (labels[:, 2] == eval_snr) & (power_factors > 1e-8)
            valid_indices = np.where(snr_mask)[0]
            
            if len(valid_indices) == 0:
                print(f"  SNR={eval_snr:.0f}dB: 无匹配样本")
                cached[eval_snr] = None
                continue
            
            np.random.seed(42)
            if len(valid_indices) > n_samples:
                selected = np.random.choice(valid_indices, n_samples, replace=False)
            else:
                selected = valid_indices
            
            # batch估计所有样本
            all_H_est, all_H_true, all_H_ls = [], [], []
            for start_idx in tqdm(range(0, len(selected), batch_size),
                                  desc=f"  SNR={eval_snr:.0f}dB [{mode}]"):
                end_idx = min(start_idx + batch_size, len(selected))
                bi = selected[start_idx:end_idx]
                H_true_b = np.array([channels[i] for i in bi])
                H_ls_b = np.array([H_noisy[i] for i in bi])
                H_est_b = self._dispatch_estimate(H_ls_b, H_true_b, eval_snr)
                all_H_est.append(H_est_b)
                all_H_true.append(H_true_b)
                all_H_ls.append(H_ls_b)
            
            all_H_est = np.concatenate(all_H_est, axis=0)
            all_H_true = np.concatenate(all_H_true, axis=0)
            all_H_ls = np.concatenate(all_H_ls, axis=0)
            
            # per-sample NMSE + 离群标记
            n_total = len(selected)
            nmse_est_arr = np.zeros(n_total)
            nmse_ls_arr = np.zeros(n_total)
            good_mask = np.ones(n_total, dtype=bool)
            
            for i in range(n_total):
                h_pwr = np.mean(np.abs(all_H_true[i]) ** 2)
                if h_pwr < 1e-10:
                    good_mask[i] = False
                    continue
                nmse_est_arr[i] = np.mean(np.abs(all_H_est[i] - all_H_true[i]) ** 2) / h_pwr
                nmse_ls_arr[i] = np.mean(np.abs(all_H_ls[i] - all_H_true[i]) ** 2) / h_pwr
                if nmse_est_arr[i] > nmse_threshold:
                    good_mask[i] = False
            
            n_good = int(np.sum(good_mask))
            print(f"    → {n_good}/{n_total} 好样本 (跳过{n_total - n_good}个离群)")
            
            cached[eval_snr] = {
                'selected': selected,
                'H_est': all_H_est, 'H_true': all_H_true, 'H_ls': all_H_ls,
                'good_mask': good_mask,
                'nmse_est': nmse_est_arr, 'nmse_ls': nmse_ls_arr,
            }
        
        # 确定统一样本数
        valid_snrs = [s for s in snr_list if cached.get(s) is not None]
        n_good_per_snr = {s: int(np.sum(cached[s]['good_mask'])) for s in valid_snrs}
        n_use = min(n_good_per_snr.values()) if n_good_per_snr else 0
        print(f"\n统一样本数: {n_use}  (各SNR好样本: {n_good_per_snr})")
        
        # ========== Phase 2: 用统一数量的好样本计算BER ==========
        print(f"\n--- Phase 2: 计算BER (每SNR {n_use} 样本) ---")
        
        for eval_snr in snr_list:
            if cached.get(eval_snr) is None:
                ber_maps[eval_snr] = np.full((self.M, self.N), np.nan)
                continue
            
            d = cached[eval_snr]
            good_idx = np.where(d['good_mask'])[0][:n_use]
            
            print(f"\n  SNR={eval_snr:.0f}dB [{mode}]: {len(good_idx)} 样本")
            
            total_errors = np.zeros((self.M, self.N), dtype=np.int64)
            total_counts = np.zeros((self.M, self.N), dtype=np.int64)
            n_fallback = 0
            noise_var = 10 ** (-eval_snr / 10)
            
            for idx in good_idx:
                H_true = d['H_true'][idx]
                H_est = d['H_est'][idx].copy()
                H_ls = d['H_ls'][idx]
                h_pwr = np.mean(np.abs(H_true) ** 2)
                nmse_diff = d['nmse_est'][idx]
                nmse_ls = d['nmse_ls'][idx]
                sample_id = d['selected'][idx]
                
                # diffusion回退LS
                if use_diffusion and nmse_diff > nmse_ls:
                    H_est = H_ls.copy()
                    nmse_use = nmse_ls
                    n_fallback += 1
                else:
                    nmse_use = nmse_diff if (use_diffusion and not use_perfect_csi) else 0.0
                
                # 频域信道
                G_true = np.fft.fft2(H_true.astype(np.complex64), axes=(-2, -1))
                G_est = np.fft.fft2(H_est.astype(np.complex64), axes=(-2, -1))
                
                # 生成符号
                np.random.seed(sample_id * 1000 + int(eval_snr))
                tx_idx = np.random.randint(0, 4, n_data)
                tx_sym = qpsk[tx_idx]
                X_dd = np.zeros((self.M, self.N), dtype=np.complex64)
                X_dd[self.data_mask] = tx_sym
                X_fft = np.fft.fft2(X_dd)
                
                # SIMO传输 + 噪声
                Y_dd = np.zeros((self.n_rx, self.M, self.N), dtype=np.complex64)
                for r in range(self.n_rx):
                    Y_dd[r] = np.fft.ifft2(G_true[r, tx_use] * X_fft)
                Y_dd += np.sqrt(noise_var / 2) * (
                    np.random.randn(self.n_rx, self.M, self.N) + 
                    1j * np.random.randn(self.n_rx, self.M, self.N)
                )
                Y_dd = Y_dd.astype(np.complex64)
                
                # per-sample MRC均衡
                Y_fft = np.fft.fft2(Y_dd, axes=(-2, -1))
                reg = noise_var + nmse_use * h_pwr
                
                G_tx = G_est[:, tx_use]  # [n_rx, M, N]
                numer = np.sum(np.conj(G_tx) * Y_fft, axis=0)
                denom = np.sum(np.abs(G_tx) ** 2, axis=0) + reg
                X_hat = np.fft.ifft2(numer / denom)
                
                # 解调
                rx_data = X_hat[self.data_mask]
                tx_bits = ((np.real(tx_sym) > 0).astype(int) * 2 + 
                          (np.imag(tx_sym) > 0).astype(int))
                rx_bits = ((np.real(rx_data) > 0).astype(int) * 2 + 
                          (np.imag(rx_data) > 0).astype(int))
                
                # per-position统计
                for i in range(n_data):
                    k, l = data_positions[0][i], data_positions[1][i]
                    total_counts[k, l] += 1
                    if tx_bits[i] != rx_bits[i]:
                        total_errors[k, l] += 1
            
            # BER map
            ber_map = np.zeros((self.M, self.N))
            valid = total_counts > 0
            ber_map[valid] = total_errors[valid] / total_counts[valid]
            ber_map[~self.data_mask] = np.nan
            
            data_ber = ber_map[self.data_mask]
            print(f"    BER={np.nanmean(data_ber):.4e}, "
                  f"范围=[{np.nanmin(data_ber):.4e}, {np.nanmax(data_ber):.4e}]"
                  f"{f', 回退LS={n_fallback}' if n_fallback > 0 else ''}")
            ber_maps[eval_snr] = ber_map
        
        # 释放缓存
        del cached
        return ber_maps
    
    def _estimate_with_diffusion(
        self, 
        H_ls_batch: np.ndarray, 
        snr_db: float
    ) -> np.ndarray:
        """使用扩散模型进行信道估计"""
        batch_size = H_ls_batch.shape[0]
        
        # 转换为torch tensor
        H_ls_tensor = torch.from_numpy(H_ls_batch).to(self.device)
        
        # 创建dummy Y和X_pilot (不会使用，因为提供了H_ls_precomputed)
        Y_dummy = torch.zeros(batch_size, self.n_rx, self.n_tx, self.M, self.N, 
                              dtype=torch.complex64, device=self.device)
        X_pilot_dummy = torch.zeros(batch_size, self.M, self.N,
                                    dtype=torch.complex64, device=self.device)
        
        # 调用estimate方法，使用预计算的H_ls
        H_est_complex, _ = self.estimator.estimate(
            Y=Y_dummy,
            X_pilot=X_pilot_dummy,
            snr_db=snr_db,
            use_pilot_init=True,
            H_ls_precomputed=H_ls_tensor
        )
        
        return H_est_complex.cpu().numpy().astype(np.complex64)
    
    def plot_ber_heatmap(
        self,
        ber_map: np.ndarray,
        snr_db: float,
        save_path: str,
        title: str = None
    ):
        """绘制单个BER热力图"""
        fig, ax = plt.subplots(figsize=(22, 12))
        
        # 固定颜色范围，便于跨SNR比较
        ber_min, ber_max = 1e-5, 0.5
        
        # 使用对数色标
        ber_plot = ber_map.copy()
        ber_plot[ber_plot == 0] = ber_min / 10  # BER=0用更小值（显示为深蓝）
        ber_plot[np.isnan(ber_plot)] = ber_min / 100  # Guard区域
        
        # 创建对数归一化
        norm = mcolors.LogNorm(vmin=ber_min, vmax=ber_max)
        
        # 通信领域传统惯例：冷-热色标
        # 低 BER (10^-5 到 10^-3): 深蓝 -> 浅绿 (冷色, 好性能)
        # 高 BER (10^-2 到 10^-1): 橙 -> 深红 (暖色, 差性能)
        im = ax.imshow(
            ber_plot, 
            aspect='auto',
            cmap='coolwarm',  # 冷-热色标：蓝(低)->红(高)
            norm=norm,
            origin='lower',
            extent=[0, self.N, 0, self.M]
        )
        
        # Guard区域边界
        pilot_k, pilot_l = self.M // 2, self.N // 2
        guard_rect = plt.Rectangle(
            (pilot_l - self.guard_dl, pilot_k - self.guard_dk),
            2 * self.guard_dl + 1,
            2 * self.guard_dk + 1,
            fill=False,
            edgecolor='cyan',
            linewidth=2,
            linestyle='--',
            label='Guard Region'
        )
        ax.add_patch(guard_rect)
        
        # 颜色条
        cbar = plt.colorbar(im, ax=ax, label='BER')
        cbar.set_label('Bit Error Rate', fontsize=42)
        cbar.ax.tick_params(labelsize=32)
        
        # 标签
        ax.set_xlabel('Delay Index (l)', fontsize=42)
        ax.set_ylabel('Doppler Index (k)', fontsize=42)
        ax.tick_params(axis='both', labelsize=32)
        
        if title:
            ax.set_title(title, fontsize=44)
        else:
            ax.set_title(f'Per-Subcarrier BER Heatmap (SNR={snr_db}dB)', fontsize=44)
        
        ax.legend(loc='upper right')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ 保存: {save_path}")
    
    def plot_comparison(
        self,
        ber_maps: Dict[float, np.ndarray],
        save_path: str
    ):
        """绘制多SNR对比图"""
        n_snr = len(ber_maps)
        fig, axes = plt.subplots(1, n_snr, figsize=(10*n_snr, 12))
        
        if n_snr == 1:
            axes = [axes]
        
        # 固定颜色范围，便于跨SNR比较
        ber_min, ber_max = 1e-5, 0.5
        norm = mcolors.LogNorm(vmin=ber_min, vmax=ber_max)
        
        for idx, (snr, ber_map) in enumerate(sorted(ber_maps.items())):
            ax = axes[idx]
            
            ber_plot = ber_map.copy()
            ber_plot[ber_plot == 0] = ber_min / 10
            ber_plot[np.isnan(ber_plot)] = ber_min / 100
            
            im = ax.imshow(
                ber_plot,
                aspect='auto',
                cmap='coolwarm',  # 冷-热色标
                norm=norm,
                origin='lower',
                extent=[0, self.N, 0, self.M]
            )
            
            # Guard区域
            pilot_k, pilot_l = self.M // 2, self.N // 2
            guard_rect = plt.Rectangle(
                (pilot_l - self.guard_dl, pilot_k - self.guard_dk),
                2 * self.guard_dl + 1,
                2 * self.guard_dk + 1,
                fill=False,
                edgecolor='cyan',
                linewidth=2,
                linestyle='--'
            )
            ax.add_patch(guard_rect)
            
            # 统计信息
            data_ber = ber_map[self.data_mask]
            avg_ber = np.nanmean(data_ber)
            high_ber_ratio = np.sum(data_ber > 0.1) / len(data_ber) * 100
            
            ax.set_xlabel('Delay Index', fontsize=48)
            ax.tick_params(axis='both', labelsize=38)
            if idx == 0:
                ax.set_ylabel('Doppler Index', fontsize=48)
            ax.set_title(f'SNR={snr}dB\nAvg BER={avg_ber:.2e}', fontsize=46)
        
        # 共享颜色条
        fig.subplots_adjust(right=0.92)
        cbar_ax = fig.add_axes([0.94, 0.15, 0.02, 0.7])
        cbar = fig.colorbar(im, cax=cbar_ax)
        cbar.set_label('Bit Error Rate', fontsize=48)
        cbar.ax.tick_params(labelsize=38)
        
        plt.tight_layout(rect=[0, 0, 0.92, 0.90])
        plt.suptitle('Per-Subcarrier BER Comparison Across SNR', fontsize=56, y=0.98)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ 保存对比图: {save_path}")
    
    def analyze_high_ber_regions(self, ber_map: np.ndarray, snr_db: float):
        """分析高BER区域的分布"""
        print(f"\n=== SNR={snr_db}dB 高BER区域分析 ===")
        
        data_ber = ber_map.copy()
        data_ber[~self.data_mask] = np.nan
        
        # 按Doppler分组统计
        print("\n按Doppler分组的平均BER:")
        doppler_ber = []
        for k in range(self.M):
            row_ber = data_ber[k, :]
            valid = ~np.isnan(row_ber)
            if valid.sum() > 0:
                doppler_ber.append(np.mean(row_ber[valid]))
            else:
                doppler_ber.append(np.nan)
        
        doppler_ber = np.array(doppler_ber)
        
        # 找出高BER的Doppler区域
        high_doppler = np.where(doppler_ber > 0.05)[0]
        if len(high_doppler) > 0:
            print(f"  高BER Doppler indices (>5%): {high_doppler.tolist()}")
            print(f"  对应BER: {doppler_ber[high_doppler].tolist()}")
        
        # 按Delay分组统计
        print("\n按Delay分组的平均BER:")
        delay_ber = []
        for l in range(self.N):
            col_ber = data_ber[:, l]
            valid = ~np.isnan(col_ber)
            if valid.sum() > 0:
                delay_ber.append(np.mean(col_ber[valid]))
            else:
                delay_ber.append(np.nan)
        
        delay_ber = np.array(delay_ber)
        
        # 找出高BER的Delay区域
        high_delay = np.where(delay_ber > 0.05)[0]
        if len(high_delay) > 0:
            print(f"  高BER Delay indices (>5%): {high_delay.tolist()}")
        
        # Guard边缘分析
        pilot_k, pilot_l = self.M // 2, self.N // 2
        edge_k = [pilot_k - self.guard_dk - 1, pilot_k + self.guard_dk + 1]
        edge_l = [pilot_l - self.guard_dl - 1, pilot_l + self.guard_dl + 1]
        
        print(f"\nGuard边缘BER:")
        for k in edge_k:
            if 0 <= k < self.M:
                edge_ber = data_ber[k, :]
                valid = ~np.isnan(edge_ber)
                if valid.sum() > 0:
                    print(f"  Doppler k={k}: BER={np.mean(edge_ber[valid]):.4e}")


def main():
    parser = argparse.ArgumentParser(description='Per-Subcarrier BER Heatmap')
    parser.add_argument('--checkpoint', type=str, default='../data/models/best_model.pth',
                       help='扩散模型checkpoint路径')
    parser.add_argument('--mode', type=str, default='diffusion',
                       choices=['diffusion', 'ls', 'mmse', 'channelnet', 'unet', 'perfect'],
                       help='信道估计模式')
    parser.add_argument('--baseline_ckpt', type=str, default=None,
                       help='基线模型checkpoint路径(channelnet/unet需要)')
    parser.add_argument('--data_dir', type=str, default='../data/multiclass',
                       help='数据目录')
    parser.add_argument('--split', type=str, default='test_seen',
                       help='数据集split')
    parser.add_argument('--n_samples', type=int, default=200,
                       help='测试样本数')
    parser.add_argument('--snr_list', type=float, nargs='+', default=[0, 3, 5, 8, 10],
                       help='SNR值列表')
    parser.add_argument('--output_dir', type=str, default='plots',
                       help='输出目录')
    parser.add_argument('--gpu', type=int, default=0,
                       help='GPU ID')
    
    args = parser.parse_args()
    
    # 输出子目录按mode区分
    output_dir = os.path.join(args.output_dir, f'ber_{args.mode}')
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建分析器（扩散模型始终加载，因为它提供了OTFSChannelEstimator基础设施）
    analyzer = PerSubcarrierBERAnalyzer(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        gpu_id=args.gpu
    )
    
    # 设置估计模式
    analyzer.set_mode(args.mode, args.baseline_ckpt)
    
    # 计算BER热力图
    ber_maps = analyzer.compute_all_snr_ber_maps(
        args.data_dir,
        args.split,
        snr_list=args.snr_list,
        n_samples=args.n_samples,
        use_diffusion=(args.mode == 'diffusion')
    )
    
    mode_label = args.mode.upper()
    for snr, ber_map in sorted(ber_maps.items()):
        save_path = os.path.join(output_dir, f'ber_heatmap_{args.mode}_snr{int(snr)}.png')
        analyzer.plot_ber_heatmap(ber_map, snr, save_path, 
                                  title=f'{mode_label} Per-Subcarrier BER (SNR={snr}dB)')
        analyzer.analyze_high_ber_regions(ber_map, snr)
    
    comparison_path = os.path.join(output_dir, f'ber_heatmap_{args.mode}_comparison.png')
    analyzer.plot_comparison(ber_maps, comparison_path)
    
    print("\n" + "="*60)
    print(f"分析完成！模式: {mode_label}")
    print(f"输出目录: {output_dir}")
    print("="*60)


if __name__ == '__main__':
    main()
