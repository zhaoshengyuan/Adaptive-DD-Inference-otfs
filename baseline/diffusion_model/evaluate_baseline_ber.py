#!/usr/bin/env python3
"""
BER对比评估: Perfect CSI / Diffusion / ChannelNet / MMSE / LS

评估方法:
  - SNR-matched采样
  - Per-sample NMSE/正则化
  - 离群保护 (NMSE > -3dB → 跳过)
  - MRC频域均衡 + QPSK解调

输出:
  1. BER vs SNR 对比曲线（5条线）
  2. 各方法的NMSE对比
"""

import os
import sys
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

# 路径设置
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'baselines'))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'baselines', 'dl_models'))

from config import get_configs
from inference import OTFSChannelEstimator
from baseline_models import MMSEEstimator
from channelnet import ChannelNetEstimator

# 数据集类别映射
SPEED_VALUES = list(range(10, 121, 10))  # [10, 20, ..., 120]
SNR_VALUES = [0, 3, 5, 8, 10]


def evaluate_ber_comparison(
    diffusion_ckpt: str,
    channelnet_ckpt: str,
    data_dir: str,
    split: str = 'test_seen',
    snr_list: list = None,
    n_samples: int = 200,
    gpu_id: int = 0,
    output_dir: str = 'plots'
):
    """
    对比评估 BER: Perfect CSI / Diffusion / ChannelNet / MMSE / LS
    """
    if snr_list is None:
        snr_list = [0, 3, 5, 8, 10]
    
    os.makedirs(output_dir, exist_ok=True)
    
    configs = get_configs()
    configs['training'].gpu_id = gpu_id
    configs['inference'].num_inference_steps = 5
    
    # OTFS参数
    M = configs['otfs'].n_doppler   # 64
    N = configs['otfs'].n_delay     # 128
    n_rx = configs['otfs'].n_rx     # 4
    n_tx = configs['otfs'].n_tx     # 4
    tx_use = 0
    
    # 数据/guard掩码
    from otfs_pilot import OTFSPilotGenerator
    pilot_gen = OTFSPilotGenerator(
        n_doppler=M, n_delay=N,
        pattern=configs['otfs'].pilot_pattern,
        pilot_power=configs['otfs'].pilot_power,
        k_max=configs['otfs'].k_max,
        l_max=configs['otfs'].l_max,
        pilot_position=configs['otfs'].pilot_position
    )
    guard_mask = pilot_gen.guard_mask  # [M, N] float64
    data_mask = (guard_mask < 0.5)     # bool, True = 数据位置
    n_data = int(data_mask.sum())
    
    # QPSK星座
    qpsk = np.array([1+1j, 1-1j, -1+1j, -1-1j]) / np.sqrt(2)
    
    # 加载数据
    split_dir = os.path.join(data_dir, split)
    channels = np.load(os.path.join(split_dir, 'channels_clean.npy'), mmap_mode='r')
    H_noisy_all = np.load(os.path.join(split_dir, 'H_noisy.npy'), mmap_mode='r')
    labels = np.load(os.path.join(split_dir, 'labels.npy'))
    power_factors = np.load(os.path.join(split_dir, 'power_factors.npy'))
    
    # 检测H_noisy格式
    sample_h = H_noisy_all[0]
    h_noisy_is_complex = np.iscomplexobj(sample_h)
    print(f"\n数据: {split_dir}, 总样本: {len(labels)}")
    print(f"H_noisy格式: {'complex64' if h_noisy_is_complex else 'float32(实虚拼接)'}, shape={sample_h.shape}")
    
    device = f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu'
    
    # 加载估计器
    print("\n--- 加载扩散模型 ---")
    diff_estimator = OTFSChannelEstimator(configs, diffusion_ckpt)
    
    print("\n--- 加载ChannelNet ---")
    cnet_estimator = ChannelNetEstimator(channelnet_ckpt, device=device)
    
    print("\n--- MMSE估计器（无需模型）---")
    mmse_estimator = MMSEEstimator()
    
    # 方法列表
    methods = ['Perfect CSI', 'Diffusion', 'ChannelNet', 'MMSE', 'LS']
    results = {m: {'ber': [], 'nmse': []} for m in methods}
    
    for eval_snr in snr_list:
        print(f"\n{'='*60}")
        print(f"  评估 SNR = {eval_snr} dB")
        print(f"{'='*60}")
        
        # SNR-matched采样
        snr_mask = (labels[:, 2] == eval_snr) & (power_factors > 1e-8)
        valid_idx = np.where(snr_mask)[0]
        
        np.random.seed(42 + int(eval_snr))
        if len(valid_idx) > n_samples:
            sel_idx = np.random.choice(valid_idx, n_samples, replace=False)
        else:
            sel_idx = valid_idx
        
        print(f"  样本数: {len(sel_idx)}")
        
        total_errors = {m: 0 for m in methods}
        total_bits = {m: 0 for m in methods}
        nmse_list = {m: [] for m in methods}
        n_skip_total = 0
        n_valid = 0
        noise_var = 10 ** (-eval_snr / 10)
        
        for idx in tqdm(sel_idx, desc=f"SNR={eval_snr}dB"):
            # 加载数据
            H_true = channels[idx].copy()  # [n_rx, n_tx, M, N] complex
            H_ls_raw = H_noisy_all[idx].copy()
            
            # 转换H_ls为复数格式
            if h_noisy_is_complex:
                H_ls = H_ls_raw
            else:
                H_ls = H_ls_raw[:n_rx] + 1j * H_ls_raw[n_rx:]
            
            h_pwr = np.mean(np.abs(H_true) ** 2)
            if h_pwr < 1e-10:
                n_skip_total += 1
                continue
            
            # ===== 统一过滤：LS NMSE > -2.0dB → 整个样本跳过 =====
            # 借鉴 OUTLIER_FILTER_GUIDE ③ 策略
            nmse_ls = np.mean(np.abs(H_ls - H_true) ** 2) / h_pwr
            nmse_ls_db = 10 * np.log10(max(nmse_ls, 1e-30))
            if np.isnan(nmse_ls_db) or np.isinf(nmse_ls_db) or nmse_ls_db > -2.0:
                n_skip_total += 1
                continue
            
            n_valid += 1
            
            # 提取速度用于扩散模型条件嵌入
            speed_kmh = float(labels[idx, 1])
            
            # class_id计算
            speed_idx = SPEED_VALUES.index(int(speed_kmh))
            snr_idx = SNR_VALUES.index(int(eval_snr))
            class_id_val = speed_idx * len(SNR_VALUES) + snr_idx
            class_id = torch.tensor([class_id_val], device=device)
            
            # 转换为Torch tensor [1, n_rx, n_tx, M, N]
            H_ls_torch = torch.from_numpy(H_ls).unsqueeze(0).to(device)
            
            # ========== 各方法估计（只对通过过滤的样本）==========
            with torch.no_grad():
                # 扩散模型
                H_diff, _ = diff_estimator.estimate(
                    Y=None, X_pilot=None, class_id=class_id,
                    speed_kmh=speed_kmh, snr_db=float(eval_snr),
                    H_ls_precomputed=H_ls_torch)
                H_diff_np = H_diff[0].cpu().numpy()
                
                # ChannelNet
                H_cnet = cnet_estimator.estimate(H_ls_torch)
                H_cnet_np = H_cnet[0].cpu().numpy()
                
                # MMSE
                H_mmse = mmse_estimator.estimate(H_ls_torch, snr_db=float(eval_snr))
                H_mmse_np = H_mmse[0].cpu().numpy()
            
            # NMSE计算
            nmse_diff = np.mean(np.abs(H_diff_np - H_true) ** 2) / h_pwr
            nmse_cnet = np.mean(np.abs(H_cnet_np - H_true) ** 2) / h_pwr
            nmse_mmse = np.mean(np.abs(H_mmse_np - H_true) ** 2) / h_pwr
            
            method_ests = {
                'Perfect CSI': (H_true, 0.0),
                'Diffusion': (H_diff_np, nmse_diff),
                'ChannelNet': (H_cnet_np, nmse_cnet),
                'MMSE': (H_mmse_np, nmse_mmse),
                'LS': (H_ls, nmse_ls),
            }
            
            for method, (H_est, nmse_val) in method_ests.items():
                nmse_list[method].append(nmse_val)
                
                # 频域信道
                G_true = np.fft.fft2(H_true.astype(np.complex64), axes=(-2, -1))
                G_est = np.fft.fft2(H_est.astype(np.complex64), axes=(-2, -1))
                
                # 生成QPSK符号
                np.random.seed(idx * 1000 + int(eval_snr))
                tx_idx = np.random.randint(0, 4, n_data)
                tx_symbols = qpsk[tx_idx]
                
                X_dd = np.zeros((M, N), dtype=np.complex64)
                X_dd[data_mask] = tx_symbols
                X_fft = np.fft.fft2(X_dd)
                
                # SIMO传输 + 加噪
                Y_dd = np.zeros((n_rx, M, N), dtype=np.complex64)
                for r in range(n_rx):
                    Y_clean = np.fft.ifft2(G_true[r, tx_use] * X_fft)
                    noise = np.sqrt(noise_var / 2) * (
                        np.random.randn(M, N) + 1j * np.random.randn(M, N))
                    Y_dd[r] = Y_clean + noise
                
                # MRC均衡
                Y_fft = np.fft.fft2(Y_dd, axes=(-2, -1))
                reg = noise_var + nmse_val * h_pwr
                G_tx = G_est[:, tx_use]  # [n_rx, M, N]
                numer = np.sum(np.conj(G_tx) * Y_fft, axis=0)
                denom = np.sum(np.abs(G_tx) ** 2, axis=0) + reg
                X_hat_fft = numer / denom
                X_hat_dd = np.fft.ifft2(X_hat_fft)
                
                # 解调
                X_hat_data = X_hat_dd[data_mask]
                
                # QPSK硬判决
                tx_bits = np.zeros(len(tx_symbols) * 2, dtype=int)
                tx_bits[0::2] = (tx_symbols.real < 0).astype(int)
                tx_bits[1::2] = (tx_symbols.imag < 0).astype(int)
                
                rx_bits = np.zeros(len(X_hat_data) * 2, dtype=int)
                rx_bits[0::2] = (X_hat_data.real < 0).astype(int)
                rx_bits[1::2] = (X_hat_data.imag < 0).astype(int)
                
                total_errors[method] += np.sum(tx_bits != rx_bits)
                total_bits[method] += len(tx_bits)
        
        # 汇总结果
        if n_skip_total > 0:
            print(f"  ⚠ 统一过滤: 跳过{n_skip_total}个异常样本 (有效:{n_valid}/{len(sel_idx)})")
        for method in methods:
            if total_bits[method] > 0:
                ber = total_errors[method] / total_bits[method]
            else:
                ber = 0.5
            avg_nmse = np.mean(nmse_list[method]) if nmse_list[method] else 1.0
            avg_nmse_db = 10 * np.log10(max(avg_nmse, 1e-30))
            
            results[method]['ber'].append(ber)
            results[method]['nmse'].append(avg_nmse_db)
            
            print(f"  {method:12s}: BER={ber:.4e}, NMSE={avg_nmse_db:.2f}dB")
    
    # ==================== 绘图 ====================
    print(f"\n{'='*60}")
    print("  绘制对比图")
    print(f"{'='*60}")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    styles = {
        'Perfect CSI': ('k',       '--', 's', 'Perfect CSI'),
        'Diffusion':   ('#2c3e50', '-',  'o', 'Diffusion (Ours)'),
        'ChannelNet':  ('#e74c3c', '-',  '^', 'ChannelNet'),
        'MMSE':        ('#9b59b6', '-',  'D', 'MMSE'),
        'LS':          ('#27ae60', '--', 'v', 'LS'),
    }
    
    for method in methods:
        color, ls, marker, label = styles[method]
        ber_vals = results[method]['ber']
        ber_plot = [max(b, 1e-6) for b in ber_vals]
        ax1.semilogy(snr_list, ber_plot, color=color, linestyle=ls, 
                     marker=marker, markersize=8, linewidth=2, label=label)
    
    ax1.set_xlabel('SNR (dB)', fontsize=13)
    ax1.set_ylabel('BER', fontsize=13)
    ax1.set_title(f'BER vs SNR ({split})', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, which='both', alpha=0.3)
    ax1.set_ylim([1e-6, 1])
    ax1.tick_params(axis='both', labelsize=11)
    
    for method in methods:
        if method == 'Perfect CSI':
            continue
        color, ls, marker, label = styles[method]
        ax2.plot(snr_list, results[method]['nmse'], color=color, linestyle=ls,
                 marker=marker, markersize=8, linewidth=2, label=label)
    
    ax2.set_xlabel('SNR (dB)', fontsize=13)
    ax2.set_ylabel('NMSE (dB)', fontsize=13)
    ax2.set_title(f'Channel Estimation NMSE vs SNR ({split})', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(axis='both', labelsize=11)
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, f'ber_comparison_{split}.png')
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"  保存: {save_path}")
    
    # 打印结果表格
    print(f"\n{'='*85}")
    header = f"{'SNR':>5s}"
    for m in methods:
        header += f"  {m:>14s}"
    print(header)
    print("-" * 85)
    for i, snr in enumerate(snr_list):
        row = f"{snr:>4d}dB"
        for m in methods:
            row += f"  {results[m]['ber'][i]:>14.4e}"
        print(row)
    print(f"{'='*85}")
    
    # 保存结果
    result_path = os.path.join(output_dir, f'ber_comparison_{split}.txt')
    with open(result_path, 'w') as f:
        f.write(f"BER Comparison ({split})\n")
        f.write("=" * 85 + "\n\n")
        f.write(f"Methods: {', '.join(methods)}\n\n")
        f.write(f"BER:\n")
        f.write(header + "\n" + "-" * 85 + "\n")
        for i, snr in enumerate(snr_list):
            row = f"{snr:>4d}dB"
            for m in methods:
                row += f"  {results[m]['ber'][i]:>14.4e}"
            f.write(row + "\n")
        f.write(f"\nNMSE (dB):\n")
        nmse_header = f"{'SNR':>5s}"
        for m in methods:
            if m != 'Perfect CSI':
                nmse_header += f"  {m:>14s}"
        f.write(nmse_header + "\n" + "-" * 85 + "\n")
        for i, snr in enumerate(snr_list):
            row = f"{snr:>4d}dB"
            for m in methods:
                if m != 'Perfect CSI':
                    row += f"  {results[m]['nmse'][i]:>14.2f}"
            f.write(row + "\n")
    
    print(f"  结果保存: {result_path}")
    return results


def main():
    parser = argparse.ArgumentParser(description='BER对比评估: LS/MMSE/ChannelNet/Diffusion/Perfect CSI')
    parser.add_argument('--diffusion_ckpt', type=str, 
                        default='../data/models/best_model.pth')
    parser.add_argument('--channelnet_ckpt', type=str,
                        default='../data/models/baseline_channelnet/best_model.pth')
    parser.add_argument('--data_dir', type=str, default='../data/multiclass')
    parser.add_argument('--split', type=str, default='test_seen')
    parser.add_argument('--n_samples', type=int, default=200)
    parser.add_argument('--snr_list', type=float, nargs='+', default=[0, 3, 5, 8, 10])
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--output_dir', type=str, default='plots')
    args = parser.parse_args()
    
    evaluate_ber_comparison(
        diffusion_ckpt=args.diffusion_ckpt,
        channelnet_ckpt=args.channelnet_ckpt,
        data_dir=args.data_dir,
        split=args.split,
        snr_list=args.snr_list,
        n_samples=args.n_samples,
        gpu_id=args.gpu,
        output_dir=args.output_dir
    )


if __name__ == '__main__':
    main()
