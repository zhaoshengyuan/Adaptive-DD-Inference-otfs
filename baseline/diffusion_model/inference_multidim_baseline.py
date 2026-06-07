#!/usr/bin/env python3
"""
基线模型多维度推理评估 - 生成速度×SNR热力图
与 inference_multidim.py 格式完全一致，方便对比
"""
import os
import sys
import argparse
import json
import torch
import numpy as np
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from inference_baseline import BaselineChannelEstimator
from config import get_configs


def evaluate_multidim_baseline(estimator, test_data_path, samples_per_config=20):
    """基线模型多维度评估：速度 × SNR"""
    print("\n" + "="*80)
    print("基线模型 多维度评估：速度 × SNR")
    print("="*80)

    # 加载metadata
    parent_metadata_path = os.path.join(os.path.dirname(test_data_path), 'metadata.json')
    if os.path.exists(parent_metadata_path):
        with open(parent_metadata_path, 'r') as f:
            metadata = json.load(f)
        split_name = os.path.basename(test_data_path)
        if isinstance(metadata.get('data_shape'), dict):
            shape = tuple(metadata['data_shape'].get(split_name, list(metadata['data_shape'].values())[0]))
        else:
            shape = tuple(metadata['data_shape'])
        print(f"✓ 数据结构: {split_name}")
    else:
        raise FileNotFoundError(f"找不到metadata.json: {test_data_path}")

    # 加载数据
    channels = np.load(os.path.join(test_data_path, 'channels_clean.npy'), mmap_mode='r')
    labels = np.load(os.path.join(test_data_path, 'labels.npy'))
    power_factors = np.load(os.path.join(test_data_path, 'power_factors.npy'))
    H_noisy = np.load(os.path.join(test_data_path, 'H_noisy.npy'), mmap_mode='r')

    print(f"✓ 数据形状: {shape}, 总样本数: {shape[0]}")

    SPEED_VALUES = list(range(10, 121, 10))
    SNR_VALUES = [0, 3, 5, 8, 10]

    # 按(速度, SNR)收集样本
    print(f"\n收集样本：每个配置最多{samples_per_config}个（跳过零功率样本）")
    samples_by_config = {}
    for speed in SPEED_VALUES:
        for snr in SNR_VALUES:
            speed_mask = np.abs(labels[:, 1] - speed) < 0.1
            snr_mask = np.abs(labels[:, 2] - snr) < 0.1
            power_mask = power_factors > 1e-8
            matching = np.where(speed_mask & snr_mask & power_mask)[0]
            actual = min(samples_per_config, len(matching))
            if actual > 0:
                selected = np.random.choice(matching, actual, replace=False)
                samples_by_config[(speed, snr)] = selected
            else:
                print(f"  警告: 速度{speed}km/h, SNR{snr}dB 无匹配样本")

    # 评估
    results_baseline = np.zeros((len(SPEED_VALUES), len(SNR_VALUES)))
    results_ls = np.zeros((len(SPEED_VALUES), len(SNR_VALUES)))
    results = {}

    for i, speed in enumerate(SPEED_VALUES):
        for j, snr in enumerate(SNR_VALUES):
            key = (speed, snr)
            if key not in samples_by_config:
                continue

            indices = samples_by_config[key]
            nmse_bl_list = []
            nmse_ls_list = []

            for idx in tqdm(indices, desc=f"速度{speed}km/h, SNR{snr}dB", leave=False):
                H_true = torch.from_numpy(channels[idx].copy()).to(estimator.device).unsqueeze(0)
                H_ls = torch.from_numpy(H_noisy[idx].copy()).to(estimator.device).unsqueeze(0)

                # LS NMSE
                h_pwr = torch.mean(torch.abs(H_true)**2).item()
                nmse_ls_val = torch.mean(torch.abs(H_ls - H_true)**2).item() / max(h_pwr, 1e-30)
                nmse_ls_db = 10 * np.log10(max(nmse_ls_val, 1e-30))

                if np.isnan(nmse_ls_db) or np.isinf(nmse_ls_db):
                    continue

                # 基线模型估计
                H_est, _ = estimator.estimate(
                    snr_db=float(snr),
                    speed_kmh=float(speed),
                    H_ls_precomputed=H_ls
                )

                nmse_bl_val = torch.mean(torch.abs(H_est - H_true)**2).item() / max(h_pwr, 1e-30)
                nmse_bl_db = 10 * np.log10(max(nmse_bl_val, 1e-30))

                if np.isnan(nmse_bl_db) or np.isinf(nmse_bl_db):
                    continue

                nmse_ls_list.append(nmse_ls_db)
                nmse_bl_list.append(nmse_bl_db)

            avg_bl = np.mean(nmse_bl_list) if nmse_bl_list else 0.0
            avg_ls = np.mean(nmse_ls_list) if nmse_ls_list else 0.0
            results_baseline[i, j] = avg_bl
            results_ls[i, j] = avg_ls

            results[key] = {
                'nmse_baseline': [float(x) for x in nmse_bl_list],
                'nmse_ls': [float(x) for x in nmse_ls_list],
                'avg_baseline': float(avg_bl),
                'avg_ls': float(avg_ls),
                'improvement': float(avg_ls - avg_bl)
            }

            print(f"  速度{speed:3d}km/h, SNR{snr:2d}dB: "
                  f"LS={avg_ls:.2f}dB, 基线={avg_bl:.2f}dB, "
                  f"改进={avg_ls - avg_bl:+.2f}dB")

    return SPEED_VALUES, SNR_VALUES, results_baseline, results_ls, results


def plot_baseline_heatmaps(speeds, snrs, results_baseline, results_ls, save_dir):
    """生成与扩散模型格式完全一致的热力图"""
    os.makedirs(save_dir, exist_ok=True)
    improvement = results_ls - results_baseline
    heatmap_height = 6 + (len(speeds) - 5) * 0.4

    # 1. Baseline Model Heatmap（与扩散模型heatmap_diffusion.png格式一致）
    fig1, ax1 = plt.subplots(figsize=(8, heatmap_height))
    sns.heatmap(results_baseline, annot=True, fmt='.2f', cmap='RdYlGn_r',
                xticklabels=snrs, yticklabels=speeds,
                cbar_kws={'label': 'NMSE (dB)'}, ax=ax1)
    ax1.set_xlabel('SNR (dB)', fontsize=13)
    ax1.set_ylabel('Speed (km/h)', fontsize=13)
    ax1.set_title('Baseline Model NMSE', fontsize=14, fontweight='bold')
    plt.tight_layout()
    p1 = os.path.join(save_dir, 'heatmap_baseline.png')
    plt.savefig(p1, dpi=150, bbox_inches='tight')
    print(f"✓ 已保存: {p1}")
    plt.close()

    # 2. LS Estimation Heatmap
    fig2, ax2 = plt.subplots(figsize=(8, heatmap_height))
    sns.heatmap(results_ls, annot=True, fmt='.2f', cmap='RdYlGn_r',
                xticklabels=snrs, yticklabels=speeds,
                cbar_kws={'label': 'NMSE (dB)'}, ax=ax2)
    ax2.set_xlabel('SNR (dB)', fontsize=13)
    ax2.set_ylabel('Speed (km/h)', fontsize=13)
    ax2.set_title('LS Estimation NMSE', fontsize=14, fontweight='bold')
    plt.tight_layout()
    p2 = os.path.join(save_dir, 'heatmap_ls.png')
    plt.savefig(p2, dpi=150, bbox_inches='tight')
    print(f"✓ 已保存: {p2}")
    plt.close()

    # 3. Improvement Heatmap
    fig3, ax3 = plt.subplots(figsize=(8, heatmap_height))
    sns.heatmap(improvement, annot=True, fmt='.2f', cmap='RdYlGn',
                xticklabels=snrs, yticklabels=speeds,
                cbar_kws={'label': 'Improvement (dB)'}, ax=ax3,
                center=0, vmin=-3, vmax=3)
    ax3.set_xlabel('SNR (dB)', fontsize=13)
    ax3.set_ylabel('Speed (km/h)', fontsize=13)
    ax3.set_title('Improvement (LS - Baseline)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    p3 = os.path.join(save_dir, 'heatmap_improvement.png')
    plt.savefig(p3, dpi=150, bbox_inches='tight')
    print(f"✓ 已保存: {p3}")
    plt.close()

    # 4. Combined 6-panel figure
    fig_height = 10 + (len(speeds) - 5) * 0.5
    fig = plt.figure(figsize=(18, fig_height))

    ax1 = plt.subplot(2, 3, 1)
    sns.heatmap(results_baseline, annot=True, fmt='.2f', cmap='RdYlGn_r',
                xticklabels=snrs, yticklabels=speeds, cbar_kws={'label': 'NMSE (dB)'})
    ax1.set_xlabel('SNR (dB)'); ax1.set_ylabel('Speed (km/h)')
    ax1.set_title('Baseline Model NMSE', fontweight='bold')

    ax2 = plt.subplot(2, 3, 2)
    sns.heatmap(results_ls, annot=True, fmt='.2f', cmap='RdYlGn_r',
                xticklabels=snrs, yticklabels=speeds, cbar_kws={'label': 'NMSE (dB)'})
    ax2.set_xlabel('SNR (dB)'); ax2.set_ylabel('Speed (km/h)')
    ax2.set_title('LS Estimation NMSE', fontweight='bold')

    ax3 = plt.subplot(2, 3, 3)
    sns.heatmap(improvement, annot=True, fmt='.2f', cmap='RdYlGn',
                xticklabels=snrs, yticklabels=speeds, cbar_kws={'label': 'Improvement (dB)'})
    ax3.set_xlabel('SNR (dB)'); ax3.set_ylabel('Speed (km/h)')
    ax3.set_title('Improvement (LS - Baseline)', fontweight='bold')

    ax4 = plt.subplot(2, 3, 4)
    for i, speed in enumerate(speeds):
        ax4.plot(snrs, results_baseline[i, :], 'o-', label=f'BL-{speed}km/h', linewidth=2)
    ax4.set_xlabel('SNR (dB)'); ax4.set_ylabel('NMSE (dB)')
    ax4.set_title('Fixed Speed, Varying SNR', fontweight='bold')
    ax4.legend(fontsize=6, ncol=4, loc='upper right')
    ax4.grid(True, alpha=0.3)

    ax5 = plt.subplot(2, 3, 5)
    for j, snr in enumerate(snrs):
        ax5.plot(speeds, results_baseline[:, j], 'o-', label=f'BL-SNR{snr}dB', linewidth=2)
    ax5.set_xlabel('Speed (km/h)'); ax5.set_ylabel('NMSE (dB)')
    ax5.set_title('Fixed SNR, Varying Speed', fontweight='bold')
    ax5.legend(fontsize=7, ncol=2, loc='upper right')
    ax5.grid(True, alpha=0.3)

    ax6 = plt.subplot(2, 3, 6)
    for i, speed in enumerate(speeds):
        ax6.plot(snrs, improvement[i, :], 'o-', label=f'{speed}km/h', linewidth=2)
    ax6.axhline(y=0, color='r', linestyle='--', alpha=0.5, linewidth=2)
    ax6.set_xlabel('SNR (dB)'); ax6.set_ylabel('Improvement (dB)')
    ax6.set_title('Improvement vs SNR', fontweight='bold')
    ax6.legend(fontsize=7, ncol=2, loc='best')
    ax6.grid(True, alpha=0.3)

    plt.tight_layout()
    p4 = os.path.join(save_dir, 'multidim_comparison_baseline.png')
    plt.savefig(p4, dpi=150, bbox_inches='tight')
    print(f"✓ 已保存: {p4}")
    plt.close()

    # 5. SNR曲线图（与扩散模型对比用）
    fig5, ax5 = plt.subplots(figsize=(10, 6))
    for i, speed in enumerate(speeds):
        ax5.plot(snrs, results_baseline[i, :], 'o-', label=f'Baseline-{speed}km/h',
                linewidth=2, markersize=8)
        ax5.plot(snrs, results_ls[i, :], 's--', label=f'LS-{speed}km/h',
                alpha=0.6, linewidth=1.5)
    ax5.set_xlabel('SNR (dB)', fontsize=13)
    ax5.set_ylabel('NMSE (dB)', fontsize=13)
    ax5.set_title('Baseline: Fixed Speed, Varying SNR', fontsize=14, fontweight='bold')
    ax5.legend(fontsize=6, ncol=4, loc='best')
    ax5.grid(True, alpha=0.3)
    plt.tight_layout()
    p5 = os.path.join(save_dir, 'curve_fixed_speed.png')
    plt.savefig(p5, dpi=150, bbox_inches='tight')
    print(f"✓ 已保存: {p5}")
    plt.close()

    print(f"\n✓ 所有图片已保存到: {save_dir}/")


def main():
    parser = argparse.ArgumentParser(description='基线模型多维度推理评估')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='基线模型checkpoint路径')
    parser.add_argument('--data_dir', type=str, default='../data/multiclass')
    parser.add_argument('--test_split', type=str, default='test_seen',
                       choices=['test_seen', 'test_unseen'])
    parser.add_argument('--samples', type=int, default=50,
                       help='每个(速度,SNR)配置的样本数')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='结果输出目录（默认自动生成）')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()

    # 随机种子
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    # 配置
    configs = get_configs()
    configs['training'].gpu_id = args.gpu

    # 创建estimator
    estimator = BaselineChannelEstimator(configs, args.checkpoint)

    # 测试数据路径
    test_data_path = os.path.join(args.data_dir, args.test_split)

    # 输出目录
    if args.output_dir:
        save_dir = args.output_dir
    else:
        save_dir = os.path.join(
            os.path.dirname(args.data_dir),
            f'results_baseline_{args.test_split}'
        )
    save_dir = os.path.abspath(save_dir)
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n输出目录: {save_dir}")

    # 评估
    speeds, snrs, results_bl, results_ls, results = evaluate_multidim_baseline(
        estimator, test_data_path, args.samples
    )

    # 保存JSON
    results_file = os.path.join(save_dir, 'multidim_results_baseline.json')
    results_serializable = {}
    for key, val in results.items():
        speed, snr = key
        results_serializable[f"speed{speed}_snr{snr}"] = val
    with open(results_file, 'w') as f:
        json.dump(results_serializable, f, indent=2)
    print(f"✓ JSON结果: {results_file}")

    # 绘图
    plot_baseline_heatmaps(speeds, snrs, results_bl, results_ls, save_dir)

    # 打印汇总
    print("\n" + "="*60)
    print(f" {'SNR(dB)':>8s} {'LS(dB)':>10s} {'Baseline(dB)':>14s} {'改进(dB)':>10s}")
    print("-"*60)
    for j, snr in enumerate(snrs):
        avg_ls = np.mean(results_ls[:, j])
        avg_bl = np.mean(results_bl[:, j])
        print(f" {snr:>6d}dB {avg_ls:>10.2f} {avg_bl:>14.2f} {avg_ls-avg_bl:>10.2f}")
    print("="*60)

    print(f"\n✓ 所有结果和图片保存在:")
    print(f"  {save_dir}/")
    print(f"  - heatmap_baseline.png     (基线NMSE热力图)")
    print(f"  - heatmap_ls.png           (LS NMSE热力图)")
    print(f"  - heatmap_improvement.png  (改进热力图)")
    print(f"  - multidim_comparison_baseline.png (6合1总图)")
    print(f"  - curve_fixed_speed.png    (SNR曲线)")
    print(f"  - multidim_results_baseline.json (原始数据)")


if __name__ == '__main__':
    main()
