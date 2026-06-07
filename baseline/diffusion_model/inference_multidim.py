#!/usr/bin/env python3
"""
多维度推理评估脚本 - 同时考虑速度和SNR
"""
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from inference import OTFSChannelEstimator
from config import get_configs
import json
from tqdm import tqdm

def evaluate_multidim(estimator, test_data_path, samples_per_config=20):
    """
    多维度评估：同时考虑速度和SNR（使用预划分测试集）
    
    Args:
        estimator: 推理估计器
        test_data_path: 测试数据路径（应为 data_dir/test_seen 或 data_dir/test_unseen）
        samples_per_config: 每个(速度,SNR)配置的测试样本数
    
    新目录结构（预划分）：
    - data_dir/test_seen/: 已见场景测试集 (30000样本)
    - data_dir/test_unseen/: 未见场景测试集 (30000样本)
    """
    print("\n" + "="*80)
    print("多维度评估：速度 × SNR（使用测试集）")
    print("="*80)
    
    # 判断目录结构：新格式(预划分) vs 旧格式(整体)
    parent_metadata_path = os.path.join(os.path.dirname(test_data_path), 'metadata.json')
    local_metadata_path = os.path.join(test_data_path, 'metadata.json')
    
    if os.path.exists(parent_metadata_path):
        # 新格式：metadata在父目录，test_data_path是split目录
        with open(parent_metadata_path, 'r') as f:
            metadata = json.load(f)
        split_name = os.path.basename(test_data_path)
        if isinstance(metadata.get('data_shape'), dict):
            shape = tuple(metadata['data_shape'].get(split_name, list(metadata['data_shape'].values())[0]))
        else:
            shape = tuple(metadata['data_shape'])
        print(f"✓ 使用新数据结构: {split_name}")
    elif os.path.exists(local_metadata_path):
        # 旧格式：metadata在当前目录
        with open(local_metadata_path, 'r') as f:
            metadata = json.load(f)
        shape = tuple(metadata['data_shape'])
        print(f"✓ 使用旧数据结构")
    else:
        raise FileNotFoundError(f"找不到metadata.json: {test_data_path}")
    
    # 使用mmap_mode加载干净信道和预生成的H_noisy
    channels_path = os.path.join(test_data_path, 'channels_clean.npy')
    channels = np.load(channels_path, mmap_mode='r')
    labels = np.load(os.path.join(test_data_path, 'labels.npy'))
    
    # 【关键】加载功率因子，用于过滤零功率样本
    power_factors = np.load(os.path.join(test_data_path, 'power_factors.npy'))
    
    # 加载预生成的H_noisy（与训练保持一致）
    H_noisy_path = os.path.join(test_data_path, 'H_noisy.npy')
    H_noisy_precomputed = np.load(H_noisy_path, mmap_mode='r')
    print(f"✓ 加载预生成带噪信道H_noisy: {H_noisy_path}")
    print(f"✓ 数据形状: {shape}, 总样本数: {shape[0]}")
    
    # 定义测试配置（DeepMIMO数据集）
    SPEED_VALUES = list(range(10, 121, 10))  # [10, 20, ..., 120] 12个速度
    SNR_VALUES = [0, 3, 5, 8, 10]  # 5个SNR
    test_speeds = SPEED_VALUES
    test_snrs = SNR_VALUES
    
    # 按(速度, SNR)组合收集样本 - 从标签筛选（【关键】过滤零功率样本）
    print(f"\n收集样本：每个配置最多{samples_per_config}个样本（跳过零功率样本）")
    samples_by_config = {}
    for speed in test_speeds:
        for snr in test_snrs:
            # 根据标签筛选匹配的样本（标签格式: [class_id, speed, snr, scene_id]）
            speed_mask = np.abs(labels[:, 1] - speed) < 0.1
            snr_mask = np.abs(labels[:, 2] - snr) < 0.1
            # 【关键】过滤零功率样本
            power_mask = power_factors > 1e-8
            matching_indices = np.where(speed_mask & snr_mask & power_mask)[0]
            
            # 随机选择samples_per_config个
            actual_samples = min(samples_per_config, len(matching_indices))
            if actual_samples > 0:
                selected = np.random.choice(matching_indices, actual_samples, replace=False)
                samples_by_config[(speed, snr)] = selected
            else:
                print(f"  警告: 速度{speed}km/h, SNR{snr}dB 无匹配样本（或全是零功率）")
    
    # 评估所有配置
    print(f"\n开始评估...")
    results = {}
    results_diffusion = np.zeros((len(test_speeds), len(test_snrs)))
    results_ls = np.zeros((len(test_speeds), len(test_snrs)))
    
    for i, speed in enumerate(test_speeds):
        for j, snr in enumerate(test_snrs):
            key = (speed, snr)
            if key not in samples_by_config:
                continue
            
            indices = samples_by_config[key]
            nmse_diffusion_list = []
            nmse_ls_list = []
            
            # 计算正确的class_id
            speed_idx = SPEED_VALUES.index(speed)
            snr_idx = SNR_VALUES.index(snr)
            class_id_correct = speed_idx * len(SNR_VALUES) + snr_idx
            class_id = torch.tensor([class_id_correct], device=estimator.device)
            
            for idx in tqdm(indices, desc=f"速度{speed}km/h, SNR{snr}dB", leave=False):
                # 加载真实信道（复数格式）
                H_true_complex = torch.from_numpy(channels[idx].copy()).to(estimator.device).unsqueeze(0)
                
                # 加载预生成的H_noisy（complex64格式）
                H_ls_complex = torch.from_numpy(H_noisy_precomputed[idx].copy()).to(estimator.device).unsqueeze(0)
                
                # 计算带噪信道的NMSE（用于对比基线）
                nmse_ls = estimator.signal_gen.compute_nmse_db(H_ls_complex, H_true_complex).item()
                
                if np.isnan(nmse_ls) or np.isinf(nmse_ls):
                    continue
                
                # 生成发射信号（用于扩散模型推理）
                X, X_pilot = estimator.signal_gen.generate_transmitted_signal(
                    batch_size=1, modulation='QPSK', device=estimator.device
                )
                
                # 生成接收信号（用于扩散模型推理）
                Y = estimator.signal_gen.generate_received_signal(
                    H_true_complex, X, snr, device=estimator.device
                )
                
                # 扩散模型估计（使用预计算的H_ls作为初始化，与训练保持一致）
                H_est, info = estimator.estimate(Y, X_pilot, class_id=class_id, 
                                                 speed_kmh=float(speed), snr_db=float(snr),
                                                 use_pilot_init=estimator.cfg.use_pilot_init,
                                                 H_ls_precomputed=H_ls_complex)
                nmse = estimator.signal_gen.compute_nmse_db(H_est, H_true_complex).item()
                
                if np.isnan(nmse) or np.isinf(nmse):
                    continue
                
                nmse_ls_list.append(nmse_ls)
                nmse_diffusion_list.append(nmse)
            avg_diffusion = np.mean(nmse_diffusion_list) if nmse_diffusion_list else 0.0
            avg_ls = np.mean(nmse_ls_list) if nmse_ls_list else 0.0
            results_diffusion[i, j] = avg_diffusion
            results_ls[i, j] = avg_ls
            
            results[key] = {
                'nmse_diffusion': nmse_diffusion_list,
                'nmse_ls': nmse_ls_list,
                'avg_diffusion': avg_diffusion,
                'avg_ls': avg_ls,
                'improvement': avg_ls - avg_diffusion
            }
            
            # 打印结果
            print(f"  速度{speed:3d}km/h, SNR{snr:2d}dB: "
                  f"LS={avg_ls:.2f}dB, 扩散={avg_diffusion:.2f}dB, "
                  f"改进={avg_ls - avg_diffusion:+.2f}dB")
    
    # 保存结果
    results_dir = estimator.cfg.results_dir
    os.makedirs(results_dir, exist_ok=True)
    
    # 保存JSON
    results_file = os.path.join(results_dir, 'multidim_results.json')
    results_serializable = {'metadata': {}}
    for key, val in results.items():
        speed, snr = key
        key_str = f"speed{speed}_snr{snr}"
        result_entry = {
            'speed_kmh': speed,
            'snr_db': snr,
            'nmse_diffusion': [float(x) for x in val['nmse_diffusion']],
            'nmse_ls': [float(x) for x in val['nmse_ls']],
            'avg_diffusion': float(val['avg_diffusion']),
            'avg_ls': float(val['avg_ls']),
            'improvement': float(val['improvement'])
        }
        results_serializable[key_str] = result_entry
    
    with open(results_file, 'w') as f:
        json.dump(results_serializable, f, indent=2)
    print(f"\n✓ 结果已保存: {results_file}")
    
    # 可视化
    plot_multidim_results(test_speeds, test_snrs, results_diffusion, results_ls, results_dir)
    
    return results

def plot_multidim_results(speeds, snrs, results_diffusion, results_ls, save_dir, suffix=''):
    """绘制多维度结果
    
    Args:
        suffix: 文件名后缀，例如 '_masked' 用于masked NMSE结果
    """
    metric_label = 'Masked NMSE' if suffix == '_masked' else 'NMSE'
    
    # 根据速度数量调整图形高度（10个速度需要更高的图）
    fig_height = 10 + (len(speeds) - 5) * 0.5  # 每增加1个速度增加0.5英寸
    fig = plt.figure(figsize=(18, fig_height))
    
    # 1. Diffusion Model Heatmap
    ax1 = plt.subplot(2, 3, 1)
    sns.heatmap(results_diffusion, annot=True, fmt='.2f', cmap='RdYlGn_r',
                xticklabels=snrs, yticklabels=speeds, cbar_kws={'label': 'NMSE (dB)'})
    ax1.set_xlabel('SNR (dB)', fontsize=11)
    ax1.set_ylabel('Speed (km/h)', fontsize=11)
    ax1.set_title('Diffusion Model NMSE', fontsize=12, fontweight='bold')
    
    # 2. LS Estimation Heatmap
    ax2 = plt.subplot(2, 3, 2)
    sns.heatmap(results_ls, annot=True, fmt='.2f', cmap='RdYlGn_r',
                xticklabels=snrs, yticklabels=speeds, cbar_kws={'label': 'NMSE (dB)'})
    ax2.set_xlabel('SNR (dB)', fontsize=11)
    ax2.set_ylabel('Speed (km/h)', fontsize=11)
    ax2.set_title('LS Estimation NMSE', fontsize=12, fontweight='bold')
    
    # 3. Improvement Heatmap
    ax3 = plt.subplot(2, 3, 3)
    improvement = results_ls - results_diffusion
    sns.heatmap(improvement, annot=True, fmt='.2f', cmap='RdYlGn',
                xticklabels=snrs, yticklabels=speeds, cbar_kws={'label': 'Improvement (dB)'})
    ax3.set_xlabel('SNR (dB)', fontsize=11)
    ax3.set_ylabel('Speed (km/h)', fontsize=11)
    ax3.set_title('Improvement (LS - Diffusion)', fontsize=12, fontweight='bold')
    
    # 4. Fixed Speed, Varying SNR
    ax4 = plt.subplot(2, 3, 4)
    for i, speed in enumerate(speeds):
        ax4.plot(snrs, results_diffusion[i, :], 'o-', label=f'Diff-{speed}km/h', linewidth=2)
        ax4.plot(snrs, results_ls[i, :], 's--', label=f'LS-{speed}km/h', alpha=0.6)
    ax4.set_xlabel('SNR (dB)', fontsize=11)
    ax4.set_ylabel('NMSE (dB)', fontsize=11)
    ax4.set_title('Fixed Speed, Varying SNR', fontsize=12, fontweight='bold')
    ax4.legend(fontsize=6, ncol=4, loc='upper right')  # 4列适应10个速度
    ax4.grid(True, alpha=0.3)
    
    # 5. Fixed SNR, Varying Speed
    ax5 = plt.subplot(2, 3, 5)
    for j, snr in enumerate(snrs):
        ax5.plot(speeds, results_diffusion[:, j], 'o-', label=f'Diff-SNR{snr}dB', linewidth=2)
        ax5.plot(speeds, results_ls[:, j], 's--', label=f'LS-SNR{snr}dB', alpha=0.6)
    ax5.set_xlabel('Speed (km/h)', fontsize=11)
    ax5.set_ylabel('NMSE (dB)', fontsize=11)
    ax5.set_title('Fixed SNR, Varying Speed', fontsize=12, fontweight='bold')
    ax5.legend(fontsize=7, ncol=2, loc='upper right')
    ax5.grid(True, alpha=0.3)
    
    # 6. Improvement vs SNR for Different Speeds
    ax6 = plt.subplot(2, 3, 6)
    for i, speed in enumerate(speeds):
        ax6.plot(snrs, improvement[i, :], 'o-', label=f'{speed}km/h', linewidth=2)
    ax6.axhline(y=0, color='r', linestyle='--', alpha=0.5, linewidth=2, label='No Improvement')
    ax6.set_xlabel('SNR (dB)', fontsize=11)
    ax6.set_ylabel('Improvement (dB)', fontsize=11)
    ax6.set_title('Improvement vs SNR (Different Speeds)', fontsize=12, fontweight='bold')
    ax6.legend(fontsize=7, ncol=2, loc='best')  # 2列显示10个速度+1条参考线
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save combined figure
    save_path = os.path.join(save_dir, f'multidim_comparison{suffix}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Combined figure saved: {save_path}")
    plt.close()
    
    # Generate individual figures (only for standard NMSE)
    if not suffix:
        plot_individual_figures(speeds, snrs, results_diffusion, results_ls, save_dir)

def plot_individual_figures(speeds, snrs, results_diffusion, results_ls, save_dir):
    """Generate individual figures for detailed analysis"""
    
    improvement = results_ls - results_diffusion
    
    # 根据速度数量调整热力图高度
    heatmap_height = 6 + (len(speeds) - 5) * 0.4
    
    # 1. Diffusion Model Heatmap
    fig1, ax1 = plt.subplots(figsize=(8, heatmap_height))
    sns.heatmap(results_diffusion, annot=True, fmt='.2f', cmap='RdYlGn_r',
                xticklabels=snrs, yticklabels=speeds, 
                cbar_kws={'label': 'NMSE (dB)'}, ax=ax1)
    ax1.set_xlabel('SNR (dB)', fontsize=13)
    ax1.set_ylabel('Speed (km/h)', fontsize=13)
    ax1.set_title('Diffusion Model NMSE', fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_path1 = os.path.join(save_dir, 'heatmap_diffusion.png')
    plt.savefig(save_path1, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {save_path1}")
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
    save_path2 = os.path.join(save_dir, 'heatmap_ls.png')
    plt.savefig(save_path2, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {save_path2}")
    plt.close()
    
    # 3. Improvement Heatmap
    fig3, ax3 = plt.subplots(figsize=(8, heatmap_height))
    sns.heatmap(improvement, annot=True, fmt='.2f', cmap='RdYlGn',
                xticklabels=snrs, yticklabels=speeds,
                cbar_kws={'label': 'Improvement (dB)'}, ax=ax3,
                center=0, vmin=-3, vmax=3)
    ax3.set_xlabel('SNR (dB)', fontsize=13)
    ax3.set_ylabel('Speed (km/h)', fontsize=13)
    ax3.set_title('Improvement (LS - Diffusion)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_path3 = os.path.join(save_dir, 'heatmap_improvement.png')
    plt.savefig(save_path3, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {save_path3}")
    plt.close()
    
    # 4. Fixed Speed, Varying SNR
    fig4, ax4 = plt.subplots(figsize=(10, 6))
    for i, speed in enumerate(speeds):
        ax4.plot(snrs, results_diffusion[i, :], 'o-', label=f'Diffusion-{speed}km/h', 
                linewidth=2, markersize=8)
        ax4.plot(snrs, results_ls[i, :], 's--', label=f'LS-{speed}km/h', 
                alpha=0.6, linewidth=1.5)
    ax4.set_xlabel('SNR (dB)', fontsize=13)
    ax4.set_ylabel('NMSE (dB)', fontsize=13)
    ax4.set_title('Fixed Speed, Varying SNR', fontsize=14, fontweight='bold')
    ax4.legend(fontsize=10, ncol=2, loc='best')
    ax4.grid(True, alpha=0.3)
    plt.tight_layout()
    save_path4 = os.path.join(save_dir, 'curve_fixed_speed.png')
    plt.savefig(save_path4, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {save_path4}")
    plt.close()
    
    # 5. Fixed SNR, Varying Speed
    fig5, ax5 = plt.subplots(figsize=(10, 6))
    for j, snr in enumerate(snrs):
        ax5.plot(speeds, results_diffusion[:, j], 'o-', label=f'Diffusion-SNR{snr}dB',
                linewidth=2, markersize=8)
        ax5.plot(speeds, results_ls[:, j], 's--', label=f'LS-SNR{snr}dB',
                alpha=0.6, linewidth=1.5)
    ax5.set_xlabel('Speed (km/h)', fontsize=13)
    ax5.set_ylabel('NMSE (dB)', fontsize=13)
    ax5.set_title('Fixed SNR, Varying Speed', fontsize=14, fontweight='bold')
    ax5.legend(fontsize=10, ncol=2, loc='best')
    ax5.grid(True, alpha=0.3)
    plt.tight_layout()
    save_path5 = os.path.join(save_dir, 'curve_fixed_snr.png')
    plt.savefig(save_path5, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {save_path5}")
    plt.close()
    
    # 6. Improvement vs SNR for Different Speeds
    fig6, ax6 = plt.subplots(figsize=(10, 6))
    for i, speed in enumerate(speeds):
        ax6.plot(snrs, improvement[i, :], 'o-', label=f'{speed}km/h',
                linewidth=2, markersize=8)
    ax6.axhline(y=0, color='r', linestyle='--', alpha=0.7, linewidth=2, 
               label='No Improvement')
    ax6.set_xlabel('SNR (dB)', fontsize=13)
    ax6.set_ylabel('Improvement (dB)', fontsize=13)
    ax6.set_title('Improvement vs SNR (Different Speeds)', fontsize=14, fontweight='bold')
    ax6.legend(fontsize=11, loc='best')
    ax6.grid(True, alpha=0.3)
    plt.tight_layout()
    save_path6 = os.path.join(save_dir, 'curve_improvement_vs_snr.png')
    plt.savefig(save_path6, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {save_path6}")
    plt.close()
    
    print(f"\n✓ All individual figures saved to: {save_dir}/")

def main():
    import argparse
    parser = argparse.ArgumentParser(description='多维度OTFS扩散模型推理')
    parser.add_argument('--checkpoint', type=str, default='../data/models/best_model.pth')
    parser.add_argument('--data_dir', type=str, default='../data/multiclass')
    parser.add_argument('--test_split', type=str, default='test_seen',
                       choices=['test_seen', 'test_unseen'],
                       help='测试集类型: test_seen(已见场景) 或 test_unseen(未见场景)')
    parser.add_argument('--samples', type=int, default=50, help='每个配置的测试样本数')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--gpu', type=int, default=0, help='GPU ID (配合CUDA_VISIBLE_DEVICES使用)')
    
    # ========== 消融实验参数 ==========
    parser.add_argument('--use_complex_unet', type=str, default=None,
                       choices=['true', 'false'],
                       help='强制指定UNet类型: true=复数UNet, false=实数UNet')
    parser.add_argument('--use_conditioning', type=str, default=None,
                       choices=['true', 'false'],
                       help='强制指定是否使用条件嵌入: true=有条件, false=无条件')
    parser.add_argument('--prediction_type', type=str, default=None,
                       choices=['v_prediction', 'epsilon'],
                       help='强制指定预测类型: v_prediction或epsilon')
    parser.add_argument('--exp_name', type=str, default=None,
                       help='实验名称（用于结果保存目录）')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='结果输出目录（覆盖默认 results_dir）')
    parser.add_argument('--num_inference_steps', type=int, default=None,
                       help='DDIM推理步数（覆盖配置中的默认值）')
    
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("多维度OTFS扩散模型推理评估")
    print("="*80)
    
    # 设置随机种子
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    # 加载配置并设置GPU
    configs = get_configs()
    configs['training'].gpu_id = args.gpu  # 设置GPU ID
    
    # ========== 应用消融实验配置 ==========
    if args.use_complex_unet is not None:
        configs['model'].use_complex_unet = args.use_complex_unet.lower() == 'true'
        print(f"[消融] use_complex_unet = {configs['model'].use_complex_unet}")
    if args.use_conditioning is not None:
        configs['model'].use_conditioning = args.use_conditioning.lower() == 'true'
        print(f"[消融] use_conditioning = {configs['model'].use_conditioning}")
    if args.prediction_type is not None:
        configs['diffusion'].prediction_type = args.prediction_type
        print(f"[消融] prediction_type = {args.prediction_type}")
    if args.exp_name:
        print(f"[消融] 实验名称: {args.exp_name}")
    if args.num_inference_steps is not None:
        configs['diffusion'].num_inference_steps = args.num_inference_steps
        configs['inference'].num_inference_steps = args.num_inference_steps
        print(f"DDIM推理步数: {args.num_inference_steps}")
    if args.output_dir is not None:
        configs['inference'].results_dir = args.output_dir
        print(f"结果输出目录: {args.output_dir}")
    
    # 创建估计器
    estimator = OTFSChannelEstimator(configs, args.checkpoint)
    
    # 构建测试数据路径
    test_data_path = os.path.join(args.data_dir, args.test_split)
    print(f"测试集类型: {args.test_split}")
    
    # 多维度评估
    results = evaluate_multidim(estimator, test_data_path, args.samples)
    
    print("\n✓ 多维度评估完成！")

if __name__ == '__main__':
    main()
