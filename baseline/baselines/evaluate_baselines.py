#!/usr/bin/env python3
"""
基线模型评估脚本

评估LS和MMSE基线在OTFS信道估计任务上的性能，
并生成可视化结果，便于与扩散模型对比。

新数据格式 (DeepMIMO - 预划分目录结构):
目录结构:
- data_dir/train/         训练集 (240,000样本)
- data_dir/val/           验证集 (30,000样本)
- data_dir/test_seen/     测试集-已见场景 (30,000样本)
- data_dir/test_unseen/   测试集-未见场景 (30,000样本)

每个子目录包含:
- channels_clean.npy: [N, 4, 4, 64, 128] complex64 - 干净信道
- H_noisy.npy: [N, 4, 4, 64, 128] complex64 - 带噪信道(LS估计)
- labels.npy: [N, 4] - [class_id, speed_kmh, snr_dB, scene_id]
- power_factors.npy: [N] - 功率因子

数据参数:
- 60类 (12个速度 × 5个SNR)
- SNR: 0, 3, 5, 8, 10 dB
- 速度: 10-120 km/h (每10km/h)

评估指标:
- NMSE (dB): 归一化均方误差
- 按SNR分组评估
- 按速度分组评估
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
from tqdm import tqdm
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
from datetime import datetime

from baseline_models import (
    LSEstimator, 
    MMSEEstimator, 
    InterpolationMMSEEstimator,
    compute_nmse_db,
    compute_cosine_similarity
)


# 配置matplotlib支持中文（可选）
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.unicode_minus'] = False


class BaselineEvaluator:
    """基线模型评估器 - 支持预划分目录结构"""
    
    def __init__(self, data_dir: str, test_split: str = 'test_seen', device: str = 'cuda'):
        """
        Args:
            data_dir: 数据根目录路径
            test_split: 测试集类型 ('test_seen' 或 'test_unseen')
            device: 计算设备
        """
        self.data_dir = data_dir
        self.test_split = test_split
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")
        print(f"测试集: {test_split}")
        
        # 加载元数据
        metadata_path = os.path.join(data_dir, 'metadata.json')
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        # 获取测试集的数据形状
        if isinstance(self.metadata['data_shape'], dict):
            shape = tuple(self.metadata['data_shape'][test_split])
        else:
            shape = tuple(self.metadata['data_shape'])
        
        print(f"\n数据集信息:")
        print(f"  测试集样本数: {shape[0]}")
        print(f"  类别数: {self.metadata['n_classes']}")
        print(f"  速度范围: {self.metadata['speed_values']} km/h")
        print(f"  SNR范围: {self.metadata['snr_values']} dB")
        
        # 加载测试集数据（使用memmap节省内存）
        test_data_path = os.path.join(data_dir, test_split)
        print(f"\n加载数据: {test_data_path}")
        
        channels_path = os.path.join(test_data_path, 'channels_clean.npy')
        self.channels_clean = np.load(channels_path, mmap_mode='r')
        print(f"  ✓ channels_clean.npy 已加载: {self.channels_clean.shape}")
        
        # H_noisy: [N, 4, 4, 64, 128] complex64
        h_noisy_path = os.path.join(test_data_path, 'H_noisy.npy')
        if os.path.exists(h_noisy_path):
            self.H_noisy = np.load(h_noisy_path, mmap_mode='r')
            print(f"  ✓ H_noisy.npy 已加载: {self.H_noisy.shape}")
        else:
            print(f"  ⚠ H_noisy.npy 不存在，将使用模拟数据")
            self.H_noisy = None
        
        # 加载标签
        labels_path = os.path.join(test_data_path, 'labels.npy')
        self.labels = np.load(labels_path)
        print(f"  ✓ labels.npy 已加载: {self.labels.shape}")
        
        # 加载功率因子（用于过滤零功率样本）
        power_path = os.path.join(test_data_path, 'power_factors.npy')
        if os.path.exists(power_path):
            self.power_factors = np.load(power_path)
            print(f"  ✓ power_factors.npy 已加载: {self.power_factors.shape}")
        else:
            self.power_factors = None
            print(f"  ⚠ power_factors.npy 不存在")
        
        print(f"  ✓ 数据加载完成")
        
        # 数据参数
        self.num_samples = shape[0]
        self.num_classes = self.metadata['n_classes']
        self.speed_values = self.metadata['speed_values']
        self.snr_values = self.metadata['snr_values']
        
        # 创建估计器（只保留LS和MMSE两个标准基线）
        self.estimators = {
            'LS': LSEstimator(),
            'MMSE': MMSEEstimator()
        }
    
    def get_test_indices(self, filter_zero_power: bool = True) -> List[int]:
        """获取测试集索引
        
        Args:
            filter_zero_power: 是否过滤零功率样本（默认True，避免无效样本影响结果）
        
        Returns:
            有效的测试样本索引列表
        """
        # 新数据结构：数据已预划分，直接使用所有索引
        if filter_zero_power and self.power_factors is not None:
            # 过滤零功率样本（DeepMIMO数据中约67%是零功率样本）
            valid_indices = np.where(self.power_factors > 1e-8)[0].tolist()
            print(f"  过滤零功率样本: {len(valid_indices)}/{self.num_samples} 有效样本 ({len(valid_indices)/self.num_samples*100:.1f}%)")
            return valid_indices
        else:
            return list(range(self.num_samples))
    
    def evaluate(self, num_samples: int = 1000, 
                 by_snr: bool = True, 
                 by_speed: bool = True) -> Dict:
        """
        评估所有基线模型
        
        Args:
            num_samples: 评估样本数（从测试集随机抽样）
            by_snr: 是否按SNR分组评估
            by_speed: 是否按速度分组评估
            
        Returns:
            results: 评估结果字典
        """
        print("\n" + "="*80)
        print("基线模型评估")
        print("="*80)
        
        # 获取测试集索引
        test_indices = self.get_test_indices()
        print(f"\n测试集大小: {len(test_indices)}")
        
        # 随机采样
        if num_samples < len(test_indices):
            np.random.seed(42)  # 固定种子保证可复现
            selected_indices = np.random.choice(test_indices, num_samples, replace=False)
        else:
            selected_indices = test_indices
        print(f"评估样本数: {len(selected_indices)}")
        
        # 初始化结果存储
        results = {
            'overall': {},  # 总体结果
            'by_snr': {},   # 按SNR分组
            'by_speed': {},  # 按速度分组
            'by_class': {}  # 按类别分组（50个类别）
        }
        
        # 为每个估计器初始化结果列表
        for est_name in self.estimators:
            results['overall'][est_name] = []
            results['by_class'][est_name] = {}  # {class_id: [nmse_values]}
            for snr in self.snr_values:
                if snr not in results['by_snr']:
                    results['by_snr'][snr] = {}
                results['by_snr'][snr][est_name] = []
            for speed in self.speed_values:
                if speed not in results['by_speed']:
                    results['by_speed'][speed] = {}
                results['by_speed'][speed][est_name] = []
            # 初始化每个类别
            for class_id in range(self.num_classes):
                results['by_class'][est_name][class_id] = []
        
        # 批量评估
        batch_size = 64
        num_batches = (len(selected_indices) + batch_size - 1) // batch_size
        
        for batch_idx in tqdm(range(num_batches), desc="评估中"):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(selected_indices))
            batch_indices = selected_indices[start_idx:end_idx]
            
            # 加载数据
            H_true_np = np.array([self.channels_clean[i].copy() for i in batch_indices])
            H_true = torch.from_numpy(H_true_np).to(self.device)
            
            # 获取带噪信道估计
            if self.H_noisy is not None:
                # H_noisy: [N, 4, 4, 64, 128] complex64
                H_noisy_batch = np.array([self.H_noisy[i].copy() for i in batch_indices])
                H_ls = torch.from_numpy(H_noisy_batch).to(self.device)
            else:
                # 模拟LS估计（添加噪声）
                snrs = [self.labels[i][2] for i in batch_indices]
                H_ls = self._simulate_ls_estimation(H_true, snrs)
            
            # 获取标签
            batch_labels = [self.labels[i] for i in batch_indices]
            
            # 评估每个估计器
            for est_name, estimator in self.estimators.items():
                # 逐样本评估（因为每个样本SNR可能不同）
                for i, idx in enumerate(batch_indices):
                    label = batch_labels[i]
                    class_id = int(label[0])
                    snr = float(label[2])
                    speed = int(label[1])
                    
                    # 估计
                    H_ls_single = H_ls[i:i+1]
                    H_true_single = H_true[i:i+1]
                    
                    H_est = estimator.estimate(H_ls_single, snr_db=snr)
                    
                    # 计算NMSE
                    nmse_db = compute_nmse_db(H_est, H_true_single).item()
                    
                    # 存储结果
                    results['overall'][est_name].append(nmse_db)
                    results['by_snr'][snr][est_name].append(nmse_db)
                    results['by_speed'][speed][est_name].append(nmse_db)
                    results['by_class'][est_name][class_id].append(nmse_db)
        
        # 计算统计量
        summary = self._compute_summary(results)
        
        return summary
    
    def _simulate_ls_estimation(self, H_true: torch.Tensor, snrs: List[float]) -> torch.Tensor:
        """
        模拟LS估计（当H_noisy.npy不存在时使用）
        
        Args:
            H_true: 干净信道 [batch, n_rx, n_tx, n_doppler, n_delay]
            snrs: 每个样本的SNR(dB)
            
        Returns:
            H_ls: 模拟的LS估计
        """
        H_ls = H_true.clone()
        
        for i, snr_db in enumerate(snrs):
            snr_linear = 10 ** (snr_db / 10)
            # Es/N0 噪声模型（与论文公式(1)一致：n[k,l]~CN(0,σ²), σ²固定不依赖信道）
            noise_power = 1.0 / snr_linear
            noise_std = (noise_power / 2) ** 0.5
            
            # 添加复数高斯噪声
            noise = torch.randn_like(H_true[i].real) * noise_std + \
                    1j * torch.randn_like(H_true[i].imag) * noise_std
            H_ls[i] = H_true[i] + noise
        
        return H_ls
    
    def _compute_summary(self, results: Dict) -> Dict:
        """计算统计摘要"""
        summary = {
            'overall': {},
            'by_snr': {},
            'by_speed': {},
            'by_class': {},  # 50个类别的详细数据
            'heatmap_data': {},  # 热力图数据 [speed][snr] = nmse
            'metadata': {
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'num_samples': len(results['overall'][list(self.estimators.keys())[0]]),
                'speed_values': self.speed_values,
                'snr_values': self.snr_values
            }
        }
        
        # 总体统计
        print("\n" + "-"*60)
        print("总体性能 (NMSE dB)")
        print("-"*60)
        for est_name in self.estimators:
            values = results['overall'][est_name]
            summary['overall'][est_name] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values))
            }
            print(f"  {est_name:15s}: {np.mean(values):.2f} ± {np.std(values):.2f} dB")
        
        # 按SNR统计
        print("\n" + "-"*60)
        print("按SNR分组性能 (NMSE dB)")
        print("-"*60)
        header = f"{'SNR(dB)':>10}"
        for est_name in self.estimators:
            header += f"  {est_name:>12}"
        print(header)
        
        for snr in sorted(self.snr_values):
            summary['by_snr'][str(snr)] = {}
            row = f"{snr:>10}"
            for est_name in self.estimators:
                values = results['by_snr'][snr][est_name]
                mean_val = np.mean(values)
                summary['by_snr'][str(snr)][est_name] = {
                    'mean': float(mean_val),
                    'std': float(np.std(values))
                }
                row += f"  {mean_val:>12.2f}"
            print(row)
        
        # 按速度统计
        print("\n" + "-"*60)
        print("按速度分组性能 (NMSE dB)")
        print("-"*60)
        header = f"{'Speed(km/h)':>12}"
        for est_name in self.estimators:
            header += f"  {est_name:>12}"
        print(header)
        
        for speed in sorted(self.speed_values):
            summary['by_speed'][str(speed)] = {}
            row = f"{speed:>12}"
            for est_name in self.estimators:
                values = results['by_speed'][speed][est_name]
                mean_val = np.mean(values)
                summary['by_speed'][str(speed)][est_name] = {
                    'mean': float(mean_val),
                    'std': float(np.std(values))
                }
                row += f"  {mean_val:>12.2f}"
            print(row)
        
        # 按类别统计（60个类别 = 12速度 x 5 SNR）
        for est_name in self.estimators:
            summary['by_class'][est_name] = {}
            summary['heatmap_data'][est_name] = {}
            
            for class_id in range(self.num_classes):
                values = results['by_class'][est_name][class_id]
                if len(values) > 0:
                    mean_val = float(np.mean(values))
                else:
                    mean_val = float('nan')
                
                # 计算对应的speed和snr (60类 = 12速度 x 5 SNR)
                speed_idx = class_id // 5
                snr_idx = class_id % 5
                speed = self.speed_values[speed_idx] if speed_idx < len(self.speed_values) else 0
                snr = self.snr_values[snr_idx] if snr_idx < len(self.snr_values) else 0
                
                summary['by_class'][est_name][str(class_id)] = {
                    'mean': mean_val,
                    'speed': speed,
                    'snr': snr
                }
                
                # 构建热力图数据
                if str(speed) not in summary['heatmap_data'][est_name]:
                    summary['heatmap_data'][est_name][str(speed)] = {}
                summary['heatmap_data'][est_name][str(speed)][str(snr)] = mean_val
        
        return summary
    
    def plot_results(self, summary: Dict, save_dir: str = '../data/results_baseline'):
        """
        绘制评估结果：为每个基线模型生成单独的图表
        
        Args:
            summary: 评估摘要
            save_dir: 保存目录
        """
        os.makedirs(save_dir, exist_ok=True)
        
        speed_values = summary['metadata']['speed_values']
        snr_values = summary['metadata']['snr_values']
        
        # 为每个基线模型生成单独的图表
        for est_name in self.estimators:
            est_dir = os.path.join(save_dir, est_name)
            os.makedirs(est_dir, exist_ok=True)
            
            heatmap_data = summary['heatmap_data'][est_name]
            
            # ========== 图1: curve_fixed_snr.png - 固定SNR，变化速度 ==========
            self._plot_curve_fixed_snr(est_name, heatmap_data, speed_values, snr_values, est_dir)
            
            # ========== 图2: curve_fixed_speed.png - 固定速度，变化SNR ==========
            self._plot_curve_fixed_speed(est_name, heatmap_data, speed_values, snr_values, est_dir)
            
            # ========== 图3: heatmap.png - 热力图 ==========
            self._plot_heatmap(est_name, heatmap_data, speed_values, snr_values, est_dir)
            
            print(f"✓ {est_name} 图表已保存到: {est_dir}")
        
        # ========== 对比图（保存到总目录） ==========
        self._plot_comparison(summary, speed_values, snr_values, save_dir)
        
        print(f"\n✓ 所有图表已保存到: {save_dir}")
    
    def _plot_curve_fixed_snr(self, est_name: str, heatmap_data: Dict, 
                               speed_values: List, snr_values: List, save_dir: str):
        """固定SNR，X轴是速度"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # 不同SNR用不同颜色
        colors = plt.cm.tab10(np.linspace(0, 1, len(snr_values)))
        
        for i, snr in enumerate(snr_values):
            nmse_by_speed = []
            for speed in speed_values:
                val = heatmap_data.get(str(speed), {}).get(str(snr), float('nan'))
                nmse_by_speed.append(val)
            
            ax.plot(speed_values, nmse_by_speed, 
                   marker='o', linewidth=2, markersize=6,
                   color=colors[i], label=f'{est_name}-SNR{snr}dB')
        
        ax.set_xlabel('Speed (km/h)', fontsize=12)
        ax.set_ylabel('NMSE (dB)', fontsize=12)
        ax.set_title(f'Fixed SNR, Varying Speed ({est_name})', fontsize=14, fontweight='bold')
        ax.legend(fontsize=9, loc='best', ncol=2)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(speed_values)
        
        fig.tight_layout()
        save_path = os.path.join(save_dir, 'curve_fixed_snr.png')
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
    
    def _plot_curve_fixed_speed(self, est_name: str, heatmap_data: Dict,
                                 speed_values: List, snr_values: List, save_dir: str):
        """固定速度，X轴是SNR"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # 不同速度用不同颜色
        colors = plt.cm.tab10(np.linspace(0, 1, len(speed_values)))
        
        for i, speed in enumerate(speed_values):
            nmse_by_snr = []
            for snr in snr_values:
                val = heatmap_data.get(str(speed), {}).get(str(snr), float('nan'))
                nmse_by_snr.append(val)
            
            ax.plot(snr_values, nmse_by_snr,
                   marker='o', linewidth=2, markersize=6,
                   color=colors[i], label=f'{est_name}-{speed}km/h')
        
        ax.set_xlabel('SNR (dB)', fontsize=12)
        ax.set_ylabel('NMSE (dB)', fontsize=12)
        ax.set_title(f'Fixed Speed, Varying SNR ({est_name})', fontsize=14, fontweight='bold')
        ax.legend(fontsize=9, loc='best', ncol=2)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(snr_values)
        
        fig.tight_layout()
        save_path = os.path.join(save_dir, 'curve_fixed_speed.png')
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
    
    def _plot_heatmap(self, est_name: str, heatmap_data: Dict,
                      speed_values: List, snr_values: List, save_dir: str):
        """热力图：X轴SNR，Y轴速度"""
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # 构建2D数组 [n_speeds, n_snrs]
        data = np.zeros((len(speed_values), len(snr_values)))
        for i, speed in enumerate(speed_values):
            for j, snr in enumerate(snr_values):
                data[i, j] = heatmap_data.get(str(speed), {}).get(str(snr), float('nan'))
        
        # 绘制热力图
        im = ax.imshow(data, cmap='RdYlGn_r', aspect='auto')
        
        # 设置刻度
        ax.set_xticks(range(len(snr_values)))
        ax.set_xticklabels(snr_values)
        ax.set_yticks(range(len(speed_values)))
        ax.set_yticklabels(speed_values)
        
        ax.set_xlabel('SNR (dB)', fontsize=12)
        ax.set_ylabel('Speed (km/h)', fontsize=12)
        ax.set_title(f'{est_name} Model NMSE', fontsize=14, fontweight='bold')
        
        # 添加数值标注
        for i in range(len(speed_values)):
            for j in range(len(snr_values)):
                val = data[i, j]
                text_color = 'white' if val > (data.max() + data.min()) / 2 else 'black'
                ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                       fontsize=9, color=text_color, fontweight='bold')
        
        # 添加颜色条
        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('NMSE (dB)', fontsize=11)
        
        fig.tight_layout()
        save_path = os.path.join(save_dir, 'heatmap.png')
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
    
    def _plot_comparison(self, summary: Dict, speed_values: List, snr_values: List, save_dir: str):
        """绘制所有基线模型的对比图"""
        est_names = list(self.estimators.keys())
        colors = {'LS': '#e74c3c', 'MMSE': '#3498db'}
        markers = {'LS': 'o', 'MMSE': 's'}
        linestyles = {'LS': '--', 'MMSE': '-'}
        
        # ========== 对比图1: curve_fixed_snr_comparison.png ==========
        fig1, ax1 = plt.subplots(figsize=(12, 7))
        
        color_map = plt.cm.tab10(np.linspace(0, 1, len(snr_values)))
        
        for est_name in est_names:
            heatmap_data = summary['heatmap_data'][est_name]
            for i, snr in enumerate(snr_values):
                nmse_by_speed = [heatmap_data.get(str(speed), {}).get(str(snr), float('nan')) 
                                for speed in speed_values]
                ax1.plot(speed_values, nmse_by_speed,
                        marker=markers.get(est_name, 'o'),
                        linestyle=linestyles.get(est_name, '-'),
                        linewidth=2, markersize=6,
                        color=color_map[i],
                        label=f'{est_name}-SNR{snr}dB')
        
        ax1.set_xlabel('Speed (km/h)', fontsize=12)
        ax1.set_ylabel('NMSE (dB)', fontsize=12)
        ax1.set_title('Fixed SNR, Varying Speed (All Baselines)', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=8, loc='upper right', ncol=2)
        ax1.grid(True, alpha=0.3)
        ax1.set_xticks(speed_values)
        
        fig1.tight_layout()
        fig1.savefig(os.path.join(save_dir, 'curve_fixed_snr_comparison.png'), dpi=150, bbox_inches='tight')
        plt.close(fig1)
        
        # ========== 对比图2: curve_fixed_speed_comparison.png ==========
        fig2, ax2 = plt.subplots(figsize=(12, 7))
        
        color_map = plt.cm.tab10(np.linspace(0, 1, len(speed_values)))
        
        for est_name in est_names:
            heatmap_data = summary['heatmap_data'][est_name]
            for i, speed in enumerate(speed_values):
                nmse_by_snr = [heatmap_data.get(str(speed), {}).get(str(snr), float('nan'))
                              for snr in snr_values]
                ax2.plot(snr_values, nmse_by_snr,
                        marker=markers.get(est_name, 'o'),
                        linestyle=linestyles.get(est_name, '-'),
                        linewidth=2, markersize=6,
                        color=color_map[i],
                        label=f'{est_name}-{speed}km/h')
        
        ax2.set_xlabel('SNR (dB)', fontsize=12)
        ax2.set_ylabel('NMSE (dB)', fontsize=12)
        ax2.set_title('Fixed Speed, Varying SNR (All Baselines)', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=8, loc='upper right', ncol=2)
        ax2.grid(True, alpha=0.3)
        ax2.set_xticks(snr_values)
        
        fig2.tight_layout()
        fig2.savefig(os.path.join(save_dir, 'curve_fixed_speed_comparison.png'), dpi=150, bbox_inches='tight')
        plt.close(fig2)
        
        # ========== 对比图3: 总体性能柱状图 ==========
        fig3, ax3 = plt.subplots(figsize=(8, 6))
        
        means = [summary['overall'][name]['mean'] for name in est_names]
        stds = [summary['overall'][name]['std'] for name in est_names]
        
        x = np.arange(len(est_names))
        bars = ax3.bar(x, means, yerr=stds, capsize=5,
                      color=[colors.get(name, 'gray') for name in est_names],
                      edgecolor='black', linewidth=1.2)
        
        ax3.set_xlabel('Estimator', fontsize=12)
        ax3.set_ylabel('NMSE (dB)', fontsize=12)
        ax3.set_title('Overall Channel Estimation Performance', fontsize=14, fontweight='bold')
        ax3.set_xticks(x)
        ax3.set_xticklabels(est_names, fontsize=11)
        ax3.grid(True, alpha=0.3, axis='y')
        
        for bar, mean in zip(bars, means):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f'{mean:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        fig3.tight_layout()
        fig3.savefig(os.path.join(save_dir, 'overall_performance.png'), dpi=150, bbox_inches='tight')
        plt.close(fig3)
        
        print(f"✓ 对比图已保存到: {save_dir}")
    
    def save_results(self, summary: Dict, save_dir: str = './results'):
        """保存评估结果到JSON"""
        os.makedirs(save_dir, exist_ok=True)
        
        results_path = os.path.join(save_dir, 'baseline_results.json')
        with open(results_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"✓ 结果已保存: {results_path}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='OTFS基线模型评估')
    parser.add_argument('--data_dir', type=str, default='../data/multiclass',
                       help='数据根目录路径')
    parser.add_argument('--test_split', type=str, default='test_seen',
                       choices=['test_seen', 'test_unseen'],
                       help='测试集类型: test_seen(已见场景) 或 test_unseen(未见场景)')
    parser.add_argument('--num_samples', type=int, default=3000,
                       help='评估样本数')
    parser.add_argument('--output_dir', type=str, default='../data/results_baseline',
                       help='结果输出目录')
    parser.add_argument('--device', type=str, default='cuda',
                       help='计算设备 (cuda/cpu)')
    parser.add_argument('--gpu_id', type=int, default=0,
                       help='GPU编号')
    args = parser.parse_args()
    
    # 设置GPU
    if args.device == 'cuda' and torch.cuda.is_available():
        torch.cuda.set_device(args.gpu_id)
        print(f"使用 GPU {args.gpu_id}: {torch.cuda.get_device_name(args.gpu_id)}")
    
    print("\n" + "="*80)
    print("OTFS信道估计基线模型评估")
    print(f"测试集: {args.test_split}")
    print("="*80)
    
    # 创建评估器
    evaluator = BaselineEvaluator(args.data_dir, args.test_split, args.device)
    
    # 评估
    summary = evaluator.evaluate(num_samples=args.num_samples)
    
    # 保存结果（每个基线模型分开保存）
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 保存总体结果
    evaluator.save_results(summary, args.output_dir)
    
    # 为每个基线模型创建单独的目录并保存结果
    for est_name in evaluator.estimators.keys():
        est_dir = os.path.join(args.output_dir, est_name)
        os.makedirs(est_dir, exist_ok=True)
        
        # 保存该基线模型的结果（包含50个类别的详细数据）
        est_summary = {
            'name': est_name,
            'overall': summary['overall'].get(est_name, {}),
            'by_snr': {snr: data.get(est_name, {}) for snr, data in summary['by_snr'].items()},
            'by_speed': {speed: data.get(est_name, {}) for speed, data in summary['by_speed'].items()},
            'by_class': summary['by_class'].get(est_name, {}),
            'heatmap_data': summary['heatmap_data'].get(est_name, {}),
            'metadata': summary.get('metadata', {})
        }
        est_results_path = os.path.join(est_dir, 'results.json')
        with open(est_results_path, 'w') as f:
            json.dump(est_summary, f, indent=2)
        print(f"✓ {est_name} 结果已保存: {est_results_path}")
    
    # 绘制图表（保存到总目录）
    evaluator.plot_results(summary, args.output_dir)
    
    print("\n" + "="*80)
    print("✓ 基线评估完成！")
    print("="*80)


if __name__ == "__main__":
    main()
