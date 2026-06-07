"""
深度学习基线模型评估脚本
评估 ChannelNet

支持两种评估模式：
1. 离线噪声（默认）: 使用预存储的H_noisy
2. 在线噪声（推荐）: 从H_clean实时生成噪声，更公平
"""

import os
import sys
import json
import argparse
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

# 添加模块路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'dl_models'))

from dl_models.dataset import OTFSChannelDataset
from dl_models.channelnet import ChannelNet


def compute_nmse_db(pred: torch.Tensor, target: torch.Tensor) -> float:
    """计算NMSE (dB)"""
    mse = torch.mean(torch.abs(pred - target) ** 2)
    power = torch.mean(torch.abs(target) ** 2)
    nmse = mse / (power + 1e-10)
    nmse_db = 10 * torch.log10(nmse + 1e-10)
    return nmse_db.item()


def add_noise_online(h_clean: torch.Tensor, snr_db: float, device: str = 'cuda',
                     k_max: int = 10, l_max: int = 25,
                     pilot_position: tuple = (32, 64),
                     pilot_power: float = 1071.0) -> torch.Tensor:
    """
    在线添加噪声并进行LS估计（标准OTFS Embedded Pilot + 2D周期卷积）
    
    标准OTFS链路 (Raviteja 2019):
    1. 构造发射帧：导频脉冲 + guard置零 + QPSK数据
    2. DD域2D周期循环卷积：Y = IFFT2(FFT2(H) * FFT2(X)) + N
    3. 从guard region提取LS估计
    
    Args:
        h_clean: 干净信道 [batch, 2, 4, 4, 64, 128] (实部+虚部)
        snr_db: 信噪比 (dB)
        device: 计算设备
        k_max: 信道最大多普勒扩展
        l_max: 信道最大时延扩展
        pilot_position: 导频脉冲位置 (k_p, l_p)
    
    Returns:
        h_ls: LS估计结果 [batch, 2, 4, 4, 64, 128]
    """
    batch_size = h_clean.shape[0]
    k_p, l_p = pilot_position
    
    # 转换为复数格式
    h_complex = torch.complex(h_clean[:, 0], h_clean[:, 1])  # [batch, 4, 4, 64, 128]
    n_rx, n_tx = h_complex.shape[1], h_complex.shape[2]
    M, N = h_complex.shape[3], h_complex.shape[4]
    
    # QPSK数据符号 (功率归一化)
    qpsk_symbols = torch.tensor([1+1j, 1-1j, -1+1j, -1-1j], dtype=torch.complex64, device=device) / np.sqrt(2)
    
    # 预计算guard掩码
    # 标准OTFS Embedded Pilot: Doppler维±2*k_max, Delay维±l_max
    # 开销: (4*k_max+1)×(2*l_max+1) / (M*N) = 41×51/8192 = 25.5%
    guard_mask = torch.zeros(M, N, dtype=torch.bool, device=device)
    for dk in range(-2*k_max, 2*k_max + 1):
        for dl in range(-l_max, l_max + 1):
            guard_mask[(k_p + dk) % M, (l_p + dl) % N] = True
    data_mask = ~guard_mask
    
    h_ls_list = []
    for i in range(batch_size):
        H = h_complex[i]  # [4, 4, 64, 128]
        
        # 1. 构造发射帧 X [M, N]
        X = torch.zeros(M, N, dtype=torch.complex64, device=device)
        x_p = torch.tensor(float(np.sqrt(pilot_power)), dtype=torch.complex64, device=device)  # 导频脉冲（功率补偿guard开销）
        X[k_p, l_p] = x_p
        # 数据区域填充QPSK
        data_idx = torch.where(data_mask)
        num_data = len(data_idx[0])
        X[data_idx] = qpsk_symbols[torch.randint(0, 4, (num_data,), device=device)]
        
        # 2. 2D周期循环卷积 Y = IFFT2(FFT2(H) * FFT2(X)) + N
        X_fft = torch.fft.fft2(X)  # [M, N]
        Y_clean = torch.fft.ifft2(torch.fft.fft2(H) * X_fft.unsqueeze(0).unsqueeze(0))  # [4, 4, M, N]
        
        # Es/N0 噪声模型（与论文公式(1)一致：n[k,l]~CN(0,σ²), σ²固定不依赖信道）
        snr_linear = 10 ** (snr_db / 10)
        noise_power = 1.0 / snr_linear
        noise_std = (noise_power / 2) ** 0.5
        noise_real = torch.randn(n_rx, n_tx, M, N, device=device) * noise_std
        noise_imag = torch.randn(n_rx, n_tx, M, N, device=device) * noise_std
        Noise = torch.complex(noise_real, noise_imag)
        
        Y_noisy = Y_clean + Noise
        
        # 3. 从guard region提取LS估计: delay support [0, l_max]
        H_ls = torch.zeros(n_rx, n_tx, M, N, dtype=torch.complex64, device=device)
        x_p_inv = 1.0 / (x_p + 1e-8)
        
        for dk in range(-k_max, k_max + 1):
            for dl in range(0, l_max + 1):
                k_rx = (k_p + dk) % M
                l_rx = (l_p + dl) % N
                k_h = dk % M
                l_h = dl % N
                H_ls[:, :, k_h, l_h] = Y_noisy[:, :, k_rx, l_rx] * x_p_inv
        
        h_ls_list.append(H_ls)
    
    h_ls_complex = torch.stack(h_ls_list, dim=0)  # [batch, 4, 4, 64, 128]
    
    # 转换回实部虚部格式
    h_ls_real = torch.stack([h_ls_complex.real, h_ls_complex.imag], dim=1)  # [batch, 2, 4, 4, 64, 128]
    
    return h_ls_real.float()


class DLBaselineEvaluator:
    """深度学习基线模型评估器 - 支持预划分目录结构"""
    
    def __init__(
        self,
        model_name: str,
        checkpoint_path: str,
        data_dir: str,
        test_split: str = 'test_seen',
        device: str = 'cuda',
        model_config: Dict = None
    ):
        self.model_name = model_name
        self.device = device
        self.data_dir = data_dir
        self.test_split = test_split
        
        # 速度和SNR配置 (DeepMIMO新数据)
        self.speed_values = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
        self.snr_values = [0, 3, 5, 8, 10]
        self.num_classes = 60
        
        print(f"测试集: {test_split}")
        
        # 加载模型
        self.model = self._load_model(model_name, checkpoint_path, model_config)
        self.model.eval()
    
    def _load_model(self, model_name: str, checkpoint_path: str, config: Dict) -> torch.nn.Module:
        """加载模型"""
        # 先加载checkpoint，尝试从中读取模型配置
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        saved_config = checkpoint.get('config', {}) if 'config' in checkpoint else {}
        
        # 合并配置：优先使用命令行参数，其次使用checkpoint中的配置，最后使用默认值
        merged_config = {}
        for key in ['n_feats', 'dncnn_depth', 'dncnn_features', 'n_resblocks', 
                    'embed_dim', 'depth', 'num_heads', 'mlp_ratio', 'dropout']:
            if key in config and config[key] is not None:
                merged_config[key] = config[key]
            elif key in saved_config:
                merged_config[key] = saved_config[key]
        
        # 调试信息
        print(f"配置来源:")
        print(f"  命令行参数: {config}")
        print(f"  Checkpoint配置: {saved_config}")
        print(f"  合并后配置: {merged_config}")
        
        if model_name.lower() == 'channelnet':
            # ChannelNet优先使用dncnn_features，回退到n_feats
            features = merged_config.get('dncnn_features') or merged_config.get('n_feats') or 64
            depth = merged_config.get('dncnn_depth') or 17
            
            model = ChannelNet(
                in_channels=2,
                out_channels=2,
                dncnn_features=features,
                dncnn_depth=depth,
                use_srcnn=False
            )
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        # 加载权重（checkpoint已在函数开头加载）
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model = model.to(self.device)
        print(f"✓ 加载模型: {model_name} from {checkpoint_path}")
        print(f"  参数量: {sum(p.numel() for p in model.parameters()):,}")
        
        return model
    
    @torch.no_grad()
    def evaluate(self, num_samples: int = None, batch_size: int = 64, 
                 online_noise: bool = False) -> Dict:
        """
        评估模型
        
        Args:
            num_samples: 评估样本数 (None表示使用全部测试样本)
            batch_size: 批次大小
            online_noise: 是否使用在线生成噪声（推荐True，更公平）
        
        Returns:
            评估结果字典
        """
        # 创建测试数据集（使用预划分的测试集）
        test_dataset = OTFSChannelDataset(self.data_dir, split=self.test_split)
        
        # 如果指定了总样本数，进一步限制
        if num_samples is not None and num_samples < len(test_dataset):
            indices = np.random.choice(len(test_dataset), num_samples, replace=False)
            test_dataset.indices = test_dataset.indices[indices]
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        print(f"\n评估 {self.model_name}...")
        print(f"测试样本数: {len(test_dataset)}")
        print(f"噪声模式: {'在线生成（公平评估）' if online_noise else '离线预存储'}")
        
        # 初始化结果存储
        results = {
            'overall': [],
            'by_snr': {snr: [] for snr in self.snr_values},
            'by_speed': {speed: [] for speed in self.speed_values},
            'by_class': {class_id: [] for class_id in range(self.num_classes)}
        }
        
        # 评估
        for h_ls_offline, h_clean, labels in tqdm(test_loader, desc='评估中'):
            h_clean = h_clean.to(self.device)
            labels_np = labels.numpy()
            
            # 根据模式选择输入
            if online_noise:
                # 在线生成噪声：逐批次处理，每个样本使用其对应的SNR
                batch_size_actual = h_clean.shape[0]
                h_ls_list = []
                for i in range(batch_size_actual):
                    snr_db = float(labels_np[i, 2])
                    h_ls_single = add_noise_online(
                        h_clean[i:i+1], snr_db, self.device
                    )
                    h_ls_list.append(h_ls_single)
                h_ls = torch.cat(h_ls_list, dim=0)
            else:
                # 离线噪声：使用预存储的H_noisy
                h_ls = h_ls_offline.to(self.device)
            
            # 前向传播
            h_est = self.model(h_ls)
            
            # 逐样本计算NMSE
            for i in range(h_ls.shape[0]):
                # 转为复数计算NMSE
                est_complex = torch.complex(h_est[i, 0], h_est[i, 1])
                clean_complex = torch.complex(h_clean[i, 0], h_clean[i, 1])
                
                nmse_db = compute_nmse_db(est_complex, clean_complex)
                
                class_id = int(labels_np[i, 0])
                speed = int(labels_np[i, 1])
                snr = float(labels_np[i, 2])
                
                results['overall'].append(nmse_db)
                results['by_snr'][snr].append(nmse_db)
                results['by_speed'][speed].append(nmse_db)
                results['by_class'][class_id].append(nmse_db)
        
        # 计算统计量
        summary = self._compute_summary(results, online_noise)
        
        return summary
    
    def _compute_summary(self, results: Dict, online_noise: bool = False) -> Dict:
        """计算统计摘要"""
        summary = {
            'model_name': self.model_name,
            'overall': {},
            'by_snr': {},
            'by_speed': {},
            'by_class': {},
            'heatmap_data': {},
            'metadata': {
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'num_samples': len(results['overall']),
                'speed_values': self.speed_values,
                'snr_values': self.snr_values,
                'noise_mode': 'online' if online_noise else 'offline'
            }
        }
        
        # 总体统计 (过滤NaN值)
        values = [v for v in results['overall'] if not np.isnan(v)]
        if not values:
            values = [0.0]  # 防止空列表
        summary['overall'] = {
            'mean': float(np.mean(values)),
            'std': float(np.std(values)),
            'min': float(np.min(values)),
            'max': float(np.max(values))
        }
        
        print(f"\n{'='*60}")
        print(f"{self.model_name} NMSE: {summary['overall']['mean']:.2f} ± {summary['overall']['std']:.2f} dB")
        print(f"{'='*60}")
        
        # 按SNR统计
        print("\n按SNR分组:")
        for snr in self.snr_values:
            values = results['by_snr'][snr]
            if values:
                summary['by_snr'][str(snr)] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values))
                }
                print(f"  SNR {snr:3d} dB: {np.mean(values):.2f} dB")
        
        # 按速度统计
        print("\n按速度分组:")
        for speed in self.speed_values:
            values = results['by_speed'][speed]
            if values:
                summary['by_speed'][str(speed)] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values))
                }
                print(f"  {speed:3d} km/h: {np.mean(values):.2f} dB")
        
        # 按类别统计 + 构建热力图数据 (60类 = 12速度 x 5 SNR)
        for class_id in range(self.num_classes):
            values = results['by_class'][class_id]
            if values:
                mean_val = float(np.mean(values))
                
                speed_idx = class_id // 5
                snr_idx = class_id % 5
                speed = self.speed_values[speed_idx] if speed_idx < len(self.speed_values) else 0
                snr = self.snr_values[snr_idx] if snr_idx < len(self.snr_values) else 0
                
                summary['by_class'][str(class_id)] = {
                    'mean': mean_val,
                    'speed': speed,
                    'snr': snr
                }
                
                # 热力图数据
                if str(speed) not in summary['heatmap_data']:
                    summary['heatmap_data'][str(speed)] = {}
                summary['heatmap_data'][str(speed)][str(snr)] = mean_val
        
        return summary
    
    def plot_results(self, summary: Dict, save_dir: str):
        """绘制结果图表"""
        os.makedirs(save_dir, exist_ok=True)
        
        speed_values = summary['metadata']['speed_values']
        snr_values = summary['metadata']['snr_values']
        heatmap_data = summary['heatmap_data']
        
        # 图1: curve_fixed_snr.png
        self._plot_curve_fixed_snr(heatmap_data, speed_values, snr_values, save_dir)
        
        # 图2: curve_fixed_speed.png
        self._plot_curve_fixed_speed(heatmap_data, speed_values, snr_values, save_dir)
        
        # 图3: heatmap.png
        self._plot_heatmap(heatmap_data, speed_values, snr_values, save_dir)
        
        print(f"✓ 图表已保存到: {save_dir}")
    
    def _plot_curve_fixed_snr(self, heatmap_data, speed_values, snr_values, save_dir):
        """固定SNR，X轴是速度"""
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = plt.cm.tab10(np.linspace(0, 1, len(snr_values)))
        
        for i, snr in enumerate(snr_values):
            nmse_by_speed = [heatmap_data.get(str(speed), {}).get(str(snr), float('nan')) 
                            for speed in speed_values]
            ax.plot(speed_values, nmse_by_speed, marker='o', linewidth=2, markersize=6,
                   color=colors[i], label=f'{self.model_name}-SNR{snr}dB')
        
        ax.set_xlabel('Speed (km/h)', fontsize=12)
        ax.set_ylabel('NMSE (dB)', fontsize=12)
        ax.set_title(f'Fixed SNR, Varying Speed ({self.model_name})', fontsize=14, fontweight='bold')
        ax.legend(fontsize=9, loc='best', ncol=2)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(speed_values)
        
        fig.tight_layout()
        fig.savefig(os.path.join(save_dir, 'curve_fixed_snr.png'), dpi=150, bbox_inches='tight')
        plt.close(fig)
    
    def _plot_curve_fixed_speed(self, heatmap_data, speed_values, snr_values, save_dir):
        """固定速度，X轴是SNR"""
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = plt.cm.tab10(np.linspace(0, 1, len(speed_values)))
        
        for i, speed in enumerate(speed_values):
            nmse_by_snr = [heatmap_data.get(str(speed), {}).get(str(snr), float('nan'))
                          for snr in snr_values]
            ax.plot(snr_values, nmse_by_snr, marker='o', linewidth=2, markersize=6,
                   color=colors[i], label=f'{self.model_name}-{speed}km/h')
        
        ax.set_xlabel('SNR (dB)', fontsize=12)
        ax.set_ylabel('NMSE (dB)', fontsize=12)
        ax.set_title(f'Fixed Speed, Varying SNR ({self.model_name})', fontsize=14, fontweight='bold')
        ax.legend(fontsize=9, loc='best', ncol=2)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(snr_values)
        
        fig.tight_layout()
        fig.savefig(os.path.join(save_dir, 'curve_fixed_speed.png'), dpi=150, bbox_inches='tight')
        plt.close(fig)
    
    def _plot_heatmap(self, heatmap_data, speed_values, snr_values, save_dir):
        """热力图"""
        fig, ax = plt.subplots(figsize=(8, 8))
        
        data = np.zeros((len(speed_values), len(snr_values)))
        for i, speed in enumerate(speed_values):
            for j, snr in enumerate(snr_values):
                data[i, j] = heatmap_data.get(str(speed), {}).get(str(snr), float('nan'))
        
        im = ax.imshow(data, cmap='RdYlGn_r', aspect='auto')
        
        ax.set_xticks(range(len(snr_values)))
        ax.set_xticklabels(snr_values)
        ax.set_yticks(range(len(speed_values)))
        ax.set_yticklabels(speed_values)
        
        ax.set_xlabel('SNR (dB)', fontsize=12)
        ax.set_ylabel('Speed (km/h)', fontsize=12)
        ax.set_title(f'{self.model_name} NMSE Heatmap', fontsize=14, fontweight='bold')
        
        for i in range(len(speed_values)):
            for j in range(len(snr_values)):
                val = data[i, j]
                text_color = 'white' if val > (np.nanmax(data) + np.nanmin(data)) / 2 else 'black'
                ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                       fontsize=9, color=text_color, fontweight='bold')
        
        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('NMSE (dB)', fontsize=11)
        
        fig.tight_layout()
        fig.savefig(os.path.join(save_dir, 'heatmap.png'), dpi=150, bbox_inches='tight')
        plt.close(fig)
    
    def save_results(self, summary: Dict, save_dir: str):
        """保存结果到JSON"""
        os.makedirs(save_dir, exist_ok=True)
        
        results_path = os.path.join(save_dir, 'results.json')
        with open(results_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"✓ 结果已保存: {results_path}")


def main():
    parser = argparse.ArgumentParser(description='深度学习基线模型评估')
    
    parser.add_argument('--model', type=str, required=True,
                       choices=['ChannelNet'],
                       help='模型名称')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='模型检查点路径')
    parser.add_argument('--data_dir', type=str, default='../data/multiclass',
                       help='数据根目录')
    parser.add_argument('--test_split', type=str, default='test_seen',
                       choices=['test_seen', 'test_unseen'],
                       help='测试集类型: test_seen(已见场景) 或 test_unseen(未见场景)')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='输出目录')
    parser.add_argument('--num_samples', type=int, default=None,
                       help='评估样本数（总数）')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='批次大小')
    parser.add_argument('--device', type=str, default='cuda',
                       help='计算设备')
    parser.add_argument('--gpu_id', type=int, default=0,
                       help='GPU编号')
    parser.add_argument('--online_noise', action='store_true',
                       help='使用在线生成噪声（推荐，更公平的评估）')
    
    # 模型配置（默认None，优先从checkpoint读取）
    parser.add_argument('--n_resblocks', type=int, default=None,
                       help='残差块数量（默认从checkpoint读取）')
    parser.add_argument('--n_feats', type=int, default=None,
                       help='特征通道数（默认从checkpoint读取）')
    parser.add_argument('--dncnn_depth', type=int, default=None,
                       help='ChannelNet DnCNN深度（默认从checkpoint读取）')
    
    args = parser.parse_args()
    
    # 设置GPU
    if args.device == 'cuda' and torch.cuda.is_available():
        torch.cuda.set_device(args.gpu_id)
        print(f"使用 GPU {args.gpu_id}: {torch.cuda.get_device_name(args.gpu_id)}")
    else:
        args.device = 'cpu'
    
    # 设置输出目录 (结果保存在 data/results_baseline/{ModelName}_{split}[_online]/)
    if args.output_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))  # baselines/目录
        split_suffix = args.test_split.replace('test_', '')
        noise_suffix = '_online' if args.online_noise else ''
        args.output_dir = os.path.join(base_dir, '..', 'data', 'results_baseline', f'{args.model}_{split_suffix}{noise_suffix}')
    
    # 模型配置
    model_config = {
        'n_resblocks': args.n_resblocks,
        'n_feats': args.n_feats,
        'dncnn_depth': args.dncnn_depth
    }
    
    # 创建评估器
    evaluator = DLBaselineEvaluator(
        model_name=args.model,
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        test_split=args.test_split,
        device=args.device,
        model_config=model_config
    )
    
    # 评估
    summary = evaluator.evaluate(
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        online_noise=args.online_noise
    )
    
    # 保存结果
    evaluator.save_results(summary, args.output_dir)
    
    # 绘制图表
    evaluator.plot_results(summary, args.output_dir)
    
    print(f"\n{'='*60}")
    print(f"✓ {args.model} 评估完成!")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
