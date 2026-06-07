#!/usr/bin/env python3
"""
基线模型推理与NMSE评估：相同UNet架构，单次前向传播（无扩散迭代）

与扩散模型推理的关键区别：
  - 扩散模型: 从噪声开始，5步DDIM迭代去噪
  - 基线模型: 单次前向传播，直接预测残差

接口与 OTFSChannelEstimator 完全兼容，可直接替换用于BER评估。

用法：
  # NMSE推理评估
  CUDA_VISIBLE_DEVICES=0 python inference_baseline.py \
      --checkpoint ../data/models/baseline_no_diffusion/best_model.pth \
      --data_dir ../data/multiclass \
      --test_split test_seen \
      --num_samples 200 --gpu 0
"""

import os
import argparse
import json
import torch
import numpy as np
from typing import Dict, Optional, Tuple
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from model import OTFSDiffusionModel
from config import get_configs


class BaselineChannelEstimator:
    """基线信道估计器：相同UNet，单次前向传播"""
    
    def __init__(self, configs: Dict, model_path: str):
        self.cfg = configs['inference']
        self.model_cfg = configs['model']
        self.otfs_cfg = configs['otfs']
        self.train_cfg = configs['training']
        
        # 设备
        if self.train_cfg.device == 'cuda' and torch.cuda.is_available():
            torch.cuda.set_device(self.train_cfg.gpu_id)
            self.device = torch.device(f'cuda:{self.train_cfg.gpu_id}')
            print(f"使用设备: {self.device} ({torch.cuda.get_device_name(self.train_cfg.gpu_id)})")
        else:
            self.device = torch.device('cpu')
            print("使用设备: CPU")
        
        # 加载checkpoint
        print(f"加载基线模型: {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # 读取消融配置
        model_config = checkpoint.get('model_config', {})
        use_complex_unet = model_config.get('use_complex_unet', True)
        use_conditioning = model_config.get('use_conditioning', True)
        is_baseline = checkpoint.get('is_baseline', False)
        print(f"  模型类型: {'基线(直接回归)' if is_baseline else '扩散模型'}")
        print(f"  ComplexUNet={use_complex_unet}, Conditioning={use_conditioning}")
        
        # 创建模型
        self.model = OTFSDiffusionModel(
            in_channels=self.model_cfg.in_channels,
            model_channels=self.model_cfg.model_channels,
            channel_mult=self.model_cfg.channel_mult,
            num_res_blocks=self.model_cfg.num_res_blocks,
            attention_resolutions=self.model_cfg.attention_resolutions,
            dropout=0.0,  # 推理时不用dropout
            time_embed_dim=self.model_cfg.time_embed_dim,
            num_classes=self.model_cfg.num_classes,
            use_class_condition=self.model_cfg.use_class_condition,
            use_explicit_snr=self.model_cfg.use_explicit_snr,
            use_sinusoidal_snr_embed=self.model_cfg.use_sinusoidal_snr_embed,
            use_complex_unet=use_complex_unet,
            use_conditioning=use_conditioning
        ).to(self.device)
        
        # 加载权重
        state_dict = checkpoint['model_state_dict']
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('_orig_mod.'):
                new_state_dict[k[len('_orig_mod.'):]] = v
            else:
                new_state_dict[k] = v
        self.model.load_state_dict(new_state_dict)
        self.model.eval()
        
        # 归一化统计量
        self.residual_mean = checkpoint.get('residual_mean', 0.0)
        self.residual_std = checkpoint.get('residual_std', 1.0)
        if self.residual_mean is None:
            self.residual_mean = 0.0
        if self.residual_std is None:
            self.residual_std = 1.0
        print(f"  归一化: mean={self.residual_mean:.6f}, std={self.residual_std:.6f}")
        
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"  参数量: {total_params:,}")
        print(f"✓ 基线模型加载成功 (单次前向传播, 无扩散)")
    
    def estimate(self, Y=None, X_pilot=None,
                 class_id=None, speed_kmh=None, snr_db=10.0,
                 use_pilot_init=True,
                 H_ls_precomputed=None) -> Tuple[torch.Tensor, Dict]:
        """
        信道估计（接口与 OTFSChannelEstimator 完全兼容）
        
        关键区别：单次前向传播，无迭代去噪
        
        Args:
            H_ls_precomputed: 预计算的LS估计 [batch, n_rx, n_tx, M, N] complex
            snr_db: SNR (dB)
            speed_kmh: 速度 (km/h)
            其他参数保持兼容但不使用
            
        Returns:
            H_est: 估计信道 [batch, n_rx, n_tx, M, N] complex
            info: 信息字典
        """
        self.model.eval()
        
        with torch.no_grad():
            if H_ls_precomputed is None:
                raise ValueError("基线模型需要 H_ls_precomputed 输入")
            
            H_ls_complex = H_ls_precomputed
            
            # 复数 → 实部虚部格式 [batch, 2*n_rx, n_tx, M, N]
            H_ls = self._complex_to_real_imag(H_ls_complex)
            
            # 模型输入：归一化的H_ls
            model_input = H_ls / self.residual_std
            
            batch_size = model_input.shape[0]
            
            # 固定 timestep=0
            timesteps = torch.zeros(batch_size, device=self.device, dtype=torch.long)
            
            # 条件输入
            speed_val = speed_kmh if speed_kmh is not None else 10.0
            speed_tensor = torch.full((batch_size,), speed_val,
                                      device=self.device, dtype=torch.float32)
            snr_tensor = torch.full((batch_size,), snr_db,
                                    device=self.device, dtype=torch.float32)
            
            # 单次前向传播
            pred_normalized = self.model(model_input, timesteps,
                                          speed_kmh=speed_tensor, snr_db=snr_tensor)
            pred_normalized = torch.clamp(pred_normalized, -100, 100)
            
            # 反归一化
            pred_residual = pred_normalized * self.residual_std + self.residual_mean
            pred_residual = torch.clamp(pred_residual, -100, 100)
            
            # H_est = H_ls + residual
            H_est = H_ls + pred_residual
            H_est = torch.clamp(H_est, -100, 100)
            
            # 转回复数格式
            H_est_complex = self._real_imag_to_complex(H_est)
            
            info = {
                'H_init': H_ls_complex.cpu(),
                'num_steps': 1,  # 单次前向传播
                'is_baseline': True,
            }
            
            return H_est_complex, info
    
    def _complex_to_real_imag(self, H_complex):
        """复数 → 实部虚部拼接"""
        H_real = H_complex.real.float()
        H_imag = H_complex.imag.float()
        return torch.cat([H_real, H_imag], dim=1)
    
    def _real_imag_to_complex(self, H_real_imag):
        """实部虚部拼接 → 复数"""
        n_rx = H_real_imag.shape[1] // 2
        H_real = H_real_imag[:, :n_rx]
        H_imag = H_real_imag[:, n_rx:]
        return torch.complex(H_real, H_imag)

    def evaluate(self, test_data_path: str, num_samples: int = 200,
                 save_results: bool = True, results_dir: str = None):
        """
        NMSE评估：在测试集上对比 基线模型 vs LS估计
        
        Args:
            test_data_path: 测试数据目录 (如 ../data/multiclass/test_seen)
            num_samples: 每个SNR测试的样本数
            save_results: 是否保存结果
            results_dir: 结果保存目录
        """
        print("\n" + "="*60)
        print("基线模型 NMSE 评估")
        print("="*60)
        
        if results_dir is None:
            results_dir = os.path.join(os.path.dirname(test_data_path), 
                                        '..', 'results_baseline')
        os.makedirs(results_dir, exist_ok=True)
        
        # 加载数据
        channels = np.load(os.path.join(test_data_path, 'channels_clean.npy'), mmap_mode='r')
        H_noisy_all = np.load(os.path.join(test_data_path, 'H_noisy.npy'), mmap_mode='r')
        labels = np.load(os.path.join(test_data_path, 'labels.npy'))
        power_factors = np.load(os.path.join(test_data_path, 'power_factors.npy'))
        
        valid_mask = power_factors > 1e-8
        
        SNR_VALUES = [0, 3, 5, 8, 10]
        results = {}
        
        for snr_db in SNR_VALUES:
            print(f"\n--- SNR = {snr_db} dB ---")
            
            # SNR-matched采样
            snr_mask = (labels[:, 2] == snr_db) & valid_mask
            valid_idx = np.where(snr_mask)[0]
            
            np.random.seed(42 + int(snr_db))
            if len(valid_idx) > num_samples:
                sel_idx = np.random.choice(valid_idx, num_samples, replace=False)
            else:
                sel_idx = valid_idx
            
            nmse_baseline_list = []
            nmse_ls_list = []
            
            batch_size = 16
            for start in tqdm(range(0, len(sel_idx), batch_size), desc=f"SNR={snr_db}dB"):
                end = min(start + batch_size, len(sel_idx))
                batch_idx = sel_idx[start:end]
                
                H_true = np.array([channels[i] for i in batch_idx])
                H_ls_np = np.array([H_noisy_all[i] for i in batch_idx])
                
                # 预先计算LS NMSE
                ls_nmse_batch = []
                for b in range(len(batch_idx)):
                    h_pwr = np.mean(np.abs(H_true[b]) ** 2)
                    nmse_ls = np.mean(np.abs(H_ls_np[b] - H_true[b]) ** 2) / max(h_pwr, 1e-30)
                    ls_nmse_db = 10 * np.log10(max(nmse_ls, 1e-30))
                    ls_nmse_batch.append(ls_nmse_db)
                
                # 基线模型估计
                H_ls_t = torch.from_numpy(H_ls_np.copy()).to(self.device)
                
                # 获取速度信息
                speeds = [float(labels[i, 1]) for i in batch_idx]
                avg_speed = np.mean(speeds)
                
                H_est, _ = self.estimate(
                    snr_db=float(snr_db),
                    speed_kmh=avg_speed,
                    H_ls_precomputed=H_ls_t
                )
                H_est_np = H_est.cpu().numpy()
                
                for b in range(len(batch_idx)):
                    h_pwr = np.mean(np.abs(H_true[b]) ** 2)
                    nmse_bl = np.mean(np.abs(H_est_np[b] - H_true[b]) ** 2) / max(h_pwr, 1e-30)
                    nmse_bl_db = 10 * np.log10(max(nmse_bl, 1e-30))
                    if np.isnan(nmse_bl_db) or np.isinf(nmse_bl_db) or np.isnan(ls_nmse_batch[b]) or np.isinf(ls_nmse_batch[b]):
                        continue
                    nmse_ls_list.append(ls_nmse_batch[b])
                    nmse_baseline_list.append(nmse_bl_db)
            
            avg_nmse_bl = np.mean(nmse_baseline_list) if nmse_baseline_list else float('nan')
            avg_nmse_ls = np.mean(nmse_ls_list) if nmse_ls_list else float('nan')
            improvement = avg_nmse_ls - avg_nmse_bl
            
            print(f"  LS估计 NMSE:   {avg_nmse_ls:.2f} dB")
            print(f"  基线模型 NMSE: {avg_nmse_bl:.2f} dB")
            print(f"  改进:          {improvement:.2f} dB")
            
            results[snr_db] = {
                'avg_nmse_baseline': float(avg_nmse_bl),
                'avg_nmse_ls': float(avg_nmse_ls),
                'improvement': float(improvement),
                'num_samples': len(nmse_baseline_list),
            }
        
        # 打印总结表
        print(f"\n{'='*60}")
        print(f"{'SNR(dB)':>8s} {'LS(dB)':>10s} {'Baseline(dB)':>14s} {'改进(dB)':>10s}")
        print("-" * 60)
        for snr in SNR_VALUES:
            r = results[snr]
            print(f"{snr:>6d}dB {r['avg_nmse_ls']:>10.2f} {r['avg_nmse_baseline']:>14.2f} {r['improvement']:>10.2f}")
        print("=" * 60)
        
        # 保存结果
        if save_results:
            # JSON
            result_file = os.path.join(results_dir, 'nmse_baseline_results.json')
            with open(result_file, 'w') as f:
                json.dump({str(k): v for k, v in results.items()}, f, indent=2)
            print(f"\n结果保存: {result_file}")
            
            # 绘图
            snr_list = sorted(results.keys())
            nmse_ls = [results[s]['avg_nmse_ls'] for s in snr_list]
            nmse_bl = [results[s]['avg_nmse_baseline'] for s in snr_list]
            
            plt.figure(figsize=(8, 5))
            plt.plot(snr_list, nmse_ls, 'g--D', label='LS Estimation', 
                     linewidth=2, markersize=8)
            plt.plot(snr_list, nmse_bl, 'r-^', label='Baseline (Same UNet, No Diffusion)',
                     linewidth=2, markersize=8)
            plt.xlabel('SNR (dB)', fontsize=12)
            plt.ylabel('NMSE (dB)', fontsize=12)
            plt.title('Baseline Model NMSE vs LS', fontsize=14)
            plt.legend(fontsize=11)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            fig_path = os.path.join(results_dir, 'nmse_baseline_vs_ls.png')
            plt.savefig(fig_path, dpi=150)
            plt.close()
            print(f"图表保存: {fig_path}")
        
        return results


def main():
    parser = argparse.ArgumentParser(description='基线模型NMSE推理评估')
    parser.add_argument('--checkpoint', type=str,
                        default='../data/models/baseline_no_diffusion/best_model.pth',
                        help='基线模型检查点路径')
    parser.add_argument('--data_dir', type=str, default='../data/multiclass',
                        help='数据根目录')
    parser.add_argument('--test_split', type=str, default='test_seen',
                        choices=['test_seen', 'test_unseen'],
                        help='测试集类型')
    parser.add_argument('--num_samples', type=int, default=200,
                        help='每个SNR测试的样本数')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU编号')
    parser.add_argument('--results_dir', type=str, default=None,
                        help='结果保存目录（默认: ../data/results_baseline）')
    args = parser.parse_args()
    
    configs = get_configs()
    configs['training'].gpu_id = args.gpu
    
    estimator = BaselineChannelEstimator(configs, args.checkpoint)
    
    test_data_path = os.path.join(args.data_dir, args.test_split)
    print(f"测试集: {test_data_path}")
    
    estimator.evaluate(
        test_data_path=test_data_path,
        num_samples=args.num_samples,
        results_dir=args.results_dir
    )
    
    print("\n✓ 基线模型推理评估完成！")


if __name__ == '__main__':
    main()
