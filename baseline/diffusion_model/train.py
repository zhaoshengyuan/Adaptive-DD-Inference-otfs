#!/usr/bin/env python3
"""
OTFS扩散模型训练脚本

训练逻辑：
1. 加载干净信道数据（已归一化）
2. 前向扩散：逐步加噪
3. 模型学习去噪
4. 定期验证和保存
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
from typing import Dict, Tuple, Optional
import json
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端

# 导入自定义模块
from model import OTFSDiffusionModel
from config import get_configs
from diffusers import DDPMScheduler, DDIMScheduler
from otfs_pilot import OTFSPilotGenerator
from otfs_signal import OTFSSignalGenerator

class OTFSChannelDataset(Dataset):
    """OTFS信道数据集 - 支持预划分目录结构 + 预计算LS加速
    
    新目录结构：
    - data_dir/train/      训练集 (240,000样本)
    - data_dir/val/        验证集 (30,000样本)
    - data_dir/test_seen/  测试集-已见场景 (30,000样本)
    - data_dir/test_unseen/ 测试集-未见场景 (30,000样本)
    """
    
    def __init__(self, data_dir: str, split: str = 'train', 
                 use_precomputed_ls: bool = True):
        """
        Args:
            data_dir: 数据根目录
            split: 'train', 'val', 'test_seen' 或 'test_unseen'
            use_precomputed_ls: 是否使用预计算的LS估计（加速训练）
        
        多场景数据集（已预划分）：
        - 训练集：240,000样本 (4场景×60类×1000)
        - 验证集：30,000样本 (4场景×60类×125)
        - 测试集seen：30,000样本 (4场景×60类×125)
        - 测试集unseen：30,000样本 (1场景×60类×500)
        """
        self.data_dir = data_dir
        self.split = split
        
        # 确定split目录路径
        split_dir = os.path.join(data_dir, split)
        if not os.path.exists(split_dir):
            raise ValueError(f"数据目录不存在: {split_dir}")
        
        # 加载根目录的元数据
        metadata_path = os.path.join(data_dir, 'metadata.json')
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        # 获取该split的数据形状
        if isinstance(self.metadata['data_shape'], dict):
            # 新格式：每个split有独立的shape
            shape = tuple(self.metadata['data_shape'][split])
        else:
            # 兼容旧格式
            shape = tuple(self.metadata['data_shape'])
        
        # 加载信道数据（使用mmap_mode加速）
        channels_path = os.path.join(split_dir, 'channels_clean.npy')
        self.channels = np.load(channels_path, mmap_mode='r')
        
        # 加载标签和功率因子
        self.labels = np.load(os.path.join(split_dir, 'labels.npy'))
        self.power_factors = np.load(os.path.join(split_dir, 'power_factors.npy'))
        
        # 加载预生成的带噪信道H_noisy（如果存在）
        self.use_precomputed_ls = False
        self.H_noisy = None
        if use_precomputed_ls:
            noisy_path = os.path.join(split_dir, 'H_noisy.npy')
            if os.path.exists(noisy_path):
                self.H_noisy = np.load(noisy_path, mmap_mode='r')
                self.use_precomputed_ls = True
                print(f"✓ 使用预生成带噪信道H_noisy (加速模式)")
            else:
                print(f"⚠ 未找到H_noisy.npy，将实时计算LS估计（较慢）")
        
        # 数据已预划分，直接使用所有索引
        self.num_samples = shape[0]
        
        print(f"{split}集: {self.num_samples} 个样本")
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # 数据已预划分，直接使用idx
        # 【关键优化】过滤零功率样本，避免浪费计算资源
        max_attempts = 100  # 最多尝试100次找到有效样本
        for attempt in range(max_attempts):
            # 加载信道数据（复数格式）
            channel_complex = self.channels[idx]  # [4, 4, 64, 128] complex64
            
            # 计算信道功率，跳过零功率样本
            power = float(self.power_factors[idx])
            if power < 1e-8:
                # 跳过零功率样本，随机选择下一个
                idx = (idx + 1) % self.num_samples
                continue
            
            # 分离实部和虚部，转换为实数张量（避免torch复数运算）
            channel_real = torch.from_numpy(channel_complex.real.copy()).float()  # [4, 4, 64, 128]
            channel_imag = torch.from_numpy(channel_complex.imag.copy()).float()  # [4, 4, 64, 128]
            
            # 在通道维度拼接实部和虚部：[4, 4, 64, 128] -> [8, 4, 64, 128]
            channel = torch.cat([channel_real, channel_imag], dim=0)  # [8, 4, 64, 128]
            
            # 加载标签 (新格式: [class_id, speed, snr, scene_id])
            label = self.labels[idx]
            class_id = int(label[0])
            speed_kmh = float(label[1])
            snr_db = float(label[2])
            
            # 构建返回字典
            result = {
                'channel': channel,
                'class_id': class_id,
                'speed_kmh': speed_kmh,
                'snr_db': snr_db,
                'power': power
            }
            
            # 加载预生成的带噪信道（如果有）
            if self.use_precomputed_ls and self.H_noisy is not None:
                H_noisy_complex = self.H_noisy[idx]  # [4, 4, 64, 128] complex64
                # 转换为实部虚部拼接格式，与原H_ls格式一致
                H_noisy_real = torch.from_numpy(H_noisy_complex.real.copy()).float()
                H_noisy_imag = torch.from_numpy(H_noisy_complex.imag.copy()).float()
                H_ls = torch.cat([H_noisy_real, H_noisy_imag], dim=0)  # [8, 4, 64, 128]
                result['H_ls'] = H_ls  # 保持key名为H_ls，避免修改其他代码
            
            return result
        
        # 如果100次都是零功率（极端情况），返回全零样本并警告
        print(f"⚠️  警告: 连续{max_attempts}次遇到零功率样本，返回全零样本")
        channel = torch.zeros(8, 4, 64, 128)
        return {
            'channel': channel,
            'class_id': 0,
            'speed_kmh': 10.0,
            'snr_db': 0.0,
            'power': 0.0
        }


class Trainer:
    """扩散模型训练器"""
    
    def __init__(self, configs: Dict):
        self.cfg = configs['training']
        self.model_cfg = configs['model']
        self.diff_cfg = configs['diffusion']
        self.otfs_cfg = configs['otfs']
        
        # 设备配置
        if self.cfg.device == 'cuda' and torch.cuda.is_available():
            # 设置使用指定的GPU
            torch.cuda.set_device(self.cfg.gpu_id)
            self.device = torch.device(f'cuda:{self.cfg.gpu_id}')
            print(f"使用设备: {self.device} ({torch.cuda.get_device_name(self.cfg.gpu_id)})")
        else:
            self.device = torch.device('cpu')
            print(f"使用设备: CPU")
        
        # 创建模型
        self.model = OTFSDiffusionModel(
            in_channels=self.model_cfg.in_channels,
            model_channels=self.model_cfg.model_channels,
            channel_mult=self.model_cfg.channel_mult,
            num_res_blocks=self.model_cfg.num_res_blocks,
            attention_resolutions=self.model_cfg.attention_resolutions,
            dropout=self.model_cfg.dropout,
            time_embed_dim=self.model_cfg.time_embed_dim,
            num_classes=self.model_cfg.num_classes,
            use_class_condition=self.model_cfg.use_class_condition,
            use_explicit_snr=self.model_cfg.use_explicit_snr,
            use_sinusoidal_snr_embed=self.model_cfg.use_sinusoidal_snr_embed,
            # 消融实验开关
            use_complex_unet=self.model_cfg.use_complex_unet,
            use_conditioning=self.model_cfg.use_conditioning
        ).to(self.device)
        
        # 打印模型信息
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"模型参数量: {total_params:,} ({total_params * 4 / 1024 / 1024:.2f} MB)")
        
        # 噪声调度器
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=self.diff_cfg.num_train_timesteps,
            beta_start=self.diff_cfg.beta_start,
            beta_end=self.diff_cfg.beta_end,
            beta_schedule=self.diff_cfg.beta_schedule,
            prediction_type=self.diff_cfg.prediction_type
        )
        
        # 优化器
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.cfg.learning_rate,
            weight_decay=self.cfg.weight_decay
        )
        
        # 学习率调度器
        if self.cfg.lr_scheduler == 'cosine':
            self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.cfg.num_epochs
            )
        else:
            self.lr_scheduler = None
        
        # 归一化统计量（用于跟踪训练数据的均值和标准差）
        self.residual_mean = None
        self.residual_std = None
        self.normalization_samples = 0  # 用于计算running statistics
        self._normalization_precomputed = False  # P5: 预计算标志，避免EMA覆盖
        
        # 混合精度训练（自动混合精度）
        self.use_amp = self.cfg.mixed_precision in ['fp16', 'bf16']
        if self.use_amp:
            # FP16 需要 Loss Scaling，BF16 不需要
            self.scaler = torch.amp.GradScaler('cuda',
                enabled=(self.cfg.mixed_precision == 'fp16'),
                init_scale=2.**16,      # 初始缩放因子
                growth_factor=2.0,      # 增长因子
                backoff_factor=0.5,     # 回退因子
                growth_interval=2000    # 增长间隔
            )
            self.amp_dtype = torch.float16 if self.cfg.mixed_precision == 'fp16' else torch.bfloat16
            print(f"✓ 启用混合精度训练: {self.cfg.mixed_precision.upper()}")
            if self.cfg.mixed_precision == 'fp16':
                print(f"  - Loss Scaling: 启用 (init_scale=2^16)")
                print(f"  - 数值范围: ±6.5e4")
            else:
                print(f"  - Loss Scaling: 禁用 (BF16 数值范围大)")
                print(f"  - 数值范围: ±3.4e38")
        else:
            self.scaler = None
            self.amp_dtype = torch.float32
            print("✓ 使用全精度训练: FP32")
        
        # 数值稳定性监控
        self.nan_count = 0
        self.inf_count = 0
        
        # 创建输出目录
        os.makedirs(self.cfg.output_dir, exist_ok=True)
        os.makedirs(self.cfg.log_dir, exist_ok=True)
        
        # TensorBoard
        self.writer = SummaryWriter(self.cfg.log_dir)
        
        # 可视化目录
        self.vis_dir = os.path.join(self.cfg.log_dir, 'visualizations')
        os.makedirs(self.vis_dir, exist_ok=True)
        
        # 训练状态
        self.epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        
        # 早停机制
        self.early_stopping_counter = 0  # 连续未改进的轮数
        self.best_epoch = 0  # 最佳模型对应的epoch
        
        # 训练历史记录（用于可视化）
        self.train_loss_history = []
        self.val_loss_history = []
        self.inference_nmse_history = []  # 总体平均NMSE
        self.inference_nmse_by_snr_history = {0.0: [], 3.0: [], 5.0: [], 8.0: [], 10.0: []}  # 各SNR的NMSE（DeepMIMO数据集）
        self.inference_ber_by_snr_history = {0.0: [], 3.0: [], 5.0: [], 8.0: [], 10.0: []}  # 各SNR的BER
        self.inference_ber_ls_by_snr_history = {0.0: [], 3.0: [], 5.0: [], 8.0: [], 10.0: []}  # LS的BER
        self.epoch_history = []
        
        # 用于测试的导频和信号生成器（标准OTFS Embedded Pilot）
        self.pilot_gen = OTFSPilotGenerator(
            n_doppler=self.otfs_cfg.n_doppler, n_delay=self.otfs_cfg.n_delay,
            pattern=self.otfs_cfg.pilot_pattern, pilot_power=self.otfs_cfg.pilot_power,
            k_max=self.otfs_cfg.k_max, l_max=self.otfs_cfg.l_max,
            pilot_position=self.otfs_cfg.pilot_position
        )
        self.signal_gen = OTFSSignalGenerator(self.pilot_gen)
        
        # 导频估计器（用于条件扩散训练）
        from otfs_pilot import PilotEstimator
        self.pilot_estimator = PilotEstimator(self.pilot_gen)
        
        # 【新增】导频位置掩码（用于导频一致性损失）
        self.pilot_mask_np = self.pilot_gen.pilot_mask  # [n_doppler, n_delay]
        self.pilot_mask_tensor = None  # 延迟初始化到正确设备
    
    def _precompute_normalization_stats(self, dataset):
        """
        P5: 预计算残差归一化统计量（基于训练集采样）
        
        解决根因：残差std≈0.005远小于扩散噪声std=1.0，
        归一化后残差std≈1.0，使扩散模型能有效学习。
        """
        if not self.cfg.use_normalization:
            return
        if not hasattr(dataset, 'H_noisy') or dataset.H_noisy is None:
            print("⚠ 无法预计算归一化统计量（无预计算H_noisy），将使用EMA在线估计")
            return
        
        print("\n预计算残差归一化统计量（P5关键修复）...")
        
        # 从有效样本中采样（排除零功率样本）
        valid_mask = dataset.power_factors > 1e-8
        valid_indices = np.where(valid_mask)[0]
        sample_size = min(10000, len(valid_indices))
        rng = np.random.RandomState(42)
        sample_indices = rng.choice(valid_indices, sample_size, replace=False)
        
        # 使用Welford在线算法计算mean和std，避免一次加载大量数据
        count = 0
        mean_acc = 0.0
        m2_acc = 0.0
        
        for i, idx in enumerate(sample_indices):
            h_clean = dataset.channels[idx]   # [4, 4, 64, 128] complex64
            h_noisy = dataset.H_noisy[idx]    # [4, 4, 64, 128] complex64
            residual = h_clean - h_noisy
            
            # 合并实部虚部为一个数组
            vals = np.concatenate([residual.real.ravel(), residual.imag.ravel()]).astype(np.float64)
            
            # 批量更新（整个样本的所有元素）
            batch_mean = vals.mean()
            batch_var = vals.var()
            batch_count = len(vals)
            
            # 合并到累积统计
            delta = batch_mean - mean_acc
            total_count = count + batch_count
            mean_acc = mean_acc + delta * batch_count / max(total_count, 1)
            m2_acc = m2_acc + batch_var * batch_count + delta ** 2 * count * batch_count / max(total_count, 1)
            count = total_count
            
            if (i + 1) % 2000 == 0:
                current_std = np.sqrt(m2_acc / max(count, 1))
                print(f"  进度: {i+1}/{sample_size}, 当前std={current_std:.6f}")
        
        self.residual_mean = float(mean_acc)
        self.residual_std = float(np.sqrt(m2_acc / max(count, 1)))
        self.residual_std = max(self.residual_std, self.cfg.normalization_eps)
        self._normalization_precomputed = True
        self.normalization_samples = count
        
        print(f"  残差统计量（{sample_size}个样本，{count}个元素）:")
        print(f"    mean = {self.residual_mean:.8f}")
        print(f"    std  = {self.residual_std:.8f}")
        print(f"    归一化因子: 1/{self.residual_std:.6f} = {1.0/self.residual_std:.1f}x")
        print(f"  ✓ 归一化后残差std≈1.0，与扩散噪声std=1.0匹配")
    
    def train(self):
        """主训练循环"""
        # 加载数据
        print("\n加载数据...")
        train_dataset = OTFSChannelDataset(self.cfg.data_dir, split='train')
        val_dataset = OTFSChannelDataset(self.cfg.data_dir, split='val')
        
        # P5: 预计算残差归一化统计量（训练开始前）
        self._precompute_normalization_stats(train_dataset)
        
        # 【方案6】0dB过采样：通过WeightedRandomSampler提高0dB采样概率
        train_sampler = None
        train_shuffle = True
        if self.cfg.use_snr_oversampling:
            # 默认采样权重：0dB=40%, 3/5/8/10dB各15%
            # 原始各SNR占比约20%，所以权重比 = 目标占比/原始占比
            default_weights = {0: 2.0, 3: 0.75, 5: 0.75, 8: 0.75, 10: 0.75}
            snr_weights = self.cfg.snr_sampling_weights if self.cfg.snr_sampling_weights else default_weights
            
            # 读取每个样本的SNR标签，分配采样权重
            labels = train_dataset.labels  # [N, 4] = [class_id, speed, snr, scene_id]
            sample_weights = np.ones(len(train_dataset), dtype=np.float64)
            snr_counts = {}
            for i in range(len(train_dataset)):
                snr_val = float(labels[i][2])
                # 找最近的SNR bucket
                closest_snr = min(snr_weights.keys(), key=lambda x: abs(x - snr_val))
                sample_weights[i] = snr_weights[closest_snr]
                snr_counts[closest_snr] = snr_counts.get(closest_snr, 0) + 1
            
            train_sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(train_dataset),  # 每epoch总采样数不变
                replacement=True  # 有放回采样（0dB样本会被重复抽取）
            )
            train_shuffle = False  # sampler和shuffle不能同时使用
            
            print(f"\n✓ 0dB过采样已启用:")
            print(f"  采样权重: {snr_weights}")
            print(f"  各SNR样本数: {snr_counts}")
            total_weight = sum(sample_weights)
            for snr in sorted(snr_counts.keys()):
                snr_mask = np.array([abs(float(labels[i][2]) - snr) < 0.5 for i in range(len(train_dataset))])
                effective_pct = sample_weights[snr_mask].sum() / total_weight * 100
                print(f"  SNR={snr:2.0f}dB: {snr_counts[snr]}个样本, 有效采样占比={effective_pct:.1f}%")
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.cfg.batch_size,
            shuffle=train_shuffle,
            sampler=train_sampler,
            num_workers=self.cfg.num_workers,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            pin_memory=True
        )
        
        print(f"\n开始训练（{self.cfg.num_epochs} epochs）...")
        
        # 【新增】打印训练改进配置
        print("\n训练改进配置:")
        if self.cfg.use_snr_adaptive_loss:
            print(f"  ✓ SNR自适应损失权重: 启用 (温度={self.cfg.snr_loss_temperature}, "
                  f"权重范围=[{self.cfg.snr_loss_min_weight}, {self.cfg.snr_loss_max_weight}])")
        if self.cfg.use_curriculum_learning:
            print(f"  ✓ 课程学习: 启用 (预热{self.cfg.curriculum_warmup_epochs}轮, "
                  f"只用SNR>={self.cfg.curriculum_snr_threshold}dB样本)")
        if self.cfg.use_pilot_consistency_loss:
            print(f"  ✓ 导频一致性损失: 启用 (权重={self.cfg.pilot_consistency_weight})")
        if self.cfg.use_snr_oversampling:
            print(f"  ✓ 0dB过采样: 启用 (0dB=40%, 其他SNR各15%)")
        
        start_epoch = self.epoch + 1 if self.epoch > 0 else 0
        for epoch in range(start_epoch, self.cfg.num_epochs):
            self.epoch = epoch
            
            # 训练
            train_loss = self.train_epoch(train_loader)
            
            # 记录训练损失
            self.train_loss_history.append(train_loss)
            self.epoch_history.append(epoch + 1)
            
            # 验证（每轮都验证）
            val_loss = self.validate(val_loader)
            self.val_loss_history.append(val_loss)
            
            # 检查是否改进（早停逻辑）
            improvement = self.best_val_loss - val_loss
            if improvement > self.cfg.early_stopping_min_delta:
                # 有改进：保存最佳模型，重置计数器
                self.best_val_loss = val_loss
                self.best_epoch = epoch + 1
                self.early_stopping_counter = 0
                self.save_checkpoint('best_model.pth')
                print(f"  ✓ 新最佳模型! val_loss={val_loss:.6f} (改进={improvement:.6f})")
            else:
                # 无改进：增加计数器
                self.early_stopping_counter += 1
                print(f"  ⚠ val_loss={val_loss:.6f} (未改进，已{self.early_stopping_counter}/{self.cfg.early_stopping_patience}轮)")
            
            # 可视化测试（可选，每5轮或最后一轮）
            if (epoch + 1) % 5 == 0 or (epoch + 1) == self.cfg.num_epochs:
                print("  生成可视化结果...")
                avg_nmse, avg_nmse_by_snr = self.visualize_inference(val_loader)
                self.inference_nmse_history.append(avg_nmse)
                
                # 记录每个SNR的NMSE
                for snr, nmse_val in avg_nmse_by_snr.items():
                    self.inference_nmse_by_snr_history[snr].append(nmse_val)
                
                # 绘制训练曲线
                self._plot_training_curves()
            
            # 早停检查
            if self.cfg.use_early_stopping and self.early_stopping_counter >= self.cfg.early_stopping_patience:
                print(f"\n⚠ 早停触发！连续{self.cfg.early_stopping_patience}轮未改进")
                print(f"  最佳模型: epoch={self.best_epoch}, val_loss={self.best_val_loss:.6f}")
                break
            
            # 定期保存
            if (epoch + 1) % self.cfg.save_every_epochs == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch+1}.pth')
            
            # 更新学习率
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()
        
        # 训练结束总结
        print("\n" + "="*80)
        print("训练完成！")
        print("="*80)
        print(f"总训练轮数: {epoch + 1}/{self.cfg.num_epochs}")
        print(f"最佳模型: epoch={self.best_epoch}, val_loss={self.best_val_loss:.6f}")
        if self.cfg.use_early_stopping:
            if self.early_stopping_counter >= self.cfg.early_stopping_patience:
                print(f"停止原因: 早停机制触发（{self.cfg.early_stopping_patience}轮未改进）")
            else:
                print(f"停止原因: 达到最大训练轮数")
        print("="*80)
        
        # 报告数值稳定性统计
        if self.use_amp and (self.nan_count > 0 or self.inf_count > 0):
            print(f"\n⚠️  数值稳定性统计:")
            print(f"  - NaN 检测次数: {self.nan_count}")
            print(f"  - Inf 检测次数: {self.inf_count}")
            print(f"  - 总训练步数: {self.global_step}")
            print(f"  - 问题比例: {(self.nan_count + self.inf_count) / self.global_step * 100:.2f}%")
            if (self.nan_count + self.inf_count) / self.global_step > 0.01:
                print(f"  ⚠️  警告: 数值问题较多 (>1%)，建议检查超参数或使用 BF16")
            else:
                print(f"  ✓ 数值问题在可接受范围内 (<1%)")
        elif self.use_amp:
            print(f"\n✓ 数值稳定性良好: 未检测到 NaN/Inf")
        
        self.writer.close()
    
    def train_epoch(self, dataloader: DataLoader) -> float:
        """训练一个epoch - 条件扩散训练（方案3）"""
        self.model.train()
        total_loss = 0
        
        # 检查是否使用预计算LS（从dataloader的dataset获取）
        use_precomputed = getattr(dataloader.dataset, 'use_precomputed_ls', False)
        
        pbar = tqdm(dataloader, desc=f"Epoch {self.epoch+1}")
        for batch in pbar:
            # 获取数据
            channels = batch['channel'].to(self.device)  # [batch, 8, 4, 64, 128] (实部+虚部)
            class_ids = batch['class_id'].to(self.device)
            speed_kmh = batch['speed_kmh'].to(self.device)  # [batch] 速度(km/h)
            snr_db = batch['snr_db'].to(self.device)  # [batch] SNR(dB)
            
            batch_size = channels.shape[0]
            
            # ============ 【新增】课程学习：预热期只用高SNR样本 ============
            if self.cfg.use_curriculum_learning and self.epoch < self.cfg.curriculum_warmup_epochs:
                # 筛选高SNR样本
                high_snr_mask = snr_db >= self.cfg.curriculum_snr_threshold
                if high_snr_mask.sum() == 0:
                    # 如果当前batch没有高SNR样本，跳过
                    continue
                if high_snr_mask.sum() < batch_size:
                    # 只保留高SNR样本
                    channels = channels[high_snr_mask]
                    class_ids = class_ids[high_snr_mask]
                    speed_kmh = speed_kmh[high_snr_mask]
                    snr_db = snr_db[high_snr_mask]
                    if 'H_ls' in batch:
                        batch['H_ls'] = batch['H_ls'][high_snr_mask.cpu()]
                    batch_size = channels.shape[0]
            
            # ============ 条件扩散训练：获取LS初始化 ============
            if self.cfg.use_ls_condition and torch.rand(1).item() < self.cfg.ls_init_ratio:
                # 方案A：使用预计算的LS估计（快速路径）
                if use_precomputed and 'H_ls' in batch:
                    H_ls = batch['H_ls'].to(self.device)  # [batch, 8, 4, 64, 128]
                    residual = channels - H_ls
                else:
                    # 方案B：实时计算LS估计（慢速路径，回退方案）
                    # 将实部虚部格式转换为复数格式
                    n_rx = channels.shape[1] // 2  # 4
                    H_true_real = channels[:, :n_rx, :, :, :]  # [batch, 4, 4, 64, 128]
                    H_true_imag = channels[:, n_rx:, :, :, :]  # [batch, 4, 4, 64, 128]
                    H_true_complex = torch.complex(H_true_real, H_true_imag)
                    
                    # 生成发射信号和导频
                    X, X_pilot = self.signal_gen.generate_transmitted_signal(
                        batch_size=batch_size, modulation='QPSK', device=self.device
                    )
                    
                    # 生成含噪接收信号（使用batch中的SNR）
                    Y_list = []
                    for i in range(batch_size):
                        Y_i = self.signal_gen.generate_received_signal(
                            H_true_complex[i:i+1], X[i:i+1], snr_db[i].item(), device=self.device
                        )
                        Y_list.append(Y_i)
                    Y = torch.cat(Y_list, dim=0)
                    
                    # LS估计
                    H_ls_complex = self.pilot_estimator.ls_estimation(Y, X_pilot)
                    
                    # 转换回实部虚部格式
                    H_ls = self._complex_to_real_imag(H_ls_complex)
                    
                    # 计算残差（真实信道 - LS估计）
                    residual = channels - H_ls
            else:
                # 不使用LS条件，传统扩散训练
                residual = channels
                H_ls = torch.zeros_like(channels)
            
            # 【NaN检测与修复】检查residual是否包含NaN/Inf
            if torch.isnan(residual).any() or torch.isinf(residual).any():
                self.nan_count += 1
                print(f"⚠️  警告: residual包含NaN/Inf (第{self.nan_count}次)，尝试修复...")
                # 修复策略：将NaN替换为0
                residual = torch.where(torch.isnan(residual) | torch.isinf(residual), 
                                      torch.zeros_like(residual), 
                                      residual)
                print(f"   ✓ 已将NaN/Inf替换为0，继续训练")
            
            # 归一化残差（可选，提升数值稳定性）
            residual = self.normalize_residual(residual, update_stats=True)
            
            # 【新增】SNR自适应残差归一化
            # 使不同SNR的残差具有相似尺度，便于扩散模型学习
            residual = self.snr_adaptive_normalize(residual, snr_db)
            
            # 【方案1】DDIM多尺度训练：采样时间步
            if self.diff_cfg.use_ddim_training and torch.rand(1).item() < self.diff_cfg.ddim_train_prob:
                # 使用DDIM跳跃式采样（模拟推理时的跳跃）
                timesteps = self.sample_ddim_timesteps(batch_size)
            else:
                # 传统DDPM均匀采样（保持多样性）
                timesteps = torch.randint(
                    0, self.noise_scheduler.config.num_train_timesteps, 
                    (batch_size,), device=self.device
                ).long()
            
            # 采样噪声
            noise = torch.randn_like(residual)
            
            # 前向扩散：对残差添加噪声
            noisy_residual = self.noise_scheduler.add_noise(residual, noise, timesteps)
            
            # 【NaN检测与修复】检查noisy_residual
            if torch.isnan(noisy_residual).any() or torch.isinf(noisy_residual).any():
                self.nan_count += 1
                print(f"⚠️  警告: noisy_residual包含NaN/Inf (第{self.nan_count}次)，尝试修复...")
                # 修复策略：重新采样噪声并添加
                noise = torch.randn_like(residual)
                noisy_residual = self.noise_scheduler.add_noise(residual, noise, timesteps)
                # 如果仍然有NaN，替换为0
                if torch.isnan(noisy_residual).any() or torch.isinf(noisy_residual).any():
                    noisy_residual = torch.where(torch.isnan(noisy_residual) | torch.isinf(noisy_residual),
                                                torch.zeros_like(noisy_residual),
                                                noisy_residual)
                print(f"   ✓ 已修复noisy_residual，继续训练")
            
            # 模型输入：归一化的LS估计 + 噪声残差（P5b: H_ls也归一化到同尺度）
            model_input = H_ls / self.residual_std + noisy_residual
            
            # 【数值稳定性保护0】裁剪输入到合理范围（防止极端值传入模型）
            model_input = torch.clamp(model_input, min=-100.0, max=100.0)
            
            # 【NaN检测与修复】检查model_input
            if torch.isnan(model_input).any() or torch.isinf(model_input).any():
                self.nan_count += 1
                print(f"⚠️  警告: model_input包含NaN/Inf (第{self.nan_count}次)，尝试修复...")
                # 修复策略：将NaN替换为0
                model_input = torch.where(torch.isnan(model_input) | torch.isinf(model_input),
                                         torch.zeros_like(model_input),
                                         model_input)
                print(f"   ✓ 已修复model_input，继续训练")
            
            # 混合精度训练：前向传播
            with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=self.amp_dtype):
                # 模型预测
                if self.model_cfg.use_explicit_snr:
                    pred = self.model(model_input, timesteps, speed_kmh=speed_kmh, snr_db=snr_db)
                else:
                    pred = self.model(model_input, timesteps, class_labels=class_ids)
                
                # 根据prediction_type确定目标
                if self.diff_cfg.prediction_type == 'epsilon':
                    # 预测噪声ε
                    target = noise
                elif self.diff_cfg.prediction_type == 'sample':
                    # 预测干净残差x_0
                    target = residual
                elif self.diff_cfg.prediction_type == 'v_prediction':
                    # 【方案A】预测速度v = α_t * ε - σ_t * x_0
                    # 从scheduler获取α_t和σ_t
                    alphas_cumprod = self.noise_scheduler.alphas_cumprod.to(self.device)
                    alpha_t = alphas_cumprod[timesteps].view(-1, 1, 1, 1, 1)  # [batch, 1, 1, 1, 1]
                    sigma_t = torch.sqrt(1 - alpha_t)
                    sqrt_alpha_t = torch.sqrt(alpha_t)
                    # v = sqrt(α_t) * ε - sqrt(1-α_t) * x_0
                    target = sqrt_alpha_t * noise - sigma_t * residual
                else:
                    raise ValueError(f"未知的prediction_type: {self.diff_cfg.prediction_type}")
                
                # 【数值稳定性保护1】裁剪模型输出，防止极端值
                # BF16范围：约±3.4e38，我们裁剪到±100（信道估计的合理范围）
                pred = torch.clamp(pred, min=-100.0, max=100.0)
                
                # 【NaN检测与修复】检查模型预测（裁剪后理论上不应该有Inf，但仍检查NaN）
                if torch.isnan(pred).any() or torch.isinf(pred).any():
                    self.nan_count += 1
                    print(f"⚠️  警告: 模型预测pred包含NaN/Inf (第{self.nan_count}次)")
                    # 修复：将NaN/Inf替换为0（而不是跳过）
                    pred = torch.where(torch.isnan(pred) | torch.isinf(pred),
                                      torch.zeros_like(pred),
                                      pred)
                    print(f"   ✓ 已修复pred中的NaN/Inf，继续训练")
                
                # 计算损失
                if self.cfg.use_min_snr_loss:
                    # 使用Min-SNR加权损失（改善高SNR性能）
                    loss = self.compute_loss_with_min_snr(pred, target, timesteps, 
                                                          gamma=self.cfg.min_snr_gamma)
                elif self.cfg.use_snr_adaptive_loss:
                    # 【新增】使用SNR自适应加权损失（改善低SNR性能）
                    loss = self.compute_loss_with_snr_weighting(pred, target, snr_db)
                else:
                    # 标准MSE损失
                    loss = self.complex_mse_loss(pred, target)
                
                # 【新增】导频一致性损失（训练时DC）
                if self.cfg.use_pilot_consistency_loss:
                    pilot_loss = self.compute_pilot_consistency_loss(pred, timesteps)
                    loss = loss + self.cfg.pilot_consistency_weight * pilot_loss
                
                # 【NaN检测】检查损失值
                if torch.isnan(loss) or torch.isinf(loss):
                    self.nan_count += 1
                    print(f"⚠️  警告: 损失值为NaN/Inf (第{self.nan_count}次)")
                    print(f"   ⚠️  损失为NaN说明计算有严重问题，跳过此batch")
                    continue  # 损失NaN必须跳过，否则梯度会全是NaN
            
            # 混合精度训练：反向传播
            self.optimizer.zero_grad()
            if self.use_amp:
                # 使用 GradScaler 缩放损失并反向传播
                self.scaler.scale(loss).backward()
                
                # Unscale 梯度（必须在裁剪之前）
                self.scaler.unscale_(self.optimizer)
                
                # 检测数值问题（NaN/Inf）
                has_nan_inf = False
                for p in self.model.parameters():
                    if p.grad is not None:
                        if torch.isnan(p.grad).any():
                            self.nan_count += 1
                            has_nan_inf = True
                            break
                        if torch.isinf(p.grad).any():
                            self.inf_count += 1
                            has_nan_inf = True
                            break
                
                # 梯度裁剪（防止梯度爆炸）
                if self.cfg.gradient_clip > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.cfg.gradient_clip
                    )
                    # 记录梯度范数到 TensorBoard
                    if self.global_step % self.cfg.log_every_steps == 0:
                        self.writer.add_scalar('train/grad_norm', grad_norm.item(), self.global_step)
                
                # 更新权重（如果有 NaN/Inf 会自动跳过）
                self.scaler.step(self.optimizer)
                self.scaler.update()
                
                # 记录 Loss Scale
                if self.global_step % self.cfg.log_every_steps == 0:
                    self.writer.add_scalar('train/loss_scale', 
                                          self.scaler.get_scale(), self.global_step)
                
                # 警告数值问题
                if has_nan_inf:
                    print(f"\n⚠️  警告: 检测到数值问题 (NaN: {self.nan_count}, Inf: {self.inf_count})")
                    print(f"    Loss Scale 将自动调整，跳过本次更新")
            else:
                # 传统FP32训练
                loss.backward()
                
                # 梯度裁剪
                if self.cfg.gradient_clip > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.cfg.gradient_clip
                    )
                    if self.global_step % self.cfg.log_every_steps == 0:
                        self.writer.add_scalar('train/grad_norm', grad_norm.item(), self.global_step)
                
                self.optimizer.step()
            
            # 记录
            total_loss += loss.item()
            self.global_step += 1
            
            # 更新进度条
            pbar.set_postfix({'loss': loss.item()})
            
            # TensorBoard日志
            if self.global_step % self.cfg.log_every_steps == 0:
                self.writer.add_scalar('train/loss', loss.item(), self.global_step)
                self.writer.add_scalar('train/lr', self.optimizer.param_groups[0]['lr'], 
                                     self.global_step)
        
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {self.epoch+1} - 训练损失: {avg_loss:.6f}")
        return avg_loss
    
    def sample_ddim_timesteps(self, batch_size: int) -> torch.Tensor:
        """
        【方案1】DDIM多尺度训练：采样DDIM风格的时间步
        
        核心思想：
        - 推理时用DDIM跳跃式采样（如20步：0, 50, 100, ..., 950）
        - 训练时也模拟这种跳跃，让模型学会处理大步长
        
        Args:
            batch_size: batch大小
            
        Returns:
            timesteps: [batch_size] 张量，DDIM采样的时间步
        """
        # 随机选择一个DDIM步数（10, 20, 50, 100）
        num_inference_steps = np.random.choice(self.diff_cfg.ddim_train_steps)
        
        # 计算DDIM的时间步序列（跳跃式）
        # 例如：num_train_timesteps=1000, num_inference_steps=20
        # 则timesteps = [0, 50, 100, 150, ..., 950]
        step_ratio = self.noise_scheduler.config.num_train_timesteps // num_inference_steps
        ddim_timesteps = (np.arange(num_inference_steps) * step_ratio).astype(np.int64)
        
        # 为batch中每个样本随机选择一个DDIM时间步
        # 这样每个样本都在学习DDIM序列中的某一步
        indices = torch.randint(0, len(ddim_timesteps), (batch_size,), device=self.device)
        timesteps = torch.from_numpy(ddim_timesteps).to(self.device)[indices]
        
        return timesteps.long()
    
    def validate(self, dataloader: DataLoader) -> float:
        """验证 - 条件扩散（方案3）"""
        self.model.eval()
        total_loss = 0
        valid_batches = 0  # 统计有效batch数量
        
        # 【新增】按SNR分别统计损失（监控高低SNR性能变化）
        snr_loss_dict = {}  # {snr_bucket: [losses]}
        snr_buckets = [0, 3, 5, 8, 10]  # SNR区间
        for snr in snr_buckets:
            snr_loss_dict[snr] = []
        
        # 检查是否使用预计算LS
        use_precomputed = getattr(dataloader.dataset, 'use_precomputed_ls', False)
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="验证"):
                channels = batch['channel'].to(self.device)
                class_ids = batch['class_id'].to(self.device)
                speed_kmh = batch['speed_kmh'].to(self.device)  # [batch] 速度(km/h)
                snr_db = batch['snr_db'].to(self.device)  # [batch] SNR(dB)
                
                batch_size = channels.shape[0]
                
                # ============ 条件扩散验证：获取LS初始化 ============
                if self.cfg.use_ls_condition:
                    # 方案A：使用预计算的LS估计（快速路径）
                    if use_precomputed and 'H_ls' in batch:
                        H_ls = batch['H_ls'].to(self.device)
                        residual = channels - H_ls
                    else:
                        # 方案B：实时计算LS估计（慢速路径）
                        n_rx = channels.shape[1] // 2
                        H_true_real = channels[:, :n_rx, :, :, :]
                        H_true_imag = channels[:, n_rx:, :, :, :]
                        H_true_complex = torch.complex(H_true_real, H_true_imag)
                        
                        X, X_pilot = self.signal_gen.generate_transmitted_signal(
                            batch_size=batch_size, modulation='QPSK', device=self.device
                        )
                        
                        Y_list = []
                        for i in range(batch_size):
                            Y_i = self.signal_gen.generate_received_signal(
                                H_true_complex[i:i+1], X[i:i+1], snr_db[i].item(), device=self.device
                            )
                            Y_list.append(Y_i)
                        Y = torch.cat(Y_list, dim=0)
                        
                        H_ls_complex = self.pilot_estimator.ls_estimation(Y, X_pilot)
                        H_ls = self._complex_to_real_imag(H_ls_complex)
                        residual = channels - H_ls
                else:
                    residual = channels
                    H_ls = torch.zeros_like(channels)
                
                # 【NaN检测】检查residual是否包含NaN/Inf（零功率样本可能导致）
                if torch.isnan(residual).any() or torch.isinf(residual).any():
                    residual = torch.where(torch.isnan(residual) | torch.isinf(residual),
                                          torch.zeros_like(residual), residual)
                
                # 归一化残差（与训练保持一致！）
                residual = self.normalize_residual(residual, update_stats=False)
                
                # 【新增】SNR自适应残差归一化（与训练保持一致！）
                residual = self.snr_adaptive_normalize(residual, snr_db)
                
                timesteps = torch.randint(
                    0, self.noise_scheduler.config.num_train_timesteps, 
                    (batch_size,), device=self.device
                ).long()
                
                noise = torch.randn_like(residual)
                noisy_residual = self.noise_scheduler.add_noise(residual, noise, timesteps)
                
                # 模型输入（混合精度）（P5b: H_ls归一化到同尺度）
                model_input = H_ls / self.residual_std + noisy_residual
                
                with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=self.amp_dtype):
                    if self.model_cfg.use_explicit_snr:
                        pred = self.model(model_input, timesteps, speed_kmh=speed_kmh, snr_db=snr_db)
                    else:
                        pred = self.model(model_input, timesteps, class_labels=class_ids)
                    
                    # 根据prediction_type确定目标（与训练一致）
                    if self.diff_cfg.prediction_type == 'epsilon':
                        target = noise
                    elif self.diff_cfg.prediction_type == 'v_prediction':
                        # 【方案A】v-prediction目标
                        alphas_cumprod = self.noise_scheduler.alphas_cumprod.to(self.device)
                        alpha_t = alphas_cumprod[timesteps].view(-1, 1, 1, 1, 1)
                        sigma_t = torch.sqrt(1 - alpha_t)
                        sqrt_alpha_t = torch.sqrt(alpha_t)
                        target = sqrt_alpha_t * noise - sigma_t * residual
                    else:  # 'sample'
                        target = residual
                    
                    # 【NaN检测】裁剪模型输出
                    pred = torch.clamp(pred, min=-100.0, max=100.0)
                    
                    # 使用与训练相同的损失函数
                    if self.cfg.use_min_snr_loss:
                        loss = self.compute_loss_with_min_snr(pred, target, timesteps,
                                                              gamma=self.cfg.min_snr_gamma)
                    else:
                        loss = self.complex_mse_loss(pred, target)
                    
                    # 【NaN检测】跳过NaN损失
                    if torch.isnan(loss) or torch.isinf(loss):
                        continue
                
                total_loss += loss.item()
                valid_batches += 1
                
                # 【新增】按SNR分别统计损失
                # 计算每个样本的损失（不求mean）
                sample_losses = torch.mean((pred - target) ** 2, dim=list(range(1, pred.ndim)))
                for i in range(len(snr_db)):
                    snr_val = snr_db[i].item()
                    # 找到最近的SNR bucket
                    closest_snr = min(snr_buckets, key=lambda x: abs(x - snr_val))
                    snr_loss_dict[closest_snr].append(sample_losses[i].item())
        
        # 使用有效batch数量计算平均损失
        if valid_batches > 0:
            avg_loss = total_loss / valid_batches
        else:
            avg_loss = float('inf')  # 如果全是NaN，返回inf而不是nan
        print(f"  验证损失: {avg_loss:.6f} ({valid_batches}/{len(dataloader)} 有效batch)")
        
        # 【新增】打印按SNR分别统计的损失（重点监控0dB和10dB）
        print(f"  按SNR分解: ", end="")
        for snr in snr_buckets:
            if snr_loss_dict[snr]:
                snr_avg = sum(snr_loss_dict[snr]) / len(snr_loss_dict[snr])
                print(f"{snr}dB={snr_avg:.4f} ", end="")
                # 记录到TensorBoard
                self.writer.add_scalar(f'val/loss_snr{snr}', snr_avg, self.epoch)
        print()  # 换行
        
        self.writer.add_scalar('val/loss', avg_loss, self.epoch)
        
        return avg_loss
    
    @staticmethod
    def complex_mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        实数MSE损失（实部虚部分离后的格式）
        输入: [batch, 8, 4, 64, 128]，其中8通道=4实部+4虚部
        """
        # 直接计算实数MSE，因为数据已经是实部虚部分离的实数格式
        mse = torch.mean((pred - target) ** 2)
        return mse
    
    def compute_loss_with_min_snr(self, pred: torch.Tensor, target: torch.Tensor, 
                                   timesteps: torch.Tensor, gamma: float = 5.0) -> torch.Tensor:
        """
        Min-SNR加权损失函数（数值稳定版）
        
        原理：限制低SNR时间步的权重，提升高SNR时间步的相对权重，
             从而平衡训练，改善高SNR性能。
        
        参考："Efficient Diffusion Training via Min-SNR Weighting Strategy" (2023)
        
        Args:
            pred: 模型预测，shape [batch, 8, 4, 64, 128]
            target: 真实目标，shape [batch, 8, 4, 64, 128]
            timesteps: 时间步，shape [batch]
            gamma: SNR裁剪阈值（推荐5.0）
        
        Returns:
            加权后的MSE损失
        """
        # 计算基础MSE损失（不降维，保持batch维度）
        mse_loss = (pred - target) ** 2
        # 降维到 [batch]
        mse_loss = mse_loss.mean(dim=list(range(1, mse_loss.ndim)))
        
        # 获取alphas_cumprod (累积的α)
        alphas_cumprod = self.noise_scheduler.alphas_cumprod.to(pred.device)
        alphas_cumprod_t = alphas_cumprod[timesteps]  # shape: [batch]
        
        # 【数值稳定性改进1】：裁剪alpha到安全范围，避免除零或极端值
        # alpha接近1 → SNR爆炸；alpha接近0 → SNR接近0
        alphas_cumprod_t = torch.clamp(alphas_cumprod_t, min=1e-6, max=1.0 - 1e-6)
        
        # 计算SNR = α_t / (1 - α_t)
        # 当α接近1时（低噪声），SNR很大
        # 当α接近0时（高噪声），SNR很小
        snr = alphas_cumprod_t / (1.0 - alphas_cumprod_t)
        
        # 【数值稳定性改进2】：裁剪SNR到合理范围 [0.001, 1000]
        # 避免极端SNR导致权重异常
        snr = torch.clamp(snr, min=1e-3, max=1000.0)
        
        # Min-SNR权重：weight = min(SNR, gamma) / SNR
        # 效果：
        #  - 当SNR < gamma时：weight = 1 （保持原权重）
        #  - 当SNR > gamma时：weight = gamma/SNR < 1 （降低权重）
        # 这样可以限制低噪声（高SNR）时间步的损失贡献，
        # 相对提升高噪声（低SNR）时间步的重要性
        min_snr_gamma = torch.clamp(snr, max=gamma)
        weight = min_snr_gamma / snr
        
        # 【数值稳定性改进3】：裁剪权重到合理范围 [0.01, 1.0]
        # 避免权重过小或过大导致梯度异常
        weight = torch.clamp(weight, min=0.01, max=1.0)
        
        # 【数值稳定性改进4】：NaN检查
        if torch.isnan(weight).any() or torch.isinf(weight).any():
            # 如果出现NaN/Inf，降级为标准MSE损失
            return mse_loss.mean()
        
        # 应用权重
        weighted_loss = (mse_loss * weight).mean()
        
        # 最终NaN检查
        if torch.isnan(weighted_loss) or torch.isinf(weighted_loss):
            return mse_loss.mean()
        
        return weighted_loss
    
    def compute_snr_adaptive_weights(self, snr_db: torch.Tensor) -> torch.Tensor:
        """
        计算SNR自适应损失权重（修正版：不归一化，更激进地加权低SNR）
        
        核心思想：低SNR样本更难学习，给予更高的损失权重
        使用Gemini建议的简单公式：weight = 1 + (10 - snr_db) / 10
        - 0dB: weight = 2.0（加倍惩罚）
        - 5dB: weight = 1.5
        - 10dB: weight = 1.0（正常权重）
        
        Args:
            snr_db: 每个样本的SNR值 [batch]
        
        Returns:
            weights: 每个样本的损失权重 [batch]
        """
        # Gemini建议的简单线性公式：SNR越低权重越大
        # 0dB -> 2.0, 5dB -> 1.5, 10dB -> 1.0
        reference_snr = 10.0  # 参考SNR，此时权重为1.0
        weights = 1.0 + (reference_snr - snr_db) / reference_snr
        
        # 裁剪到合理范围 [0.5, 3.0]
        # 允许更大的最大权重（3.0），让0dB样本获得更多关注
        weights = torch.clamp(weights, min=0.5, max=3.0)
        
        # 【关键修正】不做归一化！让低SNR样本真正获得更高的梯度
        # 之前归一化导致权重被拉平，低SNR的加权效果被稀释
        
        return weights
    
    def compute_pilot_consistency_loss(self, pred: torch.Tensor, 
                                        timesteps: torch.Tensor) -> torch.Tensor:
        """
        计算导频一致性损失
        
        核心思想：在导频位置，真实残差应该接近0（因为H_LS在导频位置是准确的）
        因此鼓励模型预测的v或epsilon在导频位置也符合残差为0的目标
        
        对于v-prediction: 当残差r=0时，v = sqrt(α)*ε - sqrt(1-α)*0 = sqrt(α)*ε
        对于epsilon-prediction: 当残差r=0时，模型应该准确预测噪声
        
        简化实现：在导频位置对预测值施加L2正则化，鼓励其幅度较小
        
        Args:
            pred: 模型预测 [batch, 8, 4, 64, 128]
            timesteps: 时间步 [batch]
        
        Returns:
            pilot_loss: 导频位置的一致性损失标量
        """
        # 延迟初始化pilot_mask_tensor
        if self.pilot_mask_tensor is None:
            mask = torch.from_numpy(self.pilot_mask_np).float().to(self.device)
            # 扩展到 [1, 1, 1, n_doppler, n_delay]
            self.pilot_mask_tensor = mask.unsqueeze(0).unsqueeze(0).unsqueeze(0)
        
        # 在导频位置计算预测值的L2范数
        # 这会鼓励模型在导频位置产生较小的预测幅度
        # 对于残差学习，这意味着模型预测的修正量在导频位置应该较小
        pilot_pred = pred * self.pilot_mask_tensor  # 只保留导频位置
        pilot_loss = torch.mean(pilot_pred ** 2)
        
        return pilot_loss
    
    def compute_loss_with_snr_weighting(self, pred: torch.Tensor, target: torch.Tensor,
                                         snr_db: torch.Tensor) -> torch.Tensor:
        """
        计算带SNR自适应权重的损失
        
        Args:
            pred: 模型预测 [batch, 8, 4, 64, 128]
            target: 目标值 [batch, 8, 4, 64, 128]
            snr_db: 每个样本的SNR [batch]
        
        Returns:
            加权后的损失标量
        """
        # 计算每个样本的MSE损失 [batch]
        mse_per_sample = torch.mean((pred - target) ** 2, dim=list(range(1, pred.ndim)))
        
        # 计算SNR自适应权重 [batch]
        weights = self.compute_snr_adaptive_weights(snr_db)
        
        # 加权平均
        weighted_loss = (mse_per_sample * weights).mean()
        
        return weighted_loss
    
    def save_checkpoint(self, filename: str):
        """保存检查点"""
        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            # 保存归一化统计量
            'residual_mean': self.residual_mean,
            'residual_std': self.residual_std,
            'normalization_samples': self.normalization_samples,
            # 保存早停状态
            'early_stopping_counter': self.early_stopping_counter,
            'best_epoch': self.best_epoch,
            # 保存消融实验配置（用于推理时正确加载模型）
            'model_config': {
                'use_complex_unet': self.model_cfg.use_complex_unet,
                'use_conditioning': self.model_cfg.use_conditioning,
            },
            'diffusion_config': {
                'prediction_type': self.diff_cfg.prediction_type,
            },
        }
        
        if self.lr_scheduler is not None:
            checkpoint['lr_scheduler_state_dict'] = self.lr_scheduler.state_dict()
        
        save_path = os.path.join(self.cfg.output_dir, filename)
        torch.save(checkpoint, save_path)
        # print(f"  保存检查点: {save_path}")
    
    def load_checkpoint(self, filename: str):
        """加载检查点"""
        load_path = os.path.join(self.cfg.output_dir, filename)
        checkpoint = torch.load(load_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint['best_val_loss']
        
        # 加载归一化统计量
        if 'residual_mean' in checkpoint:
            self.residual_mean = checkpoint['residual_mean']
            self.residual_std = checkpoint['residual_std']
            self.normalization_samples = checkpoint.get('normalization_samples', 0)
        
        # 加载早停状态
        if 'early_stopping_counter' in checkpoint:
            self.early_stopping_counter = checkpoint['early_stopping_counter']
            self.best_epoch = checkpoint.get('best_epoch', self.epoch)
        
        if self.lr_scheduler is not None and 'lr_scheduler_state_dict' in checkpoint:
            self.lr_scheduler.load_state_dict(checkpoint['lr_scheduler_state_dict'])
        
        print(f"✓ 加载检查点: {load_path} (epoch={self.epoch}, best_val_loss={self.best_val_loss:.6f})")
        if hasattr(self, 'early_stopping_counter'):
            print(f"  早停计数器: {self.early_stopping_counter}/{self.cfg.early_stopping_patience}")
    
    def _complex_to_real_imag(self, H_complex: torch.Tensor) -> torch.Tensor:
        """
        将复数张量转换为实部虚部拼接的实数张量
        
        Args:
            H_complex: 复数张量 [batch, n_rx, n_tx, n_doppler, n_delay]
            
        Returns:
            H_real_imag: 实部虚部拼接的张量 [batch, 2*n_rx, n_tx, n_doppler, n_delay]
        """
        H_real = H_complex.real.float()
        H_imag = H_complex.imag.float()
        # 在第二个维度（n_rx）拼接实部和虚部
        H_real_imag = torch.cat([H_real, H_imag], dim=1)
        return H_real_imag
    
    def normalize_residual(self, residual: torch.Tensor, update_stats: bool = True) -> torch.Tensor:
        """
        归一化残差（全局归一化，所有样本共享mean/std）
        
        Args:
            residual: 残差张量 [batch, channels, ...]
            update_stats: 是否更新running statistics
            
        Returns:
            normalized_residual: 归一化后的残差
        """
        if not self.cfg.use_normalization:
            return residual
        
        # 【NaN检测与修复1】检查输入residual是否有NaN/Inf
        if torch.isnan(residual).any() or torch.isinf(residual).any():
            # 修复：将NaN/Inf替换为0，而不是整个返回零张量
            print(f"⚠️  警告: normalize输入包含NaN/Inf，修复后继续...")
            residual = torch.where(torch.isnan(residual) | torch.isinf(residual),
                                  torch.zeros_like(residual),
                                  residual)
        
        # 训练阶段：计算当前batch的全局统计量（P5预计算后跳过EMA更新）
        if self.model.training and update_stats and not self._normalization_precomputed:
            with torch.no_grad():
                # 全局统计量（所有维度）
                batch_mean = residual.mean().item()
                batch_std = residual.std().item()
                
                # 【NaN检测2】检查统计量是否异常
                if torch.isnan(torch.tensor(batch_mean)) or torch.isnan(torch.tensor(batch_std)):
                    print(f"⚠️  警告: batch统计量为NaN，跳过更新")
                    batch_mean = 0.0
                    batch_std = 1.0
                
                if self.residual_mean is None:
                    self.residual_mean = batch_mean
                    self.residual_std = max(batch_std, self.cfg.normalization_eps)
                else:
                    # 使用指数移动平均更新
                    momentum = 0.99
                    new_mean = momentum * self.residual_mean + (1 - momentum) * batch_mean
                    new_std = momentum * self.residual_std + (1 - momentum) * batch_std
                    
                    # 【NaN检测3】检查更新后的统计量
                    if not (torch.isnan(torch.tensor(new_mean)) or torch.isnan(torch.tensor(new_std))):
                        self.residual_mean = new_mean
                        self.residual_std = max(new_std, self.cfg.normalization_eps)
                    else:
                        print(f"⚠️  警告: running统计量更新后为NaN，保持原值")
                
                self.normalization_samples += residual.shape[0]
        
        # 使用running statistics进行归一化
        if self.residual_mean is not None and self.residual_std is not None:
            mean = self.residual_mean
            std = self.residual_std
        else:
            # 如果还没有统计量，使用当前batch的
            mean = residual.mean().item()
            std = max(residual.std().item(), self.cfg.normalization_eps)
        
        # 【NaN检测4】最终安全检查
        if torch.isnan(torch.tensor(mean)) or torch.isnan(torch.tensor(std)) or std < 1e-10:
            print(f"⚠️  警告: 归一化参数异常 (mean={mean}, std={std})，跳过归一化")
            return residual
        
        # 归一化（全局，所有样本使用相同的mean/std）
        normalized = (residual - mean) / std
        
        # 【NaN检测5】检查归一化结果
        if torch.isnan(normalized).any() or torch.isinf(normalized).any():
            print(f"⚠️  警告: 归一化后出现NaN/Inf，返回原始residual")
            return residual
        
        return normalized
    
    def denormalize_residual(self, normalized_residual: torch.Tensor, 
                            mean: torch.Tensor = None, std: torch.Tensor = None) -> torch.Tensor:
        """
        反归一化残差
        
        Args:
            normalized_residual: 归一化的残差
            mean: 均值（如果为None，使用全局统计量）
            std: 标准差（如果为None，使用全局统计量）
            
        Returns:
            denormalized_residual: 反归一化的残差
        """
        if not self.cfg.use_normalization:
            return normalized_residual
        
        # 如果没有提供mean和std，使用全局统计量
        if mean is None or std is None:
            if self.residual_mean is None or self.residual_std is None:
                # 如果还没有统计量，直接返回
                return normalized_residual
            mean = self.residual_mean
            std = self.residual_std
        
        # 反归一化
        return normalized_residual * std + mean
    
    def snr_adaptive_normalize(self, residual: torch.Tensor, snr_db: torch.Tensor) -> torch.Tensor:
        """
        Per-SNR残差归一化（方案5：核心改进）
        
        核心思想：不同SNR的残差幅度差异巨大
        - SNR=0dB: 残差标准差 σ ≈ 1.0
        - SNR=10dB: 残差标准差 σ ≈ 0.316 (=10^(-10/20))
        
        通过SNR归一化使所有残差具有单位方差：
        sigma_snr = 10^(-snr_db / 20)
        residual_norm = residual / sigma_snr
        
        Args:
            residual: 残差张量 [batch, channels, ...]
            snr_db: SNR值 [batch] 或标量
            
        Returns:
            normalized_residual: 归一化后的残差（单位方差）
        """
        # 优先检查新开关，其次检查旧开关（向后兼容）
        if not getattr(self.cfg, 'use_residual_normalization', False) and not self.cfg.use_snr_adaptive_norm:
            return residual
        
        # 计算噪声标准差（残差的理论尺度）
        # sigma_snr = 10^(-SNR/20) → 使用torch.exp避免CPU-GPU同步
        # SNR=0dB -> sigma = 1.0
        # SNR=10dB -> sigma = 0.316
        if isinstance(snr_db, torch.Tensor):
            # 使用 exp(x * ln10) 代替 10^x，保持GPU计算
            sigma_snr = torch.exp(-snr_db.float() / 20.0 * 2.302585093)  # ln(10) ≈ 2.3026
            # 调整为可广播的形状 [batch, 1, 1, 1, 1]
            sigma_snr = sigma_snr.view(-1, 1, 1, 1, 1)
        else:
            sigma_snr = 10 ** (-snr_db / 20.0)
        
        # 归一化：除以sigma使所有SNR的残差具有单位方差
        # 0dB: residual / 1.0 = residual（不变）
        # 10dB: residual / 0.316 = 3.16 × residual（放大到与0dB相同尺度）
        sigma_snr = sigma_snr.clamp(min=0.1, max=3.2)  # 防止极端值
        
        return residual / sigma_snr
    
    def snr_adaptive_denormalize(self, normalized_residual: torch.Tensor, snr_db: torch.Tensor) -> torch.Tensor:
        """
        Per-SNR残差反归一化（与归一化对称）
        
        Args:
            normalized_residual: 归一化的残差（单位方差）
            snr_db: SNR值 [batch] 或标量
            
        Returns:
            residual: 反归一化的残差（真实尺度）
        """
        # 优先检查新开关，其次检查旧开关（向后兼容）
        if not getattr(self.cfg, 'use_residual_normalization', False) and not self.cfg.use_snr_adaptive_norm:
            return normalized_residual
        
        if isinstance(snr_db, torch.Tensor):
            sigma_snr = torch.exp(-snr_db.float() / 20.0 * 2.302585093)
            sigma_snr = sigma_snr.view(-1, 1, 1, 1, 1)
        else:
            sigma_snr = 10 ** (-snr_db / 20.0)
        
        sigma_snr = sigma_snr.clamp(min=0.1, max=3.2)
        
        # 反归一化：乘以sigma恢复原始尺度
        return normalized_residual * sigma_snr
    
    def visualize_inference(self, dataloader: DataLoader, samples_per_speed: int = 5):
        """
        可视化推理结果 - 在每个SNR级别取12个速度×5个样本=60个样本
        
        Args:
            dataloader: 数据加载器
            samples_per_speed: 每个速度的样本数（默认5个，每个SNR共12*5=60个样本）
        """
        self.model.eval()
        
        # 使用DDIM调度器进行推理（与真正推理一致）
        inference_scheduler = DDIMScheduler(
            num_train_timesteps=self.diff_cfg.num_train_timesteps,
            beta_start=self.diff_cfg.beta_start,
            beta_end=self.diff_cfg.beta_end,
            beta_schedule=self.diff_cfg.beta_schedule,
            prediction_type=self.diff_cfg.prediction_type,  # 【方案A】支持v_prediction
            clip_sample=False,  # 【关键修复】关闭±1裁剪：训练从不裁剪，推理默认裁剪=训练推理不匹配
        )
        # 使用与真正推理相同的步数（保证一致性）
        inference_scheduler.set_timesteps(self.diff_cfg.num_inference_steps)
        
        # 定义要测试的SNR级别（DeepMIMO数据集）
        target_snrs = [0.0, 3.0, 5.0, 8.0, 10.0]
        # 定义要测试的速度级别（DeepMIMO数据集：12个速度）
        target_speeds = list(range(10, 121, 10))  # [10, 20, ..., 120]
        
        # 从dataloader中收集样本：每个(SNR, 速度)组合收集samples_per_speed个样本
        # 数据结构: snr_speed_samples[snr][speed] = [样本列表]
        snr_speed_samples = {snr: {speed: [] for speed in target_speeds} for snr in target_snrs}
        total_samples_needed = len(target_snrs) * len(target_speeds) * samples_per_speed  # 5*12*5=300
        
        for batch in dataloader:
            channels = batch['channel']
            class_ids = batch['class_id']
            snr_db_values = batch['snr_db']
            speed_kmh_values = batch['speed_kmh']
            # 获取预计算的H_ls（关键！与训练保持一致）
            H_ls_batch = batch.get('H_ls', None)
            
            # 将样本按(SNR, 速度)分组
            for i in range(len(snr_db_values)):
                snr = float(snr_db_values[i])
                speed = int(speed_kmh_values[i])
                if snr in target_snrs and speed in target_speeds:
                    if len(snr_speed_samples[snr][speed]) < samples_per_speed:
                        # 【关键】过滤零功率样本，避免NMSE计算异常
                        channel_power = torch.mean(channels[i]**2).item()
                        if channel_power < 1e-8:
                            continue  # 跳过零功率样本
                        
                        sample_dict = {
                            'channel': channels[i:i+1],
                            'class_id': class_ids[i:i+1],
                            'snr_db': snr,
                            'speed_kmh': float(speed)
                        }
                        # 添加预计算的H_ls（如果有）
                        if H_ls_batch is not None:
                            sample_dict['H_ls'] = H_ls_batch[i:i+1]
                        snr_speed_samples[snr][speed].append(sample_dict)
            
            # 检查是否已经收集够了
            total_collected = sum(len(snr_speed_samples[snr][speed]) 
                                  for snr in target_snrs for speed in target_speeds)
            if total_collected >= total_samples_needed:
                break
        
        # 将snr_speed_samples转换为snr_samples格式（每个SNR合并所有速度的样本）
        snr_samples = {snr: [] for snr in target_snrs}
        for snr in target_snrs:
            for speed in target_speeds:
                snr_samples[snr].extend(snr_speed_samples[snr][speed])
        
        # 打印收集统计
        for snr in target_snrs:
            print(f"  SNR={snr:3.0f}dB: 收集了{len(snr_samples[snr])}个样本 (目标{len(target_speeds)*samples_per_speed}个)")
        
        # 按SNR分别计算NMSE（扩散模型和LS基线）
        nmse_by_snr = {snr: [] for snr in target_snrs}
        nmse_ls_by_snr = {snr: [] for snr in target_snrs}  # LS基线
        first_sample_visualized = False
        
        with torch.no_grad():
            # 遍历每个SNR级别
            for snr in target_snrs:
                for sample_dict in snr_samples[snr]:
                    H_true_real_imag = sample_dict['channel'].to(self.device)  # [1, 8, 4, 64, 128]
                    class_id = sample_dict['class_id'].to(self.device)
                    snr_db = sample_dict['snr_db']
                    speed_kmh = sample_dict['speed_kmh']
                    
                    # 将实部虚部格式转换为复数格式
                    batch_size, _, n_tx, n_doppler, n_delay = H_true_real_imag.shape
                    n_rx = 4
                    H_real = H_true_real_imag[:, :n_rx, :, :, :]
                    H_imag = H_true_real_imag[:, n_rx:, :, :, :]
                    H_true_complex = torch.complex(H_real, H_imag)
                    
                    # 使用预计算的H_ls（与训练保持一致！）
                    if 'H_ls' in sample_dict:
                        H_ls = sample_dict['H_ls'].to(self.device)  # [1, 8, 4, 64, 128]
                        # 转换为复数格式用于计算LS的NMSE
                        H_ls_real = H_ls[:, :n_rx, :, :, :]
                        H_ls_imag = H_ls[:, n_rx:, :, :, :]
                        H_ls_complex = torch.complex(H_ls_real, H_ls_imag)
                    else:
                        # 回退：实时计算LS估计
                        X, X_pilot = self.signal_gen.generate_transmitted_signal(
                            batch_size=1, modulation='QPSK', device=self.device
                        )
                        Y = self.signal_gen.generate_received_signal(
                            H_true_complex, X, snr_db, device=self.device
                        )
                        H_ls_complex = self.pilot_estimator.ls_estimation(Y, X_pilot)
                        H_ls_complex = torch.clamp(H_ls_complex.real, -100, 100) + \
                                       1j * torch.clamp(H_ls_complex.imag, -100, 100)
                        H_ls = self._complex_to_real_imag(H_ls_complex)
                    
                    # 条件扩散推理：从纯噪声residual开始（与inference.py保持一致）
                    residual_t = torch.randn_like(H_ls)
                    
                    for t in inference_scheduler.timesteps:
                        t_tensor = torch.full((1,), t, device=self.device, dtype=torch.long)
                        
                        # 构建模型输入：归一化LS + 当前residual（P5b: H_ls归一化到同尺度）
                        model_input = H_ls / self.residual_std + residual_t
                        
                        with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=self.amp_dtype):
                            # 与训练保持一致：使用显式SNR嵌入
                            if self.model_cfg.use_explicit_snr:
                                speed_tensor = torch.tensor([speed_kmh], device=self.device, dtype=torch.float32)
                                snr_tensor = torch.tensor([snr_db], device=self.device, dtype=torch.float32)
                                noise_pred = self.model(model_input, t_tensor, speed_kmh=speed_tensor, snr_db=snr_tensor)
                            else:
                                noise_pred = self.model(model_input, t_tensor, class_labels=class_id)
                        
                        # 去噪一步：更新residual
                        residual_t = inference_scheduler.step(noise_pred, t, residual_t).prev_sample
                        
                        # 裁剪防止数值溢出和NaN传播
                        residual_t = torch.clamp(residual_t, -100, 100)
                    
                    # 反归一化residual（关键！）
                    if self.cfg.use_normalization and self.residual_mean is not None:
                        residual_t = self.denormalize_residual(residual_t)
                        residual_t = torch.clamp(residual_t, -100, 100)
                    
                    # 【新增】SNR自适应反归一化（关键！与训练保持一致）
                    snr_tensor = torch.tensor([snr_db], device=self.device, dtype=torch.float32)
                    residual_t = self.snr_adaptive_denormalize(residual_t, snr_tensor)
                    residual_t = torch.clamp(residual_t, -100, 100)
                    
                    # 最终估计 = LS + refined residual
                    H_est = H_ls + residual_t
                    
                    # 转换回复数格式计算NMSE
                    H_est_real = H_est[:, :n_rx, :, :, :]
                    H_est_imag = H_est[:, n_rx:, :, :, :]
                    H_est_complex = torch.complex(H_est_real, H_est_imag)
                    
                    # 计算NMSE并记录（跳过NaN/Inf）
                    nmse = self.signal_gen.compute_nmse_db(H_est_complex, H_true_complex).item()
                    nmse_ls = self.signal_gen.compute_nmse_db(H_ls_complex, H_true_complex).item()
                    
                    if np.isnan(nmse) or np.isinf(nmse) or np.isnan(nmse_ls) or np.isinf(nmse_ls):
                        continue
                    
                    nmse_by_snr[snr].append(nmse)
                    nmse_ls_by_snr[snr].append(nmse_ls)
                    
                    # 只可视化第一个样本（SNR=0的第一个）
                    if not first_sample_visualized and snr == 0.0:
                        self._plot_comparison(
                            H_true_complex[0, 0, 0].cpu().numpy(),
                            H_ls_complex[0, 0, 0].cpu().numpy(),
                            H_est_complex[0, 0, 0].cpu().numpy(),
                            nmse,
                            snr_db
                        )
                        first_sample_visualized = True
        
        # 计算每个SNR的平均NMSE（扩散模型和LS基线）
        avg_nmse_by_snr = {}
        avg_nmse_ls_by_snr = {}
        for snr in target_snrs:
            if len(nmse_by_snr[snr]) > 0:
                avg_nmse_by_snr[snr] = np.mean(nmse_by_snr[snr])
                avg_nmse_ls_by_snr[snr] = np.mean(nmse_ls_by_snr[snr])
        
        # 计算总体平均NMSE
        all_nmse = [nmse for nmse_list in nmse_by_snr.values() for nmse in nmse_list]
        all_nmse_ls = [nmse for nmse_list in nmse_ls_by_snr.values() for nmse in nmse_list]
        avg_nmse = np.mean(all_nmse) if len(all_nmse) > 0 else 0.0
        avg_nmse_ls = np.mean(all_nmse_ls) if len(all_nmse_ls) > 0 else 0.0
        
        # ===== BER评估（SIMO MRC + QPSK）=====
        ber_by_snr = {snr: [] for snr in target_snrs}
        ber_ls_by_snr = {snr: [] for snr in target_snrs}
        ber_perfect_by_snr = {snr: [] for snr in target_snrs}
        
        try:
            from evaluate_ber import ModulationScheme
            modulator = ModulationScheme('QPSK')
            
            with torch.no_grad():
                for snr in target_snrs:
                    noise_var = 10 ** (-snr / 10)
                    for sample_dict in snr_samples[snr]:
                        H_true_ri = sample_dict['channel'].to(self.device)  # [1,8,4,64,128]
                        n_rx = 4
                        H_real = H_true_ri[:, :n_rx, :, :, :]
                        H_imag = H_true_ri[:, n_rx:, :, :, :]
                        H_true_c = torch.complex(H_real, H_imag)
                        
                        if 'H_ls' in sample_dict:
                            H_ls_ri = sample_dict['H_ls'].to(self.device)
                            H_ls_c = torch.complex(H_ls_ri[:, :n_rx], H_ls_ri[:, n_rx:])
                        else:
                            continue
                        
                        # 推理得到H_est（与上面NMSE计算一致）
                        speed_kmh_val = sample_dict['speed_kmh']
                        snr_db_val = sample_dict['snr_db']
                        residual_t = torch.randn_like(H_ls_ri)
                        for t in inference_scheduler.timesteps:
                            t_tensor = torch.full((1,), t, device=self.device, dtype=torch.long)
                            model_input = H_ls_ri / self.residual_std + residual_t
                            with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=self.amp_dtype):
                                if self.model_cfg.use_explicit_snr:
                                    sp = torch.tensor([speed_kmh_val], device=self.device, dtype=torch.float32)
                                    sn = torch.tensor([snr_db_val], device=self.device, dtype=torch.float32)
                                    v_pred = self.model(model_input, t_tensor, speed_kmh=sp, snr_db=sn)
                                else:
                                    v_pred = self.model(model_input, t_tensor, class_labels=sample_dict['class_id'].to(self.device))
                            residual_t = inference_scheduler.step(v_pred, t, residual_t).prev_sample
                            residual_t = torch.clamp(residual_t, -100, 100)
                        
                        if self.cfg.use_normalization and self.residual_mean is not None:
                            residual_t = self.denormalize_residual(residual_t)
                            residual_t = torch.clamp(residual_t, -100, 100)
                        snr_t = torch.tensor([snr_db_val], device=self.device, dtype=torch.float32)
                        residual_t = self.snr_adaptive_denormalize(residual_t, snr_t)
                        residual_t = torch.clamp(residual_t, -100, 100)
                        
                        H_est_ri = H_ls_ri + residual_t
                        H_est_c = torch.complex(H_est_ri[:, :n_rx], H_est_ri[:, n_rx:])
                        
                        # DD域→TF域（逐子载波均衡需要TF域信道）
                        H_true_np = H_true_c[0].cpu().numpy()
                        H_ls_np = H_ls_c[0].cpu().numpy()
                        H_est_np = H_est_c[0].cpu().numpy()
                        
                        H_true_tf = np.fft.ifft2(np.fft.ifftshift(H_true_np, axes=(-2,-1)), axes=(-2,-1))
                        H_ls_tf = np.fft.ifft2(np.fft.ifftshift(H_ls_np, axes=(-2,-1)), axes=(-2,-1))
                        H_est_tf = np.fft.ifft2(np.fft.ifftshift(H_est_np, axes=(-2,-1)), axes=(-2,-1))
                        
                        # 归一化TF域功率
                        H_tf_power = np.mean(np.abs(H_true_tf)**2)
                        if H_tf_power > 1e-20:
                            scale = np.sqrt(H_tf_power)
                            H_true_tf /= scale
                            H_ls_tf /= scale
                            H_est_tf /= scale
                        
                        # SIMO MRC BER计算
                        n_rx_ch, n_tx, n_d, n_l = H_true_np.shape
                        n_symbols = n_tx * n_d * n_l
                        tx_bits = np.random.randint(0, 2, n_symbols * modulator.bits_per_symbol)
                        tx_symbols = modulator.modulate(tx_bits).reshape(n_tx, n_d, n_l)
                        
                        x_hat_est = np.zeros_like(tx_symbols)
                        x_hat_ls = np.zeros_like(tx_symbols)
                        x_hat_perf = np.zeros_like(tx_symbols)
                        
                        for tx in range(n_tx):
                            Y_tx = H_true_tf[:, tx, :, :] * tx_symbols[tx][None, :, :]
                            noise = np.sqrt(noise_var / 2) * (
                                np.random.randn(n_rx_ch, n_d, n_l) + 1j * np.random.randn(n_rx_ch, n_d, n_l))
                            Y_noisy = Y_tx + noise
                            
                            for H_ch, x_out in [(H_true_tf, x_hat_perf), (H_ls_tf, x_hat_ls), (H_est_tf, x_hat_est)]:
                                h = H_ch[:, tx, :, :]
                                num = np.sum(np.conj(h) * Y_noisy, axis=0)
                                den = np.sum(np.abs(h)**2, axis=0) + noise_var
                                x_out[tx] = num / den
                        
                        ber_by_snr[snr].append(modulator.compute_ber(tx_symbols, x_hat_est))
                        ber_ls_by_snr[snr].append(modulator.compute_ber(tx_symbols, x_hat_ls))
                        ber_perfect_by_snr[snr].append(modulator.compute_ber(tx_symbols, x_hat_perf))
            
            # 打印BER结果并记录到历史
            print(f"    推理BER (SIMO MRC, QPSK):")
            for snr in target_snrs:
                if ber_by_snr[snr]:
                    avg_ber = np.mean(ber_by_snr[snr])
                    avg_ber_ls = np.mean(ber_ls_by_snr[snr])
                    avg_ber_perf = np.mean(ber_perfect_by_snr[snr])
                    print(f"      SNR {int(snr):2d} dB: 扩散={avg_ber:.4e}, LS={avg_ber_ls:.4e}, Perfect={avg_ber_perf:.4e}")
                    self.writer.add_scalar(f'inference/ber_snr_{int(snr)}db', avg_ber, self.epoch)
                    self.writer.add_scalar(f'inference/ber_ls_snr_{int(snr)}db', avg_ber_ls, self.epoch)
                    self.inference_ber_by_snr_history[snr].append(avg_ber)
                    self.inference_ber_ls_by_snr_history[snr].append(avg_ber_ls)
        except Exception as e:
            print(f"    ⚠ BER计算跳过: {e}")
        
        # 记录到TensorBoard
        self.writer.add_scalar('inference/avg_nmse_db', avg_nmse, self.epoch)
        self.writer.add_scalar('inference/avg_nmse_ls_db', avg_nmse_ls, self.epoch)
        for snr, nmse_val in avg_nmse_by_snr.items():
            self.writer.add_scalar(f'inference/nmse_snr_{int(snr)}db', nmse_val, self.epoch)
        
        # 打印结果（对比扩散模型和LS基线）
        print(f"    推理NMSE - 扩散模型: {avg_nmse:.2f} dB, LS基线: {avg_nmse_ls:.2f} dB (改进: {avg_nmse_ls - avg_nmse:.2f} dB)")
        for snr in target_snrs:
            if snr in avg_nmse_by_snr:
                diff = avg_nmse_ls_by_snr[snr] - avg_nmse_by_snr[snr]
                print(f"      SNR {int(snr):2d} dB: 扩散={avg_nmse_by_snr[snr]:.2f}, LS={avg_nmse_ls_by_snr[snr]:.2f}, 改进={diff:.2f} dB")
        
        self.model.train()
        
        return avg_nmse, avg_nmse_by_snr
    
    def _plot_training_curves(self):
        """
        绘制训练过程曲线：训练损失、验证损失、推理NMSE、推理BER（2×2布局）
        """
        colors = {'0.0': 'purple', '3.0': 'red', '5.0': 'orange', '8.0': 'green', '10.0': 'blue'}
        markers = {'0.0': 'D', '3.0': 'o', '5.0': 's', '8.0': '^', '10.0': 'v'}
        
        def _draw_all(axes_flat):
            # [0] 训练损失
            if len(self.train_loss_history) > 0:
                axes_flat[0].plot(self.epoch_history, self.train_loss_history, 'b-', linewidth=2, label='Training Loss')
                axes_flat[0].set_xlabel('Epoch', fontsize=12)
                axes_flat[0].set_ylabel('Loss', fontsize=12)
                axes_flat[0].set_title('Training Loss', fontsize=14, fontweight='bold')
                axes_flat[0].grid(True, alpha=0.3)
                axes_flat[0].legend(fontsize=10)
            
            # [1] 验证损失
            if len(self.val_loss_history) > 0:
                val_epochs = [self.epoch_history[i] for i in range(0, len(self.epoch_history),
                             self.cfg.eval_every_epochs)][:len(self.val_loss_history)]
                axes_flat[1].plot(val_epochs, self.val_loss_history, 'r-', linewidth=2, marker='o', markersize=4, label='Validation Loss')
                axes_flat[1].set_xlabel('Epoch', fontsize=12)
                axes_flat[1].set_ylabel('Loss', fontsize=12)
                axes_flat[1].set_title('Validation Loss', fontsize=14, fontweight='bold')
                axes_flat[1].grid(True, alpha=0.3)
                if len(self.val_loss_history) > 0:
                    best_idx = np.argmin(self.val_loss_history)
                    axes_flat[1].scatter([val_epochs[best_idx]], [self.val_loss_history[best_idx]], c='gold', s=200,
                                       marker='*', zorder=5, edgecolors='red', linewidths=2,
                                       label=f'Best: {self.val_loss_history[best_idx]:.6f}')
                axes_flat[1].legend(fontsize=10)
            
            # [2] 推理NMSE
            if len(self.inference_nmse_history) > 0:
                nmse_epochs = [self.epoch_history[i] for i in range(0, len(self.epoch_history),
                              self.cfg.eval_every_epochs)][:len(self.inference_nmse_history)]
                for snr in [0.0, 3.0, 5.0, 8.0, 10.0]:
                    hist = self.inference_nmse_by_snr_history.get(snr, [])
                    if len(hist) > 0:
                        axes_flat[2].plot(nmse_epochs[:len(hist)], hist, color=colors[str(snr)],
                                        linewidth=2, marker=markers[str(snr)], markersize=5, label=f'SNR {int(snr)} dB')
                axes_flat[2].plot(nmse_epochs, self.inference_nmse_history, 'k--', linewidth=2, alpha=0.6, label='Average')
                axes_flat[2].set_xlabel('Epoch', fontsize=12)
                axes_flat[2].set_ylabel('NMSE (dB)', fontsize=12)
                axes_flat[2].set_title('Inference NMSE by SNR', fontsize=14, fontweight='bold')
                axes_flat[2].grid(True, alpha=0.3)
                axes_flat[2].legend(fontsize=9, loc='best')
                best_idx = np.argmin(self.inference_nmse_history)
                axes_flat[2].scatter([nmse_epochs[best_idx]], [self.inference_nmse_history[best_idx]],
                                   c='gold', s=200, marker='*', zorder=5, edgecolors='black', linewidths=2)
            
            # [3] 推理BER
            has_ber = any(len(self.inference_ber_by_snr_history.get(snr, [])) > 0 for snr in [0.0, 3.0, 5.0, 8.0, 10.0])
            if has_ber:
                ber_epochs = [self.epoch_history[i] for i in range(0, len(self.epoch_history),
                             self.cfg.eval_every_epochs)]
                for snr in [0.0, 3.0, 5.0, 8.0, 10.0]:
                    hist = self.inference_ber_by_snr_history.get(snr, [])
                    hist_ls = self.inference_ber_ls_by_snr_history.get(snr, [])
                    if len(hist) > 0:
                        ep = ber_epochs[:len(hist)]
                        axes_flat[3].semilogy(ep, hist, color=colors[str(snr)], linewidth=2,
                                            marker=markers[str(snr)], markersize=5, label=f'Diff {int(snr)}dB')
                    if len(hist_ls) > 0:
                        ep = ber_epochs[:len(hist_ls)]
                        axes_flat[3].semilogy(ep, hist_ls, color=colors[str(snr)], linewidth=1,
                                            linestyle='--', alpha=0.5, label=f'LS {int(snr)}dB')
                axes_flat[3].set_xlabel('Epoch', fontsize=12)
                axes_flat[3].set_ylabel('BER', fontsize=12)
                axes_flat[3].set_title('Inference BER (SIMO MRC, QPSK)', fontsize=14, fontweight='bold')
                axes_flat[3].grid(True, alpha=0.3, which='both')
                axes_flat[3].legend(fontsize=7, loc='best', ncol=2)
            else:
                axes_flat[3].text(0.5, 0.5, 'BER data not yet available', ha='center', va='center', fontsize=12)
                axes_flat[3].set_title('Inference BER', fontsize=14, fontweight='bold')
        
        for save_path in [
            os.path.join(self.vis_dir, f'training_curves_epoch_{self.epoch+1:03d}.png'),
            os.path.join(self.vis_dir, 'training_curves_latest.png'),
        ]:
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            _draw_all(axes.flatten())
            plt.suptitle(f'Training Progress (Epoch {self.epoch+1})', fontsize=16, fontweight='bold')
            plt.tight_layout()
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        
        print(f"    ✓ 训练曲线已保存: {os.path.join(self.vis_dir, f'training_curves_epoch_{self.epoch+1:03d}.png')}")
    
    def _plot_comparison(self, H_true: np.ndarray, H_init: np.ndarray, 
                        H_est: np.ndarray, nmse_db: float, snr_db: float):
        """
        绘制真实信道、初始估计和扩散模型估计的对比图
        
        Args:
            H_true: 真实信道 [n_doppler, n_delay]
            H_init: 初始估计 [n_doppler, n_delay]
            H_est: 扩散模型估计 [n_doppler, n_delay]
            nmse_db: NMSE (dB)
            snr_db: SNR (dB)
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # True Channel
        im0 = axes[0, 0].imshow(np.abs(H_true), cmap='viridis', aspect='auto')
        axes[0, 0].set_title(f'True Channel (SNR={snr_db}dB)', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Delay bins')
        axes[0, 0].set_ylabel('Doppler bins')
        plt.colorbar(im0, ax=axes[0, 0])
        
        # LS Initial Estimate
        im1 = axes[0, 1].imshow(np.abs(H_init), cmap='viridis', aspect='auto')
        axes[0, 1].set_title('LS Estimation', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Delay bins')
        axes[0, 1].set_ylabel('Doppler bins')
        plt.colorbar(im1, ax=axes[0, 1])
        
        # Diffusion Model Estimate
        im2 = axes[1, 0].imshow(np.abs(H_est), cmap='viridis', aspect='auto')
        axes[1, 0].set_title(f'Diffusion Estimation (NMSE={nmse_db:.2f}dB)', 
                           fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Delay bins')
        axes[1, 0].set_ylabel('Doppler bins')
        plt.colorbar(im2, ax=axes[1, 0])
        
        # Estimation Error
        error = np.abs(H_true - H_est)
        im3 = axes[1, 1].imshow(error, cmap='hot', aspect='auto')
        axes[1, 1].set_title('Estimation Error', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Delay bins')
        axes[1, 1].set_ylabel('Doppler bins')
        plt.colorbar(im3, ax=axes[1, 1])
        
        plt.suptitle(f'Epoch {self.epoch+1} - Channel Estimation Comparison', 
                    fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        # 保存图片
        save_path = os.path.join(self.vis_dir, f'inference_epoch_{self.epoch+1:03d}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"    ✓ 可视化已保存: {save_path}")


def main():
    """主函数"""
    import argparse
    parser = argparse.ArgumentParser(description='OTFS扩散模型训练')
    parser.add_argument('--gpu', type=int, default=0, help='GPU ID (默认: 0，配合CUDA_VISIBLE_DEVICES使用)')
    
    # ========== 消融实验参数 ==========
    parser.add_argument('--use_complex_unet', type=str, default='true',
                       choices=['true', 'false'],
                       help='是否使用复数UNet (true=复数, false=实数)')
    parser.add_argument('--use_conditioning', type=str, default='true',
                       choices=['true', 'false'],
                       help='是否使用速度-SNR条件嵌入 (true=有条件, false=无条件)')
    parser.add_argument('--prediction_type', type=str, default='v_prediction',
                       choices=['v_prediction', 'epsilon'],
                       help='预测类型 (v_prediction或epsilon)')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='输出目录（覆盖默认配置）')
    parser.add_argument('--exp_name', type=str, default=None,
                       help='实验名称（用于区分不同消融实验）')
    parser.add_argument('--use_oversampling', type=str, default='false',
                       choices=['true', 'false'],
                       help='是否使用0dB过采样 (true=启用, false=均匀采样)')
    parser.add_argument('--resume', type=str, default=None,
                       help='从checkpoint恢复训练，指定checkpoint文件名(如checkpoint_epoch_40.pth)')
    parser.add_argument('--data_dir', type=str, default=None,
                       help='数据目录（覆盖配置中的data_dir）')
    parser.add_argument('--epochs', type=int, default=None,
                       help='训练轮数（覆盖配置中的num_epochs）')
    
    args = parser.parse_args()
    
    # 转换字符串为布尔值
    use_complex_unet = args.use_complex_unet.lower() == 'true'
    use_conditioning = args.use_conditioning.lower() == 'true'
    use_oversampling = args.use_oversampling.lower() == 'true'
    
    print("\n" + "="*80)
    print("OTFS扩散模型训练")
    print("="*80)
    
    # 加载配置
    configs = get_configs()
    
    # 设置GPU
    configs['gpu_id'] = args.gpu
    
    # ========== 应用消融实验配置 ==========
    configs['model'].use_complex_unet = use_complex_unet
    configs['model'].use_conditioning = use_conditioning
    configs['diffusion'].prediction_type = args.prediction_type
    configs['training'].use_snr_oversampling = use_oversampling
    
    # 设置数据目录
    if args.data_dir:
        configs['training'].data_dir = args.data_dir
    
    # 设置训练轮数
    if args.epochs:
        configs['training'].num_epochs = args.epochs
    
    # 设置输出目录
    if args.output_dir:
        configs['training'].output_dir = args.output_dir
    elif args.exp_name:
        configs['training'].output_dir = f'../data/models/{args.exp_name}'
    
    # 打印配置
    print("\n配置:")
    print(f"  数据目录: {configs['training'].data_dir}")
    print(f"  输出目录: {configs['training'].output_dir}")
    print(f"  批量大小: {configs['training'].batch_size}")
    print(f"  训练轮数: {configs['training'].num_epochs}")
    print(f"  学习率: {configs['training'].learning_rate}")
    print(f"  扩散步数: {configs['diffusion'].num_train_timesteps}")
    print("\n消融实验配置:")
    print(f"  use_complex_unet: {use_complex_unet}")
    print(f"  use_conditioning: {use_conditioning}")
    print(f"  prediction_type: {args.prediction_type}")
    print(f"  use_oversampling: {use_oversampling}")
    
    # 创建训练器
    trainer = Trainer(configs)
    
    # 恢复训练
    if args.resume:
        trainer.load_checkpoint(args.resume)
        print(f"\n从 {args.resume} 恢复训练，将从 epoch {trainer.epoch + 1} 继续")
    
    # 开始训练
    trainer.train()


if __name__ == "__main__":
    main()
