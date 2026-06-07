#!/usr/bin/env python3
"""
基线模型训练脚本：相同UNet架构，直接回归，无扩散过程

论证目标：
  如果该基线性能不如扩散模型 → 证明性能提升源自"生成式概率先验"，
  而非单纯的网络容量/算力堆叠。

训练逻辑：
  1. 输入: H_ls (归一化的LS估计)
  2. 模型: 与扩散模型完全相同的UNet (固定 timestep=0)
  3. 输出: 预测的归一化残差 (H_clean - H_ls) / std
  4. 损失: MSE(predicted_residual, true_residual)
  5. 推理: 单次前向传播 → H_est = H_ls + denorm(predicted_residual)
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from model import OTFSDiffusionModel
from config import get_configs

# 复用扩散模型的数据集类
from train import OTFSChannelDataset


class BaselineTrainer:
    """基线模型训练器：相同UNet，直接回归，无扩散"""
    
    def __init__(self, configs, output_dir: str = '../data/models/baseline_no_diffusion'):
        self.cfg = configs['training']
        self.model_cfg = configs['model']
        self.otfs_cfg = configs['otfs']
        
        # 输出目录
        self.output_dir = output_dir
        self.log_dir = os.path.join(output_dir, 'logs')
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        
        # 设备
        if self.cfg.device == 'cuda' and torch.cuda.is_available():
            torch.cuda.set_device(self.cfg.gpu_id)
            self.device = torch.device(f'cuda:{self.cfg.gpu_id}')
            print(f"使用设备: {self.device} ({torch.cuda.get_device_name(self.cfg.gpu_id)})")
        else:
            self.device = torch.device('cpu')
            print("使用设备: CPU")
        
        # 创建模型：与扩散模型完全相同的UNet架构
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
            use_complex_unet=self.model_cfg.use_complex_unet,
            use_conditioning=self.model_cfg.use_conditioning
        ).to(self.device)
        
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"模型参数量: {total_params:,} ({total_params * 4 / 1024 / 1024:.2f} MB)")
        print(f"架构: ComplexUNet={self.model_cfg.use_complex_unet}, "
              f"Conditioning={self.model_cfg.use_conditioning}")
        print(f"训练模式: 直接回归 (固定 timestep=0, 无扩散过程)")
        
        # 优化器
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.cfg.learning_rate,
            weight_decay=self.cfg.weight_decay
        )
        
        # 学习率调度器
        self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=self.cfg.num_epochs
        )
        
        # 混合精度
        self.use_amp = self.cfg.mixed_precision in ['fp16', 'bf16']
        if self.use_amp:
            self.scaler = torch.amp.GradScaler('cuda',
                enabled=(self.cfg.mixed_precision == 'fp16'))
            self.amp_dtype = torch.float16 if self.cfg.mixed_precision == 'fp16' else torch.bfloat16
            print(f"✓ 混合精度: {self.cfg.mixed_precision.upper()}")
        else:
            self.scaler = None
            self.amp_dtype = torch.float32
        
        # 归一化统计量
        self.residual_mean = None
        self.residual_std = None
        
        # TensorBoard
        self.writer = SummaryWriter(self.log_dir)
        
        # 训练状态
        self.epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.best_epoch = 0
        self.early_stopping_counter = 0
        
        # 训练历史
        self.train_loss_history = []
        self.val_loss_history = []
        self.inference_nmse_history = []
        self.inference_nmse_by_snr_history = {0: [], 3: [], 5: [], 8: [], 10: []}
    
    def _precompute_normalization_stats(self, dataset):
        """预计算残差归一化统计量（与扩散模型完全一致）"""
        if not self.cfg.use_normalization:
            return
        if not hasattr(dataset, 'H_noisy') or dataset.H_noisy is None:
            print("⚠ 无预计算H_noisy，跳过归一化预计算")
            return
        
        print("\n预计算残差归一化统计量...")
        
        valid_mask = dataset.power_factors > 1e-8
        valid_indices = np.where(valid_mask)[0]
        sample_size = min(10000, len(valid_indices))
        rng = np.random.RandomState(42)
        sample_indices = rng.choice(valid_indices, sample_size, replace=False)
        
        # Welford在线算法
        count = 0
        mean_acc = 0.0
        m2_acc = 0.0
        
        for i, idx in enumerate(sample_indices):
            h_clean = dataset.channels[idx]
            h_noisy = dataset.H_noisy[idx]
            residual = h_clean - h_noisy
            
            vals = np.concatenate([residual.real.ravel(), residual.imag.ravel()]).astype(np.float64)
            batch_mean = vals.mean()
            batch_var = vals.var()
            batch_count = len(vals)
            
            delta = batch_mean - mean_acc
            total_count = count + batch_count
            mean_acc = mean_acc + delta * batch_count / max(total_count, 1)
            m2_acc = m2_acc + batch_var * batch_count + delta ** 2 * count * batch_count / max(total_count, 1)
            count = total_count
        
        self.residual_mean = float(mean_acc)
        self.residual_std = float(np.sqrt(m2_acc / max(count, 1)))
        self.residual_std = max(self.residual_std, 1e-6)
        
        print(f"  残差统计量: mean={self.residual_mean:.8f}, std={self.residual_std:.8f}")
        print(f"  归一化因子: 1/{self.residual_std:.6f} = {1.0/self.residual_std:.1f}x")
    
    def train(self):
        """主训练循环"""
        print("\n加载数据...")
        train_dataset = OTFSChannelDataset(self.cfg.data_dir, split='train')
        val_dataset = OTFSChannelDataset(self.cfg.data_dir, split='val')
        
        self._precompute_normalization_stats(train_dataset)
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.cfg.batch_size,
            shuffle=True,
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
        
        print(f"\n{'='*60}")
        print(f"基线模型训练 (直接回归, 无扩散)")
        print(f"  训练集: {len(train_dataset)} 样本")
        print(f"  验证集: {len(val_dataset)} 样本")
        print(f"  Epochs: {self.cfg.num_epochs}")
        print(f"  Batch size: {self.cfg.batch_size}")
        print(f"  Learning rate: {self.cfg.learning_rate}")
        print(f"{'='*60}")
        
        start_epoch = getattr(self, 'resume_epoch', 0)
        if start_epoch > 0:
            print(f"\n断点续训：从 epoch {start_epoch + 1} 开始 (共 {self.cfg.num_epochs} epochs)")
            self.early_stopping_counter = 0  # 重置早停计数器
        
        for epoch in range(start_epoch, self.cfg.num_epochs):
            self.epoch = epoch
            
            # 训练
            train_loss = self.train_epoch(train_loader)
            self.train_loss_history.append(train_loss)
            
            # 验证
            val_loss = self.validate(val_loader)
            self.val_loss_history.append(val_loss)
            
            # 早停检查
            improvement = self.best_val_loss - val_loss
            if improvement > 1e-5:
                self.best_val_loss = val_loss
                self.best_epoch = epoch + 1
                self.early_stopping_counter = 0
                self.save_checkpoint('best_model.pth')
                print(f"  ✓ 新最佳! val_loss={val_loss:.6f} (改进={improvement:.6f})")
            else:
                self.early_stopping_counter += 1
                print(f"  ⚠ val_loss={val_loss:.6f} (未改进 {self.early_stopping_counter}/{self.cfg.early_stopping_patience})")
            
            # 学习率更新
            self.lr_scheduler.step()
            
            # 每5轮：NMSE推理评估 + 绘制训练曲线 + 保存检查点
            if (epoch + 1) % 5 == 0 or (epoch + 1) == self.cfg.num_epochs:
                print("  生成推理评估结果...")
                avg_nmse, avg_nmse_by_snr = self.visualize_inference(val_loader)
                self.inference_nmse_history.append(avg_nmse)
                for snr, nmse_val in avg_nmse_by_snr.items():
                    if snr in self.inference_nmse_by_snr_history:
                        self.inference_nmse_by_snr_history[snr].append(nmse_val)
                self._plot_training_curves()
                self.save_checkpoint(f'checkpoint_epoch_{epoch+1}.pth')
            
            # 早停
            if self.early_stopping_counter >= self.cfg.early_stopping_patience:
                print(f"\n⚠ 早停! 连续{self.cfg.early_stopping_patience}轮未改进")
                break
        
        print(f"\n{'='*60}")
        print(f"训练完成! 最佳模型: epoch={self.best_epoch}, val_loss={self.best_val_loss:.6f}")
        print(f"{'='*60}")
        
        self._plot_training_curves()
        self.writer.close()
    
    def train_epoch(self, dataloader):
        """训练一个epoch：直接回归"""
        self.model.train()
        total_loss = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {self.epoch+1}")
        for batch in pbar:
            channels = batch['channel'].to(self.device)  # [B, 8, 4, 64, 128]
            speed_kmh = batch['speed_kmh'].to(self.device)
            snr_db = batch['snr_db'].to(self.device)
            
            batch_size = channels.shape[0]
            
            # 获取LS估计
            if 'H_ls' in batch:
                H_ls = batch['H_ls'].to(self.device)
            else:
                # 如果没有预计算LS，跳过
                continue
            
            # 计算归一化残差（真值）
            residual = channels - H_ls
            if self.residual_mean is not None and self.residual_std is not None:
                target = (residual - self.residual_mean) / self.residual_std
            else:
                target = residual
            
            # 模型输入：归一化的H_ls（与扩散模型推理时一致）
            model_input = H_ls / self.residual_std if self.residual_std else H_ls
            
            # 固定 timestep=0（使时间嵌入成为学习到的偏置）
            timesteps = torch.zeros(batch_size, device=self.device, dtype=torch.long)
            
            # 前向传播
            self.optimizer.zero_grad()
            
            with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=self.amp_dtype):
                pred = self.model(model_input, timesteps, 
                                  speed_kmh=speed_kmh, snr_db=snr_db)
                pred = torch.clamp(pred, -100, 100)
                loss = torch.mean((pred - target) ** 2)
            
            # 反向传播
            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.gradient_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.gradient_clip)
                self.optimizer.step()
            
            total_loss += loss.item()
            self.global_step += 1
            pbar.set_postfix({'loss': f'{loss.item():.6f}'})
            
            if self.global_step % 100 == 0:
                self.writer.add_scalar('train/loss', loss.item(), self.global_step)
                self.writer.add_scalar('train/lr', 
                    self.optimizer.param_groups[0]['lr'], self.global_step)
        
        avg_loss = total_loss / len(dataloader)
        print(f"  训练损失: {avg_loss:.6f}")
        return avg_loss
    
    def validate(self, dataloader):
        """验证"""
        self.model.eval()
        total_loss = 0
        valid_batches = 0
        
        # 同时计算NMSE来监控实际信道估计质量
        nmse_sum = 0
        nmse_count = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="验证"):
                channels = batch['channel'].to(self.device)
                speed_kmh = batch['speed_kmh'].to(self.device)
                snr_db = batch['snr_db'].to(self.device)
                batch_size = channels.shape[0]
                
                if 'H_ls' not in batch:
                    continue
                
                H_ls = batch['H_ls'].to(self.device)
                
                # 归一化残差（真值）
                residual = channels - H_ls
                if self.residual_mean is not None and self.residual_std is not None:
                    target = (residual - self.residual_mean) / self.residual_std
                else:
                    target = residual
                
                # 模型输入
                model_input = H_ls / self.residual_std if self.residual_std else H_ls
                timesteps = torch.zeros(batch_size, device=self.device, dtype=torch.long)
                
                with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=self.amp_dtype):
                    pred = self.model(model_input, timesteps,
                                      speed_kmh=speed_kmh, snr_db=snr_db)
                    pred = torch.clamp(pred, -100, 100)
                    loss = torch.mean((pred - target) ** 2)
                
                if not (torch.isnan(loss) or torch.isinf(loss)):
                    total_loss += loss.item()
                    valid_batches += 1
                
                # 计算实际NMSE
                if self.residual_mean is not None and self.residual_std is not None:
                    pred_residual = pred * self.residual_std + self.residual_mean
                else:
                    pred_residual = pred
                H_est = H_ls + pred_residual
                
                err = torch.mean((H_est - channels) ** 2, dim=(1,2,3,4))
                pwr = torch.mean(channels ** 2, dim=(1,2,3,4))
                valid = pwr > 1e-10
                if valid.any():
                    nmse_batch = (err[valid] / pwr[valid]).mean().item()
                    nmse_sum += nmse_batch * valid.sum().item()
                    nmse_count += valid.sum().item()
        
        avg_loss = total_loss / max(valid_batches, 1)
        if nmse_count > 0:
            avg_nmse = nmse_sum / nmse_count
            avg_nmse_db = 10 * np.log10(max(avg_nmse, 1e-30))
            print(f"  验证损失: {avg_loss:.6f}, NMSE: {avg_nmse_db:.2f} dB")
            self.writer.add_scalar('val/nmse_db', avg_nmse_db, self.epoch)
        else:
            print(f"  验证损失: {avg_loss:.6f}")
        
        self.writer.add_scalar('val/loss', avg_loss, self.epoch)
        return avg_loss
    
    def visualize_inference(self, dataloader, samples_per_speed: int = 5):
        """
        推理评估：在验证集上按SNR计算NMSE（与扩散模型训练中的visualize_inference对齐）
        
        每个SNR取12速度×5样本=60个样本，单次前向传播计算NMSE
        """
        self.model.eval()
        
        target_snrs = [0.0, 3.0, 5.0, 8.0, 10.0]
        target_speeds = list(range(10, 121, 10))  # [10, 20, ..., 120]
        
        # 收集样本：每个(SNR, speed)组合收集samples_per_speed个
        snr_speed_samples = {snr: {sp: [] for sp in target_speeds} for snr in target_snrs}
        total_needed = len(target_snrs) * len(target_speeds) * samples_per_speed
        
        for batch in dataloader:
            channels = batch['channel']
            snr_vals = batch['snr_db']
            speed_vals = batch['speed_kmh']
            H_ls_batch = batch.get('H_ls', None)
            
            for i in range(len(snr_vals)):
                snr = float(snr_vals[i])
                speed = int(speed_vals[i])
                if snr in target_snrs and speed in target_speeds:
                    if len(snr_speed_samples[snr][speed]) < samples_per_speed:
                        ch_pwr = torch.mean(channels[i]**2).item()
                        if ch_pwr < 1e-8:
                            continue
                        sample = {
                            'channel': channels[i:i+1],
                            'snr_db': snr,
                            'speed_kmh': float(speed),
                        }
                        if H_ls_batch is not None:
                            sample['H_ls'] = H_ls_batch[i:i+1]
                        snr_speed_samples[snr][speed].append(sample)
            
            collected = sum(len(snr_speed_samples[s][sp]) 
                          for s in target_snrs for sp in target_speeds)
            if collected >= total_needed:
                break
        
        # 合并为per-SNR样本
        snr_samples = {snr: [] for snr in target_snrs}
        for snr in target_snrs:
            for sp in target_speeds:
                snr_samples[snr].extend(snr_speed_samples[snr][sp])
        
        for snr in target_snrs:
            print(f"    SNR={snr:3.0f}dB: {len(snr_samples[snr])}个样本")
        
        # 按SNR计算NMSE
        nmse_by_snr = {snr: [] for snr in target_snrs}
        nmse_ls_by_snr = {snr: [] for snr in target_snrs}
        
        with torch.no_grad():
            for snr in target_snrs:
                for sample in snr_samples[snr]:
                    H_true = sample['channel'].to(self.device)  # [1, 8, 4, 64, 128]
                    if 'H_ls' not in sample:
                        continue
                    H_ls = sample['H_ls'].to(self.device)
                    speed = sample['speed_kmh']
                    snr_db = sample['snr_db']
                    
                    # LS NMSE
                    n_rx = 4
                    H_true_r = H_true[:, :n_rx]; H_true_i = H_true[:, n_rx:]
                    H_true_c = torch.complex(H_true_r, H_true_i)
                    H_ls_r = H_ls[:, :n_rx]; H_ls_i = H_ls[:, n_rx:]
                    H_ls_c = torch.complex(H_ls_r, H_ls_i)
                    
                    h_pwr = torch.mean(torch.abs(H_true_c)**2).item()
                    nmse_ls = torch.mean(torch.abs(H_ls_c - H_true_c)**2).item() / max(h_pwr, 1e-30)
                    nmse_ls_db = 10 * np.log10(max(nmse_ls, 1e-30))
                    if np.isnan(nmse_ls_db) or np.isinf(nmse_ls_db):
                        continue
                    
                    # 基线模型推理（单次前向传播）
                    model_input = H_ls / self.residual_std if self.residual_std else H_ls
                    timesteps = torch.zeros(1, device=self.device, dtype=torch.long)
                    speed_t = torch.tensor([speed], device=self.device, dtype=torch.float32)
                    snr_t = torch.tensor([snr_db], device=self.device, dtype=torch.float32)
                    
                    with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=self.amp_dtype):
                        pred = self.model(model_input, timesteps, 
                                         speed_kmh=speed_t, snr_db=snr_t)
                        pred = torch.clamp(pred, -100, 100)
                    
                    if self.residual_mean is not None and self.residual_std is not None:
                        pred_res = pred * self.residual_std + self.residual_mean
                    else:
                        pred_res = pred
                    
                    H_est = H_ls + pred_res
                    H_est_r = H_est[:, :n_rx]; H_est_i = H_est[:, n_rx:]
                    H_est_c = torch.complex(H_est_r, H_est_i)
                    
                    nmse = torch.mean(torch.abs(H_est_c - H_true_c)**2).item() / h_pwr
                    nmse_db = 10 * np.log10(max(nmse, 1e-30))
                    
                    if np.isnan(nmse_db) or np.isinf(nmse_db):
                        continue
                    nmse_ls_by_snr[snr].append(nmse_ls_db)
                    nmse_by_snr[snr].append(nmse_db)
        
        # 汇总
        avg_nmse_by_snr = {}
        print(f"\n    {'SNR(dB)':>8s} {'LS(dB)':>10s} {'Baseline(dB)':>14s} {'改进(dB)':>10s}")
        print(f"    {'-'*50}")
        for snr in target_snrs:
            if nmse_by_snr[snr]:
                avg_bl = np.mean(nmse_by_snr[snr])
                avg_ls = np.mean(nmse_ls_by_snr[snr])
                improvement = avg_ls - avg_bl
                avg_nmse_by_snr[snr] = avg_bl
                print(f"    {snr:>6.0f}dB {avg_ls:>10.2f} {avg_bl:>14.2f} {improvement:>10.2f}")
                self.writer.add_scalar(f'inference/nmse_baseline_snr{int(snr)}', avg_bl, self.epoch)
                self.writer.add_scalar(f'inference/nmse_ls_snr{int(snr)}', avg_ls, self.epoch)
        
        all_nmse = [n for lst in nmse_by_snr.values() for n in lst]
        avg_nmse = np.mean(all_nmse) if all_nmse else 0.0
        print(f"    {'总体':>8s} {'':>10s} {avg_nmse:>14.2f} dB")
        self.writer.add_scalar('inference/avg_nmse', avg_nmse, self.epoch)
        
        self.model.train()
        return avg_nmse, avg_nmse_by_snr

    def save_checkpoint(self, filename):
        """保存检查点"""
        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'residual_mean': self.residual_mean,
            'residual_std': self.residual_std,
            'best_epoch': self.best_epoch,
            'model_config': {
                'use_complex_unet': self.model_cfg.use_complex_unet,
                'use_conditioning': self.model_cfg.use_conditioning,
            },
            'is_baseline': True,  # 标记为基线模型
        }
        if self.lr_scheduler is not None:
            checkpoint['lr_scheduler_state_dict'] = self.lr_scheduler.state_dict()
        
        save_path = os.path.join(self.output_dir, filename)
        torch.save(checkpoint, save_path)
    
    def load_checkpoint(self, checkpoint_path):
        """加载检查点用于断点续训"""
        if not os.path.isabs(checkpoint_path):
            checkpoint_path = os.path.join(self.output_dir, checkpoint_path)
        
        if not os.path.exists(checkpoint_path):
            print(f"⚠ 检查点不存在: {checkpoint_path}")
            return
        
        print(f"\n加载检查点: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if 'lr_scheduler_state_dict' in checkpoint and self.lr_scheduler is not None:
            self.lr_scheduler.load_state_dict(checkpoint['lr_scheduler_state_dict'])
        
        self.epoch = checkpoint.get('epoch', 0)
        self.global_step = checkpoint.get('global_step', 0)
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        self.best_epoch = checkpoint.get('best_epoch', 0)
        self.residual_mean = checkpoint.get('residual_mean', None)
        self.residual_std = checkpoint.get('residual_std', None)
        
        # 恢复起始epoch (checkpoint中的epoch是0-indexed，+1得到下一轮)
        self.resume_epoch = self.epoch + 1
        
        print(f"  ✓ 已恢复到 epoch {self.resume_epoch} (best_val_loss={self.best_val_loss:.6f}, best_epoch={self.best_epoch})")
        print(f"  ✓ global_step={self.global_step}, lr={self.optimizer.param_groups[0]['lr']:.6f}")

    def _plot_training_curves(self):
        """绘制训练曲线（含NMSE per-SNR）"""
        if len(self.train_loss_history) < 2:
            return
        
        has_nmse = len(self.inference_nmse_history) > 0
        ncols = 2 if has_nmse else 1
        fig, axes = plt.subplots(1, ncols, figsize=(6*ncols, 5))
        if ncols == 1:
            axes = [axes]
        
        # 子图1: Loss曲线
        ax = axes[0]
        epochs = range(1, len(self.train_loss_history) + 1)
        ax.plot(epochs, self.train_loss_history, 'b-', label='Train Loss', alpha=0.7)
        if self.val_loss_history:
            ax.plot(epochs[:len(self.val_loss_history)], self.val_loss_history, 
                    'r-', label='Val Loss', alpha=0.7)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Baseline Training Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')
        
        # 子图2: 每5轮NMSE per-SNR
        if has_nmse:
            ax2 = axes[1]
            nmse_epochs = [5*(i+1) for i in range(len(self.inference_nmse_history))]
            ax2.plot(nmse_epochs, self.inference_nmse_history, 'k-o', 
                     label='Avg NMSE', linewidth=2, markersize=6)
            colors = {'0': 'red', '3': 'orange', '5': 'green', '8': 'blue', '10': 'purple'}
            for snr_key, nmse_list in self.inference_nmse_by_snr_history.items():
                if nmse_list:
                    snr_epochs = nmse_epochs[:len(nmse_list)]
                    c = colors.get(str(int(snr_key)), 'gray')
                    ax2.plot(snr_epochs, nmse_list, '--', color=c, alpha=0.7,
                             label=f'SNR={int(snr_key)}dB', markersize=4)
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('NMSE (dB)')
            ax2.set_title('Baseline Inference NMSE')
            ax2.legend(fontsize=8, ncol=2)
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'training_curves.png'), dpi=150)
        plt.close()


def main():
    parser = argparse.ArgumentParser(description='基线模型训练（相同UNet，无扩散）')
    parser.add_argument('--data_dir', type=str, default='../data/multiclass')
    parser.add_argument('--output_dir', type=str, default='../data/models/baseline_no_diffusion')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--resume', type=str, default=None,
                       help='断点续训：checkpoint路径 (如 best_model.pth 或 checkpoint_epoch_40.pth)')
    parser.add_argument('--use_conditioning', type=str, default='true',
                       choices=['true', 'false'],
                       help='是否使用速度-SNR条件嵌入 (true=有条件, false=无条件)')
    parser.add_argument('--use_complex_unet', type=str, default='true',
                       choices=['true', 'false'],
                       help='是否使用复数UNet (true=复数, false=实数)')
    args = parser.parse_args()
    
    use_conditioning = args.use_conditioning.lower() == 'true'
    use_complex_unet = args.use_complex_unet.lower() == 'true'
    
    configs = get_configs()
    configs['training'].data_dir = args.data_dir
    configs['training'].gpu_id = args.gpu
    configs['training'].num_epochs = args.epochs
    configs['training'].batch_size = args.batch_size
    configs['training'].learning_rate = args.lr
    configs['model'].use_conditioning = use_conditioning
    configs['model'].use_complex_unet = use_complex_unet
    
    print(f"\n消融配置: use_complex_unet={use_complex_unet}, use_conditioning={use_conditioning}")
    
    trainer = BaselineTrainer(configs, output_dir=args.output_dir)
    if args.resume:
        trainer.load_checkpoint(args.resume)
    trainer.train()


if __name__ == '__main__':
    main()
