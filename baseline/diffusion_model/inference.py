#!/usr/bin/env python3
"""
OTFS扩散模型推理脚本

推理逻辑：
1. 生成含噪观测 Y = H*X + noise
2. 导频初始化得到粗糙估计 H_init
3. 扩散模型逐步优化得到高精度估计
"""

import os
import torch
import numpy as np
from tqdm import tqdm
from typing import Dict, Optional, Tuple
import matplotlib.pyplot as plt
import json

from model import OTFSDiffusionModel
from otfs_pilot import OTFSPilotGenerator, PilotEstimator
from otfs_signal import OTFSSignalGenerator
from config import get_configs
from diffusers import DDIMScheduler


class OTFSChannelEstimator:
    """基于扩散模型的OTFS信道估计器"""
    
    def __init__(self, configs: Dict, model_path: str):
        """
        Args:
            configs: 配置字典
            model_path: 模型检查点路径
        """
        self.cfg = configs['inference']
        self.model_cfg = configs['model']
        self.otfs_cfg = configs['otfs']
        self.diff_cfg = configs['diffusion']
        self.train_cfg = configs['training']  # 获取训练配置以使用相同的GPU
        
        # 设备配置（使用与训练相同的GPU）
        if self.train_cfg.device == 'cuda' and torch.cuda.is_available():
            torch.cuda.set_device(self.train_cfg.gpu_id)
            self.device = torch.device(f'cuda:{self.train_cfg.gpu_id}')
            print(f"使用设备: {self.device} ({torch.cuda.get_device_name(self.train_cfg.gpu_id)})")
        else:
            self.device = torch.device('cpu')
            print(f"使用设备: CPU")
        
        # 加载模型
        print(f"加载模型: {model_path}")
        
        # 先加载checkpoint获取消融实验配置
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # 从checkpoint读取消融实验配置（兼容旧模型）
        # 优先使用configs中的值（可能已被命令行参数覆盖），否则从checkpoint读取
        model_config = checkpoint.get('model_config', {})
        use_complex_unet = getattr(self.model_cfg, 'use_complex_unet', None)
        if use_complex_unet is None:
            use_complex_unet = model_config.get('use_complex_unet', True)
        
        use_conditioning = getattr(self.model_cfg, 'use_conditioning', None)
        if use_conditioning is None:
            use_conditioning = model_config.get('use_conditioning', True)
        
        # 从checkpoint读取diffusion配置
        diff_config = checkpoint.get('diffusion_config', {})
        prediction_type = diff_config.get('prediction_type', self.diff_cfg.prediction_type)
        
        print(f"  消融实验配置: use_complex_unet={use_complex_unet}, use_conditioning={use_conditioning}")
        print(f"  预测类型: {prediction_type}")
        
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
            # 消融实验开关
            use_complex_unet=use_complex_unet,
            use_conditioning=use_conditioning
        ).to(self.device)
        
        # 更新diffusion配置的prediction_type
        self.diff_cfg.prediction_type = prediction_type
        
        # 处理torch.compile()保存的模型（权重key带有_orig_mod.前缀）
        state_dict = checkpoint['model_state_dict']
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('_orig_mod.'):
                new_state_dict[k[len('_orig_mod.'):]] = v
            else:
                new_state_dict[k] = v
        
        self.model.load_state_dict(new_state_dict)
        self.model.eval()
        
        # 加载归一化统计量（如果有）
        self.residual_mean = checkpoint.get('residual_mean', None)
        self.residual_std = checkpoint.get('residual_std', None)
        if self.residual_mean is not None and self.residual_std is not None:
            print(f"✓ 模型加载成功（包含归一化统计量: mean={self.residual_mean:.6f}, std={self.residual_std:.6f}）")
        else:
            # 旧版checkpoint无归一化统计量，使用默认值（model_input=H_ls/1.0+residual不变尺度）
            self.residual_mean = 0.0
            self.residual_std = 1.0
            print("✓ 模型加载成功（无归一化统计量，使用默认 mean=0, std=1）")
        
        # 噪声调度器（用于推理）
        # 【方案A】支持v_prediction：需要告诉scheduler预测类型
        self.scheduler = DDIMScheduler(
            num_train_timesteps=self.diff_cfg.num_train_timesteps,
            beta_start=self.diff_cfg.beta_start,
            beta_end=self.diff_cfg.beta_end,
            beta_schedule=self.diff_cfg.beta_schedule,
            prediction_type=self.diff_cfg.prediction_type,  # 'epsilon' 或 'v_prediction'
            clip_sample=False,  # 【关键修复】关闭±1裁剪：训练从不裁剪，推理默认裁剪=训练推理不匹配
        )
        self.scheduler.set_timesteps(self.cfg.num_inference_steps)
        print(f"预测类型: {self.diff_cfg.prediction_type}")
        
        # 导频生成器（标准OTFS Embedded Pilot）
        self.pilot_gen = OTFSPilotGenerator(
            n_doppler=self.otfs_cfg.n_doppler,
            n_delay=self.otfs_cfg.n_delay,
            pattern=self.otfs_cfg.pilot_pattern,
            pilot_power=self.otfs_cfg.pilot_power,
            k_max=self.otfs_cfg.k_max,
            l_max=self.otfs_cfg.l_max,
            pilot_position=self.otfs_cfg.pilot_position
        )
        
        # 导频估计器
        self.pilot_estimator = PilotEstimator(self.pilot_gen)
        
        # 信号生成器
        self.signal_gen = OTFSSignalGenerator(self.pilot_gen)
        
        # 【新增】数据一致性（DC）用导频位置掩码
        # pilot_mask: [n_doppler, n_delay], 导频位置为1，数据位置为0
        self.pilot_mask_np = self.pilot_gen.pilot_mask  # numpy array
        self.pilot_mask_tensor = None  # 延迟初始化，在estimate中根据设备创建
        if self.cfg.use_data_consistency:
            print(f"数据一致性(DC): 已启用, 权重λ={self.cfg.dc_weight:.2f}, 导频位置数={int(self.pilot_mask_np.sum())}")
        else:
            print(f"数据一致性(DC): 已关闭")
        
        print(f"推理步数: {self.cfg.num_inference_steps}")
        
        # 【新增】非均匀DDIM采样步长
        if self.cfg.use_nonuniform_timesteps:
            print(f"非均匀时间步: 已启用 (schedule={self.cfg.timestep_schedule})")
            # 显示示例时间步分布
            example_timesteps = self._generate_nonuniform_timesteps(
                self.cfg.num_inference_steps, self.diff_cfg.num_train_timesteps
            )
            print(f"  时间步示例: {example_timesteps.tolist()}")
        else:
            print(f"非均匀时间步: 已关闭 (使用标准均匀DDIM)")
        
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
    
    def _real_imag_to_complex(self, H_real_imag: torch.Tensor) -> torch.Tensor:
        """
        将实部虚部拼接的张量转换为复数张量
        
        Args:
            H_real_imag: 实部虚部拼接的张量 [batch, 2*n_rx, n_tx, n_doppler, n_delay]
            
        Returns:
            H_complex: 复数张量 [batch, n_rx, n_tx, n_doppler, n_delay]
        """
        n_rx = H_real_imag.shape[1] // 2
        H_real = H_real_imag[:, :n_rx, :, :, :]
        H_imag = H_real_imag[:, n_rx:, :, :, :]
        H_complex = torch.complex(H_real, H_imag)
        return H_complex
    
    def snr_adaptive_normalize(self, residual: torch.Tensor, snr_db: float) -> torch.Tensor:
        """
        Per-SNR残差归一化（与train.py保持一致）
        
        Args:
            residual: 残差张量 [batch, channels, ...]
            snr_db: SNR值 (标量)
            
        Returns:
            normalized_residual: 归一化后的残差（单位方差）
        """
        # 优先检查新开关，其次检查旧开关（向后兼容）
        use_new = getattr(self.train_cfg, 'use_residual_normalization', False)
        use_old = getattr(self.train_cfg, 'use_snr_adaptive_norm', False)
        if not use_new and not use_old:
            return residual
        
        # sigma_snr = 10^(-SNR/20) → 使用math.exp避免重复计算
        import math
        sigma_snr = math.exp(-snr_db / 20.0 * 2.302585093)  # ln(10) ≈ 2.3026
        sigma_snr = max(0.1, min(3.2, sigma_snr))
        
        return residual / sigma_snr
    
    def snr_adaptive_denormalize(self, normalized_residual: torch.Tensor, snr_db: float) -> torch.Tensor:
        """
        Per-SNR残差反归一化（与train.py保持一致）
        
        Args:
            normalized_residual: 归一化的残差（单位方差）
            snr_db: SNR值 (标量)
            
        Returns:
            residual: 反归一化的残差（真实尺度）
        """
        # 优先检查新开关，其次检查旧开关（向后兼容）
        use_new = getattr(self.train_cfg, 'use_residual_normalization', False)
        use_old = getattr(self.train_cfg, 'use_snr_adaptive_norm', False)
        if not use_new and not use_old:
            return normalized_residual
        
        # sigma_snr = 10^(-SNR/20)
        import math
        sigma_snr = math.exp(-snr_db / 20.0 * 2.302585093)
        sigma_snr = max(0.1, min(3.2, sigma_snr))
        
        return normalized_residual * sigma_snr
    
    def _get_adaptive_steps(self, snr_db: float) -> int:
        """
        【方案3】根据SNR自适应选择推理步数
        
        原理：
        - 高SNR（15-20dB）：信号已经很干净，用少步数避免过度去噪
        - 低SNR（0-5dB）：噪声大，需要多步数充分去噪
        
        Args:
            snr_db: 信噪比(dB)
            
        Returns:
            num_steps: 推理步数
        """
        thresholds = self.cfg.adaptive_snr_thresholds  # (5.0, 10.0, 15.0)
        steps_values = self.cfg.adaptive_steps_values   # (50, 30, 20, 10)
        
        # 根据SNR选择步数
        for i, threshold in enumerate(thresholds):
            if snr_db < threshold:
                return steps_values[i]
        
        # SNR >= 最大阈值，使用最少步数
        return steps_values[-1]
    
    def _generate_nonuniform_timesteps(self, num_steps: int, num_train_timesteps: int = 1000) -> torch.Tensor:
        """
        生成非均匀DDIM采样时间步（步数集中在小t区间）
        
        原理：在低SNR环境下，真正决定信道精细结构的是靠近t=0的最后几步。
        早期去噪步骤（大t）基本在"瞎猜"，所以把更多步数分配给小t区间。
        
        Args:
            num_steps: 总推理步数
            num_train_timesteps: 训练时的总时间步数（默认1000）
            
        Returns:
            timesteps: 非均匀分布的时间步张量 [num_steps]，从大到小排列
        """
        schedule = self.cfg.timestep_schedule
        
        if schedule == 'uniform':
            # 均匀分布（标准DDIM）
            timesteps = torch.linspace(num_train_timesteps - 1, 0, num_steps).long()
        
        elif schedule == 'quadratic':
            # 二次分布：步数密集在小t区间
            # t = T * (1 - (i/N)^2)，i从0到N-1
            # 当i=0时t=T（最大），当i=N-1时t≈0（最小）
            # 由于是平方，小t区间的采样点更密集
            indices = torch.linspace(0, 1, num_steps)
            # 使用 (1-x)^2 使时间步在小t处更密集
            normalized_t = (1 - indices) ** 2
            timesteps = (normalized_t * (num_train_timesteps - 1)).long()
            # 确保最后一步接近0
            timesteps[-1] = 0
        
        elif schedule == 'cosine':
            # 余弦分布：更平滑的非均匀分布
            # t = T * (1 - cos(π*i/(2*N)))
            indices = torch.linspace(0, 1, num_steps)
            normalized_t = 1 - torch.cos(indices * np.pi / 2)
            normalized_t = 1 - normalized_t  # 翻转使小t更密集
            timesteps = (normalized_t * (num_train_timesteps - 1)).long()
            timesteps[-1] = 0
        
        elif schedule == 'sqrt':
            # 平方根分布：比二次更激进
            indices = torch.linspace(0, 1, num_steps)
            normalized_t = (1 - indices) ** 0.5  # 开方使大t更稀疏
            normalized_t = normalized_t ** 2     # 再平方使分布更集中在小t
            timesteps = (normalized_t * (num_train_timesteps - 1)).long()
            timesteps[-1] = 0
        
        else:
            # 默认使用均匀分布
            timesteps = torch.linspace(num_train_timesteps - 1, 0, num_steps).long()
        
        # 确保时间步单调递减且无重复
        timesteps = torch.unique(timesteps, sorted=True)
        timesteps = torch.flip(timesteps, [0])  # 从大到小
        
        return timesteps
    
    def estimate(self, Y: torch.Tensor, X_pilot: torch.Tensor, 
                class_id: Optional[torch.Tensor] = None,
                speed_kmh: Optional[float] = None,
                snr_db: float = 10.0,
                use_pilot_init: bool = True,
                H_ls_precomputed: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict]:
        """
        估计信道
        
        Args:
            Y: 接收信号 [batch, n_rx, n_tx, n_doppler, n_delay]
            X_pilot: 导频符号 [batch, n_doppler, n_delay]
            class_id: 类别ID [batch] (可选，仅use_explicit_snr=False时使用)
            speed_kmh: 速度(km/h) (可选，仅use_explicit_snr=True时使用)
            snr_db: 信噪比(dB)
            use_pilot_init: 是否使用导频初始化
            H_ls_precomputed: 预计算的H_ls [batch, n_rx, n_tx, n_doppler, n_delay] (可选，如果提供则直接使用)
            
        Returns:
            H_est: 估计的信道 [batch, n_rx, n_tx, n_doppler, n_delay]
            info: 额外信息字典
        """
        self.model.eval()
        
        with torch.no_grad():
            # 确定推理步数
            if self.cfg.use_adaptive_steps:
                num_steps = self._get_adaptive_steps(snr_db)
            else:
                num_steps = self.cfg.num_inference_steps
            
            # 【新增】非均匀DDIM采样步长：把步数密集分配在小t区间
            if self.cfg.use_nonuniform_timesteps:
                # 使用自定义非均匀时间步
                custom_timesteps = self._generate_nonuniform_timesteps(
                    num_steps, self.diff_cfg.num_train_timesteps
                )
                # 设置scheduler使用自定义时间步
                self.scheduler.set_timesteps(num_steps)
                # 覆盖scheduler的时间步为非均匀分布
                self.scheduler.timesteps = custom_timesteps.to(self.device)
            else:
                # 使用标准均匀DDIM步长
                self.scheduler.set_timesteps(num_steps)
            
            # 导频初始化（如果启用）- 返回复数格式
            if H_ls_precomputed is not None:
                # 使用预计算的H_ls（与训练保持一致）
                H_ls_complex = H_ls_precomputed
            elif use_pilot_init:
                if self.cfg.pilot_ls_method == 'ls':
                    H_ls_complex = self.pilot_estimator.ls_estimation(Y, X_pilot)
                else:  # 'mmse'
                    H_ls_complex = self.pilot_estimator.mmse_estimation(Y, X_pilot, snr_db)
                
                # 裁剪极端值防止NaN传播（与训练代码保持一致）
                H_ls_complex = torch.clamp(H_ls_complex.real, -100, 100) + \
                               1j * torch.clamp(H_ls_complex.imag, -100, 100)
            else:
                # 纯噪声初始化（复数格式）
                H_ls_complex = torch.randn_like(Y)
            
            # 转换为实部虚部格式用于模型推理
            H_ls = self._complex_to_real_imag(H_ls_complex)
            H_intermediate = []  # 保存中间结果（复数格式）
            
            # 条件扩散推理：从纯噪声residual开始（关键修复！）
            # 训练时：H_ls + noisy_residual（residual从纯噪声到干净）
            # 推理时：也应该从纯噪声residual开始，然后逐步去噪
            residual_t = torch.randn_like(H_ls)  # 初始化为纯噪声（t=999）
            
            # 逆扩散过程：从t=999逐步去噪到t=0
            for t in tqdm(self.scheduler.timesteps, desc="扩散采样"):
                # 扩展时间步到batch维度
                t_tensor = torch.full((residual_t.shape[0],), t, device=self.device, dtype=torch.long)
                
                # 构建模型输入：归一化LS + 当前噪声residual（P5b: H_ls归一化到同尺度）
                model_input = H_ls / self.residual_std + residual_t
                
                # 模型预测（根据prediction_type：epsilon/v_prediction/sample）
                with torch.no_grad():
                    if self.model_cfg.use_explicit_snr:
                        # 【方案2】使用显式SNR嵌入
                        batch_size = model_input.shape[0]
                        speed_tensor = torch.full((batch_size,), speed_kmh if speed_kmh is not None else 10.0, 
                                                 device=self.device, dtype=torch.float32)
                        snr_tensor = torch.full((batch_size,), snr_db, device=self.device, dtype=torch.float32)
                        model_output = self.model(model_input, t_tensor, speed_kmh=speed_tensor, snr_db=snr_tensor)
                    else:
                        # 【原方案】使用class_id
                        model_output = self.model(model_input, t_tensor, class_labels=class_id)
                
                # 去噪一步：scheduler根据prediction_type自动处理model_output
                # epsilon: model_output是噪声ε
                # v_prediction: model_output是速度v，scheduler内部会转换
                residual_t = self.scheduler.step(model_output, t, residual_t).prev_sample
                
                # 裁剪防止数值溢出和NaN传播
                residual_t = torch.clamp(residual_t, -100, 100)
                
                # 【新增】数据一致性（Data Consistency）步骤
                # 在导频位置将估计值锚定至LS观测，防止多步去噪的累积漂移
                if self.cfg.use_data_consistency:
                    # 延迟初始化pilot_mask_tensor（确保在正确设备上）
                    if self.pilot_mask_tensor is None:
                        # pilot_mask_np: [n_doppler, n_delay] -> 扩展到 [1, 1, 1, n_doppler, n_delay]
                        mask = torch.from_numpy(self.pilot_mask_np).float().to(self.device)
                        self.pilot_mask_tensor = mask.unsqueeze(0).unsqueeze(0).unsqueeze(0)
                    
                    # H_est_current = H_ls + residual_t (当前完整估计)
                    # 在导频位置：H_est应接近H_ls（因为残差在导频位置应趋近0）
                    # DC操作：residual_t在导频位置乘以(1-λ)衰减
                    lam = self.cfg.dc_weight
                    residual_t = residual_t * (1.0 - lam * self.pilot_mask_tensor)
                
                # 保存部分中间结果（转换为复数格式）
                if len(H_intermediate) < 10:
                    H_est_temp = H_ls + residual_t
                    H_intermediate.append(self._real_imag_to_complex(H_est_temp).cpu().clone())
            
            # 反归一化residual（关键！）
            if self.residual_mean is not None and self.residual_std is not None:
                residual_t_denorm = residual_t * self.residual_std + self.residual_mean
                residual_t_denorm = torch.clamp(residual_t_denorm, -100, 100)
            else:
                residual_t_denorm = residual_t
            
            # 【新增】SNR自适应反归一化（关键！与训练保持一致）
            residual_t_denorm = self.snr_adaptive_denormalize(residual_t_denorm, snr_db)
            residual_t_denorm = torch.clamp(residual_t_denorm, -100, 100)
            
            # 最终估计 = LS估计 + refined residual
            H_est = H_ls + residual_t_denorm
            
            # 转换回复数格式（再次裁剪确保安全）
            H_est = torch.clamp(H_est, -100, 100)
            H_est_complex = self._real_imag_to_complex(H_est)
            
            # 准备返回信息
            info = {
                'H_init': H_ls_complex.cpu(),  # LS初始化
                'H_intermediate': H_intermediate,
                'num_steps': self.cfg.num_inference_steps
            }
            
            return H_est_complex, info
    
    def evaluate(self, test_data_path: str, num_samples: int = 100, 
                save_results: bool = True):
        """
        评估模型性能
        
        Args:
            test_data_path: 测试数据路径
            num_samples: 测试样本数
            save_results: 是否保存结果
        """
        print("\n" + "="*80)
        print("模型评估")
        print("="*80)
        
        # 加载测试数据
        print(f"\n加载测试数据: {test_data_path}")
        
        # 判断目录结构：新格式(预划分) vs 旧格式(整体)
        parent_metadata_path = os.path.join(os.path.dirname(test_data_path), 'metadata.json')
        local_metadata_path = os.path.join(test_data_path, 'metadata.json')
        
        if os.path.exists(parent_metadata_path):
            # 新格式：metadata在父目录，test_data_path是split目录
            with open(parent_metadata_path, 'r') as f:
                metadata = json.load(f)
            split_name = os.path.basename(test_data_path)
            if isinstance(metadata.get('data_shape'), dict):
                shape = tuple(metadata['data_shape'].get(split_name, metadata['data_shape']))
            else:
                shape = tuple(metadata['data_shape'])
        elif os.path.exists(local_metadata_path):
            # 旧格式：metadata在当前目录
            with open(local_metadata_path, 'r') as f:
                metadata = json.load(f)
            shape = tuple(metadata['data_shape'])
        else:
            raise FileNotFoundError(f"找不到metadata.json: {test_data_path}")
        
        # 使用mmap_mode加载信道数据
        channels_path = os.path.join(test_data_path, 'channels_clean.npy')
        channels = np.load(channels_path, mmap_mode='r')
        
        labels = np.load(os.path.join(test_data_path, 'labels.npy'))
        
        # 【关键】加载功率因子，过滤零功率样本
        power_factors = np.load(os.path.join(test_data_path, 'power_factors.npy'))
        valid_indices = np.where(power_factors > 1e-8)[0]
        print(f"✓ 过滤零功率样本: {len(valid_indices)}/{len(power_factors)} 有效样本")
        
        # 随机选择样本（从有效样本中选择）
        indices = np.random.choice(valid_indices, min(num_samples, len(valid_indices)), replace=False)
        
        # 测试不同SNR
        results = {}
        
        # 类别映射参数（DeepMIMO数据集）
        SPEED_VALUES = list(range(10, 121, 10))  # [10, 20, ..., 120] 12个速度
        SNR_VALUES = [0, 3, 5, 8, 10]  # 5个SNR
        
        for snr_db in self.cfg.test_snr_db:
            print(f"\n测试 SNR = {snr_db} dB:")
            nmse_list = []
            nmse_ls_list = []  # LS估计的NMSE（用于对比）
            
            for idx in tqdm(indices, desc=f"SNR={snr_db}dB"):
                # 加载真实信道（复数格式）
                channel_complex = channels[idx]  # [4, 4, 64, 128] complex64
                H_true_complex = torch.from_numpy(channel_complex.copy()).to(self.device).unsqueeze(0)  # [1, 4, 4, 64, 128] complex
                
                label = labels[idx]  # [class_id, speed, snr]
                speed_kmh = float(label[1])
                
                # 关键修复：根据推理时的实际SNR重新计算class_id！
                speed_idx = SPEED_VALUES.index(int(speed_kmh))
                snr_idx = SNR_VALUES.index(int(snr_db))
                class_id_correct = speed_idx * len(SNR_VALUES) + snr_idx
                class_id = torch.tensor([class_id_correct], device=self.device)
                
                # 生成发射信号
                X, X_pilot = self.signal_gen.generate_transmitted_signal(
                    batch_size=1, modulation='QPSK', device=self.device
                )
                
                # 生成接收信号（需要复数格式的信道）
                Y = self.signal_gen.generate_received_signal(
                    H_true_complex, X, snr_db, device=self.device
                )
                
                # LS估计（基准，返回复数格式）
                H_ls = self.pilot_estimator.ls_estimation(Y, X_pilot)
                nmse_ls = self.signal_gen.compute_nmse_db(H_ls, H_true_complex).item()
                
                if np.isnan(nmse_ls) or np.isinf(nmse_ls):
                    continue
                
                # 扩散模型估计（返回复数格式）
                H_est, info = self.estimate(Y, X_pilot, class_id, snr_db, 
                                           use_pilot_init=self.cfg.use_pilot_init)
                
                # 计算NMSE（都是复数格式）
                nmse = self.signal_gen.compute_nmse_db(H_est, H_true_complex).item()
                if np.isnan(nmse) or np.isinf(nmse):
                    continue
                
                nmse_ls_list.append(nmse_ls)
                nmse_list.append(nmse)
            
            # 统计结果
            avg_nmse = np.mean(nmse_list)
            avg_nmse_ls = np.mean(nmse_ls_list)
            improvement = avg_nmse_ls - avg_nmse
            
            print(f"  LS估计 NMSE: {avg_nmse_ls:.2f} dB")
            print(f"  扩散模型 NMSE: {avg_nmse:.2f} dB")
            print(f"  改进: {improvement:.2f} dB")
            
            results[snr_db] = {
                'nmse_diffusion': nmse_list,
                'nmse_ls': nmse_ls_list,
                'avg_nmse_diffusion': avg_nmse,
                'avg_nmse_ls': avg_nmse_ls,
                'improvement': improvement
            }
        
        # 保存结果
        if save_results and self.cfg.save_results:
            os.makedirs(self.cfg.results_dir, exist_ok=True)
            results_file = os.path.join(self.cfg.results_dir, 'evaluation_results.json')
            
            # 转换为可序列化格式
            results_serializable = {}
            for snr, data in results.items():
                results_serializable[str(snr)] = {
                    'nmse_diffusion': [float(x) for x in data['nmse_diffusion']],
                    'nmse_ls': [float(x) for x in data['nmse_ls']],
                    'avg_nmse_diffusion': float(data['avg_nmse_diffusion']),
                    'avg_nmse_ls': float(data['avg_nmse_ls']),
                    'improvement': float(data['improvement'])
                }
            
            with open(results_file, 'w') as f:
                json.dump(results_serializable, f, indent=2)
            
            print(f"\n✓ 结果已保存: {results_file}")
            
            # 绘制结果图
            self.plot_results(results)
        
        return results
    
    def plot_results(self, results: Dict):
        """绘制评估结果"""
        snr_values = sorted(results.keys())
        avg_nmse_diffusion = [results[snr]['avg_nmse_diffusion'] for snr in snr_values]
        avg_nmse_ls = [results[snr]['avg_nmse_ls'] for snr in snr_values]
        
        plt.figure(figsize=(10, 6))
        plt.plot(snr_values, avg_nmse_ls, 'o-', label='LS Estimation', linewidth=2, markersize=8)
        plt.plot(snr_values, avg_nmse_diffusion, 's-', label='Diffusion Model', linewidth=2, markersize=8)
        plt.xlabel('SNR (dB)', fontsize=12)
        plt.ylabel('NMSE (dB)', fontsize=12)
        plt.title('Channel Estimation Performance Comparison', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        save_path = os.path.join(self.cfg.results_dir, 'nmse_comparison.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ 图表已保存: {save_path}")
        plt.close()
    
    def visualize_estimation(self, H_true: torch.Tensor, H_est: torch.Tensor, 
                            H_init: Optional[torch.Tensor] = None,
                            save_path: Optional[str] = None):
        """可视化信道估计结果"""
        # 选择第一个接收天线和第一个发送天线
        H_true_vis = H_true[0, 0, 0].cpu().numpy()  # [n_doppler, n_delay]
        H_est_vis = H_est[0, 0, 0].cpu().numpy()
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # 真实信道
        im1 = axes[0].imshow(np.abs(H_true_vis), cmap='viridis', aspect='auto')
        axes[0].set_title('True Channel', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Delay Bins')
        axes[0].set_ylabel('Doppler Bins')
        plt.colorbar(im1, ax=axes[0])
        
        # 估计信道
        im2 = axes[1].imshow(np.abs(H_est_vis), cmap='viridis', aspect='auto')
        axes[1].set_title('Estimated Channel (Diffusion)', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Delay Bins')
        axes[1].set_ylabel('Doppler Bins')
        plt.colorbar(im2, ax=axes[1])
        
        # 误差
        error = np.abs(H_true_vis - H_est_vis)
        im3 = axes[2].imshow(error, cmap='hot', aspect='auto')
        axes[2].set_title('Estimation Error', fontsize=12, fontweight='bold')
        axes[2].set_xlabel('Delay Bins')
        axes[2].set_ylabel('Doppler Bins')
        plt.colorbar(im3, ax=axes[2])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ 可视化已保存: {save_path}")
        else:
            plt.show()
        
        plt.close()


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='OTFS扩散模型推理')
    parser.add_argument('--checkpoint', type=str, default='../data/models/best_model.pth',
                       help='模型检查点路径')
    parser.add_argument('--data_dir', type=str, default='../data/multiclass',
                       help='数据根目录')
    parser.add_argument('--test_split', type=str, default='test_seen',
                       choices=['test_seen', 'test_unseen'],
                       help='测试集类型: test_seen(已见场景) 或 test_unseen(未见场景)')
    parser.add_argument('--num_samples', type=int, default=100,
                       help='测试样本数')
    parser.add_argument('--visualize', action='store_true',
                       help='是否可视化部分结果')
    
    # ========== 消融实验参数（用于覆盖checkpoint中的配置或旧模型） ==========
    parser.add_argument('--use_complex_unet', type=str, default=None,
                       choices=['true', 'false'],
                       help='强制指定UNet类型 (覆盖checkpoint配置)')
    parser.add_argument('--use_conditioning', type=str, default=None,
                       choices=['true', 'false'],
                       help='强制指定是否使用条件嵌入 (覆盖checkpoint配置)')
    parser.add_argument('--prediction_type', type=str, default=None,
                       choices=['v_prediction', 'epsilon'],
                       help='强制指定预测类型 (覆盖checkpoint配置)')
    
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("OTFS扩散模型推理与评估")
    print("="*80)
    
    # 加载配置
    configs = get_configs()
    
    # 如果命令行指定了消融实验参数，覆盖配置
    if args.use_complex_unet is not None:
        configs['model'].use_complex_unet = args.use_complex_unet.lower() == 'true'
        print(f"[覆盖] use_complex_unet = {configs['model'].use_complex_unet}")
    if args.use_conditioning is not None:
        configs['model'].use_conditioning = args.use_conditioning.lower() == 'true'
        print(f"[覆盖] use_conditioning = {configs['model'].use_conditioning}")
    if args.prediction_type is not None:
        configs['diffusion'].prediction_type = args.prediction_type
        print(f"[覆盖] prediction_type = {args.prediction_type}")
    
    # 创建估计器
    estimator = OTFSChannelEstimator(configs, args.checkpoint)
    
    # 构建测试数据路径
    test_data_path = os.path.join(args.data_dir, args.test_split)
    print(f"\n测试集类型: {args.test_split}")
    
    # 评估
    results = estimator.evaluate(
        test_data_path=test_data_path,
        num_samples=args.num_samples,
        save_results=True
    )
    
    # 可视化单个样本（可选）
    if args.visualize:
        print("\n生成可视化示例...")
        # 这里可以添加单个样本的可视化代码
    
    print("\n✓ 推理完成！")


if __name__ == "__main__":
    main()
