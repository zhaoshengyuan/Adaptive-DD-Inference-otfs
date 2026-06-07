#!/usr/bin/env python3
"""
OTFS扩散模型配置文件
"""

from dataclasses import dataclass, field
from typing import List, Tuple

@dataclass
class OTFSSystemConfig:
    """OTFS系统参数配置"""
    # OTFS维度
    n_doppler: int = 64      # 多普勒bins (M)
    n_delay: int = 128       # 时延bins (N)
    n_rx: int = 4            # 接收天线数
    n_tx: int = 4            # 发送天线数
    
    # 物理参数
    carrier_freq_ghz: float = 3.5      # 载频 (GHz)
    bandwidth_mhz: float = 38.4        # 带宽 (MHz)
    subcarrier_spacing_khz: float = 15 # 子载波间隔 (kHz)
    
    # 导频配置 — 标准OTFS Embedded Pilot + Guard Interval (Raviteja 2018)
    pilot_pattern: str = 'embedded'    # 'embedded' (标准OTFS嵌入式导频)
    # Embedded pilot参数
    # k_max: 覆盖最大多普勒扩展。120km/h@3.5GHz → f_d=389Hz, Δf_d=40Hz → index≈10
    k_max: int = 10                    # 最大多普勒扩展（整数index）
    # l_max: 覆盖最大时延扩展。DeepMIMO城市场景时延集中在bin 19-24，部分场景延伸至bin 38
    # LS使用delay窗口 dl∈[0, l_max]=[0,25]，覆盖delay support [0,25]
    l_max: int = 25                    # 最大时延扩展（整数index）
    # LS观测窗口大小 K_obs = (2*k_max+1)*(l_max+1) = 21*26 = 546
    # 理论: NMSE = K_obs / (pilot_power * SNR) = 546/(1071*SNR)
    # 实际LS比纯单位导频好~2.9dB：NMSE(dB) ≈ -SNR(dB) - 2.9dB
    pilot_power: float = 1071.0        # 保持不变以维持LS质量，虚拟导频操控功率
    pilot_position: Tuple[int, int] = (32, 64)  # 导频放置位置 (k_p, l_p)，DD网格中心


@dataclass
class DiffusionConfig:
    """扩散模型配置"""
    # 扩散步数
    num_train_timesteps: int = 1000    # 训练时的扩散步数
    num_inference_steps: int = 5      # 推理时的扩散步数（5步最优，步数多反而误差累积）
    
    # 【方案2】Beta调度优化：使用cosine schedule避免高SNR过度去噪
    beta_start: float = 1e-4
    beta_end: float = 0.02
    beta_schedule: str = 'squaredcos_cap_v2'  # 'squaredcos_cap_v2'是cosine的改进版，更适合扩散模型
    
    # 【方案1】DDIM多尺度训练：让模型学会不同步数的跳跃去噪
    use_ddim_training: bool = True    # 是否使用DDIM训练（解决训练-推理不匹配）
    ddim_train_steps: Tuple[int, ...] = (5, 10, 20, 50, 100)  # 训练时随机采样的DDIM步数选项（含5步，与推理一致）
    ddim_train_prob: float = 0.3      # 使用DDIM采样的概率（0.7概率用传统DDPM采样充分覆盖所有时间步）
    
    # 预测类型
    # 'epsilon': 预测噪声ε（经典方案，更稳定）
    # 'v_prediction': 预测速度v=α*ε-σ*x₀（高SNR梯度平衡，改进低SNR性能）
    # 'sample': 预测干净信号（不推荐）
    # 【2026-03-04 方案E】改为v_prediction，改进0dB低SNR性能
    prediction_type: str = 'v_prediction'
    
    # 采样参数
    clip_sample: bool = False  # 【已修复】关闭±1裁剪（两处DDIMScheduler均显式传入False）
    clip_sample_range: float = 5.0


@dataclass
class ModelConfig:
    """扩散模型网络配置"""
    # 输入维度
    in_channels: int = 8              # 4个天线实部 + 4个天线虚部
    
    # UNet参数（与12.26版本一致）
    # 原版本：29.3M参数 + 9万数据（参数/样本比=326）
    # 现在：29.3M参数 + 24万数据（参数/样本比=122，更保守）
    model_channels: int = 64          # 基础通道数（保持原版本配置）
    channel_mult: Tuple[int, ...] = (1, 2, 4)  # 各层通道倍数
    num_res_blocks: int = 2           # 每层残差块数量
    attention_resolutions: Tuple[int, ...] = (128, 256)  # 注意力层分辨率（匹配通道数：128=第2层, 256=第3层）
    
    # Dropout
    dropout: float = 0.1
    
    # 时间步嵌入
    time_embed_dim: int = 512
    
    # ========== 消融实验配置开关 ==========
    # use_complex_unet: True=复数UNet(Ours), False=实数UNet(Baseline)
    use_complex_unet: bool = True
    # use_conditioning: True=速度-SNR条件嵌入, False=无条件
    use_conditioning: bool = True
    # prediction_type在DiffusionConfig中配置: 'v_prediction' or 'epsilon'
    
    # 条件信息 (速度+SNR)
    # DeepMIMO数据集：12个速度(10-120km/h) × 5个SNR(0,3,5,8,10dB) = 60类
    num_classes: int = 60             # 60个类别
    use_class_condition: bool = True  # 是否使用类别条件（兼容旧代码，实际由use_conditioning控制）
    use_explicit_snr: bool = True     # 【方案2】是否使用显式SNR嵌入（速度和SNR分离编码）
    use_sinusoidal_snr_embed: bool = True  # 【方案C】使用正弦位置编码嵌入SNR（替代线性MLP，更强区分能力）


@dataclass
class TrainingConfig:
    """训练配置"""
    # 数据路径
    data_dir: str = '../data/multiclass'
    output_dir: str = '../data/models'
    log_dir: str = '../data/logs'
    
    # 训练参数
    batch_size: int = 64              # 增大到64（混合精度+小模型，显存够用）
    num_epochs: int = 100
    learning_rate: float = 1e-4       # 标准学习率（扩散模型推荐值）- 保持不变观察效果
    weight_decay: float = 1e-6        # 标准权重衰减 - 保持不变观察效果
    
    # 学习率调度
    lr_scheduler: str = 'cosine'      # 'cosine', 'step', 'constant'
    lr_warmup_steps: int = 500
    
    # 优化器
    optimizer: str = 'AdamW'
    gradient_clip: float = 1.0        # 标准梯度裁剪 - 保持不变观察效果
    
    # 训练设置
    #num_workers: int = 0              # 0=单进程（当前64MB共享内存不足，需8GB才能用多进程）
    num_workers: int = 4              # 多进程数据加载（需要足够共享内存）
    mixed_precision: str = 'bf16'     # 切换到BF16（范围：1e-38到3.4e38，比FP16的65504大得多）
    gradient_accumulation_steps: int = 1
    
    # 条件扩散训练（方案3）
    use_ls_condition: bool = True     # 是否使用LS估计作为条件
    ls_init_ratio: float = 1.0        # LS初始化的使用比例（1.0=总是使用，0.0=从不使用）
    
    # 归一化（P5关键修复：残差std≈0.005远小于扩散噪声std=1.0，必须归一化）
    # 训练前预计算全局残差mean/std，归一化后残差std≈1.0，与扩散噪声匹配
    use_normalization: bool = True    # 启用全局残差归一化
    normalization_eps: float = 1e-6   # 归一化时的小常数，避免除零
    
    # 【旧方案-已废弃】SNR自适应残差归一化
    # 【失败原因】实现有缺陷，已被use_residual_normalization替代
    use_snr_adaptive_norm: bool = False   # 关闭！已废弃，使用use_residual_normalization
    snr_norm_reference: float = 0.0      # 已废弃
    
    # Min-SNR加权（方案3：改善高SNR性能）
    use_min_snr_loss: bool = False    # 关闭Min-SNR加权，使用正常训练
    min_snr_gamma: float = 5.0        # SNR裁剪阈值（论文推荐值）
    
    # ========== 【新增】SNR自适应损失权重（方案4：改善低SNR性能） ==========
    # 核心思想：低SNR样本更难学习，给予更高的损失权重
    # 公式：weight = 1.0 + (10 - snr_db) / 10  →  0dB=2.0, 10dB=1.0
    # 【实验结论】已证明无效，关闭
    use_snr_adaptive_loss: bool = False   # ✗ 关闭！实验证明无效
    snr_loss_temperature: float = 10.0    # 温度参数（越小，低SNR权重越大）
    snr_loss_min_weight: float = 0.5      # 最小权重（防止高SNR样本被完全忽略）
    snr_loss_max_weight: float = 2.0      # 最大权重（防止低SNR样本权重过大）
    
    # ========== 【已废弃】Per-SNR残差归一化（方案5） ==========
    # 【实验结论】已证明失败：0dB无提升，3-10dB灾难性下降（-20dB→-9dB）
    # 原因：放大高SNR残差破坏了模型利用高SNR天然干净结构的能力
    use_residual_normalization: bool = False   # ✗ 关闭！实验证明失败
    
    # ========== 【新增】0dB过采样（方案6：改善低SNR性能） ==========
    # 核心思想：当前5个SNR等概率采样(各20%)，0dB训练量不足
    # 通过WeightedRandomSampler提高0dB采样概率，迫使模型在0dB上投入更多容量
    # 不需要生成新数据，只是0dB样本被重复抽取、其他SNR样本抽取减少
    use_snr_oversampling: bool = False        # ✗ 关闭（实验证明无优势，均匀采样更公平）
    snr_sampling_weights: dict = None         # 采样权重，None时使用默认值
    # 默认权重：0dB=40%, 3dB=15%, 5dB=15%, 8dB=15%, 10dB=15%
    
    # ========== 【新增】课程学习（Curriculum Learning） ==========
    # 核心思想：先用简单样本（高SNR）训练，再逐渐加入困难样本（低SNR）
    use_curriculum_learning: bool = False  # 【实验1】关闭，控制变量
    curriculum_warmup_epochs: int = 20    # 预热期（只用高SNR样本）
    curriculum_snr_threshold: float = 5.0 # 预热期的SNR阈值（只用>=此值的样本）
    
    # ========== 【新增】导频一致性损失（训练时DC） ==========
    # 核心思想：在训练时加入导频位置的残差约束，鼓励模型在导频位置预测接近0的残差
    use_pilot_consistency_loss: bool = False  # 【实验1】关闭，控制变量
    pilot_consistency_weight: float = 0.1    # 导频一致性损失权重
    
    # 日志和保存
    log_every_steps: int = 100
    save_every_epochs: int = 5      # 每5轮保存检查点（更频繁）
    eval_every_epochs: int = 1      # 每1轮验证并保存最佳模型（每轮都验证）
    
    # 早停机制（Early Stopping）
    use_early_stopping: bool = True # 是否启用早停
    early_stopping_patience: int = 15  # 多少轮没改进就停止（推荐10-20）
    early_stopping_min_delta: float = 1e-5  # 最小改进阈值
    
    # 设备
    device: str = 'cuda'              # 'cuda' or 'cpu'
    gpu_id: int = 0                   # GPU编号（配合CUDA_VISIBLE_DEVICES使用，默认0）


@dataclass
class NoiseConfig:
    """噪声配置（用于生成含噪观测）"""
    # SNR设置（DeepMIMO数据集）
    snr_db_train: List[float] = field(default_factory=lambda: [0, 3, 5, 8, 10])
    snr_db_test: List[float] = field(default_factory=lambda: [0, 3, 5, 8, 10])
    
    # 噪声类型
    noise_type: str = 'awgn'          # 'awgn' (加性高斯白噪声)
    
    # 是否使用数据标签中的SNR
    use_label_snr: bool = True        # True: 使用数据集标签的SNR


@dataclass
class InferenceConfig:
    """推理配置"""
    # 模型路径
    model_checkpoint: str = '../data/models/best_model.pth'
    
    # 推理参数
    num_inference_steps: int = 5       # 默认扩散步数（5步最优，与DiffusionConfig一致）
    batch_size: int = 16
    
    # 【方案3】自适应去噪强度：根据SNR动态调整推理步数
    # 测试结论：当前策略无效，低SNR用多步数反而变差，已关闭
    use_adaptive_steps: bool = False  # 是否启用自适应步数
    # SNR阈值和对应步数（高SNR用少步数避免过度去噪，低SNR用多步数充分去噪）
    adaptive_snr_thresholds: Tuple[float, ...] = (5.0, 10.0, 15.0)  # SNR阈值
    adaptive_steps_values: Tuple[int, ...] = (50, 30, 20, 10)       # 对应步数（比阈值多一个）
    # 解释：SNR<5用50步，5≤5SNR<10用30步，10≤SNR<15用20步，SNR≥15用10步
    
    # 【新增】数据一致性（Data Consistency）：在每个去噪步后将导频位置锚定至LS观测
    # 核心作用：防止多步去噪的累积漂移，使步数越多效果越好
    use_data_consistency: bool = False  # 是否启用数据一致性（当前实现有缺陷，已关闭）
    dc_weight: float = 0.5            # DC混合权重λ (0=不修正, 1=完全用LS观测替换)
    
    # 【新增】非均匀DDIM采样步长：把步数密集分配在小t区间
    # 原理：在0dB等高噪声环境下，真正决定信道结构的是靠近t=0的最后几步
    # 测试结论：无效（模型用均匀步训练，推理用非均匀会失配），已关闭
    use_nonuniform_timesteps: bool = False  # 关闭（测试显示无效）
    timestep_schedule: str = 'quadratic'    # 时间步分布: 'uniform'(均匀), 'quadratic'(二次), 'cosine'(余弦)
    
    # 导频辅助
    use_pilot_init: bool = True       # 是否使用导频初始化
    pilot_ls_method: str = 'mmse'     # 'ls'(最小二乘) 或 'mmse'(最小均方误差)
    
    # 输出
    save_results: bool = True
    results_dir: str = '../data/results'
    
    # 测试SNR（DeepMIMO数据集）
    test_snr_db: List[float] = field(default_factory=lambda: [0, 3, 5, 8, 10])


def get_configs():
    """获取所有配置"""
    return {
        'otfs': OTFSSystemConfig(),
        'diffusion': DiffusionConfig(),
        'model': ModelConfig(),
        'training': TrainingConfig(),
        'noise': NoiseConfig(),
        'inference': InferenceConfig()
    }


if __name__ == "__main__":
    # 测试配置
    configs = get_configs()
    for name, config in configs.items():
        print(f"\n{'='*80}")
        print(f"{name.upper()} Configuration")
        print('='*80)
        for field_name, value in config.__dict__.items():
            print(f"  {field_name}: {value}")
