"""
深度学习基线模型配置
"""

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class DataConfig:
    """数据配置"""
    data_dir: str = '../../data/multiclass'
    batch_size: int = 64
    num_workers: int = 4
    
    # 数据形状
    n_rx: int = 4
    n_tx: int = 4
    n_doppler: int = 64
    n_delay: int = 128
    
    # 数据集划分
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    
    # 类别信息
    num_classes: int = 60
    speed_values: List[int] = field(default_factory=lambda: [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120])
    snr_values: List[float] = field(default_factory=lambda: [0, 3, 5, 8, 10])


@dataclass
class ChannelNetConfig:
    """ChannelNet配置"""
    # SRCNN配置
    srcnn_channels: List[int] = field(default_factory=lambda: [64, 32, 2])
    srcnn_kernels: List[int] = field(default_factory=lambda: [9, 1, 5])
    
    # DnCNN配置
    dncnn_channels: int = 64
    dncnn_depth: int = 17
    
    # 输入输出
    in_channels: int = 2  # 实部+虚部
    out_channels: int = 2



@dataclass
class TrainConfig:
    """训练配置"""
    # 优化器
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4  # 增大weight_decay以减少过拟合 (原1e-5)
    betas: Tuple[float, float] = (0.9, 0.999)
    
    # 学习率调度
    scheduler: str = 'cosine'  # 'cosine' or 'step'
    warmup_epochs: int = 5
    min_lr: float = 1e-6
    
    # 训练
    epochs: int = 100
    early_stop_patience: int = 20
    
    # 保存
    save_every: int = 10
    
    # 设备
    device: str = 'cuda'
    gpu_id: int = 0
    
    # 随机种子
    seed: int = 42


@dataclass
class Config:
    """总配置"""
    data: DataConfig = field(default_factory=DataConfig)
    channelnet: ChannelNetConfig = field(default_factory=ChannelNetConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    
    # 输出目录
    output_dir: str = '../../data/models/baseline_channelnet'
    
    # 模型选择
    model_name: str = 'ChannelNet'
