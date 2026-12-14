"""
配置模块 - 基于Conformal Risk Control的芯片多缺陷检测方案
包含CRC参数、缺陷权重配置和模型设置
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional
import torch
from torch import device as TorchDevice


@dataclass
class DefectConfig:
    """
    缺陷类别配置
    
    Attributes:
        name: 缺陷名称
        index: 缺陷索引 (0-based)
        is_critical: 是否为致命缺陷
        weight: 漏检权重 (致命缺陷应设置更高权重)
    """
    name: str
    index: int
    is_critical: bool = False
    weight: float = 1.0


@dataclass
class CRCConfig:
    """
    Conformal Risk Control 配置
    
    核心公式:
        E[ Σ_{k∈K_crit} w_k * I(ŷ_k=0, y*_k=1) ] ≤ α
    
    Attributes:
        alpha: 归一化风险预算 - 占最大可能风险的比例，∈ (0, 1]
               风险已按 W_max = Σ_{k∈K_crit} w_k 归一化到 [0, 1]
               例如: 0.05 表示容忍最大可能加权漏检风险的5%
        lambda_init: λ初始值 (阈值参数)
        lambda_min: λ最小值
        lambda_max: λ最大值
        lambda_step: λ搜索步长
        calibration_ratio: 校准集比例 (从验证集分割)
        confidence_level: 置信水平 (1 - delta)
        threshold_strategy: 阈值策略
            - 'lagrangian': 拉格朗日对偶优化
              在全局风险约束下，通过对偶分解为各类独立求解最优阈值
              权重差异化由KKT条件自然推导，无需人为设定缩放规则
    """
    alpha: float = 0.005
    lambda_init: float = 0.5
    lambda_min: float = 0.0
    lambda_max: float = 1.0
    lambda_step: float = 0.001
    calibration_ratio: float = 0.5
    confidence_level: float = 0.95
    threshold_strategy: str = 'lagrangian'
    use_finite_sample_correction: bool = True
    
    def get_search_lambdas(self) -> List[float]:
        """生成λ搜索空间"""
        import numpy as np
        return list(np.arange(self.lambda_min, self.lambda_max + self.lambda_step, self.lambda_step))


@dataclass
class ModelConfig:
    """模型配置"""
    name: str = 'resnet18'
    pretrained: bool = True
    in_channels: int = 1
    num_classes: int = 8
    dropout_rate: float = 0.5
    img_size: int = 52


@dataclass
class TrainingConfig:
    """训练配置"""
    batch_size: int = 64
    num_epochs: int = 20
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    seed: int = 42
    device: str = 'auto'
    
    # 数据划分
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    
    # 损失函数
    use_focal_loss: bool = False
    focal_loss_gamma: float = 2.0
    
    # 保存路径
    save_dir: str = './checkpoints'
    results_dir: str = './results/legacy'


@dataclass 
class ProjectConfig:
    """
    项目总配置
    
    整合所有子配置，提供统一的配置接口
    """
    # 数据路径
    data_path: str = './data/wafermap_data.npz'
    # 子配置
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    crc: CRCConfig = field(default_factory=CRCConfig)
    
    # 缺陷类别定义
    # 用户应根据实际业务需求修改此配置
    defects: List[DefectConfig] = field(default_factory=lambda: [
        # 8类缺陷均为致命缺陷，全部参与CRC风险约束控制
        DefectConfig(name="Center", index=0, is_critical=True, weight=1.0),     # C2
        DefectConfig(name="Donut", index=1, is_critical=True, weight=1.0),      # C3
        DefectConfig(name="Edge-Loc", index=2, is_critical=True, weight=1.0),   # C4
        DefectConfig(name="Edge-Ring", index=3, is_critical=True, weight=1.0),  # C5
        DefectConfig(name="Loc", index=4, is_critical=True, weight=1.0),        # C6
        DefectConfig(name="Near-full", index=5, is_critical=True, weight=1.0),  # C7
        DefectConfig(name="Scratch", index=6, is_critical=True, weight=1.0),    # C8
        DefectConfig(name="Random", index=7, is_critical=True, weight=1.0),     # C9
    ])
    
    def get_critical_indices(self) -> List[int]:
        """获取致命缺陷的索引集合 K_crit"""
        return [d.index for d in self.defects if d.is_critical]
    
    def get_weights(self) -> Dict[int, float]:
        """获取所有缺陷的权重字典"""
        return {d.index: d.weight for d in self.defects}
    
    def get_critical_weights(self) -> Dict[int, float]:
        """获取致命缺陷的权重字典"""
        return {d.index: d.weight for d in self.defects if d.is_critical}
    
    def get_weight_tensor(self, device: Optional[TorchDevice] = None) -> torch.Tensor:
        """生成权重张量，用于向量化计算"""
        weights = torch.zeros(self.model.num_classes)
        for d in self.defects:
            weights[d.index] = d.weight
        if device:
            weights = weights.to(device)
        return weights
    
    def get_critical_mask(self, device: Optional[TorchDevice] = None) -> torch.Tensor:
        """生成致命缺陷掩码张量"""
        mask = torch.zeros(self.model.num_classes, dtype=torch.bool)
        for d in self.defects:
            if d.is_critical:
                mask[d.index] = True
        if device:
            mask = mask.to(device)
        return mask


def get_device(device_preference: str = 'auto') -> torch.device:
    """自动选择计算设备"""
    if device_preference == 'auto':
        if torch.cuda.is_available():
            device = 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'
    else:
        device = device_preference
    return torch.device(device)


def load_config_from_dict(config_dict: dict) -> ProjectConfig:
    """从字典加载配置"""
    model_cfg = ModelConfig(**config_dict.get('model', {}))
    training_cfg = TrainingConfig(**config_dict.get('training', {}))
    crc_cfg = CRCConfig(**config_dict.get('crc', {}))
    
    defects_data = config_dict.get('defects', [])
    defects = [DefectConfig(**d) for d in defects_data] if defects_data else None
    
    return ProjectConfig(
        data_path=config_dict.get('data_path', ProjectConfig.data_path),
        model=model_cfg,
        training=training_cfg,
        crc=crc_cfg,
        defects=defects if defects else ProjectConfig().defects
    )


# 默认配置实例
DEFAULT_CONFIG = ProjectConfig()


if __name__ == "__main__":
    # 测试配置
    config = ProjectConfig()
    print("=== 项目配置 ===")
    print(f"数据路径: {config.data_path}")
    print(f"模型: {config.model.name}")
    print(f"\n致命缺陷索引 K_crit: {config.get_critical_indices()}")
    print(f"缺陷权重: {config.get_weights()}")
    print(f"CRC风险预算 α: {config.crc.alpha}")
    print(f"权重张量: {config.get_weight_tensor()}")
    print(f"致命缺陷掩码: {config.get_critical_mask()}")
