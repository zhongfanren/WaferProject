"""
推理流水线 - 完整的CRC推理部署模块
将训练好的概率模型与CRC决策模块集成，形成可部署的推理流程
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, asdict

from wafer.config import ProjectConfig, get_device
from wafer.model import create_model
from wafer.crc import ConformalRiskController, CRCResult, create_crc_controller_from_config


@dataclass
class InferenceResult:
    """单个样本的推理结果"""
    predictions: np.ndarray  # 二值预测 (n_classes,)
    probabilities: np.ndarray  # 原始概率 (n_classes,)
    has_critical_defect: bool  # 是否存在致命缺陷
    critical_defects: List[str]  # 检测到的致命缺陷名称列表
    all_defects: List[str]  # 检测到的所有缺陷名称列表
    confidence_margins: np.ndarray  # 置信边际


@dataclass
class BatchInferenceResult:
    """批量推理结果"""
    predictions: np.ndarray  # (batch, n_classes)
    probabilities: np.ndarray  # (batch, n_classes)
    has_critical_defects: np.ndarray  # (batch,) bool
    num_samples: int
    num_critical_detected: int
    
    
class CRCInferencePipeline:
    """
    CRC推理流水线
    
    完整的推理流程:
    1. 加载训练好的模型
    2. 加载校准好的λ参数
    3. 对新样本进行预测，输出带统计保证的确定性标签
    """
    
    def __init__(
        self,
        config: ProjectConfig,
        model_path: Optional[str] = None,
        calibration_path: Optional[str] = None,
        device: Optional[torch.device] = None
    ):
        """
        初始化推理流水线
        
        Args:
            config: 项目配置
            model_path: 模型权重路径
            calibration_path: CRC校准参数路径
            device: 计算设备
        """
        self.config = config
        self.device = device or get_device(config.training.device)
        
        # 初始化模型
        self.model = create_model(
            model_name=config.model.name,
            in_channels=config.model.in_channels,
            num_classes=config.model.num_classes,
            pretrained=False,  # 推理时不需要预训练权重
            img_size=config.model.img_size
        )
        self.model.to(self.device)
        
        # 加载模型权重
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        
        # 初始化CRC控制器
        self.crc_controller = create_crc_controller_from_config(config)
        
        # 加载校准参数
        if calibration_path and os.path.exists(calibration_path):
            self.load_calibration(calibration_path)
        
        # 缺陷名称映射
        self.defect_names = {d.index: d.name for d in config.defects}
        self.critical_indices = set(config.get_critical_indices())
    
    def load_model(self, model_path: str):
        """加载模型权重"""
        checkpoint = torch.load(model_path, map_location=self.device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        self.model.eval()
        print(f"模型已加载: {model_path}")
    
    def save_calibration(self, save_path: str):
        """保存CRC校准参数（含类别特定阈值）"""
        if self.crc_controller.calibration_result is None:
            raise ValueError("尚未进行校准")
        
        r = self.crc_controller.calibration_result
        calibration_data = {
            'optimal_lambda': self.crc_controller.optimal_lambda,
            'alpha': self.crc_controller.alpha,
            'threshold_strategy': r.threshold_strategy,
            'use_finite_sample_correction': r.use_finite_sample_correction,
            'finite_sample_correction': r.finite_sample_correction,
            'adjusted_alpha': r.adjusted_alpha,
            'per_class_lambdas': r.per_class_lambdas,
            'per_class_risks': r.per_class_risks,
            'optimal_mu': r.optimal_mu,
            'calibration_result': {
                'optimal_lambda': r.optimal_lambda,
                'empirical_risk': r.empirical_risk,
                'risk_budget': r.risk_budget,
                'calibration_size': r.calibration_size,
                'threshold_strategy': r.threshold_strategy,
                'use_finite_sample_correction': r.use_finite_sample_correction,
                'finite_sample_correction': r.finite_sample_correction,
                'adjusted_alpha': r.adjusted_alpha
            }
        }
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w') as f:
            json.dump(calibration_data, f, indent=2,
                      default=lambda o: float(o) if hasattr(o, 'item') else str(o))
        print(f"校准参数已保存: {save_path}")
    
    def load_calibration(self, calibration_path: str):
        """加载CRC校准参数（含类别特定阈值）"""
        with open(calibration_path, 'r') as f:
            calibration_data = json.load(f)
        
        self.crc_controller.optimal_lambda = calibration_data['optimal_lambda']
        
        # 加载类别特定阈值
        per_class_lambdas = calibration_data.get('per_class_lambdas')
        if per_class_lambdas is not None:
            # JSON key是字符串，需要转为int
            self.crc_controller.per_class_lambdas = {
                int(k): v for k, v in per_class_lambdas.items()
            }
        
        result_data = calibration_data.get('calibration_result', {})
        
        # 恢复per_class_risks和optimal_mu
        per_class_risks = calibration_data.get('per_class_risks')
        if per_class_risks:
            per_class_risks = {int(k): v for k, v in per_class_risks.items()}
        optimal_mu = calibration_data.get('optimal_mu')
        
        self.crc_controller.calibration_result = CRCResult(
            optimal_lambda=result_data.get('optimal_lambda', calibration_data['optimal_lambda']),
            empirical_risk=result_data.get('empirical_risk', 0.0),
            risk_budget=result_data.get('risk_budget', self.crc_controller.alpha),
            calibration_size=result_data.get('calibration_size', 0),
            threshold_strategy=result_data.get('threshold_strategy', 'global'),
            per_class_lambdas=self.crc_controller.per_class_lambdas,
            per_class_risks=per_class_risks,
            optimal_mu=optimal_mu,
            use_finite_sample_correction=result_data.get(
                'use_finite_sample_correction',
                calibration_data.get('use_finite_sample_correction', True)
            ),
            finite_sample_correction=result_data.get(
                'finite_sample_correction',
                calibration_data.get('finite_sample_correction', 0.0)
            ),
            adjusted_alpha=result_data.get(
                'adjusted_alpha',
                calibration_data.get('adjusted_alpha', self.crc_controller.alpha)
            )
        )
        
        strategy = calibration_data.get('threshold_strategy', 'global')
        print(f"校准参数已加载 (策略: {strategy}): 主控λ={self.crc_controller.optimal_lambda:.4f}")
        if self.crc_controller.per_class_lambdas:
            for k, lam in sorted(self.crc_controller.per_class_lambdas.items()):
                crit = '★' if k in self.critical_indices else ' '
                print(f"  [{crit}] 类别{k} ({self.defect_names.get(k, '?')}): λ={lam:.4f}")
    
    def calibrate(
        self,
        calibration_loader: torch.utils.data.DataLoader,
        save_path: Optional[str] = None
    ) -> CRCResult:
        """
        使用校准集进行CRC校准
        
        Args:
            calibration_loader: 校准集数据加载器
            save_path: 可选的保存路径
        
        Returns:
            CRCResult
        """
        print("开始CRC校准...")
        
        # 提取概率和标签
        probs, labels = self._extract_predictions(calibration_loader)
        
        # 执行校准
        result = self.crc_controller.calibrate(probs, labels, return_history=True)
        
        print(f"校准完成 (策略: {result.threshold_strategy}):")
        print(f"  主控阈值 λ: {result.optimal_lambda:.4f}")
        print(f"  经验风险: {result.empirical_risk:.6f}")
        print(f"  风险预算 α: {result.risk_budget:.6f}")
        print(f"  校准集大小: {result.calibration_size}")
        if result.per_class_lambdas:
            print(f"  类别特定阈值:")
            for k, lam in sorted(result.per_class_lambdas.items()):
                crit = '★' if k in self.critical_indices else ' '
                name = self.defect_names.get(k, '?')
                risk_k = result.per_class_risks.get(k, 0) if result.per_class_risks else 0
                print(f"    [{crit}] {name}(类别{k}): λ={lam:.4f}, R_k={risk_k:.6f}")
        
        if save_path:
            self.save_calibration(save_path)
        
        return result
    
    @torch.no_grad()
    def _extract_predictions(
        self,
        dataloader: torch.utils.data.DataLoader
    ) -> Tuple[np.ndarray, np.ndarray]:
        """从数据加载器提取模型预测"""
        self.model.eval()
        all_probs = []
        all_labels = []
        
        for images, labels in dataloader:
            images = images.to(self.device)
            logits = self.model(images)
            probs = torch.sigmoid(logits).cpu().numpy()
            
            all_probs.append(probs)
            all_labels.append(labels.numpy())
        
        return np.vstack(all_probs), np.vstack(all_labels)
    
    @torch.no_grad()
    def predict_single(self, image: Union[np.ndarray, torch.Tensor]) -> InferenceResult:
        """
        对单个样本进行推理
        
        Args:
            image: 输入图像，shape (C, H, W) 或 (H, W)
        
        Returns:
            InferenceResult
        """
        self.model.eval()
        
        # 预处理
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).float()
        
        if image.dim() == 2:  # (H, W) -> (1, H, W)
            image = image.unsqueeze(0)
        if image.dim() == 3:  # (C, H, W) -> (1, C, H, W)
            image = image.unsqueeze(0)
        
        image = image.to(self.device)
        
        # 模型推理
        logits = self.model(image)
        probs = torch.sigmoid(logits).cpu().numpy()[0]
        
        # CRC决策
        preds, margins = self.crc_controller.predict_with_confidence(probs)
        
        # 解析结果
        detected_indices = np.where(preds == 1)[0]
        all_defects = [self.defect_names[i] for i in detected_indices]
        critical_defects = [self.defect_names[i] for i in detected_indices if i in self.critical_indices]
        
        return InferenceResult(
            predictions=preds,
            probabilities=probs,
            has_critical_defect=len(critical_defects) > 0,
            critical_defects=critical_defects,
            all_defects=all_defects,
            confidence_margins=margins
        )
    
    @torch.no_grad()
    def predict_batch(
        self,
        images: Union[np.ndarray, torch.Tensor]
    ) -> BatchInferenceResult:
        """
        批量推理
        
        Args:
            images: 批量图像，shape (N, C, H, W)
        
        Returns:
            BatchInferenceResult
        """
        self.model.eval()
        
        if isinstance(images, np.ndarray):
            images = torch.from_numpy(images).float()
        
        images = images.to(self.device)
        
        # 模型推理
        logits = self.model(images)
        probs = torch.sigmoid(logits).cpu().numpy()
        
        # CRC决策
        preds = self.crc_controller.predict(probs)
        
        # 检测致命缺陷
        critical_mask = np.array([i in self.critical_indices for i in range(self.config.model.num_classes)])
        has_critical = (preds[:, critical_mask] == 1).any(axis=1)
        
        return BatchInferenceResult(
            predictions=preds,
            probabilities=probs,
            has_critical_defects=has_critical,
            num_samples=len(preds),
            num_critical_detected=has_critical.sum()
        )
    
    @torch.no_grad()
    def predict_dataloader(
        self,
        dataloader: torch.utils.data.DataLoader
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        对整个数据加载器进行推理
        
        Returns:
            (predictions, probabilities, labels)
        """
        self.model.eval()
        all_preds = []
        all_probs = []
        all_labels = []
        
        for images, labels in dataloader:
            images = images.to(self.device)
            logits = self.model(images)
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = self.crc_controller.predict(probs)
            
            all_preds.append(preds)
            all_probs.append(probs)
            all_labels.append(labels.numpy())
        
        return np.vstack(all_preds), np.vstack(all_probs), np.vstack(all_labels)
    
    def evaluate(
        self,
        dataloader: torch.utils.data.DataLoader
    ) -> Dict:
        """
        评估模型性能，特别关注CRC风险控制效果
        
        Returns:
            评估指标字典
        """
        preds, probs, labels = self.predict_dataloader(dataloader)
        n_samples = len(labels)
        
        # 计算加权漏检风险
        # 使用类别特定阈值向量或全局阈值
        try:
            threshold = self.crc_controller.get_threshold_vector()
        except ValueError:
            threshold = 0.5
        weighted_fnr = self.crc_controller.compute_weighted_fnr(
            probs, labels, threshold
        )
        
        # 计算各类别指标（所有缺陷均为致命缺陷，全部参与统计）
        critical_indices = list(self.critical_indices)
        
        # 缺陷漏检统计
        critical_fn = 0
        critical_tp = 0
        critical_fp = 0
        critical_tn = 0
        for idx in critical_indices:
            fn = ((labels[:, idx] == 1) & (preds[:, idx] == 0)).sum()
            tp = ((labels[:, idx] == 1) & (preds[:, idx] == 1)).sum()
            fp = ((labels[:, idx] == 0) & (preds[:, idx] == 1)).sum()
            tn = ((labels[:, idx] == 0) & (preds[:, idx] == 0)).sum()
            critical_fn += fn
            critical_tp += tp
            critical_fp += fp
            critical_tn += tn
        
        results = {
            'num_samples': n_samples,
            'optimal_lambda': self.crc_controller.optimal_lambda,
            'threshold_strategy': self.crc_controller.threshold_strategy,
            'per_class_lambdas': self.crc_controller.per_class_lambdas,
            'risk_budget_alpha': self.crc_controller.alpha,
            'empirical_weighted_fnr': float(weighted_fnr),
            'risk_satisfied': bool(weighted_fnr <= self.crc_controller.alpha),
            'critical_defects': {
                'total_positives': int(critical_tp + critical_fn),
                'true_positives': int(critical_tp),
                'false_negatives': int(critical_fn),
                'false_positives': int(critical_fp),
                'recall': critical_tp / (critical_tp + critical_fn) if (critical_tp + critical_fn) > 0 else 1.0,
                'precision': critical_tp / (critical_tp + critical_fp) if (critical_tp + critical_fp) > 0 else 1.0,
            },
        }
        
        return results
    
    def print_status(self):
        """打印流水线状态"""
        print("\n" + "="*60)
        print("CRC推理流水线状态")
        print("="*60)
        print(f"模型: {self.config.model.name}")
        print(f"设备: {self.device}")
        print(f"类别数: {self.config.model.num_classes}")
        print(f"致命缺陷: {[self.defect_names[i] for i in self.critical_indices]}")
        
        if self.crc_controller.optimal_lambda is not None:
            print(f"\n校准状态: ✓ 已校准 (策略: {self.crc_controller.threshold_strategy})")
            print(f"  主控阈值 λ: {self.crc_controller.optimal_lambda:.4f}")
            print(f"  风险预算 α: {self.crc_controller.alpha:.6f}")
            if self.crc_controller.calibration_result:
                print(f"  经验风险: {self.crc_controller.calibration_result.empirical_risk:.6f}")
            if self.crc_controller.per_class_lambdas:
                print(f"  类别特定阈值:")
                for k, lam in sorted(self.crc_controller.per_class_lambdas.items()):
                    crit = '★' if k in self.critical_indices else ' '
                    name = self.defect_names.get(k, '?')
                    print(f"    [{crit}] {name}(类别{k}): λ={lam:.4f}")
        else:
            print(f"\n校准状态: ✗ 未校准")
        print("="*60)


def load_pipeline(
    config_or_path: Union[ProjectConfig, str],
    model_path: str,
    calibration_path: Optional[str] = None
) -> CRCInferencePipeline:
    """
    快速加载推理流水线
    
    Args:
        config_or_path: ProjectConfig对象或配置文件路径
        model_path: 模型权重路径
        calibration_path: CRC校准参数路径
    
    Returns:
        CRCInferencePipeline
    """
    if isinstance(config_or_path, str):
        with open(config_or_path, 'r') as f:
            from wafer.config import load_config_from_dict
            config = load_config_from_dict(json.load(f))
    else:
        config = config_or_path
    
    pipeline = CRCInferencePipeline(
        config=config,
        model_path=model_path,
        calibration_path=calibration_path
    )
    
    return pipeline


if __name__ == "__main__":
    # 测试推理流水线
    from wafer.config import ProjectConfig
    
    print("=== 推理流水线测试 ===")
    
    config = ProjectConfig()
    pipeline = CRCInferencePipeline(config)
    
    # 手动设置一个λ用于测试（实际使用时需要先校准）
    pipeline.crc_controller.optimal_lambda = 0.3
    
    # 模拟输入
    test_image = torch.randn(1, 52, 52)
    
    # 单样本推理
    result = pipeline.predict_single(test_image)
    print(f"\n单样本推理结果:")
    print(f"  预测标签: {result.predictions}")
    print(f"  概率: {result.probabilities.round(3)}")
    print(f"  存在致命缺陷: {result.has_critical_defect}")
    print(f"  检测到的缺陷: {result.all_defects}")
    
    pipeline.print_status()
