"""
训练脚本 - 基于Conformal Risk Control的芯片多缺陷检测
支持多标签分类模型训练和CRC校准
"""

import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, average_precision_score
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from wafer.config import ProjectConfig, get_device
from wafer.dataset import WaferMapDataset
from wafer.model import create_model, FocalLossMultiLabel, count_parameters
from wafer.crc import create_crc_controller_from_config
from wafer.inference import CRCInferencePipeline


def set_seed(seed: int):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_data(config: ProjectConfig):
    """加载并预处理数据"""
    print("=" * 60)
    print("加载数据...")
    print("=" * 60)
    
    data = np.load(config.data_path)
    keys = list(data.keys())
    
    X = data[keys[0]]
    y = data[keys[1]]
    
    print(f"原始数据 - X: {X.shape}, y: {y.shape}")
    
    # 归一化
    if X.max() > 1:
        X = X.astype(np.float32) / X.max()
    else:
        X = X.astype(np.float32)
    
    # 确保维度正确
    if X.ndim == 4 and X.shape[-1] == 1:
        X = X.squeeze(-1)
    
    # 判断是否多标签
    multi_label = y.ndim == 2
    num_classes = y.shape[1] if multi_label else len(np.unique(y))
    
    print(f"多标签分类: {multi_label}")
    print(f"类别数: {num_classes}")
    
    if multi_label:
        print(f"各类正样本数: {y.sum(axis=0).astype(int)}")
    
    return X, y, multi_label, num_classes


def create_data_splits(X, y, config: ProjectConfig, multi_label: bool):
    """
    创建数据集划分
    
    划分策略:
    - 训练集: 用于模型训练
    - 验证集: 用于早停和模型选择
    - 校准集: 用于CRC校准（从验证集分割）
    - 测试集: 用于最终评估
    """
    # 第一次划分: 训练 vs (验证+测试)
    val_test_ratio = config.training.val_ratio + config.training.test_ratio
    
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, 
        test_size=val_test_ratio, 
        random_state=config.training.seed
    )
    
    # 第二次划分: 验证 vs 测试
    val_ratio_of_temp = config.training.val_ratio / val_test_ratio
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=(1 - val_ratio_of_temp),
        random_state=config.training.seed
    )
    
    # 第三次划分: 从验证集分割校准集
    cal_ratio = config.crc.calibration_ratio
    X_val_final, X_cal, y_val_final, y_cal = train_test_split(
        X_val, y_val,
        test_size=cal_ratio,
        random_state=config.training.seed
    )
    
    print(f"\n数据集划分:")
    print(f"  训练集: {len(X_train)}")
    print(f"  验证集: {len(X_val_final)}")
    print(f"  校准集: {len(X_cal)} (用于CRC)")
    print(f"  测试集: {len(X_test)}")
    
    # 创建Dataset
    train_dataset = WaferMapDataset(X_train, y_train, multi_label=multi_label)
    val_dataset = WaferMapDataset(X_val_final, y_val_final, multi_label=multi_label)
    cal_dataset = WaferMapDataset(X_cal, y_cal, multi_label=multi_label)
    test_dataset = WaferMapDataset(X_test, y_test, multi_label=multi_label)
    
    return train_dataset, val_dataset, cal_dataset, test_dataset


def train_epoch(model, dataloader, criterion, optimizer, device, multi_label: bool):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        if multi_label:
            preds = (torch.sigmoid(outputs) > 0.5).float()
        else:
            preds = outputs.argmax(dim=1)
        
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels) if multi_label else np.concatenate(all_labels)
    
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    
    return avg_loss, f1


@torch.no_grad()
def evaluate(model, dataloader, criterion, device, multi_label: bool):
    """评估模型"""
    model.eval()
    total_loss = 0
    all_preds = []
    all_probs = []
    all_labels = []
    
    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)
        
        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item()
        
        if multi_label:
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()
        else:
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)
        
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    all_preds = np.vstack(all_preds) if multi_label else np.concatenate(all_preds)
    all_probs = np.vstack(all_probs)
    all_labels = np.vstack(all_labels) if multi_label else np.concatenate(all_labels)
    
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    
    if multi_label:
        try:
            ap = average_precision_score(all_labels, all_probs, average='macro')
        except Exception:
            ap = 0.0
    else:
        ap = 0.0
    
    return avg_loss, f1, ap, all_probs, all_labels


def train(config: ProjectConfig):
    """
    完整训练流程
    
    1. 加载数据
    2. 创建模型
    3. 训练模型
    4. CRC校准
    5. 测试评估
    """
    set_seed(config.training.seed)
    device = get_device(config.training.device)
    
    # 1. 加载数据
    X, y, multi_label, num_classes = load_data(config)
    config.model.num_classes = num_classes

    # # 1.5 根据训练集样本量自动更新 CRC 漏检权重（样本越少 → 权重越高）
    # # 公式: w_k = (n_mean / (n_k + eps)) ^ beta，再归一化使最小值为 1.0
    # if multi_label and len(config.defects) == num_classes:
    #     beta = 1.0          # 调节强度: 0.5=偏弱, 1.0=标准, 2.0=偏强
    #     eps  = 1.0          # 防止除零
    #     class_counts = y.sum(axis=0).astype(float)          # 每类正样本数
    #     n_mean = class_counts.mean()
    #     raw_weights = (n_mean / (class_counts + eps)) ** beta
    #     raw_weights = raw_weights / raw_weights.min()       # 最小权重归一化为 1.0

    #     print("\n=== 基于样本量自动计算 CRC 漏检权重 ===")
    #     for defect in config.defects:
    #         old_w = defect.weight
    #         defect.weight = float(round(raw_weights[defect.index], 4))
    #         print(f"  {defect.name:<12} 正样本数: {int(class_counts[defect.index]):>6}  "
    #               f"权重: {old_w:.2f} → {defect.weight:.4f}")
    #     print("=" * 45)

    # 2. 创建数据集
    train_dataset, val_dataset, cal_dataset, test_dataset = create_data_splits(
        X, y, config, multi_label
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.training.batch_size, 
        shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config.training.batch_size
    )
    cal_loader = DataLoader(
        cal_dataset, 
        batch_size=config.training.batch_size
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=config.training.batch_size
    )
    
    # 3. 创建模型
    print(f"\n创建模型: {config.model.name}")
    model = create_model(
        model_name=config.model.name,
        in_channels=config.model.in_channels,
        num_classes=num_classes,
        pretrained=config.model.pretrained,
        img_size=config.model.img_size,
        dropout_rate=config.model.dropout_rate
    )
    model = model.to(device)
    print(f"模型参数: {count_parameters(model):,}")
    
    # 4. 损失函数和优化器
    if multi_label:
        if config.training.use_focal_loss:
            criterion = FocalLossMultiLabel(gamma=config.training.focal_loss_gamma)
        else:
            criterion = nn.BCEWithLogitsLoss()
    else:
        criterion = nn.CrossEntropyLoss()
    
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay
    )
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3
    )
    
    # 5. 训练循环
    print(f"\n开始训练 (epochs={config.training.num_epochs})")
    print("-" * 60)
    
    best_f1 = 0
    best_epoch = 0
    os.makedirs(config.training.save_dir, exist_ok=True)
    model_save_path = os.path.join(
        config.training.save_dir, 
        f"{config.model.name}_best_model.pt"
    )
    
    for epoch in range(1, config.training.num_epochs + 1):
        train_loss, train_f1 = train_epoch(
            model, train_loader, criterion, optimizer, device, multi_label
        )
        
        val_loss, val_f1, val_ap, _, _ = evaluate(
            model, val_loader, criterion, device, multi_label
        )
        
        scheduler.step(val_f1)
        
        print(f"Epoch {epoch:3d} | "
              f"Train Loss: {train_loss:.4f} F1: {train_f1:.4f} | "
              f"Val Loss: {val_loss:.4f} F1: {val_f1:.4f} AP: {val_ap:.4f}")
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
                'config': {
                    'model_name': config.model.name,
                    'num_classes': num_classes,
                    'multi_label': multi_label
                }
            }, model_save_path)
    
    print("-" * 60)
    print(f"最佳模型: Epoch {best_epoch}, Val F1: {best_f1:.4f}")
    print(f"模型已保存: {model_save_path}")
    
    # 6. 加载最佳模型
    checkpoint = torch.load(model_save_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # 7. CRC校准
    print("\n" + "=" * 60)
    print("CRC校准")
    print("=" * 60)
    
    pipeline = CRCInferencePipeline(config, device=device)
    pipeline.model = model  # 使用训练好的模型
    
    cal_result = pipeline.calibrate(
        cal_loader,
        save_path=os.path.join(config.training.save_dir, f"{config.model.name}_crc_calibration.json")
    )
    
    # 8. 测试集评估
    print("\n" + "=" * 60)
    print("测试集评估")
    print("=" * 60)
    
    eval_results = pipeline.evaluate(test_loader)
    
    print(f"\n测试结果:")
    print(f"  样本数: {eval_results['num_samples']}")
    print(f"  阈值策略: {cal_result.threshold_strategy}")
    print(f"  主控阈值 λ: {eval_results['optimal_lambda']:.4f}")
    if cal_result.per_class_lambdas:
        print(f"  类别特定阈值:")
        for k, lam in sorted(cal_result.per_class_lambdas.items()):
            crit = "★" if k in config.get_critical_indices() else " "
            print(f"    [{crit}] 类别{k}: λ={lam:.4f}")
    print(f"  风险预算 α: {eval_results['risk_budget_alpha']:.6f}")
    print(f"  实际加权漏检风险: {eval_results['empirical_weighted_fnr']:.6f}")
    print(f"  风险约束满足: {'✓' if eval_results['risk_satisfied'] else '✗'}")
    
    print(f"\n  致命缺陷统计:")
    cr = eval_results['critical_defects']
    print(f"    真阳性: {cr['true_positives']}")
    print(f"    假阴性(漏检): {cr['false_negatives']}")
    print(f"    假阳性(误报): {cr['false_positives']}")
    print(f"    召回率: {cr['recall']:.4f}")
    print(f"    精确率: {cr['precision']:.4f}")
    
    # 9. 保存结果
    os.makedirs(config.training.results_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = os.path.join(
        config.training.results_dir, 
        f"training_results_{timestamp}.json"
    )
    
    results = {
        'timestamp': timestamp,
        'model_name': config.model.name,
        'training': {
            'best_epoch': best_epoch,
            'best_val_f1': best_f1,
            'num_epochs': config.training.num_epochs
        },
        'crc': {
            'alpha': config.crc.alpha,
            'threshold_strategy': config.crc.threshold_strategy,
            'optimal_lambda': cal_result.optimal_lambda,
            'per_class_lambdas': cal_result.per_class_lambdas,
            'per_class_risks': cal_result.per_class_risks,
            'calibration_risk': cal_result.empirical_risk,
            'calibration_size': cal_result.calibration_size
        },
        'test_results': eval_results
    }
    
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n结果已保存: {results_path}")
    
    pipeline.print_status()
    
    return model, pipeline, results


if __name__ == "__main__":
    # 使用默认配置训练
    config = ProjectConfig()
    
    # 可根据需要修改配置
    config.training.num_epochs = 20
    # config.crc.alpha 使用 config.py 中的默认值 
    
    model, pipeline, results = train(config)
