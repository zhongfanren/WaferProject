"""
校准策略对照实验
对比不同的 CRC 校准策略，包括:

A. 有限样本校正方法对比（固定划分）
    1. 无校正: α_eff = α
    2. 1/(n+1) 校正 (原始 CRC, Angelopoulos et al. 2024):
        θ^ = inf{θ : (1/(n+1)) Σ l(x_i,y_i;θ) ≤ α - 1/(n+1)}
        等效于 α_eff = α - 1/(n+1)
    3. Hoeffding 校正: α_eff = α - sqrt(log(1/δ) / (2n))
    4. CLT 校正 (本文): α_eff = α - z_{1-δ} * sqrt(α(1-α)/n)

B. 校准集划分方式对比
    1. 固定划分 (Split): val 集的一半用于校准
    2. K-fold 交叉校准 (refit-based CV+风格):
        将原校准集分为 K 折，每折重新训练 backbone，
        再用留出折做 CRC 校准，并聚合测试时的折内校准预测
    3. 不同校准集比例: 25%, 50%, 75% of val set

实验 A/C 复用已训练好的模型，实验 B 使用每折重训的 refit-based CV+ 方案。
"""

import os
import json
import argparse
from copy import deepcopy
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import ConcatDataset, DataLoader, Subset

from wafer.config import ProjectConfig, get_device
from wafer.model import FocalLossMultiLabel, create_model
from wafer.train import create_data_splits, evaluate, load_data, set_seed, train_epoch
from wafer.crc import ConformalRiskController, CRCResult, create_crc_controller_from_config


# =========================================================================
# A. 不同有限样本校正方法的实现
# =========================================================================

def compute_correction_none(alpha: float, n: int, delta: float = 0.05) -> float:
    """无校正"""
    return 0.0


def compute_correction_crc_original(alpha: float, n: int, delta: float = 0.05) -> float:
    """原始 CRC 的 1/(n+1) 校正 (Angelopoulos et al. 2024)
    
    原始公式: θ^ = inf{θ : 1/(n+1) Σ_{i=1}^n l_i(θ) ≤ α - 1/(n+1)}
    这等效于在 n 个样本上做经验风险 ≤ α - 1/(n+1)
    """
    return 1.0 / (n + 1)


def compute_correction_hoeffding(alpha: float, n: int, delta: float = 0.05) -> float:
    """Hoeffding 校正: sqrt(log(1/δ) / (2n))"""
    return np.sqrt(np.log(1.0 / delta) / (2 * n))


def compute_correction_clt(alpha: float, n: int, delta: float = 0.05) -> float:
    """CLT 校正 (本文): z_{1-δ} * sqrt(α(1-α)/n)"""
    z = 1.6449  # norm.ppf(0.95) for δ=0.05
    return z * np.sqrt(alpha * (1.0 - alpha) / n)


CORRECTION_METHODS = {
    "none": compute_correction_none,
    "crc_original_1/(n+1)": compute_correction_crc_original,
    "hoeffding": compute_correction_hoeffding,
    "clt": compute_correction_clt,
}


# =========================================================================
# 核心评估函数
# =========================================================================

def calibrate_with_custom_correction(
    config: ProjectConfig,
    probs: np.ndarray,
    labels: np.ndarray,
    correction_fn,
) -> Tuple[CRCResult, float, float]:
    """使用自定义校正函数进行校准

    Returns:
        (result, correction_value, adjusted_alpha)
    """
    n = probs.shape[0]
    alpha = config.crc.alpha
    delta = 1.0 - config.crc.confidence_level

    correction = correction_fn(alpha, n, delta)
    adjusted_alpha = max(alpha - correction, 0.0)

    # 创建一个不带内置校正的 controller，手动设置 adjusted_alpha
    ctrl = create_crc_controller_from_config(config)
    ctrl.use_finite_sample_correction = False
    # 临时修改 alpha 为 adjusted_alpha，让内部按这个值校准
    original_alpha = ctrl.alpha
    ctrl.alpha = adjusted_alpha

    result = ctrl.calibrate(probs, labels)

    # 恢复并记录真实信息
    result.risk_budget = original_alpha
    result.use_finite_sample_correction = True
    result.finite_sample_correction = correction
    result.adjusted_alpha = adjusted_alpha

    return result, correction, adjusted_alpha


def evaluate_on_test(
    config: ProjectConfig,
    ctrl: ConformalRiskController,
    test_probs: np.ndarray,
    test_labels: np.ndarray,
    cal_result: CRCResult,
) -> Dict[str, Any]:
    """在测试集上评估校准结果"""
    per_class_lambdas = require_per_class_lambdas(cal_result)
    threshold_vec = np.array([
        per_class_lambdas[k]
        for k in range(config.model.num_classes)
    ])

    preds = (test_probs >= threshold_vec[np.newaxis, :]).astype(float)

    return evaluate_predictions(config, preds, test_labels, ctrl=ctrl)


def evaluate_predictions(
    config: ProjectConfig,
    preds: np.ndarray,
    test_labels: np.ndarray,
    ctrl: Optional[ConformalRiskController] = None,
) -> Dict[str, Any]:
    """基于已经聚合好的二值预测评估总体与逐缺陷指标。"""
    n_test = test_labels.shape[0]
    defect_names = {defect.index: defect.name for defect in config.defects}

    if ctrl is None:
        critical_indices = config.get_critical_indices()
        weights = config.get_critical_weights()
        w_max = sum(weights.values()) or 1.0
        false_negatives = (test_labels == 1) & (preds == 0)
        weighted_fn = np.zeros_like(false_negatives, dtype=float)
        for idx in critical_indices:
            weighted_fn[:, idx] = false_negatives[:, idx] * weights[idx]
        risk = weighted_fn.sum() / (n_test * w_max)
        per_class_risks = {
            idx: float(weighted_fn[:, idx].sum() / (n_test * w_max))
            for idx in critical_indices
        }
    else:
        threshold = np.full(config.model.num_classes, 0.5, dtype=float)
        risk = ctrl.compute_weighted_fnr(preds, test_labels, threshold)
        per_class_risks = ctrl.compute_per_class_risks(preds, test_labels, threshold)

    per_class_metrics = {}
    for class_index in range(config.model.num_classes):
        tp_class = int(((test_labels[:, class_index] == 1) & (preds[:, class_index] == 1)).sum())
        fn_class = int(((test_labels[:, class_index] == 1) & (preds[:, class_index] == 0)).sum())
        fp_class = int(((test_labels[:, class_index] == 0) & (preds[:, class_index] == 1)).sum())
        tn_class = int(((test_labels[:, class_index] == 0) & (preds[:, class_index] == 0)).sum())
        support = tp_class + fn_class
        recall_class = tp_class / support if support > 0 else 0.0
        precision_class = tp_class / (tp_class + fp_class) if (tp_class + fp_class) > 0 else 0.0
        fnr_class = fn_class / support if support > 0 else 0.0
        fpr_class = fp_class / (fp_class + tn_class) if (fp_class + tn_class) > 0 else 0.0
        per_class_metrics[str(class_index)] = {
            "name": defect_names.get(class_index, f"class_{class_index}"),
            "support": int(support),
            "true_positives": int(tp_class),
            "false_negatives": int(fn_class),
            "false_positives": int(fp_class),
            "true_negatives": int(tn_class),
            "recall": float(recall_class),
            "precision": float(precision_class),
            "fnr": float(fnr_class),
            "fpr": float(fpr_class),
            "risk_contribution": float(per_class_risks.get(class_index, 0.0)),
        }

    # 致命缺陷统计
    critical_indices = config.get_critical_indices()
    tp = fp = fn = tn = 0
    for idx in critical_indices:
        tp += int(((test_labels[:, idx] == 1) & (preds[:, idx] == 1)).sum())
        fn += int(((test_labels[:, idx] == 1) & (preds[:, idx] == 0)).sum())
        fp += int(((test_labels[:, idx] == 0) & (preds[:, idx] == 1)).sum())
        tn += int(((test_labels[:, idx] == 0) & (preds[:, idx] == 0)).sum())

    total_pos = tp + fn
    recall = tp / total_pos if total_pos > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    # 晶圆个数单位: 只要晶圆被判断有一个正标签及以上，就记一个数
    critical_preds = preds[:, critical_indices]
    n_wafers_with_positive = int((critical_preds.sum(axis=1) > 0).sum())

    return {
        "num_samples": n_test,
        "empirical_risk": float(risk),
        "risk_budget_alpha": float(config.crc.alpha),
        "risk_satisfied": bool(risk <= config.crc.alpha),
        "critical_defects": {
            "total_positives": total_pos,
            "true_positives": tp,
            "false_negatives": fn,
            "false_positives": fp,
            "recall": recall,
            "precision": precision,
            "predicted_labels_per_wafer": float(n_wafers_with_positive / n_test),
        },
        "per_class_metrics": per_class_metrics,
        "per_class_risk_contribution": {
            str(class_index): float(risk_value)
            for class_index, risk_value in per_class_risks.items()
        },
    }


def require_per_class_lambdas(result: CRCResult) -> Dict[int, float]:
    """收紧 CRCResult 中的 per_class_lambdas 可空类型"""
    if result.per_class_lambdas is None:
        raise ValueError("CRC calibration did not produce per-class lambdas.")
    return result.per_class_lambdas


# =========================================================================
# 实验 A: 有限样本校正方法对比
# =========================================================================

def run_correction_comparison(
    config: ProjectConfig,
    cal_probs: np.ndarray,
    cal_labels: np.ndarray,
    test_probs: np.ndarray,
    test_labels: np.ndarray,
    seed: int,
) -> List[Dict[str, Any]]:
    """对比不同有限样本校正方法"""
    results = []
    for method_name, correction_fn in CORRECTION_METHODS.items():
        cal_result, correction, adj_alpha = calibrate_with_custom_correction(
            config, cal_probs, cal_labels, correction_fn
        )

        ctrl = create_crc_controller_from_config(config)
        ctrl.per_class_lambdas = cal_result.per_class_lambdas
        ctrl.optimal_lambda = cal_result.optimal_lambda

        test_eval = evaluate_on_test(config, ctrl, test_probs, test_labels, cal_result)

        results.append({
            "correction_method": method_name,
            "seed": seed,
            "alpha": float(config.crc.alpha),
            "correction_value": float(correction),
            "adjusted_alpha": float(adj_alpha),
            "cal_size": cal_probs.shape[0],
            "calibration": {
                "empirical_risk": float(cal_result.empirical_risk),
                "optimal_mu": float(cal_result.optimal_mu) if cal_result.optimal_mu else None,
                "per_class_lambdas": {
                    str(k): float(v)
                    for k, v in require_per_class_lambdas(cal_result).items()
                },
            },
            "test": test_eval,
        })
    return results


def extract_probabilities(
    model: torch.nn.Module,
    dataset,
    batch_size: int,
    device: torch.device,
    multi_label: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """从数据集提取预测概率与标签"""
    loader = DataLoader(dataset, batch_size=batch_size)
    all_probs, all_labels = [], []

    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            if multi_label:
                probs = torch.sigmoid(outputs)
            else:
                probs = torch.softmax(outputs, dim=1)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    labels_array = np.vstack(all_labels) if multi_label else np.concatenate(all_labels)
    return np.vstack(all_probs), labels_array


def create_loss_function(config: ProjectConfig, multi_label: bool) -> nn.Module:
    """创建与 wafer/train.py 一致的损失函数"""
    if multi_label:
        if config.training.use_focal_loss:
            return FocalLossMultiLabel(gamma=config.training.focal_loss_gamma)
        return nn.BCEWithLogitsLoss()
    return nn.CrossEntropyLoss()


def train_model_for_cv_fold(
    config: ProjectConfig,
    train_dataset,
    val_dataset,
    num_classes: int,
    multi_label: bool,
    device: torch.device,
    fold_seed: int,
) -> Tuple[torch.nn.Module, Dict[str, float]]:
    """为单个交叉校准折重新训练 backbone，并返回最佳模型"""
    set_seed(fold_seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
    )

    model = create_model(
        model_name=config.model.name,
        in_channels=config.model.in_channels,
        num_classes=num_classes,
        pretrained=config.model.pretrained,
        img_size=config.model.img_size,
        dropout_rate=config.model.dropout_rate,
    ).to(device)

    criterion = create_loss_function(config, multi_label)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    best_f1 = -1.0
    best_epoch = 0
    best_state_dict = deepcopy(model.state_dict())

    for epoch in range(1, config.training.num_epochs + 1):
        train_epoch(model, train_loader, criterion, optimizer, device, multi_label)
        _, val_f1, _, _, _ = evaluate(model, val_loader, criterion, device, multi_label)
        scheduler.step(val_f1)

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            best_state_dict = deepcopy(model.state_dict())

    model.load_state_dict(best_state_dict)
    model.eval()

    return model, {
        "best_epoch": float(best_epoch),
        "best_val_f1": float(best_f1),
    }


# =========================================================================
# 实验 B: K-fold 交叉校准 (CV+ 风格)
# =========================================================================

def run_kfold_cross_calibration(
    config: ProjectConfig,
    train_dataset,
    val_dataset,
    cal_dataset,
    test_dataset,
    test_labels: np.ndarray,
    multi_label: bool,
    device: torch.device,
    k_folds: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """真正的 refit-based K-fold 交叉校准。

    将原校准集分为 K 折。对每折 k:
    - 用原训练集 + 其余 K-1 折重新训练 backbone
    - 用留出折做 CRC-CLT 校准，得到该折阈值
    - 在测试集上生成该折的校准预测

    最终在测试阶段聚合各折的校准预测，而不是聚合不同模型的阈值。
    """
    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(cal_dataset))
    fold_indices = [fold.astype(int) for fold in np.array_split(indices, k_folds)]

    fold_summaries = []
    fold_predictions = []

    for fold_id, holdout_idx in enumerate(fold_indices):
        train_idx = np.concatenate([
            fold for idx, fold in enumerate(fold_indices) if idx != fold_id
        ]) if k_folds > 1 else np.array([], dtype=int)

        fold_train_dataset = ConcatDataset([
            train_dataset,
            Subset(cal_dataset, train_idx.tolist()),
        ]) if len(train_idx) > 0 else train_dataset
        fold_cal_dataset = Subset(cal_dataset, holdout_idx.tolist())

        fold_seed = seed * 100 + fold_id
        print(
            f"    [Fold {fold_id + 1}/{k_folds}] retrain on {len(fold_train_dataset)} samples, "
            f"calibrate on {len(fold_cal_dataset)} samples"
        )

        fold_model, train_summary = train_model_for_cv_fold(
            config,
            fold_train_dataset,
            val_dataset,
            config.model.num_classes,
            multi_label,
            device,
            fold_seed,
        )

        cal_probs, cal_labels = extract_probabilities(
            fold_model,
            fold_cal_dataset,
            config.training.batch_size,
            device,
            multi_label,
        )
        test_probs, _ = extract_probabilities(
            fold_model,
            test_dataset,
            config.training.batch_size,
            device,
            multi_label,
        )

        cal_result, correction, adj_alpha = calibrate_with_custom_correction(
            config, cal_probs, cal_labels, compute_correction_clt
        )
        per_class_lambdas = require_per_class_lambdas(cal_result)
        threshold_vec = np.array([
            per_class_lambdas[c]
            for c in range(config.model.num_classes)
        ])
        fold_preds = (test_probs >= threshold_vec[np.newaxis, :]).astype(float)

        fold_predictions.append(fold_preds)
        fold_summaries.append({
            "fold": fold_id,
            "train_size": len(fold_train_dataset),
            "cal_size": len(fold_cal_dataset),
            "correction_value": float(correction),
            "adjusted_alpha": float(adj_alpha),
            "calibration_risk": float(cal_result.empirical_risk),
            "best_epoch": int(train_summary["best_epoch"]),
            "best_val_f1": float(train_summary["best_val_f1"]),
            "per_class_lambdas": {
                str(k): float(v) for k, v in per_class_lambdas.items()
            },
        })

    stacked_preds = np.stack(fold_predictions, axis=0)

    agg_results = {}
    for agg_name, agg_preds in [
        ("union_positive", (stacked_preds.max(axis=0) > 0).astype(float)),
        ("majority_vote", (stacked_preds.mean(axis=0) >= 0.5).astype(float)),
        ("intersection_positive", (stacked_preds.min(axis=0) > 0).astype(float)),
    ]:
        test_eval = evaluate_predictions(config, agg_preds, test_labels)
        agg_results[agg_name] = {
            "mean_positive_rate": float(agg_preds.mean()),
            "test": test_eval,
        }

    return {
        "method": f"{k_folds}-fold_refit_cv_plus",
        "k_folds": k_folds,
        "seed": seed,
        "total_cal_size": len(cal_dataset),
        "folds": fold_summaries,
        "aggregation_results": agg_results,
    }


# =========================================================================
# 实验 C: 校准集大小敏感性分析
# =========================================================================

def run_calsize_sensitivity(
    config: ProjectConfig,
    full_cal_probs: np.ndarray,
    full_cal_labels: np.ndarray,
    test_probs: np.ndarray,
    test_labels: np.ndarray,
    cal_fractions: Optional[List[float]] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """不同校准集大小下的表现"""
    if cal_fractions is None:
        cal_fractions = [0.1, 0.25, 0.5, 0.75, 1.0]

    rng = np.random.RandomState(seed)
    n_full = full_cal_probs.shape[0]
    shuffled_idx = rng.permutation(n_full)

    results = []
    for frac in cal_fractions:
        n_cal = max(int(n_full * frac), 10)
        cal_idx = shuffled_idx[:n_cal]
        cal_probs = full_cal_probs[cal_idx]
        cal_labels = full_cal_labels[cal_idx]

        # 使用 CLT 校正
        cal_result, correction, adj_alpha = calibrate_with_custom_correction(
            config, cal_probs, cal_labels, compute_correction_clt
        )

        ctrl = create_crc_controller_from_config(config)
        ctrl.per_class_lambdas = cal_result.per_class_lambdas
        ctrl.optimal_lambda = cal_result.optimal_lambda
        test_eval = evaluate_on_test(config, ctrl, test_probs, test_labels, cal_result)

        results.append({
            "cal_fraction": frac,
            "cal_size": n_cal,
            "seed": seed,
            "correction_value": float(correction),
            "adjusted_alpha": float(adj_alpha),
            "cal_empirical_risk": float(cal_result.empirical_risk),
            "per_class_lambdas": {
                str(k): float(v)
                for k, v in require_per_class_lambdas(cal_result).items()
            },
            "test": test_eval,
        })

    return results


# =========================================================================
# 主函数
# =========================================================================

def load_model_and_data(config: ProjectConfig, model_path: str, seed: int):
    """加载固定模型输出和原始数据划分，供不同实验共用"""
    device = get_device(config.training.device)
    set_seed(seed)

    X, y, multi_label, num_classes = load_data(config)
    config.model.num_classes = num_classes

    # 重建数据划分 (与 wafer/train.py 一致的 seed)
    config_for_split = deepcopy(config)
    config_for_split.training.seed = seed
    train_dataset, val_dataset, cal_dataset, test_dataset = create_data_splits(
        X, y, config_for_split, multi_label
    )

    # 加载模型
    model = create_model(
        model_name=config.model.name,
        in_channels=config.model.in_channels,
        num_classes=num_classes,
        pretrained=False,
        img_size=config.model.img_size,
        dropout_rate=config.model.dropout_rate,
    ).to(device)

    ckpt = torch.load(model_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.eval()

    cal_probs, cal_labels = extract_probabilities(
        model,
        cal_dataset,
        config.training.batch_size,
        device,
        multi_label,
    )
    test_probs, test_labels = extract_probabilities(
        model,
        test_dataset,
        config.training.batch_size,
        device,
        multi_label,
    )

    return {
        "device": device,
        "multi_label": multi_label,
        "num_classes": num_classes,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "cal_dataset": cal_dataset,
        "test_dataset": test_dataset,
        "cal_probs": cal_probs,
        "cal_labels": cal_labels,
        "test_probs": test_probs,
        "test_labels": test_labels,
    }


def main():
    parser = argparse.ArgumentParser(description="校准策略对照实验")
    parser.add_argument("--model", default="resnet18", help="模型名称")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62, 72, 82],
                        help="随机种子列表")
    parser.add_argument("--alpha", type=float, default=0.005, help="风险预算")
    parser.add_argument("--k-folds", type=int, default=5, help="交叉校准折数")
    parser.add_argument("--skip-kfold", action="store_true", help="跳过实验 B: K-fold 交叉校准")
    parser.add_argument("--skip-calsize", action="store_true", help="跳过实验 C: 校准集大小敏感性")
    args = parser.parse_args()

    config = ProjectConfig()
    config.model.name = args.model
    config.crc.alpha = args.alpha
    config.crc.threshold_strategy = "lagrangian"

    model_path = os.path.join(config.training.save_dir, f"{args.model}_best_model.pt")
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在 {model_path}")
        return

    all_results = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": args.model,
        "alpha": args.alpha,
        "seeds": args.seeds,
        "experiments": {},
    }

    # ===== 对每个 seed 运行 =====
    for seed in args.seeds:
        print(f"\n{'='*60}")
        print(f"  Seed = {seed}")
        print(f"{'='*60}")

        assets = load_model_and_data(config, model_path, seed)
        cal_probs = assets["cal_probs"]
        cal_labels = assets["cal_labels"]
        test_probs = assets["test_probs"]
        test_labels = assets["test_labels"]

        seed_key = f"seed_{seed}"
        all_results["experiments"][seed_key] = {}

        # ----- 实验 A: 校正方法对比 -----
        print("\n--- 实验 A: 有限样本校正方法对比 ---")
        correction_results = run_correction_comparison(
            config, cal_probs, cal_labels, test_probs, test_labels, seed
        )
        all_results["experiments"][seed_key]["A_correction_comparison"] = correction_results

        for r in correction_results:
            method = r["correction_method"]
            test_risk = r["test"]["empirical_risk"]
            recall = r["test"]["critical_defects"]["recall"]
            precision = r["test"]["critical_defects"]["precision"]
            satisfied = r["test"]["risk_satisfied"]
            print(f"  {method:25s} | correction={r['correction_value']:.6f} "
                  f"| adj_α={r['adjusted_alpha']:.6f} "
                  f"| test_risk={test_risk:.6f} "
                  f"| recall={recall:.4f} | precision={precision:.4f} "
                  f"| {'OK' if satisfied else 'FAIL'}")

        # ----- 实验 B: K-fold 交叉校准 -----
        if not args.skip_kfold:
            print(f"\n--- 实验 B: {args.k_folds}-fold 交叉校准 ---")
            kfold_results = run_kfold_cross_calibration(
                config,
                assets["train_dataset"],
                assets["val_dataset"],
                assets["cal_dataset"],
                assets["test_dataset"],
                test_labels,
                assets["multi_label"],
                assets["device"],
                k_folds=args.k_folds,
                seed=seed,
            )
            all_results["experiments"][seed_key]["B_kfold_cross_calibration"] = kfold_results

            for agg_name, agg_data in kfold_results["aggregation_results"].items():
                test_risk = agg_data["test"]["empirical_risk"]
                recall = agg_data["test"]["critical_defects"]["recall"]
                precision = agg_data["test"]["critical_defects"]["precision"]
                satisfied = agg_data["test"]["risk_satisfied"]
                print(f"  CV+ ({agg_name:20s}) | test_risk={test_risk:.6f} "
                      f"| recall={recall:.4f} | precision={precision:.4f} "
                      f"| {'OK' if satisfied else 'FAIL'}")

        # ----- 实验 C: 校准集大小敏感性 -----
        if not args.skip_calsize:
            print("\n--- 实验 C: 校准集大小敏感性 ---")
            calsize_results = run_calsize_sensitivity(
                config, cal_probs, cal_labels, test_probs, test_labels,
                cal_fractions=[0.1, 0.25, 0.5, 0.75, 1.0],
                seed=seed,
            )
            all_results["experiments"][seed_key]["C_calsize_sensitivity"] = calsize_results

            for r in calsize_results:
                test_risk = r["test"]["empirical_risk"]
                recall = r["test"]["critical_defects"]["recall"]
                precision = r["test"]["critical_defects"]["precision"]
                satisfied = r["test"]["risk_satisfied"]
                print(f"  cal_frac={r['cal_fraction']:.2f} (n={r['cal_size']:5d}) "
                      f"| correction={r['correction_value']:.6f} "
                      f"| test_risk={test_risk:.6f} "
                      f"| recall={recall:.4f} | precision={precision:.4f} "
                      f"| {'OK' if satisfied else 'FAIL'}")

    # ===== 汇总统计 =====
    print(f"\n{'='*60}")
    print("  汇总: 各校正方法在不同 seed 下的平均表现")
    print(f"{'='*60}")
    _print_summary(all_results)

    # 保存结果
    os.makedirs(config.training.results_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(
        config.training.results_dir,
        f"calibration_strategy_comparison_{ts}.json",
    )
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n结果已保存: {out_path}")


def _print_summary(all_results: Dict):
    """打印汇总表"""
    # 汇总 A: 校正方法
    method_stats = {}
    for seed_key, exps in all_results["experiments"].items():
        for r in exps["A_correction_comparison"]:
            m = r["correction_method"]
            if m not in method_stats:
                method_stats[m] = {"risks": [], "recalls": [], "precisions": [], "satisfied": []}
            method_stats[m]["risks"].append(r["test"]["empirical_risk"])
            method_stats[m]["recalls"].append(r["test"]["critical_defects"]["recall"])
            method_stats[m]["precisions"].append(r["test"]["critical_defects"]["precision"])
            method_stats[m]["satisfied"].append(r["test"]["risk_satisfied"])

    print("\n[A] 有限样本校正方法:")
    print(f"  {'Method':25s} | {'Risk (mean±std)':20s} | {'Recall':12s} | {'Precision':12s} | Satisfied")
    print("  " + "-" * 95)
    for m, s in method_stats.items():
        risk_mean = np.mean(s["risks"])
        risk_std = np.std(s["risks"])
        rec_mean = np.mean(s["recalls"])
        prec_mean = np.mean(s["precisions"])
        sat_rate = np.mean(s["satisfied"])
        print(f"  {m:25s} | {risk_mean:.6f} ± {risk_std:.6f} "
              f"| {rec_mean:.4f}      | {prec_mean:.4f}      | {sat_rate:.0%}")

    # 汇总 B: K-fold
    if any("B_kfold_cross_calibration" in exps for exps in all_results["experiments"].values()):
        print("\n[B] K-fold 交叉校准 (聚合策略):")
        agg_stats = {}
        for exps in all_results["experiments"].values():
            if "B_kfold_cross_calibration" not in exps:
                continue
            kf = exps["B_kfold_cross_calibration"]
            for agg_name, agg_data in kf["aggregation_results"].items():
                if agg_name not in agg_stats:
                    agg_stats[agg_name] = {"risks": [], "recalls": [], "precisions": []}
                agg_stats[agg_name]["risks"].append(agg_data["test"]["empirical_risk"])
                agg_stats[agg_name]["recalls"].append(agg_data["test"]["critical_defects"]["recall"])
                agg_stats[agg_name]["precisions"].append(agg_data["test"]["critical_defects"]["precision"])

        for agg_name, s in agg_stats.items():
            print(f"  CV+({agg_name:20s}) | risk={np.mean(s['risks']):.6f} ± {np.std(s['risks']):.6f} "
                  f"| recall={np.mean(s['recalls']):.4f} | precision={np.mean(s['precisions']):.4f}")

    # 汇总 C: 校准集大小
    if any("C_calsize_sensitivity" in exps for exps in all_results["experiments"].values()):
        print("\n[C] 校准集大小敏感性:")
        frac_stats = {}
        for exps in all_results["experiments"].values():
            if "C_calsize_sensitivity" not in exps:
                continue
            for r in exps["C_calsize_sensitivity"]:
                frac = r["cal_fraction"]
                if frac not in frac_stats:
                    frac_stats[frac] = {"risks": [], "recalls": [], "precisions": [], "corrections": []}
                frac_stats[frac]["risks"].append(r["test"]["empirical_risk"])
                frac_stats[frac]["recalls"].append(r["test"]["critical_defects"]["recall"])
                frac_stats[frac]["precisions"].append(r["test"]["critical_defects"]["precision"])
                frac_stats[frac]["corrections"].append(r["correction_value"])

        for frac in sorted(frac_stats.keys()):
            s = frac_stats[frac]
            print(f"  frac={frac:.2f} | risk={np.mean(s['risks']):.6f} ± {np.std(s['risks']):.6f} "
                  f"| recall={np.mean(s['recalls']):.4f} | precision={np.mean(s['precisions']):.4f} "
                  f"| correction={np.mean(s['corrections']):.6f}")


if __name__ == "__main__":
    main()
