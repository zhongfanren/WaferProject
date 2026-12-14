"""
Baseline 对照实验

在同一数据划分下，对比以下方法:
1. Fixed-0.5: 所有类别统一阈值 0.5
2. Global-F1: 在 validation 集上搜索单一全局阈值，最大化 macro-F1
3. Per-Class-F1: 在 validation 集上分别为每个类别搜索阈值，最大化该类 F1
4. Temp-Scaled-0.5: 在 validation 集上做单温度缩放，再用 0.5 阈值
5. Temp-Scaled-Per-Class-F1: 温度缩放后再做 per-class F1 调阈值
6. CRC-CLT: 使用 calibration 集进行 CLT 校正的 CRC

说明:
- validation 集仅用于 baseline 的阈值/温度调优
- calibration 集仅用于 CRC 校准
- test 集用于统一汇报最终结果
"""

import os
import json
import argparse
from copy import deepcopy
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_recall_curve
from torch.utils.data import DataLoader

from wafer.config import ProjectConfig, get_device
from wafer.model import create_model
from wafer.train import set_seed, load_data, create_data_splits
from wafer.crc import create_crc_controller_from_config


def load_model_and_splits(
    config: ProjectConfig,
    model_path: str,
    seed: int,
) -> Tuple[
    torch.nn.Module,
    torch.device,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """加载模型，并提取 validation / calibration / test 的 logits, probs, labels。"""
    device = get_device(config.training.device)
    set_seed(seed)

    X, y, multi_label, num_classes = load_data(config)
    if not multi_label:
        raise ValueError("当前脚本仅支持多标签任务。")
    config.model.num_classes = num_classes

    split_config = deepcopy(config)
    split_config.training.seed = seed
    _, val_dataset, cal_dataset, test_dataset = create_data_splits(
        X, y, split_config, multi_label
    )

    val_loader = DataLoader(val_dataset, batch_size=config.training.batch_size, shuffle=False)
    cal_loader = DataLoader(cal_dataset, batch_size=config.training.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config.training.batch_size, shuffle=False)

    model = create_model(
        model_name=config.model.name,
        in_channels=config.model.in_channels,
        num_classes=num_classes,
        pretrained=False,
        img_size=config.model.img_size,
        dropout_rate=config.model.dropout_rate,
    ).to(device)

    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()

    def extract(loader: DataLoader):
        logits_list = []
        probs_list = []
        labels_list = []
        with torch.no_grad():
            for images, labels in loader:
                images = images.to(device)
                logits = model(images)
                probs = torch.sigmoid(logits)
                logits_list.append(logits.cpu().numpy())
                probs_list.append(probs.cpu().numpy())
                labels_list.append(labels.numpy())
        return (
            np.vstack(logits_list),
            np.vstack(probs_list),
            np.vstack(labels_list),
        )

    val_logits, val_probs, val_labels = extract(val_loader)
    cal_logits, cal_probs, cal_labels = extract(cal_loader)
    test_logits, test_probs, test_labels = extract(test_loader)

    return (
        model,
        device,
        val_logits,
        val_probs,
        val_labels,
        cal_logits,
        cal_probs,
        cal_labels,
        test_logits,
        test_probs,
        test_labels,
    )


def evaluate_predictions(
    config: ProjectConfig,
    probs: np.ndarray,
    labels: np.ndarray,
    thresholds: np.ndarray,
) -> Dict[str, Any]:
    """统一评估接口，返回总体指标与逐缺陷指标。"""
    ctrl = create_crc_controller_from_config(config)
    preds = (probs >= thresholds[np.newaxis, :]).astype(float)

    risk = ctrl.compute_weighted_fnr(probs, labels, thresholds)
    per_class_risks = ctrl.compute_per_class_risks(probs, labels, thresholds)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)

    defect_names = {defect.index: defect.name for defect in config.defects}
    per_class_metrics = {}
    for class_index in range(config.model.num_classes):
        tp_class = int(((labels[:, class_index] == 1) & (preds[:, class_index] == 1)).sum())
        fn_class = int(((labels[:, class_index] == 1) & (preds[:, class_index] == 0)).sum())
        fp_class = int(((labels[:, class_index] == 0) & (preds[:, class_index] == 1)).sum())
        tn_class = int(((labels[:, class_index] == 0) & (preds[:, class_index] == 0)).sum())
        support = tp_class + fn_class
        recall_class = tp_class / support if support > 0 else 0.0
        precision_class = tp_class / (tp_class + fp_class) if (tp_class + fp_class) > 0 else 0.0
        fnr_class = fn_class / support if support > 0 else 0.0
        fpr_class = fp_class / (fp_class + tn_class) if (fp_class + tn_class) > 0 else 0.0
        per_class_metrics[str(class_index)] = {
            "name": defect_names.get(class_index, f"class_{class_index}"),
            "threshold": float(thresholds[class_index]),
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

    critical_indices = config.get_critical_indices()
    tp = fp = fn = 0
    for idx in critical_indices:
        tp += int(((labels[:, idx] == 1) & (preds[:, idx] == 1)).sum())
        fn += int(((labels[:, idx] == 1) & (preds[:, idx] == 0)).sum())
        fp += int(((labels[:, idx] == 0) & (preds[:, idx] == 1)).sum())

    total_pos = tp + fn
    recall = tp / total_pos if total_pos > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    # 晶圆个数单位: 只要晶圆被判断有一个正标签及以上，就记一个数
    n_samples = labels.shape[0]
    critical_preds = preds[:, critical_indices]
    n_wafers_with_positive = int((critical_preds.sum(axis=1) > 0).sum())

    return {
        "empirical_risk": float(risk),
        "risk_budget_alpha": float(config.crc.alpha),
        "risk_satisfied": bool(risk <= config.crc.alpha),
        "macro_f1": float(macro_f1),
        "critical_defects": {
            "total_positives": int(total_pos),
            "true_positives": int(tp),
            "false_negatives": int(fn),
            "false_positives": int(fp),
            "recall": float(recall),
            "precision": float(precision),
            "predicted_labels_per_wafer": float(n_wafers_with_positive / n_samples),
        },
        "per_class_metrics": per_class_metrics,
        "per_class_risk_contribution": {
            str(class_index): float(risk_value)
            for class_index, risk_value in per_class_risks.items()
        },
    }


def search_global_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    lambda_step: float,
) -> Tuple[float, float]:
    """搜索最大化 macro-F1 的全局阈值。"""
    best_threshold = 0.5
    best_f1 = -1.0
    coarse_step = max(lambda_step, 0.01)
    for threshold in np.arange(0.0, 1.0 + coarse_step, coarse_step):
        preds = (probs >= threshold).astype(float)
        score = f1_score(labels, preds, average="macro", zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)
    return best_threshold, float(best_f1)


def search_per_class_thresholds(
    probs: np.ndarray,
    labels: np.ndarray,
    lambda_step: float,
) -> Tuple[np.ndarray, List[float]]:
    """分别为每个类别搜索最大化单类 F1 的阈值。"""
    num_classes = labels.shape[1]
    thresholds = np.zeros(num_classes, dtype=np.float32)
    class_f1s = []

    for class_index in range(num_classes):
        precision, recall, threshold_grid = precision_recall_curve(
            labels[:, class_index], probs[:, class_index]
        )
        if threshold_grid.size == 0:
            best_threshold = 0.5
            best_f1 = f1_score(
                labels[:, class_index],
                (probs[:, class_index] >= best_threshold).astype(float),
                zero_division=0,
            )
        else:
            f1_scores = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
            best_index = int(np.argmax(f1_scores))
            best_threshold = float(threshold_grid[best_index])
            best_f1 = float(f1_scores[best_index])
        thresholds[class_index] = best_threshold
        class_f1s.append(float(best_f1))

    return thresholds, class_f1s


def optimize_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """在 validation 集上优化单温度缩放参数。"""
    logits_tensor = torch.tensor(logits, dtype=torch.float32)
    labels_tensor = torch.tensor(labels, dtype=torch.float32)
    log_temperature = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        temperature = torch.exp(log_temperature)
        scaled_logits = logits_tensor / temperature
        loss = F.binary_cross_entropy_with_logits(scaled_logits, labels_tensor)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temperature).item())


def build_method_result(
    method_name: str,
    config: ProjectConfig,
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    test_probs: np.ndarray,
    test_labels: np.ndarray,
    thresholds: np.ndarray,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """构建单个方法的结果条目。"""
    extra = extra or {}
    val_eval = evaluate_predictions(config, val_probs, val_labels, thresholds)
    test_eval = evaluate_predictions(config, test_probs, test_labels, thresholds)

    return {
        "method": method_name,
        "thresholds": {str(k): float(v) for k, v in enumerate(thresholds.tolist())},
        "validation": val_eval,
        "test": test_eval,
        **extra,
    }


def run_single_seed(config: ProjectConfig, model_path: str, seed: int) -> Dict[str, Any]:
    """执行单个 seed 的 baseline 对照。"""
    (
        _,
        _,
        val_logits,
        val_probs,
        val_labels,
        _,
        cal_probs,
        cal_labels,
        test_logits,
        test_probs,
        test_labels,
    ) = load_model_and_splits(config, model_path, seed)

    num_classes = config.model.num_classes
    lambda_step = config.crc.lambda_step
    results = []

    print("  [1/6] fixed_0.5")
    fixed_thresholds = np.full(num_classes, 0.5, dtype=np.float32)
    results.append(
        build_method_result(
            "fixed_0.5",
            config,
            val_probs,
            val_labels,
            test_probs,
            test_labels,
            fixed_thresholds,
        )
    )

    print("  [2/6] global_f1")
    global_threshold, val_macro_f1 = search_global_threshold(val_probs, val_labels, lambda_step)
    global_thresholds = np.full(num_classes, global_threshold, dtype=np.float32)
    results.append(
        build_method_result(
            "global_f1",
            config,
            val_probs,
            val_labels,
            test_probs,
            test_labels,
            global_thresholds,
            extra={
                "selection": {
                    "global_threshold": float(global_threshold),
                    "validation_macro_f1_at_selection": float(val_macro_f1),
                }
            },
        )
    )

    print("  [3/6] per_class_f1")
    per_class_thresholds, class_f1s = search_per_class_thresholds(val_probs, val_labels, lambda_step)
    results.append(
        build_method_result(
            "per_class_f1",
            config,
            val_probs,
            val_labels,
            test_probs,
            test_labels,
            per_class_thresholds,
            extra={"selection": {"per_class_validation_f1": class_f1s}},
        )
    )

    print("  [4/6] temp_scaled_0.5")
    temperature = optimize_temperature(val_logits, val_labels)
    scaled_val_probs = 1.0 / (1.0 + np.exp(-(val_logits / temperature)))
    scaled_test_probs = 1.0 / (1.0 + np.exp(-(test_logits / temperature)))
    results.append(
        build_method_result(
            "temp_scaled_0.5",
            config,
            scaled_val_probs,
            val_labels,
            scaled_test_probs,
            test_labels,
            fixed_thresholds,
            extra={"selection": {"temperature": float(temperature)}},
        )
    )

    print("  [5/6] temp_scaled_per_class_f1")
    temp_per_class_thresholds, temp_class_f1s = search_per_class_thresholds(
        scaled_val_probs, val_labels, lambda_step
    )
    results.append(
        build_method_result(
            "temp_scaled_per_class_f1",
            config,
            scaled_val_probs,
            val_labels,
            scaled_test_probs,
            test_labels,
            temp_per_class_thresholds,
            extra={
                "selection": {
                    "temperature": float(temperature),
                    "per_class_validation_f1": temp_class_f1s,
                }
            },
        )
    )

    print("  [6/6] crc_clt")
    crc_config = deepcopy(config)
    crc_config.crc.use_finite_sample_correction = True
    crc_controller = create_crc_controller_from_config(crc_config)
    crc_result = crc_controller.calibrate(cal_probs, cal_labels)
    if crc_result.per_class_lambdas is None:
        raise ValueError("CRC calibration did not produce per-class thresholds.")
    crc_thresholds = np.array(
        [crc_result.per_class_lambdas[k] for k in range(num_classes)],
        dtype=np.float32,
    )
    results.append(
        build_method_result(
            "crc_clt",
            config,
            val_probs,
            val_labels,
            test_probs,
            test_labels,
            crc_thresholds,
            extra={
                "selection": {
                    "calibration_size": int(cal_probs.shape[0]),
                    "calibration_empirical_risk": float(crc_result.empirical_risk),
                    "finite_sample_correction": float(crc_result.finite_sample_correction),
                    "adjusted_alpha": float(crc_result.adjusted_alpha if crc_result.adjusted_alpha is not None else config.crc.alpha),
                    "optimal_mu": float(crc_result.optimal_mu) if crc_result.optimal_mu is not None else None,
                }
            },
        )
    )

    return {
        "seed": seed,
        "val_size": int(val_labels.shape[0]),
        "cal_size": int(cal_labels.shape[0]),
        "test_size": int(test_labels.shape[0]),
        "methods": results,
    }


def summarize_results(all_seed_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """汇总多 seed 结果。"""
    summary: Dict[str, Dict[str, List[float]]] = {}
    for seed_result in all_seed_results:
        for method_result in seed_result["methods"]:
            method_name = method_result["method"]
            if method_name not in summary:
                summary[method_name] = {
                    "risk": [],
                    "recall": [],
                    "precision": [],
                    "macro_f1": [],
                    "risk_satisfied": [],
                }
            summary[method_name]["risk"].append(method_result["test"]["empirical_risk"])
            summary[method_name]["recall"].append(method_result["test"]["critical_defects"]["recall"])
            summary[method_name]["precision"].append(method_result["test"]["critical_defects"]["precision"])
            summary[method_name]["macro_f1"].append(method_result["test"]["macro_f1"])
            summary[method_name]["risk_satisfied"].append(float(method_result["test"]["risk_satisfied"]))

    aggregated: Dict[str, Any] = {}
    for method_name, values in summary.items():
        aggregated[method_name] = {
            "test_empirical_risk": {
                "mean": float(np.mean(values["risk"])),
                "std": float(np.std(values["risk"])),
            },
            "test_recall": {
                "mean": float(np.mean(values["recall"])),
                "std": float(np.std(values["recall"])),
            },
            "test_precision": {
                "mean": float(np.mean(values["precision"])),
                "std": float(np.std(values["precision"])),
            },
            "test_macro_f1": {
                "mean": float(np.mean(values["macro_f1"])),
                "std": float(np.std(values["macro_f1"])),
            },
            "risk_satisfied_rate": float(np.mean(values["risk_satisfied"])),
        }
    return aggregated


def print_summary(summary: Dict[str, Any]):
    """打印简洁汇总表。"""
    print("\n" + "=" * 88)
    print("Baseline Comparison Summary")
    print("=" * 88)
    print(f"{'Method':26s} | {'Risk(mean±std)':20s} | {'Recall':12s} | {'Precision':12s} | Sat")
    print("-" * 88)
    for method_name, metrics in summary.items():
        print(
            f"{method_name:26s} | "
            f"{metrics['test_empirical_risk']['mean']:.6f}±{metrics['test_empirical_risk']['std']:.6f} | "
            f"{metrics['test_recall']['mean']:.4f}±{metrics['test_recall']['std']:.4f} | "
            f"{metrics['test_precision']['mean']:.4f}±{metrics['test_precision']['std']:.4f} | "
            f"{metrics['risk_satisfied_rate']:.0%}"
        )


def main():
    parser = argparse.ArgumentParser(description="Baseline comparison experiment")
    parser.add_argument("--model", default="resnet18", help="模型名称")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62, 72, 82], help="随机种子列表")
    parser.add_argument("--alpha", type=float, default=0.005, help="风险预算")
    args = parser.parse_args()

    config = ProjectConfig()
    config.model.name = args.model
    config.crc.alpha = args.alpha
    config.crc.threshold_strategy = "lagrangian"

    model_path = os.path.join(config.training.save_dir, f"{args.model}_best_model.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")

    all_seed_results = []
    for seed in args.seeds:
        print("\n" + "=" * 60)
        print(f"Seed = {seed}")
        print("=" * 60)
        seed_result = run_single_seed(config, model_path, seed)
        all_seed_results.append(seed_result)

    summary = summarize_results(all_seed_results)
    print_summary(summary)

    output = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": args.model,
        "alpha": args.alpha,
        "seeds": args.seeds,
        "seed_results": all_seed_results,
        "summary": summary,
    }

    os.makedirs(config.training.results_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(
        config.training.results_dir,
        f"baseline_comparison_{timestamp}.json",
    )
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n结果已保存: {output_path}")


if __name__ == "__main__":
    main()