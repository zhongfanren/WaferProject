"""
Weighted CRC 实验

目标:
1. 比较不同权重方案下 CRC 的阈值分配是否发生系统变化
2. 验证高权重类别是否获得更低阈值和更高召回

默认比较四种权重方案:
- equal: 所有类别权重相同
- inverse_sqrt_freq: 按训练集类别频率的平方根反比加权
- inverse_freq_clipped: 按训练集类别频率反比加权并裁剪上限
- manual_priority: 人工设定更高工艺代价的示例方案
"""

import os
import json
import argparse
from copy import deepcopy
from datetime import datetime
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from wafer.config import ProjectConfig
from wafer.crc import create_crc_controller_from_config
from wafer.model import create_model
from wafer.train import set_seed, load_data, create_data_splits


def load_data_and_predictions(
    config: ProjectConfig,
    model_path: str,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """加载 train/cal/test 标签及 cal/test 预测概率。"""
    set_seed(seed)
    X, y, multi_label, num_classes = load_data(config)
    if not multi_label:
        raise ValueError("当前脚本仅支持多标签任务。")
    config.model.num_classes = num_classes

    split_config = deepcopy(config)
    split_config.training.seed = seed
    train_dataset, _, cal_dataset, test_dataset = create_data_splits(X, y, split_config, multi_label)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    def extract_probs(dataset):
        loader = DataLoader(dataset, batch_size=config.training.batch_size, shuffle=False)
        probs_list, labels_list = [], []
        with torch.no_grad():
            for images, labels in loader:
                images = images.to(device)
                probs = torch.sigmoid(model(images)).cpu().numpy()
                probs_list.append(probs)
                labels_list.append(labels.numpy())
        return np.vstack(probs_list), np.vstack(labels_list)

    cal_probs, cal_labels = extract_probs(cal_dataset)
    test_probs, test_labels = extract_probs(test_dataset)
    train_labels = np.asarray(train_dataset.labels)

    return train_labels, cal_probs, cal_labels, test_probs, test_labels


def build_weight_schemes(train_labels: np.ndarray, defect_names: Dict[int, str]) -> Dict[str, Dict[int, float]]:
    """根据训练集标签构建多组权重方案。"""
    class_counts = train_labels.sum(axis=0).astype(float)
    max_count = float(class_counts.max())
    min_count = float(class_counts.min())

    equal = {index: 1.0 for index in range(train_labels.shape[1])}

    inverse_sqrt = {
        index: float(np.sqrt(max_count / max(class_counts[index], 1.0)))
        for index in range(train_labels.shape[1])
    }
    min_inverse_sqrt = min(inverse_sqrt.values())
    inverse_sqrt = {index: weight / min_inverse_sqrt for index, weight in inverse_sqrt.items()}

    inverse_clipped = {
        index: float(min(max_count / max(class_counts[index], 1.0), 5.0))
        for index in range(train_labels.shape[1])
    }
    min_inverse_clipped = min(inverse_clipped.values())
    inverse_clipped = {index: weight / min_inverse_clipped for index, weight in inverse_clipped.items()}

    manual_priority = {index: 1.0 for index in range(train_labels.shape[1])}
    name_to_index = {name: index for index, name in defect_names.items()}
    if "Near-full" in name_to_index:
        manual_priority[name_to_index["Near-full"]] = 4.0
    if "Random" in name_to_index:
        manual_priority[name_to_index["Random"]] = 3.0
    if "Scratch" in name_to_index:
        manual_priority[name_to_index["Scratch"]] = 2.0

    return {
        "equal": equal,
        "inverse_sqrt_freq": inverse_sqrt,
        "inverse_freq_clipped": inverse_clipped,
        "manual_priority": manual_priority,
    }


def compute_per_class_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    thresholds: np.ndarray,
    weights: Dict[int, float],
    per_class_risks: Dict[int, float],
) -> Dict[str, Dict[str, float]]:
    """计算每类 recall / precision / fnr。"""
    preds = (probs >= thresholds[np.newaxis, :]).astype(float)
    n_samples = labels.shape[0]
    metrics: Dict[str, Dict[str, float]] = {}
    for class_index in range(labels.shape[1]):
        tp = int(((labels[:, class_index] == 1) & (preds[:, class_index] == 1)).sum())
        fn = int(((labels[:, class_index] == 1) & (preds[:, class_index] == 0)).sum())
        fp = int(((labels[:, class_index] == 0) & (preds[:, class_index] == 1)).sum())
        tn = int(((labels[:, class_index] == 0) & (preds[:, class_index] == 0)).sum())
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        metrics[str(class_index)] = {
            "threshold": float(thresholds[class_index]),
            "weight": float(weights[class_index]),
            "recall": float(recall),
            "precision": float(precision),
            "fnr": float(fnr),
            "fpr": float(fpr),
            "support": int(tp + fn),
            "true_positives": int(tp),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_negatives": int(tn),
            "predicted_positive_labels": int(tp + fp),
            "predicted_labels_per_wafer": float((tp + fp) / n_samples),
            "risk_contribution": float(per_class_risks.get(class_index, 0.0)),
        }
    return metrics


def evaluate_scheme(
    base_config: ProjectConfig,
    weights: Dict[int, float],
    cal_probs: np.ndarray,
    cal_labels: np.ndarray,
    test_probs: np.ndarray,
    test_labels: np.ndarray,
) -> Dict[str, Any]:
    """在给定权重方案下进行 CRC 校准与测试评估。"""
    config = deepcopy(base_config)
    for defect in config.defects:
        defect.weight = float(weights[defect.index])

    ctrl = create_crc_controller_from_config(config)
    ctrl.use_finite_sample_correction = True
    result = ctrl.calibrate(cal_probs, cal_labels)
    if result.per_class_lambdas is None:
        raise ValueError("Weighted CRC requires per-class thresholds from calibration.")
    if result.per_class_risks is None:
        raise ValueError("Weighted CRC requires per-class risks from calibration.")
    if result.adjusted_alpha is None:
        raise ValueError("Weighted CRC requires an adjusted alpha from calibration.")

    threshold_vector = np.array(
        [result.per_class_lambdas[k] for k in range(config.model.num_classes)],
        dtype=np.float32,
    )
    test_risk = ctrl.compute_weighted_fnr(test_probs, test_labels, threshold_vector)
    test_per_class_risks = ctrl.compute_per_class_risks(test_probs, test_labels, threshold_vector)
    per_class_metrics = compute_per_class_metrics(
        test_probs,
        test_labels,
        threshold_vector,
        weights,
        test_per_class_risks,
    )

    critical_indices = config.get_critical_indices()
    preds = (test_probs >= threshold_vector[np.newaxis, :]).astype(float)
    tp = fp = fn = 0
    for idx in critical_indices:
        tp += int(((test_labels[:, idx] == 1) & (preds[:, idx] == 1)).sum())
        fn += int(((test_labels[:, idx] == 1) & (preds[:, idx] == 0)).sum())
        fp += int(((test_labels[:, idx] == 0) & (preds[:, idx] == 1)).sum())
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    n_test = test_labels.shape[0]
    critical_preds = preds[:, critical_indices]
    pred_labels = int(critical_preds.sum())
    reviewed_wafers = int((critical_preds.sum(axis=1) > 0).sum())

    return {
        "weights": {str(k): float(v) for k, v in weights.items()},
        "calibration": {
            "empirical_risk": float(result.empirical_risk),
            "finite_sample_correction": float(result.finite_sample_correction),
            "adjusted_alpha": float(result.adjusted_alpha),
            "optimal_mu": float(result.optimal_mu) if result.optimal_mu is not None else None,
            "per_class_lambdas": {str(k): float(v) for k, v in result.per_class_lambdas.items()},
            "per_class_risks": {str(k): float(v) for k, v in result.per_class_risks.items()},
        },
        "test": {
            "num_samples": int(n_test),
            "empirical_weighted_fnr": float(test_risk),
            "risk_budget_alpha": float(config.crc.alpha),
            "risk_satisfied": bool(test_risk <= config.crc.alpha),
            "critical_recall": float(recall),
            "critical_precision": float(precision),
            "critical_defects": {
                "total_positives": int(tp + fn),
                "true_positives": int(tp),
                "false_positives": int(fp),
                "false_negatives": int(fn),
                "recall": float(recall),
                "precision": float(precision),
                "predicted_positive_labels": int(pred_labels),
                "predicted_labels_per_wafer": float(reviewed_wafers / n_test),
                "reviewed_wafers": int(reviewed_wafers),
                "wafer_review_rate": float(reviewed_wafers / n_test),
            },
            "per_class_metrics": per_class_metrics,
            "per_class_risk_contribution": {str(k): float(v) for k, v in test_per_class_risks.items()},
        },
    }


def summarize(seed_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """对不同权重方案做跨 seed 汇总。"""
    summary: Dict[str, Dict[str, List[float]]] = {}
    for seed_result in seed_results:
        for scheme_name, payload in seed_result["schemes"].items():
            summary.setdefault(
                scheme_name,
                {
                    "risk": [],
                    "recall": [],
                    "precision": [],
                    "predicted_labels_per_wafer": [],
                    "wafer_review_rate": [],
                    "satisfied": [],
                },
            )
            summary[scheme_name]["risk"].append(payload["test"]["empirical_weighted_fnr"])
            summary[scheme_name]["recall"].append(payload["test"]["critical_recall"])
            summary[scheme_name]["precision"].append(payload["test"]["critical_precision"])
            summary[scheme_name]["predicted_labels_per_wafer"].append(
                payload["test"]["critical_defects"]["predicted_labels_per_wafer"]
            )
            summary[scheme_name]["wafer_review_rate"].append(
                payload["test"]["critical_defects"]["wafer_review_rate"]
            )
            summary[scheme_name]["satisfied"].append(float(payload["test"]["risk_satisfied"]))

    aggregated: Dict[str, Any] = {}
    for scheme_name, metrics in summary.items():
        aggregated[scheme_name] = {
            "test_empirical_weighted_fnr": {
                "mean": float(np.mean(metrics["risk"])),
                "std": float(np.std(metrics["risk"])),
            },
            "critical_recall": {
                "mean": float(np.mean(metrics["recall"])),
                "std": float(np.std(metrics["recall"])),
            },
            "critical_precision": {
                "mean": float(np.mean(metrics["precision"])),
                "std": float(np.std(metrics["precision"])),
            },
            "predicted_labels_per_wafer": {
                "mean": float(np.mean(metrics["predicted_labels_per_wafer"])),
                "std": float(np.std(metrics["predicted_labels_per_wafer"])),
            },
            "wafer_review_rate": {
                "mean": float(np.mean(metrics["wafer_review_rate"])),
                "std": float(np.std(metrics["wafer_review_rate"])),
            },
            "risk_satisfied_rate": float(np.mean(metrics["satisfied"])),
        }
    return aggregated


def print_summary(summary: Dict[str, Any]):
    """打印摘要表。"""
    print("\n" + "=" * 96)
    print("Weighted CRC Summary")
    print("=" * 96)
    print(
        f"{'Scheme':24s} | {'Risk(mean±std)':20s} | {'Recall':12s} | "
        f"{'Precision':12s} | {'Pred/wafer':12s} | {'Review':12s} | {'Sat':4s}"
    )
    print("-" * 96)
    for scheme_name, metrics in summary.items():
        print(
            f"{scheme_name:24s} | "
            f"{metrics['test_empirical_weighted_fnr']['mean']:.6f}±{metrics['test_empirical_weighted_fnr']['std']:.6f} | "
            f"{metrics['critical_recall']['mean']:.4f}±{metrics['critical_recall']['std']:.4f} | "
            f"{metrics['critical_precision']['mean']:.4f}±{metrics['critical_precision']['std']:.4f} | "
            f"{metrics['predicted_labels_per_wafer']['mean']:.4f}±{metrics['predicted_labels_per_wafer']['std']:.4f} | "
            f"{metrics['wafer_review_rate']['mean']:.4f}±{metrics['wafer_review_rate']['std']:.4f} | "
            f"{metrics['risk_satisfied_rate']:.0%}"
        )


def main():
    parser = argparse.ArgumentParser(description="Weighted CRC experiment")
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

    defect_names = {defect.index: defect.name for defect in config.defects}
    seed_results = []
    for seed in args.seeds:
        print("\n" + "=" * 60)
        print(f"Seed = {seed}")
        print("=" * 60)
        train_labels, cal_probs, cal_labels, test_probs, test_labels = load_data_and_predictions(config, model_path, seed)
        schemes = build_weight_schemes(train_labels, defect_names)

        seed_payload = {"seed": seed, "train_class_counts": train_labels.sum(axis=0).astype(int).tolist(), "schemes": {}}
        for scheme_name, weights in schemes.items():
            print(f"  scheme={scheme_name}")
            seed_payload["schemes"][scheme_name] = evaluate_scheme(
                config, weights, cal_probs, cal_labels, test_probs, test_labels
            )
        seed_results.append(seed_payload)

    summary = summarize(seed_results)
    print_summary(summary)

    output = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": args.model,
        "alpha": args.alpha,
        "seeds": args.seeds,
        "seed_results": seed_results,
        "summary": summary,
    }

    os.makedirs(config.training.results_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(config.training.results_dir, f"weighted_crc_{timestamp}.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n结果已保存: {output_path}")


if __name__ == "__main__":
    main()