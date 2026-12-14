"""
多模型统一评估

比较现有 checkpoint 在同一评估流程下的表现:
- fixed_0.5
- CRC-CLT

目的:
1. 给出 backbone 层面的统一结果表
2. 说明 CRC 在不同 base model 上的表现差异
"""

import os
import json
import argparse
from copy import deepcopy
from datetime import datetime
from typing import Any, Dict, List

import numpy as np

from wafer.config import ProjectConfig
from wafer.crc import create_crc_controller_from_config
from experiments.legacy.baseline_comparison import evaluate_predictions, load_model_and_splits


DEFAULT_MODELS = ["simple_cnn", "resnet18", "convnext_tiny", "deit_s"]


def run_model_seed(
    base_config: ProjectConfig,
    model_name: str,
    model_path: str,
    seed: int,
) -> Dict[str, Any]:
    """单模型单 seed 评估。"""
    config = deepcopy(base_config)
    config.model.name = model_name

    (
        _,
        _,
        _,
        val_probs,
        val_labels,
        _,
        cal_probs,
        cal_labels,
        _,
        test_probs,
        test_labels,
    ) = load_model_and_splits(config, model_path, seed)

    fixed_thresholds = np.full(config.model.num_classes, 0.5, dtype=np.float32)
    fixed_eval = evaluate_predictions(config, test_probs, test_labels, fixed_thresholds)

    crc_ctrl = create_crc_controller_from_config(config)
    crc_ctrl.use_finite_sample_correction = True
    crc_result = crc_ctrl.calibrate(cal_probs, cal_labels)
    crc_thresholds = np.array(
        [crc_result.per_class_lambdas[k] for k in range(config.model.num_classes)],
        dtype=np.float32,
    )
    crc_eval = evaluate_predictions(config, test_probs, test_labels, crc_thresholds)

    return {
        "seed": seed,
        "fixed_0.5": fixed_eval,
        "crc_clt": {
            "test": crc_eval,
            "selection": {
                "calibration_empirical_risk": float(crc_result.empirical_risk),
                "finite_sample_correction": float(crc_result.finite_sample_correction),
                "adjusted_alpha": float(crc_result.adjusted_alpha),
                "optimal_mu": float(crc_result.optimal_mu) if crc_result.optimal_mu is not None else None,
            },
        },
    }


def summarize(model_results: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """跨 seed 汇总各模型结果。"""
    summary: Dict[str, Any] = {}
    for model_name, seed_entries in model_results.items():
        summary[model_name] = {}
        for method_name in ["fixed_0.5", "crc_clt"]:
            risk_values = []
            recall_values = []
            precision_values = []
            satisfied_values = []
            for entry in seed_entries:
                payload = entry[method_name]
                test_metrics = payload["test"] if method_name == "crc_clt" else payload
                risk_values.append(test_metrics["empirical_risk"])
                recall_values.append(test_metrics["critical_defects"]["recall"])
                precision_values.append(test_metrics["critical_defects"]["precision"])
                satisfied_values.append(float(test_metrics["risk_satisfied"]))

            summary[model_name][method_name] = {
                "test_empirical_risk": {
                    "mean": float(np.mean(risk_values)),
                    "std": float(np.std(risk_values)),
                },
                "test_recall": {
                    "mean": float(np.mean(recall_values)),
                    "std": float(np.std(recall_values)),
                },
                "test_precision": {
                    "mean": float(np.mean(precision_values)),
                    "std": float(np.std(precision_values)),
                },
                "risk_satisfied_rate": float(np.mean(satisfied_values)),
            }
    return summary


def print_summary(summary: Dict[str, Any]):
    """打印多模型摘要表。"""
    print("\n" + "=" * 104)
    print("Model Comparison Summary")
    print("=" * 104)
    print(f"{'Model':18s} | {'Method':10s} | {'Risk(mean±std)':20s} | {'Recall':12s} | {'Precision':12s} | {'Sat':4s}")
    print("-" * 104)
    for model_name, methods in summary.items():
        for method_name, metrics in methods.items():
            print(
                f"{model_name:18s} | {method_name:10s} | "
                f"{metrics['test_empirical_risk']['mean']:.6f}±{metrics['test_empirical_risk']['std']:.6f} | "
                f"{metrics['test_recall']['mean']:.4f}±{metrics['test_recall']['std']:.4f} | "
                f"{metrics['test_precision']['mean']:.4f}±{metrics['test_precision']['std']:.4f} | "
                f"{metrics['risk_satisfied_rate']:.0%}"
            )


def main():
    parser = argparse.ArgumentParser(description="Unified model comparison")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="模型名称列表")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62, 72, 82], help="评估 seed 列表")
    parser.add_argument("--alpha", type=float, default=0.005, help="风险预算")
    args = parser.parse_args()

    config = ProjectConfig()
    config.crc.alpha = args.alpha
    config.crc.threshold_strategy = "lagrangian"

    model_results: Dict[str, List[Dict[str, Any]]] = {}
    for model_name in args.models:
        model_path = os.path.join(config.training.save_dir, f"{model_name}_best_model.pt")
        if not os.path.exists(model_path):
            print(f"跳过 {model_name}: checkpoint 不存在")
            continue

        print("\n" + "=" * 60)
        print(f"Model = {model_name}")
        print("=" * 60)
        model_results[model_name] = []
        for seed in args.seeds:
            print(f"  seed={seed}")
            model_results[model_name].append(run_model_seed(config, model_name, model_path, seed))

    summary = summarize(model_results)
    print_summary(summary)

    output = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "alpha": args.alpha,
        "models": args.models,
        "seeds": args.seeds,
        "model_results": model_results,
        "summary": summary,
    }

    os.makedirs(config.training.results_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(config.training.results_dir, f"model_comparison_{timestamp}.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n结果已保存: {output_path}")


if __name__ == "__main__":
    main()