"""
Alpha sweep 实验

目标:
1. 评估 CRC-CLT 在不同风险预算 α 下的 risk / recall / precision trade-off
2. 以固定阈值 baseline 作为参考，展示哪些方法在给定 α 下满足约束

输出:
- 各 seed、各 alpha 下的详细结果
- 跨 seed 的均值/标准差汇总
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
from experiments.legacy.baseline_comparison import (
    evaluate_predictions,
    load_model_and_splits,
    search_per_class_thresholds,
)


def run_alpha_sweep_for_seed(
    base_config: ProjectConfig,
    model_path: str,
    seed: int,
    alphas: List[float],
) -> Dict[str, Any]:
    """单个 seed 下运行 alpha sweep。"""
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
    ) = load_model_and_splits(base_config, model_path, seed)

    baseline_thresholds = np.full(base_config.model.num_classes, 0.5, dtype=np.float32)
    per_class_thresholds, _ = search_per_class_thresholds(
        val_probs, val_labels, base_config.crc.lambda_step
    )

    fixed_baseline = evaluate_predictions(base_config, test_probs, test_labels, baseline_thresholds)
    per_class_baseline = evaluate_predictions(base_config, test_probs, test_labels, per_class_thresholds)

    alpha_results = []
    for alpha in alphas:
        print(f"  alpha={alpha:.4f}")
        seed_config = deepcopy(base_config)
        seed_config.crc.alpha = float(alpha)

        clt_ctrl = create_crc_controller_from_config(seed_config)
        clt_ctrl.use_finite_sample_correction = True
        clt_result = clt_ctrl.calibrate(cal_probs, cal_labels)
        clt_thresholds = np.array(
            [clt_result.per_class_lambdas[k] for k in range(seed_config.model.num_classes)],
            dtype=np.float32,
        )
        clt_eval = evaluate_predictions(seed_config, test_probs, test_labels, clt_thresholds)

        nocorr_ctrl = create_crc_controller_from_config(seed_config)
        nocorr_ctrl.use_finite_sample_correction = False
        nocorr_result = nocorr_ctrl.calibrate(cal_probs, cal_labels)
        nocorr_thresholds = np.array(
            [nocorr_result.per_class_lambdas[k] for k in range(seed_config.model.num_classes)],
            dtype=np.float32,
        )
        nocorr_eval = evaluate_predictions(seed_config, test_probs, test_labels, nocorr_thresholds)

        alpha_results.append(
            {
                "alpha": float(alpha),
                "fixed_0.5": fixed_baseline,
                "per_class_f1": per_class_baseline,
                "crc_clt": {
                    "test": clt_eval,
                    "selection": {
                        "calibration_empirical_risk": float(clt_result.empirical_risk),
                        "finite_sample_correction": float(clt_result.finite_sample_correction),
                        "adjusted_alpha": float(clt_result.adjusted_alpha),
                        "optimal_mu": float(clt_result.optimal_mu) if clt_result.optimal_mu is not None else None,
                        "per_class_lambdas": {str(k): float(v) for k, v in clt_result.per_class_lambdas.items()},
                    },
                },
                "crc_no_correction": {
                    "test": nocorr_eval,
                    "selection": {
                        "calibration_empirical_risk": float(nocorr_result.empirical_risk),
                        "finite_sample_correction": 0.0,
                        "adjusted_alpha": float(alpha),
                        "optimal_mu": float(nocorr_result.optimal_mu) if nocorr_result.optimal_mu is not None else None,
                        "per_class_lambdas": {str(k): float(v) for k, v in nocorr_result.per_class_lambdas.items()},
                    },
                },
            }
        )

    return {
        "seed": seed,
        "val_size": int(val_labels.shape[0]),
        "cal_size": int(cal_labels.shape[0]),
        "test_size": int(test_labels.shape[0]),
        "alpha_results": alpha_results,
    }


def summarize_alpha_sweep(seed_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """对每个 alpha、每种方法做跨 seed 汇总。"""
    collector: Dict[float, Dict[str, Dict[str, List[float]]]] = {}

    for seed_result in seed_results:
        for alpha_result in seed_result["alpha_results"]:
            alpha = float(alpha_result["alpha"])
            if alpha not in collector:
                collector[alpha] = {}
            for method_name, payload in alpha_result.items():
                if method_name == "alpha":
                    continue
                test_metrics = payload["test"] if "test" in payload else payload
                collector[alpha].setdefault(
                    method_name,
                    {
                        "risk": [],
                        "recall": [],
                        "precision": [],
                        "macro_f1": [],
                        "satisfied": [],
                    },
                )
                collector[alpha][method_name]["risk"].append(test_metrics["empirical_risk"])
                collector[alpha][method_name]["recall"].append(test_metrics["critical_defects"]["recall"])
                collector[alpha][method_name]["precision"].append(test_metrics["critical_defects"]["precision"])
                collector[alpha][method_name]["macro_f1"].append(test_metrics["macro_f1"])
                collector[alpha][method_name]["satisfied"].append(float(test_metrics["risk_satisfied"]))

    summary: Dict[str, Any] = {}
    for alpha, methods in collector.items():
        alpha_key = f"alpha_{alpha:.4f}"
        summary[alpha_key] = {}
        for method_name, metrics in methods.items():
            summary[alpha_key][method_name] = {
                "test_empirical_risk": {
                    "mean": float(np.mean(metrics["risk"])),
                    "std": float(np.std(metrics["risk"])),
                },
                "test_recall": {
                    "mean": float(np.mean(metrics["recall"])),
                    "std": float(np.std(metrics["recall"])),
                },
                "test_precision": {
                    "mean": float(np.mean(metrics["precision"])),
                    "std": float(np.std(metrics["precision"])),
                },
                "test_macro_f1": {
                    "mean": float(np.mean(metrics["macro_f1"])),
                    "std": float(np.std(metrics["macro_f1"])),
                },
                "risk_satisfied_rate": float(np.mean(metrics["satisfied"])),
            }
    return summary


def print_summary(summary: Dict[str, Any]):
    """打印 CRC-CLT 的 alpha sweep 摘要。"""
    print("\n" + "=" * 96)
    print("Alpha Sweep Summary (CRC-CLT)")
    print("=" * 96)
    print(f"{'Alpha':8s} | {'Risk(mean±std)':20s} | {'Recall':12s} | {'Precision':12s} | {'Sat':4s}")
    print("-" * 96)
    for alpha_key, methods in summary.items():
        alpha = alpha_key.replace("alpha_", "")
        metrics = methods["crc_clt"]
        print(
            f"{alpha:8s} | "
            f"{metrics['test_empirical_risk']['mean']:.6f}±{metrics['test_empirical_risk']['std']:.6f} | "
            f"{metrics['test_recall']['mean']:.4f}±{metrics['test_recall']['std']:.4f} | "
            f"{metrics['test_precision']['mean']:.4f}±{metrics['test_precision']['std']:.4f} | "
            f"{metrics['risk_satisfied_rate']:.0%}"
        )


def main():
    parser = argparse.ArgumentParser(description="Alpha sweep experiment")
    parser.add_argument("--model", default="resnet18", help="模型名称")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62, 72, 82], help="随机种子列表")
    parser.add_argument(
        "--alphas",
        nargs="+",
        type=float,
        default=[0.001, 0.0025, 0.005, 0.01, 0.02],
        help="风险预算列表",
    )
    args = parser.parse_args()

    config = ProjectConfig()
    config.model.name = args.model
    config.crc.threshold_strategy = "lagrangian"

    model_path = os.path.join(config.training.save_dir, f"{args.model}_best_model.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")

    seed_results = []
    for seed in args.seeds:
        print("\n" + "=" * 60)
        print(f"Seed = {seed}")
        print("=" * 60)
        seed_results.append(run_alpha_sweep_for_seed(config, model_path, seed, args.alphas))

    summary = summarize_alpha_sweep(seed_results)
    print_summary(summary)

    output = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": args.model,
        "alphas": args.alphas,
        "seeds": args.seeds,
        "seed_results": seed_results,
        "summary": summary,
    }

    os.makedirs(config.training.results_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(config.training.results_dir, f"alpha_sweep_{timestamp}.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n结果已保存: {output_path}")


if __name__ == "__main__":
    main()