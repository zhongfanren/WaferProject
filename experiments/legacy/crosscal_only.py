"""
Run only the refit-based cross-calibration experiment.

The full calibration-strategy script also runs correction and calibration-size
experiments. This incremental runner is useful for long cross-calibration runs
because it writes the output JSON after each completed seed.
"""

import argparse
import json
import os
from datetime import datetime
from typing import Any, Dict

from wafer.config import ProjectConfig
from experiments.legacy.calibration_strategies import (
    load_model_and_data,
    run_kfold_cross_calibration,
)


def write_json(path: str, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-calibration only experiment")
    parser.add_argument("--model", default="resnet18", help="模型名称")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62, 72, 82], help="随机种子列表")
    parser.add_argument("--alpha", type=float, default=0.005, help="风险预算")
    parser.add_argument("--k-folds", type=int, default=5, help="交叉校准折数")
    parser.add_argument("--output", default="", help="输出 JSON 路径")
    args = parser.parse_args()

    config = ProjectConfig()
    config.model.name = args.model
    config.crc.alpha = args.alpha
    config.crc.threshold_strategy = "lagrangian"

    model_path = os.path.join(config.training.save_dir, f"{args.model}_best_model.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")

    os.makedirs(config.training.results_dir, exist_ok=True)
    output_path = args.output or os.path.join(
        config.training.results_dir,
        f"crosscal_only_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
    )

    all_results: Dict[str, Any] = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": args.model,
        "alpha": args.alpha,
        "seeds": args.seeds,
        "experiments": {},
    }

    for seed in args.seeds:
        print("\n" + "=" * 60, flush=True)
        print(f"Seed = {seed}", flush=True)
        print("=" * 60, flush=True)

        assets = load_model_and_data(config, model_path, seed)
        crosscal_result = run_kfold_cross_calibration(
            config,
            assets["train_dataset"],
            assets["val_dataset"],
            assets["cal_dataset"],
            assets["test_dataset"],
            assets["test_labels"],
            assets["multi_label"],
            assets["device"],
            k_folds=args.k_folds,
            seed=seed,
        )

        all_results["experiments"][f"seed_{seed}"] = {
            "B_kfold_cross_calibration": crosscal_result,
        }
        write_json(output_path, all_results)
        print(f"已保存进度: {output_path}", flush=True)

    print(f"\n结果已保存: {output_path}", flush=True)


if __name__ == "__main__":
    main()
