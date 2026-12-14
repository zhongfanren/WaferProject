"""
Build manuscript tables from the latest experiment JSON files.

This script writes the LaTeX tables used directly by
paper/698db809eb4942e6c97f225e/Sections/experiment.tex.
"""

import glob
import json
import os
from typing import Any, Callable, Dict, Iterable, List, Optional

import numpy as np


RESULTS_DIR = os.path.join("results", "legacy")
TABLES_DIR = os.path.join("paper", "698db809eb4942e6c97f225e", "tables")
DEFAULT_DEFECT_NAMES = [
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Near-full",
    "Scratch",
    "Random",
]


def latest_file(pattern: str) -> Optional[str]:
    matches = glob.glob(os.path.join(RESULTS_DIR, pattern))
    return max(matches, key=os.path.getmtime) if matches else None


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_table(filename: str, lines: Iterable[str]) -> None:
    os.makedirs(TABLES_DIR, exist_ok=True)
    path = os.path.join(TABLES_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def latex_escape(text: str) -> str:
    return text.replace("_", "\\_")


def mean_std(values: List[float], digits: int = 4) -> str:
    return f"{np.mean(values):.{digits}f} $\\pm$ {np.std(values):.{digits}f}"


def count_satisfied(flags: List[bool]) -> str:
    return f"{sum(bool(flag) for flag in flags)}/{len(flags)}"


def critical_payload(metrics: Dict[str, Any]) -> Dict[str, Any]:
    return metrics["critical_defects"]


def num_samples(metrics: Dict[str, Any]) -> int:
    if "num_samples" in metrics:
        return int(metrics["num_samples"])

    first_class = next(iter(metrics["per_class_metrics"].values()))
    return int(
        first_class["true_positives"]
        + first_class["false_negatives"]
        + first_class["false_positives"]
        + first_class["true_negatives"]
    )


def predicted_labels_per_wafer(metrics: Dict[str, Any]) -> float:
    """Return the proportion of wafers with at least one positive critical prediction.

    For new experiment outputs this is stored directly in critical_defects.
    The fallback computes the old label-count metric from aggregate TP/FP counts
    (an overestimate that does not deduplicate per-wafer) and is only used for
    legacy JSON files that predate the wafer-count change.
    """
    crit = critical_payload(metrics)
    if "predicted_labels_per_wafer" in crit:
        return float(crit["predicted_labels_per_wafer"])
    # Legacy fallback — cannot compute true wafer count from aggregate data
    return float((crit["true_positives"] + crit["false_positives"]) / num_samples(metrics))


def build_model_tables(data: Dict[str, Any]) -> None:
    rows = []
    by_seed_rows = []
    for model_name, seed_entries in data["model_results"].items():
        for method_name in ["fixed_0.5", "crc_clt"]:
            metrics_list = []
            for entry in seed_entries:
                payload = entry[method_name]
                metrics = payload["test"] if method_name == "crc_clt" else payload
                metrics_list.append(metrics)
                by_seed_rows.append(
                    f"{entry['seed']} & {latex_escape(model_name)} & {latex_escape(method_name)} & "
                    f"{metrics['empirical_risk']:.4f} & "
                    f"{critical_payload(metrics)['recall']:.4f} & "
                    f"{critical_payload(metrics)['precision']:.4f} & "
                    f"{predicted_labels_per_wafer(metrics):.4f} \\\\"
                )

            rows.append(
                f"{latex_escape(model_name)} & {latex_escape(method_name)} & "
                f"{mean_std([m['empirical_risk'] for m in metrics_list])} & "
                f"{mean_std([critical_payload(m)['recall'] for m in metrics_list])} & "
                f"{mean_std([critical_payload(m)['precision'] for m in metrics_list])} & "
                f"{mean_std([predicted_labels_per_wafer(m) for m in metrics_list])} \\\\"
            )

    write_table(
        "table_model_main.tex",
        [
            "\\begin{tabular}{llcccc}",
            "\\toprule",
            "Backbone & Method & Test risk & Recall & Precision & Pred. labels/wafer \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
        ],
    )
    write_table(
        "table_model_by_seed.tex",
        [
            "\\begin{tabular}{rllcccc}",
            "\\toprule",
            "Seed & Backbone & Method & Test risk & Recall & Precision & Pred. labels/wafer \\\\",
            "\\midrule",
            *by_seed_rows,
            "\\bottomrule",
            "\\end{tabular}",
        ],
    )


def build_baseline_tables(data: Dict[str, Any]) -> None:
    method_names = [method["method"] for method in data["seed_results"][0]["methods"]]
    rows = []
    by_seed_rows = []
    for method_name in method_names:
        metrics_list = []
        for seed_result in data["seed_results"]:
            method_result = next(item for item in seed_result["methods"] if item["method"] == method_name)
            metrics = method_result["test"]
            metrics_list.append(metrics)
            by_seed_rows.append(
                f"{seed_result['seed']} & {latex_escape(method_name)} & "
                f"{metrics['empirical_risk']:.4f} & "
                f"{critical_payload(metrics)['recall']:.4f} & "
                f"{critical_payload(metrics)['precision']:.4f} & "
                f"{predicted_labels_per_wafer(metrics):.4f} \\\\"
            )

        rows.append(
            f"{latex_escape(method_name)} & "
            f"{mean_std([m['empirical_risk'] for m in metrics_list])} & "
            f"{mean_std([critical_payload(m)['recall'] for m in metrics_list])} & "
            f"{mean_std([critical_payload(m)['precision'] for m in metrics_list])} & "
            f"{mean_std([predicted_labels_per_wafer(m) for m in metrics_list])} \\\\"
        )

    write_table(
        "table_baseline_main.tex",
        [
            "\\begin{tabular}{lcccc}",
            "\\toprule",
            "Method & Test risk & Recall & Precision & Pred. labels/wafer \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
        ],
    )
    write_table(
        "table_baseline_by_seed.tex",
        [
            "\\begin{tabular}{rlcccc}",
            "\\toprule",
            "Seed & Method & Test risk & Recall & Precision & Pred. labels/wafer \\\\",
            "\\midrule",
            *by_seed_rows,
            "\\bottomrule",
            "\\end{tabular}",
        ],
    )


def iter_correction_results(data: Dict[str, Any], key: str) -> List[Any]:
    return [experiments[key] for experiments in data["experiments"].values() if key in experiments]


def build_correction_tables(data: Dict[str, Any]) -> None:
    first_seed = next(iter(data["experiments"].values()))
    method_names = [item["correction_method"] for item in first_seed["A_correction_comparison"]]
    rows = []
    by_seed_rows = []
    for method_name in method_names:
        method_results = []
        for experiments in data["experiments"].values():
            result = next(item for item in experiments["A_correction_comparison"] if item["correction_method"] == method_name)
            method_results.append(result)
            metrics = result["test"]
            by_seed_rows.append(
                f"{result['seed']} & {latex_escape(method_name)} & {result['adjusted_alpha']:.4f} & "
                f"{metrics['empirical_risk']:.4f} & "
                f"{critical_payload(metrics)['recall']:.4f} & "
                f"{critical_payload(metrics)['precision']:.4f} & "
                f"{predicted_labels_per_wafer(metrics):.4f} \\\\"
            )
        rows.append(
            f"{latex_escape(method_name)} & "
            f"{mean_std([r['adjusted_alpha'] for r in method_results])} & "
            f"{mean_std([r['test']['empirical_risk'] for r in method_results])} & "
            f"{mean_std([critical_payload(r['test'])['recall'] for r in method_results])} & "
            f"{mean_std([critical_payload(r['test'])['precision'] for r in method_results])} & "
            f"{mean_std([predicted_labels_per_wafer(r['test']) for r in method_results])} \\\\"
        )

    write_table(
        "table_correction_main.tex",
        [
            "\\begin{tabular}{lccccc}",
            "\\toprule",
            "Correction & Adjusted $\\alpha$ & Test risk & Recall & Precision & Pred. labels/wafer \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
        ],
    )
    write_table(
        "table_correction_by_seed.tex",
        [
            "\\begin{tabular}{rlccccc}",
            "\\toprule",
            "Seed & Correction & Adjusted $\\alpha$ & Test risk & Recall & Precision & Pred. labels/wafer \\\\",
            "\\midrule",
            *by_seed_rows,
            "\\bottomrule",
            "\\end{tabular}",
        ],
    )


def build_calsize_tables(data: Dict[str, Any]) -> None:
    experiments_by_seed = list(data["experiments"].values())
    if not experiments_by_seed or "C_calsize_sensitivity" not in experiments_by_seed[0]:
        return

    fractions = [item["cal_fraction"] for item in experiments_by_seed[0]["C_calsize_sensitivity"]]
    rows = []
    by_seed_rows = []
    for fraction in fractions:
        frac_results = []
        for experiments in experiments_by_seed:
            result = next(item for item in experiments["C_calsize_sensitivity"] if item["cal_fraction"] == fraction)
            frac_results.append(result)
            metrics = result["test"]
            by_seed_rows.append(
                f"{result['seed']} & {fraction:.2f} & {result['cal_size']} & "
                f"{result['correction_value']:.4f} & {metrics['empirical_risk']:.4f} & "
                f"{critical_payload(metrics)['recall']:.4f} & "
                f"{critical_payload(metrics)['precision']:.4f} & "
                f"{predicted_labels_per_wafer(metrics):.4f} \\\\"
            )
        rows.append(
            f"{fraction:.2f} & {int(round(np.mean([r['cal_size'] for r in frac_results])))} & "
            f"{mean_std([r['correction_value'] for r in frac_results])} & "
            f"{mean_std([r['test']['empirical_risk'] for r in frac_results])} & "
            f"{mean_std([critical_payload(r['test'])['recall'] for r in frac_results])} & "
            f"{mean_std([critical_payload(r['test'])['precision'] for r in frac_results])} & "
            f"{mean_std([predicted_labels_per_wafer(r['test']) for r in frac_results])} \\\\"
        )

    write_table(
        "table_calsize_main.tex",
        [
            "\\begin{tabular}{rcccccc}",
            "\\toprule",
            "Cal. fraction & Cal. size & Correction & Test risk & Recall & Precision & Pred. labels/wafer \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
        ],
    )
    write_table(
        "table_calsize_by_seed.tex",
        [
            "\\begin{tabular}{rrrccccc}",
            "\\toprule",
            "Seed & Cal. fraction & Cal. size & Correction & Test risk & Recall & Precision & Pred. labels/wafer \\\\",
            "\\midrule",
            *by_seed_rows,
            "\\bottomrule",
            "\\end{tabular}",
        ],
    )


def build_crosscal_tables(data: Dict[str, Any]) -> None:
    experiments_by_seed = [exps for exps in data["experiments"].values() if "B_kfold_cross_calibration" in exps]
    if not experiments_by_seed:
        return

    aggregation_names = list(experiments_by_seed[0]["B_kfold_cross_calibration"]["aggregation_results"].keys())
    rows = []
    by_seed_rows = []
    for aggregation_name in aggregation_names:
        agg_results = []
        for experiments in experiments_by_seed:
            seed_payload = experiments["B_kfold_cross_calibration"]
            result = seed_payload["aggregation_results"][aggregation_name]
            metrics = result["test"]
            agg_results.append(result)
            by_seed_rows.append(
                f"{seed_payload['seed']} & {latex_escape(aggregation_name)} & "
                f"{metrics['empirical_risk']:.4f} & "
                f"{critical_payload(metrics)['recall']:.4f} & "
                f"{critical_payload(metrics)['precision']:.4f} & "
                f"{result['mean_positive_rate']:.4f} \\\\"
            )
        rows.append(
            f"{latex_escape(aggregation_name)} & "
            f"{mean_std([r['test']['empirical_risk'] for r in agg_results])} & "
            f"{mean_std([critical_payload(r['test'])['recall'] for r in agg_results])} & "
            f"{mean_std([critical_payload(r['test'])['precision'] for r in agg_results])} & "
            f"{mean_std([r['mean_positive_rate'] for r in agg_results])} \\\\"
        )

    write_table(
        "table_crosscal_main.tex",
        [
            "\\begin{tabular}{lcccc}",
            "\\toprule",
            "Aggregation & Test risk & Recall & Precision & Positive rate \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
        ],
    )
    write_table(
        "table_crosscal_by_seed.tex",
        [
            "\\begin{tabular}{rlcccc}",
            "\\toprule",
            "Seed & Aggregation & Test risk & Recall & Precision & Positive rate \\\\",
            "\\midrule",
            *by_seed_rows,
            "\\bottomrule",
            "\\end{tabular}",
        ],
    )


def build_weighted_tables(data: Dict[str, Any]) -> None:
    scheme_names = list(data["summary"].keys())
    rows = []
    by_seed_rows = []
    for scheme_name in scheme_names:
        scheme_results = [seed_result["schemes"][scheme_name] for seed_result in data["seed_results"]]
        for seed_result, scheme in zip(data["seed_results"], scheme_results):
            metrics = scheme["test"]
            by_seed_rows.append(
                f"{seed_result['seed']} & {latex_escape(scheme_name)} & "
                f"{metrics['empirical_weighted_fnr']:.4f} & "
                f"{metrics['critical_recall']:.4f} & "
                f"{metrics['critical_precision']:.4f} & "
                f"{metrics['critical_defects']['predicted_labels_per_wafer']:.4f} & "
                f"{metrics['critical_defects']['wafer_review_rate']:.4f} \\\\"
            )
        rows.append(
            f"{latex_escape(scheme_name)} & "
            f"{mean_std([s['test']['empirical_weighted_fnr'] for s in scheme_results])} & "
            f"{mean_std([s['test']['critical_recall'] for s in scheme_results])} & "
            f"{mean_std([s['test']['critical_precision'] for s in scheme_results])} & "
            f"{mean_std([s['test']['critical_defects']['predicted_labels_per_wafer'] for s in scheme_results])} & "
            f"{mean_std([s['test']['critical_defects']['wafer_review_rate'] for s in scheme_results])} \\\\"
        )

    write_table(
        "table_weighted_main.tex",
        [
            "\\begin{tabular}{lccccc}",
            "\\toprule",
            "Weight scheme & Weighted risk & Recall & Precision & Pred. labels/wafer & Review rate \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
        ],
    )
    write_table(
        "table_weighted_by_seed.tex",
        [
            "\\begin{tabular}{rlccccc}",
            "\\toprule",
            "Seed & Weight scheme & Weighted risk & Recall & Precision & Pred. labels/wafer & Review rate \\\\",
            "\\midrule",
            *by_seed_rows,
            "\\bottomrule",
            "\\end{tabular}",
        ],
    )
    build_weighted_perclass_table(data)


def build_weighted_perclass_table(data: Dict[str, Any]) -> None:
    first_equal = data["seed_results"][0]["schemes"]["equal"]
    class_keys = list(first_equal["test"]["per_class_metrics"].keys())
    defect_names = {
        class_key: first_equal["test"]["per_class_metrics"][class_key].get(
            "name",
            DEFAULT_DEFECT_NAMES[int(class_key)] if int(class_key) < len(DEFAULT_DEFECT_NAMES) else f"class_{class_key}",
        )
        for class_key in class_keys
    }

    rows = []
    for class_key in class_keys:
        equal_entries = [seed["schemes"]["equal"] for seed in data["seed_results"]]
        manual_entries = [seed["schemes"]["manual_priority"] for seed in data["seed_results"]]

        def collect(entries: List[Dict[str, Any]], extractor: Callable[[Dict[str, Any]], float]) -> List[float]:
            return [float(extractor(entry)) for entry in entries]

        rows.append(
            f"{latex_escape(defect_names[class_key])} & "
            f"{int(round(np.mean(collect(equal_entries, lambda e: e['test']['per_class_metrics'][class_key]['support']))))} & "
            f"{mean_std(collect(equal_entries, lambda e: e['test']['per_class_metrics'][class_key]['weight']))} & "
            f"{mean_std(collect(manual_entries, lambda e: e['test']['per_class_metrics'][class_key]['weight']))} & "
            f"{mean_std(collect(equal_entries, lambda e: e['calibration']['per_class_lambdas'][class_key]))} & "
            f"{mean_std(collect(manual_entries, lambda e: e['calibration']['per_class_lambdas'][class_key]))} & "
            f"{mean_std(collect(equal_entries, lambda e: e['test']['per_class_metrics'][class_key]['fnr']))} & "
            f"{mean_std(collect(manual_entries, lambda e: e['test']['per_class_metrics'][class_key]['fnr']))} & "
            f"{mean_std(collect(equal_entries, lambda e: e['test']['per_class_metrics'][class_key]['risk_contribution']))} & "
            f"{mean_std(collect(manual_entries, lambda e: e['test']['per_class_metrics'][class_key]['risk_contribution']))} & "
            f"{mean_std(collect(equal_entries, lambda e: e['test']['per_class_metrics'][class_key]['predicted_labels_per_wafer']))} & "
            f"{mean_std(collect(manual_entries, lambda e: e['test']['per_class_metrics'][class_key]['predicted_labels_per_wafer']))} \\\\"
        )

    write_table(
        "table_weighted_perclass_equal_manual.tex",
        [
            "\\begin{tabular}{lccccccccccc}",
            "\\toprule",
            "Class & Support & $w_E$ & $w_M$ & $\\lambda_E$ & $\\lambda_M$ & FNR$_E$ & FNR$_M$ & Risk$_E$ & Risk$_M$ & Pred$_E$ & Pred$_M$ \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
        ],
    )


def main() -> None:
    baseline_path = latest_file("baseline_comparison_*.json")
    model_path = latest_file("model_comparison_*.json")
    correction_path = latest_file("calibration_strategy_comparison_*.json")
    weighted_path = latest_file("weighted_crc_*.json")

    if model_path:
        build_model_tables(load_json(model_path))
        print(f"model tables <- {model_path}")
    if baseline_path:
        build_baseline_tables(load_json(baseline_path))
        print(f"baseline tables <- {baseline_path}")
    if correction_path:
        correction_data = load_json(correction_path)
        build_correction_tables(correction_data)
        build_calsize_tables(correction_data)
        build_crosscal_tables(correction_data)
        print(f"calibration tables <- {correction_path}")
    if weighted_path:
        build_weighted_tables(load_json(weighted_path))
        print(f"weighted tables <- {weighted_path}")


if __name__ == "__main__":
    main()
