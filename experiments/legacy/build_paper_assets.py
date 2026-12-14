"""
构建论文资产

从 results/legacy 目录中读取最新实验结果，生成:
- LaTeX 表格 (.tex)
- PNG 图 (.png)

默认读取的实验:
- baseline_comparison_*.json
- calibration_strategy_comparison_*.json
- alpha_sweep_*.json
- weighted_crc_*.json
- model_comparison_*.json
"""

import os
import json
import glob
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np


RESULTS_DIR = os.path.join("results", "legacy")
ASSETS_DIR = os.path.join("results", "paper_assets")
TABLES_DIR = os.path.join(ASSETS_DIR, "tables")
FIGURES_DIR = os.path.join(ASSETS_DIR, "figures")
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


def ensure_dirs():
    os.makedirs(TABLES_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)


def write_text(path: str, content: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def latex_escape(text: str) -> str:
    return text.replace("_", "\\_")


def format_mean_std(metric: Dict[str, float], digits: int = 4) -> str:
    return f"{metric['mean']:.{digits}f} $\\pm$ {metric['std']:.{digits}f}"


def get_defect_label(per_class_metrics: Dict[str, Any], class_index: int) -> str:
    metric = per_class_metrics.get(str(class_index), {})
    name = metric.get("name", DEFAULT_DEFECT_NAMES[class_index] if class_index < len(DEFAULT_DEFECT_NAMES) else f"class_{class_index}")
    return latex_escape(name)


def mean_std_cell(values: List[float], digits: int = 3) -> str:
    return f"{np.mean(values):.{digits}f} $\\pm$ {np.std(values):.{digits}f}"


def write_latex_matrix_table(
    row_labels: List[str],
    column_labels: List[str],
    value_map: Dict[str, Dict[str, str]],
    output_filename: str,
):
    column_spec = "l" + "c" * len(column_labels)
    latex_newline = " " + "\\" * 2
    rows = []
    for row_label in row_labels:
        row_cells = [row_label] + [value_map[row_label][column_label] for column_label in column_labels]
        rows.append(" & ".join(row_cells) + latex_newline)
    table = "\n".join([
        f"\\begin{{tabular}}{{{column_spec}}}",
        "\\toprule",
        "Defect & " + " & ".join(column_labels) + latex_newline,
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
    ])
    write_text(os.path.join(TABLES_DIR, output_filename), table)


def build_baseline_table(data: Dict[str, Any]):
    rows = []
    for method_name, metrics in data["summary"].items():
        rows.append(
            f"{latex_escape(method_name)} & "
            f"{format_mean_std(metrics['test_empirical_risk'], 4)} & "
            f"{format_mean_std(metrics['test_recall'], 4)} & "
            f"{format_mean_std(metrics['test_precision'], 4)} & "
            f"{metrics['risk_satisfied_rate']:.0%} \\\\"
        )
    table = "\n".join([
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Method & Test risk & Recall & Precision & Satisfied rate \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
    ])
    write_text(os.path.join(TABLES_DIR, "table_baseline_comparison.tex"), table)


def build_correction_table(data: Dict[str, Any]):
    collector: Dict[str, Dict[str, List[float]]] = {}
    for seed_key, experiments in data["experiments"].items():
        for result in experiments["A_correction_comparison"]:
            method = result["correction_method"]
            collector.setdefault(method, {"risk": [], "recall": [], "precision": [], "sat": []})
            collector[method]["risk"].append(result["test"]["empirical_risk"])
            collector[method]["recall"].append(result["test"]["critical_defects"]["recall"])
            collector[method]["precision"].append(result["test"]["critical_defects"]["precision"])
            collector[method]["sat"].append(float(result["test"]["risk_satisfied"]))

    rows = []
    for method, values in collector.items():
        rows.append(
            f"{latex_escape(method)} & "
            f"{np.mean(values['risk']):.4f} $\\pm$ {np.std(values['risk']):.4f} & "
            f"{np.mean(values['recall']):.4f} $\\pm$ {np.std(values['recall']):.4f} & "
            f"{np.mean(values['precision']):.4f} $\\pm$ {np.std(values['precision']):.4f} & "
            f"{np.mean(values['sat']):.0%} \\\\"
        )
    table = "\n".join([
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Correction & Test risk & Recall & Precision & Satisfied rate \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
    ])
    write_text(os.path.join(TABLES_DIR, "table_correction_comparison.tex"), table)


def build_model_table(data: Dict[str, Any]):
    rows = []
    for model_name, methods in data["summary"].items():
        for method_name, metrics in methods.items():
            rows.append(
                f"{latex_escape(model_name)} & {latex_escape(method_name)} & "
                f"{format_mean_std(metrics['test_empirical_risk'], 4)} & "
                f"{format_mean_std(metrics['test_recall'], 4)} & "
                f"{format_mean_std(metrics['test_precision'], 4)} & "
                f"{metrics['risk_satisfied_rate']:.0%} \\\\"
            )
    table = "\n".join([
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Backbone & Method & Test risk & Recall & Precision & Satisfied rate \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
    ])
    write_text(os.path.join(TABLES_DIR, "table_model_comparison.tex"), table)


def build_weighted_table(data: Dict[str, Any]):
    rows = []
    for scheme_name, metrics in data["summary"].items():
        rows.append(
            f"{latex_escape(scheme_name)} & "
            f"{format_mean_std(metrics['test_empirical_weighted_fnr'], 4)} & "
            f"{format_mean_std(metrics['critical_recall'], 4)} & "
            f"{format_mean_std(metrics['critical_precision'], 4)} & "
            f"{metrics['risk_satisfied_rate']:.0%} \\\\"
        )
    table = "\n".join([
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Weight scheme & Weighted risk & Recall & Precision & Satisfied rate \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
    ])
    write_text(os.path.join(TABLES_DIR, "table_weighted_crc.tex"), table)


def build_baseline_per_class_tables(data: Dict[str, Any]):
    method_names = [method_result["method"] for method_result in data["seed_results"][0]["methods"]]
    first_metrics = data["seed_results"][0]["methods"][0]["test"]["per_class_metrics"]
    defect_labels = [
        latex_escape(first_metrics[str(class_index)]["name"])
        for class_index in range(len(first_metrics))
    ]
    class_keys = [str(class_index) for class_index in range(len(first_metrics))]

    metric_extractors = {
        "recall": lambda method_result, class_key: method_result["test"]["per_class_metrics"][class_key]["recall"],
        "precision": lambda method_result, class_key: method_result["test"]["per_class_metrics"][class_key]["precision"],
        "threshold": lambda method_result, class_key: method_result["thresholds"][class_key],
        "risk": lambda method_result, class_key: method_result["test"]["per_class_metrics"][class_key]["risk_contribution"],
    }

    for metric_name, extractor in metric_extractors.items():
        value_map = {label: {} for label in defect_labels}
        for label, class_key in zip(defect_labels, class_keys):
            for method_name in method_names:
                values = []
                for seed_result in data["seed_results"]:
                    method_result = next(result for result in seed_result["methods"] if result["method"] == method_name)
                    values.append(float(extractor(method_result, class_key)))
                value_map[label][latex_escape(method_name)] = mean_std_cell(values)
        write_latex_matrix_table(
            defect_labels,
            [latex_escape(method_name) for method_name in method_names],
            value_map,
            f"table_baseline_per_class_{metric_name}.tex",
        )


def build_correction_per_class_tables(data: Dict[str, Any]):
    method_names = [result["correction_method"] for result in data["experiments"][next(iter(data["experiments"]))]["A_correction_comparison"]]
    first_result = data["experiments"][next(iter(data["experiments"]))]["A_correction_comparison"][0]
    first_metrics = first_result["test"]["per_class_metrics"]
    defect_labels = [latex_escape(first_metrics[str(class_index)]["name"]) for class_index in range(len(first_metrics))]
    class_keys = [str(class_index) for class_index in range(len(first_metrics))]

    metric_extractors = {
        "recall": lambda result, class_key: result["test"]["per_class_metrics"][class_key]["recall"],
        "precision": lambda result, class_key: result["test"]["per_class_metrics"][class_key]["precision"],
        "threshold": lambda result, class_key: result["calibration"]["per_class_lambdas"][class_key],
        "risk": lambda result, class_key: result["test"]["per_class_metrics"][class_key]["risk_contribution"],
    }

    for metric_name, extractor in metric_extractors.items():
        value_map = {label: {} for label in defect_labels}
        for label, class_key in zip(defect_labels, class_keys):
            for method_name in method_names:
                values = []
                for experiments in data["experiments"].values():
                    result = next(item for item in experiments["A_correction_comparison"] if item["correction_method"] == method_name)
                    values.append(float(extractor(result, class_key)))
                value_map[label][latex_escape(method_name)] = mean_std_cell(values)
        write_latex_matrix_table(
            defect_labels,
            [latex_escape(method_name) for method_name in method_names],
            value_map,
            f"table_correction_per_class_{metric_name}.tex",
        )


def build_calsize_per_class_tables(data: Dict[str, Any]):
    first_experiment = data["experiments"][next(iter(data["experiments"]))]
    if "C_calsize_sensitivity" not in first_experiment:
        return

    first_result = first_experiment["C_calsize_sensitivity"][0]
    first_metrics = first_result["test"]["per_class_metrics"]
    defect_labels = [latex_escape(first_metrics[str(class_index)]["name"]) for class_index in range(len(first_metrics))]
    class_keys = [str(class_index) for class_index in range(len(first_metrics))]
    fractions = [result["cal_fraction"] for result in first_experiment["C_calsize_sensitivity"]]
    column_labels = [latex_escape(f"frac={fraction:.2f}") for fraction in fractions]

    metric_extractors = {
        "recall": lambda result, class_key: result["test"]["per_class_metrics"][class_key]["recall"],
        "precision": lambda result, class_key: result["test"]["per_class_metrics"][class_key]["precision"],
        "threshold": lambda result, class_key: result["per_class_lambdas"][class_key],
        "risk": lambda result, class_key: result["test"]["per_class_metrics"][class_key]["risk_contribution"],
    }

    for metric_name, extractor in metric_extractors.items():
        value_map = {label: {} for label in defect_labels}
        for label, class_key in zip(defect_labels, class_keys):
            for fraction in fractions:
                values = []
                for experiments in data["experiments"].values():
                    result = next(item for item in experiments.get("C_calsize_sensitivity", []) if item["cal_fraction"] == fraction)
                    values.append(float(extractor(result, class_key)))
                value_map[label][latex_escape(f"frac={fraction:.2f}")] = mean_std_cell(values)
        write_latex_matrix_table(
            defect_labels,
            column_labels,
            value_map,
            f"table_calsize_per_class_{metric_name}.tex",
        )


def build_crosscal_per_class_tables(data: Dict[str, Any]):
    first_experiment = data["experiments"][next(iter(data["experiments"]))]
    if "B_kfold_cross_calibration" not in first_experiment:
        return

    first_b = first_experiment["B_kfold_cross_calibration"]
    aggregation_names = list(first_b["aggregation_results"].keys())
    first_metrics = first_b["aggregation_results"][aggregation_names[0]]["test"]["per_class_metrics"]
    defect_labels = [latex_escape(first_metrics[str(class_index)]["name"]) for class_index in range(len(first_metrics))]
    class_keys = [str(class_index) for class_index in range(len(first_metrics))]
    column_labels = [latex_escape(name) for name in aggregation_names]

    metric_extractors = {
        "recall": lambda agg_result, class_key: agg_result["test"]["per_class_metrics"][class_key]["recall"],
        "precision": lambda agg_result, class_key: agg_result["test"]["per_class_metrics"][class_key]["precision"],
        "risk": lambda agg_result, class_key: agg_result["test"]["per_class_metrics"][class_key]["risk_contribution"],
    }

    for metric_name, extractor in metric_extractors.items():
        value_map = {label: {} for label in defect_labels}
        for label, class_key in zip(defect_labels, class_keys):
            for aggregation_name in aggregation_names:
                values = []
                for experiments in data["experiments"].values():
                    if "B_kfold_cross_calibration" not in experiments:
                        continue
                    agg_result = experiments["B_kfold_cross_calibration"]["aggregation_results"][aggregation_name]
                    values.append(float(extractor(agg_result, class_key)))
                value_map[label][latex_escape(aggregation_name)] = mean_std_cell(values)
        write_latex_matrix_table(
            defect_labels,
            column_labels,
            value_map,
            f"table_crosscal_per_class_{metric_name}.tex",
        )


def build_crosscal_table(data: Dict[str, Any]):
    first_experiment = data["experiments"][next(iter(data["experiments"]))]
    if "B_kfold_cross_calibration" not in first_experiment:
        return

    aggregation_names = list(
        first_experiment["B_kfold_cross_calibration"]["aggregation_results"].keys()
    )
    rows = []
    for aggregation_name in aggregation_names:
        values = {"risk": [], "recall": [], "precision": [], "positive_rate": [], "sat": []}
        for experiments in data["experiments"].values():
            if "B_kfold_cross_calibration" not in experiments:
                continue
            agg_result = experiments["B_kfold_cross_calibration"]["aggregation_results"][aggregation_name]
            values["risk"].append(agg_result["test"]["empirical_risk"])
            values["recall"].append(agg_result["test"]["critical_defects"]["recall"])
            values["precision"].append(agg_result["test"]["critical_defects"]["precision"])
            values["positive_rate"].append(agg_result["mean_positive_rate"])
            values["sat"].append(float(agg_result["test"]["risk_satisfied"]))

        rows.append(
            f"{latex_escape(aggregation_name)} & "
            f"{np.mean(values['risk']):.4f} $\\pm$ {np.std(values['risk']):.4f} & "
            f"{np.mean(values['recall']):.4f} $\\pm$ {np.std(values['recall']):.4f} & "
            f"{np.mean(values['precision']):.4f} $\\pm$ {np.std(values['precision']):.4f} & "
            f"{np.mean(values['positive_rate']):.4f} $\\pm$ {np.std(values['positive_rate']):.4f} & "
            f"{np.mean(values['sat']):.0%} \\\\"
        )

    table = "\n".join([
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Aggregation & Test risk & Recall & Precision & Positive rate & Satisfied rate \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
    ])
    write_text(os.path.join(TABLES_DIR, "table_crosscal_comparison.tex"), table)


def build_model_per_class_tables(data: Dict[str, Any]):
    model_names = list(data["model_results"].keys())
    method_names = ["fixed_0.5", "crc_clt"]
    first_model = model_names[0]
    first_entry = data["model_results"][first_model][0]
    first_metrics = first_entry["fixed_0.5"]["per_class_metrics"]
    defect_labels = [latex_escape(first_metrics[str(class_index)]["name"]) for class_index in range(len(first_metrics))]
    class_keys = [str(class_index) for class_index in range(len(first_metrics))]
    column_labels = [latex_escape(f"{model_name}:{method_name}") for model_name in model_names for method_name in method_names]

    for metric_name in ["recall", "precision", "risk"]:
        value_map = {label: {} for label in defect_labels}
        for label, class_key in zip(defect_labels, class_keys):
            for model_name in model_names:
                for method_name in method_names:
                    values = []
                    for entry in data["model_results"][model_name]:
                        payload = entry[method_name]
                        if method_name == "crc_clt":
                            payload = payload["test"]
                        field = "risk_contribution" if metric_name == "risk" else metric_name
                        values.append(float(payload["per_class_metrics"][class_key][field]))
                    value_map[label][latex_escape(f"{model_name}:{method_name}")] = mean_std_cell(values)
        write_latex_matrix_table(
            defect_labels,
            column_labels,
            value_map,
            f"table_model_per_class_{metric_name}.tex",
        )

    value_map = {label: {} for label in defect_labels}
    for label, class_key in zip(defect_labels, class_keys):
        for model_name in model_names:
            fixed_values = []
            crc_values = []
            for entry in data["model_results"][model_name]:
                fixed_values.append(float(entry["fixed_0.5"]["per_class_metrics"][class_key]["threshold"]))
                crc_values.append(float(entry["crc_clt"]["test"]["per_class_metrics"][class_key]["threshold"]))
            value_map[label][latex_escape(f"{model_name}:fixed_0.5")] = mean_std_cell(fixed_values)
            value_map[label][latex_escape(f"{model_name}:crc_clt")] = mean_std_cell(crc_values)
    write_latex_matrix_table(
        defect_labels,
        column_labels,
        value_map,
        "table_model_per_class_threshold.tex",
    )


def build_weighted_per_class_tables(data: Dict[str, Any]):
    scheme_names = list(data["summary"].keys())
    first_scheme = data["seed_results"][0]["schemes"][scheme_names[0]]
    first_metrics = first_scheme["test"]["per_class_metrics"]
    defect_labels = [get_defect_label(first_metrics, class_index) for class_index in range(len(first_metrics))]
    class_keys = [str(class_index) for class_index in range(len(first_metrics))]

    metric_extractors = {
        "recall": lambda scheme, class_key: scheme["test"]["per_class_metrics"][class_key]["recall"],
        "precision": lambda scheme, class_key: scheme["test"]["per_class_metrics"][class_key]["precision"],
        "threshold": lambda scheme, class_key: scheme["calibration"]["per_class_lambdas"][class_key],
        "risk": lambda scheme, class_key: scheme["test"]["per_class_metrics"][class_key].get(
            "risk_contribution",
            scheme["test"].get("per_class_risk_contribution", {}).get(class_key, 0.0),
        ),
    }

    for metric_name, extractor in metric_extractors.items():
        value_map = {label: {} for label in defect_labels}
        for label, class_key in zip(defect_labels, class_keys):
            for scheme_name in scheme_names:
                values = []
                for seed_result in data["seed_results"]:
                    scheme = seed_result["schemes"][scheme_name]
                    values.append(float(extractor(scheme, class_key)))
                value_map[label][latex_escape(scheme_name)] = mean_std_cell(values)
        write_latex_matrix_table(
            defect_labels,
            [latex_escape(scheme_name) for scheme_name in scheme_names],
            value_map,
            f"table_weighted_per_class_{metric_name}.tex",
        )


def plot_alpha_sweep_per_class(data: Dict[str, Any]):
    first_seed = data["seed_results"][0]
    class_keys = list(first_seed["alpha_results"][0]["crc_clt"]["test"]["per_class_metrics"].keys())
    defect_names = [
        first_seed["alpha_results"][0]["crc_clt"]["test"]["per_class_metrics"][class_key]["name"]
        for class_key in class_keys
    ]
    alphas = [result["alpha"] for result in first_seed["alpha_results"]]

    recall_matrix = np.zeros((len(class_keys), len(alphas)))
    threshold_matrix = np.zeros((len(class_keys), len(alphas)))
    for alpha_idx, alpha in enumerate(alphas):
        alpha_results = []
        for seed_result in data["seed_results"]:
            alpha_result = next(result for result in seed_result["alpha_results"] if result["alpha"] == alpha)
            alpha_results.append(alpha_result)
        for class_idx, class_key in enumerate(class_keys):
            recalls = [result["crc_clt"]["test"]["per_class_metrics"][class_key]["recall"] for result in alpha_results]
            thresholds = [result["crc_clt"]["selection"]["per_class_lambdas"][class_key] for result in alpha_results]
            recall_matrix[class_idx, alpha_idx] = np.mean(recalls)
            threshold_matrix[class_idx, alpha_idx] = np.mean(thresholds)

    for matrix, title, filename in [
        (recall_matrix, "Per-defect recall across alpha", "figure_alpha_sweep_per_class_recall.png"),
        (threshold_matrix, "Per-defect threshold across alpha", "figure_alpha_sweep_per_class_threshold.png"),
    ]:
        plt.figure(figsize=(8, 5))
        plt.imshow(matrix, aspect="auto", cmap="viridis")
        plt.xticks(np.arange(len(alphas)), [f"{alpha:.4f}" for alpha in alphas], rotation=20)
        plt.yticks(np.arange(len(defect_names)), defect_names)
        plt.colorbar()
        plt.xlabel("Alpha")
        plt.ylabel("Defect")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, filename), dpi=200)
        plt.close()


def plot_alpha_sweep(data: Dict[str, Any]):
    alpha_keys = sorted(data["summary"].keys(), key=lambda x: float(x.replace("alpha_", "")))
    alphas = [float(key.replace("alpha_", "")) for key in alpha_keys]
    risks = [data["summary"][key]["crc_clt"]["test_empirical_risk"]["mean"] for key in alpha_keys]
    recalls = [data["summary"][key]["crc_clt"]["test_recall"]["mean"] for key in alpha_keys]
    precisions = [data["summary"][key]["crc_clt"]["test_precision"]["mean"] for key in alpha_keys]

    plt.figure(figsize=(8, 5))
    plt.plot(alphas, risks, marker="o", label="Test risk")
    plt.plot(alphas, recalls, marker="s", label="Recall")
    plt.plot(alphas, precisions, marker="^", label="Precision")
    plt.xlabel("Risk budget alpha")
    plt.ylabel("Metric value")
    plt.title("CRC-CLT across risk budgets")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "figure_alpha_sweep.png"), dpi=200)
    plt.close()


def plot_correction_tradeoff(data: Dict[str, Any]):
    collector: Dict[str, Dict[str, List[float]]] = {}
    for experiments in data["experiments"].values():
        for result in experiments["A_correction_comparison"]:
            method = result["correction_method"]
            collector.setdefault(method, {"risk": [], "recall": []})
            collector[method]["risk"].append(result["test"]["empirical_risk"])
            collector[method]["recall"].append(result["test"]["critical_defects"]["recall"])

    plt.figure(figsize=(7, 5))
    for method, values in collector.items():
        plt.scatter(np.mean(values["risk"]), np.mean(values["recall"]), s=80, label=method)
    plt.xlabel("Test risk")
    plt.ylabel("Recall")
    plt.title("Finite-sample correction trade-off")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "figure_correction_tradeoff.png"), dpi=200)
    plt.close()


def plot_model_comparison(data: Dict[str, Any]):
    models = list(data["summary"].keys())
    crc_recall = [data["summary"][model]["crc_clt"]["test_recall"]["mean"] for model in models]
    fixed_recall = [data["summary"][model]["fixed_0.5"]["test_recall"]["mean"] for model in models]

    x = np.arange(len(models))
    width = 0.36
    plt.figure(figsize=(9, 5))
    plt.bar(x - width / 2, fixed_recall, width, label="fixed_0.5")
    plt.bar(x + width / 2, crc_recall, width, label="crc_clt")
    plt.xticks(x, models, rotation=20)
    plt.ylabel("Recall")
    plt.title("Backbone comparison on recall")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "figure_model_comparison.png"), dpi=200)
    plt.close()


def plot_weighted_crc(data: Dict[str, Any]):
    schemes = list(data["summary"].keys())
    recalls = [data["summary"][scheme]["critical_recall"]["mean"] for scheme in schemes]
    risks = [data["summary"][scheme]["test_empirical_weighted_fnr"]["mean"] for scheme in schemes]

    plt.figure(figsize=(8, 5))
    plt.scatter(risks, recalls, s=80)
    for x, y, label in zip(risks, recalls, schemes):
        plt.annotate(label, (x, y), textcoords="offset points", xytext=(5, 5))
    plt.xlabel("Weighted test risk")
    plt.ylabel("Critical recall")
    plt.title("Weighted CRC trade-off under different weight schemes")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "figure_weighted_crc.png"), dpi=200)
    plt.close()


def main():
    ensure_dirs()

    baseline_path = latest_file("baseline_comparison_*.json")
    correction_path = latest_file("calibration_strategy_comparison_*.json")
    alpha_path = latest_file("alpha_sweep_*.json")
    weighted_path = latest_file("weighted_crc_*.json")
    model_path = latest_file("model_comparison_*.json")

    if baseline_path:
        baseline_data = load_json(baseline_path)
        build_baseline_table(baseline_data)
        build_baseline_per_class_tables(baseline_data)
        print(f"baseline table <- {baseline_path}")

    if correction_path:
        correction_data = load_json(correction_path)
        build_correction_table(correction_data)
        build_correction_per_class_tables(correction_data)
        build_calsize_per_class_tables(correction_data)
        build_crosscal_table(correction_data)
        build_crosscal_per_class_tables(correction_data)
        plot_correction_tradeoff(correction_data)
        print(f"correction assets <- {correction_path}")

    if alpha_path:
        alpha_data = load_json(alpha_path)
        plot_alpha_sweep(alpha_data)
        plot_alpha_sweep_per_class(alpha_data)
        print(f"alpha figure <- {alpha_path}")

    if weighted_path:
        weighted_data = load_json(weighted_path)
        build_weighted_table(weighted_data)
        build_weighted_per_class_tables(weighted_data)
        plot_weighted_crc(weighted_data)
        print(f"weighted assets <- {weighted_path}")

    if model_path:
        model_data = load_json(model_path)
        build_model_table(model_data)
        build_model_per_class_tables(model_data)
        plot_model_comparison(model_data)
        print(f"model assets <- {model_path}")

    print(f"\n资产目录: {ASSETS_DIR}")


if __name__ == "__main__":
    main()
