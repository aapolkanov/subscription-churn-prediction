from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(frozen=True)
class ThresholdResult:
    """Хранит выбранный порог и метрики на нем."""

    threshold: float
    precision: float
    recall: float
    f1: float
    target_precision_met: bool


def choose_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_precision: float,
) -> ThresholdResult:
    """Выбирает порог с максимальной полнотой при заданной точности."""

    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    candidates = []
    for idx, threshold in enumerate(thresholds):
        p = float(precision[idx])
        r = float(recall[idx])
        if p >= target_precision:
            f1 = 0.0 if p + r == 0 else 2 * p * r / (p + r)
            candidates.append((r, f1, float(threshold), p))

    if candidates:
        recall_value, f1_value, threshold, precision_value = max(
            candidates, key=lambda x: (x[0], x[1]))
        return ThresholdResult(
            threshold,
            precision_value,
            recall_value,
            f1_value,
            True)

    f1_scores = []
    for idx, threshold in enumerate(thresholds):
        p = float(precision[idx])
        r = float(recall[idx])
        f1 = 0.0 if p + r == 0 else 2 * p * r / (p + r)
        f1_scores.append((f1, float(threshold), p, r))
    f1_value, threshold, precision_value, recall_value = max(
        f1_scores, key=lambda x: x[0])
    return ThresholdResult(
        threshold,
        precision_value,
        recall_value,
        f1_value,
        False)


def evaluate_predictions(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Считает ROC-AUC, PR-AUC и метрики на выбранном пороге."""

    y_pred = (y_score >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
    }


def confusion_matrix_frame(
        y_true: np.ndarray,
        y_score: np.ndarray,
        threshold: float) -> pd.DataFrame:
    """Строит матрицу ошибок в виде таблицы."""

    y_pred = (y_score >= threshold).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return pd.DataFrame(
        matrix, index=[
            "actual_0", "actual_1"], columns=[
            "pred_0", "pred_1"])


def save_evaluation_artifacts(
    metrics: list[dict[str, float | str | bool]],
    confusion_matrices: dict[str, pd.DataFrame],
    output_dir: Path,
) -> None:
    """Сохраняет таблицу метрик и confusion matrix по моделям."""

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).sort_values(
        ["precision", "roc_auc"],
        ascending=False).to_csv(
        output_dir / "metrics_table.csv", index=False, encoding="utf-8-sig",)
    for model_name, matrix in confusion_matrices.items():
        matrix.to_csv(
            output_dir /
            f"confusion_matrix_{model_name}.csv",
            encoding="utf-8-sig")


def threshold_to_dict(result: ThresholdResult) -> dict[str, float | bool]:
    """Преобразует результат выбора порога в словарь."""

    return asdict(result)


def main() -> None:
    """Печатает подсказку по запуску."""

    print(
        "Evaluation utilities are available for imports. "
        "Use 'python -m src.churn_pipeline --stage train'.")


if __name__ == "__main__":
    main()
