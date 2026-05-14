from __future__ import annotations

from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .config import RANDOM_STATE, TARGET, TARGET_RECALL
from .evaluation import (
    choose_threshold,
    confusion_matrix_frame,
    evaluate_predictions,
    save_evaluation_artifacts,
    threshold_to_dict,
)
from .features import (
    FeatureSpec,
    build_preprocessor,
    infer_feature_spec,
    make_xy,
)
from .validation import TimeSeriesFold, time_series_folds_summary


def _require_boosting_estimators() -> tuple[type, type, type]:
    """Проверяет доступность моделей бустинга."""

    missing: list[str] = []
    try:
        from xgboost import XGBClassifier
    except Exception:
        XGBClassifier = None
        missing.append("xgboost")
    try:
        from lightgbm import LGBMClassifier
    except Exception:
        LGBMClassifier = None
        missing.append("lightgbm")
    try:
        from catboost import CatBoostClassifier
    except Exception:
        CatBoostClassifier = None
        missing.append("catboost")

    if missing:
        raise ImportError(
            "The production model comparison requires a fixed model set. "
            f"Install missing packages before training: {', '.join(missing)}"
        )
    return XGBClassifier, LGBMClassifier, CatBoostClassifier


def get_baseline_models(random_state: int = RANDOM_STATE) -> dict[str, object]:
    """Создает набор базовых моделей."""

    (
        XGBClassifier,
        LGBMClassifier,
        CatBoostClassifier,
    ) = _require_boosting_estimators()
    models: dict[str, object] = {
        "logistic_regression": LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
            solver="liblinear",
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=180,
            max_depth=9,
            min_samples_leaf=20,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=160,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            scale_pos_weight=1.0,
            random_state=random_state,
            n_jobs=1,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            scale_pos_weight=1.0,
            random_state=random_state,
            n_jobs=1,
            verbose=-1,
        ),
        "catboost": CatBoostClassifier(
            iterations=180,
            depth=5,
            learning_rate=0.06,
            loss_function="Logloss",
            eval_metric="AUC",
            auto_class_weights="Balanced",
            random_seed=random_state,
            verbose=False,
            allow_writing_files=False,
        ),
    }
    return models


def _positive_class_weight(y: np.ndarray) -> float:
    """Считает вес класса оттока."""

    positives = float((y == 1).sum())
    negatives = float((y == 0).sum())
    if positives == 0:
        return 1.0
    return negatives / positives


def _clone_with_class_weight(estimator: object, y: np.ndarray) -> object:
    """Клонирует модель с весами."""

    model = clone(estimator)
    ratio = _positive_class_weight(y)
    supported_params = model.get_params(deep=False)
    if "scale_pos_weight" in supported_params:
        model.set_params(scale_pos_weight=ratio)
    return model


def select_best_model_name(metrics_df: pd.DataFrame) -> str:
    """Выбирает лучшую модель по метрикам."""

    data = metrics_df.copy()
    precision_flag = (
        "validation_target_precision_met"
        if "validation_target_precision_met" in data.columns
        else "threshold_target_precision_met"
    )
    if precision_flag in data.columns:
        eligible = data[data[precision_flag].astype(bool)].copy()
        if not eligible.empty:
            data = eligible

    metric_prefix = (
        "validation_" if "validation_recall" in data.columns else ""
    )
    sort_columns = [
        col
        for col in [
            f"{metric_prefix}recall",
            f"{metric_prefix}f1",
            f"{metric_prefix}roc_auc",
            f"{metric_prefix}pr_auc",
            f"{metric_prefix}precision",
        ]
        if col in data.columns
    ]
    selected = data.sort_values(sort_columns, ascending=False).iloc[0]
    return str(selected["model"])


def train_and_evaluate(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
    target_precision: float,
    target_recall: float = TARGET_RECALL,
    cv_folds: list[TimeSeriesFold] | None = None,
    manual_threshold: float | None = None,
    random_state: int = RANDOM_STATE,
) -> tuple[Pipeline, dict[str, object], pd.DataFrame]:
    """Обучает модели и сохраняет метрики."""

    if manual_threshold is not None and not 0 <= manual_threshold <= 1:
        raise ValueError(
            "manual_threshold must be between 0 and 1, "
            f"got {manual_threshold}")

    spec = infer_feature_spec(train_df)
    X_train, y_train = make_xy(train_df, spec, TARGET)
    X_validation, y_validation = make_xy(validation_df, spec, TARGET)
    X_test, y_test = make_xy(test_df, spec, TARGET)

    metrics_rows: list[dict[str, object]] = []
    cv_metrics_rows: list[dict[str, object]] = []
    validation_confusion_matrices: dict[str, pd.DataFrame] = {}
    train_confusion_matrices: dict[str, pd.DataFrame] = {}
    test_confusion_matrices: dict[str, pd.DataFrame] = {}
    trained: dict[str, Pipeline] = {}
    cv_source_df = pd.concat([train_df, validation_df], axis=0)

    for name, estimator in get_baseline_models(random_state).items():
        for fold in cv_folds or []:
            fold_train_df = cv_source_df.loc[fold.train_indices]
            fold_validation_df = cv_source_df.loc[fold.validation_indices]
            X_fold_train, y_fold_train = make_xy(fold_train_df, spec, TARGET)
            X_fold_validation, y_fold_validation = make_xy(
                fold_validation_df, spec, TARGET)
            fold_pipeline = Pipeline(
                steps=[
                    (
                        "preprocessor",
                        build_preprocessor(spec, scale_numeric=True),
                    ),
                    (
                        "model",
                        _clone_with_class_weight(estimator, y_fold_train),
                    ),
                ],
            )
            fold_pipeline.fit(X_fold_train, y_fold_train)
            y_fold_score = fold_pipeline.predict_proba(X_fold_validation)[:, 1]
            if manual_threshold is None:
                fold_threshold_result = choose_threshold(
                    y_fold_validation,
                    y_fold_score,
                    target_precision,
                )
                fold_threshold = fold_threshold_result.threshold
                fold_threshold_met = fold_threshold_result.target_precision_met
            else:
                fold_threshold = float(manual_threshold)
                fold_threshold_met = (
                    evaluate_predictions(
                        y_fold_validation,
                        y_fold_score,
                        fold_threshold,
                    )["precision"]
                    >= target_precision
                )
            fold_metrics = evaluate_predictions(
                y_fold_validation,
                y_fold_score,
                fold_threshold,
            )
            cv_metrics_rows.append(
                {
                    "model": name,
                    "fold": fold.fold,
                    "train_start": fold.train_start,
                    "train_end": fold.train_end,
                    "gap_start": fold.gap_start,
                    "gap_end": fold.gap_end,
                    "validation_start": fold.validation_start,
                    "validation_end": fold.validation_end,
                    "threshold": fold_threshold,
                    "precision": fold_metrics["precision"],
                    "recall": fold_metrics["recall"],
                    "f1": fold_metrics["f1"],
                    "roc_auc": fold_metrics["roc_auc"],
                    "pr_auc": fold_metrics["pr_auc"],
                    "target_precision_met": fold_threshold_met,
                    "target_recall_met": (
                        fold_metrics["recall"] >= target_recall
                    ),
                },
            )

        start = perf_counter()
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(spec, scale_numeric=True)),
                ("model", _clone_with_class_weight(estimator, y_train)),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_train_score = pipeline.predict_proba(X_train)[:, 1]
        y_validation_score = pipeline.predict_proba(X_validation)[:, 1]
        y_test_score = pipeline.predict_proba(X_test)[:, 1]
        if manual_threshold is None:
            threshold_result = choose_threshold(
                y_validation, y_validation_score, target_precision)
            threshold = threshold_result.threshold
            threshold_fields = threshold_to_dict(threshold_result)
            threshold_strategy = "auto_precision_constrained"
        else:
            threshold = float(manual_threshold)
            metrics_at_threshold = evaluate_predictions(
                y_validation, y_validation_score, threshold)
            threshold_fields = {
                "threshold": threshold,
                "precision": metrics_at_threshold["precision"],
                "recall": metrics_at_threshold["recall"],
                "f1": metrics_at_threshold["f1"],
                "target_precision_met": metrics_at_threshold["precision"] >=
                target_precision, }
            threshold_strategy = "manual"
        train_metrics = evaluate_predictions(y_train, y_train_score, threshold)
        validation_metrics = evaluate_predictions(
            y_validation, y_validation_score, threshold)
        test_metrics = evaluate_predictions(y_test, y_test_score, threshold)
        row = {
            "model": name,
            "fit_seconds": round(perf_counter() - start, 3),
            "threshold_strategy": threshold_strategy,
            "threshold": threshold,
            "positive_class_weight": _positive_class_weight(y_train),
            "train_precision": train_metrics["precision"],
            "train_recall": train_metrics["recall"],
            "train_f1": train_metrics["f1"],
            "train_roc_auc": train_metrics["roc_auc"],
            "train_pr_auc": train_metrics["pr_auc"],
            "validation_precision": validation_metrics["precision"],
            "validation_recall": validation_metrics["recall"],
            "validation_f1": validation_metrics["f1"],
            "validation_roc_auc": validation_metrics["roc_auc"],
            "validation_pr_auc": validation_metrics["pr_auc"],
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
            "test_f1": test_metrics["f1"],
            "test_roc_auc": test_metrics["roc_auc"],
            "test_pr_auc": test_metrics["pr_auc"],
            "validation_target_precision_met": (
                validation_metrics["precision"] >= target_precision
            ),
            "test_target_precision_met": (
                test_metrics["precision"] >= target_precision
            ),
            "validation_target_recall_met": (
                validation_metrics["recall"] >= target_recall
            ),
            "test_target_recall_met": test_metrics["recall"] >= target_recall,
            "threshold_source": "validation",
            "target_precision": target_precision,
            "target_recall": target_recall,
            "threshold_validation_precision": threshold_fields["precision"],
            "threshold_validation_recall": threshold_fields["recall"],
            "threshold_target_precision_met": threshold_fields[
                "target_precision_met"
            ],
        }
        row.update(
            {
                "roc_auc": test_metrics["roc_auc"],
                "pr_auc": test_metrics["pr_auc"],
                "precision": test_metrics["precision"],
                "recall": test_metrics["recall"],
                "f1": test_metrics["f1"],
                "threshold": threshold,
            }
        )
        metrics_rows.append(row)
        train_confusion_matrices[name] = confusion_matrix_frame(
            y_train, y_train_score, threshold)
        validation_confusion_matrices[name] = confusion_matrix_frame(
            y_validation, y_validation_score, threshold)
        test_confusion_matrices[name] = confusion_matrix_frame(
            y_test, y_test_score, threshold)
        trained[name] = pipeline

    save_evaluation_artifacts(
        metrics_rows,
        {f"train_{name}": matrix for name,
         matrix in train_confusion_matrices.items()} |
        {f"validation_{name}": matrix for name,
         matrix in validation_confusion_matrices.items()} |
        {f"test_{name}": matrix for name,
         matrix in test_confusion_matrices.items()},
        output_dir,)
    if cv_folds:
        time_series_folds_summary(cv_folds).to_csv(
            output_dir / "time_series_cv_folds.csv",
            index=False,
            encoding="utf-8-sig",
        )
    if cv_metrics_rows:
        cv_metrics_df = pd.DataFrame(cv_metrics_rows)
        cv_metrics_df.to_csv(
            output_dir / "time_series_cv_metrics.csv",
            index=False,
            encoding="utf-8-sig",
        )
    metrics_df = pd.DataFrame(metrics_rows).sort_values(
        [
            "validation_target_precision_met",
            "validation_target_recall_met",
            "validation_recall",
            "validation_f1",
            "validation_roc_auc",
            "validation_pr_auc",
            "validation_precision",
        ],
        ascending=False,
    )
    best_name = select_best_model_name(metrics_df)
    best_pipeline = trained[best_name]
    best_row = metrics_df.loc[metrics_df["model"] == best_name].iloc[0]

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best_pipeline,
            "feature_spec": spec,
            "best_model_name": best_name,
            "metrics": metrics_df,
            "threshold": float(best_row["threshold"]),
            "target_precision": target_precision,
            "target_recall": target_recall,
            "manual_threshold": manual_threshold,
            "threshold_strategy": str(best_row["threshold_strategy"]),
            "threshold_source": "validation",
        },
        output_dir / "best_model.joblib",
    )
    metrics_df.to_csv(output_dir / "metrics_table.csv",
                      index=False, encoding="utf-8-sig")
    _save_hyperparameter_recommendations(output_dir)
    return best_pipeline, {"feature_spec": spec,
                           "best_model_name": best_name}, metrics_df


def load_model_bundle(path: Path) -> dict[str, object]:
    """Загружает сохраненный bundle лучшей модели."""

    return joblib.load(path)


def _save_hyperparameter_recommendations(output_dir: Path) -> None:
    """Сохраняет краткую памятку по дальнейшему подбору параметров."""

    text = """# Hyperparameter tuning recommendation

Use tuning only after the feature set is fixed for the current experiment.
The practical strategy is:

1. Run the fixed model set first: RandomForest, XGBoost, LightGBM, CatBoost.
2. Tune only the best candidate, not every model.
3. Use temporal cross-validation by observation_date. Do not use random split.
4. Optimize recall under the target precision constraint.
5. Keep the grid compact:
   - XGBoost/CatBoost: depth 3-6, learning_rate 0.03-0.1.
   - RandomForest: max_depth 6-12, min_samples_leaf 10-50.
   - LogisticRegression: C 0.1-10, penalty l1/l2 with a compatible solver.
6. Retune only if model ranking or threshold behavior changes.
"""
    path = output_dir / "hyperparameter_tuning_recommendation.md"
    path.write_text(text, encoding="utf-8")


def main() -> None:
    """Запускает обучение."""

    from .churn_pipeline import run_stage
    from .config import PipelineConfig

    run_stage("train", PipelineConfig())


if __name__ == "__main__":
    main()
