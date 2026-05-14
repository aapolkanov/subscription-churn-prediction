from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .config import RANDOM_STATE, TARGET
from .data_io import save_csv
from .evaluation import choose_threshold, evaluate_predictions
from .features import (
    FeatureSpec,
    add_engineered_features,
    build_preprocessor,
    infer_feature_spec,
    make_xy,
)


def _feature_names(pipeline: Pipeline) -> list[str]:
    """Возвращает имена признаков после предобработки."""

    preprocessor = pipeline.named_steps["preprocessor"]
    return list(preprocessor.get_feature_names_out())


def _selected_feature_names(pipeline: Pipeline) -> list[str]:
    """Возвращает признаки, оставленные selector-ом."""

    names = _feature_names(pipeline)
    selector = pipeline.named_steps.get("selector")
    if selector is None:
        return names
    return [
        name for name,
        selected in zip(
            names,
            selector.get_support()) if selected]


def _evaluate_pipeline(
    name: str,
    pipeline: Pipeline,
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    spec: FeatureSpec,
    target_precision: float,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Оценивает один способ отбора на подборе порога и проверке."""

    X_train, y_train = make_xy(train_df, spec, TARGET)
    X_validation, y_validation = make_xy(validation_df, spec, TARGET)
    X_test, y_test = make_xy(test_df, spec, TARGET)

    pipeline.fit(X_train, y_train)
    validation_score = pipeline.predict_proba(X_validation)[:, 1]
    test_score = pipeline.predict_proba(X_test)[:, 1]
    threshold_result = choose_threshold(
        y_validation, validation_score, target_precision)
    validation_metrics = evaluate_predictions(
        y_validation,
        validation_score,
        threshold_result.threshold,
    )
    test_metrics = evaluate_predictions(
        y_test, test_score, threshold_result.threshold)
    selected_features = _selected_feature_names(pipeline)

    metrics = {
        "method": name,
        "selected_feature_count": len(selected_features),
        "threshold": threshold_result.threshold,
        "validation_precision": validation_metrics["precision"],
        "validation_recall": validation_metrics["recall"],
        "validation_roc_auc": validation_metrics["roc_auc"],
        "validation_pr_auc": validation_metrics["pr_auc"],
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "test_roc_auc": test_metrics["roc_auc"],
        "test_pr_auc": test_metrics["pr_auc"],
        "target_precision_met": threshold_result.target_precision_met,
    }
    selected = pd.DataFrame(
        {
            "method": name,
            "rank": np.arange(1, len(selected_features) + 1),
            "feature": selected_features,
        }
    )
    return metrics, selected


def run_feature_selection_report(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
    target_precision: float,
    random_state: int = RANDOM_STATE,
    k_best: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Сравнивает способы отбора признаков."""

    spec = infer_feature_spec(train_df)
    train_features = add_engineered_features(train_df)
    base_estimator = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=1000,
        random_state=random_state,
        solver="liblinear",
    )
    embedded_estimator = RandomForestClassifier(
        n_estimators=120,
        max_depth=8,
        min_samples_leaf=25,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=1,
    )
    transformed_feature_count = len(
        build_preprocessor(spec, scale_numeric=True).fit(
            train_features[spec.feature_columns]).get_feature_names_out()
    )
    k_best = min(k_best, transformed_feature_count)

    candidates = {
        "all_features_logreg": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(spec, scale_numeric=True)),
                ("model", clone(base_estimator)),
            ]
        ),
        "select_k_best_f_classif": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(spec, scale_numeric=True)),
                ("selector", SelectKBest(score_func=f_classif, k=k_best)),
                ("model", clone(base_estimator)),
            ]
        ),
        "tree_embedded_select_from_model": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(spec, scale_numeric=True)),
                (
                    "selector",
                    SelectFromModel(
                        estimator=embedded_estimator,
                        threshold="median",
                    ),
                ),
                ("model", clone(base_estimator)),
            ]
        ),
    }

    metrics_rows: list[dict[str, object]] = []
    selected_frames: list[pd.DataFrame] = []
    for method, pipeline in candidates.items():
        metrics, selected = _evaluate_pipeline(
            method,
            pipeline,
            train_df,
            validation_df,
            test_df,
            spec,
            target_precision,
        )
        metrics_rows.append(metrics)
        selected_frames.append(selected)

    metrics_df = pd.DataFrame(metrics_rows).sort_values(
        ["target_precision_met", "test_recall", "test_pr_auc", "test_roc_auc"],
        ascending=False,
    )
    selected_df = pd.concat(selected_frames, axis=0, ignore_index=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(metrics_df, output_dir / "feature_selection_metrics.csv")
    save_csv(selected_df, output_dir /
             "feature_selection_selected_features.csv")
    return metrics_df, selected_df


def main() -> None:
    """Запускает стадию отбора признаков."""

    from .churn_pipeline import run_stage
    from .config import PipelineConfig

    run_stage("feature-selection", PipelineConfig())


if __name__ == "__main__":
    main()
