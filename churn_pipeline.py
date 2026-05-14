from __future__ import annotations

import argparse

from .churn_segmentation import run_churn_segmentation_report
from .config import PipelineConfig
from .data_io import read_dataset
from .eda import run_eda
from .explainability import (
    calculate_shap_values,
    extract_feature_importance,
    extract_permutation_importance,
)
from .feature_selection import run_feature_selection_report
from .features import infer_feature_spec, make_xy, save_feature_spec
from .scoring import score_unlabeled
from .training import load_model_bundle, train_and_evaluate
from .validation import (
    make_time_series_folds,
    split_labeled_scoring,
    stratified_subsample,
    temporal_train_validation_test_split,
)


def _temporal_split_with_subsample(labeled, config):
    """Делает временной сплит и приводит каждую часть к ограничению памяти."""

    train_df, validation_df, test_df = temporal_train_validation_test_split(
        labeled, config.validation_start, config.test_start,
    )
    if config.train_max_rows is not None:
        train_df = stratified_subsample(
            train_df, config.train_max_rows, config.random_state)
    if config.validation_max_rows is not None:
        validation_df = stratified_subsample(
            validation_df, config.validation_max_rows, config.random_state)
    if config.test_max_rows is not None:
        test_df = stratified_subsample(
            test_df, config.test_max_rows, config.random_state)
    return train_df, validation_df, test_df


def load_data(config: PipelineConfig):
    """Читает срез витрины признаков, нужный для текущего запуска."""

    return read_dataset(
        config.feature_store_database,
        config.feature_store_table,
        start_date=config.train_start,
        end_date=config.scoring_end,
    )


def run_stage(stage: str, config: PipelineConfig) -> None:
    """Запускает выбранную стадию конвейера модели."""

    df = load_data(config)
    labeled, scoring = split_labeled_scoring(
        df, config.scoring_start, config.scoring_end)

    if stage in {"eda", "all"}:
        run_eda(df, config.eda_dir)
        print(f"EDA artifacts saved to {config.eda_dir}")

    if stage in {"features", "all"}:
        spec = infer_feature_spec(labeled)
        save_feature_spec(spec, config.reports_dir)
        print(
            f"Feature spec saved to {config.reports_dir}. "
            f"Features: {len(spec.feature_columns)}, "
            f"numeric: {len(spec.numeric_columns)}, "
            f"categorical: {len(spec.categorical_columns)}")

    if stage in {"train", "all"}:
        train_df, validation_df, test_df = _temporal_split_with_subsample(
            labeled, config)
        cv_folds = make_time_series_folds(
            train_validation_df=train_df,
            n_folds=config.cv_folds,
            validation_days=config.cv_validation_days,
            gap_days=config.cv_gap_days,
        )
        _, _, metrics_df = train_and_evaluate(
            train_df=train_df,
            validation_df=validation_df,
            test_df=test_df,
            output_dir=config.models_dir,
            target_precision=config.target_precision,
            target_recall=config.target_recall,
            cv_folds=cv_folds,
            manual_threshold=config.manual_threshold,
            random_state=config.random_state,
        )
        print(metrics_df.to_string(index=False))
        print(f"Model artifacts saved to {config.models_dir}")

    if stage in {"feature-selection", "all"}:
        train_df, validation_df, test_df = _temporal_split_with_subsample(
            labeled, config)
        metrics_df, _ = run_feature_selection_report(
            train_df=train_df,
            validation_df=validation_df,
            test_df=test_df,
            output_dir=config.reports_dir,
            target_precision=config.target_precision,
            random_state=config.random_state,
        )
        print(metrics_df.to_string(index=False))
        print(f"Feature selection artifacts saved to {config.reports_dir}")

    if stage in {"explain", "all"}:
        bundle = load_model_bundle(config.models_dir / "best_model.joblib")
        extract_feature_importance(bundle["model"], config.reports_dir)
        _, _, test_df = _temporal_split_with_subsample(labeled, config)
        X_test, y_test = make_xy(test_df, bundle["feature_spec"], "is_churn")
        extract_permutation_importance(
            bundle["model"],
            X_test,
            y_test,
            config.reports_dir,
            random_state=config.random_state,
        )
        calculate_shap_values(
            bundle["model"],
            X_test,
            config.reports_dir,
            max_rows=500,
            random_state=config.random_state,
        )
        print(f"Explainability artifacts saved to {config.reports_dir}")

    if stage in {"segments", "all"}:
        bundle = load_model_bundle(config.models_dir / "best_model.joblib")
        train_df, _, _ = _temporal_split_with_subsample(labeled, config)
        threshold = (
            config.manual_threshold
            if config.manual_threshold is not None
            else float(bundle["threshold"])
        )
        profile, _ = run_churn_segmentation_report(
            train_df=train_df,
            model=bundle["model"],
            spec=bundle["feature_spec"],
            threshold=threshold,
            output_dir=config.reports_dir,
            random_state=config.random_state,
        )
        print(profile.to_string(index=False))
        print(f"Churn segmentation artifacts saved to {config.reports_dir}")

    if stage in {"score", "all"}:
        bundle = load_model_bundle(config.models_dir / "best_model.joblib")
        threshold = (
            config.manual_threshold
            if config.manual_threshold is not None
            else float(bundle["threshold"])
        )
        result = score_unlabeled(
            model=bundle["model"],
            scoring_df=scoring,
            spec=bundle["feature_spec"],
            threshold=threshold,
            output_dir=config.scoring_dir,
        )
        print(f"Scoring threshold: {threshold:.6f}")
        print(result.sort_values("churn_probability",
              ascending=False).head(20).to_string(index=False))
        print(f"Scoring artifacts saved to {config.scoring_dir}")


def parse_args() -> argparse.Namespace:
    """Разбирает аргументы командной строки."""

    parser = argparse.ArgumentParser(
        description="Run modular churn prediction ML pipeline.")
    parser.add_argument(
        "--stage",
        choices=[
            "eda",
            "features",
            "train",
            "feature-selection",
            "explain",
            "segments",
            "score",
            "all",
        ],
        default="all",
        help="Pipeline stage to run independently.",
    )
    parser.add_argument("--database", type=str, default=None,
                        help="ClickHouse database containing the feature store.")
    parser.add_argument("--table", type=str, default=None,
                        help="Feature store table name.")
    parser.add_argument("--train-start", type=str, default=None)
    parser.add_argument("--validation-start", type=str, default=None)
    parser.add_argument("--test-start", type=str, default=None)
    parser.add_argument("--scoring-start", type=str, default=None)
    parser.add_argument("--scoring-end", type=str, default=None)
    parser.add_argument("--target-precision", type=float, default=None)
    parser.add_argument("--target-recall", type=float, default=None)
    parser.add_argument(
        "--train-max-rows",
        type=int,
        default=None,
        help=(
            "Cap training rows via stratified subsampling. "
            "Defaults to 5_000_000 from config."
        ),
    )
    parser.add_argument(
        "--validation-max-rows",
        type=int,
        default=None,
        help="Cap validation rows via stratified subsampling. Defaults to 2_000_000.",
    )
    parser.add_argument(
        "--test-max-rows",
        type=int,
        default=None,
        help="Cap test rows via stratified subsampling. Defaults to 2_000_000.",
    )
    parser.add_argument("--cv-folds", type=int, default=None)
    parser.add_argument("--cv-validation-days", type=int, default=None)
    parser.add_argument("--cv-gap-days", type=int, default=None)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help=(
            "Manual threshold. If omitted, train selects it on validation "
            "and scoring uses the saved model threshold."
        ),
    )
    return parser.parse_args()


def main() -> None:
    """Собирает настройки и запускает конвейер."""

    args = parse_args()
    base = PipelineConfig()
    config = PipelineConfig(
        feature_store_database=args.database or base.feature_store_database,
        feature_store_table=args.table or base.feature_store_table,
        train_start=args.train_start or base.train_start,
        validation_start=args.validation_start or base.validation_start,
        test_start=args.test_start or base.test_start,
        scoring_start=args.scoring_start or base.scoring_start,
        scoring_end=args.scoring_end or base.scoring_end,
        target_precision=args.target_precision or base.target_precision,
        target_recall=args.target_recall or base.target_recall,
        train_max_rows=(
            args.train_max_rows if args.train_max_rows is not None
            else base.train_max_rows
        ),
        validation_max_rows=(
            args.validation_max_rows if args.validation_max_rows is not None
            else base.validation_max_rows
        ),
        test_max_rows=(
            args.test_max_rows if args.test_max_rows is not None
            else base.test_max_rows
        ),
        cv_folds=args.cv_folds or base.cv_folds,
        cv_validation_days=args.cv_validation_days or base.cv_validation_days,
        cv_gap_days=args.cv_gap_days or base.cv_gap_days,
        manual_threshold=args.threshold,
    )
    run_stage(args.stage, config)


if __name__ == "__main__":
    main()
