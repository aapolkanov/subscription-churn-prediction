from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .validation import get_feature_columns


@dataclass(frozen=True)
class FeatureSpec:
    """Описывает итоговый набор числовых и категориальных признаков."""

    feature_columns: list[str]
    numeric_columns: list[str]
    categorical_columns: list[str]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет простые признаки риска без утечки будущих данных."""

    data = df.copy()

    if {"current_price", "active_days_28d"}.issubset(data.columns):
        data["price_per_active_day_28d"] = (
            data["current_price"].astype(float)
            / data["active_days_28d"].astype(float).clip(lower=1.0)
        ).round(4)

    if {"drop_rate_28d", "completion_rate_28d"}.issubset(data.columns):
        data["drop_rate_relative"] = (
            data["drop_rate_28d"].astype(float)
            / data["completion_rate_28d"].astype(float).clip(lower=0.01)
        ).round(4)

    if {"catalog_to_watch_ratio", "sessions_without_watch_share",
            "empty_search_share"}.issubset(data.columns):
        data["content_search_friction_score"] = (
            data["catalog_to_watch_ratio"].astype(float)
            + data["sessions_without_watch_share"].astype(float)
            + data["empty_search_share"].astype(float)
        ).round(4)

    if {"playback_errors_28d", "support_tickets_30d",
            "complaint_after_ticket"}.issubset(data.columns):
        data["technical_friction_score"] = (
            data["playback_errors_28d"].astype(float)
            + data["support_tickets_30d"].astype(float)
            + data["complaint_after_ticket"].astype(float)
        ).round(4)

    if {"days_since_last_watch", "watch_ratio_7_vs_28",
            "sessions_ratio_7_vs_28",
            "active_days_trend_28d"}.issubset(data.columns):
        data["engagement_decay_score"] = (
            data["days_since_last_watch"].astype(float) / 28.0
            + (1.0 - data["watch_ratio_7_vs_28"].astype(float)).clip(lower=0)
            + (1.0 - data["sessions_ratio_7_vs_28"].astype(float)).clip(
                lower=0)
            + (-data["active_days_trend_28d"].astype(float)).clip(lower=0)
        ).round(4)

    if {"current_price", "tariff_value_used",
            "visited_tariffs_page_30d"}.issubset(data.columns):
        data["tariff_mismatch_score"] = (
            (1.0 - data["tariff_value_used"].astype(float))
            * np.log1p(data["current_price"].astype(float))
            + data["visited_tariffs_page_30d"].astype(float)
        ).round(4)

    if {"failed_payments_count_90d", "payment_method_changed_90d",
            "last_payment_status_success"}.issubset(data.columns):
        data["payment_instability_score"] = (
            data["failed_payments_count_90d"].astype(float)
            + data["payment_method_changed_90d"].astype(float)
            + (1.0 - data["last_payment_status_success"].astype(float))
        ).round(4)

    return data


def infer_feature_spec(df: pd.DataFrame) -> FeatureSpec:
    """Определяет признаки модели и их типы после обогащения."""

    data = add_engineered_features(df)
    feature_columns = get_feature_columns(data)
    numeric_columns = [
        col for col in feature_columns if pd.api.types.is_numeric_dtype(
            data[col])]
    categorical_columns = [
        col for col in feature_columns if col not in numeric_columns]
    return FeatureSpec(feature_columns, numeric_columns, categorical_columns)


def save_feature_spec(spec: FeatureSpec, output_dir: Path) -> None:
    """Сохраняет описание признаков в CSV."""

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for col in spec.feature_columns:
        rows.append({"feature": col, "feature_type": "numeric"
                     if col in spec.numeric_columns else "categorical", })
    pd.DataFrame(rows).to_csv(output_dir / "feature_spec.csv",
                              index=False, encoding="utf-8-sig")


def _make_one_hot_encoder() -> OneHotEncoder:
    """Создает кодировщик категорий для разных версий sklearn."""

    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(
        spec: FeatureSpec,
        scale_numeric: bool = True) -> ColumnTransformer:
    """Собирает предобработку числовых и категориальных признаков."""

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", _make_one_hot_encoder()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), spec.numeric_columns),
            ("cat", categorical_pipeline, spec.categorical_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_xy(df: pd.DataFrame, spec: FeatureSpec,
            target: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Возвращает матрицу признаков и бинарную цель."""

    data = add_engineered_features(df)
    return data[spec.feature_columns].copy(
    ), data[target].astype(int).to_numpy()


def main() -> None:
    """Печатает размер текущего набора признаков."""

    from .config import (
        DEFAULT_FEATURE_STORE_DATABASE,
        DEFAULT_FEATURE_STORE_TABLE,
        TARGET,
    )
    from .data_io import read_dataset

    df = read_dataset(
        DEFAULT_FEATURE_STORE_DATABASE,
        DEFAULT_FEATURE_STORE_TABLE,
        limit=5000,
    )
    labeled = df[df[TARGET].notna()].copy()
    spec = infer_feature_spec(labeled)
    print(f"Feature columns: {len(spec.feature_columns)}")
    print(f"Numeric columns: {len(spec.numeric_columns)}")
    print(f"Categorical columns: {len(spec.categorical_columns)}")


if __name__ == "__main__":
    main()
