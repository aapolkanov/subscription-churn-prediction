from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import (
    DATE_COLUMN,
    FEATURE_COLUMNS,
    TARGET,
)


@dataclass(frozen=True)
class TimeSeriesFold:
    """Описывает временную складку с зазором."""

    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    gap_start: pd.Timestamp
    gap_end: pd.Timestamp
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp
    train_indices: pd.Index
    validation_indices: pd.Index


def validate_required_columns(df: pd.DataFrame) -> None:
    """Проверяет обязательные колонки."""

    required = {DATE_COLUMN, TARGET}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Возвращает признаки модели в каноническом порядке (52 базовых + 7 производных)."""

    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Витрина не содержит {len(missing)} ожидаемых признаков: {missing}"
        )
    return list(FEATURE_COLUMNS)


def split_labeled_scoring(
    df: pd.DataFrame,
    scoring_start: str,
    scoring_end: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Делит витрину на размеченную часть и окно применения."""

    validate_required_columns(df)
    data = df.copy()
    data[DATE_COLUMN] = pd.to_datetime(data[DATE_COLUMN])
    scoring_start_ts = pd.Timestamp(scoring_start)
    scoring_end_ts = pd.Timestamp(
        scoring_end) if scoring_end is not None else None

    labeled = data[(data[DATE_COLUMN] < scoring_start_ts)
                   & data[TARGET].notna()].copy()
    scoring_mask = (data[DATE_COLUMN] >=
                    scoring_start_ts) & data[TARGET].isna()
    if scoring_end_ts is not None:
        if scoring_start_ts >= scoring_end_ts:
            raise ValueError(
                f"scoring_start must be before scoring_end. "
                f"scoring_start={scoring_start}, scoring_end={scoring_end}"
            )
        scoring_mask &= data[DATE_COLUMN] < scoring_end_ts
    scoring = data[scoring_mask].copy()

    if labeled.empty:
        raise ValueError("No labeled rows before scoring_start.")
    if scoring.empty:
        raise ValueError(
            "No scoring rows without target in configured scoring window.")
    return labeled, scoring


def temporal_train_test_split(
    labeled: pd.DataFrame,
    test_start: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Делит размеченные данные на обучение и проверку."""

    data = labeled.copy()
    data[DATE_COLUMN] = pd.to_datetime(data[DATE_COLUMN])
    test_start_ts = pd.Timestamp(test_start)

    train = data[data[DATE_COLUMN] < test_start_ts].copy()
    test = data[data[DATE_COLUMN] >= test_start_ts].copy()

    if train.empty or test.empty:
        date_range = (
            f"({data[DATE_COLUMN].min()}, {data[DATE_COLUMN].max()})"
        )
        raise ValueError(
            "Temporal split produced empty train or test. "
            f"test_start={test_start}, "
            f"date_range={date_range}")
    if train[DATE_COLUMN].max() >= test[DATE_COLUMN].min():
        raise ValueError("Temporal split is invalid: train overlaps test.")
    return train, test


def temporal_train_validation_test_split(
    labeled: pd.DataFrame,
    validation_start: str,
    test_start: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Делит размеченные данные на обучение, подбор порога и проверку."""

    data = labeled.copy()
    data[DATE_COLUMN] = pd.to_datetime(data[DATE_COLUMN])
    validation_start_ts = pd.Timestamp(validation_start)
    test_start_ts = pd.Timestamp(test_start)

    if validation_start_ts >= test_start_ts:
        raise ValueError(
            f"validation_start must be before test_start. "
            f"validation_start={validation_start}, test_start={test_start}"
        )

    train = data[data[DATE_COLUMN] < validation_start_ts].copy()
    validation = data[
        (data[DATE_COLUMN] >= validation_start_ts)
        & (data[DATE_COLUMN] < test_start_ts)
    ].copy()
    test = data[data[DATE_COLUMN] >= test_start_ts].copy()

    if train.empty or validation.empty or test.empty:
        date_range = (
            f"({data[DATE_COLUMN].min()}, {data[DATE_COLUMN].max()})"
        )
        raise ValueError(
            "Temporal train/validation/test split produced an empty part. "
            f"validation_start={validation_start}, test_start={test_start}, "
            f"date_range={date_range}")
    if train[DATE_COLUMN].max() >= validation[DATE_COLUMN].min():
        raise ValueError(
            "Temporal split is invalid: train overlaps validation.")
    if validation[DATE_COLUMN].max() >= test[DATE_COLUMN].min():
        raise ValueError(
            "Temporal split is invalid: validation overlaps test.")
    return train, validation, test


def stratified_subsample(
    df: pd.DataFrame,
    max_rows: int,
    random_state: int,
) -> pd.DataFrame:
    """Возвращает стратифицированный сэмпл выборки с сохранением доли положительного класса.

    Используется для приведения миллиардных временных срезов витрины к объёму,
    помещающемуся в RAM без потери репрезентативности по таргету.
    """

    if len(df) <= max_rows:
        return df
    positives = df[df[TARGET] == 1]
    negatives = df[df[TARGET] == 0]
    positive_share = len(positives) / len(df) if len(df) else 0.0
    positive_sample = min(len(positives), int(round(max_rows * positive_share)))
    negative_sample = max_rows - positive_sample
    sampled = pd.concat(
        [
            positives.sample(n=positive_sample, random_state=random_state),
            negatives.sample(n=negative_sample, random_state=random_state),
        ],
        axis=0,
    )
    return sampled.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def make_time_series_folds(
    train_validation_df: pd.DataFrame,
    n_folds: int,
    validation_days: int,
    gap_days: int,
) -> list[TimeSeriesFold]:
    """Строит временные складки для перекрестной проверки."""

    if n_folds < 1:
        raise ValueError(f"n_folds must be >= 1, got {n_folds}")
    if validation_days < 1:
        raise ValueError(
            f"validation_days must be >= 1, got {validation_days}")
    if gap_days < 0:
        raise ValueError(f"gap_days must be >= 0, got {gap_days}")

    data = train_validation_df.copy()
    data[DATE_COLUMN] = pd.to_datetime(data[DATE_COLUMN])
    min_date = data[DATE_COLUMN].min().normalize()
    max_date = data[DATE_COLUMN].max().normalize()
    validation_delta = pd.Timedelta(days=validation_days - 1)
    gap_delta = pd.Timedelta(days=gap_days)
    step_delta = pd.Timedelta(days=validation_days)

    last_validation_start = max_date - validation_delta
    first_validation_start = last_validation_start - step_delta * (n_folds - 1)
    if first_validation_start <= min_date + gap_delta:
        raise ValueError(
            "Not enough history to build time-series folds with requested "
            "parameters: "
            f"n_folds={n_folds}, validation_days={validation_days}, "
            f"gap_days={gap_days}, date_range=({min_date}, {max_date})")

    folds: list[TimeSeriesFold] = []
    for fold_idx in range(n_folds):
        validation_start = first_validation_start + step_delta * fold_idx
        validation_end = validation_start + validation_delta
        train_end = validation_start - gap_delta - pd.Timedelta(days=1)
        train_mask = data[DATE_COLUMN] <= train_end
        validation_mask = (
            (data[DATE_COLUMN] >= validation_start)
            & (data[DATE_COLUMN] <= validation_end)
        )
        train_indices = data.index[train_mask]
        validation_indices = data.index[validation_mask]
        if len(train_indices) == 0 or len(validation_indices) == 0:
            raise ValueError(
                f"Time-series fold {fold_idx + 1} produced an empty part.")
        folds.append(
            TimeSeriesFold(
                fold=fold_idx + 1,
                train_start=data.loc[train_indices, DATE_COLUMN].min(),
                train_end=data.loc[train_indices, DATE_COLUMN].max(),
                gap_start=train_end + pd.Timedelta(days=1),
                gap_end=validation_start - pd.Timedelta(days=1),
                validation_start=data.loc[validation_indices,
                                          DATE_COLUMN].min(),
                validation_end=data.loc[validation_indices, DATE_COLUMN].max(),
                train_indices=train_indices,
                validation_indices=validation_indices,
            )
        )
    return folds


def time_series_folds_summary(folds: list[TimeSeriesFold]) -> pd.DataFrame:
    """Формирует сводку временных складок."""

    rows = []
    for fold in folds:
        rows.append(
            {
                "fold": fold.fold,
                "train_start": fold.train_start,
                "train_end": fold.train_end,
                "gap_start": fold.gap_start,
                "gap_end": fold.gap_end,
                "validation_start": fold.validation_start,
                "validation_end": fold.validation_end,
                "train_rows": len(fold.train_indices),
                "validation_rows": len(fold.validation_indices),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """Печатает размеры выборок."""

    from .config import (
        DEFAULT_FEATURE_STORE_DATABASE,
        DEFAULT_FEATURE_STORE_TABLE,
        DEFAULT_TEST_START,
        DEFAULT_VALIDATION_START,
        SCORING_END,
        SCORING_START,
    )
    from .data_io import read_dataset

    df = read_dataset(DEFAULT_FEATURE_STORE_DATABASE, DEFAULT_FEATURE_STORE_TABLE)
    labeled, scoring = split_labeled_scoring(df, SCORING_START, SCORING_END)
    train, validation, test = temporal_train_validation_test_split(
        labeled,
        DEFAULT_VALIDATION_START,
        DEFAULT_TEST_START,
    )
    print(f"Labeled rows: {len(labeled):,}")
    print(f"Train rows: {len(train):,}")
    print(f"Validation rows: {len(validation):,}")
    print(f"Test rows: {len(test):,}")
    print(f"Scoring rows: {len(scoring):,}")


if __name__ == "__main__":
    main()
