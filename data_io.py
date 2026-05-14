from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from .config import DATE_COLUMN


def _validate_identifier(name: str, kind: str) -> None:
    """Проверяет корректность идентификатора SQL."""

    if not name.isidentifier():
        raise ValueError(
            f"ClickHouse {kind} name must be a valid identifier, got: {name!r}"
        )


def _get_clickhouse_client():
    """Создает клиент ClickHouse по параметрам окружения."""

    try:
        import clickhouse_connect
    except ImportError as exc:
        raise ImportError(
            "Чтение витрины признаков требует пакет clickhouse-connect. "
            "Установите его через 'pip install clickhouse-connect'."
        ) from exc

    return clickhouse_connect.get_client(
        host=os.environ.get("CH_HOST", "localhost"),
        port=int(os.environ.get("CH_PORT", "8443")),
        username=os.environ.get("CH_USER", "default"),
        password=os.environ.get("CH_PASSWORD", ""),
        secure=os.environ.get("CH_SECURE", "true").lower() == "true",
    )


def read_dataset(
    database: str,
    table: str,
    start_date: str | None = None,
    end_date: str | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    """Читает срез витрины признаков из ClickHouse и обогащает производными признаками.

    Фильтрация по диапазону дат выполняется на стороне ClickHouse и опирается на
    партиционирование по observation_date — в Python приходит только нужное окно.
    """

    _validate_identifier(database, kind="database")
    _validate_identifier(table, kind="table")

    client = _get_clickhouse_client()
    query = f"SELECT * FROM {database}.{table}"
    conditions: list[str] = []
    parameters: dict[str, str] = {}
    if start_date is not None:
        conditions.append(f"{DATE_COLUMN} >= %(start_date)s")
        parameters["start_date"] = str(start_date)
    if end_date is not None:
        conditions.append(f"{DATE_COLUMN} < %(end_date)s")
        parameters["end_date"] = str(end_date)
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    if limit is not None:
        query += f" LIMIT {int(limit)}"
    df = client.query_df(query, parameters=parameters)
    if DATE_COLUMN in df.columns:
        df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN])

    from .features import add_engineered_features

    return add_engineered_features(df)


def save_csv(df: pd.DataFrame, path: str | Path) -> None:
    """Сохраняет таблицу в CSV в кодировке UTF-8 с BOM."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def parse_args() -> argparse.Namespace:
    """Разбирает аргументы командной строки."""

    from .config import DEFAULT_FEATURE_STORE_DATABASE, DEFAULT_FEATURE_STORE_TABLE

    parser = argparse.ArgumentParser(
        description="Read churn feature store from ClickHouse and print a short summary.")
    parser.add_argument("--database", type=str,
                        default=DEFAULT_FEATURE_STORE_DATABASE)
    parser.add_argument("--table", type=str,
                        default=DEFAULT_FEATURE_STORE_TABLE)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    """Выводит сводку по витрине."""

    args = parse_args()
    df = read_dataset(args.database, args.table, args.limit)
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns):,}")
    print(f"Date range: {df[DATE_COLUMN].min()} .. {df[DATE_COLUMN].max()}")


if __name__ == "__main__":
    main()
