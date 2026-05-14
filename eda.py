from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import TARGET
from .data_io import save_csv
from .features import infer_feature_spec


def run_eda(df: pd.DataFrame, output_dir: Path) -> None:
    """Запускает исследовательские отчеты."""

    run_model_eda(df, output_dir / "model_eda")


def run_model_eda(df: pd.DataFrame, output_dir: Path) -> None:
    """Сохраняет анализ признаков."""

    output_dir.mkdir(parents=True, exist_ok=True)
    spec = infer_feature_spec(df)
    labeled = df[df[TARGET].notna()].copy()
    labeled[TARGET] = labeled[TARGET].astype(int)

    missing = pd.DataFrame(
        {
            "missing_count": df.isna().sum(),
            "missing_share": df.isna().mean(),
            "dtype": df.dtypes.astype(str),
        }
    ).sort_values(["missing_share", "missing_count"], ascending=False)
    missing.to_csv(output_dir / "missing_report.csv",
                   encoding="utf-8-sig", index_label="feature")

    df[spec.numeric_columns].describe(
        percentiles=[0.01, 0.05, 0.5, 0.95, 0.99],
    ).T.to_csv(
        output_dir / "numeric_distribution_report.csv",
        encoding="utf-8-sig",
        index_label="feature",
    )

    categorical_rows = []
    for col in spec.categorical_columns:
        for value, share in df[col].value_counts(
                normalize=True, dropna=False).head(20).items():
            categorical_rows.append(
                {"feature": col, "value": value, "share": share})
    save_csv(pd.DataFrame(categorical_rows), output_dir /
             "categorical_distribution_report.csv")

    influence_rows = []
    for col in spec.numeric_columns:
        churn_mean = labeled.loc[labeled[TARGET] == 1, col].mean()
        non_churn_mean = labeled.loc[labeled[TARGET] == 0, col].mean()
        influence_rows.append(
            {
                "feature": col,
                "churn_mean": churn_mean,
                "non_churn_mean": non_churn_mean,
                "absolute_delta": abs(churn_mean - non_churn_mean),
                "direction": churn_mean - non_churn_mean,
            }
        )
    save_csv(
        pd.DataFrame(influence_rows).sort_values(
            "absolute_delta", ascending=False),
        output_dir / "target_numeric_influence_report.csv",
    )

    _make_model_plots(labeled, output_dir)


def _make_model_plots(labeled: pd.DataFrame, output_dir: Path) -> None:
    """Строит базовые графики по целевой переменной."""

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    labeled[TARGET].value_counts(normalize=True).sort_index().plot(
        kind="bar", title="Target distribution")
    plt.tight_layout()
    plt.savefig(plots_dir / "target_distribution.png", dpi=140)
    plt.close()


def main() -> None:
    """Запускает стадию анализа данных."""

    from .churn_pipeline import run_stage
    from .config import PipelineConfig

    run_stage("eda", PipelineConfig())


if __name__ == "__main__":
    main()
