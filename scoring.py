from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline

from .config import ID_COLUMNS
from .data_io import save_csv
from .explainability import explain_churn_reasons_with_shap
from .features import FeatureSpec, add_engineered_features


def score_unlabeled(
    model: Pipeline,
    scoring_df: pd.DataFrame,
    spec: FeatureSpec,
    threshold: float,
    output_dir: Path,
    max_shap_rows: int = 2000,
) -> pd.DataFrame:
    """Считает риск оттока для окна применения модели."""

    data = add_engineered_features(scoring_df)
    scores = model.predict_proba(data[spec.feature_columns])[:, 1]
    result = data[ID_COLUMNS].copy()
    result["churn_probability"] = scores
    result["is_high_risk"] = (
        result["churn_probability"] >= threshold).astype(int)

    shap_index = result.sort_values("churn_probability", ascending=False).index
    explanations = explain_churn_reasons_with_shap(
        model,
        data[spec.feature_columns],
        max_shap_rows=max_shap_rows,
        shap_index=shap_index,
    )
    result["predicted_churn_reason"] = explanations[
        "predicted_churn_reason"
    ].to_numpy()
    result["retention_offer"] = explanations["retention_offer"].to_numpy()
    result["reason_features"] = explanations["reason_features"].to_numpy()
    result["explanation_method"] = explanations[
        "explanation_method"
    ].to_numpy()

    output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(result.sort_values("churn_probability", ascending=False),
             output_dir / "scoring_predictions.csv")
    return result


def main() -> None:
    """Запускает стадию применения модели."""

    from .churn_pipeline import run_stage
    from .config import PipelineConfig

    run_stage("score", PipelineConfig())


if __name__ == "__main__":
    main()
