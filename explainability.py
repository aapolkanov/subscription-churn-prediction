from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance

from .data_io import save_csv


REASON_RULES = {
    "expensive": {
        "label": "expensive",
        "offer": "discount_50_percent",
        "features": [
            "current_price",
            "visited_subscription_page_30d",
            "support_tickets_billing_share"],
    },
    "tariff_mismatch": {
        "label": "tariff_mismatch",
        "offer": "cheaper_relevant_tariff",
        "features": [
            "tariff_value_used",
            "current_tariff",
            "visited_tariffs_page_30d"],
    },
    "engagement_decline": {
        "label": "engagement_decline",
        "offer": "extended_content_access",
        "features": [
            "active_days_trend_28d",
            "watch_ratio_7_vs_28",
            "sessions_ratio_7_vs_28"],
    },
    "content_dissatisfaction": {
        "label": "content_dissatisfaction",
        "offer": "extended_content_access",
        "features": [
            "catalog_to_watch_ratio",
            "sessions_without_watch_share",
            "empty_search_share"],
    },
    "technical_issues": {
        "label": "technical_issues",
        "offer": "discount_50_percent",
        "features": [
            "playback_errors_28d",
            "support_tickets_30d",
            "complaint_after_ticket"],
    },
    "situational_churn": {
        "label": "situational_churn",
        "offer": "subscription_sleep_mode",
        "features": [
            "previous_break_count",
            "previous_break_avg_duration",
            "had_previous_pause"],
    },
}


REASON_FEATURE_PATTERNS = {
    "expensive": [
        "current_price",
        "visited_subscription_page_30d",
        "support_tickets_billing_share",
        "payment_method",
        "failed_payments_count_90d",
    ],
    "tariff_mismatch": [
        "tariff_value_used",
        "current_tariff",
        "visited_tariffs_page_30d",
        "tariff_change_history",
        "days_to_next_payment",
    ],
    "engagement_decline": [
        "active_days",
        "watch_minutes_trend",
        "active_days_trend_28d",
        "visits_trend_28d",
        "sessions_ratio_7_vs_28",
        "watch_ratio_7_vs_28",
        "days_since_last_visit",
        "days_since_last_watch",
    ],
    "content_dissatisfaction": [
        "catalog_to_watch_ratio",
        "sessions_without_watch_share",
        "completion_rate_28d",
        "drop_rate_28d",
        "genre_diversity_28d",
        "search_count_28d",
        "empty_search_share",
        "recommendations_ctr_28d",
    ],
    "technical_issues": [
        "playback_errors_28d",
        "support_tickets_30d",
        "support_avg_resolution_time",
        "complaint_after_ticket",
        "hit_device_limit_count_30d",
    ],
    "situational_churn": [
        "previous_break_count",
        "previous_break_avg_duration",
        "is_returning_user",
        "had_previous_pause",
    ],
}


def _save_horizontal_bar_plot(
    df: pd.DataFrame,
    value_col: str,
    label_col: str,
    title: str,
    output_path: Path,
    top_n: int = 30,
) -> None:
    """Сохраняет горизонтальный график важности признаков."""

    if df.empty or value_col not in df.columns or label_col not in df.columns:
        return

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_df = df.head(top_n).sort_values(value_col, ascending=True)
    fig, ax = plt.subplots(figsize=(10, max(5, 0.25 * len(plot_df))))
    ax.barh(plot_df[label_col].astype(str),
            plot_df[value_col].astype(float), color="#4C78A8")
    ax.set_title(title)
    ax.set_xlabel(value_col)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def extract_feature_importance(
        model: Pipeline,
        output_dir: Path,
        top_n: int = 50) -> pd.DataFrame:
    """Сохраняет общую важность признаков лучшей модели."""

    output_dir.mkdir(parents=True, exist_ok=True)
    preprocessor = model.named_steps["preprocessor"]
    estimator = model.named_steps["model"]
    feature_names = list(preprocessor.get_feature_names_out())

    if hasattr(estimator, "feature_importances_"):
        importance = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        importance = np.abs(np.asarray(estimator.coef_).ravel())
    else:
        importance = np.zeros(len(feature_names), dtype=float)

    result = pd.DataFrame({"feature": feature_names, "importance": importance})
    result = result.sort_values("importance", ascending=False).head(top_n)
    save_csv(result, output_dir / "global_feature_importance.csv")
    _save_horizontal_bar_plot(
        result,
        value_col="importance",
        label_col="feature",
        title="Global feature importance",
        output_path=output_dir / "plots" / "global_feature_importance.png",
    )
    return result


def extract_permutation_importance(
    model: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    output_dir: Path,
    scoring: str = "average_precision",
    n_repeats: int = 5,
    random_state: int = 42,
    top_n: int = 50,
) -> pd.DataFrame:
    """Считает важность перестановкой на переданной выборке."""

    output_dir.mkdir(parents=True, exist_ok=True)
    result = permutation_importance(
        model,
        X,
        y,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    importance = pd.DataFrame(
        {
            "feature": X.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
            "scoring": scoring,
        }
    ).sort_values("importance_mean", ascending=False)
    importance = importance.head(top_n)
    save_csv(importance, output_dir / "permutation_importance.csv")
    _save_horizontal_bar_plot(
        importance,
        value_col="importance_mean",
        label_col="feature",
        title=f"Permutation importance ({scoring})",
        output_path=output_dir / "plots" / "permutation_importance.png",
    )
    return importance


def _transformed_frame(model: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Возвращает таблицу после предобработки признаков."""

    preprocessor = model.named_steps["preprocessor"]
    transformed = preprocessor.transform(X)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    feature_names = list(preprocessor.get_feature_names_out())
    return pd.DataFrame(transformed, columns=feature_names, index=X.index)


def _positive_class_shap_values(values: object) -> np.ndarray:
    """Достает SHAP-значения для класса оттока."""

    array = np.asarray(values)
    if array.ndim == 3:
        return array[:, :, 1]
    if array.ndim == 2:
        return array
    raise ValueError(f"Unexpected SHAP values shape: {array.shape}")


def calculate_shap_values(
    model: Pipeline,
    X: pd.DataFrame,
    output_dir: Path | None = None,
    max_rows: int = 500,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Считает SHAP-значения и сохраняет общую важность."""

    if X.empty:
        empty = pd.DataFrame()
        return empty, empty

    sample = X
    if len(X) > max_rows:
        sample = X.sample(max_rows, random_state=random_state)

    transformed = _transformed_frame(model, sample)
    estimator = model.named_steps["model"]

    try:
        import shap

        if estimator.__class__.__name__ == "CatBoostClassifier":
            from catboost import Pool

            raw_values = estimator.get_feature_importance(
                Pool(transformed), type="ShapValues")
            values = np.asarray(raw_values)[:, :-1]
        else:
            explainer = shap.Explainer(estimator, transformed)
            explanation = explainer(transformed)
            values = _positive_class_shap_values(explanation.values)
    except Exception:
        return pd.DataFrame(), transformed

    shap_df = pd.DataFrame(
        values, columns=transformed.columns, index=transformed.index)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        global_shap = (
            shap_df.abs()
            .mean()
            .sort_values(ascending=False)
            .rename_axis("feature")
            .reset_index(name="mean_abs_shap")
        )
        save_csv(global_shap, output_dir / "shap_global_importance.csv")
        _save_horizontal_bar_plot(
            global_shap,
            value_col="mean_abs_shap",
            label_col="feature",
            title="SHAP global importance",
            output_path=output_dir / "plots" / "shap_global_importance.png",
        )
    return shap_df, transformed


def _reason_for_feature(feature_name: str) -> str | None:
    """Сопоставляет имя признака с бизнес-причиной оттока."""

    for reason, patterns in REASON_FEATURE_PATTERNS.items():
        if any(feature_name == pattern or feature_name.startswith(
                f"{pattern}_") for pattern in patterns):
            return reason
    return None


def assign_churn_reason_from_shap_row(
        shap_row: pd.Series, top_n: int = 5) -> tuple[str, str, str]:
    """Определяет причину оттока по главным SHAP-драйверам строки."""

    positive = shap_row[shap_row > 0].sort_values(ascending=False)
    drivers = positive.head(top_n)
    if drivers.empty:
        drivers = shap_row.abs().sort_values(ascending=False).head(top_n)

    reason_scores = {reason: 0.0 for reason in REASON_RULES}
    for feature, value in drivers.items():
        reason = _reason_for_feature(str(feature))
        if reason is not None:
            reason_scores[reason] += float(abs(value))

    reason_key = max(reason_scores, key=reason_scores.get)
    if reason_scores[reason_key] == 0:
        reason_key = "engagement_decline"

    rule = REASON_RULES[reason_key]
    return rule["label"], rule["offer"], ",".join(
        map(str, drivers.index.tolist()))


def explain_churn_reasons_with_shap(
    model: Pipeline,
    X: pd.DataFrame,
    top_n: int = 5,
    max_shap_rows: int = 2000,
    shap_index: pd.Index | None = None,
) -> pd.DataFrame:
    """Формирует причины оттока через SHAP или резервные правила."""

    fallback = X.apply(assign_churn_reason, axis=1, result_type="expand")
    result = pd.DataFrame(
        {
            "predicted_churn_reason": fallback[0],
            "retention_offer": fallback[1],
            "reason_features": fallback[2],
            "explanation_method": "rule_fallback",
        },
        index=X.index,
    )

    if X.empty or max_shap_rows <= 0:
        return result

    if shap_index is None:
        shap_index = X.index[:max_shap_rows]
    else:
        shap_index = shap_index.intersection(X.index)[:max_shap_rows]
    if len(shap_index) == 0:
        return result

    shap_df, _ = calculate_shap_values(
        model, X.loc[shap_index], max_rows=len(shap_index))
    if shap_df.empty:
        return result

    rows = shap_df.apply(assign_churn_reason_from_shap_row,
                         axis=1, result_type="expand", top_n=top_n)
    result.loc[rows.index, "predicted_churn_reason"] = rows[0]
    result.loc[rows.index, "retention_offer"] = rows[1]
    result.loc[rows.index, "reason_features"] = rows[2]
    result.loc[rows.index, "explanation_method"] = "shap_top_drivers"
    return result


def assign_churn_reason(row: pd.Series) -> tuple[str, str, str]:
    """Определяет причину оттока простыми бизнес-правилами."""

    scores = {
        "expensive": float(row.get("current_price", 0) >= 599) +
        float(row.get("visited_subscription_page_30d", 0) == 1) +
        float(row.get("support_tickets_billing_share", 0) > 0.5),
        "tariff_mismatch": float(row.get("tariff_value_used", 1) == 0) +
        float(row.get("visited_tariffs_page_30d", 0) == 1),
        "engagement_decline":
        float(row.get("active_days_trend_28d", 0) < -0.25) +
        float(row.get("watch_ratio_7_vs_28", 1) < 0.7) +
        float(row.get("sessions_ratio_7_vs_28", 1) < 0.7),
        "content_dissatisfaction":
        float(row.get("catalog_to_watch_ratio", 0) > 0.8) +
        float(row.get("sessions_without_watch_share", 0) > 0.45) +
        float(row.get("empty_search_share", 0) > 0.45),
        "technical_issues": float(row.get("playback_errors_28d", 0) > 0) +
        float(row.get("support_tickets_30d", 0) > 0) +
        float(row.get("complaint_after_ticket", 0) == 1),
        "situational_churn": float(row.get("previous_break_count", 0) >= 2) +
        float(row.get("had_previous_pause", 0) == 1) +
        float(
            row.get("is_returning_user", 0) == 1 and row.get(
                "days_to_next_payment", 30) <= 7), }
    reason_key = max(scores, key=scores.get)
    if scores[reason_key] == 0:
        reason_key = "engagement_decline"
    rule = REASON_RULES[reason_key]
    return rule["label"], rule["offer"], ",".join(rule["features"])


def main() -> None:
    """Запускает стадию объяснения через общий запуск."""

    from .churn_pipeline import run_stage
    from .config import PipelineConfig

    run_stage("explain", PipelineConfig())


if __name__ == "__main__":
    main()
