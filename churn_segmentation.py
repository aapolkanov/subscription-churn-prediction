from __future__ import annotations

import warnings
from pathlib import Path
from itertools import permutations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.manifold import TSNE
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ID_COLUMNS, RANDOM_STATE
from .data_io import save_csv
from .features import FeatureSpec, add_engineered_features


SEGMENT_RULES = {
    "expensive": {
        "business_segment": "expensive",
        "label_ru": "Дорого",
        "recommended_action": "discount_50_percent",
        "positive_features": [
            "current_price",
            "price_per_active_day_28d",
        ],
        "negative_features": [],
    },
    "tariff_mismatch": {
        "business_segment": "tariff_mismatch",
        "label_ru": "Несоответствие тарифа",
        "recommended_action": "cheaper_relevant_tariff",
        "positive_features": [
            "tariff_mismatch_score",
        ],
        "negative_features": [
            "tariff_value_used",
        ],
    },
    "content_dissatisfaction": {
        "business_segment": "content_dissatisfaction",
        "label_ru": "Контентная неудовлетворённость",
        "recommended_action": "extended_content_access",
        "positive_features": [
            "catalog_to_watch_ratio",
            "content_search_friction_score",
            "empty_search_share",
            "sessions_without_watch_share",
        ],
        "negative_features": [
            "completion_rate_28d",
        ],
    },
    "engagement_decline": {
        "business_segment": "engagement_decline",
        "label_ru": "Постепенное снижение вовлечения",
        "recommended_action": "extended_content_access",
        "positive_features": [
            "engagement_decay_score",
        ],
        "negative_features": [
            "active_days_trend_28d",
            "watch_minutes_trend_28d",
            "sessions_ratio_7_vs_28",
        ],
    },
    "technical_issues": {
        "business_segment": "technical_issues",
        "label_ru": "Технические проблемы",
        "recommended_action": "discount_50_percent",
        "positive_features": [
            "playback_errors_28d",
            "support_tickets_30d",
            "technical_friction_score",
        ],
        "negative_features": [],
    },
    "situational_churn": {
        "business_segment": "situational_churn",
        "label_ru": "Ситуативный отток",
        "recommended_action": "subscription_sleep_mode",
        "positive_features": [
            "previous_break_count",
            "had_previous_pause",
            "is_returning_user",
        ],
        "negative_features": [],
    },
}

SEGMENT_FEATURES = sorted(
    {
        feature
        for rule in SEGMENT_RULES.values()
        for feature in rule["positive_features"] + rule["negative_features"]
    }
)

DEFAULT_BUSINESS_CLUSTER_COUNT = 6

# Эти правила не задают число кластеров и не являются метками обучения:
# они нужны только для постфактум-интерпретации найденных групп.


def _within_cluster_sse(matrix: np.ndarray, labels: np.ndarray) -> float:
    """Считает внутрикластерную SSE."""

    values = np.asarray(matrix)
    total = 0.0
    for label in np.unique(labels):
        cluster_values = values[labels == label]
        center = cluster_values.mean(axis=0)
        total += float(((cluster_values - center) ** 2).sum())
    return total


def _fit_cluster_labels(matrix: np.ndarray, n_clusters: int,
                        random_state: int) -> tuple[np.ndarray, float, str]:
    """Обучает кластеризацию."""

    if n_clusters == 1:
        labels = np.zeros(matrix.shape[0], dtype=int)
        return labels, _within_cluster_sse(matrix, labels), "single_cluster"

    clusterer = KMeans(n_clusters=n_clusters, n_init=20,
                       random_state=random_state)
    try:
        labels = clusterer.fit_predict(matrix)
        return labels, float(clusterer.inertia_), "kmeans"
    except AttributeError:
        fallback = AgglomerativeClustering(n_clusters=n_clusters)
        labels = fallback.fit_predict(matrix)
        return labels, _within_cluster_sse(
            matrix, labels), "agglomerative_fallback"


def _select_elbow_cluster_count(elbow_df: pd.DataFrame) -> int:
    """Выбирает k по elbow."""

    if len(elbow_df) == 1:
        return int(elbow_df.iloc[0]["n_clusters"])
    if len(elbow_df) == 2:
        first = elbow_df["inertia"].iloc[0]
        second = elbow_df["inertia"].iloc[1]
        relative_gain = (first - second) / first if first else 0.0
        return int(elbow_df.iloc[1]["n_clusters"] if relative_gain >=
                   0.1 else elbow_df.iloc[0]["n_clusters"])

    x = elbow_df["n_clusters"].to_numpy(dtype=float)
    y = elbow_df["inertia"].to_numpy(dtype=float)
    x_scaled = (x - x.min()) / (x.max() - x.min())
    y_range = y.max() - y.min()
    y_scaled = (y - y.min()) / y_range if y_range else np.zeros_like(y)

    start = np.array([x_scaled[0], y_scaled[0]])
    end = np.array([x_scaled[-1], y_scaled[-1]])
    line = end - start
    line_norm = np.linalg.norm(line)
    if line_norm == 0:
        return int(elbow_df.iloc[0]["n_clusters"])

    distances = []
    for point in np.column_stack([x_scaled, y_scaled]):
        vector = point - start
        distances.append(
            abs(line[0] * vector[1] - line[1] * vector[0]) / line_norm)

    elbow_df["elbow_distance"] = distances
    inner = elbow_df.iloc[1:-1]
    if inner["elbow_distance"].max() <= 0.03:
        return int(elbow_df.iloc[0]["n_clusters"])
    return int(inner.loc[inner["elbow_distance"].idxmax(), "n_clusters"])


def _build_elbow_report(matrix: np.ndarray, max_clusters: int,
                        random_state: int) -> tuple[pd.DataFrame, int]:
    """Строит elbow-таблицу."""

    upper = max(1, min(max_clusters, matrix.shape[0]))
    rows = []
    for n_clusters in range(1, upper + 1):
        labels, inertia, algorithm = _fit_cluster_labels(
            matrix, n_clusters, random_state)
        rows.append({"n_clusters": n_clusters, "inertia": inertia,
                     "algorithm": algorithm, "cluster_sizes": ";".join(
                         str(int((labels == label).sum()))
                         for label in sorted(np.unique(labels))), })

    elbow_df = pd.DataFrame(rows)
    selected = _select_elbow_cluster_count(elbow_df)
    if "elbow_distance" not in elbow_df.columns:
        elbow_df["elbow_distance"] = np.nan
    elbow_df["is_selected"] = elbow_df["n_clusters"] == selected
    return elbow_df, selected


def _save_elbow_plot(
        elbow_df: pd.DataFrame,
        selected_n_clusters: int,
        output_path: Path) -> None:
    """Сохраняет elbow-график."""

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(elbow_df["n_clusters"], elbow_df["inertia"],
            marker="o", linewidth=2)
    ax.axvline(selected_n_clusters, color="tab:red",
               linestyle="--", linewidth=1.5)
    ax.scatter([selected_n_clusters],
               [elbow_df.loc[elbow_df["n_clusters"] == selected_n_clusters,
                             "inertia"].iloc[0]],
               color="tab:red",
               zorder=3)
    ax.set_title(f"Elbow method: selected k={selected_n_clusters}")
    ax.set_xlabel("Число кластеров")
    ax.set_ylabel("Внутрикластерная сумма квадратов")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def _sample_points_for_plot(
    matrix: np.ndarray,
    labels: np.ndarray,
    random_state: int,
    max_points: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """Сэмплирует точки для t-SNE."""

    if matrix.shape[0] <= max_points:
        return matrix, labels

    rng = np.random.default_rng(random_state)
    selected_indices = []
    unique_labels = sorted(np.unique(labels))
    min_per_cluster = max(1, max_points // (len(unique_labels) * 4))

    for label in unique_labels:
        cluster_indices = np.flatnonzero(labels == label)
        proportional_size = int(
            round(len(cluster_indices) / len(labels) * max_points))
        sample_size = min(len(cluster_indices), max(
            min_per_cluster, proportional_size))
        selected_indices.extend(rng.choice(
            cluster_indices, size=sample_size, replace=False))

    if len(selected_indices) > max_points:
        selected_indices = rng.choice(
            selected_indices, size=max_points, replace=False).tolist()

    selected_indices = np.array(sorted(selected_indices), dtype=int)
    return matrix[selected_indices], labels[selected_indices]


def _build_tsne_coordinates(
        matrix: np.ndarray, random_state: int) -> tuple[np.ndarray, str, str]:
    """Строит t-SNE координаты."""

    if matrix.shape[0] < 3:
        coords = np.column_stack([matrix[:, 0], np.zeros(matrix.shape[0])])
        return coords, "Значение признака", "Постоянная ось"

    perplexity = min(30, max(2, (matrix.shape[0] - 1) // 3))
    coords = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="random",
        learning_rate="auto",
        method="exact",
        random_state=random_state,
    ).fit_transform(matrix)
    return coords, "Компонента t-SNE 1", "Компонента t-SNE 2"


def _save_cluster_plot(
    matrix: np.ndarray,
    labels: np.ndarray,
    n_clusters: int,
    output_path: Path,
    random_state: int,
) -> None:
    """Сохраняет t-SNE график."""

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_matrix, plot_labels = _sample_points_for_plot(
        matrix, labels, random_state)
    coords, x_label, y_label = _build_tsne_coordinates(
        plot_matrix, random_state)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=plot_labels,
        cmap="tab10",
        s=14,
        alpha=0.75,
        linewidths=0,
    )
    ax.set_title(f"Рискованные пользователи: {n_clusters} кластеров")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(alpha=0.2)
    legend = ax.legend(*scatter.legend_elements(),
                       title="Кластер", loc="best")
    ax.add_artist(legend)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def _save_segment_distribution_plot(
        profile: pd.DataFrame,
        output_path: Path) -> None:
    """Сохраняет распределение сегментов."""

    if profile.empty:
        return

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_df = profile.sort_values("users", ascending=True)
    fig, ax = plt.subplots(figsize=(10, max(4, 0.45 * len(plot_df))))
    ax.barh(plot_df["label_ru"].astype(str),
            plot_df["users"].astype(int), color="#54A24B")
    ax.set_title("Распределение причин оттока в рискованной группе")
    ax.set_xlabel("Пользователи")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def _cluster_feature_interpretation(
        matrix: np.ndarray,
        labels: np.ndarray,
        features: list[str],
        top_n: int = 7) -> pd.DataFrame:
    """Описывает отличающие признаки."""

    rows = []
    values = np.asarray(matrix)
    global_mean = values.mean(axis=0)

    for cluster in sorted(np.unique(labels)):
        mask = labels == cluster
        cluster_mean = values[mask].mean(axis=0)
        differences = cluster_mean - global_mean
        order = np.argsort(np.abs(differences))[::-1][:top_n]
        for rank, feature_idx in enumerate(order, start=1):
            difference = float(differences[feature_idx])
            rows.append(
                {"cluster": int(cluster),
                 "cluster_size": int(mask.sum()),
                 "influence_rank": rank, "feature": features[feature_idx],
                 "cluster_mean_standardized": float(
                     cluster_mean[feature_idx]),
                 "overall_mean_standardized": float(
                     global_mean[feature_idx]),
                 "difference_from_overall": difference,
                 "direction": "higher_than_overall"
                 if difference >= 0 else "lower_than_overall", })
    return pd.DataFrame(rows)


def _available_segment_features(df: pd.DataFrame) -> list[str]:
    """Возвращает признаки сегментации."""

    return [feature for feature in SEGMENT_FEATURES if feature in df.columns]


def _reason_scores(profile: pd.DataFrame) -> pd.DataFrame:
    """Считает близость к причинам."""

    numeric = profile.select_dtypes(include=[np.number]).copy()
    normalized = (numeric - numeric.mean()) / numeric.std(ddof=0).replace(0, 1)

    rows = []
    for cluster_id, row in normalized.iterrows():
        for reason, rule in SEGMENT_RULES.items():
            pos = [float(row[f]) for f in rule["positive_features"]
                   if f in row.index]
            neg = [float(row[f]) for f in rule["negative_features"]
                   if f in row.index]
            pos_mean = float(np.mean(pos)) if pos else 0.0
            neg_mean = float(np.mean(neg)) if neg else 0.0
            score = pos_mean - neg_mean
            rows.append({"cluster": cluster_id,
                         "business_segment": reason,
                         "segment_score": score})
    return pd.DataFrame(rows)


def _assign_business_segments(score_df: pd.DataFrame) -> pd.DataFrame:
    """Назначает причину и оффер по профилю найденного кластера."""

    clusters = sorted(int(cluster) for cluster in score_df["cluster"].unique())
    reasons = list(SEGMENT_RULES)

    assignments: dict[int, str] = {}
    used_reasons: set[str] = set()

    if len(clusters) == len(reasons):
        score_lookup = {
            (int(row.cluster), str(row.business_segment)): float(
                row.segment_score)
            for row in score_df.itertuples(index=False)
        }
        best_score = -np.inf
        best_assignment: dict[int, str] = {}
        for reason_order in permutations(reasons):
            total = sum(
                score_lookup[(cluster, reason)]
                for cluster, reason in zip(clusters, reason_order)
            )
            if total > best_score:
                best_score = total
                best_assignment = dict(zip(clusters, reason_order))
        assignments.update(best_assignment)
        used_reasons.update(assignments.values())

    elif len(clusters) > len(reasons):
        candidates = score_df.sort_values("segment_score", ascending=False)
        for row in candidates.itertuples(index=False):
            cluster = int(row.cluster)
            reason = str(row.business_segment)
            if cluster in assignments or reason in used_reasons:
                continue
            assignments[cluster] = reason
            used_reasons.add(reason)
            if len(assignments) == len(reasons):
                break

    for cluster in clusters:
        if cluster in assignments:
            continue
        best = (
            score_df[
                (score_df["cluster"] == cluster)
                & (~score_df["business_segment"].isin(used_reasons))
            ]
            .sort_values("segment_score", ascending=False)
        )
        if best.empty:
            best = (
                score_df[score_df["cluster"] == cluster]
                .sort_values("segment_score", ascending=False)
            )
        segment = str(best.iloc[0].business_segment)
        assignments[cluster] = segment
        used_reasons.add(segment)

    rows = []
    for cluster in clusters:
        segment = assignments[cluster]
        segment_score = float(
            score_df[
                (score_df["cluster"] == cluster)
                & (score_df["business_segment"] == segment)
            ]["segment_score"].iloc[0]
        )
        rule = SEGMENT_RULES[segment]
        rows.append(
            {
                "cluster": cluster,
                "business_segment": rule["business_segment"],
                "label_ru": rule["label_ru"],
                "recommended_action": rule["recommended_action"],
                "segment_score": segment_score,
            }
        )

    for row in rows:
        if row["segment_score"] <= 0:
            warnings.warn(
                f"Кластер {row['cluster']} назначен сегменту "
                f"'{row['business_segment']}' с неположительным "
                f"score={row['segment_score']:.3f}: в данных слабо "
                f"выражены ожидаемые для сегмента признаки.",
                stacklevel=2,
            )

    return pd.DataFrame(rows)


def run_churn_segmentation_report(
    train_df: pd.DataFrame,
    model,
    spec: FeatureSpec,
    threshold: float,
    output_dir: Path,
    random_state: int = RANDOM_STATE,
    n_clusters: int | None = DEFAULT_BUSINESS_CLUSTER_COUNT,
    max_clusters: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Находит группы рискованных пользователей и объясняет их признаки."""

    data = add_engineered_features(train_df)
    scores = model.predict_proba(data[spec.feature_columns])[:, 1]
    data["churn_probability"] = scores
    high_risk = data[data["churn_probability"] >= threshold].copy()
    min_high_risk_rows = min(len(data), max_clusters * 20)
    if len(high_risk) < min_high_risk_rows:
        cutoff = data["churn_probability"].nlargest(min_high_risk_rows).min()
        high_risk = data[data["churn_probability"] >= cutoff].copy()

    features = _available_segment_features(high_risk)
    if not features:
        raise ValueError("Нет признаков для сегментации в обучающих данных.")

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                features,
            )
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    matrix = preprocessor.fit_transform(high_risk[features])
    elbow_df, elbow_n_clusters = _build_elbow_report(
        matrix, max_clusters=max_clusters, random_state=random_state)
    selected_n_clusters = int(
        DEFAULT_BUSINESS_CLUSTER_COUNT if n_clusters is None else n_clusters
    )
    selected_n_clusters = max(1, min(selected_n_clusters, matrix.shape[0]))
    elbow_df["is_final"] = elbow_df["n_clusters"] == selected_n_clusters
    labels, _, _ = _fit_cluster_labels(
        matrix, selected_n_clusters, random_state)
    high_risk["cluster"] = labels
    feature_interpretation = _cluster_feature_interpretation(
        matrix, labels, features)

    profile = high_risk.groupby(
        "cluster")[features + ["churn_probability"]].mean()
    score_df = _reason_scores(profile[features])
    mapping = _assign_business_segments(score_df)
    high_risk = high_risk.merge(mapping, on="cluster", how="left")

    profile = (
        high_risk.groupby(["cluster", "business_segment", "label_ru",
                           "recommended_action", "segment_score"])
        .agg(
            users=("user_id", "count"),
            mean_churn_probability=("churn_probability", "mean"),
            mean_current_price=("current_price", "mean"),
            mean_active_days_trend_28d=("active_days_trend_28d", "mean"),
            mean_catalog_to_watch_ratio=("catalog_to_watch_ratio", "mean"),
            mean_playback_errors_28d=("playback_errors_28d", "mean"),
            mean_previous_break_count=("previous_break_count", "mean"),
        )
        .reset_index()
        .sort_values("users", ascending=False)
    )
    profile["user_share"] = profile["users"] / profile["users"].sum()
    profile["selected_cluster_count"] = selected_n_clusters
    profile["elbow_selected_cluster_count"] = elbow_n_clusters

    assignment_columns = ID_COLUMNS + [
        "churn_probability",
        "cluster",
        "business_segment",
        "label_ru",
        "recommended_action",
        "segment_score",
    ]
    assignments = high_risk[assignment_columns].sort_values(
        "churn_probability", ascending=False)

    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    stale_fixed_plot = plots_dir / "churn_clusters_tsne_6.png"
    stale_fixed_plot.unlink(missing_ok=True)
    save_csv(profile, output_dir / "churn_segment_profiles.csv")
    save_csv(assignments, output_dir / "churn_segment_assignments_train.csv")
    save_csv(score_df, output_dir / "churn_segment_reason_scores.csv")
    save_csv(elbow_df, output_dir / "churn_cluster_elbow.csv")
    save_csv(feature_interpretation, output_dir /
             "churn_cluster_feature_interpretation.csv")
    _save_elbow_plot(elbow_df, selected_n_clusters,
                     plots_dir / "churn_cluster_elbow.png")
    _save_segment_distribution_plot(
        profile, plots_dir / "churn_segment_distribution.png")
    _save_cluster_plot(
        matrix,
        labels,
        selected_n_clusters,
        plots_dir / "churn_clusters_tsne.png",
        random_state,
    )
    return profile, assignments


def main() -> None:
    """Запускает стадию сегментации."""

    from .churn_pipeline import run_stage
    from .config import PipelineConfig

    run_stage("segments", PipelineConfig())


if __name__ == "__main__":
    main()
