from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


TARGET = "is_churn"
DATE_COLUMN = "observation_date"
ID_COLUMNS = ["user_id", DATE_COLUMN]


# ──────────────────────────────────────────────────────────────────────────
# Признаковое пространство модели: 52 базовых + 7 производных = 59 признаков
# ──────────────────────────────────────────────────────────────────────────

# A. Контекст пользователя
RAW_CONTEXT_FEATURES = [
    "subscription_age_days",
    "current_tariff",
    "current_price",
    "is_trial",
    "primary_platform",
    "is_crossplatform",
    "acquisition_channel",
]

# B. Активность и потребление
RAW_ACTIVITY_FEATURES = [
    "active_days_14d",
    "active_days_28d",
    "active_days_90d",
    "watch_hours_28d",
    "vv_count_28d",
    "vv_count_90d",
    "days_since_last_visit",
    "days_since_last_watch",
]

# C. Динамика и тренды
RAW_TREND_FEATURES = [
    "watch_minutes_trend_14d",
    "watch_minutes_trend_28d",
    "active_days_trend_28d",
    "visits_trend_28d",
    "sessions_ratio_7_vs_28",
    "watch_ratio_7_vs_28",
]

# D. Сигналы намерения отмены
RAW_CANCEL_INTENT_FEATURES = [
    "visited_subscription_page_30d",
    "visited_cancel_page_30d",
    "visited_tariffs_page_30d",
    "tariff_change_history",
]

# E. Несоответствие тарифа и биллинг
RAW_TARIFF_BILLING_FEATURES = [
    "tariff_value_used",
    "hit_device_limit_count_30d",
    "days_to_next_payment",
]

# F. Контентное взаимодействие
RAW_CONTENT_FEATURES = [
    "catalog_to_watch_ratio",
    "sessions_without_watch_share",
    "completion_rate_28d",
    "drop_rate_28d",
    "genre_diversity_28d",
    "search_count_28d",
    "empty_search_share",
    "recommendations_ctr_28d",
]

# G. Технические проблемы и поддержка
RAW_TECHNICAL_FEATURES = [
    "playback_errors_28d",
    "support_tickets_30d",
    "support_tickets_billing_share",
    "support_avg_resolution_time",
    "complaint_after_ticket",
]

# H. Жизненный цикл подписки
RAW_LIFECYCLE_FEATURES = [
    "previous_break_count",
    "previous_break_avg_duration",
    "is_returning_user",
    "had_previous_pause",
]

# I. Платёжное поведение
RAW_PAYMENT_FEATURES = [
    "payment_method_changed_90d",
    "failed_payments_count_90d",
    "last_payment_status_success",
    "payment_method",
    "payment_methods_count",
    "is_top_bank",
    "payment_brand",
]

RAW_FEATURE_COLUMNS = (
    RAW_CONTEXT_FEATURES
    + RAW_ACTIVITY_FEATURES
    + RAW_TREND_FEATURES
    + RAW_CANCEL_INTENT_FEATURES
    + RAW_TARIFF_BILLING_FEATURES
    + RAW_CONTENT_FEATURES
    + RAW_TECHNICAL_FEATURES
    + RAW_LIFECYCLE_FEATURES
    + RAW_PAYMENT_FEATURES
)

# Производные признаки рассчитываются в features.add_engineered_features
ENGINEERED_FEATURE_COLUMNS = [
    "engagement_decay_score",
    "content_search_friction_score",
    "technical_friction_score",
    "price_per_active_day_28d",
    "tariff_mismatch_score",
    "payment_instability_score",
    "drop_rate_relative",
]

FEATURE_COLUMNS = RAW_FEATURE_COLUMNS + ENGINEERED_FEATURE_COLUMNS


# ──────────────────────────────────────────────────────────────────────────
# Пути и параметры запуска
# ──────────────────────────────────────────────────────────────────────────

DEFAULT_FEATURE_STORE_DATABASE = "churn_analytics"
DEFAULT_FEATURE_STORE_TABLE = "churn_scoring_features"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
EDA_DIR = ARTIFACTS_DIR / "eda"
MODELS_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
SCORING_DIR = ARTIFACTS_DIR / "scoring"

DEFAULT_TRAIN_START = "2025-01-01"
DEFAULT_VALIDATION_START = "2025-09-01"
DEFAULT_TEST_START = "2026-01-01"
SCORING_START = "2026-04-15"
SCORING_END = "2026-05-06"
DEFAULT_CV_FOLDS = 3
DEFAULT_CV_VALIDATION_DAYS = 28
DEFAULT_CV_GAP_DAYS = 30
RANDOM_STATE = 42
TARGET_PRECISION = 0.8031
TARGET_RECALL = 0.20


@dataclass(frozen=True)
class PipelineConfig:
    """Хранит пути, даты и параметры запуска модели."""

    feature_store_database: str = DEFAULT_FEATURE_STORE_DATABASE
    feature_store_table: str = DEFAULT_FEATURE_STORE_TABLE
    artifacts_dir: Path = ARTIFACTS_DIR
    eda_dir: Path = EDA_DIR
    models_dir: Path = MODELS_DIR
    reports_dir: Path = REPORTS_DIR
    scoring_dir: Path = SCORING_DIR
    train_start: str = DEFAULT_TRAIN_START
    validation_start: str = DEFAULT_VALIDATION_START
    test_start: str = DEFAULT_TEST_START
    scoring_start: str = SCORING_START
    scoring_end: str | None = SCORING_END
    target_precision: float = TARGET_PRECISION
    target_recall: float = TARGET_RECALL
    train_max_rows: int | None = 5_000_000
    validation_max_rows: int | None = 2_000_000
    test_max_rows: int | None = 2_000_000
    cv_folds: int = DEFAULT_CV_FOLDS
    cv_validation_days: int = DEFAULT_CV_VALIDATION_DAYS
    cv_gap_days: int = DEFAULT_CV_GAP_DAYS
    manual_threshold: float | None = None
    random_state: int = RANDOM_STATE


def main() -> None:
    """Печатает текущие настройки запуска."""

    config = PipelineConfig()
    print("Default pipeline config:")
    for field, value in config.__dict__.items():
        print(f"{field}: {value}")


if __name__ == "__main__":
    main()
