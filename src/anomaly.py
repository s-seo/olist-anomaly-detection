"""
MAD(Median Absolute Deviation) 기반 이상 탐지 모듈.

IQR 대신 MAD를 선택한 이유:
- 이커머스 데이터는 프로모션 시즌에 극단적 스파이크 존재
- IQR은 스파이크에 의해 Q1/Q3 기준 자체가 왜곡됨
- MAD는 중앙값 기반이라 극단값에 강건(robust)
"""

import numpy as np
import pandas as pd
from typing import Optional


def mad_score(series: pd.Series) -> pd.Series:
    """
    수정된 Z-score (MAD 기반) 계산.

    Iglewicz & Hoaglin (1993) 방법론:
        modified_z = 0.6745 * (Xi - median(X)) / MAD

    |modified_z| > 3.5 이면 이상치로 간주 (일반적 기준).
    """
    median = series.median()
    mad = (series - median).abs().median()
    if mad == 0:
        # MAD가 0인 경우 (값이 모두 동일) → 표준편차 fallback
        std = series.std()
        if std == 0:
            return pd.Series(np.zeros(len(series)), index=series.index)
        return (series - median).abs() / std
    return 0.6745 * (series - median) / mad


def detect_anomalies(
    series: pd.Series,
    threshold: float = 3.5,
    window: Optional[int] = None,
) -> pd.Series:
    """
    이상 탐지 수행. True = 이상치.

    Args:
        series: 시계열 데이터
        threshold: MAD 점수 임계값 (기본 3.5)
        window: 롤링 윈도우 크기 (None이면 전체 기간 사용)
    """
    if window:
        # 롤링 윈도우 적용 (계절성 있는 경우 더 정확)
        scores = series.rolling(window=window, center=True, min_periods=window // 2).apply(
            lambda x: abs(0.6745 * (x[-1] - np.median(x)) / (np.median(np.abs(x - np.median(x))) + 1e-9)),
            raw=True,
        )
    else:
        scores = mad_score(series).abs()

    return scores > threshold


def compare_iqr_vs_mad(series: pd.Series, threshold: float = 3.5):
    """
    IQR vs MAD 비교 결과 반환.
    IQR이 왜 스파이크 데이터에서 실패하는지 보여주기 위한 함수.
    """
    # MAD 방식
    mad_anomalies = detect_anomalies(series, threshold=threshold)

    # IQR 방식
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    iqr_anomalies = (series < Q1 - 1.5 * IQR) | (series > Q3 + 1.5 * IQR)

    return pd.DataFrame({
        "value": series,
        "mad_anomaly": mad_anomalies,
        "iqr_anomaly": iqr_anomalies,
        "mad_score": mad_score(series).abs(),
    })


def get_anomaly_summary(daily_df: pd.DataFrame, threshold: float = 3.5) -> pd.DataFrame:
    """
    핵심 지표별 이상 탐지 결과 요약.

    Returns:
        각 날짜별 어떤 지표에서 이상이 발생했는지 요약 DataFrame
    """
    metrics = [
        "daily_orders",
        "daily_revenue",
        "avg_order_value",
        "review_score_avg",
        "delivery_delay_rate",
    ]

    result = pd.DataFrame(index=daily_df.index)
    result["anomaly_count"] = 0

    for metric in metrics:
        if metric not in daily_df.columns:
            continue
        is_anomaly = detect_anomalies(daily_df[metric], threshold=threshold)
        result[f"{metric}_anomaly"] = is_anomaly
        result["anomaly_count"] += is_anomaly.astype(int)

    result["has_anomaly"] = result["anomaly_count"] > 0
    result["anomaly_metrics"] = result.apply(
        lambda row: [m for m in metrics if row.get(f"{m}_anomaly", False)],
        axis=1,
    )
    return result
