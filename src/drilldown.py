"""
세그먼트 드릴다운 자동화 모듈.

이상 감지 날짜 기준으로 카테고리·지역·결제 수단·유저 유형별
기여도 분해를 자동으로 수행.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings("ignore")

# 한글 폰트 (macOS)
plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False


def get_segment_breakdown(
    order_df: pd.DataFrame,
    target_date: pd.Timestamp,
    comparison_window: int = 14,
    metric: str = "price",
) -> dict:
    """
    이상 감지 날짜의 세그먼트별 기여도를 직전 N일 평균과 비교.

    Returns:
        {
          'category': DataFrame(category, target_value, baseline_value, pct_change),
          'state': DataFrame,
          'payment_type': DataFrame,
          'customer_type': DataFrame,
        }
    """
    target_day = order_df[order_df["order_date"].dt.date == target_date.date()]

    baseline_start = target_date - pd.Timedelta(days=comparison_window)
    baseline_days = order_df[
        (order_df["order_date"] >= baseline_start) &
        (order_df["order_date"] < target_date)
    ]

    # 신규 vs 재구매 컬럼 사전 추가
    if "is_new_customer" in order_df.columns:
        order_df = order_df.copy()
        order_df["customer_type"] = order_df["is_new_customer"].map(
            {True: "신규", False: "재구매"}
        )
        target_day = order_df[order_df["order_date"].dt.date == target_date.date()]
        baseline_start = target_date - pd.Timedelta(days=comparison_window)
        baseline_days = order_df[
            (order_df["order_date"] >= baseline_start) &
            (order_df["order_date"] < target_date)
        ]

    results = {}

    def _compare(group_col):
        if len(target_day) == 0 or group_col not in target_day.columns:
            return pd.DataFrame()

        target_agg = target_day.groupby(group_col)[metric].agg(["sum", "count"])
        target_agg.columns = ["target_revenue", "target_orders"]
        total = target_agg["target_revenue"].sum()
        target_agg["target_revenue_share"] = target_agg["target_revenue"] / (total + 1e-9) * 100

        if len(baseline_days) > 0 and group_col in baseline_days.columns:
            n_days = max(1, comparison_window)
            baseline_agg = baseline_days.groupby(group_col)[metric].agg(["sum", "count"]) / n_days
            baseline_agg.columns = ["baseline_revenue_daily", "baseline_orders_daily"]
        else:
            baseline_agg = pd.DataFrame(
                {"baseline_revenue_daily": 0, "baseline_orders_daily": 0},
                index=target_agg.index,
            )

        combined = target_agg.join(baseline_agg, how="left").fillna(0)
        combined["pct_change"] = (
            (combined["target_revenue"] - combined["baseline_revenue_daily"])
            / (combined["baseline_revenue_daily"] + 1e-9) * 100
        )
        return combined.sort_values("target_revenue", ascending=False)

    results["category"] = _compare("product_category")
    results["state"] = _compare("customer_state")
    results["payment_type"] = _compare("payment_type")

    if "customer_type" in order_df.columns:
        results["customer_type"] = _compare("customer_type")

    return results


def plot_drilldown(
    breakdown: dict,
    target_date: pd.Timestamp,
    anomaly_metric: str = "daily_revenue",
    top_n: int = 6,
):
    """
    세그먼트 드릴다운 결과 시각화 (2x2 그리드).
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"세그먼트 드릴다운: {target_date.date()} 이상 감지 분석",
        fontsize=15, fontweight="bold", y=1.01
    )

    segment_configs = [
        ("category", "카테고리별 매출 기여도", axes[0, 0]),
        ("state", "지역(주)별 주문 분포", axes[0, 1]),
        ("payment_type", "결제 수단별 기여도", axes[1, 0]),
        ("customer_type", "신규/재구매 유저 비율", axes[1, 1]),
    ]

    for seg_key, title, ax in segment_configs:
        df = breakdown.get(seg_key, pd.DataFrame())
        if df.empty:
            ax.text(0.5, 0.5, "데이터 없음", ha="center", va="center")
            ax.set_title(title)
            continue

        df_top = df.head(top_n).copy()
        bars = ax.barh(
            df_top.index[::-1],
            df_top["target_revenue"].iloc[::-1],
            color=[
                "#e74c3c" if v > 50 else "#3498db" if v > 0 else "#95a5a6"
                for v in df_top["pct_change"].iloc[::-1]
            ],
            alpha=0.8,
        )

        # 변화율 레이블
        for i, (idx, row) in enumerate(df_top.iloc[::-1].iterrows()):
            pct = row.get("pct_change", 0)
            label = f"  {pct:+.0f}%"
            ax.text(
                row["target_revenue"] * 1.01,
                i,
                label,
                va="center",
                fontsize=9,
                color="#e74c3c" if pct > 0 else "#2c3e50",
            )

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("매출 합계 (BRL)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # 범례
        high = mpatches.Patch(color="#e74c3c", alpha=0.8, label="기준 대비 급증(>50%)")
        normal = mpatches.Patch(color="#3498db", alpha=0.8, label="기준 대비 증가")
        ax.legend(handles=[high, normal], fontsize=8)

    plt.tight_layout()
    return fig


def plot_lag_correlation(daily_df: pd.DataFrame, lag_days: int = 14):
    """
    배송 지연율과 리뷰 점수 간 lag 상관관계 시각화.
    핵심 발견: 지연율 상승 → 14일 후 리뷰 하락.
    """
    delay = daily_df["delivery_delay_rate"]
    review = daily_df["review_score_avg"]
    review_lagged = review.shift(-lag_days)

    corr = delay.corr(review_lagged)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    ax1.plot(daily_df.index, delay * 100, color="#e74c3c", linewidth=1.5,
             label="배송 지연율 (%)")
    ax1.fill_between(daily_df.index, delay * 100, alpha=0.2, color="#e74c3c")
    ax1.set_ylabel("배송 지연율 (%)", color="#e74c3c")
    ax1.tick_params(axis="y", labelcolor="#e74c3c")
    ax1.set_title(
        f"배송 지연율 vs 리뷰 점수 (lag={lag_days}일, 상관계수={corr:.3f})",
        fontsize=13, fontweight="bold"
    )
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.3)

    ax2.plot(daily_df.index, review, color="#2980b9", linewidth=1.5,
             label="리뷰 점수 (평균)")
    ax2.fill_between(daily_df.index, review, alpha=0.2, color="#2980b9")
    ax2.set_ylabel("평균 리뷰 점수", color="#2980b9")
    ax2.tick_params(axis="y", labelcolor="#2980b9")
    ax2.set_xlabel("날짜")
    ax2.legend(loc="lower right")
    ax2.grid(alpha=0.3)

    # 이상 기간 표시 (2018-03 배송 지연 spike)
    spike_start = pd.Timestamp("2018-03-05")
    spike_end   = pd.Timestamp("2018-03-15")
    ax1.axvspan(spike_start, spike_end, alpha=0.15, color="orange",
                label="배송 이상 구간")
    ax2.axvspan(
        spike_start + pd.Timedelta(days=lag_days),
        spike_end + pd.Timedelta(days=lag_days),
        alpha=0.15, color="purple",
        label=f"예상 리뷰 영향 구간 (+{lag_days}일)"
    )
    ax1.legend(loc="upper right", fontsize=8)
    ax2.legend(loc="lower right", fontsize=8)

    annotation = (
        f"★ 핵심 발견: 배송 지연율 spike (3월 상순) →\n"
        f"   약 {lag_days}일 후 리뷰 점수 하락 패턴 확인\n"
        f"   → 배송 지연이 리뷰 점수의 선행 지표로 활용 가능"
    )
    ax2.annotate(
        annotation,
        xy=(spike_start + pd.Timedelta(days=lag_days + 2), review.min() + 0.1),
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", edgecolor="orange"),
    )

    plt.tight_layout()
    return fig, corr
