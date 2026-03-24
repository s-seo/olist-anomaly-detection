"""
노트북 생성 스크립트. 실행하면 notebooks/olist_anomaly_analysis.ipynb 생성.
"""
import json, os

os.makedirs("notebooks", exist_ok=True)

def cell(source, cell_type="code"):
    if cell_type == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": source}
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source,
    }

cells = [

# ── 0. 제목 ──────────────────────────────────────────────────────────────
cell("""# Olist E-commerce: 이상 감지 + LLM 원인 가설 보조 + 세그먼트 드릴다운

**목적**: 이커머스 핵심 지표 이상 감지 → LLM 기반 원인 가설 자동 생성 → 세그먼트 드릴다운
**데이터**: [Olist Brazilian E-Commerce Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) 기반 합성 데이터
**핵심 주장**: 변동 감지·세그먼트 드릴다운은 자동화 효과가 있으나, 최종 해석은 분석가 검토가 필수

---

## 분석 흐름
```
[1] 데이터 준비  →  [2] 핵심 지표 계산  →  [3] MAD 이상 탐지
→  [4] LLM 원인 가설 생성  →  [5] 세그먼트 드릴다운  →  [6] 한계 및 결론
```""", "markdown"),

# ── 1. 환경 설정 ─────────────────────────────────────────────────────────
cell("""# 환경 설정 및 경로 설정
import sys, os
sys.path.insert(0, os.path.join(os.getcwd(), '..', 'src'))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 (macOS)
plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 120

print("패키지 로드 완료")"""),

# ── 2. 데이터 생성 ────────────────────────────────────────────────────────
cell("""## Step 1. 데이터 준비""", "markdown"),

cell("""# 데이터 생성 (Olist 스키마 동일, 합성 데이터)
from synthetic_data import save_data

daily_df, order_df = save_data(output_dir='../data')

print(f"\\n일별 지표: {daily_df.shape[0]}일 × {daily_df.shape[1]}개 지표")
print(f"주문 데이터: {len(order_df):,}건")
print(f"\\n기간: {daily_df.index[0].date()} ~ {daily_df.index[-1].date()}")
daily_df.head()"""),

# ── 3. 지표 시각화 ────────────────────────────────────────────────────────
cell("""## Step 2. 핵심 지표 시각화""", "markdown"),

cell("""fig, axes = plt.subplots(3, 2, figsize=(15, 12))
fig.suptitle('Olist 이커머스 핵심 지표 추이 (2017~2018)', fontsize=14, fontweight='bold')

metrics_info = [
    ('daily_orders',       '일별 주문 건수',    '#2196F3'),
    ('daily_revenue',      '일별 매출 (BRL)',   '#4CAF50'),
    ('avg_order_value',    '평균 주문 금액',    '#FF9800'),
    ('review_score_avg',   '평균 리뷰 점수',   '#9C27B0'),
    ('delivery_delay_rate','배송 지연율',      '#F44336'),
    ('payment_failure_rate','결제 실패율',     '#795548'),
]

for ax, (col, label, color) in zip(axes.flat, metrics_info):
    ax.plot(daily_df.index, daily_df[col], color=color, linewidth=1, alpha=0.8)
    ax.fill_between(daily_df.index, daily_df[col], alpha=0.15, color=color)
    ax.set_title(label, fontweight='bold')
    ax.set_xlabel('')
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 롤링 평균
    rolling = daily_df[col].rolling(14, center=True).mean()
    ax.plot(daily_df.index, rolling, color='black', linewidth=1.5,
            linestyle='--', alpha=0.6, label='14일 이동평균')
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig('../data/fig_metrics_overview.png', bbox_inches='tight')
plt.show()
print("✓ 지표 개요 시각화 완료")"""),

# ── 4. MAD 이상 탐지 ─────────────────────────────────────────────────────
cell("""## Step 3. MAD 기반 이상 탐지 — IQR 비교 포함""", "markdown"),

cell("""from anomaly import detect_anomalies, compare_iqr_vs_mad, get_anomaly_summary

# ── 3-1. IQR vs MAD 비교 (daily_revenue 기준) ──────────────────────────
comparison = compare_iqr_vs_mad(daily_df['daily_revenue'], threshold=3.5)

fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
fig.suptitle('이상 탐지: IQR vs MAD 비교 (daily_revenue)', fontsize=13, fontweight='bold')

for ax, (col, label, color) in zip(axes, [
    ('iqr_anomaly', 'IQR 방식 (극단값에 취약)', '#E91E63'),
    ('mad_anomaly', 'MAD 방식 (robust, 채택)', '#2196F3'),
]):
    ax.plot(comparison.index, comparison['value'], color='#78909C', linewidth=1, alpha=0.7)
    anomaly_pts = comparison[comparison[col]]
    ax.scatter(anomaly_pts.index, anomaly_pts['value'],
               color=color, s=50, zorder=5, label=f'이상 감지 ({anomaly_pts[col].sum()}건)')
    ax.set_title(label, fontweight='bold')
    ax.set_ylabel('일별 매출 (BRL)')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('../data/fig_iqr_vs_mad.png', bbox_inches='tight')
plt.show()

iqr_cnt = comparison['iqr_anomaly'].sum()
mad_cnt = comparison['mad_anomaly'].sum()
print(f"IQR 감지 건수: {iqr_cnt}건 | MAD 감지 건수: {mad_cnt}건")
print(f"→ IQR이 {iqr_cnt - mad_cnt}건 더 많이 감지 (블랙프라이데이 등 정상 스파이크 포함)")"""),

cell("""# ── 3-2. 전 지표 이상 감지 요약 ──────────────────────────────────────
anomaly_summary = get_anomaly_summary(daily_df, threshold=3.5)

total_anomaly_days = anomaly_summary['has_anomaly'].sum()
print(f"전체 이상 감지 일수: {total_anomaly_days}일 / {len(anomaly_summary)}일")
print()

# 상위 이상 날짜
top_anomalies = (
    anomaly_summary[anomaly_summary['has_anomaly']]
    .nlargest(8, 'anomaly_count')[['anomaly_count', 'anomaly_metrics']]
)
print("주요 이상 감지 날짜:")
print(top_anomalies.to_string())"""),

cell("""# ── 3-3. 이상 감지 결과 히트맵 ───────────────────────────────────────
metrics_cols = [c for c in anomaly_summary.columns if c.endswith('_anomaly')
                and c != 'has_anomaly']
anomaly_binary = anomaly_summary[metrics_cols].astype(int)

fig, ax = plt.subplots(figsize=(16, 5))
im = ax.imshow(anomaly_binary.T, aspect='auto', cmap='Reds', alpha=0.85)

ax.set_yticks(range(len(metrics_cols)))
ax.set_yticklabels([c.replace('_anomaly', '') for c in metrics_cols], fontsize=10)
ax.set_xlabel('날짜 (index)')
ax.set_title('지표별 이상 감지 히트맵 (빨간색=이상)', fontweight='bold', fontsize=13)

# 블랙프라이데이 마킹
bf_idx = anomaly_summary.index.get_indexer([pd.Timestamp('2017-11-24')], method='nearest')[0]
ax.axvline(bf_idx, color='orange', linewidth=2, linestyle='--', label='블랙프라이데이 2017')

delay_idx = anomaly_summary.index.get_indexer([pd.Timestamp('2018-03-05')], method='nearest')[0]
ax.axvline(delay_idx, color='blue', linewidth=2, linestyle='--', label='배송 지연 이상')

ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig('../data/fig_anomaly_heatmap.png', bbox_inches='tight')
plt.show()
print("✓ 이상 탐지 히트맵 완료")"""),

# ── 5. LLM 가설 생성 ─────────────────────────────────────────────────────
cell("""## Step 4. LLM 원인 가설 자동 생성""", "markdown"),

cell("""from llm_client import generate_hypothesis, build_context_from_daily, MOCK_MODE

print(f"현재 모드: {'MOCK (데모용)' if MOCK_MODE else 'LIVE API'}")
print()

# 분석할 이상 날짜 2개 선택
target_dates = [
    (pd.Timestamp('2017-11-24'), 'daily_revenue'),   # 블랙프라이데이 급증
    (pd.Timestamp('2018-03-07'), 'delivery_delay_rate'),  # 배송 지연 이상
]

for target_date, metric in target_dates:
    print("=" * 70)
    context = build_context_from_daily(daily_df, order_df, target_date, metric)
    hypothesis = generate_hypothesis(context)
    print(hypothesis)
    print()"""),

cell("""# ── 핵심: LLM 한계 사례 ───────────────────────────────────────────────
print("=" * 70)
print("★ LLM 한계 사례: 컨텍스트 부족 시 불확실성 표현")
print("=" * 70)
print()
print(\"\"\"[테스트] 단순 review_score 하락에 대해 LLM에 질의 시:\"\"\")

from llm_client import AnomalyContext
edge_case = AnomalyContext(
    date='2018-04-20',
    metric_name='review_score_avg',
    current_value=3.2,
    expected_value=4.1,
    pct_change=-22.0,
    direction='급감',
    trend_7d='하락',
    top_categories=[('beleza_saude', 35.0), ('informatica_acessorios', 28.0)],
    top_states=[('SP', 42.0), ('RJ', 13.0)],
    other_anomalies=['delivery_delay_rate'],
)
result = generate_hypothesis(edge_case)
print(result)
print()
print("→ LLM은 '14일 전 배송 지연'을 가설로 제시했지만,")
print("  실제로 그 날짜의 지연율이 높았는지는 분석가가 직접 확인해야 함.")
print("  LLM이 내린 결론이 아니라, 분석가의 드릴다운 시작점을 제공.")"""),

# ── 6. 세그먼트 드릴다운 ──────────────────────────────────────────────────
cell("""## Step 5. 세그먼트 드릴다운 자동화""", "markdown"),

cell("""from drilldown import get_segment_breakdown, plot_drilldown

# 블랙프라이데이 날짜 드릴다운
bf_date = pd.Timestamp('2017-11-24')
breakdown_bf = get_segment_breakdown(order_df, bf_date, comparison_window=14)

fig = plot_drilldown(breakdown_bf, bf_date, anomaly_metric='daily_revenue')
plt.savefig('../data/fig_drilldown_bf.png', bbox_inches='tight')
plt.show()
print("✓ 블랙프라이데이 드릴다운 완료")"""),

cell("""# 배송 지연 이상 날짜 드릴다운
delay_date = pd.Timestamp('2018-03-07')
breakdown_delay = get_segment_breakdown(order_df, delay_date, comparison_window=14)

fig = plot_drilldown(breakdown_delay, delay_date, anomaly_metric='delivery_delay_rate')
plt.savefig('../data/fig_drilldown_delay.png', bbox_inches='tight')
plt.show()

# 배송 지연 지역 집중 확인
if 'state' in breakdown_delay and not breakdown_delay['state'].empty:
    state_df = breakdown_delay['state']
    print("배송 지연 집중 지역 Top 5:")
    print(state_df[['target_revenue', 'pct_change']].head(5).to_string())"""),

# ── 7. Lag 상관관계 ───────────────────────────────────────────────────────
cell("""## Step 6. 핵심 발견: 배송 지연 → 리뷰 점수 lag 14일""", "markdown"),

cell("""from drilldown import plot_lag_correlation

fig, corr = plot_lag_correlation(daily_df, lag_days=14)
plt.savefig('../data/fig_lag_correlation.png', bbox_inches='tight')
plt.show()

print(f"배송 지연율 vs 14일 후 리뷰 점수 상관계수: {corr:.3f}")
print()
print("해석: 배송 지연율이 높은 날짜 이후 약 14일 뒤 리뷰 점수가 하락하는 패턴.")
print("→ 배송 지연 알람이 리뷰 점수 악화의 선행 지표로 활용 가능.")
print("→ 단, 이 lag는 통계적 패턴이며 인과관계 확정은 별도 검증 필요.")"""),

# ── 8. 결론 ──────────────────────────────────────────────────────────────
cell("""## 결론: 자동화 효과와 분석가 개입 필요성""", "markdown"),

cell("""print(\"\"\"
╔══════════════════════════════════════════════════════════════════╗
║                        분석 결과 요약                            ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  [자동화로 효과를 본 영역]                                        ║
║  ✓ 이상 감지: MAD 알고리즘으로 IQR 대비 false positive 감소      ║
║  ✓ 드릴다운: 이상 날짜 즉시 카테고리/지역/결제/유저 분해         ║
║  ✓ 가설 생성: LLM이 1차 원인 가설 3~5개 자동 정리               ║
║  ✓ Lag 탐지: 배송 지연 → 리뷰 점수 14일 lag 패턴 자동 감지      ║
║                                                                  ║
║  [분석가 검토가 반드시 필요한 영역]                              ║
║  ✗ 최종 원인 확정: LLM 가설은 시작점, 내부 이벤트 캘린더 필요   ║
║  ✗ 인과관계 vs 상관관계: lag 패턴 ≠ 인과관계                    ║
║  ✗ 비즈니스 판단: "대응할 것인가"는 도메인 맥락 필요            ║
║  ✗ 이상 vs 정상 스파이크: 블랙프라이데이 구별은 외부 정보 필요  ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝

결론:
변동 감지와 세그먼트 드릴다운은 자동화 효과가 명확하나,
최종 해석(왜 이 변동이 발생했는가)은 비즈니스 맥락과
도메인 이해를 갖춘 분석가의 검토가 반드시 필요합니다.

AI는 분석가가 더 빠르게 올바른 질문에 집중하도록 돕는 도구입니다.
\"\"\")"""),

]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.9.0"},
    },
    "cells": cells,
}

out_path = "notebooks/olist_anomaly_analysis.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"노트북 생성 완료: {out_path}")
