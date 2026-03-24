"""
LLM 원인 가설 생성 클라이언트.

MOCK_MODE=True (기본): API 키 없이도 실행 가능한 미리 정의된 응답 반환.
MOCK_MODE=False: 실제 Anthropic API 호출.

인터뷰 시 MOCK_MODE=True로 실행해 흐름을 보여주고,
실제 구현 여부를 설명.
"""

import os
from dataclasses import dataclass
from typing import Optional
import pandas as pd

MOCK_MODE = True  # API 키 없을 때 True로 설정


@dataclass
class AnomalyContext:
    """LLM에 전달할 이상 감지 컨텍스트"""
    date: str
    metric_name: str
    current_value: float
    expected_value: float
    pct_change: float
    direction: str  # "급증" or "급감"
    trend_7d: str   # "상승", "하락", "횡보"
    top_categories: list  # [(category, contribution_pct), ...]
    top_states: list      # [(state, contribution_pct), ...]
    other_anomalies: list # 동시 발생한 다른 지표 이상


MOCK_RESPONSES = {
    # 블랙프라이데이 타입 (매출/주문 급증)
    "revenue_spike": """
[이상 감지 분석 결과]
날짜: {date} | 지표: {metric_name} {direction} ({pct_change:+.1f}%)

[원인 가설 후보]
1. **계절성 프로모션 이벤트** (가능성: 높음)
   - 브라질 블랙프라이데이 또는 시즌 세일 기간과 일치 가능
   - 검증 방법: 프로모션 캘린더 교차 확인, 쿠폰/할인 사용률 조회
   - 카테고리 집중 여부({top_cat}) 확인 필요

2. **신규 카테고리 또는 대형 판매자 런칭** (가능성: 중간)
   - 특정 판매자의 대량 주문 혹은 신규 상품군 노출 가능
   - 검증 방법: 판매자별 매출 기여도 집중도(HHI) 계산

3. **외부 미디어/SNS 바이럴** (가능성: 낮음)
   - 데이터 외부 정보 필요 (SNS 언급량 등)

[분석가 검토 필요 사항]
⚠️ 위 가설은 수치 패턴 기반입니다. 최종 판단을 위해 다음이 필요합니다:
- 당일 내부 프로모션 이력 확인
- 전년 동기 비교
- 판매자 공지사항 확인
""",

    # 배송 지연 급증 타입
    "delay_spike": """
[이상 감지 분석 결과]
날짜: {date} | 지표: {metric_name} {direction} ({pct_change:+.1f}%)

[원인 가설 후보]
1. **특정 지역 물류 병목** (가능성: 높음)
   - 집중 발생 주: {top_state}
   - 해당 지역 물류 파트너사 이슈 가능성
   - 검증 방법: 배송사별 지연율 비교, 지역별 평균 배송일수 추이

2. **주문량 급증 후 처리 지연** (가능성: 중간)
   - 7~14일 전 매출 급증 이후 물류 처리 한계 도달 가능
   - 검증 방법: 14일 전 주문량 확인, 창고별 처리 현황

3. **외부 요인 (날씨, 파업, 공휴일)** (가능성: 중간)
   - 브라질 물류 파업 이력 교차 확인 필요

[분석가 검토 필요 사항]
⚠️ 배송 지연은 14일 lag 후 리뷰 점수에 영향합니다.
현재 지연율이 지속되면 {lag_date} 전후 리뷰 점수 하락 예상.
물류팀 즉시 확인 권고.
""",

    # 리뷰 점수 하락 타입
    "review_drop": """
[이상 감지 분석 결과]
날짜: {date} | 지표: {metric_name} {direction} ({pct_change:+.1f}%)

[원인 가설 후보]
1. **약 14일 전 배송 지연의 lag 효과** (가능성: 높음)
   - 리뷰 점수는 배송 완료 후 작성되므로 지연 이슈와 2주 시차 존재
   - 검증 방법: 14일 전 delivery_delay_rate 확인 → 패턴 일치 여부

2. **특정 카테고리 품질 이슈** (가능성: 중간)
   - 집중 발생 카테고리: {top_cat}
   - 검증 방법: 카테고리별 리뷰 점수 분포, 리뷰 텍스트 키워드 분석

3. **신규 유저 비율 증가** (가능성: 낮음)
   - 신규 유저는 초기 기대치가 높아 점수 편향이 있을 수 있음

[분석가 검토 필요 사항]
⚠️ 이 가설은 lag 상관관계 기반입니다.
인과관계 확정을 위해 실제 리뷰 텍스트 샘플 분석이 필요합니다.
""",

    # 기본 응답
    "default": """
[이상 감지 분석 결과]
날짜: {date} | 지표: {metric_name} {direction} ({pct_change:+.1f}%)

[원인 가설 후보]
1. **데이터 수집/처리 오류** (가능성: 중간)
   - 로그 파이프라인 이슈 또는 집계 로직 변경 여부 확인 필요

2. **단기 외부 충격** (가능성: 중간)
   - 동시 발생 지표 이상 {other}: 복합 원인 가능성

3. **일시적 노이즈** (가능성: 낮음)
   - 단일 발생이면 재발 여부 모니터링

[분석가 검토 필요 사항]
⚠️ 현재 컨텍스트만으로는 원인 특정이 어렵습니다.
추가 정보 없이 확정적 판단은 권고하지 않습니다.
""",
}


def _classify_anomaly_type(context: AnomalyContext) -> str:
    """이상 유형 분류 (Mock 응답 선택용)"""
    if "revenue" in context.metric_name or "orders" in context.metric_name:
        if context.direction == "급증":
            return "revenue_spike"
    if "delay" in context.metric_name:
        return "delay_spike"
    if "review" in context.metric_name:
        return "review_drop"
    return "default"


def _format_mock_response(context: AnomalyContext) -> str:
    anomaly_type = _classify_anomaly_type(context)
    template = MOCK_RESPONSES[anomaly_type]

    top_cat = context.top_categories[0][0] if context.top_categories else "N/A"
    top_state = context.top_states[0][0] if context.top_states else "N/A"
    other = ", ".join(context.other_anomalies) if context.other_anomalies else "없음"

    # lag 날짜 계산
    try:
        lag_date = (pd.Timestamp(context.date) + pd.Timedelta(days=14)).strftime("%Y-%m-%d")
    except Exception:
        lag_date = "약 14일 후"

    return template.format(
        date=context.date,
        metric_name=context.metric_name,
        pct_change=context.pct_change,
        direction=context.direction,
        top_cat=top_cat,
        top_state=top_state,
        other=other,
        lag_date=lag_date,
    )


def _call_anthropic_api(context: AnomalyContext) -> str:
    """실제 Anthropic API 호출"""
    try:
        import anthropic
    except ImportError:
        raise ImportError("pip install anthropic 필요")

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY 환경 변수 필요")

    client = anthropic.Anthropic(api_key=api_key)

    prompt = f"""
당신은 이커머스 데이터 분석가를 돕는 AI입니다.
아래 이상 감지 결과에 대해 원인 가설 후보 3~5개를 생성하세요.

각 가설에는:
1. 가설 내용
2. 가능성 (높음/중간/낮음)
3. 검증 방법

**중요**: 결론을 내리지 마세요. 가설 후보만 제시하세요.
분석가가 최종 판단을 해야 합니다.

[이상 감지 정보]
- 날짜: {context.date}
- 지표: {context.metric_name}
- 변화: {context.direction} ({context.pct_change:+.1f}%)
- 7일 추세: {context.trend_7d}
- 상위 카테고리: {context.top_categories}
- 상위 지역: {context.top_states}
- 동시 이상 발생 지표: {context.other_anomalies}
"""

    message = client.messages.create(
        model="claude-3-5-haiku-20241022",
        max_tokens=800,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text


def generate_hypothesis(context: AnomalyContext) -> str:
    """
    이상 감지 결과에 대한 원인 가설 생성.

    MOCK_MODE=True면 사전 정의된 응답 반환.
    MOCK_MODE=False면 실제 API 호출.
    """
    if MOCK_MODE:
        return _format_mock_response(context)
    else:
        return _call_anthropic_api(context)


def build_context_from_daily(
    daily_df: pd.DataFrame,
    order_df: pd.DataFrame,
    anomaly_date: pd.Timestamp,
    metric: str,
) -> AnomalyContext:
    """daily_df와 order_df에서 AnomalyContext 자동 구성"""
    row = daily_df.loc[anomaly_date]
    value = row[metric]

    # 기대값: 14일 rolling median (당일 제외)
    past = daily_df[metric][:anomaly_date].iloc[-14:]
    expected = past.median()
    pct_change = (value - expected) / (expected + 1e-9) * 100
    direction = "급증" if pct_change > 0 else "급감"

    # 7일 추세
    trend_vals = daily_df[metric][:anomaly_date].iloc[-7:]
    slope = trend_vals.diff().mean()
    trend_7d = "상승" if slope > 0.01 * expected else ("하락" if slope < -0.01 * expected else "횡보")

    # 상위 카테고리
    day_orders = order_df[order_df["order_date"].dt.date == anomaly_date.date()]
    if len(day_orders) > 0:
        cat_revenue = day_orders.groupby("product_category")["price"].sum()
        top_cats = [
            (cat, round(rev / cat_revenue.sum() * 100, 1))
            for cat, rev in cat_revenue.nlargest(3).items()
        ]
        state_cnt = day_orders.groupby("customer_state")["order_id"].count()
        top_states = [
            (state, round(cnt / len(day_orders) * 100, 1))
            for state, cnt in state_cnt.nlargest(3).items()
        ]
    else:
        top_cats = []
        top_states = []

    return AnomalyContext(
        date=str(anomaly_date.date()),
        metric_name=metric,
        current_value=round(value, 2),
        expected_value=round(expected, 2),
        pct_change=round(pct_change, 1),
        direction=direction,
        trend_7d=trend_7d,
        top_categories=top_cats,
        top_states=top_states,
        other_anomalies=[],
    )
