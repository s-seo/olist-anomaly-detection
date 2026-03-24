"""
Olist 스키마와 동일한 구조의 합성 데이터 생성기.
실제 Olist CSV가 없을 때 사용. 동일 컬럼명 유지.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

CATEGORIES = [
    "beleza_saude",         # 뷰티/헬스 (올리브영 유사)
    "informatica_acessorios",
    "moveis_decoracao",
    "esporte_lazer",
    "utilidades_domesticas",
    "relogios_presentes",
    "brinquedos",
    "cama_mesa_banho",
    "telefonia",
    "automotivo",
]

STATES = {
    "SP": 0.42, "RJ": 0.13, "MG": 0.10,
    "RS": 0.06, "PR": 0.06, "SC": 0.04,
    "BA": 0.04, "GO": 0.03, "DF": 0.03, "PE": 0.02,
    "CE": 0.02, "AM": 0.01, "others": 0.04,
}

PAYMENT_TYPES = ["credit_card", "boleto", "voucher", "debit_card"]
PAYMENT_WEIGHTS = [0.74, 0.19, 0.05, 0.02]


def _generate_date_range(start="2017-01-01", end="2018-08-31"):
    return pd.date_range(start=start, end=end, freq="D")


def _black_friday_multiplier(date):
    """블랙프라이데이 및 시즌 효과"""
    d = pd.Timestamp(date)
    # Black Friday 2017: 2017-11-24
    if d.year == 2017 and d.month == 11 and 20 <= d.day <= 27:
        return 3.5 if d.day in [24, 25] else 1.8
    # Black Friday 2018: 2018-11-23 (데이터 범위 밖이지만 미리 준비)
    # 크리스마스 시즌
    if d.month == 12 and d.day >= 10:
        return 1.4
    # 연초 소강
    if d.month == 1:
        return 0.75
    # 요일 효과
    if d.weekday() >= 5:  # 주말
        return 0.85
    return 1.0


def _delivery_delay_multiplier(date):
    """특정 기간 배송 지연 이상 주입"""
    d = pd.Timestamp(date)
    # 2018-03 북부 물류 파업 시뮬레이션
    if d.year == 2018 and d.month == 3 and 5 <= d.day <= 15:
        return 4.5
    # 연말 물량 집중
    if d.month == 12 and d.day >= 20:
        return 2.2
    return 1.0


def generate_daily_metrics(start="2017-01-01", end="2018-08-31"):
    """
    일별 핵심 지표 DataFrame 생성.
    실제 Olist 집계 결과와 동일한 컬럼 구조.
    """
    dates = _generate_date_range(start, end)
    base_orders = 400  # 일 평균 주문

    records = []
    for d in dates:
        bf_mult = _black_friday_multiplier(d)
        delay_mult = _delivery_delay_multiplier(d)

        # 노이즈 추가
        noise = np.random.normal(1.0, 0.08)

        n_orders = max(10, int(base_orders * bf_mult * noise))
        avg_price = np.random.normal(140, 20)
        revenue = n_orders * avg_price * np.random.normal(1.0, 0.05)

        # 배송 지연율 (정상 5~8%, 이상 기간 최대 35%)
        base_delay = np.random.beta(2, 30)  # ~6%
        delay_rate = min(0.95, base_delay * delay_mult)

        # 리뷰 점수 (배송 지연 14일 lag 반영 → 생성 시 직접 반영)
        review_base = 4.1 - delay_rate * 3
        review_score = np.clip(
            np.random.normal(review_base, 0.15), 1.0, 5.0
        )

        records.append({
            "date": d,
            "daily_orders": n_orders,
            "daily_revenue": round(revenue, 2),
            "avg_order_value": round(revenue / n_orders, 2),
            "review_score_avg": round(review_score, 3),
            "delivery_delay_rate": round(delay_rate, 4),
            "payment_failure_rate": round(
                np.random.beta(1, 50) * (1 + delay_mult * 0.1), 4
            ),
        })

    return pd.DataFrame(records).set_index("date")


def generate_order_level_data(n_orders=50000,
                               start="2017-01-01", end="2018-08-31"):
    """
    주문 단위 데이터 (세그먼트 드릴다운용).
    olist_orders + order_items + products 조인 결과 구조.
    """
    dates = pd.date_range(start=start, end=end, freq="D")

    # 날짜별 주문 수 가중치 (블랙프라이데이 반영)
    weights = np.array([_black_friday_multiplier(d) for d in dates])
    weights = weights / weights.sum()

    order_dates = np.random.choice(dates, size=n_orders, p=weights)

    state_names = list(STATES.keys())[:-1]  # 'others' 제외
    state_weights = [STATES[s] for s in state_names]
    state_weights_norm = np.array(state_weights) / sum(state_weights)

    records = []
    for i, d in enumerate(order_dates):
        category = np.random.choice(CATEGORIES)
        state = np.random.choice(state_names, p=state_weights_norm)
        payment_type = np.random.choice(PAYMENT_TYPES, p=PAYMENT_WEIGHTS)

        # 카테고리별 단가 차이
        price_map = {
            "beleza_saude": (50, 20),
            "informatica_acessorios": (180, 80),
            "moveis_decoracao": (250, 120),
            "esporte_lazer": (120, 60),
            "utilidades_domesticas": (90, 40),
            "relogios_presentes": (200, 100),
            "brinquedos": (70, 30),
            "cama_mesa_banho": (110, 50),
            "telefonia": (300, 150),
            "automotivo": (160, 70),
        }
        mu, sigma = price_map.get(category, (120, 50))
        price = max(10, np.random.normal(mu, sigma))

        # 배송 지연 여부
        delay_mult = _delivery_delay_multiplier(d)
        is_delayed = np.random.random() < (0.06 * delay_mult)

        # 리뷰 점수
        if is_delayed:
            review = np.clip(np.random.normal(2.8, 0.8), 1, 5)
        else:
            review = np.clip(np.random.normal(4.2, 0.7), 1, 5)

        records.append({
            "order_id": f"OL{i:06d}",
            "order_date": d,
            "product_category": category,
            "customer_state": state,
            "payment_type": payment_type,
            "price": round(price, 2),
            "review_score": int(round(review)),
            "is_delayed": is_delayed,
            "is_new_customer": np.random.random() < 0.65,
        })

    df = pd.DataFrame(records)
    df["order_date"] = pd.to_datetime(df["order_date"])
    return df.sort_values("order_date").reset_index(drop=True)


def save_data(output_dir="data"):
    """데이터를 CSV로 저장"""
    import os
    os.makedirs(output_dir, exist_ok=True)

    print("Generating daily metrics...")
    daily = generate_daily_metrics()
    daily.to_csv(f"{output_dir}/daily_metrics.csv")
    print(f"  → {len(daily)} rows saved to daily_metrics.csv")

    print("Generating order-level data...")
    orders = generate_order_level_data()
    orders.to_csv(f"{output_dir}/order_data.csv", index=False)
    print(f"  → {len(orders)} rows saved to order_data.csv")

    return daily, orders


if __name__ == "__main__":
    save_data()
    print("Done.")
