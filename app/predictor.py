import calendar
from datetime import date, datetime, timedelta, timezone
from os import getenv
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from dotenv import load_dotenv


load_dotenv()

# feature_importances_(전역 중요도) 대신 SHAP(TreeExplainer)로 유저별·예측별 기여도를
# 계산한다. 한국어 설명은 화면 문구용 - 내부 컬럼명을 그대로 보여주면 사용자가 이해 못 함.
_FEATURE_LABELS: dict[str, str] = {
    "spend": "이번 달 지출",
    "bill": "카드 청구액",
    "card_outstanding_balance": "카드 미결제 잔액",
    "credit_limit": "신용 한도",
    "spend_lag_1": "지난달 지출",
    "spend_2m_avg": "최근 2개월 평균 지출",
    "spend_3m_avg": "최근 3개월 평균 지출",
    "spend_cv_3m": "최근 지출 변동성",
    "spend_growth_rate": "지출 증가 추세",
    "bill_to_spend_ratio": "지출 대비 카드 청구 비율",
    "edu_spend": "교육비 지출",
    "fin_stress": "재정 부담 지표",
    "spend_to_limit_ratio": "한도 대비 지출 비율",
    "balance_to_limit_ratio": "한도 대비 잔액 비율",
    "bill_to_limit_ratio": "한도 대비 청구액 비율",
    "installment_balance_to_limit_ratio": "한도 대비 할부잔액 비율",
    "dining_spend": "식비 지출",
    "transport_spend": "교통비 지출",
    "payment_spend": "주거·통신 납부액",
    "shopping_spend": "쇼핑 지출",
    "leisure_spend": "여가 지출",
    "dining_spend_ratio": "전체 지출 중 식비 비중",
    "transport_spend_ratio": "전체 지출 중 교통비 비중",
    "payment_spend_ratio": "전체 지출 중 주거·통신비 비중",
    "shopping_spend_ratio": "전체 지출 중 쇼핑 비중",
    "leisure_spend_ratio": "전체 지출 중 여가비 비중",
    "dining_spend_growth_rate": "식비 증가 추세",
    "transport_spend_growth_rate": "교통비 증가 추세",
    "payment_spend_growth_rate": "주거·통신비 증가 추세",
    "shopping_spend_growth_rate": "쇼핑 증가 추세",
    "leisure_spend_growth_rate": "여가비 증가 추세",
}

_CATEGORY_SPEND_COLUMNS = ["dining_spend", "transport_spend", "payment_spend", "shopping_spend", "leisure_spend"]

# 사용자에게 보여줄 설명 단위. 가계부 카테고리(식비/교통/주거·통신/쇼핑/여가)와 전체 소비 추세.
_GROUP_LABELS: dict[str, str] = {
    "level": "최근 지출 수준",
    "change": "월별 지출 변화",
    "dining": "식비",
    "transport": "교통비",
    "payment": "주거·통신 고정비",
    "shopping": "쇼핑",
    "leisure": "여가",
}
_FEATURE_GROUP: dict[str, str] = {
    **{name: "level" for name in ("spend", "spend_lag_1", "spend_2m_avg", "spend_3m_avg")},
    **{name: "change" for name in ("spend_cv_3m", "spend_growth_rate")},
    **{f"{base}_spend{suffix}": group
       for base, group in (("dining", "dining"), ("transport", "transport"), ("payment", "payment"),
                           ("shopping", "shopping"), ("leisure", "leisure"))
       for suffix in ("", "_ratio", "_growth_rate")},
}

_GROUP_CATEGORY_COLUMN = {
    "dining": "dining_spend", "transport": "transport_spend", "payment": "payment_spend",
    "shopping": "shopping_spend", "leisure": "leisure_spend",
}


def _man(won: float) -> str:
    value = f"{won / 10000:.1f}"
    return (value[:-2] if value.endswith(".0") else value) + "만원"


def _describe_group(group_key: str, row: pd.Series, month_label: str | None) -> str:
    """사용자가 가계부에 적은 실제 숫자를 붙여서 "어느 지출 얘기인지" 바로 보이게 한다."""
    base = _GROUP_LABELS.get(group_key, group_key)
    try:
        if group_key == "level":
            return f"최근 3개월 평균 지출 {_man(row['spend_3m_avg'])}"
        if group_key == "change":
            growth = float(row["spend_growth_rate"])
            if abs(growth) < 0.005:
                return "지난달과 지출 비슷"
            return f"지난달 대비 지출 {abs(growth) * 100:.0f}% {'증가' if growth > 0 else '감소'}"
        column = _GROUP_CATEGORY_COLUMN.get(group_key)
        if column is not None:
            prefix = f"{month_label} " if month_label else "이번 달 "
            return f"{prefix}{base} {_man(row[column])}"
    except (KeyError, TypeError, ValueError):
        pass
    return base


_COMPARISON_ROWS = (
    ("payment", "payment_spend", "주거·통신"),
    ("dining", "dining_spend", "식비"),
    ("transport", "transport_spend", "교통비"),
    ("shopping", "shopping_spend", "쇼핑"),
    ("leisure", "leisure_spend", "여가"),
)


def _category_comparison(featured: pd.DataFrame) -> tuple[list[dict], bool]:
    """사용자에게 보여줄 "내 평소(지난 최대 3개월 평균) -> 이번 달" 항목별 비교.
    전부 가계부에 입력된 숫자로만 계산한다(이번 달이 덜 끝났으면 predict에서 이미 보정된 값).
    카테고리가 아닌 지출(기타)은 총지출에서 카테고리 합을 뺀 나머지로 구한다."""
    if len(featured) < 2:
        return [], False
    frame = featured.copy()
    category_columns = [column for _, column, _ in _COMPARISON_ROWS]
    frame["other_spend"] = (frame["spend"] - frame[category_columns].sum(axis=1)).clip(lower=0)
    past = frame.iloc[max(0, len(frame) - 4): len(frame) - 1]
    current = frame.iloc[-1]
    rows = []
    for key, column, label in [*_COMPARISON_ROWS, ("other", "other_spend", "기타")]:
        average, now = float(past[column].mean()), float(current[column])
        if average < 1 and now < 1:
            continue
        diff = now - average
        if average < 1:
            status = "new"
        elif diff >= 20_000 and now >= average * 1.2:
            status = "up"
        elif diff <= -20_000 and now <= average * 0.8:
            status = "down"
        else:
            status = "flat"
        rows.append({"category": key, "label": label, "average_won": int(round(average)),
                     "current_won": int(round(now)), "status": status})
    return rows, True


_shap_explainer_cache: dict[int, "shap.TreeExplainer"] = {}


def _shap_explainer_for(model) -> "shap.TreeExplainer":
    # id(model)로 캐싱 - 프로세스 생애 동안 모델 객체는 한 번만 로드되므로(_get_model_bundle의
    # _model_load_attempted 가드) TreeExplainer도 매 요청마다 새로 만들 필요가 없다.
    key = id(model)
    if key not in _shap_explainer_cache:
        _shap_explainer_cache[key] = shap.TreeExplainer(model)
    return _shap_explainer_cache[key]


def _regressor_impacts(regressor, latest_row: pd.DataFrame, feature_columns: list[str], log1p: bool,
                       month_label: str | None = None,
                       background: pd.DataFrame | None = None) -> tuple[list[dict], int | None]:
    """회귀기가 log1p(target)로 학습됐으면 SHAP 값도 log1p 스케일에서 나온다. 로그 스케일
    기여도는 그대로 더해지지 않으므로(expm1이 비선형), "이 피처 하나만 기준값(base_value)에
    더했을 때 원 단위 예측이 얼마나 바뀌는가"로 근사한다 - 정확한 가산분해는 아니지만
    방향(+/-)과 대략적인 크기는 그대로 유지되는 통상적인 근사 방식이다."""
    # background(내 과거 몇 달의 입력값)가 주어지면 "평균적인 사람" 대신 "내 과거의 나"를 기준점으로
    # 삼아 설명한다 - 이때 base_won이 곧 "내 과거 상태에서의 AI 예상 지출"이다.
    personal = background is not None and len(background) > 0
    if personal:
        explainer = shap.TreeExplainer(regressor, data=background, feature_perturbation="interventional")
    else:
        explainer = _shap_explainer_for(regressor)
    shap_values = explainer.shap_values(latest_row)[0]
    base_value = explainer.expected_value
    base_value = base_value[0] if isinstance(base_value, (list, np.ndarray)) else base_value

    base_won = np.expm1(base_value) if log1p else base_value
    # 같은 주제의 피처들(예: 식비 금액/비중/증가추세)은 사용자 입장에선 "식비" 하나이므로
    # 그룹별로 SHAP을 먼저 합산한 뒤 원 단위로 환산한다(로그 스케일에서 합산해야 정확).
    group_shap: dict[str, float] = {}
    for feature, shap_value in zip(feature_columns, shap_values, strict=True):
        group_key = _FEATURE_GROUP.get(feature, feature)
        group_shap[group_key] = group_shap.get(group_key, 0.0) + float(shap_value)

    impacts = []
    for group_key, shap_sum in group_shap.items():
        if log1p:
            group_won = np.expm1(base_value + shap_sum) - base_won
        else:
            group_won = shap_sum
        impacts.append({
            "feature": group_key,
            "description": _describe_group(group_key, latest_row.iloc[0], month_label)
            if group_key in _GROUP_LABELS else _FEATURE_LABELS.get(group_key, group_key),
            "impact_won": int(round(group_won)),
            "direction": "increase" if group_won >= 0 else "decrease",
        })
    impacts.sort(key=lambda item: abs(item["impact_won"]), reverse=True)
    return impacts[:3], (int(round(base_won)) if personal else None)

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = Path(getenv("USER_MONTH_FEATURES_CSV", ROOT / "Data" / "processed" / "user_month_features.csv"))
_MODELS_DIR = Path(__file__).resolve().parent / "models"
# 가계부 항목만으로 학습한 모델(train_ledger_only.py)이 있으면 우선 사용. 없으면 기존 모델로 폴백.
_DEFAULT_MODEL = _MODELS_DIR / "spend_predictor_ledger.pkl"
if not _DEFAULT_MODEL.exists():
    _DEFAULT_MODEL = _MODELS_DIR / "spend_predictor.pkl"
MODEL_PATH = Path(getenv("SPEND_MODEL_PATH", _DEFAULT_MODEL))

_model_bundle: dict | None = None
_model_load_attempted = False


def _get_model_bundle() -> dict | None:
    """train.py로 미리 학습해둔 LightGBM 모델을 최초 1회만 로드해 재사용한다.
    모델 파일이 없거나(아직 학습 전이면) 로드 자체가 실패하면(예: 배포 이미지에
    lightgbm 네이티브 확장이 요구하는 시스템 라이브러리가 빠진 경우) None을 반환해
    휴리스틱 경로로 폴백한다 - 모델 문제로 /predict/spending 전체가 죽지 않도록."""
    global _model_bundle, _model_load_attempted
    if not _model_load_attempted:
        _model_load_attempted = True
        if MODEL_PATH.exists():
            try:
                _model_bundle = joblib.load(MODEL_PATH)
            except Exception:
                _model_bundle = None
    return _model_bundle


# BE 실시간 요청 스키마(FinancialRecordInput)는 balance/credit_score라는 이름을 그대로 씀.
# 학습 데이터(user_month_features.csv)는 오해를 막기 위해 이름을 정정했으므로,
# records로 들어온 값만 여기서 내부 명칭으로 맞춰준다. BE 쪽 계약은 건드리지 않는다.
_BE_FIELD_RENAME = {"balance": "card_outstanding_balance", "credit_score": "credit_limit"}


# 이번 달이 아직 안 끝났으면 그 달 지출은 "일부만 쌓인 값"이라 AI가 "지출이 확 줄었다"고
# 오해한다. 매일/매주 나가는 지출(식비, 교통)만 보정한다: 지난 날짜는 실제 기록을 쓰고,
# 남은 날짜는 "내 지난 달들의 하루 평균 x 남은 일수"로 채운다. (단순히 일수 비율로 곱하면
# 며칠치 기록이 한 달로 부풀어 크게 흔들리기 때문.) 월세·통신비(월 1회 고정비)나 쇼핑/기타
# (가끔 한 번)는 그대로 둔다. 비교할 지난 달이 없으면 일수 비율 환산으로 대체한다.
def _today_kst() -> date:
    # 컨테이너 시계는 UTC라 한국 날짜와 최대 9시간 어긋난다(tzdata 없이도 동작하게 고정 오프셋 사용).
    return datetime.now(timezone(timedelta(hours=9))).date()


# SHAP 설명에 쓰이는 3개월 평균 등 이력 피처가 실제 값을 가지려면 최소 이만큼의 월별 기록이 필요하다.
_MIN_MONTHS_FOR_EXPLANATION = 3
_PRORATE_COLUMNS = ("dining_spend", "transport_spend")


def _adjust_for_partial_month(history: pd.DataFrame, today: date | None = None) -> pd.DataFrame:
    today = today or _today_kst()
    if history.empty:
        return history
    last_month = history["month"].iloc[-1]
    days_in_month = calendar.monthrange(today.year, today.month)[1]
    if (last_month.year, last_month.month) != (today.year, today.month) or today.day >= days_in_month:
        return history
    elapsed, remaining = today.day, days_in_month - today.day
    past = history.iloc[:-1]
    past_days = past["month"].apply(lambda m: calendar.monthrange(m.year, m.month)[1]) if len(past) else None
    adjusted = history.copy()
    extra = 0.0
    for column in _PRORATE_COLUMNS:
        if column not in adjusted.columns:
            continue
        position = adjusted.columns.get_loc(column)
        so_far = float(adjusted.iloc[-1, position] or 0)
        if past_days is not None:
            daily_rate = float((past[column] / past_days).mean())
            projected = so_far + daily_rate * remaining
        else:
            projected = so_far * days_in_month / elapsed
        adjusted.iloc[-1, position] = round(projected)
        extra += projected - so_far
    spend_position = adjusted.columns.get_loc("spend")
    adjusted.iloc[-1, spend_position] = round(float(adjusted.iloc[-1, spend_position]) + extra)
    return adjusted


def load_history(user_id: str, records: list[dict] | None = None) -> pd.DataFrame:
    # BE always passes a list (never None) once it starts sending real-time records -
    # a user with no ledger entries yet shows up here as an empty list, not None.
    # `if records:` treated that the same as "records not supplied", so a brand-new
    # account fell through to the offline training CSV below, which isn't bundled in
    # the deployed image and made /predict/spending fail with 503 for every such user.
    if records is not None:
        if not records:
            raise ValueError(f"No financial history for user_id={user_id}")
        frame = pd.DataFrame(records).rename(columns=_BE_FIELD_RENAME)
        user_frame = frame[frame["user_id"] == user_id].copy()
        if user_frame.empty:
            raise ValueError(f"No financial history for user_id={user_id}")
        user_frame["month"] = pd.to_datetime(user_frame["month"])
        return user_frame.sort_values("month")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Real feature file is required: {DATA_PATH}")
    frame = pd.read_csv(DATA_PATH)
    user_frame = frame[frame["user_id"] == user_id].copy()
    if user_frame.empty:
        raise ValueError(f"No financial history for user_id={user_id}")
    user_frame["month"] = pd.to_datetime(user_frame["month"])
    return user_frame.sort_values("month")


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """미래 데이터로 결측을 채우지 않는다(bfill 금지, train.py와 동일 원칙).
    실시간 추론은 항상 마지막 행(featured.tail(1))만 사용하므로, 이력이 짧아 앞쪽
    행의 2/3개월 평균이 비어도 그 행이 실제로 예측에 쓰이는 일은 없다.

    train.py의 tier1(즉시 반영 가능 피처)까지만 계산한다 - 배포 모델(spend_predictor.pkl)이
    tier1로 학습되기 때문. tier2(01번 인구통계)/tier3(03번 업종별 소비)는 BE가 보내는
    실시간 스키마에 없는 값이라 여기서 계산하지 않는다(오프라인 검증 전용, train.py 참고)."""
    result = frame.copy()
    for optional_column in ("credit_limit", "card_outstanding_balance", "edu_spend", "fin_stress", "installment_balance", *_CATEGORY_SPEND_COLUMNS):
        if optional_column not in result:
            result[optional_column] = 0
        result[optional_column] = result[optional_column].fillna(0)
    result["spend_lag_1"] = result["spend"].shift(1)
    result["spend_2m_avg"] = result["spend"].rolling(2).mean()
    result["spend_3m_avg"] = result["spend"].rolling(3).mean()
    # train.py의 build_features와 동일 규칙(rolling(3), shift 없음) - tier0부터 배포 tier까지 사용.
    result["spend_cv_3m"] = result["spend"].rolling(3).std() / result["spend_3m_avg"].clip(lower=1)
    result["spend_growth_rate"] = result["spend"].pct_change().replace([float("inf"), float("-inf")], 0).fillna(0)
    result["bill_to_spend_ratio"] = result["bill"] / result["spend"].clip(lower=1)

    limit_denom = result["credit_limit"].clip(lower=1)
    result["spend_to_limit_ratio"] = result["spend"] / limit_denom
    result["balance_to_limit_ratio"] = result["card_outstanding_balance"] / limit_denom
    result["bill_to_limit_ratio"] = result["bill"] / limit_denom
    result["installment_balance_to_limit_ratio"] = result["installment_balance"] / limit_denom

    # train.py의 CATEGORY_SPEND_COLS 피처와 동일 규칙(비중, 전월 대비 증가율).
    # 실시간 추론은 단일 유저 프레임이라 groupby 없이 바로 pct_change()만 쓴다.
    for column in _CATEGORY_SPEND_COLUMNS:
        result[f"{column}_ratio"] = result[column] / result["spend"].clip(lower=1)
        result[f"{column}_growth_rate"] = result[column].pct_change().replace([float("inf"), float("-inf")], 0).fillna(0)
    return result.fillna(0)


def predict_next_spend(user_id: str, records: list[dict] | None = None) -> dict:
    history = load_history(user_id, records)
    history = _adjust_for_partial_month(history)
    featured = build_features(history)

    bundle = _get_model_bundle()
    personal_baseline: int | None = None  # "내 과거 상태에서의 AI 예상 지출"(개인 기준점 설명일 때만)

    if bundle is not None and bundle.get("mode") == "two_stage":
        feature_columns = bundle["feature_columns"]
        latest_row = featured.tail(1)[feature_columns]
        will_spend = int(bundle["classifier"].predict(latest_row)[0])
        # 분류기가 "지출 없음"이라 해도(경계 확률 포함) 최근 3개월에 지출 기록이 있는 유저라면
        # 0원 예측은 비현실적이다. 이 경우 회귀기로 금액과 SHAP 설명을 구한다.
        # 최근 지출이 전혀 없는 유저만 진짜 "지출 없음"으로 처리한다.
        if will_spend == 0 and featured["spend"].tail(3).sum() > 0:
            will_spend = 1
        if will_spend == 0:
            # 지출이 없을 거라는 예측이라 "얼마나 기여했는지"(원 단위)를 설명할 대상 자체가
            # 없다 - 분류기 SHAP은 확률(로짓) 스케일이라 won으로 억지 환산하면 의미가 왜곡된다.
            prediction = 0
            impacts = []
        else:
            regressor_output = bundle["regressor"].predict(latest_row)[0]
            # train.py가 log1p(target)로 학습한 모델이면 expm1로 되돌린다.
            # 이 키가 없는(구버전) 모델 파일은 원래대로 raw 스케일 그대로 사용(하위호환).
            log1p = bundle.get("target_transform") == "log1p"
            prediction = int(max(0, np.expm1(regressor_output) if log1p else regressor_output))
            month_label = f"{featured['month'].iloc[-1].month}월" if "month" in featured else None
            # 내 과거 기준점: 3개월 평균이 실제로 계산 가능한 과거 행(앞 2행 제외, 현재 행 제외) 최대 3개
            row_count = len(featured)
            past_rows = featured.iloc[max(2, row_count - 4): row_count - 1]
            background = past_rows[feature_columns] if len(past_rows) >= 1 else None
            impacts, personal_baseline = _regressor_impacts(
                bundle["regressor"], latest_row, feature_columns, log1p, month_label, background)
    elif bundle is not None:
        # mode가 two_stage가 아닌 구버전 번들 - 지금 train.py는 항상 two_stage로만 저장하므로
        # 실질적으로 도달하지 않는 하위호환 경로다. SHAP 설명 없이 예측값만 제공한다.
        model = bundle["model"]
        feature_columns = bundle["feature_columns"]
        latest_row = featured.tail(1)[feature_columns]
        prediction = int(max(0, model.predict(latest_row)[0]))
        impacts = []
    elif len(featured) >= 2:
        recent_average_window = min(3, len(featured))
        recent_average_value = featured["spend"].tail(recent_average_window).mean()
        last_month_spend_value = featured["spend"].iloc[-1]
        recent_growth = featured["spend_growth_rate"].tail(recent_average_window).mean()
        prediction = int(max(0, (recent_average_value * 0.7) + (last_month_spend_value * 0.3)) * (1 + max(-0.1, min(0.1, recent_growth))))
        impacts = []
    else:
        prediction = int(featured["spend"].iloc[-1])
        impacts = [{
            "feature": "spend_lag_1",
            "description": _FEATURE_LABELS["spend_lag_1"],
            "impact_won": prediction,
            "direction": "increase",
        }]

    if len(featured) < _MIN_MONTHS_FOR_EXPLANATION:
        # 월별 기록이 3개월 미만이면 "최근 3개월 평균"/"지난달" 피처가 빈 값(0으로 채워짐)이라 SHAP 설명이
        # 가짜(예: "최근 3개월 평균 0만원")가 된다. 근거 없는 설명은 보여주지 않는다.
        impacts = []
        personal_baseline = None
    comparison, _ = _category_comparison(featured)
    today = _today_kst()
    month_estimated = bool(
        len(history) and history["month"].iloc[-1].year == today.year and history["month"].iloc[-1].month == today.month
        and today.day < calendar.monthrange(today.year, today.month)[1]
    )
    recent_average = int(featured["spend"].tail(3).mean())
    last_month_spend = int(featured["spend"].iloc[-1])
    if abs(prediction - recent_average) > recent_average * 0.25:
        # 예측값만 블렌드로 보정한다. SHAP 설명(impacts)은 모델이 본 소비 패턴의 근거이므로
        # 비우지 않고 그대로 보여준다(비우면 화면에서 설명 영역이 통째로 사라짐).
        prediction = int((recent_average * 0.7) + (last_month_spend * 0.3))

    return {
        "user_id": user_id,
        "predicted_next_spend": prediction,
        "recent_average_spend": recent_average,
        "baseline_last_month_spend": last_month_spend,
        "feature_importance": impacts,
        "personal_baseline_spend": personal_baseline,
        "category_comparison": comparison,
        "current_month_estimated": month_estimated,
    }
