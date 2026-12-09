"""가계부에 실제로 있는 항목만으로 학습하는 모델 (ledger_only).

배경: 기존 배포 모델(tier1_with_category)은 카드 청구액/한도/잔액/교육비/금융스트레스처럼
가계부에 없는 항목(서비스에선 늘 0으로 채워짐)까지 입력으로 써서, SHAP 설명에 "카드 청구액"
같은 사용자가 입력한 적 없는 항목이 뜨는 문제가 있었다.

이 스크립트는 train.py의 피처 계산/평가 코드를 그대로 재사용하되, 입력을 가계부 기반
피처로만 제한해 학습한다. 기존 spend_predictor.pkl은 건드리지 않고 별도 파일로 저장한다
(성능 비교 후 교체 여부를 결정). 하이퍼파라미터는 train_metrics.json에 저장된 기존 튜닝
결과를 재사용한다(재튜닝 없음 -> 피처 구성만 바뀐 순수 비교).
"""
import json

import joblib
import pandas as pd

from app.train import (
    CATEGORICAL_COLUMNS, CATEGORY_SPEND_COLS, DATA_PATH, LAG_FEATURE_COLS, METRICS_PATH,
    MODEL_PATH, TARGET_TRANSFORM, build_features, compute_metrics, fit_tier, report,
)
from sklearn.model_selection import train_test_split

LEDGER_ONLY_COLUMNS = [
    "spend", "spend_lag_1", "spend_2m_avg", "spend_3m_avg", "spend_cv_3m", "spend_growth_rate",
] + CATEGORY_SPEND_COLS + [f"{c}_ratio" for c in CATEGORY_SPEND_COLS] \
  + [f"{c}_growth_rate" for c in CATEGORY_SPEND_COLS]

LEDGER_MODEL_PATH = MODEL_PATH.with_name("spend_predictor_ledger.pkl")
LEDGER_METRICS_PATH = METRICS_PATH.with_name("train_metrics_ledger.json")


def main() -> None:
    previous = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    clf_params = previous["classifier_best_params"]
    reg_params = previous["regressor_best_params"]

    raw = pd.read_csv(DATA_PATH)
    raw["month"] = pd.to_datetime(raw["month"])
    featured = build_features(raw)
    for col in CATEGORICAL_COLUMNS:
        featured[col] = featured[col].astype("category")

    # train.py와 동일한 행 필터/유저 분할(random_state=42) -> 같은 테스트셋에서 공정 비교
    featured = featured.dropna(subset=["target"] + LAG_FEATURE_COLS)
    users = featured["user_id"].unique()
    train_users, test_users = train_test_split(users, test_size=0.2, random_state=42)
    train_df = featured[featured["user_id"].isin(train_users)]
    test_df = featured[featured["user_id"].isin(test_users)]
    print(f"학습 행 {len(train_df):,} / 테스트 행 {len(test_df):,} / 피처 {len(LEDGER_ONLY_COLUMNS)}개")

    classifier, regressor, metrics = fit_tier(
        "ledger_only", LEDGER_ONLY_COLUMNS, train_df, test_df, clf_params, reg_params,
    )

    before = previous["tiers"]["tier1_with_category"]["two_stage_model"]
    after = metrics["two_stage_model"]
    print("")
    print(f"기존 배포(tier1_with_category) MAE: {before['mae']:,.0f}")
    print(f"가계부 전용(ledger_only)       MAE: {after['mae']:,.0f}  ({(after['mae'] / before['mae'] - 1) * 100:+.2f}%)")
    report("Baseline-직전월값(참고)", previous["baseline"]["baseline_last_month"])

    joblib.dump({
        "mode": "two_stage",
        "classifier": classifier,
        "regressor": regressor,
        "feature_columns": LEDGER_ONLY_COLUMNS,
        "target_transform": TARGET_TRANSFORM,
    }, LEDGER_MODEL_PATH)
    LEDGER_METRICS_PATH.write_text(json.dumps({
        "ledger_only": metrics,
        "compared_to_tier1_with_category": before,
        "note": "기존 하이퍼파라미터 재사용, 동일 유저 분할/테스트셋",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {LEDGER_MODEL_PATH}")


if __name__ == "__main__":
    main()
