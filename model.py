"""설비 고장 분류의 데이터, 학습, 평가 및 예측 로직."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

CATEGORICAL = ["제품유형"]
NUMERIC = ["대기온도_K", "공정온도_K", "회전속도_rpm", "토크_Nm", "공구사용시간_min"]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "고장여부"
ID_COLUMN = "사례ID"
REQUIRED_TRAIN = FEATURES + [TARGET]
REQUIRED_PREDICT = FEATURES


class DataValidationError(ValueError):
    """사용자에게 보여줄 수 있는 CSV 검증 오류."""


def read_csv_bytes(data: bytes, filename: str = "업로드.csv") -> pd.DataFrame:
    """UTF-8 BOM/CP949 CSV를 읽고 파싱 오류를 이해하기 쉽게 전달한다."""
    errors: list[str] = []
    for encoding in ("utf-8-sig", "cp949"):
        try:
            return pd.read_csv(BytesIO(data), encoding=encoding)
        except (UnicodeDecodeError, pd.errors.ParserError) as exc:
            errors.append(str(exc))
    raise DataValidationError(f"{filename} 파일을 CSV로 읽지 못했습니다. 인코딩과 쉼표 구분을 확인해 주세요.")


def validate_frame(frame: pd.DataFrame, training: bool) -> tuple[pd.DataFrame, list[str]]:
    """입력을 검증하고 사용 가능한 행만 돌려준다. 문제 행 번호는 CSV 기준(헤더 다음=2)."""
    required = REQUIRED_TRAIN if training else REQUIRED_PREDICT
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise DataValidationError("필수 열이 없습니다: " + ", ".join(missing))
    clean = frame.copy()
    problems: list[str] = []
    invalid_rows: set[Any] = set()
    for col in FEATURES:
        blank = clean[col].isna() | clean[col].astype("string").str.strip().eq("")
        for idx in clean.index[blank]:
            problems.append(f"행 {idx + 2}: {col} 값이 비어 있습니다.")
            invalid_rows.add(idx)
    for col in NUMERIC:
        converted = pd.to_numeric(clean[col], errors="coerce")
        bad = converted.isna() & ~clean[col].isna()
        for idx in clean.index[bad]:
            problems.append(f"행 {idx + 2}: {col} 값이 숫자가 아닙니다 ({clean.at[idx, col]}).")
            invalid_rows.add(idx)
        for idx in clean.index[converted.isna() & clean[col].isna()]:
            if idx not in invalid_rows:
                problems.append(f"행 {idx + 2}: {col} 값이 비어 있습니다.")
            invalid_rows.add(idx)
        clean[col] = converted
    valid_product = clean["제품유형"].astype("string").str.strip().isin(["L", "M", "H"])
    for idx in clean.index[~valid_product]:
        problems.append(f"행 {idx + 2}: 제품유형은 L/M/H 중 하나여야 합니다 ({clean.at[idx, '제품유형']}).")
        invalid_rows.add(idx)
    clean["제품유형"] = clean["제품유형"].astype("string").str.strip()
    if training:
        labels = pd.to_numeric(clean[TARGET], errors="coerce")
        bad_label = labels.isna() | ~labels.isin([0, 1])
        for idx in clean.index[bad_label]:
            problems.append(f"행 {idx + 2}: {TARGET}은 0 또는 1이어야 합니다.")
            invalid_rows.add(idx)
        clean[TARGET] = labels
    if invalid_rows:
        clean = clean.drop(index=list(invalid_rows))
    if clean.empty:
        raise DataValidationError("유효한 행이 없습니다. 오류를 수정한 뒤 다시 시도해 주세요.")
    if training and clean[TARGET].nunique() < 2:
        raise DataValidationError("학습에는 정상(0)과 고장(1) 사례가 모두 필요합니다.")
    return clean, problems


def make_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        [("제품유형_원핫", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL), ("수치", "passthrough", NUMERIC)],
        remainder="drop",
    )
    classifier = DecisionTreeClassifier(
        max_depth=4, min_samples_leaf=20, class_weight="balanced", random_state=42
    )
    return Pipeline([("전처리", preprocessor), ("분류기", classifier)])


def train_and_evaluate(frame: pd.DataFrame) -> dict[str, Any]:
    clean, warnings = validate_frame(frame, training=True)
    x = clean[FEATURES]
    y = clean[TARGET].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=42
    )
    model = make_pipeline()
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    scores = model.predict_proba(x_test)[:, list(model.named_steps["분류기"].classes_).index(1)]
    cm = confusion_matrix(y_test, predicted, labels=[0, 1])
    metrics = {
        "accuracy": accuracy_score(y_test, predicted),
        "recall": recall_score(y_test, predicted, zero_division=0),
        "precision": precision_score(y_test, predicted, zero_division=0),
        "f1": f1_score(y_test, predicted, zero_division=0),
        "confusion": cm,
        "missed_failures": int(cm[1, 0]),
        "false_alarms": int(cm[0, 1]),
        "baseline_accuracy": accuracy_score(y_test, [0] * len(y_test)),
        "baseline_recall": 0.0,
        "baseline_precision": 0.0,
        "baseline_f1": 0.0,
        "test_rows": len(y_test),
        "test_failures": int((y_test == 1).sum()),
        "evaluation": pd.DataFrame({"실제 고장여부": y_test.to_numpy(), "예측 고장여부": predicted, "고장 클래스 모델 점수": scores}),
    }
    return {"model": model, "metrics": metrics, "warnings": warnings, "rows": len(clean), "class_counts": clean[TARGET].value_counts().to_dict(), "ranges": range_summary(clean)}


def range_summary(frame: pd.DataFrame) -> dict[str, tuple[float, float]]:
    return {col: (float(frame[col].min()), float(frame[col].max())) for col in NUMERIC}


def predict_frame(model: Pipeline, frame: pd.DataFrame, ranges: dict[str, tuple[float, float]]) -> tuple[pd.DataFrame, list[str]]:
    clean, warnings = validate_frame(frame, training=False)
    scores = model.predict_proba(clean[FEATURES])[:, list(model.named_steps["분류기"].classes_).index(1)]
    out = clean.copy()
    out["고장 클래스 모델 점수"] = scores
    out["예측_고장여부"] = (scores >= 0.5).astype(int)
    out["예측_분류"] = out["예측_고장여부"].map({0: "정상으로 예측", 1: "고장으로 예측"})
    out["학습 범위 확인"] = out.apply(
        lambda row: ", ".join(col for col in NUMERIC if row[col] < ranges[col][0] or row[col] > ranges[col][1]) or "범위 안", axis=1
    )
    if "사례ID" in clean.columns:
        cols = [ID_COLUMN] + FEATURES + ["고장 클래스 모델 점수", "예측_고장여부", "예측_분류", "학습 범위 확인"]
        out = out[cols]
    return out, warnings

