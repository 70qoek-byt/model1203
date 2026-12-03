"""설비 고장 분류 Streamlit 화면."""
from __future__ import annotations

import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from model import FEATURES, NUMERIC, DataValidationError, predict_frame, read_csv_bytes, train_and_evaluate, validate_frame

st.set_page_config(page_title="설비 고장 분류", page_icon="🏭", layout="wide")
st.title("🏭 설비 고장 분류 앱")
st.caption("참고용 분류 결과입니다. 모델 점수는 검증된 실제 고장 확률이 아니며, 실제 설비 조치에 자동으로 사용하지 마세요.")

DEFAULT_TRAIN = Path(__file__).parent / "data" / "설비_학습용.csv"

for key, default in {"model": None, "metrics": None, "model_key": None, "prediction": None, "prediction_key": None, "train_payload": None, "train_name": None, "ranges": None, "single_result": None, "prediction_warnings": [], "prediction_name": None}.items():
    st.session_state.setdefault(key, default)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def render_counts(frame: pd.DataFrame) -> None:
    counts = frame["고장여부"].value_counts().reindex([0, 1], fill_value=0)
    c1, c2 = st.columns(2)
    c1.metric("정상", f"{counts[0]:,}건")
    c2.metric("고장", f"{counts[1]:,}건")


st.header("1. 학습 자료 확인")
train_upload = st.file_uploader("학습 CSV 선택 (비워 두면 기본 자료 사용)", type="csv", key="train_upload")
if train_upload is not None:
    train_bytes, train_name = train_upload.getvalue(), train_upload.name
else:
    train_bytes, train_name = DEFAULT_TRAIN.read_bytes(), DEFAULT_TRAIN.name
train_key = digest(train_bytes)
if st.session_state.train_payload != train_key:
        st.session_state.update(model=None, metrics=None, model_key=None, prediction=None, prediction_key=None, train_payload=train_key, train_name=train_name, ranges=None, single_result=None)
try:
    train_raw = read_csv_bytes(train_bytes, train_name)
    train_valid, train_warnings = validate_frame(train_raw, training=True)
    st.caption(f"사용 파일: {train_name} · 전체 {len(train_raw):,}행 · 학습에 쓸 수 있는 행 {len(train_valid):,}행")
    render_counts(train_valid)
    with st.expander("학습 자료 미리보기", expanded=False):
        st.dataframe(train_raw.head(30), use_container_width=True, hide_index=True)
    if train_warnings:
        with st.expander(f"제외된 행 {len(train_warnings)}건의 입력 문제"):
            st.warning("\n".join(train_warnings[:100]))
    if st.button("모델 학습하기", type="primary", use_container_width=True):
        result = train_and_evaluate(train_raw)
        st.session_state.model = result["model"]
        st.session_state.metrics = result["metrics"]
        st.session_state.model_key = train_key
        st.session_state.ranges = result["ranges"]
        st.session_state.prediction = None
        st.session_state.prediction_key = None
        st.success(f"학습 완료: 유효한 {result['rows']:,}건으로 학습하고 별도 {result['metrics']['test_rows']:,}건으로 평가했습니다.")
except (DataValidationError, pd.errors.ParserError) as exc:
    st.error(str(exc))


if st.session_state.model is not None and st.session_state.model_key == train_key:
    metrics = st.session_state.metrics
    st.header("2. 별도 평가 결과")
    cols = st.columns(4)
    for col, label, key in zip(cols, ["정확도", "고장 재현율", "정밀도", "F1"], ["accuracy", "recall", "precision", "f1"]):
        col.metric(label, f"{metrics[key]:.1%}")
    st.info(f"평가 자료 {metrics['test_rows']:,}건 중 실제 고장은 {metrics['test_failures']:,}건입니다. 고장을 놓친 건수: **{metrics['missed_failures']}건**, 정상인데 경보한 건수: **{metrics['false_alarms']}건**.")
    st.write(f"전부 정상이라고 예측하는 기준: 정확도 {metrics['baseline_accuracy']:.1%}, 고장 재현율 0.0%, 정밀도 0.0%, F1 0.0%.")
    cm = metrics["confusion"]
    cm_df = pd.DataFrame(cm, index=["실제 정상", "실제 고장"], columns=["정상 예측", "고장 예측"])
    left, right = st.columns(2)
    left.subheader("혼동표 (건수)")
    left.dataframe(cm_df, use_container_width=True)
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.imshow(cm, cmap="Blues")
    ax.set(xticks=[0, 1], xticklabels=["정상 예측", "고장 예측"], yticks=[0, 1], yticklabels=["실제 정상", "실제 고장"], title="평가 자료 혼동표")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.tight_layout()
    right.pyplot(fig)
    plt.close(fig)
    st.caption("점수는 모델의 분류 점수(predict_proba)이며 실제 발생 확률로 보정·검증된 값이 아닙니다.")

    st.header("3. 조건을 입력해 예측")
    with st.form("single_form"):
        product = st.selectbox("제품유형", ["L", "M", "H"])
        c1, c2, c3 = st.columns(3)
        ambient = c1.number_input("대기온도_K", value=300.0, format="%.1f")
        process = c2.number_input("공정온도_K", value=310.0, format="%.1f")
        rpm = c3.number_input("회전속도_rpm", value=1500.0, format="%.1f")
        c4, c5 = st.columns(2)
        torque = c4.number_input("토크_Nm", value=40.0, format="%.1f")
        tool_time = c5.number_input("공구사용시간_min", value=100.0, format="%.1f")
        submitted = st.form_submit_button("이 조건 예측")
    if submitted:
        row = pd.DataFrame([[product, ambient, process, rpm, torque, tool_time]], columns=FEATURES)
        result, _ = predict_frame(st.session_state.model, row, st.session_state.ranges)
        st.session_state.single_result = result
    if st.session_state.get("single_result") is not None:
        one = st.session_state.single_result
        st.dataframe(one, use_container_width=True, hide_index=True)
        score = float(one.iloc[0]["고장 클래스 모델 점수"])
        st.metric("고장 클래스 모델 점수", f"{score:.1%}", help="검증된 실제 고장 확률이 아닙니다.")
        st.bar_chart(pd.DataFrame({"모델 점수": [score, 1-score]}, index=["고장 클래스", "정상 클래스"]))
        outside = one.iloc[0]["학습 범위 확인"]
        if outside != "범위 안":
            st.warning(f"학습 자료의 수치 범위를 벗어난 입력: {outside}")

    st.header("4. 새 CSV 일괄 예측")
    st.caption("필수 입력 열 6개가 있어야 합니다. 사례ID는 선택 항목이며 정답 열은 필요하지 않습니다.")
    predict_upload = st.file_uploader("예측할 CSV 선택", type="csv", key="predict_upload")
    if predict_upload is not None:
        predict_bytes = predict_upload.getvalue()
        predict_key = digest(predict_bytes)
        if st.session_state.prediction_key != predict_key:
            st.session_state.prediction = None
            st.session_state.prediction_key = None
        if st.button("새 파일 예측하기", key="batch_predict", use_container_width=True):
            try:
                new_frame = read_csv_bytes(predict_bytes, predict_upload.name)
                predictions, warnings = predict_frame(st.session_state.model, new_frame, st.session_state.ranges)
                st.session_state.prediction = predictions
                st.session_state.prediction_key = predict_key
                st.session_state.prediction_warnings = warnings
                st.session_state.prediction_name = predict_upload.name
            except DataValidationError as exc:
                st.error(str(exc))
        if st.session_state.prediction is not None and st.session_state.prediction_key == predict_key:
            output = st.session_state.prediction
            if st.session_state.prediction_warnings:
                with st.expander(f"제외된 행 입력 문제 {len(st.session_state.prediction_warnings)}건"):
                    st.warning("\n".join(st.session_state.prediction_warnings[:100]))
            st.dataframe(output, use_container_width=True, hide_index=True)
            st.bar_chart(output["예측_분류"].value_counts())
            score_plot = output.set_index("사례ID")["고장 클래스 모델 점수"] if "사례ID" in output else output["고장 클래스 모델 점수"]
            st.line_chart(score_plot)
            csv = output.to_csv(index=False).encode("utf-8-sig")
            st.download_button("예측 결과 CSV 다운로드", csv, file_name="설비_고장_예측결과.csv", mime="text/csv")
else:
    st.info("예측하려면 먼저 **모델 학습하기**를 눌러 주세요.")
