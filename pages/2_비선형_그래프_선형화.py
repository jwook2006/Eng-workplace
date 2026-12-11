import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt


st.set_page_config(page_title="비선형 그래프 선형화", page_icon="📈", layout="wide")
st.title("📈 비선형 그래프 선형화")
st.caption("측정값을 적절한 변수 변환으로 직선 형태로 바꾸고, 선형 회귀 결과를 확인합니다.")
st.divider()

LINEARIZATION_MODELS = {
    "exponential": {
        "name": "지수 함수: y = a·e^(bx)",
        "x_label": "X",
        "y_label": "ln(Y)",
        "description": "X축은 그대로 두고 Y축에 자연로그를 적용합니다: ln(y) = ln(a) + bx",
        "transform": lambda x, y: (x, np.log(y)),
        "domain": lambda x, y: y > 0,
    },
    "power": {
        "name": "거듭제곱 함수: y = a·x^b",
        "x_label": "ln(X)",
        "y_label": "ln(Y)",
        "description": "X�� Y 모두 자연로그를 적용합니다: ln(y) = ln(a) + b·ln(x)",
        "transform": lambda x, y: (np.log(x), np.log(y)),
        "domain": lambda x, y: (x > 0) & (y > 0),
    },
    "logarithmic": {
        "name": "로그 함수: y = a·ln(x) + b",
        "x_label": "ln(X)",
        "y_label": "Y",
        "description": "X축에 자연로그를 적용합니다: y = a·ln(x) + b",
        "transform": lambda x, y: (np.log(x), y),
        "domain": lambda x, y: x > 0,
    },
    "quadratic": {
        "name": "2차 비례 관계: y = a·x²",
        "x_label": "X²",
        "y_label": "Y",
        "description": "X를 제곱해 직선화합니다: y = a·x². 이 변환은 상수항과 1차항이 없는 y=a·x² 형태에만 적합합니다.",
        "transform": lambda x, y: (x**2, y),
        "domain": lambda x, y: np.ones(len(x), dtype=bool),
    },
}

model_key = st.selectbox(
    "선형화할 그래프 유형을 선택하세요",
    options=list(LINEARIZATION_MODELS),
    format_func=lambda key: LINEARIZATION_MODELS[key]["name"],
)
model = LINEARIZATION_MODELS[model_key]
st.info(model["description"])

input_mode = st.radio("데이터 입력 방식", ["표 입력", "CSV / Excel 업로드"], horizontal=True)
if input_mode == "표 입력":
    default_data = pd.DataFrame({"X": [1.0, 2.0, 3.0, 4.0, 5.0], "Y": [2.7, 7.4, 20.1, 54.6, 148.4]})
    data = st.data_editor(default_data, num_rows="dynamic", use_container_width=True, key="linearize_editor")
else:
    uploaded = st.file_uploader("CSV 또는 Excel 파일", type=["csv", "xlsx", "xls"])
    data = None
    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
        except Exception as exc:
            st.error(f"파일을 읽지 못했습니다: {exc}")

if data is not None:
    if len(data.columns) < 2:
        st.error("파일에 X와 Y로 사용할 열이 최소 2개 있어야 합니다.")
    else:
        if input_mode == "CSV / Excel 업로드":
            c1, c2 = st.columns(2)
            x_col = c1.selectbox("X 데이터 열", data.columns, index=0)
            y_col = c2.selectbox("Y 데이터 열", data.columns, index=1)
            xy = pd.DataFrame({
                "X": pd.to_numeric(data[x_col], errors="coerce"),
                "Y": pd.to_numeric(data[y_col], errors="coerce"),
            })
        else:
            if not {"X", "Y"}.issubset(data.columns):
                st.error("표의 열 이름을 X와 Y로 유지해 주세요.")
                xy = pd.DataFrame(columns=["X", "Y"])
            else:
                xy = data[["X", "Y"]].apply(pd.to_numeric, errors="coerce")

        if len(xy.columns) == 2:
            xy = xy.replace([np.inf, -np.inf], np.nan).dropna()
            if len(xy) < 2:
                st.warning("선형 회귀를 위해 유효한 숫자 데이터 쌍이 최소 2개 필요합니다.")
            else:
                x = xy["X"].to_numpy(dtype=float)
                y = xy["Y"].to_numpy(dtype=float)
                valid = model["domain"](x, y)
                x, y = x[valid], y[valid]

                if len(x) < 2:
                    st.warning("선택한 변환의 정의역을 만족하는 데이터 쌍이 2개 미만입니다. 지수·로그 변환은 양수 입력이 필요합니다.")
                else:
                    try:
                        tx, ty = model["transform"](x, y)
                        if not np.all(np.isfinite(tx)) or not np.all(np.isfinite(ty)):
                            raise ValueError("변환 결과에 유한하지 않은 값이 있습니다. 입력값의 범위를 확인해 주세요.")
                        slope, intercept = np.polyfit(tx, ty, 1)
                        fitted = slope * tx + intercept
                        ss_res = np.sum((ty - fitted) ** 2)
                        ss_tot = np.sum((ty - np.mean(ty)) ** 2)
                        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0
                        order = np.argsort(tx)

                        st.subheader("선형화 결과")
                        st.caption(f"사용된 데이터: {len(x)}쌍 · 변환 정의역 밖의 데이터는 제외됩니다.")
                        st.code(f"{model['y_label']} = {slope:.6g} · {model['x_label']} + {intercept:.6g}")
                        metric1, metric2 = st.columns(2)
                        metric1.metric("선형 회귀 기울기", f"{slope:.6g}")
                        metric2.metric("결정계수 (R²)", f"{r_squared:.5f}")

                        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
                        axes[0].scatter(x, y, color="#1f77b4", s=48)
                        axes[0].set_title("원본 데이터")
                        axes[0].set_xlabel("X")
                        axes[0].set_ylabel("Y")
                        axes[0].grid(True, linestyle=":", alpha=0.7)

                        axes[1].scatter(tx, ty, color="#1f77b4", s=48, label="변환 데이터")
                        axes[1].plot(tx[order], fitted[order], "r--", linewidth=2, label="선형 회귀")
                        axes[1].set_title("선형화 데이터 및 회귀 직선")
                        axes[1].set_xlabel(model["x_label"])
                        axes[1].set_ylabel(model["y_label"])
                        axes[1].grid(True, linestyle=":", alpha=0.7)
                        axes[1].legend()
                        fig.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        st.error(f"선형화 또는 회귀 계산에 실패했습니다: {exc}")
