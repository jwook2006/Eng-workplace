import streamlit as st
import pandas as pd
from utils.graph_utils import analyze_physics_data, analyze_multi_datasets
from utils.doc_utils import fig_to_base64
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="실험 그래프 분석기", page_icon="📊", layout="wide")
st.title("📊 실험 그래프 분석기")
st.caption("일반물리학 실험 통합 피팅 & 다중 조건 비교 오버레이 분석기")
st.divider()


def load_uploaded_table(uploaded_file, transpose: bool = False) -> pd.DataFrame:
    """CSV 또는 Excel 파일을 읽고, 필요 시 행/열을 전치합니다."""
    is_csv = uploaded_file.name.lower().endswith(".csv")
    if not transpose:
        return pd.read_csv(uploaded_file) if is_csv else pd.read_excel(uploaded_file)
    df_t = pd.read_csv(uploaded_file, index_col=0).T if is_csv else pd.read_excel(uploaded_file, index_col=0).T
    try:
        pd.to_numeric(df_t.columns)
        uploaded_file.seek(0)
        df_t = pd.read_csv(uploaded_file, header=None).T if is_csv else pd.read_excel(uploaded_file, header=None).T
        df_t.columns = [f"행_{i + 1}" for i in range(len(df_t.columns))]
    except (ValueError, TypeError):
        df_t.columns = [str(c) for c in df_t.columns]
    return df_t.reset_index(drop=True)


def show_linearized_plot(x_data, y_data, model_type):
    """선택된 비선형 모델에 알맞은 변수 변환을 적용하고 직선 회귀 그래프를 표시합니다."""
    x = np.asarray(x_data, dtype=float)
    y = np.asarray(y_data, dtype=float)
    if model_type == "exponential":
        valid = (y > 0) & np.isfinite(x) & np.isfinite(y)
        tx, ty, x_label, y_label = x[valid], np.log(y[valid]), "X", "ln(Y)"
        formula = "ln(Y) = ln(a) + bX"
    elif model_type == "power":
        valid = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
        tx, ty, x_label, y_label = np.log(x[valid]), np.log(y[valid]), "ln(X)", "ln(Y)"
        formula = "ln(Y) = ln(a) + b·ln(X)"
    elif model_type == "logarithmic":
        valid = (x > 0) & np.isfinite(x) & np.isfinite(y)
        tx, ty, x_label, y_label = np.log(x[valid]), y[valid], "ln(X)", "Y"
        formula = "Y = a·ln(X) + b"
    elif model_type == "quadratic":
        valid = np.isfinite(x) & np.isfinite(y)
        tx, ty, x_label, y_label = x[valid] ** 2, y[valid], "X²", "Y"
        formula = "Y = a·X² (이 변환은 상수항·1차항이 없는 제곱 비례 관계에 적합)"
    else:
        st.info("직선 모델은 이미 선형이므로 별도 선형화가 필요하지 않습니다.")
        return

    if np.count_nonzero(valid) < 2 or np.unique(tx).size < 2:
        st.warning("선형화 회귀에는 변환 정의역을 만족하는 서로 다른 데이터가 최소 2개 필요합니다.")
        return
    slope, intercept = np.polyfit(tx, ty, 1)
    fitted = slope * tx + intercept
    ss_res = np.sum((ty - fitted) ** 2)
    ss_tot = np.sum((ty - np.mean(ty)) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0
    order = np.argsort(tx)

    st.markdown("#### 선형화 결과")
    st.caption(f"변환식: {formula} · 정의역 밖의 데이터 {len(x) - len(tx)}개 제외")
    st.code(f"{y_label} = {slope:.6g} · {x_label} + {intercept:.6g}")
    st.metric("선형화 회귀 R²", f"{r_squared:.5f}")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(tx, ty, color="#1f77b4", s=55, label="변환된 측정 데이터")
    ax.plot(tx[order], fitted[order], "r--", linewidth=2, label="선형 회귀")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title("선형화 그래프")
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)


MODEL_CONFIG = {
    "linear": {
        "name": "1차 직선 (y = ax + b) — 옴의 법칙, 훅의 법칙, 등가속도 속도",
        "param_desc": "기울기 a (예: 저항 R, 용수철 상수 k)",
        "default_theory": 10.0,
        "default_expr": "10 * x",
        "x_label": "전류 I (A)",
        "y_label": "전압 V (V)",
        "title": "옴의 법칙 저항 측정 실험",
        "multi_title": "조건별 옴의 법칙 비교 실험 (R = 10Ω vs 20Ω)",
        "param_desc": "기울기 a (예: 저항 R, 용수철 상수 k)", "default_theory": 10.0,
        "default_expr": "10 * x", "x_label": "전류 I (A)", "y_label": "전압 V (V)",
        "title": "옴의 법칙 저항 측정 실험", "multi_title": "조건별 옴의 법칙 비교 실험 (R = 10Ω vs 20Ω)",
        "df": pd.DataFrame({"X": [0.1, 0.2, 0.3, 0.4, 0.5], "Y": [1.02, 1.98, 3.05, 3.96, 5.03]})
    },
    "quadratic": {
        "name": "2차 포물선 (y = ax² + bx + c) — 자유낙하 거리, 포물선, 운동에너지",
        "param_desc": "최고차항 계수 a (예: 자유낙하 시 0.5g = 4.9)",
        "default_theory": 4.90,
        "default_expr": "0.5 * 9.8 * x^2",
        "x_label": "시간 t (s)",
        "y_label": "낙하 거리 s (m)",
        "title": "자유낙하 중력가속도 측정 실험",
        "multi_title": "조건별 자유낙하 거리 비교 실험 (중력가속도·초기조건 비교)",
        "param_desc": "최고차항 계수 a (예: 자유낙하 시 0.5g = 4.9)", "default_theory": 4.90,
        "default_expr": "0.5 * 9.8 * x^2", "x_label": "시간 t (s)", "y_label": "낙하 거리 s (m)",
        "title": "자유낙하 중력가속도 측정 실험", "multi_title": "조건별 자유낙하 거리 비교 실험 (중력가속도·초기조건 비교)",
        "df": pd.DataFrame({"X": [0.1, 0.2, 0.3, 0.4, 0.5], "Y": [0.05, 0.20, 0.44, 0.79, 1.23]})
    },
    "exponential": {
        "name": "지수 함수 (y = a·e^(bx)) — RC 회로 방전, 방사성 붕괴, 냉각 법칙",
        "param_desc": "지수 계수 b (예: 방전 시 -1/RC)",
        "default_theory": -0.50,
        "default_expr": "5.0 * exp(-0.5 * x)",
        "x_label": "시간 t (s)",
        "y_label": "축전기 전압 V (V)",
        "title": "RC 회로 방전 특성 실험",
        "multi_title": "조건별 RC 회로 방전 비교 실험 (시정수 τ 비교)",
        "param_desc": "지수 계수 b (예: 방전 시 -1/RC)", "default_theory": -0.50,
        "default_expr": "5.0 * exp(-0.5 * x)", "x_label": "시간 t (s)", "y_label": "축전기 전압 V (V)",
        "title": "RC 회로 방전 특성 실험", "multi_title": "조건별 RC 회로 방전 비교 실험 (시정수 τ 비교)",
        "df": pd.DataFrame({"X": [0.0, 1.0, 2.0, 3.0, 4.0], "Y": [5.00, 3.02, 1.84, 1.11, 0.68]})
    },
    "power": {
        "name": "거듭제곱 (y = a·x^b) — 단진자 주기(T ∝ L^0.5), 보일의 법칙",
        "param_desc": "거듭제곱 지수 b (예: 단진자 길이 지수 0.5)",
        "default_theory": 0.50,
        "default_expr": "2 * pi * sqrt(x / 9.8)",
        "x_label": "진자 길이 L (m)",
        "y_label": "주기 T (s)",
        "title": "단진자 길이와 주기의 관계 실험",
        "multi_title": "조건별 단진자 주기 비교 실험 (진자 길이·환경 조건 비교)",
        "param_desc": "거듭제곱 지수 b (예: 단진자 길이 지수 0.5)", "default_theory": 0.50,
        "default_expr": "2 * pi * sqrt(x / 9.8)", "x_label": "진자 길이 L (m)", "y_label": "주기 T (s)",
        "title": "단진자 길이와 주기의 관계 실험", "multi_title": "조건별 단진자 주기 비교 실험 (진자 길이·환경 조건 비교)",
        "df": pd.DataFrame({"X": [0.2, 0.4, 0.6, 0.8, 1.0], "Y": [0.90, 1.27, 1.56, 1.79, 2.01]})
    },
    "logarithmic": {
        "name": "로그 함수 (y = a·ln(x) + b) — 전위 분포, 신호 감쇠",
        "param_desc": "로그 계수 a",
        "default_theory": 2.00,
        "default_expr": "2.0 * log(x)",
        "x_label": "거리 r (cm)",
        "y_label": "전위 V (V)",
        "title": "원통형 전극 전위 분포 실험",
        "param_desc": "로그 계수 a", "default_theory": 2.00, "default_expr": "2.0 * log(x)",
        "x_label": "거리 r (cm)", "y_label": "전위 V (V)", "title": "원통형 전극 전위 분포 실험",
        "multi_title": "조건별 전위 분포 비교 실험 (전극·매질 조건 비교)",
        "df": pd.DataFrame({"X": [1.0, 2.0, 4.0, 8.0, 16.0], "Y": [0.02, 1.38, 2.75, 4.18, 5.52]})
    }
}


def _on_single_model_change():
    new_key = st.session_state["single_model"]
    st.session_state["single_title"] = MODEL_CONFIG[new_key]["title"]


def _on_multi_model_change():
    new_key = st.session_state["multi_model"]
    st.session_state["multi_title"] = MODEL_CONFIG[new_key]["multi_title"]
    st.session_state["single_title"] = MODEL_CONFIG[st.session_state["single_model"]]["title"]


def _on_multi_model_change():
    st.session_state["multi_title"] = MODEL_CONFIG[st.session_state["multi_model"]]["multi_title"]


if "single_title" not in st.session_state:
    st.session_state["single_title"] = MODEL_CONFIG["linear"]["title"]

if "multi_title" not in st.session_state:
    st.session_state["multi_title"] = MODEL_CONFIG["linear"]["multi_title"]

tab_single, tab_multi = st.tabs(["📈 단일 실험 상세 분석", "📊 다중 데이터셋 비교 오버레이"])

with tab_single:
    col1, col2 = st.columns([1, 1.3], gap="large")
    with col1:
        st.subheader("1. 실험 모델 및 데이터 입력")

        selected_key = st.selectbox(
            "물리 실험 함수 모델 선택",
            options=list(MODEL_CONFIG.keys()),
            format_func=lambda k: MODEL_CONFIG[k]["name"],
            key="single_model",
            on_change=_on_single_model_change,
        )
        cfg = MODEL_CONFIG[selected_key]

        exp_title = st.text_input("실험 제목", key="single_title")

        selected_key = st.selectbox("물리 실험 함수 모델 선택", options=list(MODEL_CONFIG),
                                    format_func=lambda k: MODEL_CONFIG[k]["name"], key="single_model",
                                    on_change=_on_single_model_change)
        cfg = MODEL_CONFIG[selected_key]
        exp_title = st.text_input("실험 제목", key="single_title")
        sub_c1, sub_c2 = st.columns(2)
        with sub_c1:
            x_label = st.text_input("X축 이름 (단위)", value=cfg["x_label"], key="single_xlabel")
        with sub_c2:
            y_label = st.text_input("Y축 이름 (단위)", value=cfg["y_label"], key="single_ylabel")
        theory_val = st.number_input(f"이론 계수 비교 — {cfg['param_desc']} (미사용 시 0)",
                                     value=cfg["default_theory"], format="%.4f", key="single_theory")
        use_theory_curve = st.checkbox("이론 그래프 수식 직접 추가 (실선 오버레이)", value=True)
        theory_expr = ""
        if use_theory_curve:
            theory_expr = st.text_input("이론 수식 y = f(x) 입력", value=cfg["default_expr"],
                                        key=f"expr_{selected_key}",
                                        help="사용 가능 기호: +, -, *, /, ^, sin(x), cos(x), exp(x), log(x), sqrt(x), pi")
        show_linearization = st.checkbox("선형화 그래프도 함께 표시", value=(selected_key != "linear"),
                                         key=f"linearize_{selected_key}",
                                         help="지수·거듭제곱·로그 그래프를 적절히 변환해 직선 회귀 그래프를 표시합니다.")
        st.divider()
        input_mode = st.radio("데이터 입력 방식 선택", ["직접 표 입력", "CSV / Excel 파일 업로드"],
                              horizontal=True, key="single_input_mode")
        clean_df = pd.DataFrame(columns=["X", "Y"])
        if input_mode == "직접 표 입력":
            st.write("**측정 데이터 입력 (직접 수정하거나 아래 `+` 버튼으로 행 추가)**")
            edited_df = st.data_editor(cfg["df"], num_rows="dynamic", use_container_width=True,
                                       key=f"editor_{selected_key}")
            clean_df = edited_df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        else:
            uploaded_file = st.file_uploader("실험 측정 파일 업로드 (.csv, .xlsx)", type=["csv", "xlsx", "xls"], key="single_uploader")
            use_transpose = st.checkbox("행/열 뒤집기 (가로형 데이터 전치)", value=False, key="single_transpose")
            if uploaded_file is not None:
                try:
                    raw_df = load_uploaded_table(uploaded_file, transpose=use_transpose)
                    cols = list(raw_df.columns)
                    if len(cols) < 2:
                        st.error("⚠️ 파일에 최소 2개 이상의 열(Column)이 있어야 합니다.")
                    else:
                        c_x, c_y = st.columns(2)
                        x_col = c_x.selectbox("X축 데이터 열 선택", cols, index=0, key="single_xcol")
                        y_col = c_y.selectbox("Y축 데이터 열 선택", cols, index=1, key="single_ycol")
                        clean_df = pd.DataFrame({"X": pd.to_numeric(raw_df[x_col], errors="coerce"),
                                                 "Y": pd.to_numeric(raw_df[y_col], errors="coerce")})
                        clean_df = clean_df.replace([np.inf, -np.inf], np.nan).dropna()
                        with st.expander(f"데이터 미리보기 ({len(raw_df)}행 × {len(cols)}열 / 유효 {len(clean_df)}행)"):
                            st.dataframe(raw_df.head(10), use_container_width=True)
                except Exception as e:
                    st.error(f"파일을 읽는 중 오류가 발생했습니다: {e}")

    with col2:
        st.subheader("2. 피팅 결과 및 오차 분석")
        min_points = 3 if selected_key == "quadratic" else 2
        if input_mode == "CSV / Excel 파일 업로드" and len(clean_df) == 0:
            st.info("👈 왼쪽에서 `.csv` 또는 `.xlsx` 파일을 업로드하고 X, Y 열을 선택해 주세요.")
        elif len(clean_df) < min_points:
            st.warning(f"⚠️ 선택한 모델을 피팅하려면 최소 {min_points}개 이상의 유효한 숫자 데이터 쌍이 필요합니다.")
        else:
            try:
                res = analyze_physics_data(x_data=clean_df["X"], y_data=clean_df["Y"], model_type=selected_key,
                                           theory_param=theory_val if theory_val != 0 else None,
                                           theory_expr=theory_expr if use_theory_curve else None,
                                           x_label=x_label, y_label=y_label, title=exp_title)
                st.info(f"**실험 피팅 식:** `{res['eq_str']}`")
                m1, m2, m3 = st.columns(3)
                m1.metric("핵심 실험 계수", f"{res['main_param']:.4f}")
                m2.metric("결정계수 (R²)", f"{res['r_squared']:.4f}")
                m3.metric("계수 오차율", f"{res['param_error_rate']:.2f} %" if res["param_error_rate"] is not None else "미입력")
                if use_theory_curve and res["point_mae"] is not None:
                    em1, em2 = st.columns(2)
                    em1.metric("이론 곡선 대비 평균 절대 오차 (MAE)", f"{res['point_mae']:.4f}")
                    em2.metric("이론 곡선 대비 평균 상대 오차율",
                               f"{res['point_mape']:.2f} %" if res["point_mape"] is not None else "0 나눗셈 제외")
                st.pyplot(res["fig"])
                if show_linearization:
                    show_linearized_plot(clean_df["X"], clean_df["Y"], selected_key)
                st.session_state["latest_analysis"] = {
                    "title": exp_title, "eq_str": res["eq_str"], "main_param": res["main_param"],
                    "r_squared": res["r_squared"], "param_error_rate": res["param_error_rate"],
                    "point_mae": res["point_mae"], "point_mape": res["point_mape"],
                    "theory_expr": theory_expr.strip() if use_theory_curve else None,
                    "fig_b64": fig_to_base64(res["fig"]), "x_label": x_label, "y_label": y_label,
                    "raw_records": clean_df[["X", "Y"]].to_dict(orient="records"),
                }
            except ValueError as ve:
                st.warning(f"⚠️ 입력 조건 확인: {ve}")
            except SyntaxError:
                st.error("⚠️ 이론 수식 문법이 올바르지 않습니다. 곱셈 기호 `*`를 확인해 주세요. (예: `2x` 대신 `2*x`)")
            except Exception as e:
                st.error(f"계산 또는 수식 처리 중 오류가 발생했습니다: {e}")

with tab_multi:
    m_col1, m_col2 = st.columns([1, 1.3], gap="large")
    with m_col1:
        st.subheader("1. 비교 조건 및 데이터셋 설정")

        multi_model = st.selectbox(
            "공통 적용 피팅 모델 선택",
            options=list(MODEL_CONFIG.keys()),
            format_func=lambda k: MODEL_CONFIG[k]["name"],
            key="multi_model",
            on_change=_on_multi_model_change,
        )
        show_fit_lines = st.checkbox("각 데이터셋별 회귀 피팅 곡선 함께 그리기", value=True)

        multi_model = st.selectbox("공통 적용 피팅 모델 선택", options=list(MODEL_CONFIG),
                                   format_func=lambda k: MODEL_CONFIG[k]["name"], key="multi_model",
                                   on_change=_on_multi_model_change)
        show_fit_lines = st.checkbox("각 데이터셋별 회귀 피팅 곡선 함께 그리기", value=True)
        multi_title = st.text_input("비교 그래프 제목", key="multi_title")
        mc1, mc2 = st.columns(2)
        with mc1:
            m_xlabel = st.text_input("X축 이름", value="전류 I (A)", key="multi_xlabel")
        with mc2:
            m_ylabel = st.text_input("Y축 이름", value="전압 V (V)", key="multi_ylabel")
        num_series = st.slider("비교할 데이터셋 개수", min_value=2, max_value=5, value=2)
        default_samples = [
            pd.DataFrame({"X": [0.1, 0.2, 0.3, 0.4, 0.5], "Y": [1.01, 2.03, 2.98, 4.02, 5.01]}),
            pd.DataFrame({"X": [0.1, 0.2, 0.3, 0.4, 0.5], "Y": [2.02, 3.95, 6.04, 7.98, 10.05]}),
            pd.DataFrame({"X": [0.1, 0.2, 0.3, 0.4, 0.5], "Y": [3.01, 6.02, 8.95, 12.10, 14.98]}),
            pd.DataFrame({"X": [0.1, 0.2, 0.3, 0.4, 0.5], "Y": [4.00, 8.05, 11.90, 16.02, 20.01]}),
            pd.DataFrame({"X": [0.1, 0.2, 0.3, 0.4, 0.5], "Y": [5.02, 9.98, 15.05, 20.00, 24.95]}),
        ]
        default_names = ["조건 A (10 Ω)", "조건 B (20 Ω)", "조건 C (30 Ω)", "조건 D (40 Ω)", "조건 E (50 Ω)"]
        collected_datasets = []
        for i in range(num_series):
            with st.expander(f"데이터셋 #{i + 1} 입력", expanded=(i < 2)):
                ds_name = st.text_input("범례 이름", value=default_names[i], key=f"ds_name_{i}")
                ds_mode = st.radio("입력 방식", ["표 입력", "파일 업로드"], horizontal=True, key=f"ds_mode_{i}")
                ds_clean = pd.DataFrame(columns=["X", "Y"])
                if ds_mode == "표 입력":
                    ed = st.data_editor(default_samples[i], num_rows="dynamic", use_container_width=True, key=f"ds_ed_{i}")
                    ds_clean = ed.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
                else:
                    up = st.file_uploader(f"데이터셋 #{i + 1} 파일 (.csv, .xlsx)", type=["csv", "xlsx", "xls"], key=f"ds_up_{i}")
                    ds_tr = st.checkbox("행/열 뒤집기 (가로형 데이터 전치)", value=False, key=f"ds_tr_{i}")
                    if up is not None:
                        rdf = load_uploaded_table(up, transpose=ds_tr)
                        if len(rdf.columns) >= 2:
                            cx, cy = st.columns(2)
                            xc = cx.selectbox("X 열", rdf.columns, index=0, key=f"ds_xc_{i}")
                            yc = cy.selectbox("Y 열", rdf.columns, index=1, key=f"ds_yc_{i}")
                            ds_clean = pd.DataFrame({"X": pd.to_numeric(rdf[xc], errors="coerce"),
                                                     "Y": pd.to_numeric(rdf[yc], errors="coerce")})
                            ds_clean = ds_clean.replace([np.inf, -np.inf], np.nan).dropna()
                if len(ds_clean) > 0:
                    collected_datasets.append({"name": ds_name.strip() or f"데이터셋 {i + 1}",
                                               "x": ds_clean["X"], "y": ds_clean["Y"]})
    with m_col2:
        st.subheader("2. 다중 조건 오버레이 비교 결과")
        min_pts = 3 if (show_fit_lines and multi_model == "quadratic") else 2
        valid_datasets = [d for d in collected_datasets if len(d["x"]) >= min_pts]
        if len(valid_datasets) == 0:
            st.info(f"👈 왼쪽에서 최소 {min_pts}개 이상의 유효 데이터를 가진 데이터셋을 입력해 주세요.")
        else:
            try:
                m_res = analyze_multi_datasets(datasets=valid_datasets, model_type=multi_model,
                                               show_fit=show_fit_lines, x_label=m_xlabel,
                                               y_label=m_ylabel, title=multi_title)
                st.pyplot(m_res["fig"])
                st.write("**데이터셋별 피팅 결과 비교표**")
                st.dataframe(pd.DataFrame(m_res["summary_rows"]), use_container_width=True, hide_index=True)
            except Exception as e:
                st.error(f"다중 데이터셋 분석 중 오류가 발생했습니다: {e}")
                
                st.error(f"다중 데이터셋 분석 중 오류가 발생했습니��: {e}")
