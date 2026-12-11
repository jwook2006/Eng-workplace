import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from utils.sim_utils import (
    analyze_fft_signal,
    simulate_pid_closed_loop,
    analyze_transfer_function,
    simulate_state_space_ode,
)
from utils.doc_utils import fig_to_base64

st.set_page_config(page_title="신호 처리 및 제어·동역학 시뮬레이션", page_icon="🌊", layout="wide")

st.title("🌊 신호 처리 & 제어·동역학 블록 시뮬레이터")
st.caption("학부·대학원 연구용 FFT 스펙트럼 · PID 폐루프 블록 제어 · Bode 안정도 · 다변수 상태공간 ODE 워크벤치")
st.divider()


def load_uploaded_table(uploaded_file, transpose: bool = False) -> pd.DataFrame:
    is_csv = uploaded_file.name.lower().endswith(".csv")
    if not transpose:
        return pd.read_csv(uploaded_file) if is_csv else pd.read_excel(uploaded_file)

    df_t = (
        pd.read_csv(uploaded_file, index_col=0).T
        if is_csv
        else pd.read_excel(uploaded_file, index_col=0).T
    )
    try:
        pd.to_numeric(df_t.columns)
        uploaded_file.seek(0)
        df_t = (
            pd.read_csv(uploaded_file, header=None).T
            if is_csv
            else pd.read_excel(uploaded_file, header=None).T
        )
        df_t.columns = [f"행_{i + 1}" for i in range(len(df_t.columns))]
    except (ValueError, TypeError):
        df_t.columns = [str(c) for c in df_t.columns]

    return df_t.reset_index(drop=True)


def render_pid_block_diagram(plant_label: str, kp: float, ki: float, kd: float, open_loop: bool):
    """
    마크다운 코드블록 오작동 없이 깔끔하게 렌더링되는 경량 SVG 피드백 블록 다이어그램
    """
    fb_stroke = "#adb5bd" if open_loop else "#1f77b4"
    fb_dash = 'stroke-dasharray="5,5"' if open_loop else ""
    ctrl_text = "Open-Loop (직결)" if open_loop else f"PID (Kp={kp}, Ki={ki}, Kd={kd})"

    svg_html = f"""<!DOCTYPE html>
<html>
<head><meta charset="utf-8"></head>
<body style="margin:0; padding:0; font-family:'Malgun Gothic','Apple SD Gothic Neo',sans-serif;">
<div style="background:#f8f9fa; border:1px solid #dee2e6; border-radius:8px; padding:8px; text-align:center;">
  <svg width="100%" height="122" viewBox="0 0 760 122" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#333"/>
      </marker>
      <marker id="arrow-fb" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="{fb_stroke}"/>
      </marker>
    </defs>
    <text x="22" y="38" font-size="13" font-weight="bold" fill="#2ca02c">r(t)</text>
    <line x1="15" y1="45" x2="92" y2="45" stroke="#333" stroke-width="2" marker-end="url(#arrow)"/>

    <circle cx="110" cy="45" r="14" fill="#fff" stroke="#333" stroke-width="2"/>
    <text x="106" y="49" font-size="14" font-weight="bold" fill="#333">Σ</text>
    <text x="86" y="36" font-size="11" fill="#333">+</text>
    <text x="98" y="72" font-size="12" font-weight="bold" fill="#d62728">-</text>

    <line x1="124" y1="45" x2="188" y2="45" stroke="#333" stroke-width="2" marker-end="url(#arrow)"/>
    <text x="145" y="37" font-size="12" fill="#555">e(t)</text>

    <rect x="192" y="22" width="185" height="46" rx="6" fill="#e7f1ff" stroke="#1f77b4" stroke-width="2"/>
    <text x="284" y="49" font-size="12.5" font-weight="bold" text-anchor="middle" fill="#0b4f8a">{ctrl_text}</text>

    <line x1="377" y1="45" x2="438" y2="45" stroke="#333" stroke-width="2" marker-end="url(#arrow)"/>
    <text x="398" y="37" font-size="12" fill="#d62728">u(t)</text>

    <rect x="442" y="22" width="215" height="46" rx="6" fill="#fff3cd" stroke="#e0a800" stroke-width="2"/>
    <text x="549" y="49" font-size="12.5" font-weight="bold" text-anchor="middle" fill="#664d03">{plant_label}</text>

    <line x1="657" y1="45" x2="738" y2="45" stroke="#333" stroke-width="2" marker-end="url(#arrow)"/>
    <text x="705" y="38" font-size="13" font-weight="bold" fill="#1f77b4">y(t)</text>

    <polyline points="688,45 688,104 110,104 110,62" fill="none" stroke="{fb_stroke}" stroke-width="2" {fb_dash} marker-end="url(#arrow-fb)"/>
    <text x="400" y="98" font-size="11.5" text-anchor="middle" fill="{fb_stroke}">단위 피드백 루프 (Unity Feedback H(s) = 1)</text>
  </svg>
</div>
</body>
</html>"""
    components.html(svg_html, height=142)


tab_fft, tab_pid, tab_bode, tab_ss = st.tabs([
    "📡 1. 신호 처리 (FFT)",
    "🎛️ 2. PID 폐루프 블록 제어",
    "📈 3. 전달함수 Bode · 안정도",
    "🧬 4. 다변수 상태공간 ODE",
])

# =========================================================
# 섹션 1: FFT 주파수 스펙트럼 분석기
# =========================================================
with tab_fft:
    f_col1, f_col2 = st.columns([1, 1.35], gap="large")

    with f_col1:
        st.subheader("1. 신호 데이터 소스 설정")
        fft_mode = st.radio(
            "신호 입력 방식",
            ["합성 테스트 신호 생성", "CSV / Excel 측정 파일 업로드"],
            horizontal=True,
        )

        t_arr, y_arr = None, None
        fft_title = "신호 파형 및 주파수 스펙트럼"

        if fft_mode == "합성 테스트 신호 생성":
            fft_title = st.text_input("분석 제목", value="복합 진동 신호 주파수 분석")
            fs_gen = st.number_input("샘플링 주파수 Fs (Hz)", min_value=50.0, max_value=10000.0, value=500.0, step=50.0)
            dur = st.slider("측정 시간 (초)", min_value=0.5, max_value=5.0, value=2.0, step=0.5)

            sc1, sc2 = st.columns(2)
            f1 = sc1.number_input("성분 1 주파수 (Hz)", min_value=1.0, max_value=200.0, value=15.0)
            a1 = sc2.number_input("성분 1 진폭", min_value=0.1, max_value=50.0, value=3.0)

            sc3, sc4 = st.columns(2)
            f2 = sc3.number_input("성분 2 주파수 (Hz)", min_value=0.0, max_value=200.0, value=60.0)
            a2 = sc4.number_input("성분 2 진폭", min_value=0.0, max_value=50.0, value=1.2)

            noise_lvl = st.slider("백색 잡음(Noise) 세기", min_value=0.0, max_value=2.0, value=0.3, step=0.1)

            rng = np.random.default_rng(42)
            t_arr = np.arange(0, dur, 1.0 / fs_gen)
            y_arr = (
                a1 * np.sin(2 * np.pi * f1 * t_arr)
                + a2 * np.sin(2 * np.pi * f2 * t_arr)
                + noise_lvl * rng.standard_normal(len(t_arr))
            )
        else:
            up_fft = st.file_uploader("시계열 신호 파일 (.csv, .xlsx)", type=["csv", "xlsx", "xls"])
            fft_transpose = st.checkbox("행/열 뒤집기 (가로형 오실로스코프 데이터 전치)", value=False, key="fft_transpose")
            if up_fft is not None:
                try:
                    rdf = load_uploaded_table(up_fft, transpose=fft_transpose)
                    if len(rdf.columns) < 2:
                        st.error("⚠️ 시간(t) 열과 신호(y) 열이 모두 포함되어야 합니다.")
                    else:
                        cx, cy = st.columns(2)
                        t_col = cx.selectbox("시간(t) 열 선택", rdf.columns, index=0)
                        y_col = cy.selectbox("신호(y) 열 선택", rdf.columns, index=1)
                        clean = pd.DataFrame({
                            "t": pd.to_numeric(rdf[t_col], errors="coerce"),
                            "y": pd.to_numeric(rdf[y_col], errors="coerce"),
                        }).dropna()
                        t_arr = clean["t"].values
                        y_arr = clean["y"].values
                        fft_title = f"{up_fft.name} 스펙트럼 분석"
                except Exception as e:
                    st.error(f"파일을 읽는 중 오류가 발생했습니다: {e}")

    with f_col2:
        st.subheader("2. 시간 파형 & FFT 스펙트럼 결과")
        if t_arr is None or len(t_arr) < 8:
            st.info("👈 왼쪽에서 테스트 신호를 설정하거나 시간-신호 CSV/Excel 파일을 업로드하세요.")
        else:
            try:
                fft_res = analyze_fft_signal(t_arr, y_arr, title=fft_title)

                m1, m2, m3 = st.columns(3)
                m1.metric("샘플링 주파수 (Fs)", f"{fft_res['fs']:.1f} Hz")
                m2.metric("나이퀴스트 한계", f"{fft_res['nyquist']:.1f} Hz")
                top_freq = f"{fft_res['peaks'][0]['주파수 (Hz)']} Hz" if fft_res["peaks"] else "-"
                m3.metric("제1 지배 주파수", top_freq)

                st.pyplot(fft_res["fig"])

                if fft_res["peaks"]:
                    st.write("**검출된 주요 주파수 성분 (상위 피크)**")
                    st.dataframe(pd.DataFrame(fft_res["peaks"]), use_container_width=True, hide_index=True)

                if st.button("📥 현재 FFT 분석 결과를 보고서 빌더로 전송", key="send_fft_btn", use_container_width=True):
                    st.session_state["latest_fft"] = {
                        "title": fft_title,
                        "fs": round(fft_res["fs"], 2),
                        "nyquist": round(fft_res["nyquist"], 2),
                        "top_freq": top_freq,
                        "peaks": fft_res["peaks"],
                        "fig_b64": fig_to_base64(fft_res["fig"]),
                    }
                    st.success("✅ FFT 분석 결과가 보고서 빌더로 전송되었습니다!")
            except Exception as e:
                st.error(f"FFT 분석 중 오류가 발생했습니다: {e}")

# =========================================================
# 섹션 2: PID 폐루프 제어 & 블록 다이어그램 시뮬레이터
# =========================================================
with tab_pid:
    p_col1, p_col2 = st.columns([1, 1.35], gap="large")

    with p_col1:
        st.subheader("1. 블록 파라미터 설정")
        plant_choice = st.selectbox(
            "플랜트 (Plant) 동적 모델 선택",
            [
                "2차 진동계 / RLC (2nd-Order)",
                "1차 지연 시스템 (1st-Order Lag)",
                "DC 모터 각위치 제어 (Integrator + Lag)",
                "비선형 도립진자 (Nonlinear Pendulum)",
                "사용자 정의 2차 전달함수 G(s)",
            ],
        )

        plant_params = {}
        if plant_choice == "2차 진동계 / RLC (2nd-Order)":
            st.latex(r"G(s) = \frac{1}{ms^2 + cs + k}")
            pc1, pc2, pc3 = st.columns(3)
            plant_params["m"] = pc1.number_input("질량/L (m)", min_value=0.01, value=1.0, step=0.1)
            plant_params["c"] = pc2.number_input("감쇠/R (c)", min_value=0.0, value=0.8, step=0.1)
            plant_params["k"] = pc3.number_input("강성/1/C (k)", min_value=0.01, value=4.0, step=0.5)
            plant_short = f"2차 플랜트 (m={plant_params['m']}, c={plant_params['c']}, k={plant_params['k']})"

        elif plant_choice == "1차 지연 시스템 (1st-Order Lag)":
            st.latex(r"G(s) = \frac{K}{\tau s + 1}")
            pc1, pc2 = st.columns(2)
            plant_params["K"] = pc1.number_input("정적 이득 K", value=2.0, step=0.2)
            plant_params["tau"] = pc2.number_input("시정수 τ (s)", min_value=0.01, value=1.5, step=0.1)
            plant_short = f"1차 지연계 (K={plant_params['K']}, τ={plant_params['tau']}s)"

        elif plant_choice == "DC 모터 각위치 제어 (Integrator + Lag)":
            st.latex(r"G(s) = \frac{K_t}{s(Js + b)}")
            pc1, pc2, pc3 = st.columns(3)
            plant_params["J"] = pc1.number_input("관성 J", min_value=0.001, value=0.05, step=0.01)
            plant_params["b"] = pc2.number_input("점성 마찰 b", min_value=0.0, value=0.1, step=0.02)
            plant_params["Kt"] = pc3.number_input("토크 상수 Kt", min_value=0.01, value=1.0, step=0.1)
            plant_short = f"DC 모터 (J={plant_params['J']}, b={plant_params['b']}, Kt={plant_params['Kt']})"

        elif plant_choice == "비선형 도립진자 (Nonlinear Pendulum)":
            st.latex(r"mL^2\ddot{\theta} + b\dot{\theta} + mgL\sin\theta = u(t)")
            pc1, pc2, pc3 = st.columns(3)
            plant_params["m"] = pc1.number_input("진자 질량 m (kg)", min_value=0.05, value=0.5, step=0.1)
            plant_params["L"] = pc2.number_input("길이 L (m)", min_value=0.05, value=1.0, step=0.1)
            plant_params["b"] = pc3.number_input("감쇠 b", min_value=0.0, value=0.2, step=0.05)
            plant_short = f"비선형 진자 (m={plant_params['m']}kg, L={plant_params['L']}m)"

        else:
            st.latex(r"G(s) = \frac{b_0}{a_2 s^2 + a_1 s + a_0}")
            pc1, pc2 = st.columns(2)
            plant_params["b0"] = pc1.number_input("분자 b0", value=5.0, step=0.5)
            plant_params["a2"] = pc2.number_input("분모 a2", value=1.0, step=0.1)
            pc3, pc4 = st.columns(2)
            plant_params["a1"] = pc3.number_input("분모 a1", value=2.0, step=0.2)
            plant_params["a0"] = pc4.number_input("분모 a0", value=5.0, step=0.5)
            plant_short = f"G(s) = {plant_params['b0']} / ({plant_params['a2']}s²+{plant_params['a1']}s+{plant_params['a0']})"

        st.divider()
        open_loop_mode = st.checkbox("개루프(Open-Loop) 응답으로 비교 (PID 제어기 비활성화)", value=False)
        gc1, gc2, gc3 = st.columns(3)
        kp_val = gc1.number_input("비례 게인 Kp", value=12.0, step=1.0, disabled=open_loop_mode)
        ki_val = gc2.number_input("적분 게인 Ki", value=6.0, step=0.5, disabled=open_loop_mode)
        kd_val = gc3.number_input("미분 게인 Kd", value=2.5, step=0.2, disabled=open_loop_mode)

        st.divider()
        ref_choice = st.selectbox(
            "입력 신호 (Reference) 파형",
            ["계단 입력 (Step)", "사각파 (Square Pulse)", "정현파 (Sine Tracking)", "경사 입력 (Ramp)"],
        )
        rc1, rc2 = st.columns(2)
        ref_amp = rc1.number_input("목표 크기 / 진폭", value=1.0, step=0.2)
        ref_freq = rc2.number_input("주파수 (Hz, 주기파용)", min_value=0.05, max_value=10.0, value=0.4, step=0.05)

        ac1, ac2, ac3 = st.columns(3)
        u_sat = ac1.number_input("액추에이터 포화 한계 (±u_max)", min_value=1.0, value=50.0, step=5.0)
        dist_val = ac2.number_input("중간 외란 (t=50% 인가)", value=0.0, step=1.0)
        t_pid_max = ac3.number_input("시뮬레이션 시간 (s)", min_value=1.0, max_value=30.0, value=8.0, step=1.0)

    with p_col2:
        st.subheader("2. 블록 다이어그램 & Scope 시뮬레이션 결과")
        render_pid_block_diagram(plant_short, kp_val, ki_val, kd_val, open_loop_mode)

        try:
            pid_res = simulate_pid_closed_loop(
                plant_type=plant_choice,
                plant_params=plant_params,
                kp=kp_val,
                ki=ki_val,
                kd=kd_val,
                ref_type=ref_choice,
                ref_amp=ref_amp,
                ref_freq=ref_freq,
                u_limit=u_sat,
                disturbance=dist_val,
                t_max=t_pid_max,
                open_loop=open_loop_mode,
            )

            met = pid_res["metrics"]
            km1, km2, km3, km4 = st.columns(4)
            km1.metric("최대 오버슈트 (%)", f"{met['overshoot']} %" if met["overshoot"] is not None else "-")
            km2.metric("상승시간 t_r (10→90%)", f"{met['rise_time']} s" if met["rise_time"] is not None else "-")
            km3.metric("정착시간 t_s (±2%)", f"{met['settling_time']} s" if met["settling_time"] is not None else "미정착")
            km4.metric("정상상태 오차", f"{met['ss_error']}" if met["ss_error"] is not None else "-")

            st.pyplot(pid_res["fig"])

            b_c1, b_c2 = st.columns(2)
            with b_c1:
                if st.button("📥 현재 PID 제어 결과를 보고서 빌더로 전송", key="send_pid_btn", use_container_width=True):
                    ctrl_desc = "Open-Loop (제어기 미적용)" if open_loop_mode else f"Kp={kp_val}, Ki={ki_val}, Kd={kd_val} (포화 ±{u_sat})"
                    st.session_state["latest_pid"] = {
                        "plant_name": plant_short,
                        "controller": ctrl_desc,
                        "ref_type": f"{ref_choice} (크기 {ref_amp})",
                        "overshoot": f"{met['overshoot']} %" if met["overshoot"] is not None else "-",
                        "rise_time": f"{met['rise_time']} s" if met["rise_time"] is not None else "-",
                        "settling_time": f"{met['settling_time']} s" if met["settling_time"] is not None else "미정착",
                        "ss_error": str(met["ss_error"]) if met["ss_error"] is not None else "-",
                        "fig_b64": fig_to_base64(pid_res["fig"]),
                    }
                    st.success("✅ PID 제어 시뮬레이션 결과가 보고서 빌더로 전송되었습니다!")

            with b_c2:
                pid_csv = pd.DataFrame({
                    "time_s": pid_res["t"],
                    "reference_r": pid_res["r"],
                    "output_y": pid_res["y"],
                    "control_u": pid_res["u"],
                    "error_e": pid_res["e"],
                }).to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    label="💾 Scope 파형 데이터 CSV 저장",
                    data=pid_csv,
                    file_name="pid_scope_data.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        except Exception as e:
            st.error(f"PID 시뮬레이션 중 오류가 발생했습니다: {e}")

# =========================================================
# 섹션 3: 전달함수 주파수 응답 (Bode) & 안정도 (Pole-Zero)
# =========================================================
with tab_bode:
    b_col1, b_col2 = st.columns([1, 1.4], gap="large")

    with b_col1:
        st.subheader("1. 전달함수 G(s) 계수 입력")
        st.latex(r"G(s) = \frac{b_m s^m + \dots + b_1 s + b_0}{a_n s^n + \dots + a_1 s + a_0}")
        st.caption("최고차항부터 상수항 순서로 쉼표(,)로 구분해 입력하세요.")

        preset_tf = st.selectbox(
            "전달함수 예제 프리셋 불러오기",
            [
                "표준 2차 공진 시스템: 25 / (s² + 2s + 25)",
                "3차 위상 지연 루프: 10 / (s³ + 6s² + 11s + 6)",
                "진상 보상기 포함 시스템: (2s + 4) / (s² + 3s + 2)",
                "불안정 우반평면 극점 포함: 5 / (s² - 2s + 5)",
            ],
        )

        if preset_tf.startswith("표준"):
            def_num, def_den = "25", "1, 2, 25"
        elif preset_tf.startswith("3차"):
            def_num, def_den = "10", "1, 6, 11, 6"
        elif preset_tf.startswith("진상"):
            def_num, def_den = "2, 4", "1, 3, 2"
        else:
            def_num, def_den = "5", "1, -2, 5"

        num_str = st.text_input("분자 다항식 계수 N(s)", value=def_num)
        den_str = st.text_input("분모 다항식 계수 D(s)", value=def_den)

        wc1, wc2 = st.columns(2)
        w_min_e = wc1.number_input("시작 주파수 지수 (10^x rad/s)", value=-1.0, step=0.5)
        w_max_e = wc2.number_input("종료 주파수 지수 (10^x rad/s)", value=3.0, step=0.5)

    with b_col2:
        st.subheader("2. 보데 선도(Bode) 및 S-평면 안정도 판별")
        try:
            num_list = [float(x.strip()) for x in num_str.split(",") if x.strip()]
            den_list = [float(x.strip()) for x in den_str.split(",") if x.strip()]

            bode_res = analyze_transfer_function(num_list, den_list, w_min_exp=w_min_e, w_max_exp=w_max_e)

            if bode_res["is_stable"]:
                st.success(f"**시스템 안정성 판별:** {bode_res['stability']}")
            else:
                st.error(f"**시스템 안정성 판별:** {bode_res['stability']}")

            bm1, bm2, bm3 = st.columns(3)
            bm1.metric("이득 여유 (Gain Margin)", f"{bode_res['gm_db']} dB" if bode_res["gm_db"] is not None else "∞ (교차 없음)")
            bm2.metric("위상 여유 (Phase Margin)", f"{bode_res['pm_deg']} °" if bode_res["pm_deg"] is not None else "∞ (0dB 미교차)")
            bm3.metric("이득 교차 주파수 (ω_gc)", f"{bode_res['w_gc']} rad/s" if bode_res["w_gc"] is not None else "-")

            st.write(f"- **극점 (Poles):** `{', '.join(bode_res['poles']) if bode_res['poles'] else '없음'}`")
            st.write(f"- **영점 (Zeros):** `{', '.join(bode_res['zeros']) if bode_res['zeros'] else '없음'}`")

            st.pyplot(bode_res["fig"])

            if st.button("📥 현재 Bode · 안정도 분석 결과를 보고서 빌더로 전송", key="send_bode_btn", use_container_width=True):
                st.session_state["latest_bode"] = {
                    "tf_str": f"N(s)=[{num_str.strip()}], D(s)=[{den_str.strip()}]",
                    "stability": bode_res["stability"],
                    "poles": ", ".join(bode_res["poles"]) if bode_res["poles"] else "없음",
                    "zeros": ", ".join(bode_res["zeros"]) if bode_res["zeros"] else "없음",
                    "gm_db": f"{bode_res['gm_db']} dB" if bode_res["gm_db"] is not None else "∞",
                    "pm_deg": f"{bode_res['pm_deg']} °" if bode_res["pm_deg"] is not None else "∞",
                    "fig_b64": fig_to_base64(bode_res["fig"]),
                }
                st.success("✅ Bode 및 안정도 분석 결과가 보고서 빌더로 전송되었습니다!")
        except ValueError as ve:
            st.warning(f"⚠️ 입력 확인: {ve}")
        except Exception as e:
            st.error(f"전달함수 해석 중 오류가 발생했습니다: {e}")

# =========================================================
# 섹션 4: 다변수 비선형 상태공간 (State-Space) ODE 솔버
# =========================================================
with tab_ss:
    s_col1, s_col2 = st.columns([1, 1.35], gap="large")

    with s_col1:
        st.subheader("1. 상태방정식(State-Space) 정의")
        ss_preset = st.selectbox(
            "비선형 · 다자유도 예제 모델 선택",
            [
                "감쇠 비선형 단진자 (Nonlinear Pendulum)",
                "로렌츠 카오스 방정식 (Lorenz Attractor)",
                "반데르폴 비선형 진동자 (Van der Pol Oscillator)",
                "2자유도 연성 질량-스프링 진동계 (2-DOF Coupled)",
            ],
        )

        if ss_preset.startswith("감쇠"):
            def_title = "비선형 단진자 대진폭 응답"
            def_params = "g=9.81, L=1.0, b=0.25"
            def_df = pd.DataFrame({
                "상태변수": ["theta", "omega"],
                "미분방정식 (dx/dt)": ["omega", "-(g/L)*sin(theta) - b*omega"],
                "초기값 x(0)": [2.4, 0.0],
            })
            def_tmax = 12.0
        elif ss_preset.startswith("로렌츠"):
            def_title = "로렌츠 끌개 (Lorenz System)"
            def_params = "sigma=10.0, rho=28.0, beta=2.6667"
            def_df = pd.DataFrame({
                "상태변수": ["x", "y", "z"],
                "미분방정식 (dx/dt)": ["sigma*(y - x)", "x*(rho - z) - y", "x*y - beta*z"],
                "초기값 x(0)": [1.0, 1.0, 1.0],
            })
            def_tmax = 20.0
        elif ss_preset.startswith("반데르폴"):
            def_title = "반데르폴 극한순환궤도 (Limit Cycle)"
            def_params = "mu=1.5"
            def_df = pd.DataFrame({
                "상태변수": ["x", "v"],
                "미분방정식 (dx/dt)": ["v", "mu*(1 - x^2)*v - x"],
                "초기값 x(0)": [0.5, 0.0],
            })
            def_tmax = 20.0
        else:
            def_title = "2자유도 연성 진동계 (2-DOF)"
            def_params = "m1=1.0, m2=1.0, k1=10.0, k2=5.0"
            def_df = pd.DataFrame({
                "상태변수": ["x1", "v1", "x2", "v2"],
                "미분방정식 (dx/dt)": [
                    "v1",
                    "(-k1*x1 - k2*(x1 - x2)) / m1",
                    "v2",
                    "(-k2*(x2 - x1)) / m2",
                ],
                "초기값 x(0)": [1.0, 0.0, 0.0, 0.0],
            })
            def_tmax = 15.0

        ss_title = st.text_input("시뮬레이션 제목", value=def_title)
        param_str = st.text_input(
            "상수 파라미터 정의 (쉼표 구분, 예: k=10, m=1.0)",
            value=def_params,
        )

        st.write("**상태변수 및 1계 연립 미분방정식 입력 (`+` 버튼으로 차원 확장 가능)**")
        edited_ss = st.data_editor(def_df, num_rows="dynamic", use_container_width=True, key=f"ss_ed_{ss_preset}")

        sc_t, sc_px, sc_py = st.columns(3)
        t_ss_max = sc_t.number_input("적분 시간 (s)", min_value=1.0, max_value=100.0, value=def_tmax, step=1.0)
        var_candidates = [str(v).strip() for v in edited_ss["상태변수"] if str(v).strip() and str(v).strip() != "None"]
        px_idx = sc_px.selectbox("위상평면 X축", range(len(var_candidates)), format_func=lambda i: var_candidates[i], index=0) if var_candidates else 0
        py_idx = sc_py.selectbox("위상평면 Y축", range(len(var_candidates)), format_func=lambda i: var_candidates[i], index=min(1, len(var_candidates) - 1)) if var_candidates else 0

    with s_col2:
        st.subheader("2. 시간 영역 및 위상 공간(Phase Space) 해석")
        try:
            p_dict = {}
            for item in param_str.split(","):
                if "=" in item:
                    k_p, v_p = item.split("=", 1)
                    p_dict[k_p.strip()] = float(v_p.strip())

            v_names, d_exprs, i_vals = [], [], []
            for _, row in edited_ss.iterrows():
                vn = str(row["상태변수"]).strip()
                de = str(row["미분방정식 (dx/dt)"]).strip()
                if vn and vn != "None" and de and de != "None" and pd.notna(row["초기값 x(0)"]):
                    v_names.append(vn)
                    d_exprs.append(de)
                    i_vals.append(float(row["초기값 x(0)"]))

            ss_res = simulate_state_space_ode(
                var_names=v_names,
                deriv_exprs=d_exprs,
                init_vals=i_vals,
                param_dict=p_dict,
                t_max=t_ss_max,
                phase_x_idx=px_idx,
                phase_y_idx=py_idx,
                title=ss_title,
            )

            st.pyplot(ss_res["fig"])

            sb1, sb2 = st.columns(2)
            with sb1:
                if st.button("📥 현재 상태공간 ODE 결과를 보고서 빌더로 전송", key="send_ss_btn", use_container_width=True):
                    eq_summary = "; ".join([f"d({v})/dt = {e}" for v, e in zip(v_names, d_exprs)])
                    st.session_state["latest_ss"] = {
                        "title": ss_title,
                        "dim": len(v_names),
                        "equations": eq_summary,
                        "params": param_str.strip(),
                        "fig_b64": fig_to_base64(ss_res["fig"]),
                    }
                    st.success("✅ 상태공간 ODE 시뮬레이션 결과가 보고서 빌더로 전송되었습니다!")

            with sb2:
                out_dict = {"time_s": ss_res["t"]}
                for idx_v, vn in enumerate(v_names):
                    out_dict[vn] = ss_res["y"][idx_v]
                ss_csv = pd.DataFrame(out_dict).to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    label="💾 상태변수 시계열 CSV 저장",
                    data=ss_csv,
                    file_name="state_space_ode.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        except Exception as e:
            st.error(f"상태공간 시뮬레이션 오류: {e}")