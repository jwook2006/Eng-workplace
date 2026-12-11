import streamlit as st

st.set_page_config(page_title="공학도 올인원 워크스페이스", page_icon="🛠️", layout="wide")


def home_page():
    st.title("🛠️ 공학도 올인원 워크스페이스 (Eng-workplace)")
    st.caption("일반물리학 실험부터 전공 제어공학·신호 처리·동역학 블록 시뮬레이션까지 지원하는 공학 툴박스 (v5.0)")
    st.divider()

    st.markdown("왼쪽 사이드바 메뉴 또는 아래 카드를 눌러 원하는 공학 도구를 실행하세요.")

    row1_c1, row1_c2 = st.columns(2, gap="large")
    with row1_c1:
        st.subheader("📊 1. 실험 그래프 분석기")
        st.write("- 5대 물리 모델 자동 피팅, 이론 수식 오버레이 & 오차 산출")
        st.write("- 수동 표 입력, CSV/Excel 업로드 및 최대 5개 조건 다중 비교")
        st.page_link(graph_page, label="그래프 분석기 열기 →", icon="📊")

    with row1_c2:
        st.subheader("🧮 2. 공학 계산기 & 오차 전파")
        st.write("- 7대 물리량 공학 단위 변환 & 유효숫자 자동 반올림")
        st.write("- 반복 측정 기초 통계 및 SymPy 편미분 기반 오차 전파 계산")
        st.page_link(calc_page, label="공학 계산기 열기 →", icon="🧮")

    st.divider()

    row2_c1, row2_c2 = st.columns(2, gap="large")
    with row2_c1:
        st.subheader("🗂️ 3. 실험 보고서 빌더")
        st.write("- 그래프, 피팅 수식, 통계/오차 및 제어·시뮬레이션 결과 선택 연동")
        st.write("- 인쇄/PDF 변환 최적화 HTML 및 Markdown 보고서 원클릭 출력")
        st.page_link(report_page, label="보고서 빌더 열기 →", icon="🗂️")

    with row2_c2:
        st.subheader("🌊 4. 신호 처리 & 제어·동역학 시뮬레이터")
        st.write("- FFT 주파수 스펙트럼 & PID 폐루프 블록 다이어그램 시뮬레이션")
        st.write("- 전달함수 Bode 선도·안정도(Pole-Zero) 및 다변수 비선형 ODE 해석")
        st.page_link(sim_page, label="시뮬레이션 워크벤치 열기 →", icon="🌊")


home = st.Page(home_page, title="홈 대시보드", icon="🛠️", default=True)
graph_page = st.Page("pages/1_실험_그래프_분석기.py", title="실험 그래프 분석기", icon="📊")
calc_page = st.Page("pages/2_공학_계산기.py", title="공학 계산기", icon="🧮")
report_page = st.Page("pages/3_보고서_빌더.py", title="보고서 빌더", icon="🗂️")
sim_page = st.Page("pages/4_신호_및_시뮬레이션.py", title="신호 및 시뮬레이션", icon="🌊")

pg = st.navigation([home, graph_page, calc_page, report_page, sim_page])
pg.run()