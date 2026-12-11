from datetime import date
import streamlit as st
import streamlit.components.v1 as components
from utils.doc_utils import build_markdown_report, build_html_report

st.set_page_config(page_title="보고서 빌더", page_icon="🗂️", layout="wide")

st.title("🗂️ 실험 보고서 & 포트폴리오 빌더")
st.caption("워크스페이스 전체 모듈(그래프 피팅 · 공학 계산 · FFT · PID 제어 · Bode · 상태공간 ODE) 결과를 연동해 보고서를 생성합니다.")
st.divider()

saved_analysis = st.session_state.get("latest_analysis")
saved_stat = st.session_state.get("latest_stat")
saved_prop = st.session_state.get("latest_prop")
saved_fft = st.session_state.get("latest_fft")
saved_pid = st.session_state.get("latest_pid")
saved_bode = st.session_state.get("latest_bode")
saved_ss = st.session_state.get("latest_ss")

col1, col2 = st.columns([1, 1.2], gap="large")

with col1:
    st.subheader("1. 연동 데이터 선택 및 보고서 입력")

    any_linked = any([saved_analysis, saved_stat, saved_prop, saved_fft, saved_pid, saved_bode, saved_ss])
    if not any_linked:
        st.info("💡 다른 페이지에서 분석을 실행하거나 시뮬레이터에서 '보고서 빌더로 전송' 버튼을 누르면 이곳에 연동됩니다.")

    use_linked = False
    include_raw_table = False
    if saved_analysis:
        st.success(f"✅ 그래프 분석기 연동됨: **{saved_analysis['title']}**")
        c_chk1, c_chk2 = st.columns(2)
        use_linked = c_chk1.checkbox("피팅 결과 및 그래프 포함", value=True)
        include_raw_table = c_chk2.checkbox("원본 측정 데이터 표 포함", value=True)

    use_stat = False
    if saved_stat:
        use_stat = st.checkbox(f"반복 측정 통계 포함 ({saved_stat['label']}: {saved_stat['summary']})", value=True)

    use_prop = False
    if saved_prop:
        use_prop = st.checkbox(f"오차 전파 결과 포함 ({saved_prop['expr']} = {saved_prop['summary']})", value=True)

    use_fft = False
    if saved_fft:
        use_fft = st.checkbox(f"FFT 스펙트럼 분석 포함 ({saved_fft['title']}, 지배 주파수 {saved_fft['top_freq']})", value=True)

    use_pid = False
    if saved_pid:
        use_pid = st.checkbox(f"PID 폐루프 제어 포함 ({saved_pid['plant_name']})", value=True)

    use_bode = False
    if saved_bode:
        use_bode = st.checkbox(f"전달함수 Bode · 안정도 포함 ({saved_bode['stability'].split(' ')[0]})", value=True)

    use_ss = False
    if saved_ss:
        use_ss = st.checkbox(f"상태공간 ODE 시뮬레이션 포함 ({saved_ss['title']})", value=True)

    st.divider()

    if saved_analysis and use_linked:
        default_title = saved_analysis["title"]
    elif saved_pid and use_pid:
        default_title = f"{saved_pid['plant_name']} PID 제어 응답 보고서"
    elif saved_bode and use_bode:
        default_title = "전달함수 주파수 응답(Bode) 및 안정도 해석 보고서"
    elif saved_ss and use_ss:
        default_title = f"{saved_ss['title']} 시뮬레이션 보고서"
    elif saved_fft and use_fft:
        default_title = saved_fft["title"]
    else:
        default_title = "공학 실험 및 제어·동역학 시뮬레이션 결과 보고서"

    rep_title = st.text_input("보고서 제목", value=default_title)

    mc1, mc2, mc3 = st.columns(3)
    with mc1:
        course = st.text_input("과목 / 분반", value="제어공학 및 시스템 시뮬레이션")
    with mc2:
        author = st.text_input("작성자 (학번/이름)", value="20260000 홍길동")
    with mc3:
        exp_date = st.date_input("실험 일자", value=date.today())

    objective = st.text_area(
        "1. 실험 및 시뮬레이션 목적",
        value="동적 시스템의 전달함수 및 상태방정식 모델을 구성하고, 폐루프 PID 제어기 튜닝과 주파수 응답(Bode) 해석을 통해 시스템의 안정성과 과도·정상상태 성능을 검증한다.",
        height=85,
    )
    equipment = st.text_area(
        "2. 시스템 모델 및 해석 방법",
        value="4차 룽게-쿠타(RK4/RK45) 수치 적분 엔진과 고속 푸리에 변환(FFT), 복소 평면(S-Plane) 극점·영점 해석을 활용하여 시간 영역 및 주파수 영역 응답을 분석하였다.",
        height=85,
    )
    discussion = st.text_area(
        "4. 결과 분석 및 고찰 (제어 성능, 안정도 여유, 오차 원인 등)",
        placeholder="예: 비례 게인 Kp 증가에 따라 상승시간은 단축되었으나 오버슈트가 증가하였으며, 미분 게인 Kd 추가를 통해 감쇠비를 높여 정착시간을 개선하였다...",
        height=140,
    )

with col2:
    st.subheader("2. 보고서 미리보기 및 내보내기")

    meta_info = {
        "title": rep_title,
        "course": course,
        "author": author,
        "exp_date": str(exp_date),
    }
    notes_info = {
        "objective": objective,
        "equipment": equipment,
        "discussion": discussion,
    }

    active_analysis = saved_analysis if (saved_analysis and use_linked) else None
    active_stat = saved_stat if (saved_stat and use_stat) else None
    active_prop = saved_prop if (saved_prop and use_prop) else None
    active_fft = saved_fft if (saved_fft and use_fft) else None
    active_pid = saved_pid if (saved_pid and use_pid) else None
    active_bode = saved_bode if (saved_bode and use_bode) else None
    active_ss = saved_ss if (saved_ss and use_ss) else None

    md_text = build_markdown_report(
        meta_info,
        active_analysis,
        notes_info,
        active_stat,
        active_prop,
        include_raw_table,
        active_fft,
        active_pid,
        active_bode,
        active_ss,
    )
    html_text = build_html_report(
        meta_info,
        active_analysis,
        notes_info,
        active_stat,
        active_prop,
        include_raw_table,
        active_fft,
        active_pid,
        active_bode,
        active_ss,
    )

    safe_filename = rep_title.strip().replace(" ", "_") or "experiment_report"

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="📄 HTML 보고서 다운로드 (전체 그래프·표 포함)",
            data=html_text.encode("utf-8"),
            file_name=f"{safe_filename}.html",
            mime="text/html",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            label="📝 Markdown 보고서 다운로드 (.md)",
            data=md_text.encode("utf-8"),
            file_name=f"{safe_filename}.md",
            mime="text/markdown",
            use_container_width=True,
        )

    tab_html, tab_md = st.tabs(["🌐 HTML 인쇄 미리보기", "📝 Markdown 원문 미리보기"])
    with tab_html:
        components.html(html_text, height=620, scrolling=True)
    with tab_md:
        st.code(md_text, language="markdown")