import io
import base64
import html
from datetime import date


def fig_to_base64(fig) -> str:
    if fig is None:
        return ""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def build_markdown_report(
    meta: dict,
    analysis: dict | None,
    notes: dict,
    stat_data: dict | None = None,
    prop_data: dict | None = None,
    include_raw_table: bool = False,
    fft_data: dict | None = None,
    pid_data: dict | None = None,
    bode_data: dict | None = None,
    ss_data: dict | None = None,
) -> str:
    lines = [
        f"# {meta.get('title', '물리학 · 공학 실험 보고서')}",
        "",
        f"- **실험 일자:** {meta.get('exp_date', str(date.today()))}",
        f"- **작성자 / 학번:** {meta.get('author', '-')}",
        f"- **과목 / 분반:** {meta.get('course', '-')}",
        "",
        "---",
        "",
        "## 1. 실험 목적",
        notes.get("objective", "").strip() or "_작성된 실험 목적이 없습니다._",
        "",
        "## 2. 실험 장비 및 방법",
        notes.get("equipment", "").strip() or "_작성된 장비 및 방법 내용이 없습니다._",
        "",
        "## 3. 데이터 분석 및 시뮬레이션 결과",
    ]

    has_any_result = False

    if analysis:
        has_any_result = True
        lines.extend([
            "### 그래프 회귀 피팅 결과",
            f"- **실험 피팅 방정식:** `{analysis.get('eq_str', '-')}`",
            f"- **핵심 실험 계수:** `{analysis.get('main_param', 0.0):.4f}`",
            f"- **결정계수 ($R^2$):** `{analysis.get('r_squared', 0.0):.4f}`",
        ])
        if analysis.get("param_error_rate") is not None:
            lines.append(f"- **이론 계수 대비 오차율:** `{analysis['param_error_rate']:.2f} %`")
        if analysis.get("point_mae") is not None:
            lines.append(f"- **이론 곡선 대비 평균 절대 오차 (MAE):** `{analysis['point_mae']:.4f}`")
        if analysis.get("point_mape") is not None:
            lines.append(f"- **이론 곡선 대비 평균 상대 오차율 (MAPE):** `{analysis['point_mape']:.2f} %`")
        if analysis.get("theory_expr"):
            lines.append(f"- **비교 이론 수식:** `y = {analysis['theory_expr']}`")
        lines.append("")

        if include_raw_table and analysis.get("raw_records"):
            x_col = analysis.get("x_label", "X")
            y_col = analysis.get("y_label", "Y")
            lines.extend([
                "### 측정 데이터 원본 표",
                f"| 번호 | {x_col} | {y_col} |",
                "| :---: | :---: | :---: |",
            ])
            for idx, row in enumerate(analysis["raw_records"], start=1):
                lines.append(f"| {idx} | {row['X']} | {row['Y']} |")
            lines.append("")

    if stat_data:
        has_any_result = True
        lines.extend([
            f"### 반복 측정 통계 요약 ({stat_data.get('label', '측정 항목')})",
            f"- **측정 횟수 (N):** {stat_data.get('count', '-')} 회",
            f"- **표본 평균 ± 표준오차:** `{stat_data.get('summary', '-')}`",
            f"- **표본 표준편차 (s):** `{stat_data.get('std', '-')}`",
        ])
        if stat_data.get("error_rate") is not None:
            lines.append(f"- **이론값 대비 오차율:** `{stat_data['error_rate']:.2f} %`")
        lines.append("")

    if prop_data:
        has_any_result = True
        lines.extend([
            "### 간접 측정 오차 전파 결과",
            f"- **적용 수식:** `{prop_data.get('expr', '-')}`",
            f"- **최종 계산값 ± 전파 불확도:** `{prop_data.get('summary', '-')}` (상대 불확도: {prop_data.get('rel_error', '-')})",
            "",
        ])

    if fft_data:
        has_any_result = True
        lines.extend([
            f"### 신호 주파수 스펙트럼 (FFT) 분석 — {fft_data.get('title', '')}",
            f"- **샘플링 주파수 ($F_s$):** `{fft_data.get('fs', '-')} Hz` (나이퀴스트 한계: `{fft_data.get('nyquist', '-')} Hz`)",
            f"- **제1 지배 주파수:** `{fft_data.get('top_freq', '-')}`",
        ])
        if fft_data.get("peaks"):
            lines.extend([
                "",
                "| 순위 | 주파수 (Hz) | 진폭 (Amplitude) | 주기 (s) |",
                "| :---: | :---: | :---: | :---: |",
            ])
            for p in fft_data["peaks"]:
                lines.append(f"| {p['순위']} | {p['주파수 (Hz)']} | {p['진폭 (Amplitude)']} | {p.get('주기 (s)', '-')} |")
        lines.append("")

    if pid_data:
        has_any_result = True
        lines.extend([
            f"### PID 폐루프 제어 시뮬레이션 — {pid_data.get('plant_name', '')}",
            f"- **제어기 설정:** `{pid_data.get('controller', '-')}`",
            f"- **기준 입력 (Reference):** `{pid_data.get('ref_type', '-')}`",
            f"- **과도·정상상태 성능:** 최대 오버슈트 `{pid_data.get('overshoot', '-')}`, 상승시간 `{pid_data.get('rise_time', '-')}`, 정착시간 `{pid_data.get('settling_time', '-')}`, 정상상태 오차 `{pid_data.get('ss_error', '-')}`",
            "",
        ])

    if bode_data:
        has_any_result = True
        lines.extend([
            "### 전달함수 주파수 응답 (Bode) 및 안정도 분석",
            f"- **전달함수 계수:** `{bode_data.get('tf_str', '-')}`",
            f"- **안정성 판별:** **{bode_data.get('stability', '-')}**",
            f"- **극점 (Poles) / 영점 (Zeros):** `{bode_data.get('poles', '-')}` / `{bode_data.get('zeros', '-')}`",
            f"- **이득 여유 (GM) / 위상 여유 (PM):** `{bode_data.get('gm_db', '-')}` / `{bode_data.get('pm_deg', '-')}`",
            "",
        ])

    if ss_data:
        has_any_result = True
        lines.extend([
            f"### 다변수 상태공간 ODE 시뮬레이션 — {ss_data.get('title', '')} ({ss_data.get('dim', '-')}차원)",
            f"- **상태방정식:** `{ss_data.get('equations', '-')}`",
            f"- **시스템 상수:** `{ss_data.get('params', '-')}`",
            "",
        ])

    if not has_any_result:
        lines.append("_연동된 분석 데이터가 없습니다._\n")

    lines.extend([
        "## 4. 결과 분석 및 고찰",
        notes.get("discussion", "").strip() or "_작성된 고찰 내용이 없습니다._",
        "",
    ])

    return "\n".join(lines)


def build_html_report(
    meta: dict,
    analysis: dict | None,
    notes: dict,
    stat_data: dict | None = None,
    prop_data: dict | None = None,
    include_raw_table: bool = False,
    fft_data: dict | None = None,
    pid_data: dict | None = None,
    bode_data: dict | None = None,
    ss_data: dict | None = None,
) -> str:
    title = html.escape(meta.get("title", "물리학 · 공학 실험 보고서"))
    exp_date = html.escape(str(meta.get("exp_date", date.today())))
    author = html.escape(meta.get("author", "-"))
    course = html.escape(meta.get("course", "-"))

    objective = html.escape(notes.get("objective", "")).replace("\n", "<br>") or "<em>작성된 내용이 없습니다.</em>"
    equipment = html.escape(notes.get("equipment", "")).replace("\n", "<br>") or "<em>작성된 내용이 없습니다.</em>"
    discussion = html.escape(notes.get("discussion", "")).replace("\n", "<br>") or "<em>작성된 내용이 없습니다.</em>"

    sections_html = []
    fig_idx = 1

    if analysis:
        rows = [
            f"<tr><th>실험 피팅 방정식</th><td><code>{html.escape(str(analysis.get('eq_str', '-')))}</code></td></tr>",
            f"<tr><th>핵심 실험 계수</th><td>{analysis.get('main_param', 0.0):.4f}</td></tr>",
            f"<tr><th>결정계수 (R²)</th><td>{analysis.get('r_squared', 0.0):.4f}</td></tr>",
        ]
        if analysis.get("param_error_rate") is not None:
            rows.append(f"<tr><th>계수 오차율</th><td>{analysis['param_error_rate']:.2f} %</td></tr>")
        if analysis.get("point_mae") is not None:
            rows.append(f"<tr><th>이론 곡선 대비 MAE</th><td>{analysis['point_mae']:.4f}</td></tr>")
        if analysis.get("point_mape") is not None:
            rows.append(f"<tr><th>이론 곡선 대비 MAPE</th><td>{analysis['point_mape']:.2f} %</td></tr>")
        if analysis.get("theory_expr"):
            rows.append(f"<tr><th>비교 이론 수식</th><td><code>y = {html.escape(str(analysis['theory_expr']))}</code></td></tr>")

        sections_html.append(f"<h3>그래프 회귀 피팅 요약</h3><table class='result-table'>{''.join(rows)}</table>")

        img_b64 = analysis.get("fig_b64", "")
        if img_b64:
            sections_html.append(f"""
            <div class="graph-box">
                <img src="data:image/png;base64,{img_b64}" alt="실험 결과 그래프" />
                <p class="caption">[그림 {fig_idx}] {title} 측정 데이터 및 피팅 비교 그래프</p>
            </div>
            """)
            fig_idx += 1

        if include_raw_table and analysis.get("raw_records"):
            x_col = html.escape(str(analysis.get("x_label", "X")))
            y_col = html.escape(str(analysis.get("y_label", "Y")))
            t_rows = [
                f"<tr><td>{i}</td><td>{r['X']}</td><td>{r['Y']}</td></tr>"
                for i, r in enumerate(analysis["raw_records"], start=1)
            ]
            sections_html.append(f"""
            <h3>측정 데이터 원본 표</h3>
            <table class="data-table">
              <thead><tr><th>번호</th><th>{x_col}</th><th>{y_col}</th></tr></thead>
              <tbody>{''.join(t_rows)}</tbody>
            </table>
            """)

    if stat_data:
        s_rows = [
            f"<tr><th>측정 항목</th><td>{html.escape(str(stat_data.get('label', '-')))} (N = {stat_data.get('count', '-')}회)</td></tr>",
            f"<tr><th>표본 평균 ± 표준오차</th><td><strong>{html.escape(str(stat_data.get('summary', '-')))}</strong></td></tr>",
            f"<tr><th>표본 표준편차 (s)</th><td>{html.escape(str(stat_data.get('std', '-')))}</td></tr>",
        ]
        if stat_data.get("error_rate") is not None:
            s_rows.append(f"<tr><th>이론값 대비 오차율</th><td>{stat_data['error_rate']:.2f} %</td></tr>")
        sections_html.append(f"<h3>반복 측정 통계 분석</h3><table class='result-table'>{''.join(s_rows)}</table>")

    if prop_data:
        p_rows = [
            f"<tr><th>간접 측정 수식</th><td><code>{html.escape(str(prop_data.get('expr', '-')))}</code></td></tr>",
            f"<tr><th>계산값 ± 전파 불확도</th><td><strong>{html.escape(str(prop_data.get('summary', '-')))}</strong> (상대 불확도: {html.escape(str(prop_data.get('rel_error', '-')))})</td></tr>",
        ]
        sections_html.append(f"<h3>오차 전파 분석 결과</h3><table class='result-table'>{''.join(p_rows)}</table>")

    if fft_data:
        f_title = html.escape(str(fft_data.get("title", "FFT 스펙트럼 분석")))
        f_rows = [
            f"<tr><th>샘플링 / 나이퀴스트 주파수</th><td>{fft_data.get('fs', '-')} Hz / {fft_data.get('nyquist', '-')} Hz</td></tr>",
            f"<tr><th>제1 지배 주파수</th><td><strong>{html.escape(str(fft_data.get('top_freq', '-')))}</strong></td></tr>",
        ]
        sections_html.append(f"<h3>신호 주파수 스펙트럼 (FFT) 분석 — {f_title}</h3><table class='result-table'>{''.join(f_rows)}</table>")

        if fft_data.get("peaks"):
            pk_rows = [
                f"<tr><td>{p['순위']}</td><td>{p['주파수 (Hz)']}</td><td>{p['진폭 (Amplitude)']}</td><td>{p.get('주기 (s)', '-')}</td></tr>"
                for p in fft_data["peaks"]
            ]
            sections_html.append(f"""
            <table class="data-table">
              <thead><tr><th>순위</th><th>주파수 (Hz)</th><th>진폭 (Amplitude)</th><th>주기 (s)</th></tr></thead>
              <tbody>{''.join(pk_rows)}</tbody>
            </table>
            """)

        if fft_data.get("fig_b64"):
            sections_html.append(f"""
            <div class="graph-box">
                <img src="data:image/png;base64,{fft_data['fig_b64']}" alt="FFT 스펙트럼 그래프" />
                <p class="caption">[그림 {fig_idx}] {f_title} 시간 파형 및 주파수 스펙트럼</p>
            </div>
            """)
            fig_idx += 1

    if pid_data:
        p_name = html.escape(str(pid_data.get("plant_name", "폐루프 제어 시스템")))
        pid_rows = [
            f"<tr><th>제어기 설정</th><td><code>{html.escape(str(pid_data.get('controller', '-')))}</code></td></tr>",
            f"<tr><th>목표 입력 파형</th><td>{html.escape(str(pid_data.get('ref_type', '-')))}</td></tr>",
            f"<tr><th>최대 오버슈트 / 상승시간</th><td>{html.escape(str(pid_data.get('overshoot', '-')))} / {html.escape(str(pid_data.get('rise_time', '-')))}</td></tr>",
            f"<tr><th>정착시간 / 정상상태 오차</th><td>{html.escape(str(pid_data.get('settling_time', '-')))} / {html.escape(str(pid_data.get('ss_error', '-')))}</td></tr>",
        ]
        sections_html.append(f"<h3>PID 폐루프 제어 시뮬레이션 — {p_name}</h3><table class='result-table'>{''.join(pid_rows)}</table>")

        if pid_data.get("fig_b64"):
            sections_html.append(f"""
            <div class="graph-box">
                <img src="data:image/png;base64,{pid_data['fig_b64']}" alt="PID 제어 Scope 응답" />
                <p class="caption">[그림 {fig_idx}] {p_name} 폐루프 시간 응답 및 제어 입력 파형</p>
            </div>
            """)
            fig_idx += 1

    if bode_data:
        b_rows = [
            f"<tr><th>전달함수 계수</th><td><code>{html.escape(str(bode_data.get('tf_str', '-')))}</code></td></tr>",
            f"<tr><th>안정성 판별</th><td><strong>{html.escape(str(bode_data.get('stability', '-')))}</strong></td></tr>",
            f"<tr><th>극점 (Poles) / 영점 (Zeros)</th><td><code>{html.escape(str(bode_data.get('poles', '-')))}</code> / <code>{html.escape(str(bode_data.get('zeros', '-')))}</code></td></tr>",
            f"<tr><th>이득 여유 / 위상 여유</th><td>{html.escape(str(bode_data.get('gm_db', '-')))} / {html.escape(str(bode_data.get('pm_deg', '-')))}</td></tr>",
        ]
        sections_html.append(f"<h3>전달함수 주파수 응답 (Bode) 및 안정도 분석</h3><table class='result-table'>{''.join(b_rows)}</table>")

        if bode_data.get("fig_b64"):
            sections_html.append(f"""
            <div class="graph-box">
                <img src="data:image/png;base64,{bode_data['fig_b64']}" alt="Bode 및 Pole-Zero 플롯" />
                <p class="caption">[그림 {fig_idx}] 전달함수 보데(Bode) 선도 및 S-평면 극점·영점 배치도</p>
            </div>
            """)
            fig_idx += 1

    if ss_data:
        ss_title = html.escape(str(ss_data.get("title", "상태공간 ODE 시뮬레이션")))
        ss_rows = [
            f"<tr><th>상태공간 차원</th><td>{ss_data.get('dim', '-')} 차원 연립 ODE</td></tr>",
            f"<tr><th>상태방정식</th><td><code>{html.escape(str(ss_data.get('equations', '-')))}</code></td></tr>",
            f"<tr><th>파라미터 상수</th><td><code>{html.escape(str(ss_data.get('params', '-')))}</code></td></tr>",
        ]
        sections_html.append(f"<h3>다변수 상태공간 ODE 시뮬레이션 — {ss_title}</h3><table class='result-table'>{''.join(ss_rows)}</table>")

        if ss_data.get("fig_b64"):
            sections_html.append(f"""
            <div class="graph-box">
                <img src="data:image/png;base64,{ss_data['fig_b64']}" alt="상태공간 응답 그래프" />
                <p class="caption">[그림 {fig_idx}] {ss_title} 상태변수 시간 응답 및 위상 궤적</p>
            </div>
            """)
            fig_idx += 1

    body_analysis = "".join(sections_html) if sections_html else "<p><em>연동된 분석 데이터가 없습니다.</em></p>"

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<title>{title}</title>
<style>
  body {{
    font-family: 'Malgun Gothic', 'Apple SD Gothic Neo', sans-serif;
    line-height: 1.65;
    color: #222;
    max-width: 820px;
    margin: 40px auto;
    padding: 0 24px;
  }}
  h1 {{
    border-bottom: 2px solid #1f77b4;
    padding-bottom: 10px;
    margin-bottom: 8px;
    font-size: 24px;
  }}
  .meta-box {{
    background: #f8f9fa;
    border: 1px solid #dee2e6;
    border-radius: 6px;
    padding: 12px 16px;
    margin-bottom: 28px;
    font-size: 14px;
  }}
  h2 {{
    color: #1f77b4;
    font-size: 18px;
    margin-top: 28px;
    border-left: 4px solid #1f77b4;
    padding-left: 10px;
  }}
  h3 {{
    font-size: 15px;
    color: #333;
    margin-top: 20px;
    margin-bottom: 8px;
  }}
  .result-table, .data-table {{
    width: 100%;
    border-collapse: collapse;
    margin: 10px 0 18px 0;
    font-size: 14px;
  }}
  .result-table th, .result-table td, .data-table th, .data-table td {{
    border: 1px solid #ced4da;
    padding: 8px 12px;
  }}
  .result-table th {{
    background: #f1f3f5;
    width: 34%;
    text-align: left;
  }}
  .data-table th {{
    background: #f1f3f5;
    text-align: center;
  }}
  .data-table td {{
    text-align: center;
  }}
  .graph-box {{
    text-align: center;
    margin: 22px 0;
  }}
  .graph-box img {{
    max-width: 100%;
    height: auto;
    border: 1px solid #e9ecef;
    border-radius: 4px;
  }}
  .caption {{
    font-size: 13px;
    color: #555;
    margin-top: 6px;
  }}
  .content-box {{
    padding: 6px 4px;
  }}
  @media print {{
    body {{ margin: 15mm; }}
  }}
</style>
</head>
<body>
  <h1>{title}</h1>
  <div class="meta-box">
    <strong>과목/분반:</strong> {course} &nbsp;|&nbsp;
    <strong>실험 일자:</strong> {exp_date} &nbsp;|&nbsp;
    <strong>작성자:</strong> {author}
  </div>

  <h2>1. 실험 목적</h2>
  <div class="content-box">{objective}</div>

  <h2>2. 실험 장비 및 방법</h2>
  <div class="content-box">{equipment}</div>

  <h2>3. 데이터 분석 및 시뮬레이션 결과</h2>
  {body_analysis}

  <h2>4. 결과 분석 및 고찰</h2>
  <div class="content-box">{discussion}</div>
</body>
</html>
"""