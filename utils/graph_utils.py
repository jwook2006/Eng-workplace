import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import platform

system_name = platform.system()
if system_name == "Windows":
    plt.rc("font", family="Malgun Gothic")
elif system_name == "Darwin":
    plt.rc("font", family="AppleGothic")
else:  # Linux (Streamlit Community Cloud 등)
    plt.rc("font", family="NanumGothic")
plt.rcParams["axes.unicode_minus"] = False

SAFE_MATH_ENV = {
    "__builtins__": None,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "exp": np.exp,
    "log": np.log,
    "log10": np.log10,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "pi": np.pi,
    "e": np.e,
}

SERIES_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
SERIES_MARKERS = ["o", "s", "^", "D", "v"]


def eval_theory_expr(expr_str, x_vals):
    """
    사용자가 입력한 수식 문자열을 계산하고, 정의역 밖의 결과를 오류로 처리합니다.
    """
    clean_expr = expr_str.strip().replace("^", "**")
    local_env = dict(SAFE_MATH_ENV)
    local_env["x"] = x_vals

    try:
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            result = eval(clean_expr, {"__builtins__": None}, local_env)
            result = np.asarray(result, dtype=float)

        if not np.all(np.isfinite(result)):
            raise ValueError("이론 수식 결과가 유한한 숫자가 아닙니다. 로그의 입력값과 0 나누기를 확인해 주세요.")

    except FloatingPointError as exc:
        raise ValueError("이론 수식이 정의역을 벗어났습니다. 로그에는 양수 입력이 필요하며 0으로 나눌 수 없습니다.") from exc

    if result.ndim == 0:
        return np.full_like(x_vals, float(result), dtype=float)
    return result

def _fit_single_series(x, y, model_type):
    """
    단일 X, Y 배열에 대해 지정된 모델로 피팅을 수행하고 계수, 예측값, 수식 문자열을 반환합니다.
    """
    x_line = np.linspace(np.min(x), np.max(x), 250)

    if model_type == "linear":
        popt, _ = curve_fit(lambda t, a, b: a * t + b, x, y)
        a, b = popt
        y_pred = a * x + b
        y_line = a * x_line + b
        main_param = a
        sign = "+" if b >= 0 else "-"
        eq_str = f"y = {a:.4f}x {sign} {abs(b):.4f}"

    elif model_type == "quadratic":
        popt, _ = curve_fit(lambda t, a, b, c: a * t**2 + b * t + c, x, y)
        a, b, c = popt
        y_pred = a * x**2 + b * x + c
        y_line = a * x_line**2 + b * x_line + c
        main_param = a
        s1 = "+" if b >= 0 else "-"
        s2 = "+" if c >= 0 else "-"
        eq_str = f"y = {a:.4f}x² {s1} {abs(b):.4f}x {s2} {abs(c):.4f}"

    elif model_type == "exponential":
        if np.any(y <= 0):
            raise ValueError("지수 함수 피팅을 위해서는 모든 Y값이 0보다 커야 합니다.")
        b_init, ln_a_init = np.polyfit(x, np.log(y), 1)
        popt, _ = curve_fit(lambda t, a, b: a * np.exp(b * t), x, y, p0=[np.exp(ln_a_init), b_init], maxfev=5000)
        a, b = popt
        y_pred = a * np.exp(b * x)
        y_line = a * np.exp(b * x_line)
        main_param = b
        eq_str = f"y = {a:.4f} · e^({b:.4f}x)"

    elif model_type == "power":
        if np.any(x <= 0) or np.any(y <= 0):
            raise ValueError("거듭제곱 피팅을 위해서는 모든 X, Y값이 0보다 커야 합니다.")
        b_init, ln_a_init = np.polyfit(np.log(x), np.log(y), 1)
        popt, _ = curve_fit(lambda t, a, b: a * np.power(t, b), x, y, p0=[np.exp(ln_a_init), b_init], maxfev=5000)
        a, b = popt
        y_pred = a * np.power(x, b)
        y_line = a * np.power(x_line, b)
        main_param = b
        eq_str = f"y = {a:.4f} · x^({b:.4f})"

    elif model_type == "logarithmic":
        if np.any(x <= 0):
            raise ValueError("로그 함수 피팅을 위해서는 모든 X값이 0보다 커야 합니다.")
        popt, _ = curve_fit(lambda t, a, b: a * np.log(t) + b, x, y)
        a, b = popt
        y_pred = a * np.log(x) + b
        y_line = a * np.log(x_line) + b
        main_param = a
        sign = "+" if b >= 0 else "-"
        eq_str = f"y = {a:.4f}·ln(x) {sign} {abs(b):.4f}"
    else:
        raise ValueError(f"지원하지 않는 모델 타입입니다: {model_type}")

    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 1.0

    return x_line, y_line, main_param, eq_str, float(r_squared)


def analyze_physics_data(
    x_data,
    y_data,
    model_type="linear",
    theory_param=None,
    theory_expr=None,
    x_label="X 축",
    y_label="Y 축",
    title="물리 실험 데이터 분석"
):
    """
    단일 실험 데이터 피팅 + 선택적 사용자 정의 이론 곡선 오버레이 및 오차 분석 엔진
    """
    x = np.array(x_data, dtype=float)
    y = np.array(y_data, dtype=float)

    x_line, y_line, main_param, eq_str, r_squared = _fit_single_series(x, y, model_type)

    param_error_rate = None
    if theory_param is not None and theory_param != 0 and main_param is not None:
        param_error_rate = abs((main_param - theory_param) / theory_param) * 100

    y_theory_line = None
    point_mae = None
    point_mape = None
    if theory_expr and theory_expr.strip():
        y_theory_line = eval_theory_expr(theory_expr, x_line)
        y_theory_pts = eval_theory_expr(theory_expr, x)
        point_mae = float(np.mean(np.abs(y - y_theory_pts)))
        non_zero = y_theory_pts != 0
        if np.any(non_zero):
            point_mape = float(np.mean(np.abs((y[non_zero] - y_theory_pts[non_zero]) / y_theory_pts[non_zero])) * 100)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x, y, color='#1f77b4', s=55, label='측정 데이터 (Measured)', zorder=5)
    ax.plot(x_line, y_line, 'r--', linewidth=2, label=f'실험 피팅: {eq_str}')

    if y_theory_line is not None:
        ax.plot(x_line, y_theory_line, color='#2ca02c', linestyle='-', linewidth=2.2, alpha=0.85,
                label=f'이론 그래프: y = {theory_expr.strip()}')

    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel(x_label, fontsize=11)
    ax.set_ylabel(y_label, fontsize=11)
    ax.grid(True, linestyle=':', alpha=0.7)
    ax.legend()

    return {
        "eq_str": eq_str,
        "main_param": main_param,
        "r_squared": r_squared,
        "param_error_rate": param_error_rate,
        "point_mae": point_mae,
        "point_mape": point_mape,
        "fig": fig
    }


def analyze_multi_datasets(
    datasets: list[dict],
    model_type="linear",
    show_fit=True,
    x_label="X 축",
    y_label="Y 축",
    title="다중 조건 실험 비교 분석"
):
    """
    여러 개의 데이터셋([{"name": "조건 A", "x": ..., "y": ...}, ...])을
    하나의 그래프에 색상별로 오버레이하고 각 시리즈의 피팅 요약표를 반환합니다.
    """
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    summary_rows = []

    for idx, ds in enumerate(datasets):
        name = ds["name"]
        x = np.array(ds["x"], dtype=float)
        y = np.array(ds["y"], dtype=float)
        color = SERIES_COLORS[idx % len(SERIES_COLORS)]
        marker = SERIES_MARKERS[idx % len(SERIES_MARKERS)]

        ax.scatter(x, y, color=color, marker=marker, s=55, label=f"{name} (측정)", zorder=5)

        if show_fit:
            x_line, y_line, main_param, eq_str, r_squared = _fit_single_series(x, y, model_type)
            ax.plot(x_line, y_line, color=color, linestyle="--", linewidth=1.8, alpha=0.85,
                    label=f"{name} 피팅: {eq_str}")
            summary_rows.append({
                "데이터셋": name,
                "데이터 수": len(x),
                "피팅 방정식": eq_str,
                "핵심 계수": round(main_param, 4),
                "결정계수 (R²)": round(r_squared, 4),
            })
        else:
            ax.plot(x, y, color=color, linestyle="-", linewidth=1.5, alpha=0.7)
            summary_rows.append({
                "데이터셋": name,
                "데이터 수": len(x),
                "피팅 방정식": "피팅 미적용",
                "핵심 계수": None,
                "결정계수 (R²)": None,
            })

    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel(x_label, fontsize=11)
    ax.set_ylabel(y_label, fontsize=11)
    ax.grid(True, linestyle=':', alpha=0.7)
    ax.legend(fontsize=9)

    return {
        "summary_rows": summary_rows,
        "fig": fig,
    }
