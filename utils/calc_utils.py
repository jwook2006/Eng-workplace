import math
import numpy as np
import sympy as sp

# 공학 단위 변환 테이블 (각 카테고리의 첫 번째 단위가 기준 단위(SI))
UNIT_FACTORS = {
    "길이 (Length)": {
        "m": 1.0,
        "mm": 1e-3,
        "cm": 1e-2,
        "km": 1e3,
        "in (인치)": 0.0254,
        "ft (피트)": 0.3048,
        "yd (야드)": 0.9144,
        "mile (마일)": 1609.344,
    },
    "질량 (Mass)": {
        "kg": 1.0,
        "mg": 1e-6,
        "g": 1e-3,
        "ton (메트릭 톤)": 1e3,
        "oz (온스)": 0.028349523125,
        "lb (파운드)": 0.45359237,
    },
    "압력 (Pressure)": {
        "Pa": 1.0,
        "kPa": 1e3,
        "MPa": 1e6,
        "bar": 1e5,
        "atm (기압)": 101325.0,
        "mmHg (Torr)": 133.3223684,
        "psi": 6894.757293,
    },
    "에너지 / 일 (Energy)": {
        "J": 1.0,
        "kJ": 1e3,
        "MJ": 1e6,
        "cal": 4.184,
        "kcal": 4184.0,
        "Wh": 3600.0,
        "kWh": 3.6e6,
        "eV (전자볼트)": 1.602176634e-19,
        "BTU": 1055.05585,
    },
    "힘 (Force)": {
        "N": 1.0,
        "kN": 1e3,
        "dyn (다인)": 1e-5,
        "kgf (중량킬로그램)": 9.80665,
        "lbf (파운드힘)": 4.448221615,
    },
    "각도 (Angle)": {
        "rad (라디안)": 1.0,
        "deg (도, °)": math.pi / 180.0,
        "rpm (회전/분 -> rad/s 환산용)": 2 * math.pi / 60.0,
    },
}

TEMPERATURE_UNITS = ["°C (섭씨)", "K (절대온도)", "°F (화씨)"]


def convert_unit(value: float, category: str, from_unit: str, to_unit: str) -> float:
    """
    공학 단위 변환 함수 (온도 및 일반 비례 단위 모두 지원)
    """
    if from_unit == to_unit:
        return float(value)

    if category == "온도 (Temperature)":
        # 먼저 섭씨(°C)로 변환
        if from_unit == "°C (섭씨)":
            celsius = value
        elif from_unit == "K (절대온도)":
            celsius = value - 273.15
        elif from_unit == "°F (화씨)":
            celsius = (value - 32.0) * 5.0 / 9.0
        else:
            raise ValueError(f"지원하지 않는 온도 단위입니다: {from_unit}")

        # 섭씨(°C)에서 목표 단위로 변환
        if to_unit == "°C (섭씨)":
            return float(celsius)
        elif to_unit == "K (절대온도)":
            return float(celsius + 273.15)
        elif to_unit == "°F (화씨)":
            return float(celsius * 9.0 / 5.0 + 32.0)
        else:
            raise ValueError(f"지원하지 않는 온도 단위입니다: {to_unit}")

    factors = UNIT_FACTORS.get(category)
    if not factors or from_unit not in factors or to_unit not in factors:
        raise ValueError("지원하지 않는 단위 카테고리 또는 단위입니다.")

    base_value = value * factors[from_unit]
    return float(base_value / factors[to_unit])


def round_sig_figs(value: float, sig_figs: int) -> str:
    """
    지정한 유효숫자(sig_figs) 자릿수에 맞춰 반올림한 문자열을 반환합니다.
    (일반 표기 및 지수 표기 모두 지원)
    """
    if sig_figs < 1:
        raise ValueError("유효숫자 자릿수는 1 이상이어야 합니다.")
    if value == 0:
        return "0" if sig_figs == 1 else f"0.{'0' * (sig_figs - 1)}"

    magnitude = math.floor(math.log10(abs(value)))
    rounded_val = round(value, sig_figs - 1 - magnitude)

    # 매우 크거나 작은 수는 과학적 표기법(지수 표기)으로 깔끔하게 반환
    if magnitude >= sig_figs or magnitude < -3:
        return f"{rounded_val:.{sig_figs - 1}e}"

    decimal_places = max(0, sig_figs - 1 - magnitude)
    return f"{rounded_val:.{decimal_places}f}"


def analyze_repeated_measurements(data, theory_val=None) -> dict:
    """
    반복 측정 데이터의 기초 통계량(표본 평균, 표본 표준편차, 표준오차, 상대 오차율)을 계산합니다.
    """
    arr = np.array(data, dtype=float)
    arr = arr[~np.isnan(arr)]

    n = len(arr)
    if n == 0:
        raise ValueError("유효한 측정 데이터가 없습니다.")

    mean_val = float(np.mean(arr))
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))

    # 물리 실험에서는 표본 표준편차(ddof=1) 및 표준오차(SE = s / sqrt(n))를 표준으로 사용
    if n >= 2:
        std_val = float(np.std(arr, ddof=1))
        se_val = float(std_val / math.sqrt(n))
    else:
        std_val = 0.0
        se_val = 0.0

    rel_std_percent = (std_val / abs(mean_val) * 100.0) if mean_val != 0 else None

    error_rate = None
    if theory_val is not None and theory_val != 0:
        error_rate = float(abs((mean_val - theory_val) / theory_val) * 100.0)

    return {
        "count": n,
        "mean": mean_val,
        "std": std_val,
        "se": se_val,
        "min": min_val,
        "max": max_val,
        "rel_std_percent": rel_std_percent,
        "error_rate": error_rate,
    }
def _finite_real(value, label: str) -> float:
    """SymPy 계산 결과가 유한한 실수인지 확인하고 float로 변환합니다."""
    numeric = sp.N(value)
    if numeric.is_real is not True or numeric.is_finite is not True:
        raise ValueError(f"{label}이(가) 유한한 실수가 아닙니다. 0으로 나누었거나 정의역을 벗어났는지 확인해 주세요.")
    return float(numeric)


def propagate_error(expr_str: str, variables: dict) -> dict:
    """
    간접 측정 수식(expr_str)과 각 변수의 (측정값, 불확도) 딕셔너리를 받아
    편미분 기반 오차 전파(표준 불확도)를 계산합니다.
    """
    clean_expr = expr_str.strip().replace("^", "**")
    if not clean_expr:
        raise ValueError("수식을 입력해 주세요.")
    if not variables:
        raise ValueError("최소 1개 이상의 변수가 필요합니다.")

    sym_map = {name: sp.Symbol(name) for name in variables}
    local_dict = {
        **sym_map,
        "pi": sp.pi,
        "e": sp.E,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "exp": sp.exp,
        "log": sp.log,
        "sqrt": sp.sqrt,
    }

    expr = sp.sympify(clean_expr, locals=local_dict)
    subs_val = {sym_map[k]: float(v[0]) for k, v in variables.items()}

    # 기존: nominal_val = float(expr.evalf(subs=subs_val))
    nominal_val = _finite_real(expr.evalf(subs=subs_val), "계산 결과")

    variance_sum = 0.0
    contributions = []

    for name, (val, err) in variables.items():
        sym = sym_map[name]
        partial_expr = sp.diff(expr, sym)

        # 기존: partial_val = float(partial_expr.evalf(subs=subs_val))
        partial_val = _finite_real(
            partial_expr.evalf(subs=subs_val),
            f"{name}에 대한 편미분 값",
        )

        err_val = float(err)
        if not math.isfinite(err_val) or err_val < 0:
            raise ValueError(f"{name}의 불확도는 0 이상의 유한한 숫자여야 합니다.")

        term = partial_val * err_val
        if not math.isfinite(term):
            raise ValueError("오차 기여분이 유한한 값이 아닙니다. 입력값과 수식을 확인해 주세요.")

        term_sq = term**2
        variance_sum += term_sq
        contributions.append({
            "변수": name,
            "편미분 식": str(partial_expr),
            "편미분 값": partial_val,
            "오차 기여분 (Δf_i)": abs(term),
            "기여 비중 (%)": 0.0,
            "_sq": term_sq,
        })

    total_err = math.sqrt(variance_sum)
    rel_err_percent = (total_err / abs(nominal_val) * 100.0) if nominal_val != 0 else None

    for item in contributions:
        item["기여 비중 (%)"] = (item["_sq"] / variance_sum * 100.0) if variance_sum > 0 else 0.0
        del item["_sq"]

    return {
        "nominal": nominal_val,
        "uncertainty": total_err,
        "rel_error_percent": rel_err_percent,
        "contributions": contributions,
    }
def propagate_error(expr_str: str, variables: dict) -> dict:
    """
    간접 측정 수식(expr_str)과 각 변수의 (측정값, 불확도) 딕셔너리를 받아
    편미분 기반 오차 전파(표준 불확도)를 계산합니다.
    variables 예시: {"L": (1.0, 0.005), "T": (2.01, 0.02)}
    """
    clean_expr = expr_str.strip().replace("^", "**")
    if not clean_expr:
        raise ValueError("수식을 입력해 주세요.")
    if not variables:
        raise ValueError("최소 1개 이상의 변수가 필요합니다.")

    sym_map = {name: sp.Symbol(name) for name in variables}
    local_dict = {
        **sym_map,
        "pi": sp.pi,
        "e": sp.E,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "exp": sp.exp,
        "log": sp.log,
        "sqrt": sp.sqrt,
    }

    expr = sp.sympify(clean_expr, locals=local_dict)
    subs_val = {sym_map[k]: float(v[0]) for k, v in variables.items()}

    nominal_val = float(expr.evalf(subs=subs_val))

    variance_sum = 0.0
    contributions = []

    for name, (val, err) in variables.items():
        sym = sym_map[name]
        partial_expr = sp.diff(expr, sym)
        partial_val = float(partial_expr.evalf(subs=subs_val))
        term_sq = (partial_val * float(err)) ** 2
        variance_sum += term_sq
        contributions.append({
            "변수": name,
            "편미분 식": str(partial_expr),
            "편미분 값": partial_val,
            "오차 기여분 (Δf_i)": abs(partial_val * float(err)),
            "기여 비중 (%)": 0.0,  # 아래에서 일괄 계산
            "_sq": term_sq,
        })

    total_err = math.sqrt(variance_sum)
    rel_err_percent = (total_err / abs(nominal_val) * 100.0) if nominal_val != 0 else None

    for item in contributions:
        item["기여 비중 (%)"] = (item["_sq"] / variance_sum * 100.0) if variance_sum > 0 else 0.0
        del item["_sq"]

    return {
        "nominal": nominal_val,
        "uncertainty": total_err,
        "rel_error_percent": rel_err_percent,
        "contributions": contributions,
    }
