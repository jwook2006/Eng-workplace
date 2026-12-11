import platform
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import rfft, rfftfreq
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks, TransferFunction, bode, tf2zpk

system_name = platform.system()
if system_name == "Windows":
    plt.rc("font", family="Malgun Gothic")
elif system_name == "Darwin":
    plt.rc("font", family="AppleGothic")
else:  # Linux (Streamlit Community Cloud 등)
    plt.rc("font", family="NanumGothic")
plt.rcParams["axes.unicode_minus"] = False

SAFE_SIM_ENV = {
    "__builtins__": None,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "sign": np.sign,
    "pi": np.pi,
    "e": np.e,
}


# =========================================================
# 1. FFT 주파수 스펙트럼 분석 엔진
# =========================================================
def analyze_fft_signal(time_arr, signal_arr, title="신호 파형 및 주파수 스펙트럼 (FFT)", top_k=3):
    t = np.array(time_arr, dtype=float)
    y = np.array(signal_arr, dtype=float)

    if len(t) < 8:
        raise ValueError("FFT 분석을 위해서는 최소 8개 이상의 샘플 데이터가 필요합니다.")

    dt_arr = np.diff(t)
    dt = float(np.mean(dt_arr))
    if dt <= 0:
        raise ValueError("시간(t) 데이터는 오름차순으로 증가해야 합니다.")

    fs = 1.0 / dt
    n = len(y)

    y_ac = y - np.mean(y)
    yf = rfft(y_ac)
    xf = rfftfreq(n, d=dt)
    amp = (2.0 / n) * np.abs(yf)

    peaks, _ = find_peaks(amp, height=np.max(amp) * 0.05 if np.max(amp) > 0 else 0)
    sorted_peaks = sorted(peaks, key=lambda idx: amp[idx], reverse=True)[:top_k]

    peak_list = [
        {
            "순위": rank + 1,
            "주파수 (Hz)": round(float(xf[p]), 3),
            "진폭 (Amplitude)": round(float(amp[p]), 4),
            "주기 (s)": round(1.0 / float(xf[p]), 5) if xf[p] > 0 else None,
        }
        for rank, p in enumerate(sorted_peaks)
    ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 6.2), dpi=120)
    plt.subplots_adjust(hspace=0.38)

    ax1.plot(t, y, color="#1f77b4", linewidth=1.3)
    ax1.set_title(f"{title} — 시간 영역 파형 (Time Domain)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("시간 t (s)")
    ax1.set_ylabel("신호 진폭")
    ax1.grid(True, linestyle=":", alpha=0.7)

    ax2.plot(xf, amp, color="#d62728", linewidth=1.5)
    for p in sorted_peaks:
        ax2.scatter([xf[p]], [amp[p]], color="#111", zorder=5, s=35)
        ax2.annotate(
            f"{xf[p]:.1f} Hz",
            xy=(xf[p], amp[p]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
        )

    ax2.set_title("주파수 스펙트럼 (Single-Sided Amplitude Spectrum)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("주파수 f (Hz)")
    ax2.set_ylabel("진폭 |Y(f)|")
    ax2.set_xlim(0, fs / 2.0)
    ax2.grid(True, linestyle=":", alpha=0.7)

    return {
        "fs": fs,
        "nyquist": fs / 2.0,
        "peaks": peak_list,
        "fig": fig,
    }


# =========================================================
# 2. PID 폐루프 제어 & 블록 시뮬레이션 엔진
# =========================================================
def _generate_reference(t: float, ref_type: str, amp: float, freq: float, step_time: float = 0.2) -> float:
    if ref_type == "계단 입력 (Step)":
        return amp if t >= step_time else 0.0
    elif ref_type == "사각파 (Square Pulse)":
        if t < step_time:
            return 0.0
        return amp if np.sin(2.0 * np.pi * freq * (t - step_time)) >= 0 else 0.0
    elif ref_type == "정현파 (Sine Tracking)":
        return amp * np.sin(2.0 * np.pi * freq * t)
    elif ref_type == "경사 입력 (Ramp)":
        return amp * max(0.0, t - step_time)
    return amp


def _compute_step_metrics(t_arr: np.ndarray, y_arr: np.ndarray, r_arr: np.ndarray, step_time: float = 0.2) -> dict:
    """
    계단 입력(Step) 기준 과도 응답 및 정상상태 성능 지표를 산출합니다.
    """
    mask = t_arr >= step_time
    t_s = t_arr[mask] - step_time
    y_s = y_arr[mask]
    target = float(r_arr[-1])

    if len(t_s) < 5 or abs(target) < 1e-9:
        return {"overshoot": None, "rise_time": None, "settling_time": None, "ss_error": None}

    y_init = float(y_s[0])
    delta_r = target - y_init
    if abs(delta_r) < 1e-9:
        return {"overshoot": 0.0, "rise_time": 0.0, "settling_time": 0.0, "ss_error": 0.0}

    norm_y = (y_s - y_init) / delta_r

    # 최대 오버슈트 (%)
    peak_val = float(np.max(norm_y))
    overshoot = max(0.0, (peak_val - 1.0) * 100.0)

    # 상승시간 (10% -> 90%)
    idx_10 = np.where(norm_y >= 0.1)[0]
    idx_90 = np.where(norm_y >= 0.9)[0]
    rise_time = float(t_s[idx_90[0]] - t_s[idx_10[0]]) if (len(idx_10) > 0 and len(idx_90) > 0 and idx_90[0] >= idx_10[0]) else None

    # 정착시간 (±2% 밴드 진입 후 이탈하지 않는 최초 시점)
    outside = np.where(np.abs(norm_y - 1.0) > 0.02)[0]
    if len(outside) == 0:
        settling_time = 0.0
    elif outside[-1] < len(t_s) - 1:
        settling_time = float(t_s[outside[-1] + 1])
    else:
        settling_time = None  # 시뮬레이션 시간 내 미정착

    ss_error = float(abs(target - y_s[-1]))
    return {
        "overshoot": round(overshoot, 2),
        "rise_time": round(rise_time, 4) if rise_time is not None else None,
        "settling_time": round(settling_time, 4) if settling_time is not None else None,
        "ss_error": round(ss_error, 4),
    }


def simulate_pid_closed_loop(
    plant_type: str,
    plant_params: dict,
    kp: float,
    ki: float,
    kd: float,
    ref_type: str = "계단 입력 (Step)",
    ref_amp: float = 1.0,
    ref_freq: float = 0.5,
    u_limit: float = 50.0,
    disturbance: float = 0.0,
    t_max: float = 8.0,
    open_loop: bool = False,
):
    """
    표준 폐루프 피드백 제어 블록(Reference -> PID -> Actuator Saturation -> Plant -> Feedback) 시뮬레이터.
    고정 스텝 RK4 적분을 사용하여 불연속 입력(Step/Pulse)과 미분항(D), Anti-windup을 안정적으로 해석합니다.
    """
    dt = min(0.005, t_max / 1500.0)
    n_steps = int(np.ceil(t_max / dt)) + 1
    t_arr = np.linspace(0.0, t_max, n_steps)
    dt = float(t_arr[1] - t_arr[0])

    # 플랜트 차수 및 상태 초기화
    if plant_type == "1차 지연 시스템 (1st-Order Lag)":
        # tau * dy/dt + y = K * u
        tau = max(1e-4, float(plant_params.get("tau", 1.0)))
        k_dc = float(plant_params.get("K", 1.0))

        def plant_deriv(t, x, u_eff):
            return np.array([(k_dc * u_eff - x[0]) / tau])

        def plant_output(x):
            return float(x[0])

        x_state = np.array([0.0])

    elif plant_type == "2차 진동계 / RLC (2nd-Order)":
        # m * y'' + c * y' + k * y = u_eff
        m = max(1e-4, float(plant_params.get("m", 1.0)))
        c = float(plant_params.get("c", 0.8))
        k = max(1e-4, float(plant_params.get("k", 4.0)))

        def plant_deriv(t, x, u_eff):
            return np.array([x[1], (u_eff - c * x[1] - k * x[0]) / m])

        def plant_output(x):
            return float(x[0])

        x_state = np.array([0.0, 0.0])

    elif plant_type == "DC 모터 각위치 제어 (Integrator + Lag)":
        # J * theta'' + b * theta' = Kt * u  -> G(s) = Kt / (s * (J*s + b))
        j_m = max(1e-4, float(plant_params.get("J", 0.05)))
        b_m = float(plant_params.get("b", 0.1))
        kt = float(plant_params.get("Kt", 1.0))

        def plant_deriv(t, x, u_eff):
            return np.array([x[1], (kt * u_eff - b_m * x[1]) / j_m])

        def plant_output(x):
            return float(x[0])

        x_state = np.array([0.0, 0.0])

    elif plant_type == "비선형 도립진자 (Nonlinear Pendulum)":
        # m*L^2 * theta'' + b * theta' + m*g*L*sin(theta) = u_eff
        m = max(1e-4, float(plant_params.get("m", 0.5)))
        length = max(1e-4, float(plant_params.get("L", 1.0)))
        b_d = float(plant_params.get("b", 0.2))
        g = 9.81
        inertia = m * (length ** 2)

        def plant_deriv(t, x, u_eff):
            return np.array([x[1], (u_eff - b_d * x[1] - m * g * length * np.sin(x[0])) / inertia])

        def plant_output(x):
            return float(x[0])

        x_state = np.array([0.0, 0.0])

    else:  # 사용자 정의 2차 전달함수 G(s) = b0 / (a2*s^2 + a1*s + a0)
        a2 = float(plant_params.get("a2", 1.0))
        a1 = float(plant_params.get("a1", 2.0))
        a0 = float(plant_params.get("a0", 5.0))
        b0 = float(plant_params.get("b0", 5.0))
        if abs(a2) < 1e-8:
            raise ValueError("최고차항 계수 a2는 0이 될 수 없습니다.")

        def plant_deriv(t, x, u_eff):
            return np.array([x[1], (b0 * u_eff - a1 * x[1] - a0 * x[0]) / a2])

        def plant_output(x):
            return float(x[0])

        x_state = np.array([0.0, 0.0])

    r_arr = np.zeros(n_steps)
    y_arr = np.zeros(n_steps)
    u_arr = np.zeros(n_steps)
    e_arr = np.zeros(n_steps)

    integral_err = 0.0
    integral_limit = u_limit / max(abs(ki), 1e-12)
    prev_y = plant_output(x_state)
    step_t = 0.2 if ref_type != "정현파 (Sine Tracking)" else 0.0

    for idx, t in enumerate(t_arr):
        r_val = _generate_reference(t, ref_type, ref_amp, ref_freq, step_time=step_t)
        y_val = plant_output(x_state)
        err = r_val - y_val

        if open_loop:
            u_raw = r_val
        else:
            # Derivative-on-Measurement (목표값 급변 시 미분 킥 방지)
            dy_dt = (y_val - prev_y) / dt if idx > 0 else 0.0
            u_unsat = kp * err + ki * integral_err - kd * dy_dt
            u_raw = float(np.clip(u_unsat, -u_limit, u_limit))

            # Anti-windup (클램핑 방식: 포화 상태가 아니고 오차 방향이 포화를 가중시키지 않을 때만 적분)
            if abs(u_unsat) < u_limit or (u_unsat * err < 0):
                integral_err = float(np.clip(
                    integral_err + err * dt,
                    -integral_limit,
                    integral_limit,
                ))
        # 외란은 시뮬레이션 절반 시점 이후 인가
        d_val = disturbance if t >= (t_max * 0.5) else 0.0
        u_eff = u_raw + d_val

        r_arr[idx] = r_val
        y_arr[idx] = y_val
        u_arr[idx] = u_raw
        e_arr[idx] = err
        prev_y = y_val

        if idx < n_steps - 1:
            k1 = plant_deriv(t, x_state, u_eff)
            k2 = plant_deriv(t + 0.5 * dt, x_state + 0.5 * dt * k1, u_eff)
            k3 = plant_deriv(t + 0.5 * dt, x_state + 0.5 * dt * k2, u_eff)
            k4 = plant_deriv(t + dt, x_state + dt * k3, u_eff)
            x_state = x_state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if not np.all(np.isfinite(x_state)):
                raise RuntimeError("시뮬레이션 상태가 발산했습니다. Kp, Ki, Kd 또는 시뮬레이션 조건을 낮춰 주세요.")

    metrics = _compute_step_metrics(t_arr, y_arr, r_arr, step_time=step_t) if ref_type == "계단 입력 (Step)" else {
        "overshoot": None,
        "rise_time": None,
        "settling_time": None,
        "ss_error": round(float(np.mean(np.abs(e_arr[-max(10, n_steps // 10):]))), 4),
    }

    # 2단 Scope 플롯 (상단: Reference vs Output y(t), 하단: Control Effort u(t) & Error e(t))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.8, 6.2), dpi=120, sharex=True)
    plt.subplots_adjust(hspace=0.28)

    mode_tag = "개루프 (Open-Loop)" if open_loop else f"폐루프 PID (Kp={kp}, Ki={ki}, Kd={kd})"
    ax1.plot(t_arr, r_arr, color="#2ca02c", linestyle="--", linewidth=1.8, label="목표값 r(t) (Reference)")
    ax1.plot(t_arr, y_arr, color="#1f77b4", linewidth=2.2, label="플랜트 출력 y(t) (Output)")
    if disturbance != 0:
        ax1.axvline(t_max * 0.5, color="#9467bd", linestyle=":", linewidth=1.3, label=f"외란 인가 (d={disturbance})")
    ax1.set_title(f"Scope 1: 시스템 출력 추종 응답 — {mode_tag}", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("신호 크기")
    ax1.grid(True, linestyle=":", alpha=0.7)
    ax1.legend(loc="best")

    ax2.plot(t_arr, u_arr, color="#d62728", linewidth=1.7, label="제어 입력 u(t) (Controller Output)")
    ax2.plot(t_arr, e_arr, color="#7f7f7f", linestyle="-.", linewidth=1.3, label="추종 오차 e(t) = r - y")
    if not open_loop:
        ax2.axhline(u_limit, color="#ff7f0e", linestyle=":", linewidth=1.1, label=f"포화 한계 (±{u_limit})")
        ax2.axhline(-u_limit, color="#ff7f0e", linestyle=":", linewidth=1.1)
    ax2.set_title("Scope 2: 제어기 출력(Actuator) 및 오차 파형", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("시간 t (s)")
    ax2.set_ylabel("제어량 / 오차")
    ax2.grid(True, linestyle=":", alpha=0.7)
    ax2.legend(loc="best")

    return {
        "t": t_arr,
        "r": r_arr,
        "y": y_arr,
        "u": u_arr,
        "e": e_arr,
        "metrics": metrics,
        "fig": fig,
    }


# =========================================================
# 3. 전달함수 주파수 응답(Bode) 및 Pole-Zero 안정도 해석 엔진
# =========================================================
def analyze_transfer_function(num: list[float], den: list[float], w_min_exp: float = -1.0, w_max_exp: float = 3.0):
    """
    전달함수 G(s) = N(s)/D(s)의 계수 리스트를 받아
    1) Bode 크기(dB) 및 위상(deg) 선도
    2) S-평면 극점(Pole) 및 영점(Zero) 분포도
    3) 안정성 판별 및 이득/위상 여유(GM, PM) 근사 계산
    을 반환합니다.
    """
    # 앞자리 0 제거
    num_clean = list(np.trim_zeros(num, "f")) or [0.0]
    den_clean = list(np.trim_zeros(den, "f"))

    if not np.all(np.isfinite(num_clean + den_clean)):
        raise ValueError("분자와 분모 계수는 모두 유한한 숫자여야 합니다.")

    if not den_clean or all(abs(c) < 1e-12 for c in den_clean):
        raise ValueError("분모 다항식 계수가 모두 0일 수 없습니다.")
    sys = TransferFunction(num_clean, den_clean)
    zeros, poles, gain = tf2zpk(num_clean, den_clean)

    # 안정성 판별 (모든 극점의 실수부가 음수인지 확인)
    if len(poles) == 0:
        stability = "정적 이득 시스템 (극점 없음)"
        is_stable = True
    elif np.all(np.real(poles) < -1e-7):
        stability = "안정 (BIBO Stable — 모든 극점이 좌반평면 위치)"
        is_stable = True
    elif np.any(np.real(poles) > 1e-7):
        stability = "불안정 (Unstable — 우반평면 극점 존재)"
        is_stable = False
    else:
        stability = "임계 안정 (Marginally Stable — 허수축 극점 존재)"
        is_stable = False

    w = np.logspace(w_min_exp, w_max_exp, 600)
    w, mag, phase = bode(sys, w=w)

    # 이득 교차 주파수(0 dB) 및 위상 여유(PM) 근사 산출
    gm_db, pm_deg, w_gc, w_pc = None, None, None, None
    sign_mag = np.where(np.diff(np.sign(mag)))[0]
    if len(sign_mag) > 0:
        idx = sign_mag[0]
        w_gc = float(w[idx])
        pm_deg = float(180.0 + phase[idx])

    # 위상 교차 주파수(-180 deg) 및 이득 여유(GM) 근사 산출
    phase_shifted = phase + 180.0
    sign_ph = np.where(np.diff(np.sign(phase_shifted)))[0]
    if len(sign_ph) > 0:
        idx_p = sign_ph[0]
        w_pc = float(w[idx_p])
        gm_db = float(-mag[idx_p])

    # 시각화: 좌측(Bode Magnitude & Phase 2단), 우측(S-plane Pole-Zero Map)
    fig = plt.figure(figsize=(10.2, 5.6), dpi=120)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], hspace=0.35, wspace=0.28)
    ax_mag = fig.add_subplot(gs[0, 0])
    ax_ph = fig.add_subplot(gs[1, 0], sharex=ax_mag)
    ax_pz = fig.add_subplot(gs[:, 1])

    ax_mag.semilogx(w, mag, color="#1f77b4", linewidth=2)
    ax_mag.axhline(0, color="#666", linestyle="--", linewidth=1)
    if w_gc is not None:
        ax_mag.scatter([w_gc], [0], color="#d62728", zorder=5)
    ax_mag.set_title("보데 크기 선도 (Bode Magnitude)", fontsize=11, fontweight="bold")
    ax_mag.set_ylabel("크기 (dB)")
    ax_mag.grid(True, which="both", linestyle=":", alpha=0.7)

    ax_ph.semilogx(w, phase, color="#ff7f0e", linewidth=2)
    ax_ph.axhline(-180, color="#666", linestyle="--", linewidth=1)
    if w_gc is not None and pm_deg is not None:
        ax_ph.annotate(f"PM = {pm_deg:.1f}°", xy=(w_gc, pm_deg - 180.0), xytext=(8, 8),
                       textcoords="offset points", fontsize=8.5, fontweight="bold", color="#d62728")
    ax_ph.set_title("보데 위상 선도 (Bode Phase)", fontsize=11, fontweight="bold")
    ax_ph.set_xlabel("각주파수 ω (rad/s)")
    ax_ph.set_ylabel("위상 (deg)")
    ax_ph.grid(True, which="both", linestyle=":", alpha=0.7)

    # S-평면 Pole-Zero 플롯
    ax_pz.axvline(0, color="#333", linewidth=1.1)
    ax_pz.axhline(0, color="#333", linewidth=1.1)
    if len(poles) > 0:
        ax_pz.scatter(np.real(poles), np.imag(poles), marker="x", s=90, linewidths=2.2, color="#d62728", label="극점 (Poles)")
    if len(zeros) > 0:
        ax_pz.scatter(np.real(zeros), np.imag(zeros), marker="o", s=85, facecolors="none", edgecolors="#1f77b4", linewidths=2, label="영점 (Zeros)")

    all_pts = np.concatenate([poles, zeros]) if (len(poles) + len(zeros)) > 0 else np.array([0.0])
    max_r = max(1.5, float(np.max(np.abs(np.real(all_pts)))) * 1.35)
    max_i = max(1.5, float(np.max(np.abs(np.imag(all_pts)))) * 1.35)
    ax_pz.set_xlim(-max_r, max_r)
    ax_pz.set_ylim(-max_i, max_i)
    ax_pz.axvspan(0, max_r, color="#ffcccc", alpha=0.22, label="불안정 영역 (Re > 0)")
    ax_pz.set_title("S-평면 극점 · 영점 배치도 (Pole-Zero Map)", fontsize=11, fontweight="bold")
    ax_pz.set_xlabel("실수부 Re(s)")
    ax_pz.set_ylabel("허수부 Im(s)")
    ax_pz.grid(True, linestyle=":", alpha=0.7)
    ax_pz.legend(loc="best", fontsize=8.5)

    pole_strs = [f"{p.real:.3f}{p.imag:+.3f}j" if abs(p.imag) > 1e-6 else f"{p.real:.3f}" for p in poles]
    zero_strs = [f"{z.real:.3f}{z.imag:+.3f}j" if abs(z.imag) > 1e-6 else f"{z.real:.3f}" for z in zeros]

    return {
        "stability": stability,
        "is_stable": is_stable,
        "poles": pole_strs,
        "zeros": zero_strs,
        "gm_db": round(gm_db, 2) if gm_db is not None else None,
        "pm_deg": round(pm_deg, 2) if pm_deg is not None else None,
        "w_gc": round(w_gc, 3) if w_gc is not None else None,
        "fig": fig,
    }


# =========================================================
# 4. 다변수 비선형 상태공간 (State-Space) ODE 해석 엔진
# =========================================================
def simulate_state_space_ode(
    var_names: list[str],
    deriv_exprs: list[str],
    init_vals: list[float],
    param_dict: dict[str, float],
    t_max: float = 10.0,
    phase_x_idx: int = 0,
    phase_y_idx: int = 1,
    title: str = "다변수 상태공간 동적 시스템 시뮬레이션",
):
    """
    임의 차원의 비선형 연립 상미분방정식 dx_i/dt = f_i(t, x_1, ..., x_n)을 수치 적분합니다.
    """
    n_dim = len(var_names)
    if n_dim == 0 or n_dim != len(deriv_exprs) or n_dim != len(init_vals):
        raise ValueError("상태변수 이름, 미분방정식, 초기값의 개수가 일치해야 합니다.")

    clean_exprs = [expr.strip().replace("^", "**") for expr in deriv_exprs]
    if any(not e for e in clean_exprs):
        raise ValueError("모든 상태변수의 미분방정식(dx/dt)을 입력해 주세요.")

    def rhs(t, state):
        local_env = dict(SAFE_SIM_ENV)
        local_env.update(param_dict)
        local_env["t"] = t
        for i, vname in enumerate(var_names):
            local_env[vname] = state[i]

        dxdt = []
        for expr in clean_exprs:
            val = eval(expr, {"__builtins__": None}, local_env)
            dxdt.append(float(val))
        return dxdt

    t_eval = np.linspace(0.0, t_max, 800)
    sol = solve_ivp(rhs, (0.0, t_max), init_vals, t_eval=t_eval, method="RK45", rtol=1e-6, atol=1e-8)

    if not sol.success:
        raise RuntimeError(f"수치 적분 수렴 실패: {sol.message}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.4), dpi=120)
    plt.subplots_adjust(wspace=0.28)

    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
    for i, vname in enumerate(var_names):
        ax1.plot(sol.t, sol.y[i], color=colors[i % len(colors)], linewidth=1.8, label=f"{vname}(t)")

    ax1.set_title(f"{title} — 상태변수 시간 응답", fontsize=11, fontweight="bold")
    ax1.set_xlabel("시간 t (s)")
    ax1.set_ylabel("상태 크기")
    ax1.grid(True, linestyle=":", alpha=0.7)
    ax1.legend(loc="best")

    if n_dim >= 2:
        ix = min(phase_x_idx, n_dim - 1)
        iy = min(phase_y_idx, n_dim - 1)
        ax2.plot(sol.y[ix], sol.y[iy], color="#2ca02c", linewidth=1.6)
        ax2.scatter([init_vals[ix]], [init_vals[iy]], color="#d62728", s=45, zorder=5, label="초기점 (t=0)")
        ax2.set_title(f"위상 궤적 ({var_names[ix]} vs {var_names[iy]})", fontsize=11, fontweight="bold")
        ax2.set_xlabel(var_names[ix])
        ax2.set_ylabel(var_names[iy])
        ax2.grid(True, linestyle=":", alpha=0.7)
        ax2.legend(loc="best")
    else:
        ax2.plot(sol.t, np.gradient(sol.y[0], sol.t), color="#ff7f0e", linewidth=1.8)
        ax2.set_title(f"변화율 d({var_names[0]})/dt", fontsize=11, fontweight="bold")
        ax2.set_xlabel("시간 t (s)")
        ax2.grid(True, linestyle=":", alpha=0.7)

    return {
        "t": sol.t,
        "y": sol.y,
        "var_names": var_names,
        "fig": fig,
    }
