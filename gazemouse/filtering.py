"""Фильтрация и стабилизация координат взгляда.

Фильтры (все используют фактический интервал Δt между измерениями):

* :class:`EMAFilter` — экспоненциальное сглаживание с постоянной времени τ:
  ``α = 1 − exp(−Δt/τ)``;
* :class:`AdaptiveEMA` — τ линейно уменьшается от ``τ_slow`` к ``τ_fast`` при
  росте скорости от ``v_low`` до ``v_high`` (px/с);
* :class:`OneEuro2D` — One Euro Filter (Casiez, Roussel, Vogel, CHI 2012);
* :class:`Kalman2D` — фильтр Калмана, состояние ``s = [x, y, vx, vy]ᵀ``, модель
  постоянной скорости с непрерывным белым ускорением спектральной плотности
  ``q``: ``Q = q·[[Δt³/3, Δt²/2], [Δt²/2, Δt]]`` по каждой оси, ``R = σ²I``.

:class:`GazeStabilizer` объединяет фильтр с проверками: возраст измерения,
подавление одиночных выбросов (скачок подтверждается следующим отсчётом),
ограничение неправдоподобных положений, различение фиксации и саккады
(порог скорости I-VT), зона нечувствительности только при фиксации и сброс
после длительной потери данных.

Порядок: проверки → фильтр → зона нечувствительности. Сглаживание не
используется для «улучшения» результатов измерения точности: протокол
точности отдельно регистрирует сырой прогноз модели.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


class IdentityFilter:
    name = "none"

    def reset(self) -> None:
        pass

    def __call__(self, x: float, y: float, t: float) -> tuple[float, float]:
        return x, y


class EMAFilter:
    name = "ema"

    def __init__(self, tau_s: float = 0.12) -> None:
        self.tau = max(tau_s, 1e-4)
        self.reset()

    def reset(self) -> None:
        self.v: np.ndarray | None = None
        self.t: float | None = None

    def __call__(self, x, y, t):
        p = np.array([x, y], float)
        if self.v is None:
            self.v, self.t = p, t
            return x, y
        dt = max(t - self.t, 1e-4)
        self.t = t
        a = 1.0 - math.exp(-dt / self.tau)
        self.v = self.v + a * (p - self.v)
        return float(self.v[0]), float(self.v[1])


class AdaptiveEMA:
    name = "adaptive_ema"

    def __init__(self, tau_slow: float = 0.25, tau_fast: float = 0.03, v_low: float = 300.0,
                 v_high: float = 2500.0) -> None:
        self.tau_slow, self.tau_fast, self.v_low, self.v_high = tau_slow, tau_fast, v_low, v_high
        self.reset()

    def reset(self) -> None:
        self.v = None
        self.t = None
        self.prev = None
        self.speed = 0.0

    def __call__(self, x, y, t):
        p = np.array([x, y], float)
        if self.v is None:
            self.v, self.t, self.prev = p, t, p
            return x, y
        dt = max(t - self.t, 1e-4)
        self.t = t
        inst = float(np.hypot(*(p - self.prev))) / dt
        self.prev = p
        self.speed += (1.0 - math.exp(-dt / 0.05)) * (inst - self.speed)
        k = float(np.clip((self.speed - self.v_low) / max(self.v_high - self.v_low, 1e-6), 0.0, 1.0))
        tau = self.tau_slow + (self.tau_fast - self.tau_slow) * k
        a = 1.0 - math.exp(-dt / max(tau, 1e-4))
        self.v = self.v + a * (p - self.v)
        return float(self.v[0]), float(self.v[1])


class _LowPass:
    def __init__(self) -> None:
        self.y: float | None = None

    def __call__(self, x: float, alpha: float) -> float:
        self.y = x if self.y is None else alpha * x + (1.0 - alpha) * self.y
        return self.y


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0) -> None:
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x, self._dx = _LowPass(), _LowPass()
        self._t: float | None = None
        self._prev: float | None = None

    def __call__(self, x: float, t: float) -> float:
        if self._t is None:
            self._t, self._prev = t, x
            self._dx(0.0, 1.0)
            return self._x(x, 1.0)
        dt = max(t - self._t, 1e-4)
        self._t = t
        dx = (x - self._prev) / dt
        self._prev = x
        edx = self._dx(dx, _alpha(self.d_cutoff, dt))
        return self._x(x, _alpha(self.min_cutoff + self.beta * abs(edx), dt))


class OneEuro2D:
    name = "one_euro"

    def __init__(self, min_cutoff: float = 0.6, beta: float = 0.0015, d_cutoff: float = 1.0) -> None:
        self.fx = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self.fy = OneEuroFilter(min_cutoff, beta, d_cutoff)

    def reset(self) -> None:
        self.fx.reset()
        self.fy.reset()

    def __call__(self, x, y, t):
        return self.fx(x, t), self.fy(y, t)


class Kalman2D:
    name = "kalman"

    def __init__(self, q: float = 4.0e5, r_px: float = 45.0) -> None:
        self.q, self.r = q, r_px * r_px
        self.reset()

    def reset(self) -> None:
        self.x: np.ndarray | None = None
        self.P = np.diag([1e4, 1e4, 1e6, 1e6])
        self.t: float | None = None

    def __call__(self, mx, my, t):
        z = np.array([mx, my], float)
        if self.x is None:
            self.x = np.array([mx, my, 0.0, 0.0])
            self.t = t
            return float(mx), float(my)
        dt = max(t - self.t, 1e-4)
        self.t = t
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q11, q12, q22 = dt ** 3 / 3.0, dt ** 2 / 2.0, dt
        Q = self.q * np.array([[q11, 0, q12, 0], [0, q11, 0, q12], [q12, 0, q22, 0], [0, q12, 0, q22]])
        H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        R = np.eye(2) * self.r
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - H @ self.x)
        I_KH = np.eye(4) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T   # форма Джозефа — устойчива численно
        return float(self.x[0]), float(self.x[1])


def make_filter(fs):
    """Фильтр по настройкам :class:`~gazemouse.config.FilterSettings`."""
    m = fs.method
    if m == "ema":
        return EMAFilter(fs.ema_tau_ms / 1000)
    if m == "adaptive_ema":
        return AdaptiveEMA(fs.adaptive_tau_slow_ms / 1000, fs.adaptive_tau_fast_ms / 1000,
                           fs.adaptive_v_low, fs.adaptive_v_high)
    if m == "one_euro":
        return OneEuro2D(fs.one_euro_min_cutoff, fs.one_euro_beta, fs.one_euro_d_cutoff)
    if m == "kalman":
        return Kalman2D(fs.kalman_q, fs.kalman_r_px)
    return IdentityFilter()


class DeadZone:
    """Курсор не двигается, пока точка в круге радиуса ``radius`` вокруг якоря; при выходе
    якорь сдвигается до границы круга — движение плавное, без скачков."""

    def __init__(self, radius: float) -> None:
        self.radius = radius
        self.anchor: np.ndarray | None = None

    def reset(self) -> None:
        self.anchor = None

    def __call__(self, x, y):
        p = np.array([x, y], float)
        if self.anchor is None or self.radius <= 0:
            self.anchor = p
        else:
            d = p - self.anchor
            dist = float(np.hypot(*d))
            if dist > self.radius:
                self.anchor = self.anchor + d * (1.0 - self.radius / dist)
        return float(self.anchor[0]), float(self.anchor[1])


@dataclass
class StabilizerOutput:
    x: float
    y: float
    state: str            # "fixation" | "saccade" | "hold"
    accepted: bool        # False — измерение отброшено (выброс, устаревшее)
    reason: str = ""


class GazeStabilizer:
    def __init__(self, fs, bounds: tuple[float, float, float, float] | None = None) -> None:
        self.fs = fs
        self.filter = make_filter(fs)
        self.dz = DeadZone(fs.deadzone_px)
        self.bounds = bounds  # x0, y0, x1, y1 — допустимая область (экран калибровки)
        self.reset()

    def reset(self) -> None:
        self.filter.reset()
        self.dz.reset()
        self.last_raw: np.ndarray | None = None
        self.last_t: float | None = None
        self.candidate: tuple[np.ndarray, float] | None = None
        self.out: StabilizerOutput | None = None
        self.state = "fixation"
        self.rejected = 0

    def hold(self) -> StabilizerOutput | None:
        """Нет измерения (моргание, потеря лица): вернуть последнюю устойчивую точку."""
        if self.out is None:
            return None
        return StabilizerOutput(self.out.x, self.out.y, "hold", False, "hold")

    def __call__(self, x: float, y: float, t: float, age_ms: float = 0.0) -> StabilizerOutput | None:
        fs = self.fs
        if age_ms > fs.max_age_ms:
            o = self.hold()
            if o is not None:
                o.reason = "stale"
            return o
        if not (math.isfinite(x) and math.isfinite(y)):
            return self.hold()
        if self.last_t is not None and t - self.last_t > fs.reset_after_ms / 1000:
            self.reset()
        p = np.array([x, y], float)
        if self.bounds is not None:
            x0, y0, x1, y1 = self.bounds
            mx, my = 0.15 * (x1 - x0), 0.15 * (y1 - y0)
            if not (x0 - mx <= p[0] <= x1 + mx and y0 - my <= p[1] <= y1 + my):
                self.rejected += 1
                o = self.hold()
                if o is not None:
                    o.reason = "out_of_bounds"
                return o
            p = np.clip(p, (x0, y0), (x1 - 1, y1 - 1))
        # подавление одиночных выбросов: большой скачок принимается, только если его подтвердит следующий отсчёт
        if fs.outlier_jump_px > 0 and self.last_raw is not None:
            jump = float(np.hypot(*(p - self.last_raw)))
            if self.candidate is not None:
                cand, _ = self.candidate
                self.candidate = None
                if float(np.hypot(*(p - cand))) <= fs.outlier_confirm_px:
                    pass  # скачок подтверждён — это саккада
                elif jump > fs.outlier_jump_px:
                    self.candidate = (p, t)
                    return self.hold()
                else:
                    self.rejected += 1  # предыдущий отсчёт был выбросом — продолжаем с текущего
            elif jump > fs.outlier_jump_px:
                self.candidate = (p, t)
                o = self.hold()
                if o is not None:
                    o.reason = "jump_pending"
                return o
        dt = (t - self.last_t) if self.last_t is not None else None
        v = float(np.hypot(*(p - self.last_raw))) / dt if (dt and dt > 0 and self.last_raw is not None) else 0.0
        self.state = "saccade" if v > fs.saccade_velocity_px_s else "fixation"
        self.last_raw, self.last_t = p, t
        fx, fy = self.filter(float(p[0]), float(p[1]), t)
        if self.state == "saccade":
            self.dz.anchor = np.array([fx, fy])
            ox, oy = fx, fy
        else:
            ox, oy = self.dz(fx, fy)
        self.out = StabilizerOutput(ox, oy, self.state, True)
        return self.out
