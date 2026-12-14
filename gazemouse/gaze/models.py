"""Персональные регрессионные модели «признаки → координаты экрана».

Модели рассчитаны на маленькие выборки (5–16 калибровочных фиксаций плюс
фрагменты этапа движения головы):

* ``linear`` — метод наименьших квадратов (решение минимальной нормы);
* ``ridge`` — линейная модель с L2-регуляризацией (свободный член не штрафуется);
* ``poly2`` — полином 2-й степени по двум «глазным» признакам + линейные члены
  остальных, с L2-регуляризацией;
* ``rbf`` — линейная ridge-модель + гауссово ядро на остатках (kernel ridge).

Функция потерь всех моделей — сумма квадратов ошибок в пикселях плюс
``α‖w‖²``. Признаки предварительно центрируются по обучающей выборке и
делятся на фиксированные характерные масштабы (см. ``features.SCALES``).

Модель выбирается по **перекрёстной проверке с исключением целой
калибровочной точки** (leave-one-point-out): последовательные кадры одной
фиксации никогда не попадают одновременно в обучение и контроль.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _design(Z: np.ndarray, kind: str, eye_dims: int) -> np.ndarray:
    Z = np.atleast_2d(Z)
    cols = [np.ones(len(Z))] + [Z[:, j] for j in range(Z.shape[1])]
    if kind == "poly2" and Z.shape[1] >= 2:
        a, b = Z[:, 0], Z[:, 1]
        cols += [a * a, b * b, a * b]
        if eye_dims >= 2 and Z.shape[1] >= 5:
            # взаимодействие глазных признаков с поворотом головы (компенсация)
            cols += [a * Z[:, 3], b * Z[:, 4]]
    return np.stack(cols, axis=1)


def _ridge_solve(A: np.ndarray, Y: np.ndarray, alpha: float) -> np.ndarray:
    if alpha <= 0:
        return np.linalg.lstsq(A, Y, rcond=None)[0]
    reg = np.eye(A.shape[1]) * alpha * max(len(A), 1)
    reg[0, 0] = 0.0
    return np.linalg.solve(A.T @ A + reg, A.T @ Y)


@dataclass
class Regressor:
    kind: str = "ridge"
    alpha: float = 1e-2
    gamma: float = 0.2
    eye_dims: int = 2
    weights: np.ndarray | None = None
    centers: np.ndarray | None = None
    coef: np.ndarray | None = None

    @property
    def label(self) -> str:
        if self.kind == "linear":
            return "линейная"
        if self.kind == "rbf":
            return f"RBF (α={self.alpha:g}, γ={self.gamma:g})"
        return f"{'ridge' if self.kind == 'ridge' else 'полином 2-й степени'} (α={self.alpha:g})"

    def fit(self, Z: np.ndarray, Y: np.ndarray) -> "Regressor":
        Z, Y = np.atleast_2d(np.asarray(Z, float)), np.atleast_2d(np.asarray(Y, float))
        base = "poly2" if self.kind == "poly2" else "lin"
        A = _design(Z, base, self.eye_dims)
        self.weights = _ridge_solve(A, Y, 0.0 if self.kind == "linear" else self.alpha)
        if self.kind == "rbf":
            resid = Y - A @ self.weights
            K = self._kernel(Z, Z)
            self.centers = Z.copy()
            self.coef = np.linalg.solve(K + np.eye(len(Z)) * max(self.alpha, 1e-6) * 10.0, resid)
        return self

    def _kernel(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2)
        return np.exp(-self.gamma * d2)

    def predict(self, Z: np.ndarray) -> np.ndarray:
        Z = np.atleast_2d(np.asarray(Z, float))
        base = "poly2" if self.kind == "poly2" else "lin"
        out = _design(Z, base, self.eye_dims) @ self.weights
        if self.kind == "rbf" and self.centers is not None:
            out = out + self._kernel(Z, self.centers) @ self.coef
        return out

    def to_dict(self) -> dict:
        d = {"kind": self.kind, "alpha": self.alpha, "gamma": self.gamma, "eye_dims": self.eye_dims,
             "weights": self.weights.tolist()}
        if self.centers is not None:
            d["centers"] = self.centers.tolist()
            d["coef"] = self.coef.tolist()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Regressor":
        r = cls(kind=d["kind"], alpha=float(d["alpha"]), gamma=float(d.get("gamma", 0.2)),
                eye_dims=int(d.get("eye_dims", 2)))
        r.weights = np.asarray(d["weights"], float)
        if "centers" in d:
            r.centers = np.asarray(d["centers"], float)
            r.coef = np.asarray(d["coef"], float)
        return r


def candidates(choice: str = "auto") -> list[Regressor]:
    allc = [Regressor("linear", 0.0)]
    allc += [Regressor("ridge", a) for a in (1e-3, 1e-2, 1e-1, 1.0)]
    allc += [Regressor("poly2", a) for a in (1e-3, 1e-2, 1e-1, 1.0)]
    allc += [Regressor("rbf", a, g) for a in (1e-2, 1e-1) for g in (0.05, 0.2, 0.8)]
    if choice == "auto":
        return allc
    return [c for c in allc if c.kind == choice]


@dataclass
class SelectionReport:
    chosen: str
    cv: list[dict] = field(default_factory=list)   # [{model, mean_px, median_px}]


def logo_cv(make: Regressor, groups_Z: list[np.ndarray], groups_Y: list[np.ndarray],
            extra_Z: np.ndarray | None = None, extra_Y: np.ndarray | None = None) -> np.ndarray:
    """Ошибки (px) leave-one-group-out: для каждой группы — ошибка медианного прогноза."""
    errs = []
    for k in range(len(groups_Z)):
        Ztr = [g for i, g in enumerate(groups_Z) if i != k]
        Ytr = [g for i, g in enumerate(groups_Y) if i != k]
        if extra_Z is not None and len(extra_Z):
            Ztr.append(extra_Z)
            Ytr.append(extra_Y)
        m = Regressor(make.kind, make.alpha, make.gamma, make.eye_dims).fit(np.vstack(Ztr), np.vstack(Ytr))
        pred = np.median(m.predict(groups_Z[k]), axis=0)
        errs.append(float(np.hypot(*(pred - groups_Y[k][0]))))
    return np.array(errs)


def select_model(groups_Z: list[np.ndarray], groups_Y: list[np.ndarray], choice: str = "auto",
                 eye_dims: int = 2, extra_Z=None, extra_Y=None) -> tuple[Regressor, SelectionReport]:
    """Выбрать модель по средней ошибке перекрёстной проверки; при близких ошибках (±3 %) — более простую."""
    cands = candidates(choice)
    for c in cands:
        c.eye_dims = eye_dims
    rows = []
    best, best_err = None, np.inf
    for c in cands:
        if len(groups_Z) >= 4:
            e = logo_cv(c, groups_Z, groups_Y, extra_Z, extra_Y)
            mean_e, med_e = float(np.mean(e)), float(np.median(e))
        else:
            mean_e = med_e = float("nan")
        rows.append({"model": c.label, "kind": c.kind, "alpha": c.alpha, "gamma": c.gamma,
                     "cv_mean_px": mean_e, "cv_median_px": med_e})
        if np.isfinite(mean_e) and mean_e < best_err * 0.97:
            best, best_err = c, mean_e
    if best is None:
        best = next((c for c in cands if c.kind == "ridge"), cands[0])
    Z = np.vstack(groups_Z + ([extra_Z] if extra_Z is not None and len(extra_Z) else []))
    Y = np.vstack(groups_Y + ([extra_Y] if extra_Y is not None and len(extra_Y) else []))
    final = Regressor(best.kind, best.alpha, best.gamma, eye_dims).fit(Z, Y)
    return final, SelectionReport(final.label, rows)
