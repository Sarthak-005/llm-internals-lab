"""Post-hoc probability recalibration transforms and held-out evaluation splits."""
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from .metrics import validate_probs_labels

# 81-point geometric temperature grid spanning [0.25, 8.00] including exact T=1.000
TEMP_GRID = np.array(
    sorted({1.0, *[round(float(x), 4) for x in np.geomspace(0.25, 8.0, 80)]}),
    dtype=np.float64,
)

EPS = 1e-4


def _safe_logit(p, eps=EPS):
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z):
    zc = np.clip(np.asarray(z, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-zc))


def _binary_nll(p, y, eps=EPS):
    pc = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def lm_head_probs_at_temp_idx(temp_curves, temp_idx, agg="geom"):
    """Compute answer-span geom_prob or min_prob at grid index temp_idx from token logprob curves."""
    out = np.empty(len(temp_curves), dtype=np.float64)
    for i, curve in enumerate(temp_curves):
        # curve has shape [A_i, len(TEMP_GRID)] containing log p_T(y_t)
        step_lp = curve[:, temp_idx]
        if agg == "geom":
            out[i] = float(np.exp(np.clip(np.mean(step_lp), -80.0, 0.0)))
        elif agg == "min":
            out[i] = float(np.exp(np.clip(np.min(step_lp), -80.0, 0.0)))
        else:
            raise ValueError(f"Unknown agg {agg!r}")
    return out


def fit_lm_head_temperature(train_curves, train_labels, agg="geom", temp_grid=TEMP_GRID):
    """Select T* on training set minimizing binary NLL of vocabulary-scaled answer probability."""
    y = np.asarray(train_labels, dtype=np.float64)
    best_idx = 0
    best_loss = float("inf")
    for t_idx in range(len(temp_grid)):
        p_t = lm_head_probs_at_temp_idx(train_curves, t_idx, agg=agg)
        loss = _binary_nll(p_t, y)
        if loss < best_loss:
            best_loss = loss
            best_idx = t_idx
    return dict(best_idx=int(best_idx), temperature=float(temp_grid[best_idx]), train_nll=best_loss)


class BaseRateCalibrator:
    """Constant base-rate negative control: zero calibration error on i.i.d. data, zero discrimination."""

    def __init__(self):
        self.base_rate_ = 0.5

    def fit(self, probs, labels):
        _, y = validate_probs_labels(probs, labels)
        self.base_rate_ = float(np.clip(y.mean(), EPS, 1.0 - EPS))
        return self

    def predict(self, probs):
        p = np.asarray(probs, dtype=np.float64)
        return np.full(len(p), self.base_rate_, dtype=np.float64)


class ScalarTempCalibrator:
    """1-parameter odds temperature scaling: sigmoid(logit(p) / T) with T > 0."""

    def __init__(self):
        self.temperature_ = 1.0

    def fit(self, probs, labels):
        p, y = validate_probs_labels(probs, labels)
        z = _safe_logit(p)

        def obj(temp):
            pred = _sigmoid(z / temp)
            return _binary_nll(pred, y)

        res = minimize_scalar(obj, bounds=(0.10, 25.0), method="bounded")
        self.temperature_ = float(res.x)
        return self

    def predict(self, probs):
        z = _safe_logit(probs)
        return _sigmoid(z / self.temperature_)


class PlattCalibrator:
    """2-parameter monotonic logistic recalibration: sigmoid(a * logit(p) + b) with a >= 0."""

    def __init__(self, reg=1e-4):
        self.reg = float(reg)
        self.slope_ = 1.0
        self.intercept_ = 0.0

    def fit(self, probs, labels):
        p, y = validate_probs_labels(probs, labels)
        z = _safe_logit(p)

        def obj(params):
            a, b = params
            pred = _sigmoid(a * z + b)
            penalty = self.reg * ((a - 1.0) ** 2 + b ** 2)
            return _binary_nll(pred, y) + penalty

        res = minimize(
            obj,
            x0=np.array([1.0, 0.0]),
            bounds=[(0.0, 25.0), (-15.0, 15.0)],
            method="L-BFGS-B",
        )
        self.slope_ = float(res.x[0])
        self.intercept_ = float(res.x[1])
        return self

    def predict(self, probs):
        z = _safe_logit(probs)
        return _sigmoid(self.slope_ * z + self.intercept_)


class IsotonicCalibrator:
    """Non-parametric monotonic piecewise-linear/step recalibration."""

    def __init__(self):
        self.iso_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")

    def fit(self, probs, labels):
        p, y = validate_probs_labels(probs, labels)
        self.iso_.fit(p, y)
        return self

    def predict(self, probs):
        p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
        return np.asarray(self.iso_.predict(p), dtype=np.float64)


def oof_recalibrate(raw_probs, labels, temp_curves=None, lm_agg="geom", n_splits=5, seed=42):
    """Generate strict out-of-fold calibrated probabilities across all recalibration methods."""
    p, y = validate_probs_labels(raw_probs, labels)
    yi = y.astype(int)
    skf = StratifiedKFold(n_splits=int(n_splits), shuffle=True, random_state=int(seed))

    oof = dict(
        raw=p.copy(),
        base_rate=np.empty_like(p),
        scalar_temp=np.empty_like(p),
        platt=np.empty_like(p),
        isotonic=np.empty_like(p),
    )
    if temp_curves is not None:
        oof["lm_head_temp"] = np.empty_like(p)

    learned_temps = []
    learned_lm_temps = []
    learned_platt = []

    for train_idx, test_idx in skf.split(p, yi):
        p_tr, y_tr = p[train_idx], y[train_idx]
        p_te = p[test_idx]

        br = BaseRateCalibrator().fit(p_tr, y_tr)
        oof["base_rate"][test_idx] = br.predict(p_te)

        st = ScalarTempCalibrator().fit(p_tr, y_tr)
        oof["scalar_temp"][test_idx] = st.predict(p_te)
        learned_temps.append(st.temperature_)

        pl = PlattCalibrator().fit(p_tr, y_tr)
        oof["platt"][test_idx] = pl.predict(p_te)
        learned_platt.append((pl.slope_, pl.intercept_))

        iso = IsotonicCalibrator().fit(p_tr, y_tr)
        oof["isotonic"][test_idx] = iso.predict(p_te)

        if temp_curves is not None:
            tr_curves = [temp_curves[i] for i in train_idx]
            te_curves = [temp_curves[i] for i in test_idx]
            fit_info = fit_lm_head_temperature(tr_curves, y_tr, agg=lm_agg)
            oof["lm_head_temp"][test_idx] = lm_head_probs_at_temp_idx(
                te_curves, fit_info["best_idx"], agg=lm_agg
            )
            learned_lm_temps.append(fit_info["temperature"])

    diagnostics = dict(
        mean_scalar_temp=float(np.mean(learned_temps)),
        mean_platt_slope=float(np.mean([ab[0] for ab in learned_platt])),
        mean_platt_intercept=float(np.mean([ab[1] for ab in learned_platt])),
    )
    if learned_lm_temps:
        diagnostics["mean_lm_head_temp"] = float(np.mean(learned_lm_temps))
    return oof, diagnostics


def split_recalibrate(raw_probs, labels, temp_curves=None, lm_agg="geom", test_size=0.5, seed=42):
    """Single stratified validation/test split check alongside 5-fold CV."""
    p, y = validate_probs_labels(raw_probs, labels)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=float(test_size), random_state=int(seed))
    train_idx, test_idx = next(sss.split(p, y.astype(int)))
    p_tr, y_tr = p[train_idx], y[train_idx]
    p_te, y_te = p[test_idx], y[test_idx]

    preds = dict(
        raw=p_te,
        base_rate=BaseRateCalibrator().fit(p_tr, y_tr).predict(p_te),
        scalar_temp=ScalarTempCalibrator().fit(p_tr, y_tr).predict(p_te),
        platt=PlattCalibrator().fit(p_tr, y_tr).predict(p_te),
        isotonic=IsotonicCalibrator().fit(p_tr, y_tr).predict(p_te),
    )
    if temp_curves is not None:
        tr_c = [temp_curves[i] for i in train_idx]
        te_c = [temp_curves[i] for i in test_idx]
        info = fit_lm_head_temperature(tr_c, y_tr, agg=lm_agg)
        preds["lm_head_temp"] = lm_head_probs_at_temp_idx(te_c, info["best_idx"], agg=lm_agg)
    return preds, y_te
