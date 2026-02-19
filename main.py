"""
CrunchDAO Synth Competition - CRPS-Optimized Gaussian Mixture Tracker.

This tracker is designed for Synth's 7-day rolling CRPS leaderboard:
- Horizon-specific calibration (1h and 24h)
- Asset x horizon volatility calibration
- Two-component Gaussian mixtures for heavier tails
- Regime-adaptive volatility scaling
- Robust fallback outputs (never returns invalid/empty forecasts)
"""

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from crunch_synth import TrackerBase
from scipy import special

try:
    from crunch_synth import pricedb
except Exception:  # pragma: no cover - runtime fallback only
    pricedb = None


SECONDS_PER_DAY = 24 * 60 * 60
DEFAULT_SUPPORTED_ASSETS = ["BTC", "SOL", "ETH", "XAUT", "SPYX", "NVDAX", "TSLAX", "AAPLX", "GOOGLX"]

HORIZON_1H = 60 * 60
HORIZON_24H = 24 * 60 * 60
HORIZON_KEYS = ("1h", "24h")

SUPPORTED_ASSETS_BY_HORIZON: Dict[str, List[str]] = {
    "1h": ["BTC", "SOL", "ETH", "XAUT"],
    "24h": DEFAULT_SUPPORTED_ASSETS,
}

ROUND_STEPS: Dict[str, List[int]] = {
    "1h": [60, 300, 900, 1800, 3600],
    "24h": [300, 3600, 21600, 86400],
}

HORIZON_ROUND_WEIGHT: Dict[str, float] = {
    "1h": 6.0,  # every 12 minutes
    "24h": 1.0,  # every 60 minutes
}
TARGET_BUCKET_OVERRIDES: List[Tuple[str, str, int]] = [
    ("BTC", "1h", 1800),
    ("SOL", "1h", 1800),
    ("ETH", "1h", 1800),
    ("XAUT", "1h", 1800),
]

ASSET_GARCH_PRIORS: Dict[str, Dict[str, float]] = {
    "BTC": {"alpha": 0.10, "beta": 0.86},
    "SOL": {"alpha": 0.12, "beta": 0.84},
    "ETH": {"alpha": 0.10, "beta": 0.86},
    "XAUT": {"alpha": 0.06, "beta": 0.92},
    "SPYX": {"alpha": 0.05, "beta": 0.93},
    "NVDAX": {"alpha": 0.08, "beta": 0.90},
    "TSLAX": {"alpha": 0.10, "beta": 0.88},
    "AAPLX": {"alpha": 0.07, "beta": 0.91},
    "GOOGLX": {"alpha": 0.07, "beta": 0.91},
}

DEFAULT_PARAMS = {
    "1h": {
        "mean_shrinkage": 0.10,
        "sigma_multiplier": 1.20,
        "horizon_slope": 0.020,
        "tail_weight": 0.08,
        "tail_sigma_mult": 2.40,
        "regime_beta": 0.50,
    },
    "24h": {
        "mean_shrinkage": 0.20,
        "sigma_multiplier": 1.15,
        "horizon_slope": 0.010,
        "tail_weight": 0.06,
        "tail_sigma_mult": 2.10,
        "regime_beta": 0.35,
    },
}


@dataclass(frozen=True)
class HorizonParams:
    mean_shrinkage: float
    sigma_multiplier: float
    horizon_slope: float
    tail_weight: float
    tail_sigma_mult: float
    regime_beta: float


@dataclass(frozen=True)
class SampleBlock:
    asset: str
    horizon_key: str
    step: int
    lead: np.ndarray
    mu_ref: np.ndarray
    sigma_ref: np.ndarray
    vol_ratio: np.ndarray
    skew_ref: np.ndarray
    downside_ref: np.ndarray
    y: np.ndarray


def _horizon_key(horizon: int) -> str:
    return "1h" if horizon <= HORIZON_1H else "24h"


def _gaussian_aux(delta: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    sigma_safe = np.maximum(sigma, 1e-12)
    z = delta / sigma_safe
    phi = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    Phi = 0.5 * (1.0 + special.erf(z / np.sqrt(2.0)))
    return 2.0 * sigma_safe * phi + delta * (2.0 * Phi - 1.0)


def _mixture_crps(
    mu1: np.ndarray, s1: np.ndarray, mu2: np.ndarray, s2: np.ndarray, w2: float, y: np.ndarray
) -> np.ndarray:
    """
    Exact CRPS for 2-component Gaussian mixture.
    w2: tail component weight
    """
    w2_clipped = float(np.clip(w2, 1e-4, 0.45))
    w1 = 1.0 - w2_clipped

    a1 = _gaussian_aux(y - mu1, s1)
    a2 = _gaussian_aux(y - mu2, s2)

    term_expectation = w1 * a1 + w2_clipped * a2

    a11 = _gaussian_aux(mu1 - mu1, np.sqrt(2.0) * s1)
    a22 = _gaussian_aux(mu2 - mu2, np.sqrt(2.0) * s2)
    a12 = _gaussian_aux(mu1 - mu2, np.sqrt(s1 * s1 + s2 * s2))

    term_pair = 0.5 * (w1 * w1 * a11 + 2.0 * w1 * w2_clipped * a12 + w2_clipped * w2_clipped * a22)
    return term_expectation - term_pair


def _mixture_cdf(
    y: np.ndarray, mu1: np.ndarray, s1: np.ndarray, mu2: np.ndarray, s2: np.ndarray, w2: float
) -> np.ndarray:
    w2_clipped = float(np.clip(w2, 1e-4, 0.45))
    w1 = 1.0 - w2_clipped
    z1 = (y - mu1) / np.maximum(s1, 1e-12)
    z2 = (y - mu2) / np.maximum(s2, 1e-12)
    Phi1 = 0.5 * (1.0 + special.erf(z1 / np.sqrt(2.0)))
    Phi2 = 0.5 * (1.0 + special.erf(z2 / np.sqrt(2.0)))
    return np.clip(w1 * Phi1 + w2_clipped * Phi2, 1e-6, 1.0 - 1e-6)


def _rolling_mean_std(values: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    if window <= 1 or len(values) < window:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    x = values.astype(np.float64)
    csum = np.concatenate(([0.0], np.cumsum(x)))
    csum2 = np.concatenate(([0.0], np.cumsum(x * x)))

    win_sum = csum[window:] - csum[:-window]
    win_sum2 = csum2[window:] - csum2[:-window]

    mean = win_sum / window
    var = np.maximum(win_sum2 / window - mean * mean, 1e-12)
    std = np.sqrt(var)
    return mean, std


def _ewma_volatility(values: np.ndarray, alpha: float = 0.12) -> np.ndarray:
    """
    Causal EWMA volatility estimate for a return series.
    """
    if len(values) == 0:
        return np.array([], dtype=np.float64)
    alpha = float(np.clip(alpha, 0.01, 0.5))
    v = np.zeros(len(values), dtype=np.float64)
    v[0] = values[0] * values[0]
    for i in range(1, len(values)):
        r2 = values[i] * values[i]
        v[i] = alpha * r2 + (1.0 - alpha) * v[i - 1]
    return np.sqrt(np.maximum(v, 1e-12))


def _garch11_volatility(values: np.ndarray, omega: float = 1e-6, alpha: float = 0.08, beta: float = 0.90) -> np.ndarray:
    """
    Lightweight GARCH(1,1) recursion for volatility clustering.
    """
    n = len(values)
    if n == 0:
        return np.array([], dtype=np.float64)

    alpha = float(np.clip(alpha, 0.01, 0.3))
    beta = float(np.clip(beta, 0.5, 0.98))
    if alpha + beta >= 0.995:
        beta = 0.995 - alpha
    data_var = float(np.var(values)) if n > 1 else float(values[0] * values[0])
    omega = float(max(omega * max(data_var, 1e-8), 1e-12))

    var = np.zeros(n, dtype=np.float64)
    init = float(np.var(values)) if n > 1 else float(values[0] * values[0])
    var[0] = max(init, 1e-10)
    for i in range(1, n):
        var[i] = omega + alpha * (values[i - 1] ** 2) + beta * var[i - 1]
        if var[i] < 1e-12:
            var[i] = 1e-12
    return np.sqrt(var)


def _rolling_downside_ratio(values: np.ndarray, window: int) -> np.ndarray:
    """
    Rolling ratio of negative returns in [0,1].
    """
    if window <= 1 or len(values) < window:
        return np.array([], dtype=np.float64)
    neg = (values < 0).astype(np.float64)
    csum = np.concatenate(([0.0], np.cumsum(neg)))
    win = csum[window:] - csum[:-window]
    return np.clip(win / window, 0.0, 1.0)


class GaussianStepTracker(TrackerBase):
    def __init__(self):
        super().__init__()

        self.supported_assets = list(DEFAULT_SUPPORTED_ASSETS)

        self.history_days = 16
        self.eval_days = 7
        self.eval_offset_days = 0
        self.refresh_interval = timedelta(hours=24)  # Reduced from 6h to prevent prediction timeouts
        self.max_samples_per_lead = 500

        self.params_by_step: Dict[str, Dict[int, HorizonParams]] = {
            hk: {step: HorizonParams(**DEFAULT_PARAMS[hk]) for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS
        }
        self.asset_step_sigma: Dict[str, Dict[str, Dict[int, float]]] = {
            asset: {hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS}
            for asset in self.supported_assets
        }
        self.asset_step_tail_weight: Dict[str, Dict[str, Dict[int, float]]] = {
            asset: {hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS}
            for asset in self.supported_assets
        }
        self.step_sigma_repair: Dict[str, Dict[int, float]] = {
            hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS
        }
        self.step_tail_repair: Dict[str, Dict[int, float]] = {
            hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS
        }
        self.asset_step_sigma_override: Dict[str, Dict[str, Dict[int, float]]] = {
            asset: {hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS}
            for asset in self.supported_assets
        }
        self.asset_step_tail_override: Dict[str, Dict[str, Dict[int, float]]] = {
            asset: {hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS}
            for asset in self.supported_assets
        }

        self.default_sigma_by_asset: Dict[str, float] = {asset: 1.0 for asset in self.supported_assets}

        self.last_calibration_at: Optional[datetime] = None
        self.last_calibration_score: Optional[float] = None

        self._price_cache: Dict[Tuple[str, int, int], np.ndarray] = {}
        self._latest_blocks: List[SampleBlock] = []
        self._global_vol_cache_at: Optional[datetime] = None
        self._global_vol_factor_cache: Dict[int, float] = {}
        self._garch_param_cache: Dict[Tuple[str, int], Tuple[float, float]] = {}

    def _fetch_prices(self, asset: str, days: int, resolution: int) -> np.ndarray:
        key = (asset, days, resolution)
        if key in self._price_cache:
            return self._price_cache[key]

        points = self.prices.get_prices(asset, days=days, resolution=resolution)
        if (not points) and pricedb is not None:
            try:
                end_time = datetime.now(timezone.utc)
                start_time = end_time - timedelta(days=days)
                points = pricedb.get_price_history(asset=asset, from_=start_time, to=end_time)
            except Exception:
                points = []

        if points:
            _, px = zip(*points)
            arr = np.asarray(px, dtype=np.float64)
        else:
            arr = np.array([], dtype=np.float64)

        self._price_cache[key] = arr
        return arr

    def _build_sample_block(self, asset: str, horizon_key: str, step: int) -> Optional[SampleBlock]:
        prices = self._fetch_prices(asset, self.history_days, step)

        horizon_sec = HORIZON_1H if horizon_key == "1h" else HORIZON_24H
        k_max = max(1, horizon_sec // step)

        min_prices = max(10, k_max + 6)
        if len(prices) < min_prices:
            return None

        returns = np.diff(prices)
        n = len(returns)
        if n < max(8, k_max + 4):
            return None

        long_win = max(4, int((3 * 3600) // step))
        short_win = max(2, int((1 * 3600) // step))
        long_vol_win = max(long_win, int((24 * 3600) // step))

        if n <= max(long_win, short_win, long_vol_win) + k_max + 2:
            return None

        mean_long, std_long = _rolling_mean_std(returns, long_win)
        _, std_short = _rolling_mean_std(returns, short_win)
        ewma_sigma = _ewma_volatility(returns, alpha=0.12)
        alpha_g, beta_g = self._select_garch_params(asset, step, returns)
        garch_sigma = _garch11_volatility(returns, omega=1e-7, alpha=alpha_g, beta=beta_g)
        downside_roll = _rolling_downside_ratio(returns, short_win)

        if (
            len(mean_long) == 0
            or len(std_long) == 0
            or len(std_short) == 0
            or len(ewma_sigma) == 0
            or len(garch_sigma) == 0
            or len(downside_roll) == 0
        ):
            return None

        start_anchor = max(long_win - 1, short_win - 1)
        eval_offset_anchors = int((self.eval_offset_days * SECONDS_PER_DAY) // step)
        end_anchor = n - k_max - 1 - eval_offset_anchors
        if end_anchor <= start_anchor:
            return None

        eval_anchors = int((self.eval_days * SECONDS_PER_DAY) // step)
        start_anchor = max(start_anchor, end_anchor - eval_anchors)

        lead_all: List[np.ndarray] = []
        mu_all: List[np.ndarray] = []
        sigma_all: List[np.ndarray] = []
        vol_ratio_all: List[np.ndarray] = []
        skew_all: List[np.ndarray] = []
        downside_all: List[np.ndarray] = []
        y_all: List[np.ndarray] = []

        for lead in range(1, k_max + 1):
            i_idx = np.arange(start_anchor, end_anchor + 1, dtype=np.int64)
            valid = i_idx + lead < n
            i_idx = i_idx[valid]
            if len(i_idx) == 0:
                continue

            # Sample cap per lead to keep calibration fast.
            if len(i_idx) > self.max_samples_per_lead:
                take = np.linspace(0, len(i_idx) - 1, self.max_samples_per_lead, dtype=np.int64)
                i_idx = i_idx[take]

            j_long = i_idx - (long_win - 1)
            j_short = i_idx - (short_win - 1)

            mu_ref = mean_long[j_long]
            sigma_roll = np.maximum(std_long[j_long], 1e-6)
            sigma_ewma = np.maximum(ewma_sigma[i_idx], 1e-6)
            sigma_garch = np.maximum(garch_sigma[i_idx], 1e-6)
            sigma_ref = np.maximum(0.40 * sigma_roll + 0.30 * sigma_ewma + 0.30 * sigma_garch, 1e-6)
            short_std = np.maximum(std_short[j_short], 1e-6)
            vol_ratio = np.clip((short_std / sigma_roll) * (sigma_ewma / sigma_roll), 0.4, 2.5)
            skew_ref = np.clip(mu_ref / sigma_ref, -2.5, 2.5)
            downside_ref = downside_roll[j_short]

            y = returns[i_idx + lead]

            lead_all.append(np.full_like(mu_ref, float(lead), dtype=np.float64))
            mu_all.append(mu_ref)
            sigma_all.append(sigma_ref)
            vol_ratio_all.append(vol_ratio)
            skew_all.append(skew_ref)
            downside_all.append(downside_ref)
            y_all.append(y)

        if not y_all:
            return None

        return SampleBlock(
            asset=asset,
            horizon_key=horizon_key,
            step=step,
            lead=np.concatenate(lead_all),
            mu_ref=np.concatenate(mu_all),
            sigma_ref=np.concatenate(sigma_all),
            vol_ratio=np.concatenate(vol_ratio_all),
            skew_ref=np.concatenate(skew_all),
            downside_ref=np.concatenate(downside_all),
            y=np.concatenate(y_all),
        )

    def _select_garch_params(self, asset: str, step: int, returns: np.ndarray) -> Tuple[float, float]:
        key = (asset, step)
        if key in self._garch_param_cache:
            return self._garch_param_cache[key]

        prior = ASSET_GARCH_PRIORS.get(asset, {"alpha": 0.08, "beta": 0.90})
        a0 = float(prior["alpha"])
        b0 = float(prior["beta"])
        a_grid = sorted({max(0.02, min(0.25, a0 + da)) for da in (-0.03, 0.0, 0.03)})
        b_grid = sorted({max(0.70, min(0.97, b0 + db)) for db in (-0.04, 0.0, 0.04)})

        r = returns[-min(len(returns), 600) :]
        if len(r) < 20:
            self._garch_param_cache[key] = (a0, b0)
            return a0, b0

        best = (a0, b0)
        best_score = float("inf")
        target = r[1:] ** 2
        for a in a_grid:
            for b in b_grid:
                if a + b >= 0.995:
                    continue
                gsig = _garch11_volatility(r, omega=1e-7, alpha=a, beta=b)
                pred = gsig[:-1] ** 2
                err = float(np.mean((pred - target) ** 2))
                if err < best_score:
                    best_score = err
                    best = (float(a), float(b))

        self._garch_param_cache[key] = best
        return best

    def _collect_blocks(self) -> List[SampleBlock]:
        self._price_cache.clear()
        blocks: List[SampleBlock] = []

        all_allowed_assets = set(SUPPORTED_ASSETS_BY_HORIZON["1h"]) | set(SUPPORTED_ASSETS_BY_HORIZON["24h"])
        for asset in self.supported_assets:
            if asset not in all_allowed_assets:
                continue

            # Build asset fallback sigma from high-resolution data if available.
            px60 = self._fetch_prices(asset, days=7, resolution=60)
            if len(px60) > 10:
                self.default_sigma_by_asset[asset] = max(float(np.std(np.diff(px60))), 1e-3)

            for hk in HORIZON_KEYS:
                if asset not in SUPPORTED_ASSETS_BY_HORIZON[hk]:
                    continue
                for step in ROUND_STEPS[hk]:
                    block = self._build_sample_block(asset=asset, horizon_key=hk, step=step)
                    if block is not None:
                        blocks.append(block)

        self._latest_blocks = blocks
        return blocks

    def _predict_arrays(
        self,
        params: HorizonParams,
        block: SampleBlock,
        sigma_asset_mult: float,
        tail_weight_mult: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        sigma_override, tail_override = self._bucket_override(block.asset, block.horizon_key, block.step)
        mu = params.mean_shrinkage * block.mu_ref

        regime_factor = np.power(block.vol_ratio, params.regime_beta)
        sigma = (
            params.sigma_multiplier
            * sigma_asset_mult
            * sigma_override
            * block.sigma_ref
            * (1.0 + params.horizon_slope * (block.lead - 1.0))
            * regime_factor
        )
        sigma = np.maximum(sigma, 1e-6)

        downside_boost = np.clip(1.0 + 0.9 * np.maximum(block.downside_ref - 0.5, 0.0), 0.8, 1.6)
        tail_cap = 0.45 if block.horizon_key == "1h" else 0.40
        tail_weight = float(
            np.clip(params.tail_weight * tail_weight_mult * tail_override * float(np.mean(downside_boost)), 0.01, tail_cap)
        )
        tail_sigma = np.maximum(sigma * params.tail_sigma_mult, 1e-6)
        skew_coef = 0.18
        if block.horizon_key == "1h" and block.step == 1800 and block.asset in {"SOL", "ETH"}:
            # Reduce aggressive skew shift for weak 1h/1800 buckets.
            skew_coef = 0.10
        tail_mu = mu + np.clip(block.skew_ref, -2.0, 2.0) * skew_coef * sigma

        return mu, sigma, tail_mu, tail_sigma, tail_weight

    def _block_mean_crps(
        self,
        block: SampleBlock,
        params: HorizonParams,
        sigma_asset_mult: float,
        tail_weight_mult: float = 1.0,
    ) -> float:
        mu, sigma, tail_mu, tail_sigma, w_tail = self._predict_arrays(
            params=params,
            block=block,
            sigma_asset_mult=sigma_asset_mult,
            tail_weight_mult=tail_weight_mult,
        )
        return float(np.mean(_mixture_crps(mu, sigma, tail_mu, tail_sigma, w_tail, block.y)))

    def _step_mean_crps(
        self,
        blocks: List[SampleBlock],
        params: HorizonParams,
        sigma_asset_mult: float = 1.0,
        tail_weight_mult: float = 1.0,
    ) -> float:
        if not blocks:
            return float("inf")
        vals = [
            self._block_mean_crps(
                block=b,
                params=params,
                sigma_asset_mult=sigma_asset_mult,
                tail_weight_mult=tail_weight_mult,
            )
            for b in blocks
        ]
        return float(np.mean(vals))

    def _bucket_override(self, asset: str, horizon_key: str, step: int) -> Tuple[float, float]:
        sigma_ov = self.asset_step_sigma_override.get(asset, {}).get(horizon_key, {}).get(step, 1.0)
        tail_ov = self.asset_step_tail_override.get(asset, {}).get(horizon_key, {}).get(step, 1.0)
        return float(sigma_ov), float(tail_ov)

    def _fit_step_params(self, blocks: List[SampleBlock], horizon_key: str, step: int) -> HorizonParams:
        step_blocks = [b for b in blocks if b.horizon_key == horizon_key and b.step == step]
        if not step_blocks:
            return HorizonParams(**DEFAULT_PARAMS[horizon_key])

        if horizon_key == "1h":
            grids = {
                "mean_shrinkage": [0.0, 0.05, 0.10, 0.20, 0.30, 0.40],
                "sigma_multiplier": [0.80, 0.95, 1.10, 1.25, 1.40, 1.60],
                "horizon_slope": [0.0, 0.01, 0.02, 0.03],
                "tail_weight": [0.03, 0.06, 0.10, 0.15, 0.22],
                "tail_sigma_mult": [1.8, 2.4, 3.0, 3.8, 4.8],
                "regime_beta": [0.0, 0.25, 0.50, 0.80, 1.10],
            }
        else:
            grids = {
                "mean_shrinkage": [0.0, 0.10, 0.20, 0.35, 0.50, 0.70],
                "sigma_multiplier": [0.55, 0.70, 0.85, 1.00, 1.15, 1.35],
                "horizon_slope": [0.0, 0.005, 0.01, 0.02],
                "tail_weight": [0.01, 0.03, 0.06, 0.10, 0.15],
                "tail_sigma_mult": [1.2, 1.6, 2.1, 2.8, 3.6],
                "regime_beta": [0.0, 0.15, 0.35, 0.60, 0.90],
            }

        # Step-specific overrides for buckets that historically underperform.
        if horizon_key == "1h" and step == 1800:
            grids["sigma_multiplier"] = [0.65, 0.75, 0.85, 0.95, 1.05, 1.20]
            grids["tail_weight"] = [0.02, 0.05, 0.08, 0.12, 0.16, 0.20]
            grids["regime_beta"] = [0.0, 0.20, 0.45, 0.70, 1.00, 1.25]
        if horizon_key == "24h" and step == 21600:
            grids["sigma_multiplier"] = [0.45, 0.60, 0.75, 0.90, 1.05, 1.20, 1.40]
            grids["horizon_slope"] = [0.0, 0.003, 0.008, 0.015, 0.025, 0.035]
            grids["tail_weight"] = [0.01, 0.025, 0.045, 0.07, 0.10, 0.14, 0.20]
            grids["tail_sigma_mult"] = [1.1, 1.4, 1.8, 2.3, 2.9, 3.7, 4.8]

        bounds = {
            "mean_shrinkage": (0.0, 0.90),
            "sigma_multiplier": (0.40, 2.20),
            "horizon_slope": (0.0, 0.08),
            "tail_weight": (0.01, 0.35),
            "tail_sigma_mult": (1.05, 6.00),
            "regime_beta": (0.0, 1.40),
        }

        best = HorizonParams(**DEFAULT_PARAMS[horizon_key])
        best_score = self._step_mean_crps(step_blocks, best)
        fields = [
            "mean_shrinkage",
            "sigma_multiplier",
            "horizon_slope",
            "tail_weight",
            "tail_sigma_mult",
            "regime_beta",
        ]
        if (horizon_key, step) == ("1h", 1800):
            # Narrow search to reduce overfitting on this weak bucket.
            fields = ["sigma_multiplier", "tail_weight", "regime_beta"]
        n_coarse_passes = 3 if (horizon_key, step) == ("1h", 1800) else 5 if (horizon_key, step) == ("24h", 21600) else 3

        # Coordinate-descent sweep over all HorizonParams fields.
        for _ in range(n_coarse_passes):
            improved = False
            for field in fields:
                field_best = best
                field_best_score = best_score
                for value in grids[field]:
                    candidate = replace(best, **{field: float(value)})
                    score = self._step_mean_crps(step_blocks, candidate)
                    if score < field_best_score:
                        field_best_score = score
                        field_best = candidate
                if field_best_score < best_score:
                    best = field_best
                    best_score = field_best_score
                    improved = True
            if not improved:
                break

        # Local refinement around coarse optimum.
        for _ in range(2):
            improved = False
            for field in fields:
                lo, hi = bounds[field]
                center = float(getattr(best, field))
                neighborhood = sorted(
                    {float(np.clip(center * m, lo, hi)) for m in (0.85, 0.92, 1.00, 1.08, 1.18)}
                    | {float(np.clip(center + d, lo, hi)) for d in (-0.02, -0.01, 0.0, 0.01, 0.02)}
                )
                for value in neighborhood:
                    candidate = replace(best, **{field: value})
                    score = self._step_mean_crps(step_blocks, candidate)
                    if score < best_score:
                        best = candidate
                        best_score = score
                        improved = True
            if not improved:
                break

        return best

    def _fit_asset_step_calibration(
        self,
        blocks: List[SampleBlock],
        params_by_step: Dict[str, Dict[int, HorizonParams]],
    ) -> Tuple[Dict[str, Dict[str, Dict[int, float]]], Dict[str, Dict[str, Dict[int, float]]]]:
        sigma_result: Dict[str, Dict[str, Dict[int, float]]] = {
            asset: {hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS}
            for asset in self.supported_assets
        }
        tail_result: Dict[str, Dict[str, Dict[int, float]]] = {
            asset: {hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS}
            for asset in self.supported_assets
        }
        for asset in self.supported_assets:
            for hk in HORIZON_KEYS:
                if hk == "24h":
                    mult_grid = [0.50, 0.65, 0.80, 0.95, 1.10, 1.30]
                else:
                    mult_grid = [0.70, 0.85, 1.00, 1.20, 1.40, 1.70]
                tail_mult_grid = [0.70, 0.85, 1.00, 1.20, 1.40]
                for step in ROUND_STEPS[hk]:
                    subset = [b for b in blocks if b.asset == asset and b.horizon_key == hk and b.step == step]
                    if not subset:
                        continue
                    if hk == "1h" and step == 1800 and asset in {"SOL", "ETH"}:
                        mult_grid = [0.75, 0.85, 0.95, 1.00, 1.05, 1.15, 1.30]
                        tail_mult_grid = [0.70, 0.82, 0.92, 1.00, 1.08, 1.20, 1.35]
                    elif hk == "1h" and step == 1800:
                        mult_grid = [0.60, 0.75, 0.90, 1.05, 1.20, 1.40, 1.65]
                        tail_mult_grid = [0.55, 0.75, 0.90, 1.00, 1.15, 1.35, 1.60]
                    elif hk == "24h" and step == 21600:
                        mult_grid = [0.45, 0.60, 0.75, 0.90, 1.05, 1.20, 1.45]
                        tail_mult_grid = [0.55, 0.75, 0.90, 1.00, 1.15, 1.35, 1.60]
                    elif hk == "24h":
                        mult_grid = [0.50, 0.65, 0.80, 0.95, 1.10, 1.30]
                        tail_mult_grid = [0.70, 0.85, 1.00, 1.20, 1.40]
                    else:
                        mult_grid = [0.70, 0.85, 1.00, 1.20, 1.40, 1.70]
                        tail_mult_grid = [0.70, 0.85, 1.00, 1.20, 1.40]

                    best_mult = 1.0
                    best_tail_mult = 1.0
                    best_score = float("inf")
                    for mult in mult_grid:
                        for t_mult in tail_mult_grid:
                            score = self._step_mean_crps(
                                subset,
                                params_by_step[hk][step],
                                sigma_asset_mult=float(mult),
                                tail_weight_mult=float(t_mult),
                            )
                            if hk == "1h" and step == 1800 and asset in {"SOL", "ETH"}:
                                reg = 0.03 * (np.log(max(float(mult), 1e-9)) ** 2 + np.log(max(float(t_mult), 1e-9)) ** 2)
                                score += float(reg)
                            if score < best_score:
                                best_score = score
                                best_mult = float(mult)
                                best_tail_mult = float(t_mult)

                    fine_mult = sorted({max(0.3, best_mult * f) for f in [0.82, 0.92, 1.0, 1.08, 1.20]})
                    fine_tail = sorted({max(0.4, best_tail_mult * f) for f in [0.82, 0.92, 1.0, 1.08, 1.20]})
                    for mult in fine_mult:
                        for t_mult in fine_tail:
                            score = self._step_mean_crps(
                                subset,
                                params_by_step[hk][step],
                                sigma_asset_mult=float(mult),
                                tail_weight_mult=float(t_mult),
                            )
                            if hk == "1h" and step == 1800 and asset in {"SOL", "ETH"}:
                                reg = 0.03 * (np.log(max(float(mult), 1e-9)) ** 2 + np.log(max(float(t_mult), 1e-9)) ** 2)
                                score += float(reg)
                            if score < best_score:
                                best_score = score
                                best_mult = float(mult)
                                best_tail_mult = float(t_mult)

                    sigma_result[asset][hk][step] = best_mult
                    tail_result[asset][hk][step] = best_tail_mult

        return sigma_result, tail_result

    def _fit_target_bucket_overrides(
        self,
        blocks: List[SampleBlock],
        params_by_step: Dict[str, Dict[int, HorizonParams]],
        sigma_by_asset_step: Dict[str, Dict[str, Dict[int, float]]],
        tail_by_asset_step: Dict[str, Dict[str, Dict[int, float]]],
        step_sigma_repair: Dict[str, Dict[int, float]],
        step_tail_repair: Dict[str, Dict[int, float]],
    ) -> Tuple[Dict[str, Dict[str, Dict[int, float]]], Dict[str, Dict[str, Dict[int, float]]]]:
        sigma_override: Dict[str, Dict[str, Dict[int, float]]] = {
            asset: {hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS}
            for asset in self.supported_assets
        }
        tail_override: Dict[str, Dict[str, Dict[int, float]]] = {
            asset: {hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS}
            for asset in self.supported_assets
        }

        sigma_adj_grid = [0.68, 0.78, 0.88, 0.96, 1.00, 1.06, 1.14, 1.24, 1.38]
        tail_adj_grid = [0.55, 0.68, 0.80, 0.90, 1.00, 1.10, 1.25, 1.45, 1.70]

        for asset, hk, step in TARGET_BUCKET_OVERRIDES:
            subset = [b for b in blocks if b.asset == asset and b.horizon_key == hk and b.step == step]
            if not subset:
                continue

            p = params_by_step[hk][step]
            base_sigma = sigma_by_asset_step.get(asset, {}).get(hk, {}).get(step, 1.0) * step_sigma_repair.get(hk, {}).get(step, 1.0)
            base_tail = tail_by_asset_step.get(asset, {}).get(hk, {}).get(step, 1.0) * step_tail_repair.get(hk, {}).get(step, 1.0)

            best_sigma_adj = 1.0
            best_tail_adj = 1.0
            best_score = float("inf")
            for s_adj in sigma_adj_grid:
                for t_adj in tail_adj_grid:
                    ratio_vals: List[np.ndarray] = []
                    mean_vals: List[float] = []
                    for b in subset:
                        mu, sigma, tail_mu, tail_sigma, w_tail = self._predict_arrays(
                            p,
                            b,
                            sigma_asset_mult=float(base_sigma * s_adj),
                            tail_weight_mult=float(base_tail * t_adj),
                        )
                        crps_model = _mixture_crps(mu, sigma, tail_mu, tail_sigma, w_tail, b.y)
                        mu_b = np.zeros_like(b.y)
                        sigma_b = np.maximum(b.sigma_ref, 1e-6)
                        tail_sigma_b = np.maximum(2.5 * sigma_b, 1e-6)
                        crps_base = _mixture_crps(mu_b, sigma_b, mu_b, tail_sigma_b, 0.05, b.y)
                        ratio = crps_model / np.maximum(crps_base, 1e-12)
                        ratio_vals.append(ratio)
                        mean_vals.append(float(np.mean(ratio)))

                    ratios = np.concatenate(ratio_vals) if ratio_vals else np.array([1.0], dtype=np.float64)
                    ratio_mean = float(np.mean(mean_vals)) if mean_vals else 1.0
                    ratio_std = float(np.std(ratios))
                    ratio_p80 = float(np.quantile(ratios, 0.80))

                    # Robust objective:
                    # - lower mean ratio
                    # - penalize volatile ratio and upper-tail underperformance
                    downside_penalty = max(0.0, ratio_p80 - 1.0)
                    reg = 0.012 * (np.log(float(s_adj)) ** 2 + np.log(float(t_adj)) ** 2)
                    score = ratio_mean + 0.20 * ratio_std + 0.55 * downside_penalty + float(reg)
                    if score < best_score:
                        best_score = score
                        best_sigma_adj = float(s_adj)
                        best_tail_adj = float(t_adj)

            sigma_override[asset][hk][step] = best_sigma_adj
            tail_override[asset][hk][step] = best_tail_adj

        return sigma_override, tail_override

    def _fit_all_calibration(
        self,
    ) -> Tuple[
        Dict[str, Dict[int, HorizonParams]],
        Dict[str, Dict[str, Dict[int, float]]],
        Dict[str, Dict[str, Dict[int, float]]],
        Dict[str, Dict[int, float]],
        Dict[str, Dict[int, float]],
        Dict[str, Dict[str, Dict[int, float]]],
        Dict[str, Dict[str, Dict[int, float]]],
        Optional[float],
    ]:
        blocks = self._collect_blocks()
        if not blocks:
            return (
                {hk: {step: HorizonParams(**DEFAULT_PARAMS[hk]) for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS},
                {
                    asset: {hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS}
                    for asset in self.supported_assets
                },
                {
                    asset: {hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS}
                    for asset in self.supported_assets
                },
                {hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS},
                {hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS},
                {
                    asset: {hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS}
                    for asset in self.supported_assets
                },
                {
                    asset: {hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS}
                    for asset in self.supported_assets
                },
                None,
            )

        # Avoid stale state influence while fitting new calibration.
        self.asset_step_sigma_override = {
            asset: {hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS}
            for asset in self.supported_assets
        }
        self.asset_step_tail_override = {
            asset: {hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS}
            for asset in self.supported_assets
        }

        params_by_step = {
            hk: {step: self._fit_step_params(blocks, hk, step) for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS
        }
        sigma_by_asset_step, tail_by_asset_step = self._fit_asset_step_calibration(blocks, params_by_step)
        step_sigma_repair, step_tail_repair = self._fit_step_repairs(
            blocks,
            params_by_step,
            sigma_by_asset_step,
            tail_by_asset_step,
        )
        sigma_by_asset_step = self._apply_pit_sigma_adjustment(
            blocks,
            params_by_step,
            sigma_by_asset_step,
            tail_by_asset_step,
            step_sigma_repair,
            step_tail_repair,
        )
        sigma_override, tail_override = self._fit_target_bucket_overrides(
            blocks,
            params_by_step,
            sigma_by_asset_step,
            tail_by_asset_step,
            step_sigma_repair,
            step_tail_repair,
        )
        self.asset_step_sigma_override = sigma_override
        self.asset_step_tail_override = tail_override

        # Final global validation score: weighted mean CRPS (lower is better).
        weighted_scores = []
        weight_sum = 0.0
        for block in blocks:
            p = params_by_step[block.horizon_key][block.step]
            mult = sigma_by_asset_step.get(block.asset, {}).get(block.horizon_key, {}).get(block.step, 1.0)
            mult *= step_sigma_repair.get(block.horizon_key, {}).get(block.step, 1.0)
            tail_mult = tail_by_asset_step.get(block.asset, {}).get(block.horizon_key, {}).get(block.step, 1.0)
            tail_mult *= step_tail_repair.get(block.horizon_key, {}).get(block.step, 1.0)
            crps_model_mean = self._block_mean_crps(block, p, mult, tail_weight_mult=tail_mult)
            w = HORIZON_ROUND_WEIGHT.get(block.horizon_key, 1.0)
            weighted_scores.append(w * crps_model_mean)
            weight_sum += w

        score = (float(np.sum(weighted_scores)) / weight_sum) if weighted_scores and weight_sum > 0 else None
        return (
            params_by_step,
            sigma_by_asset_step,
            tail_by_asset_step,
            step_sigma_repair,
            step_tail_repair,
            sigma_override,
            tail_override,
            score,
        )

    def _apply_pit_sigma_adjustment(
        self,
        blocks: List[SampleBlock],
        params_by_step: Dict[str, Dict[int, HorizonParams]],
        sigma_by_asset_step: Dict[str, Dict[str, Dict[int, float]]],
        tail_by_asset_step: Dict[str, Dict[str, Dict[int, float]]],
        step_sigma_repair: Dict[str, Dict[int, float]],
        step_tail_repair: Dict[str, Dict[int, float]],
    ) -> Dict[str, Dict[str, Dict[int, float]]]:
        target_var = 1.0 / 12.0
        adjusted = {
            a: {hk: {s: float(v) for s, v in sigma_by_asset_step[a][hk].items()} for hk in HORIZON_KEYS}
            for a in sigma_by_asset_step
        }

        for asset in self.supported_assets:
            for hk in HORIZON_KEYS:
                for step in ROUND_STEPS[hk]:
                    subset = [b for b in blocks if b.asset == asset and b.horizon_key == hk and b.step == step]
                    if not subset:
                        continue

                    pit_vals = []
                    for b in subset:
                        p = params_by_step[hk][step]
                        sm = adjusted[asset][hk][step] * step_sigma_repair.get(hk, {}).get(step, 1.0)
                        tm = tail_by_asset_step.get(asset, {}).get(hk, {}).get(step, 1.0) * step_tail_repair.get(
                            hk, {}
                        ).get(step, 1.0)
                        mu1, s1, mu2, s2, wt = self._predict_arrays(p, b, sm, tail_weight_mult=tm)
                        pit = _mixture_cdf(b.y, mu1, s1, mu2, s2, wt)
                        pit_vals.append(pit)

                    if not pit_vals:
                        continue
                    pits = np.concatenate(pit_vals)
                    v = float(np.var(pits))
                    if not np.isfinite(v) or v <= 0:
                        continue

                    # var > 1/12 => over-confident (too narrow) -> increase sigma
                    # var < 1/12 => under-confident (too wide) -> decrease sigma
                    scale = float(np.clip(np.sqrt(v / target_var), 0.80, 1.25))
                    adjusted[asset][hk][step] = float(np.clip(adjusted[asset][hk][step] * scale, 0.30, 2.20))

        return adjusted

    def _fit_step_repairs(
        self,
        blocks: List[SampleBlock],
        params_by_step: Dict[str, Dict[int, HorizonParams]],
        sigma_by_asset_step: Dict[str, Dict[str, Dict[int, float]]],
        tail_by_asset_step: Dict[str, Dict[str, Dict[int, float]]],
    ) -> Tuple[Dict[str, Dict[int, float]], Dict[str, Dict[int, float]]]:
        sigma_rep: Dict[str, Dict[int, float]] = {hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS}
        tail_rep: Dict[str, Dict[int, float]] = {hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS}

        for hk in HORIZON_KEYS:
            if hk == "1h":
                sigma_grid = [0.85, 0.90, 0.95, 1.00, 1.05, 1.15, 1.25]
                tail_grid = [0.85, 1.00, 1.10, 1.20]
            else:
                sigma_grid = [0.85, 0.95, 1.00, 1.05, 1.15]
                tail_grid = [0.85, 1.00, 1.15]
            for step in ROUND_STEPS[hk]:
                subset = [b for b in blocks if b.horizon_key == hk and b.step == step]
                if not subset:
                    continue
                best_score = float("inf")
                best_sigma = 1.0
                best_tail = 1.0

                for srep in sigma_grid:
                    for trep in tail_grid:
                        crps_vals = []
                        by_asset: Dict[str, List[float]] = {}
                        for b in subset:
                            p = params_by_step[hk][step]
                            sm = sigma_by_asset_step.get(b.asset, {}).get(hk, {}).get(step, 1.0) * srep
                            tm = tail_by_asset_step.get(b.asset, {}).get(hk, {}).get(step, 1.0) * trep
                            c = self._block_mean_crps(b, p, sm, tail_weight_mult=tm)
                            crps_vals.append(c)
                            by_asset.setdefault(b.asset, []).append(c)

                        asset_means = [float(np.mean(vals)) for vals in by_asset.values() if vals]
                        dispersion_penalty = float(np.std(asset_means)) if len(asset_means) > 1 else 0.0
                        score = float(np.mean(crps_vals)) + 0.06 * dispersion_penalty
                        if score < best_score:
                            best_score = score
                            best_sigma = float(srep)
                            best_tail = float(trep)

                sigma_rep[hk][step] = best_sigma
                tail_rep[hk][step] = best_tail

        return sigma_rep, tail_rep

    def _maybe_refresh_calibration(self) -> None:
        now = datetime.now(timezone.utc)
        if self.last_calibration_at and (now - self.last_calibration_at) < self.refresh_interval:
            return

        (
            params,
            sigma_by_asset_step,
            tail_by_asset_step,
            step_sigma_repair,
            step_tail_repair,
            sigma_override,
            tail_override,
            score,
        ) = self._fit_all_calibration()
        self.params_by_step = params
        self.asset_step_sigma = sigma_by_asset_step
        self.asset_step_tail_weight = tail_by_asset_step
        self.step_sigma_repair = step_sigma_repair
        self.step_tail_repair = step_tail_repair
        self.asset_step_sigma_override = sigma_override
        self.asset_step_tail_override = tail_override
        self.last_calibration_score = score
        self.last_calibration_at = now

    def _estimate_live_stats(self, asset: str, step: int) -> Tuple[float, float, float]:
        """
        Returns (mu_ref, sigma_ref, vol_ratio) for requested step.
        If step-level data is unavailable, uses 5m fallback with Brownian scaling.
        """
        prices = self._fetch_prices(asset, days=3, resolution=step)
        native_step = step

        if len(prices) < 20:
            # Fallback to 5m series and scale to requested step.
            prices = self._fetch_prices(asset, days=3, resolution=300)
            native_step = 300

        if len(prices) < 20:
            return 0.0, self.default_sigma_by_asset.get(asset, 1.0), 1.0

        returns = np.diff(prices)
        if len(returns) < 10:
            return 0.0, self.default_sigma_by_asset.get(asset, 1.0), 1.0

        long_win = max(16, int((3 * 3600) // native_step))
        short_win = max(4, int((1 * 3600) // native_step))

        long_slice = returns[-min(len(returns), long_win) :]
        short_slice = returns[-min(len(returns), short_win) :]
        ewma_sigma = _ewma_volatility(returns, alpha=0.12)
        sigma_ewma = float(max(ewma_sigma[-1], 1e-6)) if len(ewma_sigma) else 1e-6

        mu = float(np.mean(long_slice))
        sigma_long = max(float(np.std(long_slice)), 1e-6)
        sigma = max(0.55 * sigma_long + 0.45 * sigma_ewma, 1e-6)
        vol_short = max(float(np.std(short_slice)), 1e-6)
        vol_ratio = float(np.clip((vol_short / sigma_long) * (sigma_ewma / sigma_long), 0.4, 2.5))

        if native_step != step:
            scale = step / float(native_step)
            mu *= scale
            sigma *= np.sqrt(scale)

        return mu, sigma, vol_ratio

    def _global_vol_factor(self, step: int) -> float:
        now = datetime.now(timezone.utc)
        if self._global_vol_cache_at and (now - self._global_vol_cache_at) < timedelta(minutes=5):
            if step in self._global_vol_factor_cache:
                return self._global_vol_factor_cache[step]

        ratios = []
        for a in self.supported_assets:
            px = self._fetch_prices(a, days=1, resolution=step)
            if len(px) < 20:
                continue
            r = np.diff(px)
            if len(r) < 8:
                continue
            short_n = max(3, min(len(r), int((30 * 60) // step)))
            long_n = max(short_n + 2, min(len(r), int((6 * 3600) // step)))
            s_short = float(np.std(r[-short_n:]))
            s_long = float(np.std(r[-long_n:]))
            if s_short > 0 and s_long > 0:
                ratios.append(s_short / s_long)

        factor = float(np.clip(np.median(ratios), 0.85, 1.25)) if ratios else 1.0
        self._global_vol_factor_cache[step] = factor
        self._global_vol_cache_at = now
        return factor

    def _intraday_seasonality_multiplier(self, horizon_key: str, now_utc: Optional[datetime] = None) -> float:
        if horizon_key != "1h":
            return 1.0
        t = now_utc or datetime.now(timezone.utc)
        h = t.hour
        # US cash open overlap and post-open turbulence.
        if 13 <= h < 17:
            return 1.10
        if 7 <= h < 10:
            return 1.05
        return 1.00

    def _fallback_distributions(self, asset: str, horizon: int, step: int) -> List[Dict[str, Any]]:
        count = max(1, horizon // max(step, 1))
        sigma = max(self.default_sigma_by_asset.get(asset, 1.0), 1e-3)
        hk = _horizon_key(horizon)
        p = self.params_by_step.get(hk, {}).get(step, HorizonParams(**DEFAULT_PARAMS[hk]))
        tail_mult = self.asset_step_tail_weight.get(asset, {}).get(hk, {}).get(step, 1.0)
        tail_mult *= self.step_tail_repair.get(hk, {}).get(step, 1.0)
        w_tail = float(np.clip(p.tail_weight * tail_mult, 0.01, 0.35))

        out: List[Dict[str, Any]] = []
        for k in range(1, count + 1):
            sigma_k = sigma * (1.0 + 0.02 * (k - 1))
            out.append(
                {
                    "step": k * step,
                    "type": "mixture",
                    "components": [
                        {
                            "density": {
                                "type": "builtin",
                                "name": "norm",
                                "params": {"loc": 0.0, "scale": float(max(sigma_k, 1e-6))},
                            },
                            "weight": float(1.0 - w_tail),
                        },
                        {
                            "density": {
                                "type": "builtin",
                                "name": "norm",
                                "params": {"loc": 0.0, "scale": float(max(sigma_k * p.tail_sigma_mult, 1e-6))},
                            },
                            "weight": float(w_tail),
                        },
                    ],
                }
            )
        return out

    def predict(self, asset: str, horizon: int, step: int) -> List[Dict[str, Any]]:
        if step <= 0 or horizon <= 0 or horizon < step:
            return []

        try:
            self._maybe_refresh_calibration()

            hk = _horizon_key(horizon)
            if asset not in SUPPORTED_ASSETS_BY_HORIZON[hk]:
                return []
            params = self.params_by_step.get(hk, {}).get(step, HorizonParams(**DEFAULT_PARAMS[hk]))
            asset_sigma = self.asset_step_sigma.get(asset, {}).get(hk, {}).get(step, 1.0)
            asset_sigma *= self.step_sigma_repair.get(hk, {}).get(step, 1.0)
            if hk == "24h":
                asset_sigma = float(np.clip(asset_sigma, 0.60, 1.20))
            else:
                asset_sigma = float(np.clip(asset_sigma, 0.75, 1.35))
            tail_mult = self.asset_step_tail_weight.get(asset, {}).get(hk, {}).get(step, 1.0)
            tail_mult *= self.step_tail_repair.get(hk, {}).get(step, 1.0)
            sigma_override, tail_override = self._bucket_override(asset, hk, step)
            asset_sigma *= sigma_override
            tail_mult *= tail_override

            mu_ref, sigma_ref, vol_ratio = self._estimate_live_stats(asset, step)

            if not np.isfinite(mu_ref) or not np.isfinite(sigma_ref) or sigma_ref <= 0:
                return self._fallback_distributions(asset, horizon, step)

            tail_cap_live = 0.45 if hk == "1h" else 0.35
            w_tail = float(np.clip(params.tail_weight * tail_mult, 0.01, tail_cap_live))
            global_vol = self._global_vol_factor(step)
            if hk == "1h":
                global_vol = 1.0 + 0.5 * (global_vol - 1.0)
            elif hk == "24h":
                global_vol = 1.0 + 0.20 * (global_vol - 1.0)
            season_mult = self._intraday_seasonality_multiplier(hk)
            live_skew = float(np.clip(mu_ref / max(sigma_ref, 1e-9), -2.0, 2.0))
            downside_proxy = float(np.clip(0.5 + 0.25 * (vol_ratio - 1.0), 0.0, 1.0))
            w_tail = float(np.clip(w_tail * (1.0 + 0.8 * max(0.0, downside_proxy - 0.5)), 0.01, 0.40))
            if hk == "24h" and step in (3600, 21600, 86400):
                asset_sigma *= 0.90
                w_tail *= 0.80
            if hk == "24h" and asset == "BTC":
                asset_sigma = min(asset_sigma, 1.00)
                w_tail = min(w_tail, 0.10)
            if hk == "24h" and asset == "XAUT":
                asset_sigma = min(asset_sigma, 0.98)
                w_tail = min(w_tail, 0.09)

            num_segments = horizon // step
            outputs: List[Dict[str, Any]] = []

            for k in range(1, num_segments + 1):
                mu_k = params.mean_shrinkage * mu_ref
                regime_factor = float(np.power(vol_ratio, params.regime_beta))
                sigma_k = (
                    params.sigma_multiplier
                    * asset_sigma
                    * sigma_ref
                    * (1.0 + params.horizon_slope * (k - 1))
                    * regime_factor
                    * global_vol
                    * season_mult
                )
                sigma_k = float(max(sigma_k, 1e-6))
                sigma_tail = float(max(sigma_k * params.tail_sigma_mult, 1e-6))
                skew_coeff = 0.25 if live_skew < 0 else 0.18
                tail_mu_k = float(mu_k + live_skew * skew_coeff * sigma_k)

                outputs.append(
                    {
                        "step": k * step,
                        "type": "mixture",
                        "components": [
                            {
                                "density": {
                                    "type": "builtin",
                                    "name": "norm",
                                    "params": {"loc": float(mu_k), "scale": sigma_k},
                                },
                                "weight": float(1.0 - w_tail),
                            },
                            {
                                "density": {
                                    "type": "builtin",
                                    "name": "norm",
                                    "params": {"loc": tail_mu_k, "scale": sigma_tail},
                                },
                                "weight": float(w_tail),
                            },
                        ],
                    }
                )

            if not outputs:
                return self._fallback_distributions(asset, horizon, step)

            return outputs

        except Exception:
            # Hard safety net: never return invalid / missing predictions.
            return self._fallback_distributions(asset, horizon, step)


# Competition entry point
Tracker = GaussianStepTracker
