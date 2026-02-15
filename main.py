"""
CrunchDAO Synth Competition - CRPS-Optimized Student-t Tracker.

Student-t distribution version for better tail modeling:
- Heavy-tailed distributions for crypto volatility
- Asset x horizon degrees-of-freedom calibration
- Single distribution (simpler than mixture)
- Robust CRPS optimization
"""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from crunch_synth import TrackerBase
from scipy import special, stats

try:
    from crunch_synth import pricedb
except Exception:  # pragma: no cover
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
    "1h": 6.0,
    "24h": 1.0,
}

# Default degrees of freedom for Student-t
# Lower df = heavier tails (more extreme events expected)
ASSET_DF_PRIORS: Dict[str, Dict[str, float]] = {
    "BTC": {"1h": 4.0, "24h": 5.0},
    "SOL": {"1h": 3.5, "24h": 4.5},  # More volatile
    "ETH": {"1h": 4.0, "24h": 5.0},
    "XAUT": {"1h": 6.0, "24h": 8.0},  # Less volatile, closer to normal
    "SPYX": {"1h": 7.0, "24h": 10.0},
    "NVDAX": {"1h": 5.0, "24h": 6.0},
    "TSLAX": {"1h": 4.5, "24h": 5.5},
    "AAPLX": {"1h": 6.0, "24h": 7.0},
    "GOOGLX": {"1h": 6.0, "24h": 7.0},
}

DEFAULT_PARAMS = {
    "1h": {
        "mean_shrinkage": 0.10,
        "sigma_multiplier": 1.15,
        "horizon_slope": 0.015,
        "df": 4.5,
        "regime_beta": 0.50,
    },
    "24h": {
        "mean_shrinkage": 0.20,
        "sigma_multiplier": 1.10,
        "horizon_slope": 0.008,
        "df": 6.0,
        "regime_beta": 0.35,
    },
}


@dataclass(frozen=True)
class HorizonParams:
    mean_shrinkage: float
    sigma_multiplier: float
    horizon_slope: float
    df: float  # degrees of freedom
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
    y: np.ndarray


def _horizon_key(horizon: int) -> str:
    return "1h" if horizon <= HORIZON_1H else "24h"


def _student_t_crps(mu: np.ndarray, sigma: np.ndarray, df: float, y: np.ndarray) -> np.ndarray:
    """
    CRPS for Student-t distribution using numerical integration approximation.
    For large df (>30), approaches Gaussian CRPS.
    """
    df = float(np.clip(df, 2.1, 50.0))
    sigma = np.maximum(sigma, 1e-12)

    # Standardize
    z = (y - mu) / sigma

    # For Student-t CRPS, we use the formula:
    # CRPS = sigma * [z * (2*F(z) - 1) + 2*f(z) * ((df+z^2)/(df-1)) - 2*sqrt(df)/(df-1) * beta(0.5, df/2)]
    # where F is CDF, f is PDF, beta is beta function

    # CDF and PDF
    F_z = stats.t.cdf(z, df)
    f_z = stats.t.pdf(z, df)

    # Beta function term
    beta_term = special.beta(0.5, df / 2.0)

    # CRPS formula
    term1 = z * (2.0 * F_z - 1.0)
    term2 = 2.0 * f_z * (df + z * z) / (df - 1.0)
    term3 = 2.0 * np.sqrt(df) / (df - 1.0) * beta_term

    crps = sigma * (term1 + term2 - term3)
    return crps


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
    if len(values) == 0:
        return np.array([], dtype=np.float64)
    alpha = float(np.clip(alpha, 0.01, 0.5))
    v = np.zeros(len(values), dtype=np.float64)
    v[0] = values[0] * values[0]
    for i in range(1, len(values)):
        r2 = values[i] * values[i]
        v[i] = alpha * r2 + (1.0 - alpha) * v[i - 1]
    return np.sqrt(np.maximum(v, 1e-12))


def _baseline_block_crps(block: SampleBlock) -> np.ndarray:
    """Baseline: Student-t with df=5"""
    mu_b = np.zeros_like(block.y)
    sigma_b = np.maximum(block.sigma_ref, 1e-6)
    return _student_t_crps(mu_b, sigma_b, 5.0, block.y)


class StudentTTracker(TrackerBase):
    def __init__(self):
        super().__init__()

        self.supported_assets = list(DEFAULT_SUPPORTED_ASSETS)

        self.history_days = 16
        self.eval_days = 7
        self.refresh_interval = timedelta(hours=24)
        self.max_samples_per_lead = 500

        self.params_by_step: Dict[str, Dict[int, HorizonParams]] = {
            hk: {step: HorizonParams(**DEFAULT_PARAMS[hk]) for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS
        }

        # Asset-specific sigma multipliers
        self.asset_step_sigma: Dict[str, Dict[str, Dict[int, float]]] = {
            asset: {hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS}
            for asset in self.supported_assets
        }

        # Asset-specific degrees of freedom
        self.asset_step_df: Dict[str, Dict[str, Dict[int, float]]] = {
            asset: {
                hk: {step: ASSET_DF_PRIORS.get(asset, {}).get(hk, DEFAULT_PARAMS[hk]["df"]) for step in ROUND_STEPS[hk]}
                for hk in HORIZON_KEYS
            }
            for asset in self.supported_assets
        }

        # Step-level repairs
        self.step_sigma_repair: Dict[str, Dict[int, float]] = {
            hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS
        }
        self.step_df_repair: Dict[str, Dict[int, float]] = {
            hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS
        }

        self.default_sigma_by_asset: Dict[str, float] = {asset: 1.0 for asset in self.supported_assets}

        self.last_calibration_at: Optional[datetime] = None
        self.last_calibration_score: Optional[float] = None

        self._price_cache: Dict[Tuple[str, int, int], np.ndarray] = {}
        self._latest_blocks: List[SampleBlock] = []
        self._global_vol_cache_at: Optional[datetime] = None
        self._global_vol_factor_cache: Dict[int, float] = {}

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

        if n <= max(long_win, short_win) + k_max + 2:
            return None

        mean_long, std_long = _rolling_mean_std(returns, long_win)
        _, std_short = _rolling_mean_std(returns, short_win)
        ewma_sigma = _ewma_volatility(returns, alpha=0.12)

        if len(mean_long) == 0 or len(std_long) == 0 or len(std_short) == 0 or len(ewma_sigma) == 0:
            return None

        start_anchor = max(long_win - 1, short_win - 1)
        end_anchor = n - k_max - 1
        if end_anchor <= start_anchor:
            return None

        eval_anchors = int((self.eval_days * SECONDS_PER_DAY) // step)
        start_anchor = max(start_anchor, end_anchor - eval_anchors)

        lead_all: List[np.ndarray] = []
        mu_all: List[np.ndarray] = []
        sigma_all: List[np.ndarray] = []
        vol_ratio_all: List[np.ndarray] = []
        skew_all: List[np.ndarray] = []
        y_all: List[np.ndarray] = []

        for lead in range(1, k_max + 1):
            i_idx = np.arange(start_anchor, end_anchor + 1, dtype=np.int64)
            valid = i_idx + lead < n
            i_idx = i_idx[valid]
            if len(i_idx) == 0:
                continue

            if len(i_idx) > self.max_samples_per_lead:
                take = np.linspace(0, len(i_idx) - 1, self.max_samples_per_lead, dtype=np.int64)
                i_idx = i_idx[take]

            j_long = i_idx - (long_win - 1)
            j_short = i_idx - (short_win - 1)

            mu_ref = mean_long[j_long]
            sigma_roll = np.maximum(std_long[j_long], 1e-6)
            sigma_ewma = np.maximum(ewma_sigma[i_idx], 1e-6)
            sigma_ref = np.maximum(0.50 * sigma_roll + 0.50 * sigma_ewma, 1e-6)
            short_std = np.maximum(std_short[j_short], 1e-6)
            vol_ratio = np.clip((short_std / sigma_roll) * (sigma_ewma / sigma_roll), 0.4, 2.5)
            skew_ref = np.clip(mu_ref / sigma_ref, -2.5, 2.5)

            y = returns[i_idx + lead]

            lead_all.append(np.full_like(mu_ref, float(lead), dtype=np.float64))
            mu_all.append(mu_ref)
            sigma_all.append(sigma_ref)
            vol_ratio_all.append(vol_ratio)
            skew_all.append(skew_ref)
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
            y=np.concatenate(y_all),
        )

    def _collect_blocks(self) -> List[SampleBlock]:
        self._price_cache.clear()
        blocks: List[SampleBlock] = []

        all_allowed_assets = set(SUPPORTED_ASSETS_BY_HORIZON["1h"]) | set(SUPPORTED_ASSETS_BY_HORIZON["24h"])
        for asset in self.supported_assets:
            if asset not in all_allowed_assets:
                continue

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
        df_mult: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        mu = params.mean_shrinkage * block.mu_ref

        regime_factor = np.power(block.vol_ratio, params.regime_beta)
        sigma = (
            params.sigma_multiplier
            * sigma_asset_mult
            * block.sigma_ref
            * (1.0 + params.horizon_slope * (block.lead - 1.0))
            * regime_factor
        )
        sigma = np.maximum(sigma, 1e-6)

        df = float(np.clip(params.df * df_mult, 2.1, 50.0))

        return mu, sigma, df

    def _fit_step_params(self, blocks: List[SampleBlock], horizon_key: str, step: int) -> HorizonParams:
        step_blocks = [b for b in blocks if b.horizon_key == horizon_key and b.step == step]
        if not step_blocks:
            return HorizonParams(**DEFAULT_PARAMS[horizon_key])

        if horizon_key == "1h":
            mean_grid = [0.05, 0.10, 0.20]
            sigma_grid = [0.95, 1.05, 1.15, 1.30]
            df_grid = [3.0, 4.0, 5.0, 7.0]
        else:
            mean_grid = [0.10, 0.20, 0.35]
            sigma_grid = [0.80, 0.95, 1.10]
            df_grid = [4.0, 6.0, 8.0, 12.0]

        slope_grid = [0.0, 0.01, 0.02]
        regime_grid = [0.0, 0.4, 0.8]

        default = HorizonParams(**DEFAULT_PARAMS[horizon_key])
        best = default
        best_score = float("inf")
        baseline_by_block = {id(b): max(float(np.mean(_baseline_block_crps(b))), 1e-9) for b in step_blocks}

        # Grid search
        for mean_shrinkage in mean_grid:
            for sigma_multiplier in sigma_grid:
                for df in df_grid:
                    for horizon_slope in slope_grid:
                        for regime_beta in regime_grid:
                            candidate = HorizonParams(
                                mean_shrinkage=mean_shrinkage,
                                sigma_multiplier=sigma_multiplier,
                                horizon_slope=horizon_slope,
                                df=df,
                                regime_beta=regime_beta,
                            )

                            ratio_acc = []
                            for block in step_blocks:
                                mu, sigma, df_use = self._predict_arrays(
                                    params=candidate,
                                    block=block,
                                    sigma_asset_mult=1.0,
                                    df_mult=1.0,
                                )
                                crps_model_mean = float(np.mean(_student_t_crps(mu, sigma, df_use, block.y)))
                                ratio_acc.append(crps_model_mean / baseline_by_block[id(block)])

                            score = float(np.mean(ratio_acc))
                            if score < best_score:
                                best_score = score
                                best = candidate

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
        df_result: Dict[str, Dict[str, Dict[int, float]]] = {
            asset: {hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS}
            for asset in self.supported_assets
        }

        for asset in self.supported_assets:
            for hk in HORIZON_KEYS:
                sigma_grid = [0.70, 0.85, 1.00, 1.15, 1.35]
                df_mult_grid = [0.70, 0.85, 1.00, 1.20, 1.50]

                for step in ROUND_STEPS[hk]:
                    subset = [b for b in blocks if b.asset == asset and b.horizon_key == hk and b.step == step]
                    if not subset:
                        continue
                    baseline_by_block = {id(b): max(float(np.mean(_baseline_block_crps(b))), 1e-9) for b in subset}

                    best_sigma = 1.0
                    best_df = 1.0
                    best_score = float("inf")

                    for sigma_mult in sigma_grid:
                        for df_mult in df_mult_grid:
                            ratio_acc = []
                            for block in subset:
                                mu, sigma, df_use = self._predict_arrays(
                                    params=params_by_step[hk][step],
                                    block=block,
                                    sigma_asset_mult=sigma_mult,
                                    df_mult=df_mult,
                                )
                                crps_model_mean = float(np.mean(_student_t_crps(mu, sigma, df_use, block.y)))
                                ratio_acc.append(crps_model_mean / baseline_by_block[id(block)])

                            score = float(np.mean(ratio_acc))
                            if score < best_score:
                                best_score = score
                                best_sigma = float(sigma_mult)
                                best_df = float(df_mult)

                    sigma_result[asset][hk][step] = best_sigma
                    df_result[asset][hk][step] = best_df

        return sigma_result, df_result

    def _fit_all_calibration(
        self,
    ) -> Tuple[
        Dict[str, Dict[int, HorizonParams]],
        Dict[str, Dict[str, Dict[int, float]]],
        Dict[str, Dict[str, Dict[int, float]]],
        Dict[str, Dict[int, float]],
        Dict[str, Dict[int, float]],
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
                None,
            )

        params_by_step = {
            hk: {step: self._fit_step_params(blocks, hk, step) for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS
        }
        sigma_by_asset_step, df_by_asset_step = self._fit_asset_step_calibration(blocks, params_by_step)

        # Calculate score
        weighted_scores = []
        weight_sum = 0.0
        baseline_by_block = {id(b): max(float(np.mean(_baseline_block_crps(b))), 1e-9) for b in blocks}
        for block in blocks:
            p = params_by_step[block.horizon_key][block.step]
            sigma_mult = sigma_by_asset_step.get(block.asset, {}).get(block.horizon_key, {}).get(block.step, 1.0)
            df_mult = df_by_asset_step.get(block.asset, {}).get(block.horizon_key, {}).get(block.step, 1.0)
            mu, sigma, df_use = self._predict_arrays(p, block, sigma_mult, df_mult)
            crps_model_mean = float(np.mean(_student_t_crps(mu, sigma, df_use, block.y)))
            ratio = crps_model_mean / baseline_by_block[id(block)]
            w = HORIZON_ROUND_WEIGHT.get(block.horizon_key, 1.0)
            weighted_scores.append(w * ratio)
            weight_sum += w

        score = (float(np.sum(weighted_scores)) / weight_sum) if weighted_scores and weight_sum > 0 else None

        # Dummy step repairs (not implemented for simplicity)
        step_sigma_repair = {hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS}
        step_df_repair = {hk: {step: 1.0 for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS}

        return params_by_step, sigma_by_asset_step, df_by_asset_step, step_sigma_repair, step_df_repair, score

    def _maybe_refresh_calibration(self) -> None:
        now = datetime.now(timezone.utc)
        if self.last_calibration_at and (now - self.last_calibration_at) < self.refresh_interval:
            return

        params, sigma_by_asset_step, df_by_asset_step, step_sigma_repair, step_df_repair, score = (
            self._fit_all_calibration()
        )
        self.params_by_step = params
        self.asset_step_sigma = sigma_by_asset_step
        self.asset_step_df = df_by_asset_step
        self.step_sigma_repair = step_sigma_repair
        self.step_df_repair = step_df_repair
        self.last_calibration_score = score
        self.last_calibration_at = now

    def _estimate_live_stats(self, asset: str, step: int) -> Tuple[float, float, float]:
        prices = self._fetch_prices(asset, days=3, resolution=step)
        native_step = step

        if len(prices) < 20:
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
        sigma = max(0.50 * sigma_long + 0.50 * sigma_ewma, 1e-6)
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

    def _fallback_distributions(self, asset: str, horizon: int, step: int) -> List[Dict[str, Any]]:
        count = max(1, horizon // max(step, 1))
        sigma = max(self.default_sigma_by_asset.get(asset, 1.0), 1e-3)
        hk = _horizon_key(horizon)
        p = self.params_by_step.get(hk, {}).get(step, HorizonParams(**DEFAULT_PARAMS[hk]))
        df = float(np.clip(p.df, 2.1, 50.0))

        out: List[Dict[str, Any]] = []
        for k in range(1, count + 1):
            sigma_k = sigma * (1.0 + 0.02 * (k - 1))
            out.append(
                {
                    "step": k * step,
                    "type": "builtin",
                    "name": "t",
                    "params": {
                        "loc": 0.0,
                        "scale": float(max(sigma_k, 1e-6)),
                        "df": df,
                    },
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
            asset_df_mult = self.asset_step_df.get(asset, {}).get(hk, {}).get(step, 1.0)

            mu_ref, sigma_ref, vol_ratio = self._estimate_live_stats(asset, step)

            if not np.isfinite(mu_ref) or not np.isfinite(sigma_ref) or sigma_ref <= 0:
                return self._fallback_distributions(asset, horizon, step)

            global_vol = self._global_vol_factor(step)
            if hk == "1h":
                global_vol = 1.0 + 0.5 * (global_vol - 1.0)
            elif hk == "24h":
                global_vol = 1.0 + 0.20 * (global_vol - 1.0)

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
                )
                sigma_k = float(max(sigma_k, 1e-6))

                df_k = float(np.clip(params.df * asset_df_mult, 2.1, 50.0))

                outputs.append(
                    {
                        "step": k * step,
                        "type": "builtin",
                        "name": "t",
                        "params": {
                            "loc": float(mu_k),
                            "scale": sigma_k,
                            "df": df_k,
                        },
                    }
                )

            if not outputs:
                return self._fallback_distributions(asset, horizon, step)

            return outputs

        except Exception:
            return self._fallback_distributions(asset, horizon, step)


# Competition entry point
Tracker = StudentTTracker
