"""
CrunchDAO Synth Competition - Hybrid CRPS-Optimized Tracker.

GARCH-LSTM for BTC, SOL, ETH - Student-t for other assets.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from crunch_synth import TrackerBase
from scipy import special, stats

try:
    from crunch_synth import pricedb
except Exception:
    pricedb = None


# ============================================================================
# PyTorch / GARCH-LSTM Configuration
# ============================================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEFAULT_NUM_HORIZONS = 48
MODEL_RESOLUTION = 5 * 60  # 5 minutes

DEFAULT_MODEL_DIR = Path(__file__).parent / "resources"

# ============================================================================
# GPU-Accelerated CEEMDAN Feature Extractor
# ============================================================================


class CEEMDANFeatureExtractor:
    """
    GPU-Accelerated CEEMDAN (Complete Ensemble Empirical Mode Decomposition with Adaptive Noise).

    Decomposes time series into Intrinsic Mode Functions (IMFs) using PyTorch for GPU acceleration.
    This is a simplified, fast approximation suitable for real-time inference.
    """

    def __init__(self, max_imfs: int = 6, n_ensembles: int = 50, noise_std: float = 0.2, device: str = "cpu"):
        self.max_imfs = max_imfs
        self.n_ensembles = n_ensembles
        self.noise_std = noise_std
        self.device = torch.device(device)

    def _find_extrema(self, signal: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Find local maxima and minima indices."""
        diff_signal = signal[1:] - signal[:-1]
        sign_changes = torch.sign(diff_signal[1:]) - torch.sign(diff_signal[:-1])

        # Maxima: sign changes from + to -
        maxima = torch.where(sign_changes < 0)[0] + 1
        # Minima: sign changes from - to +
        minima = torch.where(sign_changes > 0)[0] + 1

        return maxima, minima

    def _sift(self, signal: torch.Tensor, max_iter: int = 100) -> torch.Tensor:
        """Single sifting iteration to extract one IMF."""
        h = signal.clone()

        for _ in range(max_iter):
            maxima_idx, minima_idx = self._find_extrema(h)

            if len(maxima_idx) < 2 or len(minima_idx) < 2:
                break

            # Simple cubic interpolation approximation using linear interpolation
            # (Full cubic spline is complex on GPU, linear is fast and good enough)
            t = torch.arange(len(h), dtype=torch.float32, device=self.device)

            # Upper envelope
            upper_env = torch.zeros_like(h)
            if len(maxima_idx) > 0:
                upper_env = torch.nn.functional.interpolate(
                    h[maxima_idx].unsqueeze(0).unsqueeze(0), size=len(h), mode="linear", align_corners=True
                ).squeeze()

            # Lower envelope
            lower_env = torch.zeros_like(h)
            if len(minima_idx) > 0:
                lower_env = torch.nn.functional.interpolate(
                    h[minima_idx].unsqueeze(0).unsqueeze(0), size=len(h), mode="linear", align_corners=True
                ).squeeze()

            # Mean envelope
            mean_env = (upper_env + lower_env) / 2

            # Extract IMF candidate
            h_new = h - mean_env

            # Stop criterion: if std deviation is small enough
            sd = torch.sum((h - h_new) ** 2) / (torch.sum(h**2) + 1e-10)
            if sd < 0.3:
                break

            h = h_new

        return h

    def decompose(self, signal: np.ndarray) -> np.ndarray:
        """
        Decompose signal into IMFs using CEEMDAN.

        Args:
            signal: 1D numpy array

        Returns:
            imfs: (N, max_imfs) array where each column is an IMF
        """
        signal_tensor = torch.tensor(signal, dtype=torch.float32, device=self.device)
        n = len(signal)

        imfs = []
        residue = signal_tensor.clone()

        for imf_idx in range(self.max_imfs):
            # Ensemble averaging with added noise
            ensemble_modes = []

            for _ in range(self.n_ensembles):
                # Add white noise
                noise = torch.randn_like(residue) * self.noise_std * torch.std(residue)
                noisy_signal = residue + noise

                # Sift to get IMF
                mode = self._sift(noisy_signal)
                ensemble_modes.append(mode)

            # Average ensemble
            imf = torch.stack(ensemble_modes).mean(dim=0)
            imfs.append(imf)

            # Update residue
            residue = residue - imf

            # Stop if residue is monotonic or too small
            if torch.std(residue) < 1e-6 * torch.std(signal_tensor):
                break

        # Pad if we got fewer IMFs than max_imfs
        while len(imfs) < self.max_imfs:
            imfs.append(torch.zeros(n, device=self.device))

        # Stack and convert to numpy
        imfs_tensor = torch.stack(imfs[: self.max_imfs], dim=1)  # (N, max_imfs)
        return imfs_tensor.cpu().numpy()


# ============================================================================
# Kalman Filter for Time Series Derivatives (State Space Model)
# ============================================================================


class KalmanDerivativeFilter:
    """
    Kalman Filter for estimating derivatives (velocity, acceleration) of time series.

    Uses a State Space Model (SSM) where:
    - State: [value, velocity, acceleration]
    - Observation: value

    This provides smooth, optimal estimates of derivatives even in noisy data.
    GPU-accelerated using PyTorch.
    """

    def __init__(self, process_noise: float = 1e-5, measurement_noise: float = 1e-4, device: str = "cpu"):
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.device = torch.device(device)

    def filter(self, observations: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Apply Kalman filter to estimate derivatives.

        Args:
            observations: (batch, seq_len) tensor

        Returns:
            values: (batch, seq_len) filtered values
            velocity: (batch, seq_len) first derivative estimates
            acceleration: (batch, seq_len) second derivative estimates
        """
        batch_size, seq_len = observations.shape

        # State transition matrix (constant velocity model)
        # x_k = F @ x_{k-1} + w, where x = [value, velocity, acceleration]
        dt = 1.0  # Time step
        F = torch.tensor(
            [[1.0, dt, 0.5 * dt**2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]], dtype=torch.float32, device=self.device
        )

        # Observation matrix (we only observe value)
        H = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=self.device)

        # Process noise covariance
        Q = torch.eye(3, device=self.device) * self.process_noise

        # Measurement noise covariance
        R = torch.tensor([[self.measurement_noise]], dtype=torch.float32, device=self.device)

        # Initialize state and covariance
        x = torch.zeros(batch_size, 3, 1, device=self.device)  # [value, vel, acc]
        P = torch.eye(3, device=self.device).unsqueeze(0).repeat(batch_size, 1, 1) * 1.0

        # Storage
        filtered_values = []
        filtered_velocity = []
        filtered_acceleration = []

        for t in range(seq_len):
            # Prediction step
            x = F @ x
            P = F @ P @ F.T + Q

            # Update step
            z = observations[:, t : t + 1].unsqueeze(-1)  # (batch, 1, 1)

            # Innovation
            y = z - H @ x  # (batch, 1, 1)

            # Innovation covariance
            S = H @ P @ H.T + R  # (batch, 1, 1)

            # Kalman gain
            K = P @ H.T @ torch.inverse(S)  # (batch, 3, 1)

            # State update
            x = x + K @ y

            # Covariance update
            I = torch.eye(3, device=self.device).unsqueeze(0)
            P = (I - K @ H) @ P

            # Store estimates
            filtered_values.append(x[:, 0, 0])
            filtered_velocity.append(x[:, 1, 0])
            filtered_acceleration.append(x[:, 2, 0])

        return (
            torch.stack(filtered_values, dim=1),
            torch.stack(filtered_velocity, dim=1),
            torch.stack(filtered_acceleration, dim=1),
        )


# ============================================================================
# GARCH Layer
# ============================================================================


class GARCHLayer(nn.Module):
    """GARCH(1,1) variance model."""

    def __init__(self, init_omega: float = 0.00001, init_alpha: float = 0.1, init_beta: float = 0.85):
        super().__init__()
        self.omega_raw = nn.Parameter(torch.tensor(np.log(init_omega), dtype=torch.float32))
        self.alpha_raw = nn.Parameter(torch.tensor(init_alpha, dtype=torch.float32))
        self.beta_raw = nn.Parameter(torch.tensor(init_beta, dtype=torch.float32))

    @property
    def omega(self) -> torch.Tensor:
        return torch.exp(self.omega_raw)

    @property
    def alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.alpha_raw) * 0.5

    @property
    def beta(self) -> torch.Tensor:
        return torch.sigmoid(self.beta_raw) * 0.99

    def forward(self, returns: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = returns.shape
        omega, alpha, beta = self.omega, self.alpha, self.beta
        uncond_var = torch.clamp(omega / (1 - alpha - beta + 1e-8), min=1e-10, max=1.0)

        variance_list = [uncond_var.expand(batch_size)]
        for t in range(1, seq_len):
            var_t = omega + alpha * returns[:, t - 1] ** 2 + beta * variance_list[-1]
            variance_list.append(var_t)

        return torch.stack(variance_list, dim=1)

    def get_volatility(self, returns: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(self.forward(returns) + 1e-8)


# ============================================================================
# GARCH-LSTM Model (Simplified)
# ============================================================================


class GARCHLSTMModel(nn.Module):
    """GARCH-LSTM model with optional CEEMDAN and Kalman Filter for BTC, SOL, ETH."""

    def __init__(
        self,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_horizons: int = DEFAULT_NUM_HORIZONS,
        norm_mean: float = 0.0,
        norm_std: float = 1.0,
        use_ceemdan: bool = False,
        num_imfs: int = 6,
        derivative_weight: float = 1.0,
    ):
        super().__init__()

        self.num_horizons = num_horizons
        self.use_ceemdan = use_ceemdan
        self.num_imfs = num_imfs
        self.derivative_weight = derivative_weight

        self.register_buffer("norm_mean", torch.tensor(norm_mean, dtype=torch.float32))
        self.register_buffer("norm_std", torch.tensor(norm_std, dtype=torch.float32))

        self.garch = GARCHLayer()

        # Kalman filter for derivative estimation
        self.kalman = KalmanDerivativeFilter(device=str(DEVICE))

        # Input size calculation:
        # - CEEMDAN: num_imfs (6) + GARCH vol (1) + Kalman derivatives (4) + raw velocity (2) = 13
        # - Without CEEMDAN: returns (1) + GARCH vol (1) + Kalman derivatives (4) + raw velocity (2) = 8
        if use_ceemdan:
            input_size = num_imfs + 1 + 4 + 2  # IMFs + GARCH vol + Kalman(vel+acc x2) + raw vel/acc
        else:
            input_size = 1 + 1 + 4 + 2  # returns + GARCH vol + Kalman derivatives + raw derivatives

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        self.fc_mu = nn.Linear(hidden_size, num_horizons)
        self.fc_log_sigma = nn.Linear(hidden_size, num_horizons)
        self.fc_log_nu = nn.Linear(hidden_size, num_horizons)

        self._init_weights()

    def _init_weights(self):
        for name, param in self.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                param.data.fill_(0)

    def forward(self, x: torch.Tensor, return_nu: bool = False):
        """
        Forward pass with CEEMDAN and Kalman Filter features.

        Args:
            x: Input tensor
               - If use_ceemdan: (batch, seq_len, num_imfs)
               - Else: (batch, seq_len) normalized returns
        """
        if self.use_ceemdan:
            # x is (batch, seq_len, num_imfs)
            imfs = x
            batch_size, seq_len, _ = imfs.shape

            # Reconstruct returns from IMFs (sum across IMF dimension)
            returns = imfs.sum(dim=-1)  # (batch, seq_len)
        else:
            # x is (batch, seq_len) - normalized returns
            returns = x
            batch_size, seq_len = returns.shape

        # Denormalize for GARCH
        raw_returns = returns * self.norm_std + self.norm_mean
        raw_volatility = self.garch.get_volatility(raw_returns)

        # Normalize volatility
        log_volatility = torch.log(raw_volatility + 1e-8)
        vol_mean = log_volatility.mean()
        vol_std = log_volatility.std() + 1e-8
        normalized_volatility = (log_volatility - vol_mean) / vol_std

        # Kalman filter for smooth derivative estimation
        _, kalman_velocity, kalman_acceleration = self.kalman.filter(returns)

        # Normalize Kalman derivatives
        kalman_vel_norm = (kalman_velocity - kalman_velocity.mean()) / (kalman_velocity.std() + 1e-8)
        kalman_acc_norm = (kalman_acceleration - kalman_acceleration.mean()) / (kalman_acceleration.std() + 1e-8)

        # Raw derivatives for comparison
        raw_velocity = torch.zeros_like(returns)
        raw_velocity[:, 1:] = returns[:, 1:] - returns[:, :-1]
        raw_velocity_norm = (raw_velocity - raw_velocity.mean()) / (raw_velocity.std() + 1e-8)

        raw_acceleration = torch.zeros_like(returns)
        raw_acceleration[:, 1:] = raw_velocity[:, 1:] - raw_velocity[:, :-1]
        raw_acc_norm = (raw_acceleration - raw_acceleration.mean()) / (raw_acceleration.std() + 1e-8)

        # Build feature tensor
        if self.use_ceemdan:
            # Stack: IMFs + GARCH vol + Kalman derivatives + raw derivatives
            features = torch.cat(
                [
                    imfs,  # (batch, seq_len, num_imfs)
                    normalized_volatility.unsqueeze(-1),  # (batch, seq_len, 1)
                    (kalman_vel_norm * self.derivative_weight).unsqueeze(-1),
                    (kalman_acc_norm * self.derivative_weight).unsqueeze(-1),
                    (kalman_velocity * self.derivative_weight).unsqueeze(-1),
                    (kalman_acceleration * self.derivative_weight).unsqueeze(-1),
                    raw_velocity_norm.unsqueeze(-1),
                    raw_acc_norm.unsqueeze(-1),
                ],
                dim=-1,
            )  # (batch, seq_len, num_imfs + 1 + 4 + 2)
        else:
            # Stack: returns + GARCH vol + Kalman derivatives + raw derivatives
            features = torch.stack(
                [
                    returns,
                    normalized_volatility,
                    kalman_vel_norm * self.derivative_weight,
                    kalman_acc_norm * self.derivative_weight,
                    kalman_velocity * self.derivative_weight,
                    kalman_acceleration * self.derivative_weight,
                    raw_velocity_norm,
                    raw_acc_norm,
                ],
                dim=-1,
            )  # (batch, seq_len, 8)

        # LSTM
        lstm_out, _ = self.lstm(features)
        last_hidden = lstm_out[:, -1, :]

        # Outputs
        mu = self.fc_mu(last_hidden)
        log_sigma = self.fc_log_sigma(last_hidden)
        sigma = torch.nn.functional.softplus(log_sigma) + 1e-6

        if return_nu:
            log_nu = self.fc_log_nu(last_hidden)
            nu = torch.clamp(torch.nn.functional.softplus(log_nu) + 2.1, min=2.1, max=30.0)
            return mu, sigma, nu

        return mu, sigma


# ============================================================================
# Student-t Tracker Configuration
# ============================================================================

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

# Assets using GARCH-LSTM
GARCH_LSTM_ASSETS = ["BTC", "SOL", "ETH"]

# Default degrees of freedom for Student-t
ASSET_DF_PRIORS: Dict[str, Dict[str, float]] = {
    "BTC": {"1h": 4.0, "24h": 5.0},
    "SOL": {"1h": 3.5, "24h": 4.5},
    "ETH": {"1h": 4.0, "24h": 5.0},
    "XAUT": {"1h": 6.0, "24h": 8.0},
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
    df: float
    regime_beta: float


def _horizon_key(horizon: int) -> str:
    return "1h" if horizon <= HORIZON_1H else "24h"


def _student_t_crps(mu: np.ndarray, sigma: np.ndarray, df: float, y: np.ndarray) -> np.ndarray:
    df = float(np.clip(df, 2.1, 50.0))
    sigma = np.maximum(sigma, 1e-12)
    z = (y - mu) / sigma
    F_z = stats.t.cdf(z, df)
    f_z = stats.t.pdf(z, df)
    beta_term = special.beta(0.5, df / 2.0)
    term1 = z * (2.0 * F_z - 1.0)
    term2 = 2.0 * f_z * (df + z * z) / (df - 1.0)
    term3 = 2.0 * np.sqrt(df) / (df - 1.0) * beta_term
    crps = sigma * (term1 + term2 - term3)
    return crps


# ============================================================================
# Hybrid Tracker
# ============================================================================


class HybridTracker(TrackerBase):
    """GARCH-LSTM for BTC/SOL/ETH, Student-t for others."""

    def __init__(self):
        super().__init__()
        self.supported_assets = list(DEFAULT_SUPPORTED_ASSETS)

        # GARCH-LSTM models
        self.garch_models: Dict[str, nn.Module] = {}
        self.garch_normalize_mean: Dict[str, float] = {}
        self.garch_normalize_std: Dict[str, float] = {}
        self.garch_is_trained: Dict[str, bool] = {}

        # Load GARCH-LSTM models
        self._load_garch_models()

        # Student-t parameters (for non-GARCH assets)
        self.params_by_step: Dict[str, Dict[int, HorizonParams]] = {
            hk: {step: HorizonParams(**DEFAULT_PARAMS[hk]) for step in ROUND_STEPS[hk]} for hk in HORIZON_KEYS
        }
        self.default_sigma_by_asset: Dict[str, float] = {asset: 1.0 for asset in self.supported_assets}
        self._price_cache: Dict[Tuple[str, int, int], np.ndarray] = {}

    def _load_garch_models(self):
        """Load GARCH-LSTM models for BTC, SOL, ETH."""
        for asset in GARCH_LSTM_ASSETS:
            model_path = DEFAULT_MODEL_DIR / f"garch_lstm_{asset}.pt"

            if model_path.exists():
                try:
                    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)

                    if isinstance(checkpoint, dict):
                        norm_mean = checkpoint.get("normalize_mean", 0.0)
                        norm_std = checkpoint.get("normalize_std", 1.0)
                        num_horizons = checkpoint.get("num_horizons", DEFAULT_NUM_HORIZONS)
                        hidden_size = checkpoint.get("hidden_size", 64)
                        num_layers = checkpoint.get("num_layers", 2)
                        use_ceemdan = checkpoint.get("use_ceemdan", False)
                        num_imfs = checkpoint.get("num_imfs", 0)

                        model = GARCHLSTMModel(
                            hidden_size=hidden_size,
                            num_layers=num_layers,
                            num_horizons=num_horizons,
                            norm_mean=norm_mean,
                            norm_std=norm_std,
                            use_ceemdan=use_ceemdan,
                            num_imfs=num_imfs,
                        ).to(DEVICE)

                        model.load_state_dict(checkpoint["model_state_dict"])
                        model.eval()

                        self.garch_models[asset] = model
                        self.garch_normalize_mean[asset] = norm_mean
                        self.garch_normalize_std[asset] = norm_std
                        self.garch_is_trained[asset] = True

                        print(f"✓ Loaded GARCH-LSTM for {asset}")
                except Exception as e:
                    print(f"✗ Failed to load GARCH-LSTM for {asset}: {e}")
                    self.garch_is_trained[asset] = False
            else:
                self.garch_is_trained[asset] = False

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

    def predict(self, asset: str, horizon: int, step: int) -> List[Dict[str, Any]]:
        if step <= 0 or horizon <= 0 or horizon < step:
            return []

        hk = _horizon_key(horizon)
        if asset not in SUPPORTED_ASSETS_BY_HORIZON[hk]:
            return []

        # Use GARCH-LSTM for BTC, SOL, ETH
        if asset in GARCH_LSTM_ASSETS and self.garch_is_trained.get(asset, False):
            return self._predict_garch_lstm(asset, horizon, step)

        # Use Student-t for other assets
        return self._predict_student_t(asset, horizon, step)

    def _predict_garch_lstm(self, asset: str, horizon: int, step: int) -> List[Dict[str, Any]]:
        """GARCH-LSTM prediction for BTC, SOL, ETH."""
        price_points = self.prices.get_prices(asset, days=3, resolution=MODEL_RESOLUTION)
        if not price_points:
            return self._predict_student_t(asset, horizon, step)

        _, past_prices = zip(*price_points)
        past_prices = np.array(past_prices)
        last_price = float(past_prices[-1])

        if last_price <= 0:
            return self._predict_student_t(asset, horizon, step)

        valid_mask = past_prices[:-1] > 0
        log_returns = np.log(past_prices[1:][valid_mask] / past_prices[:-1][valid_mask])
        log_returns = log_returns[np.isfinite(log_returns)]

        if len(log_returns) < 48:
            return self._predict_student_t(asset, horizon, step)

        model = self.garch_models[asset]
        norm_mean = self.garch_normalize_mean[asset]
        norm_std = self.garch_normalize_std[asset]

        # Normalize and create input
        normalized_returns = (log_returns - norm_mean) / norm_std
        input_seq = normalized_returns[-48:]
        input_tensor = torch.FloatTensor(input_seq).reshape(1, 48).to(DEVICE)

        try:
            with torch.no_grad():
                mu_norm, sigma_norm, nu = model(input_tensor, return_nu=True)
                mu_norm = mu_norm.cpu().numpy().flatten()
                sigma_norm = sigma_norm.cpu().numpy().flatten()
                nu = nu.cpu().numpy().flatten()
        except Exception:
            return self._predict_student_t(asset, horizon, step)

        # Denormalize
        mu_L_raw = mu_norm * norm_std + norm_mean
        sigma_L_raw = sigma_norm * norm_std

        num_segments = horizon // step
        distributions = []

        for k in range(1, num_segments + 1):
            if k - 1 < len(mu_L_raw):
                mu_L = float(mu_L_raw[k - 1])
                sigma_L = float(sigma_L_raw[k - 1])
                df = float(max(2.1, nu[k - 1]))
            else:
                mu_L = float(mu_L_raw[-1])
                sigma_L = float(sigma_L_raw[-1])
                df = float(max(2.1, nu[-1]))

            loc = float(last_price * mu_L)
            scale = float(last_price * max(sigma_L, 1e-8))

            distributions.append(
                {
                    "step": k * step,
                    "type": "builtin",
                    "name": "t",
                    "params": {
                        "loc": loc,
                        "scale": scale,
                        "df": df,
                    },
                }
            )

        return distributions

    def _predict_student_t(self, asset: str, horizon: int, step: int) -> List[Dict[str, Any]]:
        """Student-t prediction for other assets."""
        hk = _horizon_key(horizon)
        params = self.params_by_step.get(hk, {}).get(step, HorizonParams(**DEFAULT_PARAMS[hk]))

        prices = self._fetch_prices(asset, days=2, resolution=step)
        if len(prices) < 20:
            return []

        returns = np.diff(prices)
        if len(returns) < 10:
            return []

        mu = float(np.mean(returns))
        sigma = max(float(np.std(returns)), 1e-6)
        df = float(np.clip(params.df, 2.1, 50.0))

        num_segments = horizon // step
        outputs = []

        for k in range(1, num_segments + 1):
            mu_k = params.mean_shrinkage * mu
            sigma_k = params.sigma_multiplier * sigma * (1.0 + params.horizon_slope * (k - 1))
            sigma_k = float(max(sigma_k, 1e-6))

            outputs.append(
                {
                    "step": k * step,
                    "type": "builtin",
                    "name": "t",
                    "params": {
                        "loc": float(mu_k),
                        "scale": sigma_k,
                        "df": df,
                    },
                }
            )

        return outputs


Tracker = HybridTracker
