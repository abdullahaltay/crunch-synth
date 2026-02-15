#!/usr/bin/env python3
"""
Kaggle Training Script for GARCH-LSTM Models (BTC, SOL, ETH)

This script is designed to run on Kaggle notebooks with GPU support.

Setup in Kaggle:
1. Install dependencies:
   !pip install crunch-synth torch scipy

2. Run training:
   !python train_kaggle.py --epochs 100 --days 360

3. Download trained models from /kaggle/working/resources/

Features:
- GARCH volatility layer
- CEEMDAN preprocessing for signal decomposition
- Kalman Filter for derivative estimation (State Space Model)
- Multi-Horizon Student-t output
- GPU acceleration with PyTorch
"""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy import special

try:
    from crunch_synth import pricedb
    PRICEDB_AVAILABLE = True
except Exception as e:
    print(f"⚠ CrunchDAO pricedb not available: {e}")
    PRICEDB_AVAILABLE = False

from torch.utils.data import DataLoader, TensorDataset
import torch.multiprocessing as mp
from torch.nn.parallel import DataParallel

# ============================================================================
# Configuration
# ============================================================================

# Multi-GPU Setup
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_GPUS = torch.cuda.device_count()
USE_MULTI_GPU = NUM_GPUS > 1

DEFAULT_NUM_HORIZONS = 48
MODEL_RESOLUTION = 5 * 60  # 5 minutes

print(f"🔥 GPU Configuration:")
print(f"   Available GPUs: {NUM_GPUS}")
print(f"   Multi-GPU Training: {USE_MULTI_GPU}")
if torch.cuda.is_available():
    for i in range(NUM_GPUS):
        print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")

# ============================================================================
# CEEMDAN Feature Extractor
# ============================================================================


class CEEMDANFeatureExtractor:
    """GPU-Accelerated CEEMDAN decomposition."""

    def __init__(self, max_imfs: int = 6, n_ensembles: int = 50, noise_std: float = 0.2, device: str = "cpu"):
        self.max_imfs = max_imfs
        self.n_ensembles = n_ensembles
        self.noise_std = noise_std
        self.device = torch.device(device)

    def _find_extrema(self, signal: torch.Tensor):
        diff_signal = signal[1:] - signal[:-1]
        sign_changes = torch.sign(diff_signal[1:]) - torch.sign(diff_signal[:-1])
        maxima = torch.where(sign_changes < 0)[0] + 1
        minima = torch.where(sign_changes > 0)[0] + 1
        return maxima, minima

    def _sift(self, signal: torch.Tensor, max_iter: int = 100):
        h = signal.clone()
        for _ in range(max_iter):
            maxima_idx, minima_idx = self._find_extrema(h)
            if len(maxima_idx) < 2 or len(minima_idx) < 2:
                break

            upper_env = torch.nn.functional.interpolate(
                h[maxima_idx].unsqueeze(0).unsqueeze(0), size=len(h), mode="linear", align_corners=True
            ).squeeze()
            lower_env = torch.nn.functional.interpolate(
                h[minima_idx].unsqueeze(0).unsqueeze(0), size=len(h), mode="linear", align_corners=True
            ).squeeze()

            mean_env = (upper_env + lower_env) / 2
            h_new = h - mean_env
            sd = torch.sum((h - h_new) ** 2) / (torch.sum(h**2) + 1e-10)
            if sd < 0.3:
                break
            h = h_new
        return h

    def decompose(self, signal: np.ndarray):
        signal_tensor = torch.tensor(signal, dtype=torch.float32, device=self.device)
        n = len(signal)
        imfs = []
        residue = signal_tensor.clone()

        for _ in range(self.max_imfs):
            ensemble_modes = []
            for _ in range(self.n_ensembles):
                noise = torch.randn_like(residue) * self.noise_std * torch.std(residue)
                noisy_signal = residue + noise
                mode = self._sift(noisy_signal)
                ensemble_modes.append(mode)

            imf = torch.stack(ensemble_modes).mean(dim=0)
            imfs.append(imf)
            residue = residue - imf

            if torch.std(residue) < 1e-6 * torch.std(signal_tensor):
                break

        while len(imfs) < self.max_imfs:
            imfs.append(torch.zeros(n, device=self.device))

        imfs_tensor = torch.stack(imfs[: self.max_imfs], dim=1)
        return imfs_tensor.cpu().numpy()


# ============================================================================
# Kalman Filter (State Space Model)
# ============================================================================


class KalmanDerivativeFilter:
    """Kalman Filter for derivative estimation using State Space Model."""

    def __init__(self, process_noise: float = 1e-5, measurement_noise: float = 1e-4, device: str = "cpu"):
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.device = torch.device(device)

    def filter(self, observations: torch.Tensor):
        batch_size, seq_len = observations.shape
        dt = 1.0
        F = torch.tensor(
            [[1.0, dt, 0.5 * dt**2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]], dtype=torch.float32, device=self.device
        )
        H = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=self.device)
        Q = torch.eye(3, device=self.device) * self.process_noise
        R = torch.tensor([[self.measurement_noise]], dtype=torch.float32, device=self.device)

        x = torch.zeros(batch_size, 3, 1, device=self.device)
        P = torch.eye(3, device=self.device).unsqueeze(0).repeat(batch_size, 1, 1) * 1.0

        filtered_values = []
        filtered_velocity = []
        filtered_acceleration = []

        for t in range(seq_len):
            x = F @ x
            P = F @ P @ F.T + Q
            z = observations[:, t : t + 1].unsqueeze(-1)
            y = z - H @ x
            S = H @ P @ H.T + R
            K = P @ H.T @ torch.inverse(S)
            x = x + K @ y
            I = torch.eye(3, device=self.device).unsqueeze(0)
            P = (I - K @ H) @ P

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
    def omega(self):
        return torch.exp(self.omega_raw)

    @property
    def alpha(self):
        return torch.sigmoid(self.alpha_raw) * 0.5

    @property
    def beta(self):
        return torch.sigmoid(self.beta_raw) * 0.99

    def forward(self, returns: torch.Tensor):
        batch_size, seq_len = returns.shape
        omega, alpha, beta = self.omega, self.alpha, self.beta
        uncond_var = torch.clamp(omega / (1 - alpha - beta + 1e-8), min=1e-10, max=1.0)

        variance_list = [uncond_var.expand(batch_size)]
        for t in range(1, seq_len):
            var_t = omega + alpha * returns[:, t - 1] ** 2 + beta * variance_list[-1]
            variance_list.append(var_t)

        return torch.stack(variance_list, dim=1)

    def get_volatility(self, returns: torch.Tensor):
        return torch.sqrt(self.forward(returns) + 1e-8)


# ============================================================================
# GARCH-LSTM Model
# ============================================================================


class GARCHLSTMModel(nn.Module):
    """GARCH-LSTM with CEEMDAN and Kalman Filter."""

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
        self.kalman = KalmanDerivativeFilter(device=str(DEVICE))

        if use_ceemdan:
            input_size = num_imfs + 1 + 4 + 2  # IMFs + GARCH + Kalman derivatives + raw derivatives
        else:
            input_size = 1 + 1 + 4 + 2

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
        if self.use_ceemdan:
            imfs = x
            batch_size, seq_len, _ = imfs.shape
            returns = imfs.sum(dim=-1)
        else:
            returns = x
            batch_size, seq_len = returns.shape

        raw_returns = returns * self.norm_std + self.norm_mean
        raw_volatility = self.garch.get_volatility(raw_returns)

        log_volatility = torch.log(raw_volatility + 1e-8)
        vol_mean = log_volatility.mean()
        vol_std = log_volatility.std() + 1e-8
        normalized_volatility = (log_volatility - vol_mean) / vol_std

        _, kalman_velocity, kalman_acceleration = self.kalman.filter(returns)

        kalman_vel_norm = (kalman_velocity - kalman_velocity.mean()) / (kalman_velocity.std() + 1e-8)
        kalman_acc_norm = (kalman_acceleration - kalman_acceleration.mean()) / (kalman_acceleration.std() + 1e-8)

        raw_velocity = torch.zeros_like(returns)
        raw_velocity[:, 1:] = returns[:, 1:] - returns[:, :-1]
        raw_velocity_norm = (raw_velocity - raw_velocity.mean()) / (raw_velocity.std() + 1e-8)

        raw_acceleration = torch.zeros_like(returns)
        raw_acceleration[:, 1:] = raw_velocity[:, 1:] - raw_velocity[:, :-1]
        raw_acc_norm = (raw_acceleration - raw_acceleration.mean()) / (raw_acceleration.std() + 1e-8)

        if self.use_ceemdan:
            features = torch.cat(
                [
                    imfs,
                    normalized_volatility.unsqueeze(-1),
                    (kalman_vel_norm * self.derivative_weight).unsqueeze(-1),
                    (kalman_acc_norm * self.derivative_weight).unsqueeze(-1),
                    (kalman_velocity * self.derivative_weight).unsqueeze(-1),
                    (kalman_acceleration * self.derivative_weight).unsqueeze(-1),
                    raw_velocity_norm.unsqueeze(-1),
                    raw_acc_norm.unsqueeze(-1),
                ],
                dim=-1,
            )
        else:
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
            )

        lstm_out, _ = self.lstm(features)
        last_hidden = lstm_out[:, -1, :]

        mu = self.fc_mu(last_hidden)
        log_sigma = self.fc_log_sigma(last_hidden)
        sigma = torch.nn.functional.softplus(log_sigma) + 1e-6

        if return_nu:
            log_nu = self.fc_log_nu(last_hidden)
            nu = torch.clamp(torch.nn.functional.softplus(log_nu) + 2.1, min=2.1, max=30.0)
            return mu, sigma, nu

        return mu, sigma


# ============================================================================
# Training Functions
# ============================================================================


def crps_student_t(mu: np.ndarray, sigma: np.ndarray, nu: np.ndarray, y: np.ndarray) -> np.ndarray:
    """CRPS for Student-t distribution."""
    from scipy import stats

    z = (y - mu) / sigma
    large_nu_mask = nu > 30
    crps = np.zeros_like(y)

    if np.any(large_nu_mask):
        phi = np.exp(-0.5 * z[large_nu_mask] ** 2) / np.sqrt(2 * np.pi)
        Phi = 0.5 * (1 + special.erf(z[large_nu_mask] / np.sqrt(2)))
        crps[large_nu_mask] = sigma[large_nu_mask] * (z[large_nu_mask] * (2 * Phi - 1) + 2 * phi - 1 / np.sqrt(np.pi))

    if np.any(~large_nu_mask):
        nu_small = nu[~large_nu_mask]
        z_small = z[~large_nu_mask]
        sigma_small = sigma[~large_nu_mask]
        t_cdf = stats.t.cdf(z_small, nu_small)
        t_pdf = stats.t.pdf(z_small, nu_small)
        beta_term = 2 * np.sqrt(nu_small) / ((nu_small - 1) * special.beta(0.5, nu_small / 2))
        crps[~large_nu_mask] = sigma_small * (
            2 * z_small * t_cdf - z_small + 2 * t_pdf * (nu_small + z_small**2) / (nu_small - 1) - beta_term
        )

    return np.abs(crps)


def create_multi_horizon_sequences(data: np.ndarray, seq_length: int = 48, num_horizons: int = 48):
    """Create sequences for multi-horizon training."""
    X, y = [], []

    if data.ndim == 1:
        for i in range(len(data) - seq_length - num_horizons + 1):
            X.append(data[i : i + seq_length])
            y.append(data[i + seq_length : i + seq_length + num_horizons])
    else:
        returns_1d = data.sum(axis=1)
        for i in range(len(data) - seq_length - num_horizons + 1):
            X.append(data[i : i + seq_length])
            y.append(returns_1d[i + seq_length : i + seq_length + num_horizons])

    return np.array(X), np.array(y)


def train_model(
    log_returns: np.ndarray,
    asset: str,
    seq_length: int = 48,
    hidden_size: int = 64,
    num_layers: int = 2,
    num_horizons: int = DEFAULT_NUM_HORIZONS,
    epochs: int = 100,
    batch_size: int = 1024,
    learning_rate: float = 0.0001,
    save_dir: str = "resources",
    use_ceemdan: bool = True,
    num_imfs: int = 6,
):
    """Train GARCH-LSTM model with Multi-GPU support."""
    print(f"\n{'=' * 60}")
    print(f"Training GARCH-LSTM for {asset}")
    print(f"Device: {DEVICE}, GPUs: {NUM_GPUS}, Horizons: {num_horizons}")
    print(f"{'=' * 60}")
    
    # Multi-GPU: Scale batch size linearly with GPU count
    if USE_MULTI_GPU:
        effective_batch_size = batch_size * NUM_GPUS
        print(f"  Multi-GPU: Batch size scaled {batch_size} → {effective_batch_size}")
        batch_size = effective_batch_size

    normalize_mean = float(np.mean(log_returns))
    normalize_std = float(np.std(log_returns))
    if normalize_std < 1e-10:
        normalize_std = 1e-10

    normalized_returns = (log_returns - normalize_mean) / normalize_std

    if use_ceemdan:
        print(f"  Applying CEEMDAN with {num_imfs} IMFs...")
        extractor = CEEMDANFeatureExtractor(max_imfs=num_imfs, n_ensembles=50, noise_std=0.2, device=str(DEVICE))
        imfs = extractor.decompose(log_returns)

        if imfs.shape[0] == 0 or imfs.shape[1] < num_imfs:
            print("  ⚠ CEEMDAN failed, using simple returns")
            use_ceemdan = False
            X, y = create_multi_horizon_sequences(normalized_returns, seq_length, num_horizons)
        else:
            normalized_imfs = imfs / normalize_std
            X, y = create_multi_horizon_sequences(normalized_imfs, seq_length, num_horizons)
            print(f"  Created {len(X)} CEEMDAN sequences")
    else:
        X, y = create_multi_horizon_sequences(normalized_returns, seq_length, num_horizons)
        print(f"  Created {len(X)} sequences")

    if len(X) < batch_size:
        print(f"⚠ Not enough sequences, skipping...")
        return None

    split_idx = int(len(X) * 0.8)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    X_train_t = torch.FloatTensor(X_train).to(DEVICE)
    X_val_t = torch.FloatTensor(X_val).to(DEVICE)
    y_train_t = torch.FloatTensor(y_train).to(DEVICE)
    y_val_t = torch.FloatTensor(y_val).to(DEVICE)

    # Multi-GPU: Use pin_memory and num_workers for faster data loading
    num_workers = min(4, mp.cpu_count()) if USE_MULTI_GPU else 0
    pin_memory = USE_MULTI_GPU
    
    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        TensorDataset(X_val_t, y_val_t),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )

    # Create base model
    model = GARCHLSTMModel(
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=0.2,
        num_horizons=num_horizons,
        norm_mean=normalize_mean,
        norm_std=normalize_std,
        use_ceemdan=use_ceemdan,
        num_imfs=num_imfs if use_ceemdan else 0,
    ).to(DEVICE)
    
    # Multi-GPU: Wrap model with DataParallel
    if USE_MULTI_GPU:
        model = DataParallel(model)
        print(f"  ✓ Model wrapped with DataParallel across {NUM_GPUS} GPUs")

    # Enable TensorFloat32 for faster matmul on Ampere+ GPUs
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True  # Auto-tune cuDNN for optimal performance

    def loss_fn(mu, sigma, nu, targets):
        mu = torch.nan_to_num(mu, nan=0.0, posinf=10.0, neginf=-10.0)
        sigma = torch.clamp(torch.nan_to_num(sigma, nan=1.0), min=1e-6, max=100.0)
        nu = torch.clamp(torch.nan_to_num(nu, nan=4.0), min=2.01, max=100.0)
        dist = torch.distributions.StudentT(df=nu, loc=mu, scale=sigma)
        nll = -dist.log_prob(targets)
        return torch.clamp(nll, min=-50.0, max=50.0).mean()

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-6)

    best_val_crps = float("inf")
    best_model_state = None
    patience = 30
    no_improve = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            mu, sigma, nu = model(batch_X, return_nu=True)
            loss = loss_fn(mu, sigma, nu, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_crps_list = []
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                mu, sigma, nu = model(batch_X, return_nu=True)
                crps = crps_student_t(mu.cpu().numpy(), sigma.cpu().numpy(), nu.cpu().numpy(), batch_y.cpu().numpy())
                val_crps_list.append(crps.mean())

        avg_val_crps = np.mean(val_crps_list)
        scheduler.step(avg_val_crps)

        if avg_val_crps < best_val_crps:
            best_val_crps = avg_val_crps
            best_model_state = model.state_dict().copy()
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            print(f"  Early stopping at epoch {epoch + 1}")
            break

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{epochs} | Val CRPS: {avg_val_crps:.4f} | ES: {no_improve}/{patience}")

    if best_model_state:
        model.load_state_dict(best_model_state)

    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    model_path = save_path / f"garch_lstm_{asset}.pt"

    # Extract model parameters (handle DataParallel wrapping)
    base_model = model.module if USE_MULTI_GPU else model
    
    save_dict = {
        "model_state_dict": base_model.state_dict(),  # Unwrapped state dict
        "is_trained": True,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "seq_length": seq_length,
        "num_horizons": num_horizons,
        "model_type": "garch_lstm",
        "normalize_mean": normalize_mean,
        "normalize_std": normalize_std,
        "use_ceemdan": use_ceemdan,
        "num_imfs": num_imfs if use_ceemdan else 0,
        "garch_omega": base_model.garch.omega.detach().cpu().item(),
        "garch_alpha": base_model.garch.alpha.detach().cpu().item(),
        "garch_beta": base_model.garch.beta.detach().cpu().item(),
    }

    torch.save(save_dict, model_path)
    print(f"✓ Saved to {model_path} (CRPS: {best_val_crps:.4f})")
    return model


def fetch_price_history(asset: str, days: int = 360):
    """Fetch price data from CrunchDAO API."""
    if not PRICEDB_AVAILABLE:
        print("⚠ pricedb not available!")
        return np.array([])

    end_time = datetime.now(timezone.utc)
    start_time = end_time - timedelta(days=days)

    try:
        price_points = pricedb.get_price_history(asset=asset, from_=start_time, to=end_time)
        if not price_points:
            return np.array([])
        prices = np.array([p[1] for p in price_points], dtype=np.float64)
        print(f"✓ Fetched {len(prices)} prices for {asset} ({days} days)")
        return prices
    except Exception as e:
        print(f"✗ Failed to fetch {asset}: {e}")
        return np.array([])


def main():
    parser = argparse.ArgumentParser(description="Kaggle Training for GARCH-LSTM (BTC, SOL, ETH)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--days", type=int, default=360)
    parser.add_argument("--asset", type=str, default=None, help="Train specific asset")
    parser.add_argument("--parallel-assets", action="store_true", help="Train assets in parallel (multi-GPU)")
    args = parser.parse_args()

    assets = ["BTC", "SOL", "ETH"]
    if args.asset and args.asset.upper() in assets:
        assets = [args.asset.upper()]

    print("=" * 60)
    print("Kaggle GARCH-LSTM Training (Multi-GPU Optimized)")
    print(f"Device: {DEVICE}")
    print(f"GPUs: {NUM_GPUS}")
    print(f"Assets: {assets}")
    print(f"Parallel Assets: {args.parallel_assets and len(assets) > 1 and NUM_GPUS >= 2}")
    print("=" * 60)
    
    # Multi-GPU: Parallel asset training if requested and 2+ GPUs available
    if args.parallel_assets and len(assets) > 1 and NUM_GPUS >= 2:
        print("\n🚀 Parallel Asset Training Mode:")
        print("   Training multiple assets simultaneously on different GPUs")
        train_assets_parallel(assets, args.epochs, args.days)
    else:
        train_assets_sequential(assets, args.epochs, args.days)


def train_assets_sequential(assets, epochs, days):
    """Train assets one by one (standard mode)."""
    for asset in assets:
        prices = fetch_price_history(asset, days=days)

        if len(prices) < 2:
            print(f"⚠ No data for {asset}, skipping...")
            continue

        prices = prices[prices > 0]
        if len(prices) < 2:
            continue

        log_returns = np.log(prices[1:] / prices[:-1])
        log_returns = log_returns[np.isfinite(log_returns)]

        if len(log_returns) < 200:
            print(f"⚠ Not enough data for {asset}, skipping...")
            continue

        train_model(
            log_returns,
            asset,
            num_horizons=DEFAULT_NUM_HORIZONS,
            save_dir="resources",
            use_ceemdan=True,
            epochs=epochs,
            num_imfs=6,
        )

    print("\n" + "=" * 60)
    print("✅ Training complete!")
    print("   Models saved to /kaggle/working/resources/")
    print("   Download: garch_lstm_BTC.pt, garch_lstm_SOL.pt, garch_lstm_ETH.pt")
    print("=" * 60)


def train_single_asset_on_gpu(asset, epochs, days, gpu_id):
    """Train a single asset on a specific GPU."""
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    
    print(f"\n[GPU {gpu_id}] Training {asset}...")
    
    prices = fetch_price_history(asset, days=days)
    if len(prices) < 2:
        print(f"[GPU {gpu_id}] ⚠ No data for {asset}, skipping...")
        return

    prices = prices[prices > 0]
    if len(prices) < 2:
        return

    log_returns = np.log(prices[1:] / prices[:-1])
    log_returns = log_returns[np.isfinite(log_returns)]

    if len(log_returns) < 200:
        print(f"[GPU {gpu_id}] ⚠ Not enough data for {asset}, skipping...")
        return

    # Override DEVICE for this process
    global DEVICE
    DEVICE = device
    
    train_model(
        log_returns,
        asset,
        num_horizons=DEFAULT_NUM_HORIZONS,
        save_dir="resources",
        use_ceemdan=True,
        epochs=epochs,
        num_imfs=6,
    )


def train_assets_parallel(assets, epochs, days):
    """Train multiple assets in parallel across GPUs."""
    import concurrent.futures
    
    # Assign each asset to a GPU (round-robin)
    asset_gpu_pairs = [(asset, i % NUM_GPUS) for i, asset in enumerate(assets)]
    
    print(f"\n📋 Asset-GPU Assignment:")
    for asset, gpu_id in asset_gpu_pairs:
        print(f"   {asset} → GPU {gpu_id}")
    
    # Train in parallel using ThreadPoolExecutor
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(assets)) as executor:
        futures = [
            executor.submit(train_single_asset_on_gpu, asset, epochs, days, gpu_id)
            for asset, gpu_id in asset_gpu_pairs
        ]
        concurrent.futures.wait(futures)
    
    print("\n" + "=" * 60)
    print("✅ Parallel training complete!")
    print("   Models saved to /kaggle/working/resources/")
    print("=" * 60)


if __name__ == "__main__":
    main()
