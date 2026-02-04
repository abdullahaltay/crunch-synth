"""
CrunchDAO Synth Competition - GARCH-Enhanced LSTM Mixture Density Network Tracker

This module implements the required TrackerBase interface for the CrunchDAO
Synth competition on Bittensor subnet for probabilistic forecasting.

Features:
- GARCH volatility modeling integrated into LSTM pipeline (GPU-accelerated)
- Multi-horizon forecasting: Each step has its own (μ, σ) output head
- Inherits from crunch_synth.TrackerBase
- Model weights loaded in __init__ for fast inference (<40s requirement)
- Predicts log returns and outputs EXACT shifted lognormal distribution
- No Gaussian approximation: mathematically exact probability distribution
- Output compatible with density_pdf specification
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

# CrunchDAO Synth imports
from crunch_synth import TrackerBase

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Default model directory
DEFAULT_MODEL_DIR = Path(__file__).parent / "resources"

# Standard horizons for multi-horizon forecasting
# Model outputs at 5-minute resolution, covering 4 hours (48 × 5min = 240min)
# Beyond 4 hours: extrapolation using last prediction
# For 1-minute steps: subdivide 5-minute predictions
DEFAULT_NUM_HORIZONS = 48  # 4 hours of 5-minute predictions
MODEL_RESOLUTION = 5 * 60  # 5 minutes in seconds


# ============================================================================
# GARCH Layer - GPU-Accelerated Volatility Modeling
# ============================================================================


class GARCHLayer(nn.Module):
    """
    GARCH(1,1) variance model as a differentiable PyTorch layer.

    Computes conditional variance: σ²_t = ω + α * ε²_{t-1} + β * σ²_{t-1}

    Can be integrated into neural network training with backpropagation.
    All computations run on GPU when available.

    Parameters are constrained for stationarity: α + β < 1
    """

    def __init__(
        self,
        init_omega: float = 0.00001,
        init_alpha: float = 0.1,
        init_beta: float = 0.85,
    ):
        super().__init__()
        # Learnable GARCH parameters (unconstrained space) - use float32
        self.omega_raw = nn.Parameter(torch.tensor(np.log(init_omega), dtype=torch.float32))
        self.alpha_raw = nn.Parameter(torch.tensor(init_alpha, dtype=torch.float32))
        self.beta_raw = nn.Parameter(torch.tensor(init_beta, dtype=torch.float32))

    @property
    def omega(self) -> torch.Tensor:
        """ω > 0 (base variance)"""
        return torch.exp(self.omega_raw)

    @property
    def alpha(self) -> torch.Tensor:
        """0 < α < 0.5 (shock impact)"""
        return torch.sigmoid(self.alpha_raw) * 0.5

    @property
    def beta(self) -> torch.Tensor:
        """0 < β < 0.99 (persistence)"""
        return torch.sigmoid(self.beta_raw) * 0.99

    def forward(self, returns: torch.Tensor) -> torch.Tensor:
        """
        Compute conditional variance sequence.

        Args:
            returns: (batch, seq_len) - log return series

        Returns:
            variance: (batch, seq_len) - conditional variance σ²_t
        """
        batch_size, seq_len = returns.shape
        device = returns.device

        omega = self.omega
        alpha = self.alpha
        beta = self.beta

        # Unconditional (long-run) variance for initialization
        uncond_var = omega / (1 - alpha - beta + 1e-8)
        uncond_var = torch.clamp(uncond_var, min=1e-10, max=1.0)

        # Build variance sequence using list (avoid in-place operations)
        variance_list = [uncond_var.expand(batch_size)]

        # Recursively compute variance (sequential dependency)
        for t in range(1, seq_len):
            var_t = omega + alpha * returns[:, t - 1] ** 2 + beta * variance_list[-1]
            variance_list.append(var_t)

        # Stack into tensor
        variance = torch.stack(variance_list, dim=1)  # (batch, seq_len)
        return variance

    def get_volatility(self, returns: torch.Tensor) -> torch.Tensor:
        """Get conditional volatility (standard deviation)."""
        variance = self.forward(returns)
        return torch.sqrt(variance + 1e-8)

    def forecast_variance(self, last_return: torch.Tensor, last_variance: torch.Tensor, horizon: int) -> torch.Tensor:
        """
        Forecast variance for future horizons.

        Args:
            last_return: Last observed return
            last_variance: Last conditional variance
            horizon: Number of steps to forecast

        Returns:
            variance_forecast: (batch, horizon) future variance predictions
        """
        omega = self.omega
        alpha = self.alpha
        beta = self.beta

        forecasts = []

        # h=1: Uses actual last return
        var_t = omega + alpha * last_return**2 + beta * last_variance
        forecasts.append(var_t)

        # h>1: Uses expected squared return = variance
        for h in range(1, horizon):
            var_t = omega + (alpha + beta) * var_t
            forecasts.append(var_t)

        return torch.stack(forecasts, dim=-1)


# ============================================================================
# Cross-Asset Attention Module
# ============================================================================


class CrossAssetAttention(nn.Module):
    """
    Cross-Asset Attention mechanism for learning inter-asset correlations.

    During training, this module caches the LSTM hidden states of all assets.
    For a given asset, it computes attention-weighted combination of other
    assets' cached representations to capture cross-asset dynamics.

    Example: BTC volatility spike affecting SOL/ETH predictions.

    Architecture:
    - Query: Current asset's LSTM hidden state
    - Key/Value: Cached hidden states from other assets
    - Multi-head attention for different correlation patterns
    """

    def __init__(
        self,
        hidden_size: int = 64,
        num_heads: int = 4,
        num_assets: int = 9,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_assets = num_assets

        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Layer norm for residual connection
        self.layer_norm = nn.LayerNorm(hidden_size)

        # Learnable asset embeddings (position encoding for assets)
        self.asset_embeddings = nn.Embedding(num_assets, hidden_size)

        # Cache for cross-asset hidden states
        # Shape: (num_assets, hidden_size) - last hidden state per asset
        self.register_buffer("hidden_cache", torch.zeros(num_assets, hidden_size))
        self.register_buffer("cache_valid", torch.zeros(num_assets, dtype=torch.bool))

        # Asset name to index mapping
        self.asset_to_idx = {
            "BTC": 0,
            "SOL": 1,
            "ETH": 2,
            "XAUT": 3,
            "SPYX": 4,
            "NVDAX": 5,
            "TSLAX": 6,
            "AAPLX": 7,
            "GOOGLX": 8,
        }

    def update_cache(self, asset: str, hidden_state: torch.Tensor):
        """
        Update the hidden state cache for an asset.

        Args:
            asset: Asset symbol (e.g., 'BTC')
            hidden_state: LSTM hidden state, shape (hidden_size,) or (1, hidden_size)
        """
        if asset not in self.asset_to_idx:
            return

        idx = self.asset_to_idx[asset]
        if hidden_state.dim() == 2:
            hidden_state = hidden_state.squeeze(0)

        self.hidden_cache[idx] = hidden_state.detach()
        self.cache_valid[idx] = True

    def forward(
        self,
        query_hidden: torch.Tensor,
        current_asset: str,
    ) -> torch.Tensor:
        """
        Apply cross-asset attention.

        Args:
            query_hidden: Current asset's hidden state, shape (batch, hidden_size)
            current_asset: Current asset symbol

        Returns:
            Attended hidden state, shape (batch, hidden_size)
        """
        batch_size = query_hidden.shape[0]
        current_idx = self.asset_to_idx.get(current_asset, 0)

        # Get valid cached states (exclude current asset)
        valid_mask = self.cache_valid.clone()
        valid_mask[current_idx] = False

        num_valid = valid_mask.sum().item()

        if num_valid == 0:
            # No other assets cached, return input unchanged
            return query_hidden

        # Gather valid hidden states as key/value
        valid_indices = torch.nonzero(valid_mask).squeeze(-1)
        kv_states = self.hidden_cache[valid_indices]  # (num_valid, hidden_size)

        # Add asset embeddings to key/value
        asset_emb = self.asset_embeddings(valid_indices)  # (num_valid, hidden_size)
        kv_states = kv_states + asset_emb

        # Expand for batch
        kv_states = kv_states.unsqueeze(0).expand(batch_size, -1, -1)  # (batch, num_valid, hidden)

        # Query is current hidden state
        query = query_hidden.unsqueeze(1)  # (batch, 1, hidden)

        # Apply attention
        attended, _ = self.attention(query, kv_states, kv_states)  # (batch, 1, hidden)
        attended = attended.squeeze(1)  # (batch, hidden)

        # Residual connection with layer norm
        output = self.layer_norm(query_hidden + attended)

        return output

    def clear_cache(self):
        """Clear all cached hidden states."""
        self.hidden_cache.zero_()
        self.cache_valid.fill_(False)


# ============================================================================
# GPU-Accelerated CEEMDAN Feature Extractor
# ============================================================================


class CEEMDANFeatureExtractor:
    """
    GPU-accelerated CEEMDAN-like signal decomposition using PyTorch.

    This is an approximate EMD using causal moving averages instead of
    cubic spline envelope fitting. Much faster than CPU-based PyEMD and
    suitable for real-time inference within 40s limit.

    The decomposition extracts Intrinsic Mode Functions (IMFs):
    - First IMFs: High-frequency oscillations (noise, microstructure)
    - Middle IMFs: Medium-frequency cycles (intraday patterns)
    - Last IMFs + Residue: Low-frequency trend

    Args:
        max_imfs: Maximum number of IMFs to extract (default: 6)
        n_ensembles: Number of noise trials for ensemble averaging (default: 50)
        noise_std: Standard deviation of added noise (default: 0.2)
        random_seed: Random seed for reproducibility
        device: PyTorch device ('cuda' or 'cpu')
        max_window: Maximum window size for moving average
    """

    def __init__(
        self,
        max_imfs: int = 6,
        n_ensembles: int = 50,
        noise_std: float = 0.2,
        random_seed: int = 42,
        device: Optional[str] = None,
        max_window: int = 500,
    ):
        self.max_imfs = max_imfs
        self.n_ensembles = n_ensembles
        self.noise_std = noise_std
        self.random_seed = random_seed
        self.max_window = max_window

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        torch.manual_seed(random_seed)

    def get_imfs(self, log_returns: np.ndarray) -> Tuple[np.ndarray, None]:
        """
        Get IMF decomposition of log returns.

        Args:
            log_returns: 1D array of log returns

        Returns:
            Tuple of (imfs, None) where imfs is (N, max_imfs) array
        """
        return self.decompose(log_returns), None

    def _causal_moving_avg_batch(self, x: torch.Tensor, windows: List[int]) -> List[torch.Tensor]:
        """
        Compute causal moving averages for multiple window sizes.
        Vectorized implementation for GPU efficiency.
        """
        N = x.shape[0]
        results = []

        for window in windows:
            window = min(window, self.max_window, N)

            # Vectorized causal moving average using conv1d
            # Pad signal for causal convolution
            padded = torch.nn.functional.pad(x.unsqueeze(0).unsqueeze(0), (window - 1, 0), mode="constant", value=0)

            # Create averaging kernel
            kernel = torch.ones(1, 1, window, device=self.device) / window

            # Apply convolution (this is the moving average)
            result = torch.nn.functional.conv1d(padded, kernel).squeeze()

            # Handle edge cases where result might be shorter
            if result.shape[0] < N:
                result = torch.nn.functional.pad(result, (0, N - result.shape[0]))
            elif result.shape[0] > N:
                result = result[:N]

            results.append(result)

        return results

    def _emd_like_batch(self, signal: torch.Tensor, max_imfs: int) -> torch.Tensor:
        """
        EMD-like decomposition using successive moving average subtraction.

        Each IMF is extracted by subtracting a smoothed version of the residue.
        Window sizes increase geometrically to capture different frequency bands.
        """
        imfs = []
        residue = signal.clone()

        # Increasing window sizes for different frequency bands
        windows = [min(3 + 2 * i, self.max_window) for i in range(max_imfs)]

        for window in windows:
            mean_env = self._causal_moving_avg_batch(residue, [window])[0]
            imf = residue - mean_env
            imfs.append(imf)
            residue = mean_env

        imfs.append(residue)  # Final residue as last component
        return torch.stack(imfs, dim=0)

    def decompose(self, log_returns: np.ndarray) -> np.ndarray:
        """
        Decompose log returns into IMFs using GPU-accelerated CEEMDAN-like algorithm.

        Args:
            log_returns: 1D array of log returns

        Returns:
            imfs: (N, max_imfs) array of IMF values
        """
        if log_returns is None or len(log_returns) < 5:
            return np.zeros((0, self.max_imfs), dtype=np.float32)

        # Convert to torch tensor on GPU
        if isinstance(log_returns, np.ndarray):
            x = torch.from_numpy(log_returns).float().to(self.device).reshape(-1)
        else:
            x = log_returns.float().to(self.device).reshape(-1)

        n = x.shape[0]

        try:
            # Add noise for ensemble (CEEMDAN approach)
            noise = torch.randn((self.n_ensembles, n), device=self.device) * self.noise_std
            x_expanded = x.unsqueeze(0).expand(self.n_ensembles, n)
            noisy_batch = x_expanded + noise
        except Exception:
            return np.zeros((n, self.max_imfs), dtype=np.float32)

        # Process each ensemble member
        all_imfs_list = []
        for i in range(self.n_ensembles):
            try:
                imfs = self._emd_like_batch(noisy_batch[i], self.max_imfs)
                all_imfs_list.append(imfs)
            except Exception:
                continue

        if not all_imfs_list:
            return np.zeros((n, self.max_imfs), dtype=np.float32)

        try:
            # Average across ensembles
            all_imfs = torch.stack(all_imfs_list, dim=0)  # (n_ensembles, num_imfs+1, N)
            mean_imfs = torch.nanmean(all_imfs, dim=0)  # (num_imfs+1, N)

            # Transpose to (N, num_imfs) and convert to numpy
            res = mean_imfs.T.cpu().numpy()  # (N, num_imfs+1)
            N_samples, n_found = res.shape

            # Ensure consistent output shape
            if n_found > self.max_imfs:
                res = res[:, : self.max_imfs]
            elif n_found < self.max_imfs:
                padding = np.zeros((N_samples, self.max_imfs - n_found), dtype=res.dtype)
                res = np.hstack([res, padding])

            return res

        except Exception:
            return np.zeros((n, self.max_imfs), dtype=np.float32)


# ============================================================================
# GARCH-Enhanced LSTM Model
# ============================================================================


class GARCHLSTMModel(nn.Module):
    """
    GARCH-CEEMDAN Enhanced Multi-Horizon LSTM model.

    Architecture:
    1. Input: Either raw returns OR pre-computed IMFs
    2. If use_ceemdan: IMFs are expected as input (6 features)
    3. GARCH layer computes conditional volatility from RAW returns
    4. LSTM receives [imf1, ..., imf6, normalized_volatility] as 7D input
    5. Multi-horizon output heads predict (μ, σ, ν) for each forecast horizon

    The CEEMDAN decomposition provides:
    - IMF1-2: High-frequency noise/microstructure
    - IMF3-4: Medium-frequency cycles (intraday patterns)
    - IMF5-6: Low-frequency trend

    The GARCH component captures volatility clustering independently.

    For H horizons, outputs:
        - mu: (batch, H) - mean for each horizon
        - sigma: (batch, H) - std for each horizon
        - nu: (batch, H) - Student-t degrees of freedom (if return_nu=True)
    """

    def __init__(
        self,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_horizons: int = DEFAULT_NUM_HORIZONS,
        use_cross_attention: bool = False,
        norm_mean: float = 0.0,
        norm_std: float = 1.0,
        use_ceemdan: bool = False,
        num_imfs: int = 6,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_horizons = num_horizons
        self.use_cross_attention = use_cross_attention
        self.use_ceemdan = use_ceemdan
        self.num_imfs = num_imfs

        # Normalization parameters (for denormalizing input before GARCH)
        self.register_buffer("norm_mean", torch.tensor(norm_mean, dtype=torch.float32))
        self.register_buffer("norm_std", torch.tensor(norm_std, dtype=torch.float32))

        # GARCH layer for volatility extraction (operates on RAW returns)
        self.garch = GARCHLayer()

        # Input size depends on whether CEEMDAN is used
        # With CEEMDAN: 6 IMFs + 1 volatility = 7
        # Without CEEMDAN: 1 return + 1 volatility = 2
        input_size = num_imfs + 1 if use_ceemdan else 2
        self.input_size = input_size

        # LSTM with variable input size
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        # === NEW: Temporal Attention over LSTM outputs ===
        # Instead of using only last hidden state, attend over all timesteps
        self.temporal_attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=4,
            dropout=dropout,
            batch_first=True,
        )

        # === NEW: Layer Normalization for training stability ===
        self.layer_norm = nn.LayerNorm(hidden_size)

        # === NEW: Residual connection from input to output ===
        # Projects input features to hidden size for skip connection
        self.residual_proj = nn.Linear(input_size, hidden_size)

        # Optional Cross-Asset Attention
        if use_cross_attention:
            self.cross_attention = CrossAssetAttention(
                hidden_size=hidden_size,
                num_heads=4,
                num_assets=9,
                dropout=dropout,
            )
        else:
            self.cross_attention = None

        # Multi-horizon output heads
        self.fc_mu = nn.Linear(hidden_size, num_horizons)
        self.fc_log_sigma = nn.Linear(hidden_size, num_horizons)

        # Student-t degrees of freedom head (nu > 2 for defined variance)
        self.fc_log_nu = nn.Linear(hidden_size, num_horizons)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights with Xavier initialization."""
        for name, param in self.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                param.data.fill_(0)

    def forward(self, x: torch.Tensor, return_nu: bool = False, raw_returns: torch.Tensor = None):
        """
        Forward pass through the network.

        Args:
            x: Input tensor - either:
               - (batch, seq_len) normalized returns if use_ceemdan=False
               - (batch, seq_len, num_imfs) IMF features if use_ceemdan=True
            return_nu: If True, also return Student-t degrees of freedom
            raw_returns: Optional (batch, seq_len) raw returns for GARCH.
                        If None and use_ceemdan=True, sum of IMFs is used.

        Returns:
            Tuple of (mu, sigma) or (mu, sigma, nu) tensors, each of shape (batch, num_horizons)
        """
        if self.use_ceemdan:
            # x is (batch, seq_len, num_imfs) - IMF features
            imfs = x  # (batch, seq_len, 6)

            # Reconstruct returns from IMFs for GARCH (sum of all IMFs ≈ original signal)
            if raw_returns is None:
                reconstructed_returns = imfs.sum(dim=-1)  # (batch, seq_len)
            else:
                reconstructed_returns = raw_returns

            # Denormalize for GARCH
            raw_returns_for_garch = reconstructed_returns * self.norm_std + self.norm_mean

            # Get GARCH volatility from raw returns
            raw_volatility = self.garch.get_volatility(raw_returns_for_garch)  # (batch, seq_len)

            # Normalize volatility (log transform + standardize)
            log_volatility = torch.log(raw_volatility + 1e-8)
            vol_mean = log_volatility.mean()
            vol_std = log_volatility.std() + 1e-8
            normalized_volatility = (log_volatility - vol_mean) / vol_std

            # Stack features: [imf1, ..., imf6, normalized_volatility]
            features = torch.cat([imfs, normalized_volatility.unsqueeze(-1)], dim=-1)  # (batch, seq_len, 7)
        else:
            # x is (batch, seq_len) - normalized returns (legacy mode)
            returns = x

            # Denormalize returns for GARCH
            raw_returns_for_garch = returns * self.norm_std + self.norm_mean

            # Get GARCH volatility from RAW returns
            raw_volatility = self.garch.get_volatility(raw_returns_for_garch)  # (batch, seq_len)

            # Normalize volatility for LSTM (log transform + standardize)
            log_volatility = torch.log(raw_volatility + 1e-8)
            vol_mean = log_volatility.mean()
            vol_std = log_volatility.std() + 1e-8
            normalized_volatility = (log_volatility - vol_mean) / vol_std

            # Stack features: [normalized_returns, normalized_volatility]
            features = torch.stack([returns, normalized_volatility], dim=-1)  # (batch, seq_len, 2)

        # LSTM forward pass
        lstm_out, (h_n, c_n) = self.lstm(features)  # lstm_out: (batch, seq_len, hidden)

        # === NEW: Temporal Attention over all LSTM outputs ===
        # Self-attention to learn which timesteps are most important
        attn_out, _ = self.temporal_attention(lstm_out, lstm_out, lstm_out)

        # Aggregate: mean over time (could also use last or weighted sum)
        temporal_repr = attn_out.mean(dim=1)  # (batch, hidden)

        # === NEW: Residual connection from input ===
        # Provides direct gradient path and preserves input signal
        input_summary = features.mean(dim=1)  # (batch, input_size)
        residual = self.residual_proj(input_summary)  # (batch, hidden)

        # Combine: LSTM temporal repr + residual skip connection
        combined = temporal_repr + residual

        # === NEW: Layer Normalization for stability ===
        last_hidden = self.layer_norm(combined)

        # Optional Cross-Asset Attention (applied during inference if enabled)
        if self.cross_attention is not None and hasattr(self, "_current_asset"):
            last_hidden = self.cross_attention(last_hidden, self._current_asset)

        # Output heads
        mu = self.fc_mu(last_hidden)
        log_sigma = self.fc_log_sigma(last_hidden)

        # Ensure sigma is positive
        sigma = torch.nn.functional.softplus(log_sigma) + 1e-6

        if return_nu:
            # Student-t degrees of freedom: nu must be in (2, 30] for stability
            # - nu <= 2: variance is undefined (infinite)
            # - nu > 30: effectively Gaussian, loses fat-tail benefit
            # Using softplus for smooth gradient + clamp for hard bounds
            log_nu = self.fc_log_nu(last_hidden)
            nu = torch.clamp(torch.nn.functional.softplus(log_nu) + 2.1, min=2.1, max=30.0)
            return mu, sigma, nu

        return mu, sigma

    def set_current_asset(self, asset: str):
        """Set current asset for cross-attention context."""
        self._current_asset = asset

    def update_attention_cache(self, asset: str, returns: torch.Tensor):
        """Update cross-attention cache with asset's hidden state."""
        if self.cross_attention is None:
            return

        with torch.no_grad():
            volatility = self.garch.get_volatility(returns)
            features = torch.stack([returns, volatility], dim=-1)
            lstm_out, _ = self.lstm(features)
            last_hidden = lstm_out[:, -1, :]

            # Average across batch for cache
            if last_hidden.shape[0] > 1:
                last_hidden = last_hidden.mean(dim=0)

            self.cross_attention.update_cache(asset, last_hidden)

    def forward_with_garch_forecast(self, returns: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass that also returns GARCH variance forecasts.

        Useful for combining LSTM mean prediction with GARCH variance prediction.
        """
        # Get GARCH volatility for input sequence
        variance = self.garch(returns)  # (batch, seq_len)
        volatility = torch.sqrt(variance + 1e-8)

        # Stack features
        features = torch.stack([returns, volatility], dim=-1)

        # LSTM forward
        lstm_out, _ = self.lstm(features)
        last_hidden = lstm_out[:, -1, :]

        # Output heads
        mu = self.fc_mu(last_hidden)
        log_sigma = self.fc_log_sigma(last_hidden)
        sigma = torch.nn.functional.softplus(log_sigma) + 1e-6

        # GARCH variance forecast for horizons
        last_return = returns[:, -1]
        last_var = variance[:, -1]
        garch_var_forecast = self.garch.forecast_variance(last_return, last_var, self.num_horizons)

        return mu, sigma, garch_var_forecast


# ============================================================================
# Legacy LSTM Model (for backward compatibility)
# ============================================================================


class LSTMDistributionModel(nn.Module):
    """
    Multi-Horizon LSTM model that outputs distribution parameters (mu, sigma)
    for each forecast horizon.

    Architecture:
    - Multi-layer LSTM for sequence processing
    - Separate output heads for each horizon's mean (mu) and log-variance (log_sigma)
    - Softplus activation on sigma to ensure positivity

    For H horizons, outputs:
        - mu: (batch, H) - mean for each horizon
        - sigma: (batch, H) - std for each horizon
    """

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_horizons: int = DEFAULT_NUM_HORIZONS,
    ):
        super(LSTMDistributionModel, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_horizons = num_horizons

        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        # Multi-horizon output heads
        # Each horizon has its own (mu, sigma) prediction
        self.fc_mu = nn.Linear(hidden_size, num_horizons)
        self.fc_log_sigma = nn.Linear(hidden_size, num_horizons)

        # Student-t degrees of freedom head (nu > 2 for defined variance)
        self.fc_log_nu = nn.Linear(hidden_size, num_horizons)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights with Xavier initialization."""
        for name, param in self.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                param.data.fill_(0)

    def forward(self, x: torch.Tensor, return_nu: bool = False):
        """
        Forward pass through the network.

        Args:
            x: Input tensor of shape (batch, seq_len, input_size)
            return_nu: If True, also return Student-t degrees of freedom

        Returns:
            Tuple of (mu, sigma) or (mu, sigma, nu) tensors, each of shape (batch, num_horizons)
        """
        lstm_out, (h_n, c_n) = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]

        mu = self.fc_mu(last_hidden)  # (batch, num_horizons)
        log_sigma = self.fc_log_sigma(last_hidden)  # (batch, num_horizons)

        # Ensure sigma is positive
        sigma = torch.nn.functional.softplus(log_sigma) + 1e-6

        if return_nu:
            # Student-t degrees of freedom: nu must be in (2, 30] for stability
            # - nu <= 2: variance is undefined (infinite)
            # - nu > 30: effectively Gaussian, loses fat-tail benefit
            log_nu = self.fc_log_nu(last_hidden)
            nu = torch.clamp(torch.nn.functional.softplus(log_nu) + 2.1, min=2.1, max=30.0)
            return mu, sigma, nu

        return mu, sigma


# ============================================================================
# LSTM Step Tracker - Main Implementation
# ============================================================================


class LSTMStepTracker(TrackerBase):
    """
    Multi-Horizon LSTM-based Mixture Density Network Tracker for CrunchDAO Synth Competition.

    This tracker uses an LSTM network to predict the parameters of a Gaussian
    distribution for incremental returns at EACH forecast horizon independently.

    Key Features:
    - Multi-horizon forecasting: Each step has its own dedicated output
    - Model weights loaded in __init__ for fast inference (<40s requirement)
    - Uses self.prices from TrackerBase for price data access
    - Produces density-compatible PDF output with mixture format
    - Handles variable horizon and step sizes

    Example Usage:
        >>> tracker = LSTMStepTracker()
        >>> # prices are automatically available via self.prices after tick()
        >>> predictions = tracker.predict("BTC", horizon=86400, step=3600)
    """

    def __init__(
        self,
        model_dir: Optional[str] = None,
        sequence_length: int = 48,
        hidden_size: int = 64,
        num_layers: int = 2,
        num_horizons: int = DEFAULT_NUM_HORIZONS,
    ):
        """
        Initialize the Multi-Horizon LSTM Step Tracker.

        Model weights are loaded here to ensure fast inference time.
        The 40-second prediction limit requires all heavy operations
        to happen during initialization.

        Args:
            model_dir: Directory containing trained model weights
            sequence_length: Number of time steps for LSTM input
            hidden_size: LSTM hidden layer size
            num_layers: Number of LSTM layers
            num_horizons: Number of forecast horizons (default: 48 for 4 hours at 5-min resolution)
        """
        super().__init__()

        self.model_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
        self.sequence_length = sequence_length
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_horizons = num_horizons

        # Model resolution: 5 minutes = 300 seconds
        # This is the base time unit for predictions
        self.resolution = MODEL_RESOLUTION

        # Initialize model storage - supports both GARCH-LSTM and legacy LSTM
        self.models: Dict[str, nn.Module] = {}
        self.model_types: Dict[str, str] = {}  # 'garch_lstm' or 'lstm'
        self.is_trained: Dict[str, bool] = {}

        # Normalization parameters (loaded from training checkpoints)
        self.normalize_mean: Dict[str, float] = {}
        self.normalize_std: Dict[str, float] = {}

        # Supported assets for 24h horizon
        self.supported_assets_24h = ["BTC", "SOL", "ETH", "XAUT", "SPYX", "NVDAX", "TSLAX", "AAPLX", "GOOGLX"]
        # Supported assets for 1h horizon
        self.supported_assets_1h = ["BTC", "SOL", "ETH", "XAUT"]
        # All supported assets
        self.supported_assets = list(set(self.supported_assets_24h + self.supported_assets_1h))

        # Load models at initialization (critical for 40s limit)
        print(f"Using device: {DEVICE}")
        self._load_models()

    def _load_models(self) -> None:
        """
        Load pre-trained models from disk.

        This is called during __init__ to ensure models are ready
        for fast inference. Supports both GARCH-LSTM and legacy LSTM models.
        Prioritizes GARCH-LSTM if available.
        """
        for asset in self.supported_assets:
            # Try GARCH-LSTM first, then fall back to legacy LSTM
            garch_path = self.model_dir / f"garch_lstm_{asset}.pt"
            lstm_path = self.model_dir / f"lstm_{asset}.pt"

            model_path = garch_path if garch_path.exists() else lstm_path

            if model_path.exists():
                try:
                    checkpoint = torch.load(
                        model_path,
                        map_location=DEVICE,
                        weights_only=False,
                    )

                    # Detect model type and architecture from checkpoint
                    if isinstance(checkpoint, dict):
                        model_type = checkpoint.get("model_type", "lstm")
                        saved_horizons = checkpoint.get("num_horizons", 1)
                        saved_hidden = checkpoint.get("hidden_size", self.hidden_size)
                        saved_layers = checkpoint.get("num_layers", self.num_layers)

                        # Get state dict
                        if "model_state_dict" in checkpoint:
                            state_dict = checkpoint["model_state_dict"]
                        elif "state_dict" in checkpoint:
                            state_dict = checkpoint["state_dict"]
                        else:
                            state_dict = checkpoint

                        # Infer num_horizons from fc_mu.weight shape
                        if "fc_mu.weight" in state_dict:
                            saved_horizons = state_dict["fc_mu.weight"].shape[0]

                        # Get normalization parameters for GARCH model
                        norm_mean = checkpoint.get("normalize_mean", 0.0)
                        norm_std = checkpoint.get("normalize_std", 1.0)

                        # Get CEEMDAN parameters
                        use_ceemdan = checkpoint.get("use_ceemdan", False)
                        num_imfs = checkpoint.get("num_imfs", 6)

                        # Create appropriate model based on type
                        if model_type in ("garch_lstm", "garch_ceemdan_lstm"):
                            model = GARCHLSTMModel(
                                hidden_size=saved_hidden,
                                num_layers=saved_layers,
                                num_horizons=saved_horizons,
                                norm_mean=norm_mean,
                                norm_std=norm_std,
                                use_ceemdan=use_ceemdan,
                                num_imfs=num_imfs,
                            ).to(DEVICE)
                            self.model_types[asset] = model_type
                        else:
                            model = LSTMDistributionModel(
                                input_size=1,
                                hidden_size=saved_hidden,
                                num_layers=saved_layers,
                                num_horizons=saved_horizons,
                            ).to(DEVICE)
                            self.model_types[asset] = "lstm"

                        # Load weights
                        model.load_state_dict(state_dict)
                        self.is_trained[asset] = checkpoint.get("is_trained", True)

                        # Load normalization parameters
                        self.normalize_mean[asset] = checkpoint.get("normalize_mean", 0.0)
                        self.normalize_std[asset] = checkpoint.get("normalize_std", 1.0)

                        # Load CEEMDAN IMF normalization parameters
                        if use_ceemdan:
                            self._imf_means = getattr(self, "_imf_means", {})
                            self._imf_stds = getattr(self, "_imf_stds", {})
                            self._imf_means[asset] = np.array(checkpoint.get("imf_means", [0.0] * num_imfs))
                            self._imf_stds[asset] = np.array(checkpoint.get("imf_stds", [1.0] * num_imfs))
                            self._use_ceemdan = getattr(self, "_use_ceemdan", {})
                            self._use_ceemdan[asset] = True
                            self._num_imfs = getattr(self, "_num_imfs", {})
                            self._num_imfs[asset] = num_imfs

                        # Store actual model horizons for this asset
                        self._model_horizons = getattr(self, "_model_horizons", {})
                        self._model_horizons[asset] = saved_horizons

                        print(f"✓ Loaded {model_type.upper()} for {asset} (horizons={saved_horizons})")
                        print(
                            f"  Normalization: mean={self.normalize_mean[asset]:.6f}, std={self.normalize_std[asset]:.6f}"
                        )
                        if use_ceemdan:
                            print(f"  CEEMDAN: {num_imfs} IMFs")

                        # Print GARCH params if available
                        if model_type in ("garch_lstm", "garch_ceemdan_lstm") and hasattr(model, "garch"):
                            omega = float(model.garch.omega.detach().cpu())
                            alpha = float(model.garch.alpha.detach().cpu())
                            beta = float(model.garch.beta.detach().cpu())
                            print(f"  GARCH: ω={omega:.6f}, α={alpha:.4f}, β={beta:.4f}")
                    else:
                        # Legacy format: raw state dict
                        saved_horizons = 1
                        if "fc_mu.weight" in checkpoint:
                            saved_horizons = checkpoint["fc_mu.weight"].shape[0]

                        model = LSTMDistributionModel(
                            input_size=1,
                            hidden_size=self.hidden_size,
                            num_layers=self.num_layers,
                            num_horizons=saved_horizons,
                        ).to(DEVICE)

                        model.load_state_dict(checkpoint)
                        self.is_trained[asset] = True
                        self.normalize_mean[asset] = 0.0
                        self.normalize_std[asset] = 1.0
                        self.model_types[asset] = "lstm"
                        self._model_horizons = getattr(self, "_model_horizons", {})
                        self._model_horizons[asset] = saved_horizons

                    # Set model to eval mode
                    model.eval()
                    self.models[asset] = model

                except Exception as e:
                    print(f"✗ Failed to load model for {asset}: {e}")
                    self.is_trained[asset] = False
                    self.model_types[asset] = "lstm"
                    # Create fallback model
                    model = LSTMDistributionModel(
                        input_size=1,
                        hidden_size=self.hidden_size,
                        num_layers=self.num_layers,
                        num_horizons=self.num_horizons,
                    ).to(DEVICE)
                    model.eval()
                    self.models[asset] = model
            else:
                self.is_trained[asset] = False
                self.model_types[asset] = "lstm"
                # Create uninitialized model for potential future use
                model = LSTMDistributionModel(
                    input_size=1,
                    hidden_size=self.hidden_size,
                    num_layers=self.num_layers,
                    num_horizons=self.num_horizons,
                ).to(DEVICE)
                model.eval()
                self.models[asset] = model

    def predict(self, asset: str, horizon: int, step: int) -> List[Dict[str, Any]]:
        """
        Produce a sequence of incremental return distributions for a single
        (asset, horizon, step) configuration.

        This method is called automatically by TrackerBase.predict_all()
        for each step resolution requested by the game.

        The model internally works with LOG RETURNS for scale-invariant predictions:
            L = ln(P_t / P_{t-k}) ~ N(μ_L, σ_L²)

        Multi-horizon forecasting: The model predicts (μ, σ) for EACH step independently,
        rather than predicting one step and scaling.

        Output uses EXACT shifted lognormal distribution (no Gaussian approximation):
            Price diff r = P × (e^L - 1) follows Lognorm(s=σ_L, loc=-P, scale=P×e^{μ_L})

        Args:
            asset: Asset identifier (e.g., 'BTC', 'SOL', 'ETH')
            horizon: Total prediction horizon in seconds (e.g., 86400 for 1 day)
            step: Step size in seconds for each prediction (e.g., 3600 for 1 hour)

        Returns:
            List of density dictionaries with length = horizon // step.
            Each dictionary follows the density_pdf specification:
            {
                "step": k * step,
                "type": "mixture",
                "components": [{
                    "density": {
                        "type": "builtin",
                        "name": "lognorm",
                        "params": {"s": σ_L, "loc": -P, "scale": P×e^{μ_L}}
                    },
                    "weight": 1
                }]
            }
        """
        # Retrieve recent historical prices using TrackerBase's prices store
        # Resolution: 5 minutes (300s) - must be a multiple of 60s
        price_points = self.prices.get_prices(asset, days=3, resolution=self.resolution)

        if not price_points:
            return []

        past_times, past_prices = zip(*price_points)
        past_prices = np.array(past_prices)

        # Get the last known price for log-to-absolute conversion
        last_price = float(past_prices[-1])

        if last_price <= 0:
            return []

        # Compute LOG RETURNS: ln(P_t / P_{t-1})
        # This makes all assets (BTC, XAUT, etc.) scale-invariant
        valid_mask = past_prices[:-1] > 0
        log_returns = np.log(past_prices[1:][valid_mask] / past_prices[:-1][valid_mask])
        log_returns = log_returns[np.isfinite(log_returns)]

        if len(log_returns) == 0:
            return []

        # Number of prediction segments
        num_segments = horizon // step

        # Try multi-horizon LSTM prediction with temporal scaling
        lstm_predictions = self._predict_with_lstm(asset, log_returns, num_segments, step)

        nu_list = None
        if lstm_predictions is not None:
            # Use LSTM predictions (already in log-space for each horizon)
            mu_L_list, sigma_L_list, nu_list = lstm_predictions
        else:
            # Fallback: estimate from historical data and scale
            mu_L = float(np.mean(log_returns))
            sigma_L = float(np.std(log_returns))
            if sigma_L <= 0:
                sigma_L = 1e-6

            # Scale for each horizon (fallback when no trained model)
            mu_L_list = []
            sigma_L_list = []
            for k in range(1, num_segments + 1):
                scale_factor = step / self.resolution
                mu_L_list.append(scale_factor * mu_L)
                sigma_L_list.append(np.sqrt(scale_factor) * sigma_L)

        # Construct one predictive distribution per future time step.
        # Each distribution models the incremental return over a `step`-second interval.
        distributions = []
        for k in range(1, num_segments + 1):
            idx = k - 1

            # Get log-space parameters for this horizon
            if idx < len(mu_L_list):
                mu_L_scaled = mu_L_list[idx]
                sigma_L_scaled = sigma_L_list[idx]
                nu_val = nu_list[idx] if nu_list is not None else None
            else:
                # If we have fewer predictions than needed, use the last one
                mu_L_scaled = mu_L_list[-1]
                sigma_L_scaled = sigma_L_list[-1]
                nu_val = nu_list[-1] if nu_list is not None else None

            # Determine distribution type based on whether we have Student-t parameter
            if nu_val is not None and nu_val > 2.0:
                # Student-t distribution for fat-tailed price movements
                #
                # For Student-t: if L ~ t(df=ν, loc=μ, scale=σ), the price diff r = P × (e^L - 1)
                # Approximation: For small log returns, e^L ≈ 1 + L, so r ≈ P × L
                # Thus r ~ t(df=ν, loc=P×μ, scale=P×σ)
                #
                # This captures fat tails better than lognormal for volatile assets.

                df = float(nu_val)
                loc = float(last_price * mu_L_scaled)  # expected price change
                scale = float(last_price * max(sigma_L_scaled, 1e-8))  # scale

                distributions.append(
                    {
                        "step": k * step,
                        "type": "mixture",
                        "components": [
                            {
                                "density": {
                                    "type": "builtin",
                                    "name": "t",
                                    "params": {"df": df, "loc": loc, "scale": scale},
                                },
                                "weight": 1,
                            }
                        ],
                    }
                )
            else:
                # Fallback to EXACT shifted lognormal distribution
                # (NO Gaussian approximation - mathematically exact)
                #
                # Mathematical derivation:
                # If L ~ N(μ_L, σ_L²), then e^L is lognormal.
                # Price diff: r = P × (e^L - 1) = P × e^L - P
                #
                # This is a SHIFTED LOGNORMAL distribution:
                #   P × e^L ~ Lognorm(s=σ_L, scale=P×exp(μ_L))
                #   r = P × e^L - P ~ Lognorm(s=σ_L, loc=-P, scale=P×exp(μ_L))
                #
                # scipy/densitypdf lognorm params:
                #   s     = shape = σ_L (log-space std)
                #   loc   = shift = -P (shift by negative current price)
                #   scale = P × exp(μ_L)

                s = float(max(sigma_L_scaled, 1e-8))  # shape parameter (must be positive)
                loc = float(-last_price)  # shift parameter
                scale = float(last_price * np.exp(mu_L_scaled))  # scale parameter

                distributions.append(
                    {
                        "step": k * step,
                        "type": "mixture",
                        "components": [
                            {
                                "density": {
                                    "type": "builtin",
                                    "name": "lognorm",
                                    "params": {"s": s, "loc": loc, "scale": scale},
                                },
                                "weight": 1,
                            }
                        ],
                    }
                )

        return distributions

    def _predict_with_lstm(
        self, asset: str, log_returns: np.ndarray, num_segments: int, step: int = 3600
    ) -> Optional[tuple]:
        """
        Use multi-horizon LSTM model to predict log-space distribution parameters
        for each forecast horizon.

        The model was trained on NORMALIZED log returns at 5-minute resolution.
        Each model output represents a 5-minute ahead prediction.

        Aggregation/Subdivision Strategy:
            - If step > resolution (e.g., 1 hour): aggregate multiple 5-min predictions
            - If step < resolution (e.g., 1 min): subdivide 5-min predictions
            - If step == resolution (5 min): use predictions directly

        Args:
            asset: Asset identifier
            log_returns: Array of historical LOG returns (not normalized)
            num_segments: Number of forecast segments needed
            step: Step size in seconds (e.g., 3600 for 1 hour, 60 for 1 minute)

        Returns:
            Tuple of (mu_L_list, sigma_L_list) in log-return space for each horizon,
            or None if prediction fails
        """
        # Check if we have a trained model for this asset
        if asset not in self.models or not self.is_trained.get(asset, False):
            return None

        # Check if we have enough data
        if len(log_returns) < self.sequence_length:
            return None

        model = self.models[asset]

        # Get normalization parameters
        norm_mean = self.normalize_mean.get(asset, 0.0)
        norm_std = self.normalize_std.get(asset, 1.0)

        if norm_std < 1e-10:
            norm_std = 1e-10

        model_type = self.model_types.get(asset, "lstm")

        # Check if this model uses CEEMDAN
        use_ceemdan = getattr(self, "_use_ceemdan", {}).get(asset, False)
        input_tensor = None  # Will be set below

        if use_ceemdan and model_type == "garch_ceemdan_lstm":
            # CEEMDAN mode: decompose returns into IMFs
            num_imfs = getattr(self, "_num_imfs", {}).get(asset, 6)
            imf_means = getattr(self, "_imf_means", {}).get(asset, np.zeros(num_imfs))
            # Note: imf_stds is stored for reference but NOT used for normalization
            # We use global norm_std for all IMFs to preserve relative importance

            # Decompose log returns into IMFs (causal, no look-ahead)
            ceemdan = CEEMDANFeatureExtractor(max_imfs=num_imfs, device=str(DEVICE))
            imfs = ceemdan.decompose(log_returns)  # (N, num_imfs)

            if imfs.shape[0] < self.sequence_length or imfs.shape[1] < num_imfs:
                # Fallback to non-CEEMDAN mode
                use_ceemdan = False
            else:
                # GLOBAL normalization: center each IMF, scale ALL by global norm_std
                # This preserves relative importance of different frequency bands
                normalized_imfs = (imfs - imf_means) / norm_std

                # Prepare input sequence: (batch, seq_len, num_imfs)
                input_seq = normalized_imfs[-self.sequence_length :]
                input_tensor = torch.FloatTensor(input_seq).unsqueeze(0).to(DEVICE)  # (1, seq_len, num_imfs)

        if not use_ceemdan:
            # Legacy mode: normalized returns
            normalized_returns = (log_returns - norm_mean) / norm_std
            input_seq = normalized_returns[-self.sequence_length :]

            if model_type in ("garch_lstm", "garch_ceemdan_lstm"):
                # GARCH-LSTM expects (batch, seq_len) without last dimension
                input_tensor = torch.FloatTensor(input_seq).reshape(1, self.sequence_length).to(DEVICE)
            else:
                # Legacy LSTM expects (batch, seq_len, 1)
                input_tensor = torch.FloatTensor(input_seq).reshape(1, self.sequence_length, 1).to(DEVICE)

        try:
            with torch.no_grad():
                # Get predictions with Student-t degrees of freedom
                outputs = model(input_tensor, return_nu=True)
                if len(outputs) == 3:
                    mu_norm, sigma_norm, nu = outputs
                    nu = nu.cpu().numpy().flatten()  # (num_horizons,)
                else:
                    mu_norm, sigma_norm = outputs
                    nu = None

                mu_norm = mu_norm.cpu().numpy().flatten()  # (num_horizons,)
                sigma_norm = sigma_norm.cpu().numpy().flatten()  # (num_horizons,)

            # Validate outputs
            valid_mask = np.isfinite(mu_norm) & np.isfinite(sigma_norm) & (sigma_norm > 0)
            if not np.any(valid_mask):
                return None

            # Denormalize: convert from normalized space back to log-return space
            mu_L_raw = mu_norm * norm_std + norm_mean
            sigma_L_raw = sigma_norm * norm_std

            # Store nu for Student-t output (if available)
            self._last_nu = nu

            mu_L_list = []
            sigma_L_list = []
            nu_list = [] if nu is not None else None

            if step >= self.resolution:
                # AGGREGATION: step >= 5 minutes
                # Combine multiple 5-minute predictions into larger segments
                steps_per_segment = step // self.resolution  # e.g., 12 for 1 hour

                for seg in range(num_segments):
                    start_idx = seg * steps_per_segment
                    end_idx = (seg + 1) * steps_per_segment

                    if start_idx < len(mu_L_raw):
                        actual_end = min(end_idx, len(mu_L_raw))
                        mu_available = mu_L_raw[start_idx:actual_end]
                        sigma_available = sigma_L_raw[start_idx:actual_end]

                        # Sum means, sqrt-sum variances
                        mu_segment = np.sum(mu_available)
                        sigma_segment = np.sqrt(np.sum(sigma_available**2))

                        # Extrapolate missing steps
                        missing_steps = end_idx - actual_end
                        if missing_steps > 0:
                            mu_segment += mu_L_raw[-1] * missing_steps
                            sigma_segment = np.sqrt(sigma_segment**2 + (sigma_L_raw[-1] ** 2) * missing_steps)

                        # For nu: use harmonic mean for aggregation (more conservative)
                        if nu is not None:
                            nu_available = nu[start_idx:actual_end]
                            nu_segment = float(len(nu_available) / np.sum(1.0 / nu_available))
                        else:
                            nu_segment = None
                    else:
                        # Beyond model's horizon
                        mu_segment = mu_L_raw[-1] * steps_per_segment
                        sigma_segment = sigma_L_raw[-1] * np.sqrt(steps_per_segment)
                        nu_segment = float(nu[-1]) if nu is not None else None

                    mu_L_list.append(float(mu_segment))
                    sigma_L_list.append(float(sigma_segment))
                    if nu_list is not None:
                        nu_list.append(nu_segment)
            else:
                # SUBDIVISION: step < 5 minutes (e.g., 1-minute steps)
                # Subdivide each 5-minute prediction into smaller steps
                subdivisions = self.resolution // step  # e.g., 5 for 1-minute steps

                for seg in range(num_segments):
                    # Which 5-minute prediction does this segment belong to?
                    parent_idx = seg // subdivisions

                    if parent_idx < len(mu_L_raw):
                        # Subdivide: divide mean by subdivisions, divide variance by subdivisions
                        # If 5min return ~ N(μ, σ²), then 1min return ~ N(μ/5, σ²/5)
                        mu_segment = mu_L_raw[parent_idx] / subdivisions
                        sigma_segment = sigma_L_raw[parent_idx] / np.sqrt(subdivisions)
                        nu_segment = float(nu[parent_idx]) if nu is not None else None
                    else:
                        # Beyond model's horizon
                        mu_segment = mu_L_raw[-1] / subdivisions
                        sigma_segment = sigma_L_raw[-1] / np.sqrt(subdivisions)
                        nu_segment = float(nu[-1]) if nu is not None else None

                    mu_L_list.append(float(mu_segment))
                    sigma_L_list.append(float(sigma_segment))
                    if nu_list is not None:
                        nu_list.append(nu_segment)

            return mu_L_list, sigma_L_list, nu_list

        except Exception as e:
            print(f"LSTM prediction error for {asset}: {e}")
            return None


# ============================================================================
# Fallback Gaussian Tracker (Simple Baseline)
# ============================================================================


class GaussianStepTracker(TrackerBase):
    """
    A simple baseline tracker that models future incremental returns.

    Uses LOG RETURNS internally for scale-invariant predictions:
        L = ln(P_t / P_{t-k}) ~ N(μ_L, σ_L²)

    Outputs EXACT shifted lognormal distribution (no Gaussian approximation):
        Price diff r = P × (e^L - 1) ~ Lognorm(s=σ_L, loc=-P, scale=P×e^{μ_L})

    This is useful as a baseline comparison for more sophisticated models.
    """

    def __init__(self):
        super().__init__()
        self.resolution = 5 * 60  # 5 minutes

    def predict(self, asset: str, horizon: int, step: int) -> List[Dict[str, Any]]:
        """
        Produce a sequence of incremental return distributions.

        Args:
            asset: Asset identifier
            horizon: Total prediction horizon in seconds
            step: Step size in seconds

        Returns:
            List of density dictionaries following density_pdf specification
        """
        # Retrieve recent historical prices
        price_points = self.prices.get_prices(asset, days=3, resolution=self.resolution)

        if not price_points:
            return []

        past_times, past_prices = zip(*price_points)
        past_prices = np.array(past_prices)

        # Get last price for log-to-absolute conversion
        last_price = float(past_prices[-1])

        if last_price <= 0:
            return []

        # Compute LOG RETURNS
        valid_mask = past_prices[:-1] > 0
        log_returns = np.log(past_prices[1:][valid_mask] / past_prices[:-1][valid_mask])
        log_returns = log_returns[np.isfinite(log_returns)]

        if len(log_returns) == 0:
            return []

        # Estimate log-space parameters
        mu_L = float(np.mean(log_returns))
        sigma_L = float(np.std(log_returns))

        if sigma_L <= 0:
            sigma_L = 1e-6

        num_segments = horizon // step

        distributions = []
        for k in range(1, num_segments + 1):
            # Scale log-space parameters
            scale_factor = step / self.resolution
            mu_L_scaled = scale_factor * mu_L
            sigma_L_scaled = np.sqrt(scale_factor) * sigma_L

            # Use EXACT shifted lognormal distribution
            # r = P × (e^L - 1) ~ Lognorm(s=σ_L, loc=-P, scale=P×e^{μ_L})
            s = float(max(sigma_L_scaled, 1e-8))
            loc = float(-last_price)
            scale = float(last_price * np.exp(mu_L_scaled))

            distributions.append(
                {
                    "step": k * step,
                    "type": "mixture",
                    "components": [
                        {
                            "density": {
                                "type": "builtin",
                                "name": "lognorm",
                                "params": {"s": s, "loc": loc, "scale": scale},
                            },
                            "weight": 1,
                        }
                    ],
                }
            )

        return distributions
