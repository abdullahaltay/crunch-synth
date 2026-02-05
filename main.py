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

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

# CrunchDAO Synth imports
from crunch_synth import TrackerBase

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Default model directory - Docker container compatible
# In Docker: /workspace/submission/code/resources
# Locally: relative to this file
_DOCKER_MODEL_PATH = Path("/workspace/submission/code/resources")
_LOCAL_MODEL_PATH = Path(__file__).parent / "resources"
DEFAULT_MODEL_DIR = _DOCKER_MODEL_PATH if _DOCKER_MODEL_PATH.exists() else _LOCAL_MODEL_PATH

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
# RMSNorm - Energy-Preserving Normalization for IMF Features
# ============================================================================


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.

    Unlike LayerNorm which subtracts mean and divides by std (destroying relative scale),
    RMSNorm only divides by RMS, preserving the relative energy differences between features.

    This is crucial for CEEMDAN-decomposed signals where:
    - IMF1 (high-freq) has ~40x more energy than IMF6 (trend)
    - LayerNorm would make them appear equally important
    - RMSNorm preserves this energy hierarchy while stabilizing gradients

    Formula: y = x / RMS(x) * gain, where RMS(x) = sqrt(mean(x^2))
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.dim = dim
        # Learnable gain parameter (like LayerNorm's weight)
        self.gain = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply RMS normalization.

        Args:
            x: Input tensor of shape (..., dim)

        Returns:
            Normalized tensor with same shape, preserving relative scale
        """
        # Compute RMS over last dimension
        rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.eps)
        # Normalize and apply learnable gain
        return (x / rms) * self.gain


# ============================================================================
# Kalman Filter Layer - State-Space Noise Control (Per-IMF Processing)
# ============================================================================


class KalmanFilterLayer(nn.Module):
    """
    Kalman Filter as a differentiable PyTorch layer for state-space modeling.

    IMPROVED: Now processes each IMF independently with frequency-adaptive noise parameters.
    High-frequency IMFs (IMF1-3) have different noise characteristics than low-frequency (IMF4-6).

    Extracts hidden states (position, velocity, acceleration) from noisy observations.
    Particularly useful for assets with high noise (nu close to 2.1 like SPYX, XAUT, NVDAX).

    State-Space Model:
        State: [position, velocity, acceleration]
        Observation: noisy price/return signal

    The filter provides:
        - Smoothed position (trend)
        - Velocity (momentum/direction)
        - Acceleration (change in momentum)
    """

    def __init__(
        self,
        state_dim: int = 3,  # position, velocity, acceleration
        obs_dim: int = 1,
        process_noise: float = 0.01,
        obs_noise: float = 0.1,
        dt: float = 1.0,
        num_imfs: int = 6,  # NEW: number of IMF channels
    ):
        super().__init__()

        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.dt = dt
        self.num_imfs = num_imfs

        # === NEW: Per-IMF learnable noise parameters ===
        # High-frequency IMFs (index 0-2) have higher observation noise
        # Low-frequency IMFs (index 3-5) have lower observation noise
        initial_obs_noise = torch.tensor(
            [np.log(obs_noise * (2.0 - i * 0.3)) for i in range(num_imfs)], dtype=torch.float32
        )
        self.log_obs_noise_per_imf = nn.Parameter(initial_obs_noise)  # (num_imfs,)

        # Per-IMF process noise (learnable)
        initial_process_noise = torch.tensor(
            [[np.log(process_noise * (1.5 - i * 0.2))] * state_dim for i in range(num_imfs)], dtype=torch.float32
        )
        self.log_process_noise_per_imf = nn.Parameter(initial_process_noise)  # (num_imfs, state_dim)

        # State transition matrix F (constant velocity model with acceleration)
        F = torch.tensor(
            [
                [1.0, dt, 0.5 * dt * dt],
                [0.0, 1.0, dt],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )
        self.register_buffer("F", F)

        # Observation matrix H (we only observe position)
        H = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
        self.register_buffer("H", H)

    def get_Q(self, imf_idx: int, device: torch.device) -> torch.Tensor:
        """Process noise covariance for specific IMF (diagonal)."""
        return torch.diag(torch.exp(self.log_process_noise_per_imf[imf_idx])).to(device)

    def get_R(self, imf_idx: int, device: torch.device) -> torch.Tensor:
        """Observation noise covariance for specific IMF."""
        return torch.exp(self.log_obs_noise_per_imf[imf_idx]).unsqueeze(0).unsqueeze(0).to(device)

    def forward_single(self, observations: torch.Tensor, imf_idx: int = 0) -> torch.Tensor:
        """
        Apply Kalman filter to a single channel with IMF-specific noise.

        Args:
            observations: (batch, seq_len) - noisy signal for one IMF
            imf_idx: Index of IMF (0=highest freq, 5=lowest freq)

        Returns:
            states: (batch, seq_len, 3) - [position, velocity, acceleration]
        """
        batch_size, seq_len = observations.shape
        device = observations.device

        x = torch.zeros(batch_size, self.state_dim, device=device)
        x[:, 0] = observations[:, 0]

        P = torch.eye(self.state_dim, device=device).unsqueeze(0).expand(batch_size, -1, -1) * 1.0
        P = P.clone()

        # Get IMF-specific noise matrices
        Q = self.get_Q(imf_idx, device)
        R = self.get_R(imf_idx, device)
        F = self.F.to(device)
        H = self.H.to(device)

        states_list = []

        for t in range(seq_len):
            x_pred = torch.einsum("ij,bj->bi", F, x)
            P_pred = torch.einsum("ij,bjk,lk->bil", F, P, F) + Q.unsqueeze(0)

            z = observations[:, t : t + 1]
            y = z - torch.einsum("ij,bj->bi", H, x_pred)
            S = torch.einsum("ij,bjk,lk->bil", H, P_pred, H) + R

            S_inv = 1.0 / (S + 1e-8)
            K = torch.einsum("bij,kj->bik", P_pred, H) * S_inv

            x = x_pred + (K @ y.unsqueeze(-1)).squeeze(-1)

            I_KH = torch.eye(self.state_dim, device=device).unsqueeze(0) - torch.einsum("bij,jk->bik", K, H)
            P = torch.einsum("bij,bjk->bik", I_KH, P_pred)

            states_list.append(x)

        return torch.stack(states_list, dim=1)

    def forward_all_imfs(self, imfs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Apply Kalman filter to ALL IMFs in PARALLEL using batched operations.

        OPTIMIZED: Instead of looping over each IMF sequentially, we:
        1. Reshape (batch, seq_len, num_imfs) -> (batch * num_imfs, seq_len)
        2. Run single batched Kalman pass with expanded noise matrices
        3. Reshape back to (batch, seq_len, num_imfs)

        This gives ~6x speedup by leveraging GPU parallelism.

        Args:
            imfs: (batch, seq_len, num_imfs) - all IMF channels

        Returns:
            smoothed_imfs: (batch, seq_len, num_imfs) - smoothed positions
            velocities: (batch, seq_len, num_imfs) - velocity per IMF
            accelerations: (batch, seq_len, num_imfs) - acceleration per IMF
        """
        batch_size, seq_len, num_imfs = imfs.shape
        device = imfs.device
        actual_imfs = min(num_imfs, self.num_imfs)

        # === BATCHED KALMAN: Process all IMFs in parallel ===
        # Reshape: (batch, seq_len, num_imfs) -> (batch * num_imfs, seq_len)
        imfs_flat = imfs[:, :, :actual_imfs].permute(0, 2, 1).reshape(batch_size * actual_imfs, seq_len)

        # Create IMF indices for each element in the flattened batch
        # [0,1,2,3,4,5, 0,1,2,3,4,5, ...] repeated batch_size times
        imf_indices = torch.arange(actual_imfs, device=device).repeat(batch_size)  # (batch * num_imfs,)

        # Run batched Kalman filter
        states = self._forward_batched(imfs_flat, imf_indices)  # (batch * num_imfs, seq_len, 3)

        # Reshape back: (batch * num_imfs, seq_len, 3) -> (batch, num_imfs, seq_len, 3)
        states = states.reshape(batch_size, actual_imfs, seq_len, self.state_dim)

        # Permute to (batch, seq_len, num_imfs) for each component
        smoothed = states[:, :, :, 0].permute(0, 2, 1)  # position
        velocities = states[:, :, :, 1].permute(0, 2, 1)  # velocity
        accelerations = states[:, :, :, 2].permute(0, 2, 1)  # acceleration

        return smoothed, velocities, accelerations

    def _forward_batched(self, observations: torch.Tensor, imf_indices: torch.Tensor) -> torch.Tensor:
        """
        Batched Kalman filter for multiple IMFs with different noise parameters.

        Args:
            observations: (total_batch, seq_len) - flattened observations
            imf_indices: (total_batch,) - IMF index for each batch element

        Returns:
            states: (total_batch, seq_len, 3) - filtered states
        """
        total_batch, seq_len = observations.shape
        device = observations.device

        # Initialize state
        x = torch.zeros(total_batch, self.state_dim, device=device)
        x[:, 0] = observations[:, 0]

        # Initialize covariance (diagonal for efficiency)
        P = torch.eye(self.state_dim, device=device).unsqueeze(0).expand(total_batch, -1, -1).clone()

        # Get per-sample noise matrices based on IMF indices
        # Q: (total_batch, state_dim, state_dim) - diagonal
        process_noise = torch.exp(self.log_process_noise_per_imf[imf_indices])  # (total_batch, state_dim)
        Q = torch.diag_embed(process_noise)  # (total_batch, state_dim, state_dim)

        # R: (total_batch, 1, 1)
        obs_noise = torch.exp(self.log_obs_noise_per_imf[imf_indices])  # (total_batch,)
        R = obs_noise.unsqueeze(-1).unsqueeze(-1)  # (total_batch, 1, 1)

        F = self.F.to(device)  # (state_dim, state_dim)
        H = self.H.to(device)  # (1, state_dim)

        states_list = []

        for t in range(seq_len):
            # Predict
            x_pred = torch.einsum("ij,bj->bi", F, x)  # (total_batch, state_dim)
            P_pred = torch.einsum("ij,bjk,lk->bil", F, P, F) + Q  # (total_batch, state_dim, state_dim)

            # Update
            z = observations[:, t : t + 1]  # (total_batch, 1)
            y = z - torch.einsum("ij,bj->bi", H, x_pred)  # Innovation: (total_batch, 1)

            S = torch.einsum("ij,bjk,lk->bil", H, P_pred, H) + R  # (total_batch, 1, 1)
            S_inv = 1.0 / (S + 1e-8)

            K = torch.einsum("bij,kj->bik", P_pred, H) * S_inv  # Kalman gain: (total_batch, state_dim, 1)

            x = x_pred + (K @ y.unsqueeze(-1)).squeeze(-1)  # (total_batch, state_dim)

            I_KH = torch.eye(self.state_dim, device=device).unsqueeze(0) - torch.einsum("bij,jk->bik", K, H)
            P = torch.einsum("bij,bjk->bik", I_KH, P_pred)

            states_list.append(x)

        return torch.stack(states_list, dim=1)  # (total_batch, seq_len, state_dim)

    def extract_features(self, observations: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Extract velocity and acceleration features from observations (legacy single-channel).

        Args:
            observations: (batch, seq_len) - noisy signal

        Returns:
            position, velocity, acceleration: each (batch, seq_len)
        """
        states = self.forward_single(observations, imf_idx=0)
        return states[:, :, 0], states[:, :, 1], states[:, :, 2]


# ============================================================================
# Hierarchical IMF-Aware Attention Module
# ============================================================================


class HierarchicalIMFAttention(nn.Module):
    """
    HIERARCHICAL Feature-level attention mechanism for IMF selection.

    IMPROVEMENT: Instead of flat attention over all IMFs, uses a two-stage approach:
    1. First stage: Process low-frequency (stable) IMFs (IMF4-6) for trend extraction
    2. Second stage: Process high-frequency (volatile) IMFs (IMF1-3) conditioned on trend

    This hierarchical structure prevents the trend signal from being "lost in noise"
    and allows the model to better separate trend from microstructure.

    Applied BEFORE LSTM to provide hierarchically-weighted IMF input.
    """

    def __init__(
        self,
        num_imfs: int = 6,
        hidden_dim: int = 32,
        num_heads: int = 2,
    ):
        super().__init__()

        self.num_imfs = num_imfs
        self.hidden_dim = hidden_dim

        # Split IMFs into low-freq (trend) and high-freq (noise)
        self.low_freq_start = num_imfs // 2  # IMF4-6 (indices 3-5)
        self.num_low_freq = num_imfs - self.low_freq_start
        self.num_high_freq = self.low_freq_start

        # === Stage 1: Low-frequency (trend) attention ===
        self.low_freq_proj = nn.Linear(1, hidden_dim)
        self.low_freq_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True,
        )
        self.low_freq_norm = nn.LayerNorm(hidden_dim)

        # === Stage 2: High-frequency (noise) attention, conditioned on trend ===
        self.high_freq_proj = nn.Linear(1, hidden_dim)
        # Cross-attention: high-freq queries, low-freq keys/values
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True,
        )
        self.high_freq_self_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True,
        )
        self.high_freq_norm = nn.LayerNorm(hidden_dim)

        # Output projections
        self.low_freq_out = nn.Linear(hidden_dim, 1)
        self.high_freq_out = nn.Linear(hidden_dim, 1)

        # Learnable frequency-group importance (trend vs noise)
        self.trend_weight = nn.Parameter(torch.tensor(0.6))  # Slightly favor trend
        self.noise_weight = nn.Parameter(torch.tensor(0.4))

        # Per-IMF fine-tuning priors
        self.imf_prior = nn.Parameter(torch.linspace(-0.3, 0.3, num_imfs))

    def forward(self, imfs: torch.Tensor) -> torch.Tensor:
        """
        Apply hierarchical attention-weighted combination of IMFs.

        Args:
            imfs: (batch, seq_len, num_imfs) - IMF features

        Returns:
            weighted_imfs: (batch, seq_len, num_imfs) - hierarchically-reweighted IMFs
        """
        batch_size, seq_len, num_imfs = imfs.shape

        # Split into low and high frequency groups
        high_freq_imfs = imfs[:, :, : self.low_freq_start]  # IMF1-3 (batch, seq, 3)
        low_freq_imfs = imfs[:, :, self.low_freq_start :]  # IMF4-6 (batch, seq, 3)

        # Reshape for attention
        low_flat = low_freq_imfs.reshape(batch_size * seq_len, self.num_low_freq, 1)
        high_flat = high_freq_imfs.reshape(batch_size * seq_len, self.num_high_freq, 1)

        # === Stage 1: Process low-frequency (trend) IMFs ===
        low_proj = self.low_freq_proj(low_flat)  # (batch*seq, 3, hidden)
        low_attn, _ = self.low_freq_attention(low_proj, low_proj, low_proj)
        low_attn = self.low_freq_norm(low_proj + low_attn)

        # === Stage 2: Process high-frequency IMFs conditioned on trend ===
        high_proj = self.high_freq_proj(high_flat)  # (batch*seq, 3, hidden)

        # Cross-attention: high-freq queries attend to low-freq context
        # This allows noise filtering to be informed by the trend
        cross_attn, _ = self.cross_attention(
            query=high_proj,
            key=low_attn,
            value=low_attn,
        )

        # Self-attention among high-freq IMFs
        high_self_attn, _ = self.high_freq_self_attention(high_proj, high_proj, high_proj)

        # Combine cross and self attention
        high_combined = high_proj + 0.5 * cross_attn + 0.5 * high_self_attn
        high_attn = self.high_freq_norm(high_combined)

        # === Output projections ===
        low_weights = self.low_freq_out(low_attn).squeeze(-1)  # (batch*seq, 3)
        high_weights = self.high_freq_out(high_attn).squeeze(-1)  # (batch*seq, 3)

        # Reshape back
        low_weights = low_weights.reshape(batch_size, seq_len, self.num_low_freq)
        high_weights = high_weights.reshape(batch_size, seq_len, self.num_high_freq)

        # Apply group-level importance weighting
        trend_scale = torch.sigmoid(self.trend_weight) * 2
        noise_scale = torch.sigmoid(self.noise_weight) * 2

        # Combine weights and apply per-IMF prior
        all_weights = torch.cat([high_weights, low_weights], dim=-1)  # (batch, seq, 6)
        prior = self.imf_prior.unsqueeze(0).unsqueeze(0)  # (1, 1, 6)
        all_weights = all_weights + prior * 0.1

        # Apply different scales to frequency groups
        scaling = torch.ones(num_imfs, device=imfs.device)
        scaling[: self.low_freq_start] = noise_scale
        scaling[self.low_freq_start :] = trend_scale

        # Final weighted IMFs
        weighted = torch.sigmoid(all_weights) * scaling.unsqueeze(0).unsqueeze(0)
        return imfs * weighted


# Alias for backward compatibility
IMFAttention = HierarchicalIMFAttention


# ============================================================================
# Mixture Density Network (MDN) Head - Multi-Modal Distribution Modeling
# ============================================================================


class MixtureDensityHead(nn.Module):
    """
    Mixture Density Network head for multi-modal distribution prediction.

    Instead of predicting a single (μ, σ, ν), MDN predicts K mixture components:
    - π_k: mixing weights (sum to 1)
    - μ_k: component means
    - σ_k: component standard deviations
    - ν_k: component degrees of freedom (for Student-t)

    This is particularly effective for assets like XAUT (gold) that exhibit
    distinct market regimes:
    1. Normal trading (low vol, mean-reverting)
    2. Safe-haven rallies (positive skew during crises)
    3. Selloffs (negative skew during risk-on)

    The MDN learns to allocate probability mass across these regimes.

    Architecture:
        hidden_state -> [π_head, μ_head, σ_head, ν_head] -> K components each

    Loss: Negative log-likelihood of mixture:
        -log(Σ_k π_k * p(y | μ_k, σ_k, ν_k))

    IMPROVEMENTS:
    - Variance cap for low-ν components (ν < 4) to prevent artificial sigma inflation
    - Asset-specific temperature scaling (0.5 for crypto, 0.8 for stable assets like XAUT)
    - Mode selection option for better CRPS on certain assets
    """

    def __init__(
        self,
        hidden_size: int = 64,
        num_horizons: int = 48,
        num_components: int = 3,  # K mixture components
        min_sigma: float = 1e-4,
        max_sigma: float = 10.0,
        temperature: float = 0.5,  # NEW: Configurable temperature for softmax
        variance_cap_nu_threshold: float = 4.0,  # NEW: ν threshold for variance cap
        variance_cap_multiplier: float = 10.0,  # NEW: Max variance multiplier for low-ν
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_horizons = num_horizons
        self.num_components = num_components
        self.min_sigma = min_sigma
        self.max_sigma = max_sigma
        self.temperature = temperature  # NEW: Configurable softmax temperature
        self.variance_cap_nu_threshold = variance_cap_nu_threshold  # NEW: ν threshold
        self.variance_cap_multiplier = variance_cap_multiplier  # NEW: Max variance multiplier

        # Output size per horizon: K * (π + μ + σ + ν) = K * 4
        # But π is shared across components (softmax), so: K + K + K + K = 4K

        # Mixing weights (π): softmax over K components
        self.fc_pi = nn.Linear(hidden_size, num_horizons * num_components)

        # Component means (μ): one per component per horizon
        self.fc_mu = nn.Linear(hidden_size, num_horizons * num_components)

        # Component log-sigmas: ensures positivity
        self.fc_log_sigma = nn.Linear(hidden_size, num_horizons * num_components)

        # Component log-nu: Student-t degrees of freedom
        self.fc_log_nu = nn.Linear(hidden_size, num_horizons * num_components)

        # === Regime-specific initialization ===
        # Initialize components to capture different regimes:
        # Component 0: Normal trading (small sigma, high nu ~ Gaussian)
        # Component 1: Crisis/Rally (medium sigma, medium nu)
        # Component 2: Extreme moves (large sigma, low nu ~ fat tails)
        self._init_regime_weights()

    def _init_regime_weights(self):
        """Initialize weights to encourage regime separation."""
        with torch.no_grad():
            # Bias mu components to spread out
            # Component 0: centered (normal)
            # Component 1: slightly positive (rally)
            # Component 2: slightly negative (selloff)
            mu_bias = torch.zeros(self.num_horizons * self.num_components)
            for h in range(self.num_horizons):
                mu_bias[h * self.num_components + 0] = 0.0  # Normal
                mu_bias[h * self.num_components + 1] = 0.02  # Rally bias
                mu_bias[h * self.num_components + 2] = -0.02  # Selloff bias
            self.fc_mu.bias.copy_(mu_bias)

            # Bias sigma components for different volatility regimes
            log_sigma_bias = torch.zeros(self.num_horizons * self.num_components)
            for h in range(self.num_horizons):
                log_sigma_bias[h * self.num_components + 0] = -3.0  # Low vol (normal)
                log_sigma_bias[h * self.num_components + 1] = -2.0  # Medium vol
                log_sigma_bias[h * self.num_components + 2] = -1.0  # High vol (extreme)
            self.fc_log_sigma.bias.copy_(log_sigma_bias)

            # Bias nu for tail thickness
            log_nu_bias = torch.zeros(self.num_horizons * self.num_components)
            for h in range(self.num_horizons):
                log_nu_bias[h * self.num_components + 0] = 3.0  # High nu (Gaussian-like)
                log_nu_bias[h * self.num_components + 1] = 1.5  # Medium nu
                log_nu_bias[h * self.num_components + 2] = 0.5  # Low nu (fat tails)
            self.fc_log_nu.bias.copy_(log_nu_bias)

    def forward(self, hidden: torch.Tensor) -> tuple:
        """
        Forward pass through MDN head.

        Args:
            hidden: LSTM hidden state, shape (batch, hidden_size)

        Returns:
            pi: Mixing weights, shape (batch, num_horizons, num_components)
            mu: Component means, shape (batch, num_horizons, num_components)
            sigma: Component stds, shape (batch, num_horizons, num_components)
            nu: Component DoFs, shape (batch, num_horizons, num_components)
        """
        batch_size = hidden.shape[0]
        K = self.num_components
        H = self.num_horizons

        # Mixing weights with temperature-scaled softmax
        # Lower temperature = more peaked distribution (stronger regime selection)
        pi_logits = self.fc_pi(hidden)  # (batch, H * K)
        pi_logits = pi_logits.view(batch_size, H, K)
        pi = torch.softmax(pi_logits / self.temperature, dim=-1)  # Configurable temperature

        # Component means
        mu = self.fc_mu(hidden).view(batch_size, H, K)

        # Component sigmas (positive, bounded)
        log_sigma = self.fc_log_sigma(hidden).view(batch_size, H, K)
        sigma = torch.clamp(torch.nn.functional.softplus(log_sigma) + self.min_sigma, max=self.max_sigma)

        # Component nu (degrees of freedom > 2.1)
        log_nu = self.fc_log_nu(hidden).view(batch_size, H, K)
        nu = torch.clamp(torch.nn.functional.softplus(log_nu) + 2.1, min=2.1, max=30.0)

        return pi, mu, sigma, nu

    def sample(self, hidden: torch.Tensor, n_samples: int = 1) -> torch.Tensor:
        """
        Sample from the mixture distribution.

        Args:
            hidden: LSTM hidden state
            n_samples: Number of samples to draw

        Returns:
            samples: Shape (batch, num_horizons, n_samples)
        """
        pi, mu, sigma, nu = self.forward(hidden)
        batch_size = hidden.shape[0]

        # Sample component indices from categorical(π)
        component_idx = torch.multinomial(
            pi.view(-1, self.num_components), num_samples=n_samples, replacement=True
        ).view(batch_size, self.num_horizons, n_samples)

        # Gather parameters for selected components
        # Expand for n_samples
        mu_expanded = mu.unsqueeze(-1).expand(-1, -1, -1, n_samples)
        sigma_expanded = sigma.unsqueeze(-1).expand(-1, -1, -1, n_samples)
        nu_expanded = nu.unsqueeze(-1).expand(-1, -1, -1, n_samples)

        component_idx_expanded = component_idx.unsqueeze(2)

        mu_selected = torch.gather(mu_expanded, 2, component_idx_expanded).squeeze(2)
        sigma_selected = torch.gather(sigma_expanded, 2, component_idx_expanded).squeeze(2)
        nu_selected = torch.gather(nu_expanded, 2, component_idx_expanded).squeeze(2)

        # Sample from Student-t
        student_t = torch.distributions.StudentT(df=nu_selected, loc=mu_selected, scale=sigma_selected)
        samples = student_t.rsample()

        return samples

    def mixture_nll_loss(
        self,
        pi: torch.Tensor,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        nu: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute negative log-likelihood of mixture.

        NLL = -log(Σ_k π_k * p(y | μ_k, σ_k, ν_k))

        Uses log-sum-exp trick for numerical stability.

        Args:
            pi: Mixing weights (batch, H, K)
            mu: Component means (batch, H, K)
            sigma: Component stds (batch, H, K)
            nu: Component DoFs (batch, H, K)
            targets: Target values (batch, H)

        Returns:
            Mean NLL loss
        """
        # Expand targets for K components
        targets_expanded = targets.unsqueeze(-1)  # (batch, H, 1)

        # Compute log-probability for each component
        student_t = torch.distributions.StudentT(df=nu, loc=mu, scale=sigma)
        log_prob = student_t.log_prob(targets_expanded)  # (batch, H, K)

        # Add log mixing weights
        log_pi = torch.log(pi + 1e-10)
        log_weighted_prob = log_prob + log_pi  # (batch, H, K)

        # Log-sum-exp over components
        log_mixture_prob = torch.logsumexp(log_weighted_prob, dim=-1)  # (batch, H)

        # Negative log-likelihood
        nll = -log_mixture_prob.mean()

        return nll

    def get_effective_params(
        self,
        pi: torch.Tensor,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        nu: torch.Tensor,
        use_mode_selection: bool = False,
    ) -> tuple:
        """
        Compute effective (μ, σ, ν) from mixture for compatibility with existing code.

        Uses mixture mean and variance formulas:
            E[X] = Σ_k π_k * μ_k
            Var[X] = Σ_k π_k * (σ_k² * ν_k/(ν_k-2) + μ_k²) - E[X]²

        Effective ν is computed as weighted harmonic mean (conservative).

        NEW: Variance cap for low-ν components (ν < 4)
            When ν is close to 2, the factor ν/(ν-2) explodes (e.g., 2.1/0.1 = 21).
            This causes artificial sigma inflation. We cap the variance multiplier
            for components with ν < variance_cap_nu_threshold.

        NEW: Mode selection option (use_mode_selection=True)
            Instead of mixture averaging, select the highest-weight component.
            Useful for assets like XAUT with distinct regimes where
            averaging blurs the prediction.

        Args:
            pi, mu, sigma, nu: Mixture parameters
            use_mode_selection: If True, return params of highest-weight component

        Returns:
            mu_eff, sigma_eff, nu_eff: Effective single-distribution params
        """
        # === MODE SELECTION: Use highest-weight component instead of mixture ===
        if use_mode_selection:
            # Find component with highest weight for each (batch, horizon)
            max_idx = pi.argmax(dim=-1)  # (batch, H)
            batch_size, H, K = pi.shape

            # Gather parameters from the selected component
            batch_indices = torch.arange(batch_size, device=pi.device).unsqueeze(1).expand(-1, H)
            horizon_indices = torch.arange(H, device=pi.device).unsqueeze(0).expand(batch_size, -1)

            mu_eff = mu[batch_indices, horizon_indices, max_idx]
            sigma_eff = sigma[batch_indices, horizon_indices, max_idx]
            nu_eff = nu[batch_indices, horizon_indices, max_idx]

            return mu_eff, sigma_eff, torch.clamp(nu_eff, min=2.1, max=30.0)

        # === MIXTURE AVERAGING with variance cap ===
        # Mixture mean
        mu_eff = (pi * mu).sum(dim=-1)  # (batch, H)

        # Mixture variance (using Student-t variance = scale² * ν/(ν-2))
        # Clip nu to avoid division by zero
        nu_safe = torch.clamp(nu, min=2.1)

        # === VARIANCE CAP for low-ν components ===
        # When ν < threshold, cap the variance multiplier to prevent explosion
        # Normal case: var_mult = ν/(ν-2), e.g., ν=4 → 4/2=2, ν=10 → 10/8=1.25
        # Problem case: ν=2.1 → 2.1/0.1=21 (huge!)
        # Solution: Cap var_mult at variance_cap_multiplier for low-ν components
        var_mult = nu_safe / (nu_safe - 2)
        low_nu_mask = nu_safe < self.variance_cap_nu_threshold
        var_mult = torch.where(low_nu_mask, torch.clamp(var_mult, max=self.variance_cap_multiplier), var_mult)

        component_var = sigma**2 * var_mult

        # Total variance = E[Var] + Var[E]
        expected_var = (pi * component_var).sum(dim=-1)
        expected_mu_sq = (pi * mu**2).sum(dim=-1)
        variance_of_mean = expected_mu_sq - mu_eff**2
        total_var = expected_var + variance_of_mean

        sigma_eff = torch.sqrt(total_var + 1e-8)

        # Effective nu: weighted harmonic mean (more conservative)
        # Harmonic mean gives lower value, preserving fat tails
        nu_harmonic = 1.0 / (pi / nu_safe).sum(dim=-1)
        nu_eff = torch.clamp(nu_harmonic, min=2.1, max=30.0)

        return mu_eff, sigma_eff, nu_eff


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

        # === NEW: Timestamp tracking to prevent look-ahead bias ===
        # Stores the timestamp (as float) of when each cache entry was updated
        # Only use cached states that are strictly OLDER than current timestamp
        self.register_buffer("cache_timestamps", torch.zeros(num_assets, dtype=torch.float64))

        # === NEW: Global cache epoch for synchronization ===
        # Ensures all assets are updated to the same time tick before any cross-attention
        # This prevents asymmetric information flow (e.g., BTC seeing stale ETH data)
        self.register_buffer("cache_epoch", torch.tensor(0, dtype=torch.int64))
        self.register_buffer("asset_epochs", torch.zeros(num_assets, dtype=torch.int64))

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

    def update_cache(self, asset: str, hidden_state: torch.Tensor, timestamp: Optional[float] = None):
        """
        Update the hidden state cache for an asset.

        CRITICAL: Always use t-1 data (last completed observation) to prevent look-ahead bias.

        Args:
            asset: Asset symbol (e.g., 'BTC')
            hidden_state: LSTM hidden state, shape (hidden_size,) or (1, hidden_size)
            timestamp: Unix timestamp of the data used to compute hidden_state.
                      MUST be the timestamp of the LAST COMPLETED observation (t-1).
        """
        if asset not in self.asset_to_idx:
            return

        idx = self.asset_to_idx[asset]
        if hidden_state.dim() == 2:
            hidden_state = hidden_state.squeeze(0)

        self.hidden_cache[idx] = hidden_state.detach()
        self.cache_valid[idx] = True

        # Store timestamp (use 0 if not provided for backward compatibility)
        if timestamp is not None:
            self.cache_timestamps[idx] = timestamp

        # === NEW: Update asset epoch for synchronization ===
        self.asset_epochs[idx] = self.cache_epoch.item()

    def increment_epoch(self):
        """
        Increment global cache epoch. Call this ONCE per prediction tick,
        BEFORE processing any assets. This ensures all assets see consistent t-1 data.
        """
        self.cache_epoch += 1

    def is_cache_synchronized(self) -> bool:
        """
        Check if all valid cache entries are from the current epoch.
        Returns True if safe to use cross-asset attention.
        """
        valid_mask = self.cache_valid
        if not valid_mask.any():
            return True  # No cache = trivially synchronized

        valid_epochs = self.asset_epochs[valid_mask]
        current_epoch = self.cache_epoch.item()

        # All valid entries should be from epoch-1 (previous tick)
        return (valid_epochs >= current_epoch - 1).all().item()

    def forward(
        self,
        query_hidden: torch.Tensor,
        current_asset: str,
        current_timestamp: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Apply cross-asset attention with look-ahead protection.

        CRITICAL: Only uses cached states that are STRICTLY OLDER than current_timestamp
        to prevent data leakage from future observations.

        Args:
            query_hidden: Current asset's hidden state, shape (batch, hidden_size)
            current_asset: Current asset symbol
            current_timestamp: Unix timestamp of current observation.
                              Only cache entries older than this will be used.

        Returns:
            Attended hidden state, shape (batch, hidden_size)
        """
        batch_size = query_hidden.shape[0]
        current_idx = self.asset_to_idx.get(current_asset, 0)

        # Get valid cached states (exclude current asset)
        valid_mask = self.cache_valid.clone()
        valid_mask[current_idx] = False

        # === NEW: Filter out cache entries that could cause look-ahead bias ===
        if current_timestamp is not None:
            # Only use entries with timestamps STRICTLY LESS than current
            # This ensures we only use t-1 data, never t or t+1
            time_valid = self.cache_timestamps < current_timestamp
            valid_mask = valid_mask & time_valid

        # === NEW: Also filter by epoch for synchronization ===
        # Only use cache entries from previous epoch (ensures t-1 consistency)
        current_epoch = self.cache_epoch.item()
        epoch_valid = self.asset_epochs >= (current_epoch - 1)
        valid_mask = valid_mask & epoch_valid

        # === NEW: Time-based staleness tolerance with weight decay ===
        # Instead of binary exclusion, compute staleness weights:
        # - Fresh data (< 5 min): 100% weight
        # - Stale data (5-20 min): Linear decay from 100% to 50%
        # - Very stale (> 20 min): Excluded entirely
        FRESH_THRESHOLD = 5 * 60  # 5 minutes in seconds
        STALE_THRESHOLD = 20 * 60  # 20 minutes in seconds

        staleness_weights = torch.ones(self.num_assets, device=self.hidden_cache.device)
        if current_timestamp is not None:
            time_deltas = current_timestamp - self.cache_timestamps  # Positive = older

            # Compute staleness weight: 1.0 for fresh, linear decay to 0.5, then 0
            for i in range(self.num_assets):
                if not valid_mask[i]:
                    staleness_weights[i] = 0.0
                    continue

                delta = time_deltas[i].item()
                if delta < FRESH_THRESHOLD:
                    staleness_weights[i] = 1.0  # Fresh - full weight
                elif delta < STALE_THRESHOLD:
                    # Linear decay from 1.0 to 0.5 over (5min, 20min) window
                    decay_progress = (delta - FRESH_THRESHOLD) / (STALE_THRESHOLD - FRESH_THRESHOLD)
                    staleness_weights[i] = 1.0 - 0.5 * decay_progress
                else:
                    valid_mask[i] = False  # Too stale - exclude
                    staleness_weights[i] = 0.0

        num_valid = valid_mask.sum().item()

        if num_valid == 0:
            # No other assets cached, return input unchanged
            return query_hidden

        # Gather valid hidden states as key/value
        valid_indices = torch.nonzero(valid_mask).squeeze(-1)
        kv_states = self.hidden_cache[valid_indices]  # (num_valid, hidden_size)

        # === Apply staleness weights to key/value states ===
        valid_staleness = staleness_weights[valid_indices]  # (num_valid,)
        kv_states = kv_states * valid_staleness.unsqueeze(-1)  # Weight by freshness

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
    GARCH-CEEMDAN Enhanced Multi-Horizon LSTM model with optional MDN head.

    Architecture:
    1. Input: Either raw returns OR pre-computed IMFs
    2. If use_ceemdan: IMFs are expected as input (6 features)
    3. GARCH layer computes conditional volatility from RAW returns
    4. LSTM receives [imf1, ..., imf6, normalized_volatility] as 7D input
    5. Output heads predict distribution parameters:
       - Standard mode: (μ, σ, ν) for each forecast horizon
       - MDN mode: K mixture components, each with (π, μ, σ, ν)

    The CEEMDAN decomposition provides:
    - IMF1-2: High-frequency noise/microstructure
    - IMF3-4: Medium-frequency cycles (intraday patterns)
    - IMF5-6: Low-frequency trend

    The GARCH component captures volatility clustering independently.

    For H horizons, outputs:
        - Standard: mu, sigma, nu each (batch, H)
        - MDN: pi, mu, sigma, nu each (batch, H, K) where K=num_components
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
        derivative_weight: float = 1.0,
        use_mdn: bool = False,  # NEW: Enable Mixture Density Network
        num_mdn_components: int = 3,  # NEW: Number of mixture components
    ):
        super().__init__()

        self.num_layers = num_layers
        self.num_horizons = num_horizons
        self.use_cross_attention = use_cross_attention
        self.use_ceemdan = use_ceemdan
        self.num_imfs = num_imfs
        self.derivative_weight = derivative_weight  # For SPYX/index assets: 1.5, crypto: 1.0

        # Normalization parameters (for denormalizing input before GARCH)
        self.register_buffer("norm_mean", torch.tensor(norm_mean, dtype=torch.float32))
        self.register_buffer("norm_std", torch.tensor(norm_std, dtype=torch.float32))

        # GARCH layer for volatility extraction (operates on RAW returns)
        self.garch = GARCHLayer()

        # === IMPROVED: Per-IMF Kalman Filter ===
        # Now processes EACH IMF independently with frequency-adaptive noise
        # High-freq IMFs get heavier smoothing, low-freq get lighter
        self.kalman_filter = KalmanFilterLayer(
            state_dim=3,
            obs_dim=1,
            process_noise=0.01,
            obs_noise=0.1,
            num_imfs=num_imfs,  # NEW: per-IMF processing
        )

        # === IMPROVED: Hierarchical IMF-Aware Attention ===
        # Two-stage: first low-freq (trend), then high-freq conditioned on trend
        if use_ceemdan:
            self.imf_attention = HierarchicalIMFAttention(
                num_imfs=num_imfs,
                hidden_dim=32,
                num_heads=2,
            )
        else:
            self.imf_attention = None

        # Input size depends on whether CEEMDAN is used
        # With CEEMDAN: 6 smoothed IMFs + 1 volatility + 2 Kalman velocities + 2 accelerations + 2 raw velocities = 13
        # The velocity and acceleration features compensate for Kalman filter lag
        # Raw velocities provide lag-free (but noisy) rate-of-change signal
        # Without CEEMDAN: 1 return + 1 volatility = 2
        input_size = num_imfs + 1 + 2 + 2 + 2 if use_ceemdan else 2  # 6+1+2+2+2=13
        self.input_size = input_size

        # === IMPROVED: RMSNorm instead of LayerNorm for IMF features ===
        # RMSNorm preserves relative energy differences between IMF components
        # while still stabilizing gradients. LayerNorm would destroy the
        # energy hierarchy (IMF1 has ~40x more energy than IMF6) that CEEMDAN provides.
        if use_ceemdan:
            self.imf_rms_norm = RMSNorm(input_size, eps=1e-6)
        else:
            self.imf_rms_norm = None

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

        # === NEW: Derivative Attention for lag compensation ===
        # Kalman filtering smooths signals but introduces lag.
        # This attention head focuses specifically on velocity/acceleration signals
        # to compensate for the lag by emphasizing recent rate-of-change.
        # Raw velocities (unfiltered) provide lag-free but noisy signals.
        if use_ceemdan:
            self.derivative_attention = nn.MultiheadAttention(
                embed_dim=6,  # 2 Kalman velocities + 2 accelerations + 2 raw velocities
                num_heads=2,
                dropout=dropout,
                batch_first=True,
            )
            # Project derivative attention output to hidden size
            self.derivative_proj = nn.Linear(6, hidden_size)
        else:
            self.derivative_attention = None
            self.derivative_proj = None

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

    def forward(self, x: torch.Tensor, return_nu: bool = False, raw_returns: Optional[torch.Tensor] = None):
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

            # === NEW: Apply IMF-Aware Attention ===
            # Dynamically weight IMF components based on market conditions
            if self.imf_attention is not None:
                imfs = self.imf_attention(imfs)  # (batch, seq_len, 6)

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

            # === NEW: Compute RAW velocity BEFORE Kalman smoothing ===
            # Raw velocity has NO lag (direct finite difference) but is noisy
            # This complements Kalman velocity which is smooth but lagged
            raw_diff = imfs[:, 1:, :] - imfs[:, :-1, :]  # (batch, seq_len-1, num_imfs)
            # Pad first timestep with zeros to maintain sequence length
            raw_diff = torch.cat([torch.zeros_like(raw_diff[:, :1, :]), raw_diff], dim=1)
            # Aggregate raw velocities: high-freq and low-freq
            # Handle case where num_imfs < 6 (e.g., XAUT uses 3 IMFs)
            actual_num_imfs = imfs.shape[-1]
            hf_split = min(3, actual_num_imfs)  # First 3 IMFs (or fewer if not available)
            raw_hf_vel = raw_diff[:, :, :hf_split].mean(dim=-1)  # High-freq raw momentum
            if actual_num_imfs > 3:
                raw_lf_vel = raw_diff[:, :, 3:].mean(dim=-1)  # IMF4-6 raw trend velocity
            else:
                # When only 3 IMFs, use the last IMF as low-freq proxy
                raw_lf_vel = raw_diff[:, :, -1]  # Last IMF as trend velocity

            # === Per-IMF Kalman Filter ===
            # Apply Kalman filtering to EACH IMF independently
            # High-freq IMFs (noisy) get more smoothing, low-freq (trend) get less
            smoothed_imfs, imf_velocities, imf_accels = self.kalman_filter.forward_all_imfs(imfs)

            # Use smoothed IMFs as main features (noise reduced)
            # Aggregate velocities: mean of high-freq (momentum) and low-freq (trend direction)
            # Handle case where num_imfs < 6 (e.g., XAUT uses 3 IMFs)
            high_freq_vel = imf_velocities[:, :, :hf_split].mean(dim=-1)  # High-freq momentum (smoothed)
            if actual_num_imfs > 3:
                low_freq_vel = imf_velocities[:, :, 3:].mean(dim=-1)  # IMF4-6 trend direction (smoothed)
            else:
                low_freq_vel = imf_velocities[:, :, -1]  # Last IMF as trend velocity

            # === NEW: Aggregate accelerations for lag compensation ===
            # Acceleration captures "change in momentum" - critical for detecting reversals
            # that the smoothed position signal would miss due to Kalman lag
            high_freq_accel = imf_accels[:, :, :hf_split].mean(dim=-1)  # High-freq acceleration
            if actual_num_imfs > 3:
                low_freq_accel = imf_accels[:, :, 3:].mean(dim=-1)  # IMF4-6 acceleration
            else:
                low_freq_accel = imf_accels[:, :, -1]  # Last IMF as trend acceleration

            # === ROBUST NORMALIZATION: Handle edge cases to prevent NaN ===
            # Use a larger epsilon and clamp extreme values to prevent numerical instability
            EPS = 1e-6
            MAX_NORMALIZED_VALUE = 10.0  # Clamp normalized values to prevent explosion

            # Normalize Kalman features with robust statistics
            hf_vel_std = high_freq_vel.std() + EPS
            lf_vel_std = low_freq_vel.std() + EPS
            hf_accel_std = high_freq_accel.std() + EPS
            lf_accel_std = low_freq_accel.std() + EPS

            normalized_hf_velocity = torch.clamp(
                high_freq_vel / hf_vel_std, -MAX_NORMALIZED_VALUE, MAX_NORMALIZED_VALUE
            )
            normalized_lf_velocity = torch.clamp(low_freq_vel / lf_vel_std, -MAX_NORMALIZED_VALUE, MAX_NORMALIZED_VALUE)
            normalized_hf_accel = torch.clamp(
                high_freq_accel / hf_accel_std, -MAX_NORMALIZED_VALUE, MAX_NORMALIZED_VALUE
            )
            normalized_lf_accel = torch.clamp(
                low_freq_accel / lf_accel_std, -MAX_NORMALIZED_VALUE, MAX_NORMALIZED_VALUE
            )

            # === Normalize raw velocities with same robustness ===
            raw_hf_std = raw_hf_vel.std() + EPS
            raw_lf_std = raw_lf_vel.std() + EPS
            normalized_raw_hf_vel = torch.clamp(raw_hf_vel / raw_hf_std, -MAX_NORMALIZED_VALUE, MAX_NORMALIZED_VALUE)
            normalized_raw_lf_vel = torch.clamp(raw_lf_vel / raw_lf_std, -MAX_NORMALIZED_VALUE, MAX_NORMALIZED_VALUE)

            # === NaN SAFETY: Replace any NaN values with zeros ===
            # This can happen if input IMFs contain NaN from CEEMDAN decomposition
            normalized_hf_velocity = torch.nan_to_num(normalized_hf_velocity, nan=0.0)
            normalized_lf_velocity = torch.nan_to_num(normalized_lf_velocity, nan=0.0)
            normalized_hf_accel = torch.nan_to_num(normalized_hf_accel, nan=0.0)
            normalized_lf_accel = torch.nan_to_num(normalized_lf_accel, nan=0.0)
            normalized_raw_hf_vel = torch.nan_to_num(normalized_raw_hf_vel, nan=0.0)
            normalized_raw_lf_vel = torch.nan_to_num(normalized_raw_lf_vel, nan=0.0)

            # Stack features: [smoothed_imfs, volatility, hf_vel, lf_vel, hf_accel, lf_accel, raw_hf, raw_lf]
            features = torch.cat(
                [
                    smoothed_imfs,  # Use Kalman-smoothed IMFs (6)
                    normalized_volatility.unsqueeze(-1),  # (1)
                    normalized_hf_velocity.unsqueeze(-1),  # (1) Kalman-smoothed
                    normalized_lf_velocity.unsqueeze(-1),  # (1) Kalman-smoothed
                    normalized_hf_accel.unsqueeze(-1),  # (1)
                    normalized_lf_accel.unsqueeze(-1),  # (1)
                    normalized_raw_hf_vel.unsqueeze(-1),  # (1) NEW: lag-free raw velocity
                    normalized_raw_lf_vel.unsqueeze(-1),  # (1) NEW: lag-free raw velocity
                ],
                dim=-1,
            )  # (batch, seq_len, 13)

            # === Store derivative features for lag compensation attention ===
            # Now includes both Kalman (smooth, lagged) and raw (noisy, lag-free) velocities
            derivative_features = torch.stack(
                [
                    normalized_hf_velocity,  # Kalman smoothed
                    normalized_lf_velocity,  # Kalman smoothed
                    normalized_hf_accel,
                    normalized_lf_accel,
                    normalized_raw_hf_vel,  # NEW: lag-free
                    normalized_raw_lf_vel,  # NEW: lag-free
                ],
                dim=-1,
            )  # (batch, seq_len, 6)

            # === IMPROVED: Apply RMSNorm for gradient stability ===
            # RMSNorm preserves relative energy scale unlike LayerNorm
            if self.imf_rms_norm is not None:
                features = self.imf_rms_norm(features)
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
            derivative_features = None  # No derivative features in legacy mode

        # LSTM forward pass
        lstm_out, (h_n, c_n) = self.lstm(features)  # lstm_out: (batch, seq_len, hidden)

        # === NEW: Temporal Attention over all LSTM outputs ===
        # Self-attention to learn which timesteps are most important
        attn_out, _ = self.temporal_attention(lstm_out, lstm_out, lstm_out)

        # Aggregate: mean over time (could also use last or weighted sum)
        temporal_repr = attn_out.mean(dim=1)  # (batch, hidden)

        # === NEW: Derivative Attention for Kalman lag compensation ===
        # The smoothed IMFs have phase lag; velocity/acceleration signals are more responsive.
        # This attention head emphasizes recent rate-of-change to compensate.
        derivative_repr = torch.zeros_like(temporal_repr)  # Default: no contribution
        if self.derivative_attention is not None and derivative_features is not None:
            # Self-attention over derivative features (vel + accel)
            deriv_attn_out, _ = self.derivative_attention(derivative_features, derivative_features, derivative_features)
            # Use last timestep (most recent) - derivatives are forward-looking
            deriv_summary = deriv_attn_out[:, -1, :]  # (batch, 4)
            derivative_repr = self.derivative_proj(deriv_summary)  # (batch, hidden)
            # === NEW: Asset-specific derivative weight ===
            # SPYX/index assets use derivative_weight=1.5 for faster macro response
            # Crypto assets use derivative_weight=1.0 (standard)
            derivative_repr = derivative_repr * self.derivative_weight

        # === NEW: Residual connection from input ===
        # Provides direct gradient path and preserves input signal
        input_summary = features.mean(dim=1)  # (batch, input_size)
        residual = self.residual_proj(input_summary)  # (batch, hidden)

        # Combine: LSTM temporal repr + residual skip connection + derivative compensation
        combined = temporal_repr + residual + derivative_repr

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
            log_nu = self.fc_log_nu(last_hidden)
            base_nu = torch.nn.functional.softplus(log_nu) + 2.1  # (batch, num_horizons)

            # === NEW: Time-dependent nu decay ===
            # Uncertainty increases with forecast horizon, so nu should DECREASE
            # (fatter tails) for longer-term predictions.
            # This is crucial for proper risk estimation at different horizons.
            #
            # Decay factor: nu_h = nu_0 * decay^h where h is horizon index
            # Start with base nu, gradually decrease toward 2.1 (fattest tails)
            horizon_indices = torch.arange(self.num_horizons, device=last_hidden.device, dtype=torch.float32)
            # Decay: 0.99^h means ~60% of original nu at h=48
            decay_factor = 0.99**horizon_indices  # (num_horizons,)

            # Apply decay: nu decreases with horizon but stays above 2.1
            # nu_h = 2.1 + (base_nu - 2.1) * decay
            nu_adjusted = 2.1 + (base_nu - 2.1) * decay_factor.unsqueeze(0)
            nu = torch.clamp(nu_adjusted, min=2.1, max=30.0)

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

        # === ASSET-SPECIFIC TEMPERATURE SCALING ===
        # Lower temperature = more peaked softmax = stronger regime selection
        # Crypto assets (volatile): 0.5 for sharper regime switching
        # Stable assets like XAUT (gold): 0.8 for smoother blending
        self.asset_temperatures = {
            "BTC": 0.5,
            "SOL": 0.5,
            "ETH": 0.5,
            "XAUT": 0.8,  # Gold is more stable, needs smoother regime blending
            "SPYX": 0.6,  # Index ETF
            "NVDAX": 0.5,  # High volatility tech stock
            "TSLAX": 0.5,  # High volatility tech stock
            "AAPLX": 0.6,  # More stable tech stock
            "GOOGLX": 0.6,  # More stable tech stock
        }

        # === MODE SELECTION ASSETS ===
        # Assets that benefit from mode selection (highest-weight component)
        # instead of mixture averaging. Useful for assets with distinct regimes.
        self.mode_selection_assets = {"XAUT", "AAPLX"}  # Gold and stable stocks have distinct regimes

        # === CALM ASSETS: No asymmetric crash component ===
        # These assets don't need the crash skew component (double-counting risk)
        # Student-t fat tails are sufficient for them
        self.calm_assets = {"XAUT", "SPYX", "AAPLX", "GOOGLX"}

        # === MINIMUM NU ASSETS: Force higher nu for stable assets ===
        # Prevents over-pessimistic tails for calm assets like gold and indices
        self.minimum_nu_assets = {
            "XAUT": 10.0,  # Gold: stable, no extreme tails needed
            "SPYX": 10.0,  # S&P 500 index: volatility-targeted
            "AAPLX": 10.0,  # Apple: stable blue-chip stock
        }

        # === CRYPTO ASSETS: Full asymmetric crash component allowed ===
        self.crypto_assets = {"BTC", "SOL", "ETH"}

        # === TIMEOUT FALLBACK CONFIGURATION ===
        # Track cumulative prediction time PER ROUND (not across all rounds)
        # A round = (asset, horizon) combination with multiple steps
        # If approaching 35s limit within a round, switch to fast Gaussian fallback
        self._cumulative_predict_time = 0.0
        self._timeout_threshold = 35.0  # seconds - leave 5s margin for network latency
        self._fallback_mode = False  # Set to True when timeout risk detected
        self._last_round_key: Optional[Tuple[str, int]] = None  # (asset, horizon) for round tracking

        # Load models at initialization (critical for 40s limit)
        print(f"[LSTMStepTracker] Using device: {DEVICE}")
        print(f"[LSTMStepTracker] Model directory: {self.model_dir}")
        self._load_models()
        print(f"[LSTMStepTracker] Successfully loaded {sum(self.is_trained.values())}/{len(self.supported_assets)} models")

    def _load_models(self) -> None:
        """
        Load pre-trained models from disk.

        This is called during __init__ to ensure models are ready
        for fast inference. Supports both GARCH-LSTM and legacy LSTM models.
        Prioritizes GARCH-LSTM if available.
        """
        for asset in self.supported_assets:
            # Try GARCH-CEEMDAN-LSTM first, then GARCH-LSTM, then legacy LSTM
            garch_ceemdan_path = self.model_dir / f"garch_ceemdan_lstm_{asset}.pt"
            garch_path = self.model_dir / f"garch_lstm_{asset}.pt"
            lstm_path = self.model_dir / f"lstm_{asset}.pt"

            if garch_ceemdan_path.exists():
                model_path = garch_ceemdan_path
            elif garch_path.exists():
                model_path = garch_path
            elif lstm_path.exists():
                model_path = lstm_path
            else:
                model_path = None
                print(f"  [DEBUG] No model file found for {asset}")
                print(f"    Checked: {garch_ceemdan_path}")

            if model_path is not None and model_path.exists():
                print(f"  [DEBUG] Loading model from: {model_path}")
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
        # === INFERENCE TIMING ===
        # Track prediction time to ensure we stay under 40s limit
        # (Network latency on Bittensor can reduce effective time)
        _predict_start = time.perf_counter()

        # === ROUND DETECTION: Reset timer for new (asset, horizon) combination ===
        # Each round = different asset or horizon = fresh timer
        current_round_key = (asset, horizon)
        if self._last_round_key != current_round_key:
            # New round started - reset timer and fallback mode
            self._cumulative_predict_time = 0.0
            self._fallback_mode = False
            self._last_round_key = current_round_key

        # === TIMEOUT FALLBACK CHECK ===
        # If cumulative time exceeds threshold, use fast Gaussian fallback
        if self._cumulative_predict_time > self._timeout_threshold:
            if not self._fallback_mode:
                print(
                    f"⚠ TIMEOUT RISK: Cumulative time {self._cumulative_predict_time:.1f}s > {self._timeout_threshold}s"
                )
                print("   Switching to fast Gaussian fallback for remaining assets")
                self._fallback_mode = True
            return self._fast_gaussian_fallback(asset, horizon, step)

        try:
            return self._predict_full(asset, horizon, step, _predict_start)
        except Exception as e:
            # On any error, fall back to simple Gaussian
            print(f"!!! FALLBACK {asset} !!!")
            print(f"    Error: {e}")
            return self._fast_gaussian_fallback(asset, horizon, step)
        finally:
            # Update cumulative time
            _elapsed = time.perf_counter() - _predict_start
            self._cumulative_predict_time += _elapsed

    def _fast_gaussian_fallback(self, asset: str, horizon: int, step: int) -> List[Dict[str, Any]]:
        """
        Fast Gaussian fallback when timeout risk is detected.

        Uses simple historical statistics without LSTM/GARCH/CEEMDAN.
        Much faster but less accurate - only used under time pressure.
        """
        price_points = self.prices.get_prices(asset, days=3, resolution=self.resolution)

        if not price_points:
            return []

        past_times, past_prices = zip(*price_points)
        past_prices = np.array(past_prices)
        last_price = float(past_prices[-1])

        if last_price <= 0:
            return []

        valid_mask = past_prices[:-1] > 0
        log_returns = np.log(past_prices[1:][valid_mask] / past_prices[:-1][valid_mask])
        log_returns = log_returns[np.isfinite(log_returns)]

        if len(log_returns) == 0:
            return []

        mu_L = float(np.mean(log_returns))
        sigma_L = float(np.std(log_returns))
        if sigma_L <= 0:
            sigma_L = 1e-6

        num_segments = horizon // step
        distributions = []

        for k in range(1, num_segments + 1):
            scale_factor = step / self.resolution
            mu_L_scaled = scale_factor * mu_L
            sigma_L_scaled = np.sqrt(scale_factor) * sigma_L

            # Simple Student-t with moderate nu (safer than pure Gaussian)
            loc = float(last_price * mu_L_scaled)
            scale = float(last_price * max(sigma_L_scaled, 1e-8))
            df = 10.0  # Moderate fat tails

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

        return distributions

    def _predict_full(self, asset: str, horizon: int, step: int, _predict_start: float) -> List[Dict[str, Any]]:
        """
        Full prediction with LSTM/GARCH/CEEMDAN.

        This is the main prediction logic, extracted for timeout handling.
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
            # === NEW: Generate fallback nu values for consistent Student-t output ===
            nu_list = []
            for k in range(1, num_segments + 1):
                scale_factor = step / self.resolution
                mu_L_list.append(scale_factor * mu_L)
                sigma_L_list.append(np.sqrt(scale_factor) * sigma_L)
                # Fallback nu: start at 30 (near-Gaussian) and decay with horizon
                # This provides fat-tailed uncertainty for longer horizons
                fallback_nu = max(2.1, 30.0 * (0.99**k))
                nu_list.append(fallback_nu)

        # Construct one predictive distribution per future time step.
        # Each distribution models the incremental return over a `step`-second interval.
        #
        # === STRATEGY CHANGE: Always use Student-t for consistency ===
        # Instead of mixing lognormal and Student-t, we ALWAYS output Student-t.
        # For "calm" assets like XAUT, we use higher nu (~30) which approximates Gaussian.
        # For volatile assets like BTC, we use lower nu for proper fat-tail handling.
        # This ensures consistent CRPS scoring across all market conditions.

        # === GARCH VOLATILITY FOR ASYMMETRIC MIXTURE GATING ===
        # Only activate crash component when GARCH-estimated volatility is elevated.
        # This prevents "over-pessimism" during calm markets where Student-t alone suffices.
        #
        # Compute rolling volatility as proxy for GARCH regime detection
        recent_returns = log_returns[-min(48, len(log_returns)) :]  # Last 4 hours
        realized_vol = float(np.std(recent_returns)) if len(recent_returns) > 5 else 0.01
        historical_vol = float(np.std(log_returns)) if len(log_returns) > 20 else 0.01

        # Volatility ratio: >1.5 means current vol is elevated vs historical
        vol_ratio = realized_vol / max(historical_vol, 1e-8)
        garch_vol_elevated = vol_ratio > 1.5  # Volatility spike detected

        distributions = []
        for k in range(1, num_segments + 1):
            idx = k - 1

            # Get log-space parameters for this horizon
            if idx < len(mu_L_list):
                mu_L_scaled = mu_L_list[idx]
                sigma_L_scaled = sigma_L_list[idx]
                nu_val = nu_list[idx] if nu_list is not None else 30.0  # Default to near-Gaussian
            else:
                # If we have fewer predictions than needed, use the last one
                mu_L_scaled = mu_L_list[-1]
                sigma_L_scaled = sigma_L_list[-1]
                nu_val = nu_list[-1] if nu_list is not None else 30.0

            # === IMPROVED: HYBRID STUDENT-T TRANSFORMATION WITH NU-ADJUSTED SCALING ===
            # Student-t distribution for fat-tailed price movements
            #
            # Problem 1: Linear approximation e^L ≈ 1 + L only valid for small |L|
            # Problem 2: Student-t variance = scale² × ν/(ν-2), NOT just scale²
            #
            # When ν → 2.1, the factor ν/(ν-2) = 2.1/0.1 = 21 (huge!)
            # If we naively set scale = σ_gaussian, the Student-t will have 21x the variance.
            # Conversely, moment-matching would shrink scale to σ/√21, missing tail events.
            #
            # Solution: NU-ADJUSTED MOMENT MATCHING with dampening
            # We want: Var[Student-t] ≈ Var[target distribution]
            # So: scale² × ν/(ν-2) = σ²_target
            # Therefore: scale = σ_target × √((ν-2)/ν)
            #
            # But this causes scale → 0 as ν → 2, which is wrong for capturing extremes.
            # BIAS CORRECTION: We use a dampened adjustment that preserves tail mass.

            # Ensure nu is valid (above 2 for defined variance)
            df = float(max(2.1, nu_val))
            sigma_L_safe = max(sigma_L_scaled, 1e-8)

            # === MINIMUM NU BARRIER for calm assets ===
            # XAUT and SPYX don't need extreme fat tails (nu~2-4)
            # Force higher nu to prevent over-pessimistic variance inflation
            if asset in self.minimum_nu_assets:
                min_nu = self.minimum_nu_assets[asset]
                df = max(df, min_nu)

            # === MODE SELECTION: Use highest-weight component for XAUT ===
            # This avoids blurred predictions from mixture averaging
            use_mode_selection = asset in self.mode_selection_assets

            # === NU-ADJUSTED SCALE CORRECTION ===
            # Pure moment matching: scale_factor = sqrt((nu-2)/nu)
            # But this shrinks scale too much for low nu, missing extreme events.
            #
            # CRITICAL: For nu < 4, kurtosis is undefined (infinite).
            # Moment matching breaks down completely - we must preserve scale.
            #
            # Dampened correction: blend between full adjustment and no adjustment
            # damping = 0 → pure moment matching (correct variance, may miss tails)
            # damping = 1 → no adjustment (fat tails preserved, variance inflated)
            #
            # nu=30 → damping≈0.07 (mostly moment-matched)
            # nu=4  → damping≈0.50 (transition point - kurtosis boundary)
            # nu=3  → damping≈0.67 (preserve tails, kurtosis undefined)
            # nu=2.1→ damping≈0.95 (almost no adjustment, variance barely defined)
            if df >= 4.0:
                # Kurtosis defined: safe to do moment matching with damping
                pure_factor = np.sqrt((df - 2.0) / df)
                damping = 2.0 / df
                nu_scale_factor = pure_factor * (1 - damping) + 1.0 * damping
            elif df > 2.0:
                # Kurtosis undefined (2 < nu < 4): minimal moment matching
                # Use heavy damping to preserve tail behavior
                # Linear interpolation: at nu=4, damping=0.5; at nu=2, damping=1.0
                damping = 1.0 - 0.5 * (df - 2.0) / 2.0  # 0.5 to 1.0
                pure_factor = np.sqrt((df - 2.0) / df)
                nu_scale_factor = pure_factor * (1 - damping) + 1.0 * damping
            else:
                nu_scale_factor = 1.0

            # === HYBRID APPROACH WITH STUDENT-T MOMENT CORRECTION ===
            # For small log returns (|μ| < 0.05, ~5%), use fast linear approximation
            # For large log returns (crashes/spikes), use corrected transformation
            #
            # CRITICAL: Standard log-normal E[e^L] assumes L ~ Normal.
            # But our L ~ Student-t(nu), which has HEAVIER TAILS.
            # For nu < 10, E[e^L] under Student-t grows faster than under Normal.
            if abs(mu_L_scaled) < 0.05 and sigma_L_safe < 0.1:
                # Linear approximation: e^L ≈ 1 + L (fast, accurate for small returns)
                loc = float(last_price * mu_L_scaled)
                # Apply nu-adjusted scaling
                scale = float(last_price * sigma_L_safe * nu_scale_factor)
            else:
                # Corrected transformation for Student-t distributed L
                exp_sigma_sq = np.exp(sigma_L_safe**2)
                exp_mu = np.exp(mu_L_scaled)

                # Base log-normal expectation (valid for L ~ Normal)
                base_expected_ratio = exp_mu * np.sqrt(exp_sigma_sq) - 1

                # === STUDENT-T CORRECTION FOR E[e^L] ===
                # For nu < 10, Student-t has excess kurtosis that inflates E[e^L]
                # Taylor expansion shows E[e^L] ≈ E_normal[e^L] * (1 + κ * σ⁴/24)
                # Simplified correction: (1 + c/nu) where c ≈ 3 captures the effect
                if df < 10:
                    student_t_correction = 1.0 + 3.0 / df  # 1.3 at nu=10, 2.0 at nu=3
                else:
                    student_t_correction = 1.0  # nu >= 10: approximately Gaussian

                expected_ratio = base_expected_ratio * student_t_correction
                loc = float(last_price * expected_ratio)

                # Variance correction for heavier tails
                variance_ratio = (exp_sigma_sq - 1) * np.exp(2 * mu_L_scaled + sigma_L_safe**2)
                base_scale = float(last_price * np.sqrt(max(variance_ratio, 1e-16)))

                # Student-t variance correction: tails contribute more
                if df < 10:
                    variance_correction = np.sqrt(1.0 + 2.0 / df)  # ~1.2 at nu=10
                else:
                    variance_correction = 1.0

                gaussian_scale = base_scale * variance_correction

                # Apply nu-adjusted scaling to preserve tail behavior
                scale = gaussian_scale * nu_scale_factor

            # === GARCH-GATED ASYMMETRIC MIXTURE FOR CRASH SKEWNESS ===
            # Financial crashes are asymmetric: downside tail is heavier than upside.
            # Pure Student-t is symmetric, missing this negative skewness.
            #
            # CRITICAL: Only activate when GARCH volatility is ELEVATED.
            # In calm markets, Student-t fat tails are sufficient - adding crash
            # component would cause "double counting" and over-pessimistic forecasts.
            #
            # CRITICAL FIX: Disable asymmetric for calm assets (XAUT, SPYX, AAPLX, GOOGLX)
            # These assets don't exhibit the same crash dynamics as crypto.
            # Using asymmetric mixture on them causes "double-counting" with MDN regimes.
            #
            # Gate conditions:
            # 1. Asset is crypto (BTC, SOL, ETH) - NOT calm assets
            # 2. GARCH volatility elevated (vol_ratio > 1.5)
            # 3. Predicted volatility high (sigma_L > 0.02)
            # 4. Fat tails expected (nu < 10)
            is_crypto_asset = asset in self.crypto_assets
            use_asymmetric = (
                is_crypto_asset  # NEW: Only for crypto assets
                and garch_vol_elevated  # GARCH gate: volatility spike detected
                and sigma_L_safe > 0.02  # High predicted vol
                and df < 10  # Fat tails expected (not near-Gaussian)
            )

            if use_asymmetric:
                # Crash component: shifted left, only during vol spikes
                crash_loc = loc - 0.5 * scale
                crash_scale = scale * 1.3  # Reduced from 1.5 to avoid over-pessimism

                # Dynamic crash weight based on volatility severity
                # vol_ratio ~1.5-2: mild spike, 20% crash weight
                # vol_ratio >3: severe spike, 35% crash weight
                crash_weight = min(0.35, 0.15 + 0.1 * (vol_ratio - 1.5))
                main_weight = 1.0 - crash_weight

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
                                "weight": main_weight,  # Dynamic: 65-85%
                            },
                            {
                                "density": {
                                    "type": "builtin",
                                    "name": "t",
                                    "params": {"df": max(2.5, df - 1), "loc": crash_loc, "scale": crash_scale},
                                },
                                "weight": crash_weight,  # Dynamic: 15-35% based on severity
                            },
                        ],
                    }
                )
            else:
                # Standard symmetric Student-t for calm periods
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

        # === INFERENCE TIMING CHECK ===
        _predict_elapsed = time.perf_counter() - _predict_start
        if _predict_elapsed > 3.0:  # Warn if single asset prediction > 3s
            print(f"⚠ TIMING WARNING: {asset} prediction took {_predict_elapsed:.2f}s (limit: ~4s per asset)")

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
# Fallback Gaussian Baseline (Simple Reference - NOT a TrackerBase subclass)
# ============================================================================


class GaussianBaseline:
    """
    A simple baseline model for reference/comparison purposes.
    
    NOTE: This class does NOT inherit from TrackerBase and will NOT be
    auto-discovered by the CrunchDAO Runner as a valid tracker.
    The only valid tracker in this file is LSTMStepTracker.

    Uses LOG RETURNS internally for scale-invariant predictions:
        L = ln(P_t / P_{t-k}) ~ N(μ_L, σ_L²)

    Outputs EXACT shifted lognormal distribution (no Gaussian approximation):
        Price diff r = P × (e^L - 1) ~ Lognorm(s=σ_L, loc=-P, scale=P×e^{μ_L})

    This is useful as a baseline comparison for more sophisticated models.
    """

    def __init__(self, prices_store=None):
        """
        Initialize the baseline model.
        
        Args:
            prices_store: Optional price data store (must be provided externally)
        """
        self.prices = prices_store
        self.resolution = 5 * 60  # 5 minutes

    def predict(self, asset: str, horizon: int, step: int, past_prices: np.ndarray) -> List[Dict[str, Any]]:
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
