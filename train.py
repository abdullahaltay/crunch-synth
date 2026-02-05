#!/usr/bin/env python3
"""
Local training script for GARCH-Enhanced LSTM Mixture Density Network models.

This script trains GARCH-LSTM models for each asset and saves them to resources/ folder.
Uses LOG RETURNS with normalization for scale-invariant training.

Features:
- GARCH volatility layer for heteroskedasticity modeling
- Optional CEEMDAN preprocessing for signal decomposition
- Multi-Horizon Output: Each model predicts (μ, σ) for horizons simultaneously

Includes validation with CRPS (Continuous Ranked Probability Score) metric.

Data is fetched from CrunchDAO's pricedb API.

Usage:
    python train.py                    # Train GARCH-LSTM models
    python train.py --use-ceemdan      # Train with CEEMDAN preprocessing
"""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

# CrunchDAO Synth imports for data fetching
from crunch_synth import pricedb
from scipy import special
from torch.utils.data import DataLoader, TensorDataset

# Import models from main
from main import (
    DEFAULT_NUM_HORIZONS,
    DEVICE,
    CEEMDANFeatureExtractor,
    GARCHLSTMModel,
    LSTMDistributionModel,
)

# ============================================================================
# CEEMDAN Preprocessing (GPU-Accelerated)
# ============================================================================


def get_ceemdan_decomposition(signal: np.ndarray, n_imfs: int = 6) -> np.ndarray:
    """
    Decompose signal into IMFs using GPU-accelerated CEEMDAN.

    Uses PyTorch-based approximate EMD which is much faster than CPU-based PyEMD
    and suitable for real-time inference.

    Args:
        signal: 1D time series (e.g., log returns)
        n_imfs: Maximum number of IMFs to extract

    Returns:
        imfs: (n_imfs, len(signal)) array - each row is an IMF
    """
    extractor = CEEMDANFeatureExtractor(
        max_imfs=n_imfs,
        n_ensembles=50,
        noise_std=0.2,
        device=str(DEVICE),
    )

    # decompose returns (N, n_imfs), we want (n_imfs, N)
    imfs = extractor.decompose(signal)

    if imfs.shape[0] == 0:
        return np.zeros((n_imfs, len(signal)), dtype=np.float32)

    return imfs.T  # Transpose to (n_imfs, N)


def crps_gaussian(mu: np.ndarray, sigma: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Compute Continuous Ranked Probability Score (CRPS) for Gaussian distribution.

    CRPS measures how well a probabilistic forecast matches the observed value.
    Lower CRPS = better calibration.

    For a Gaussian distribution N(μ, σ²):
    CRPS = σ * [z * (2*Φ(z) - 1) + 2*φ(z) - 1/√π]

    where z = (y - μ) / σ, Φ is CDF, φ is PDF of standard normal.

    Args:
        mu: Predicted means
        sigma: Predicted standard deviations
        y: Observed values

    Returns:
        CRPS values (same shape as inputs)
    """
    # Standardize
    z = (y - mu) / sigma

    # Standard normal PDF and CDF
    phi = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)  # PDF
    Phi = 0.5 * (1 + special.erf(z / np.sqrt(2)))  # CDF

    # CRPS formula for Gaussian
    crps = sigma * (z * (2 * Phi - 1) + 2 * phi - 1 / np.sqrt(np.pi))

    return crps


def crps_student_t(mu: np.ndarray, sigma: np.ndarray, nu: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Compute approximate CRPS for Student-t distribution.

    For large nu, approximates to Gaussian CRPS.
    For small nu, uses numerical integration approximation.

    Args:
        mu: Predicted location (mean)
        sigma: Predicted scale
        nu: Degrees of freedom
        y: Observed values

    Returns:
        CRPS values (same shape as inputs)
    """
    from scipy import stats

    # Standardize
    z = (y - mu) / sigma

    # For large nu (>30), use Gaussian approximation
    large_nu_mask = nu > 30
    crps = np.zeros_like(y)

    # Gaussian approximation for large nu
    if np.any(large_nu_mask):
        phi = np.exp(-0.5 * z[large_nu_mask] ** 2) / np.sqrt(2 * np.pi)
        Phi = 0.5 * (1 + special.erf(z[large_nu_mask] / np.sqrt(2)))
        crps[large_nu_mask] = sigma[large_nu_mask] * (z[large_nu_mask] * (2 * Phi - 1) + 2 * phi - 1 / np.sqrt(np.pi))

    # Student-t CRPS for small nu using formula
    if np.any(~large_nu_mask):
        nu_small = nu[~large_nu_mask]
        z_small = z[~large_nu_mask]
        sigma_small = sigma[~large_nu_mask]

        # Student-t CDF and PDF
        t_cdf = stats.t.cdf(z_small, nu_small)
        t_pdf = stats.t.pdf(z_small, nu_small)

        # CRPS for Student-t (approximate formula)
        # CRPS_t ≈ sigma * (2*z*F(z) - z + 2*f(z)*(nu + z²)/(nu-1) - 2*sqrt(nu)/((nu-1)*B(0.5, nu/2)))
        beta_term = 2 * np.sqrt(nu_small) / ((nu_small - 1) * special.beta(0.5, nu_small / 2))
        crps[~large_nu_mask] = sigma_small * (
            2 * z_small * t_cdf - z_small + 2 * t_pdf * (nu_small + z_small**2) / (nu_small - 1) - beta_term
        )

    return np.abs(crps)  # Ensure positive


def create_multi_horizon_sequences(data: np.ndarray, seq_length: int = 48, num_horizons: int = 24):
    """
    Create sequences for multi-horizon LSTM training.

    For each sequence, we predict the next `num_horizons` values simultaneously.

    Args:
        data: Input time series (normalized log returns) - shape (N,) or (N, features)
        seq_length: Length of input sequence
        num_horizons: Number of future steps to predict

    Returns:
        X: Input sequences of shape (N, seq_length) or (N, seq_length, features)
        y: Target values of shape (N, num_horizons)
    """
    X, y = [], []

    if data.ndim == 1:
        # 1D data: normalized returns
        for i in range(len(data) - seq_length - num_horizons + 1):
            X.append(data[i : i + seq_length])
            y.append(data[i + seq_length : i + seq_length + num_horizons])
    else:
        # 2D data: (N, features) - e.g., IMFs
        # Target is still 1D (sum of IMFs = original returns)
        returns_1d = data.sum(axis=1)  # Reconstruct returns from IMFs
        for i in range(len(data) - seq_length - num_horizons + 1):
            X.append(data[i : i + seq_length])  # (seq_length, features)
            y.append(returns_1d[i + seq_length : i + seq_length + num_horizons])

    return np.array(X), np.array(y)


def create_ceemdan_sequences(
    log_returns: np.ndarray, seq_length: int = 48, num_horizons: int = 24, num_imfs: int = 6, train_ratio: float = 0.8
) -> tuple:
    """
    Create sequences from CEEMDAN-decomposed log returns.

    This function:
    1. Decomposes log returns into IMFs using causal CEEMDAN
    2. Normalizes IMFs using GLOBAL std (preserves relative importance)
    3. Creates sequences for training

    CRITICAL: Normalization stats computed ONLY from training portion (first train_ratio)
    to prevent data leakage from validation/test sets.

    Why global normalization?
    - IMF1 (high-freq) typically has std ~0.01
    - IMF6 (trend) typically has std ~0.001
    - Independent normalization would make them appear equally important
    - Global normalization preserves this 10x difference for LSTM to learn

    Args:
        log_returns: Raw log returns (not normalized)
        seq_length: LSTM sequence length
        num_horizons: Number of forecast horizons
        num_imfs: Number of IMFs to extract
        train_ratio: Fraction of data used for training (normalization stats computed only from this)

    Returns:
        X: IMF sequences (N, seq_length, num_imfs)
        y: Target returns (N, num_horizons) - normalized
        normalize_mean: Mean of original log returns (from train split only)
        normalize_std: Std of original log returns (from train split only)
        imf_means: Mean of each IMF (num_imfs,) - for centering only (train split)
        imf_stds: Original std of each IMF (num_imfs,) - for reference/logging
    """
    # === CRITICAL FIX: Compute normalization from TRAIN SPLIT ONLY ===
    # This prevents data leakage where validation statistics affect training
    train_end_idx = int(len(log_returns) * train_ratio)
    train_returns = log_returns[:train_end_idx]

    # Compute global normalization parameters from TRAINING DATA ONLY
    normalize_mean = float(np.mean(train_returns))
    normalize_std = float(np.std(train_returns))
    if normalize_std < 1e-10:
        normalize_std = 1e-10

    # CEEMDAN decomposition (causal, no look-ahead)
    extractor = CEEMDANFeatureExtractor(
        max_imfs=num_imfs,
        n_ensembles=50,
        noise_std=0.2,
        device=str(DEVICE),
    )

    # decompose returns (N, num_imfs)
    imfs = extractor.decompose(log_returns)  # (N, num_imfs)

    if imfs.shape[0] == 0 or imfs.shape[1] < num_imfs:
        # Fallback: pad with zeros if decomposition fails
        imfs = np.zeros((len(log_returns), num_imfs), dtype=np.float32)
        imfs[:, 0] = log_returns  # Put all signal in first IMF

    # === CRITICAL FIX: Compute IMF stats from TRAINING PORTION ONLY ===
    # This prevents data leakage where future IMF statistics affect past predictions
    train_imfs = imfs[:train_end_idx]
    imf_means = np.mean(train_imfs, axis=0)  # (num_imfs,) - TRAIN ONLY
    imf_stds = np.std(train_imfs, axis=0)  # (num_imfs,) - for logging only

    # GLOBAL normalization: center each IMF, but scale ALL by global_std
    # This preserves relative importance: high-amplitude IMFs remain larger
    # NOTE: Stats from train split applied to ALL data (train + val)
    normalized_imfs = (imfs - imf_means) / normalize_std  # (N, num_imfs)

    # Create sequences
    X, y = [], []
    normalized_returns = (log_returns - normalize_mean) / normalize_std

    for i in range(len(normalized_imfs) - seq_length - num_horizons + 1):
        X.append(normalized_imfs[i : i + seq_length])  # (seq_length, num_imfs)
        y.append(normalized_returns[i + seq_length : i + seq_length + num_horizons])

    return (
        np.array(X, dtype=np.float32),  # (N, seq_length, num_imfs)
        np.array(y, dtype=np.float32),  # (N, num_horizons)
        normalize_mean,
        normalize_std,
        imf_means,
        imf_stds,  # Original stds for logging (not used in normalization)
    )


def train_lstm_model(
    log_returns: np.ndarray,
    asset: str,
    seq_length: int = 48,
    hidden_size: int = 64,
    num_layers: int = 2,
    num_horizons: int = DEFAULT_NUM_HORIZONS,
    epochs: int = 100,
    batch_size: int = 1024,  # Larger batch for better GPU utilization
    learning_rate: float = 0.0001,  # Reduced from 0.0005 for deeper exploration
    save_dir: str = "resources",
    use_garch: bool = True,
    use_ceemdan: bool = True,
    num_imfs: int = 6,
):
    """
    Train GARCH-CEEMDAN Enhanced Multi-Horizon LSTM model for a single asset.

    With use_ceemdan=True:
        - Input: 6 IMFs from CEEMDAN decomposition + 1 GARCH volatility = 7 features
        - LSTM learns patterns from frequency-decomposed signal
        - GARCH captures volatility clustering from raw returns

    With use_ceemdan=False:
        - Input: normalized returns + GARCH volatility = 2 features
        - Legacy mode

    Multi-Horizon: Model predicts (μ, σ, ν) for each of the next `num_horizons` steps.

    Args:
        log_returns: Array of log returns (not normalized)
        asset: Asset identifier
        seq_length: Sequence length for LSTM
        hidden_size: LSTM hidden size
        num_layers: Number of LSTM layers
        num_horizons: Number of forecast horizons
        epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        save_dir: Directory to save model
        use_garch: Whether to use GARCH-enhanced model
        use_ceemdan: Whether to use CEEMDAN preprocessing
        num_imfs: Number of IMFs to extract (if use_ceemdan=True)
    """
    model_type = "GARCH-CEEMDAN-LSTM" if (use_garch and use_ceemdan) else ("GARCH-LSTM" if use_garch else "LSTM")
    print(f"\n{'=' * 60}")
    print(f"Training {model_type} model for {asset}")
    print(f"Horizons: {num_horizons}, Sequence Length: {seq_length}")
    print(f"CEEMDAN: {use_ceemdan}, IMFs: {num_imfs if use_ceemdan else 'N/A'}")
    print(f"{'=' * 60}")

    # Prepare data based on CEEMDAN usage
    if use_ceemdan and use_garch:
        # CEEMDAN preprocessing
        print("  Applying CEEMDAN decomposition...")
        X, y, normalize_mean, normalize_std, imf_means, imf_stds = create_ceemdan_sequences(
            log_returns, seq_length, num_horizons, num_imfs
        )
        print(f"  IMF stats: means={imf_means.round(6)}, stds={imf_stds.round(4)}")
        print(f"  Created {len(X)} sequences (seq_len={seq_length}, features={num_imfs})")
    else:
        # Legacy mode: just normalized returns
        normalize_mean = float(np.mean(log_returns))
        normalize_std = float(np.std(log_returns))
        if normalize_std < 1e-10:
            normalize_std = 1e-10

        normalized_returns = (log_returns - normalize_mean) / normalize_std
        X, y = create_multi_horizon_sequences(normalized_returns, seq_length, num_horizons)
        imf_means, imf_stds = None, None
        print(f"  Created {len(X)} sequences (seq_len={seq_length})")

    print(f"Log returns stats: mean={normalize_mean:.6f}, std={normalize_std:.6f}")

    if len(X) < batch_size:
        print(f"⚠ Not enough sequences ({len(X)} < {batch_size}), skipping...")
        return None

    # Train/Validation split (80/20)
    val_split = 0.2
    split_idx = int(len(X) * (1 - val_split))

    X_train_seq, X_val_seq = X[:split_idx], X[split_idx:]
    y_train_seq, y_val_seq = y[:split_idx], y[split_idx:]

    print(f"Train sequences: {len(X_train_seq)}, Validation sequences: {len(X_val_seq)}")

    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train_seq).to(DEVICE)
    X_val_tensor = torch.FloatTensor(X_val_seq).to(DEVICE)
    y_train_tensor = torch.FloatTensor(y_train_seq).to(DEVICE)
    y_val_tensor = torch.FloatTensor(y_val_seq).to(DEVICE)

    # Create datasets and dataloaders
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # === IMPROVED: Asset-specific dropout for overfitting control ===
    # High-noise assets (SPYX, XAUT, NVDAX) need stronger regularization
    # to prevent memorizing noise patterns in the IMF decomposition
    high_noise_assets = {"SPYX", "XAUT", "NVDAX", "TSLAX"}
    if asset in high_noise_assets:
        dropout = 0.35  # Aggressive dropout for noisy assets
        print(f"  ⚠ High-noise asset detected: using dropout={dropout}")
    else:
        dropout = 0.2  # Standard dropout for crypto/stable assets

    # === NEW: Asset-specific derivative_weight for macro-sensitive assets ===
    # SPYX (S&P 500) has volatility targeting mechanisms that respond to macro shocks.
    # Higher derivative_weight makes the model more responsive to rate-of-change signals.
    index_assets = {"SPYX"}
    if asset in index_assets:
        derivative_weight = 1.5  # 50% more emphasis on velocity/acceleration
        print(f"  📈 Index asset detected: derivative_weight={derivative_weight}")
    else:
        derivative_weight = 1.0

    # Initialize model based on type
    if use_garch:
        model = GARCHLSTMModel(
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            num_horizons=num_horizons,
            norm_mean=normalize_mean,
            norm_std=normalize_std,
            use_ceemdan=use_ceemdan,
            num_imfs=num_imfs,
            derivative_weight=derivative_weight,  # NEW: asset-specific
        ).to(DEVICE)
        if use_ceemdan:
            print("  Using GARCH-CEEMDAN-LSTM: 6 IMFs + vol + 4 Kalman deriv + 2 raw vel = 13 features")
        else:
            print("  Using GARCH-LSTM: returns + GARCH volatility = 2 features")
        print(f"  Dropout: {dropout}, derivative_weight: {derivative_weight}")

        # === OPTIMIZATION: TensorFloat32 for faster matmul on Ampere+ GPUs ===
        # torch.compile disabled - sequential loops (GARCH/Kalman) don't benefit
        torch.set_float32_matmul_precision("high")
    else:
        model = LSTMDistributionModel(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_horizons=num_horizons,
        ).to(DEVICE)
        print("  Using LSTM model with Student-t loss")

    # Loss function: Multi-horizon Student-t Negative Log-Likelihood
    # Student-t captures fat tails better than Gaussian for financial data
    def multi_horizon_student_t_loss(mu, sigma, nu, targets):
        """
        Compute Student-t NLL loss for multi-horizon predictions.

        Student-t has heavier tails than Gaussian, better for extreme events.

        Args:
            mu: Predicted location, shape (batch, num_horizons)
            sigma: Predicted scale, shape (batch, num_horizons)
            nu: Degrees of freedom, shape (batch, num_horizons)
            targets: Target values, shape (batch, num_horizons)

        Returns:
            Mean NLL loss across all horizons
        """
        # === NaN/Inf Protection ===
        # Replace NaN/Inf with safe defaults to prevent training crash
        if torch.isnan(mu).any() or torch.isinf(mu).any():
            mu = torch.nan_to_num(mu, nan=0.0, posinf=10.0, neginf=-10.0)
        if torch.isnan(sigma).any() or torch.isinf(sigma).any():
            sigma = torch.nan_to_num(sigma, nan=1.0, posinf=10.0, neginf=0.01)
        if torch.isnan(nu).any() or torch.isinf(nu).any():
            nu = torch.nan_to_num(nu, nan=4.0, posinf=100.0, neginf=2.1)
        
        # Ensure valid parameter ranges
        sigma = torch.clamp(sigma, min=1e-6, max=100.0)
        nu = torch.clamp(nu, min=2.01, max=100.0)  # nu > 2 for finite variance
        
        # Use torch.distributions for proper Student-t log prob
        dist = torch.distributions.StudentT(df=nu, loc=mu, scale=sigma)
        nll = -dist.log_prob(targets)
        
        # Clamp loss to prevent extreme gradients
        nll = torch.clamp(nll, min=-50.0, max=50.0)
        return nll.mean()

    # Optimizer with weight decay (L2 regularization) for better generalization
    # Increased weight_decay from 1e-4 to 1e-3 for stronger regularization
    # This prevents overfitting especially with complex architecture (128 hidden)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-3)

    # === LEARNING RATE WARMUP for MDN training stability ===
    # MDN mixture models can be unstable at the start due to:
    # 1. Multiple heads (π, μ, σ, ν) competing during initialization
    # 2. Softmax temperature sensitivity with randomly initialized weights
    # 3. Log-probability computations that can produce extreme gradients
    #
    # Warmup strategy: Linear warmup for first `warmup_epochs` epochs
    # Start at lr/10, linearly increase to full lr, then use ReduceLROnPlateau
    warmup_epochs = 5
    warmup_start_factor = 0.1  # Start at 10% of learning rate

    def get_warmup_lr(epoch: int, base_lr: float) -> float:
        """Compute learning rate with linear warmup."""
        if epoch < warmup_epochs:
            # Linear warmup: start_factor + (1 - start_factor) * (epoch / warmup_epochs)
            warmup_factor = warmup_start_factor + (1 - warmup_start_factor) * (epoch / warmup_epochs)
            return base_lr * warmup_factor
        return base_lr

    # ReduceLROnPlateau scheduler (applied AFTER warmup phase)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-6)

    # === Early Stopping Configuration ===
    # Stops training if Val CRPS doesn't improve for `patience` epochs
    # Increased patience from 15 to 30 to allow deeper exploration with lower LR
    early_stopping_patience = 30
    epochs_without_improvement = 0

    # Training loop
    best_val_crps = float("inf")
    best_model_state = None

    for epoch in range(epochs):
        # === WARMUP: Adjust learning rate during warmup phase ===
        if epoch < warmup_epochs:
            warmup_lr = get_warmup_lr(epoch, learning_rate)
            for param_group in optimizer.param_groups:
                param_group["lr"] = warmup_lr
        # Training phase
        model.train()
        total_train_loss = 0

        for batch_X, batch_y in train_dataloader:
            optimizer.zero_grad()
            mu, sigma, nu = model(batch_X, return_nu=True)  # (batch, num_horizons) each
            loss = multi_horizon_student_t_loss(mu, sigma, nu, batch_y)
            loss.backward()
            # Tighter gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()
            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_dataloader)

        # Validation phase - Loss and CRPS with Student-t
        model.eval()
        val_loss_list = []
        val_crps_list = []
        avg_nu = 0.0  # Track average degrees of freedom

        with torch.no_grad():
            for batch_X, batch_y in val_dataloader:
                mu, sigma, nu = model(batch_X, return_nu=True)

                # Val Loss (Student-t)
                val_loss = multi_horizon_student_t_loss(mu, sigma, nu, batch_y)
                val_loss_list.append(val_loss.item())

                # Val CRPS (Student-t)
                mu_np = mu.cpu().numpy()
                sigma_np = sigma.cpu().numpy()
                nu_np = nu.cpu().numpy()
                y_np = batch_y.cpu().numpy()
                batch_crps = crps_student_t(mu_np, sigma_np, nu_np, y_np)
                val_crps_list.append(batch_crps.mean())
                avg_nu += nu_np.mean()

        avg_val_loss = np.mean(val_loss_list)
        avg_val_crps = np.mean(val_crps_list)
        avg_nu = avg_nu / len(val_dataloader)

        # Only apply ReduceLROnPlateau scheduler AFTER warmup phase
        if epoch >= warmup_epochs:
            scheduler.step(avg_val_crps)

        if avg_val_crps < best_val_crps:
            best_val_crps = avg_val_crps
            best_model_state = model.state_dict().copy()
            epochs_without_improvement = 0  # Reset counter on improvement
        else:
            epochs_without_improvement += 1

        # === Early Stopping Check ===
        if epochs_without_improvement >= early_stopping_patience:
            print(f"\n⚠ Early stopping triggered at epoch {epoch + 1}!")
            print(f"  No improvement in Val CRPS for {early_stopping_patience} epochs.")
            print(f"  Best Val CRPS: {best_val_crps:.6f}")
            break

        if (epoch + 1) % 10 == 0:
            current_lr = optimizer.param_groups[0]["lr"]
            best_marker = "*" if epochs_without_improvement == 0 else ""
            warmup_marker = " [WARMUP]" if epoch < warmup_epochs else ""
            print(
                f"Epoch {epoch + 1:3d}/{epochs} |{warmup_marker} "
                f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
                f"Val CRPS: {avg_val_crps:.4f}{best_marker} | ν={avg_nu:.1f} | "
                f"LR: {current_lr:.6f} | ES: {epochs_without_improvement}/{early_stopping_patience}"
            )

    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"Restored best model with Val CRPS: {best_val_crps:.6f}")

    # Save model with normalization parameters
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    # Use different filename based on model type
    if use_ceemdan and use_garch:
        model_prefix = "garch_ceemdan_lstm"
    elif use_garch:
        model_prefix = "garch_lstm"
    else:
        model_prefix = "lstm"
    model_path = save_path / f"{model_prefix}_{asset}.pt"

    save_dict = {
        "model_state_dict": model.state_dict(),
        "is_trained": True,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "seq_length": seq_length,
        "num_horizons": num_horizons,
        "model_type": model_prefix,
        # Normalization parameters for inference
        "normalize_mean": normalize_mean,
        "normalize_std": normalize_std,
        # CEEMDAN parameters
        "use_ceemdan": use_ceemdan and use_garch,
        "num_imfs": num_imfs if (use_ceemdan and use_garch) else 0,
    }

    # Save IMF normalization if CEEMDAN was used
    if use_ceemdan and use_garch and imf_means is not None and imf_stds is not None:
        save_dict["imf_means"] = imf_means.tolist()
        save_dict["imf_stds"] = imf_stds.tolist()

    # Save GARCH parameters if applicable
    if use_garch:
        save_dict["garch_omega"] = model.garch.omega.detach().cpu().item()
        save_dict["garch_alpha"] = model.garch.alpha.detach().cpu().item()
        save_dict["garch_beta"] = model.garch.beta.detach().cpu().item()
        print(
            f"  GARCH params: ω={save_dict['garch_omega']:.6f}, α={save_dict['garch_alpha']:.4f}, β={save_dict['garch_beta']:.4f}"
        )

    torch.save(save_dict, model_path)
    print(f"✓ Model saved to {model_path}")
    print(f"  Horizons: {num_horizons}")
    print(f"  Normalization: mean={normalize_mean:.6f}, std={normalize_std:.6f}")
    if use_ceemdan and use_garch:
        print(f"  CEEMDAN: {num_imfs} IMFs")

    return model


def fetch_price_history(asset: str, days: int = 90) -> np.ndarray:
    """
    Fetch historical price data from CrunchDAO's pricedb API.

    Args:
        asset: Asset identifier (e.g., 'BTC', 'SOL')
        days: Number of days of historical data to fetch

    Returns:
        Array of prices at 5-minute resolution
    """
    end_time = datetime.now(timezone.utc)
    start_time = end_time - timedelta(days=days)

    try:
        price_points = pricedb.get_price_history(
            asset=asset,
            from_=start_time,
            to=end_time,
        )

        if not price_points:
            print(f"⚠ No price data returned for {asset}")
            return np.array([])

        # Extract prices from (timestamp, price) tuples
        prices = np.array([p[1] for p in price_points], dtype=np.float64)
        print(f"✓ Fetched {len(prices)} price points for {asset} ({days} days)")
        return prices

    except Exception as e:
        print(f"✗ Failed to fetch prices for {asset}: {e}")
        return np.array([])


def main():
    """Main training function using CrunchDAO pricedb API."""

    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Train GARCH-LSTM models for CrunchDAO Synth")
    parser.add_argument("--no-ceemdan", action="store_true", help="Disable CEEMDAN preprocessing")
    parser.add_argument("--no-garch", action="store_true", help="Train legacy LSTM without GARCH")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--days", type=int, default=360, help="Days of historical data")
    parser.add_argument("--asset", type=str, default=None, help="Train only specific asset (e.g., BTC, XAUT)")
    args = parser.parse_args()

    use_garch = not args.no_garch
    use_ceemdan = not args.no_ceemdan

    # Supported assets from CrunchDAO Synth competition
    all_assets = ["BTC", "SOL", "ETH", "XAUT", "SPYX", "NVDAX", "TSLAX", "AAPLX", "GOOGLX"]
    
    # Filter to specific asset if --asset is provided
    if args.asset:
        if args.asset.upper() in all_assets:
            assets = [args.asset.upper()]
        else:
            print(f"⚠ Unknown asset: {args.asset}. Available: {all_assets}")
            return
    else:
        assets = all_assets

    # Number of days of historical data to fetch for training
    training_days = args.days

    if use_garch and use_ceemdan:
        model_type = "GARCH-CEEMDAN-LSTM"
    elif use_garch:
        model_type = "GARCH-LSTM"
    else:
        model_type = "LSTM"

    print("=" * 60)
    print(f"CrunchDAO Synth - {model_type} Training")
    print("=" * 60)
    print(f"Assets to train: {assets}")
    print(f"Training data: {training_days} days")
    print(f"Device: {DEVICE}")
    print(f"GARCH enabled: {use_garch}")
    print(f"CEEMDAN preprocessing: {use_ceemdan}")
    print()

    # Train model for each asset
    for asset in assets:
        # Fetch price history from pricedb
        prices = fetch_price_history(asset, days=training_days)

        if len(prices) < 2:
            print(f"⚠ Not enough valid prices for {asset}, skipping...")
            continue

        # Filter out zeros and negative values before log
        valid_mask = prices > 0
        prices = prices[valid_mask]

        if len(prices) < 2:
            print(f"⚠ Not enough valid prices for {asset} after filtering, skipping...")
            continue

        # Calculate log returns for scale-invariant training
        # Log returns: ln(P_t / P_{t-1}) ~ N(μ_L, σ_L²)
        # This makes XAUT and BTC appear on the same scale to the model
        log_returns = np.log(prices[1:] / prices[:-1])
        log_returns = log_returns[~np.isnan(log_returns) & np.isfinite(log_returns)]

        # Need enough data for multi-horizon training
        min_required = 48 + DEFAULT_NUM_HORIZONS + 100  # seq_length + horizons + buffer
        if len(log_returns) < min_required:
            print(f"⚠ Not enough data for {asset} ({len(log_returns)} < {min_required}), skipping...")
            continue

        # Train model with log returns (CEEMDAN is done inside train_lstm_model now)
        # XAUT (Gold): Use fewer IMFs (3) due to smoother, less noisy signal
        # This prevents CEEMDAN from overfitting to spurious high-frequency noise
        asset_num_imfs = 3 if asset == "XAUT" else 6

        train_lstm_model(
            log_returns,
            asset,
            num_horizons=DEFAULT_NUM_HORIZONS,
            save_dir="resources",
            use_garch=use_garch,
            use_ceemdan=use_ceemdan,
            epochs=args.epochs,
            num_imfs=asset_num_imfs,
        )

    print("\n" + "=" * 60)
    print(f"✅ All {model_type} models trained and saved to resources/!")
    print(f"   Each model predicts {DEFAULT_NUM_HORIZONS} horizons simultaneously.")
    if use_garch:
        print("   GARCH volatility parameters learned during training.")
    print("=" * 60)


if __name__ == "__main__":
    main()
