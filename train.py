#!/usr/bin/env python3
"""
Local training script for LSTM Mixture Density Network models.

This script trains LSTM models for each asset and saves them to resources/ folder.
Uses LOG RETURNS with normalization for scale-invariant training.

Usage:
    python train.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

# Import model from main
from main import DEVICE, LSTMDistributionModel


def create_sequences(data: np.ndarray, seq_length: int = 48):
    """Create sequences for LSTM training."""
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i : i + seq_length])
        y.append(data[i + seq_length])
    return np.array(X), np.array(y)


def train_lstm_model(
    log_returns: np.ndarray,
    asset: str,
    seq_length: int = 48,
    hidden_size: int = 64,
    num_layers: int = 2,
    epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 0.0005,
    save_dir: str = "resources",
):
    """
    Train LSTM model for a single asset using normalized log returns.

    The model is trained on normalized log returns:
        normalized = (log_returns - mean) / std
    
    Normalization parameters are saved with the model for inference.

    Args:
        log_returns: Array of log returns (not normalized)
        asset: Asset identifier
        seq_length: Sequence length for LSTM
        hidden_size: LSTM hidden size
        num_layers: Number of LSTM layers
        epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        save_dir: Directory to save model
    """
    print(f"\n{'=' * 50}")
    print(f"Training LSTM model for {asset}")
    print(f"{'=' * 50}")

    # Compute normalization parameters
    normalize_mean = float(np.mean(log_returns))
    normalize_std = float(np.std(log_returns))
    
    # Avoid division by zero
    if normalize_std < 1e-10:
        normalize_std = 1e-10
    
    print(f"Log returns stats: mean={normalize_mean:.6f}, std={normalize_std:.6f}")
    
    # Normalize log returns for training
    normalized_returns = (log_returns - normalize_mean) / normalize_std

    # Create sequences
    X, y = create_sequences(normalized_returns, seq_length)
    print(f"Created {len(X)} sequences of length {seq_length}")

    # Convert to tensors
    X_tensor = torch.FloatTensor(X).unsqueeze(-1).to(DEVICE)
    y_tensor = torch.FloatTensor(y).to(DEVICE)

    # Create dataset and dataloader
    dataset = TensorDataset(X_tensor, y_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Initialize model
    model = LSTMDistributionModel(
        input_size=1,
        hidden_size=hidden_size,
        num_layers=num_layers,
    ).to(DEVICE)

    # Loss function: Gaussian Negative Log-Likelihood (NLL)
    gaussian_nll_loss = torch.nn.GaussianNLLLoss(reduction="mean")

    # Optimizer with lower learning rate for stability
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-6
    )

    # Training loop
    best_loss = float("inf")
    best_model_state = None
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()
            mu, sigma = model(batch_X)
            # GaussianNLLLoss expects: input (mu), target, var (sigma^2)
            loss = gaussian_nll_loss(mu, batch_y, sigma**2)
            loss.backward()
            # Tighter gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        scheduler.step(avg_loss)

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_model_state = model.state_dict().copy()

        if (epoch + 1) % 10 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.6f}, LR: {current_lr:.6f}")

    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"Restored best model with loss: {best_loss:.6f}")

    # Save model with normalization parameters
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    model_path = save_path / f"lstm_{asset}.pt"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "is_trained": True,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "seq_length": seq_length,
            # Normalization parameters for inference
            "normalize_mean": normalize_mean,
            "normalize_std": normalize_std,
        },
        model_path,
    )
    print(f"✓ Model saved to {model_path}")
    print(f"  Normalization: mean={normalize_mean:.6f}, std={normalize_std:.6f}")

    return model


def main():
    """Main training function."""
    # Load data files
    X_train = pd.read_parquet("data/X_train.parquet")
    y_train = pd.read_parquet("data/y_train.parquet")

    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"X_train columns: {X_train.columns.tolist()}")

    # Get unique assets
    assets = X_train["asset"].unique() if "asset" in X_train.columns else ["BTC", "SOL"]
    print(f"\nAssets to train: {assets}")

    # Train model for each asset
    for asset in assets:
        if "asset" in X_train.columns:
            asset_data = X_train[X_train["asset"] == asset]
            if "price" in asset_data.columns:
                prices = asset_data["price"].values
            elif "close" in asset_data.columns:
                prices = asset_data["close"].values
            else:
                print(f"⚠ No price column found for {asset}, skipping...")
                continue
        else:
            # Fallback: use first numeric column
            numeric_cols = X_train.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) == 0:
                print("⚠ No numeric columns found, skipping...")
                continue
            prices = X_train[numeric_cols[0]].values

        # Calculate log returns for scale-invariant training
        # Log returns: ln(P_t / P_{t-1}) ~ N(μ_L, σ_L²)
        # This makes XAUT and BTC appear on the same scale to the model
        prices_arr = np.asarray(prices, dtype=np.float64)

        # Filter out zeros and negative values before log
        valid_mask = prices_arr > 0
        prices_arr = prices_arr[valid_mask]

        if len(prices_arr) < 2:
            print(f"⚠ Not enough valid prices for {asset}, skipping...")
            continue

        log_returns = np.log(prices_arr[1:] / prices_arr[:-1])
        log_returns = log_returns[~np.isnan(log_returns) & np.isfinite(log_returns)]

        if len(log_returns) < 100:
            print(f"⚠ Not enough data for {asset} ({len(log_returns)} points), skipping...")
            continue

        # Train model with log returns (will be normalized internally)
        train_lstm_model(log_returns, asset, save_dir="resources")

    print("\n" + "=" * 50)
    print("✅ All models trained and saved to resources/ folder!")
    print("=" * 50)


if __name__ == "__main__":
    main()
