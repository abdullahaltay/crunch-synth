#!/usr/bin/env python3
"""
Local training script for LSTM Mixture Density Network models.

This script trains LSTM models for each asset and saves them to resources/ folder.

Usage:
    python train_local.py
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Import model from main
from main import LSTMDistributionModel, DEVICE


def create_sequences(data: np.ndarray, seq_length: int = 48):
    """Create sequences for LSTM training."""
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i : i + seq_length])
        y.append(data[i + seq_length])
    return np.array(X), np.array(y)


def train_lstm_model(
    returns: np.ndarray,
    asset: str,
    seq_length: int = 48,
    hidden_size: int = 64,
    num_layers: int = 2,
    epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    save_dir: str = "resources",
):
    """
    Train LSTM model for a single asset.

    Args:
        returns: Array of historical returns
        asset: Asset identifier
        seq_length: Sequence length for LSTM
        hidden_size: LSTM hidden size
        num_layers: Number of LSTM layers
        epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        save_dir: Directory to save model
    """
    print(f"\n{'='*50}")
    print(f"Training LSTM model for {asset}")
    print(f"{'='*50}")

    # Create sequences
    X, y = create_sequences(returns, seq_length)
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

    # Loss function: Negative Log-Likelihood for Gaussian
    def gaussian_nll_loss(mu, sigma, target):
        """Negative log-likelihood loss for Gaussian distribution."""
        var = sigma ** 2
        log_likelihood = -0.5 * (
            torch.log(2 * np.pi * var) + ((target - mu) ** 2) / var
        )
        return -log_likelihood.mean()

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )

    # Training loop
    best_loss = float("inf")
    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()
            mu, sigma = model(batch_X)
            loss = gaussian_nll_loss(mu, sigma, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        scheduler.step(avg_loss)

        if avg_loss < best_loss:
            best_loss = avg_loss

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.6f}")

    # Save model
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
        },
        model_path,
    )
    print(f"✓ Model saved to {model_path}")

    return model


def main():
    """Main training function."""
    # Load data files
    X_train = pd.read_parquet("data/raw/X_train.parquet")
    y_train = pd.read_parquet("data/raw/y_train.parquet")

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

        # Calculate returns
        prices_arr = np.asarray(prices, dtype=np.float64)
        returns = np.diff(prices_arr)
        returns = returns[~np.isnan(returns)]

        if len(returns) < 100:
            print(f"⚠ Not enough data for {asset} ({len(returns)} points), skipping...")
            continue

        # Train model
        train_lstm_model(returns, asset, save_dir="resources")

    print("\n" + "=" * 50)
    print("✅ All models trained and saved to resources/ folder!")
    print("=" * 50)


if __name__ == "__main__":
    main()
