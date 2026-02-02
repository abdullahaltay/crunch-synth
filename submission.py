"""
CrunchDAO Submission - LSTM Tracker for Synth Competition

This module implements the required train() and infer() functions
for submitting to CrunchDAO's Synth competition.
"""

import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# LSTM Model Definition
# ============================================================================


class LSTMDistributionModel(nn.Module):
    """
    LSTM model that predicts distribution parameters (mu, sigma) for future returns.
    """

    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2):
        super(LSTMDistributionModel, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        self.fc_mu = nn.Linear(hidden_size, 1)
        self.fc_log_sigma = nn.Linear(hidden_size, 1)

    def forward(self, x):
        lstm_out, (h_n, c_n) = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        mu = self.fc_mu(last_hidden)
        log_sigma = self.fc_log_sigma(last_hidden)
        sigma = torch.exp(log_sigma) + 1e-6
        return mu.squeeze(-1), sigma.squeeze(-1)


# ============================================================================
# LSTM Step Tracker
# ============================================================================


class LSTMStepTracker:
    """
    LSTM-based tracker for training and inference.
    """

    def __init__(
        self,
        sequence_length=48,
        hidden_size=64,
        num_layers=2,
    ):
        self.sequence_length = sequence_length
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.models = {}
        self.is_trained = {}
        self.price_history = {}

    def _get_or_create_model(self, asset):
        """Get or create LSTM model for the given asset."""
        if asset not in self.models:
            model = LSTMDistributionModel(input_size=1, hidden_size=self.hidden_size, num_layers=self.num_layers).to(
                device
            )
            self.models[asset] = model
            self.is_trained[asset] = False
        return self.models[asset]

    def save_models(self, save_dir):
        """Save trained models to disk."""
        os.makedirs(save_dir, exist_ok=True)

        for asset, model in self.models.items():
            save_path = os.path.join(save_dir, f"lstm_{asset}.pt")
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "sequence_length": self.sequence_length,
                    "hidden_size": self.hidden_size,
                    "num_layers": self.num_layers,
                    "is_trained": self.is_trained[asset],
                },
                save_path,
            )

    def load_models(self, load_dir, assets=None):
        """Load trained models from disk."""
        if assets is None:
            assets = [
                f.replace("lstm_", "").replace(".pt", "")
                for f in os.listdir(load_dir)
                if f.startswith("lstm_") and f.endswith(".pt")
            ]

        for asset in assets:
            load_path = os.path.join(load_dir, f"lstm_{asset}.pt")
            if os.path.exists(load_path):
                checkpoint = torch.load(load_path, map_location=device, weights_only=False)

                # Update hyperparameters from checkpoint
                self.sequence_length = checkpoint["sequence_length"]
                self.hidden_size = checkpoint["hidden_size"]
                self.num_layers = checkpoint["num_layers"]

                # Create and load model
                model = self._get_or_create_model(asset)
                model.load_state_dict(checkpoint["model_state_dict"])
                self.is_trained[asset] = checkpoint["is_trained"]
            else:
                print(f"No saved model found for {asset}")

        return assets

    def train_step(self, asset: str, prices: np.ndarray):
        """
        Train model on a batch of price data.

        Args:
            asset: Asset name (e.g., 'BTC', 'SOL')
            prices: 1D array of prices
        """
        if len(prices) < 2:
            return

        # Calculate returns
        returns = np.diff(prices)

        if len(returns) < self.sequence_length:
            return

        # Prepare training data
        X_train = []
        for i in range(len(returns) - self.sequence_length):
            X_train.append(returns[i : i + self.sequence_length])

        if not X_train:
            return

        X_train = np.array(X_train).reshape(-1, self.sequence_length, 1)
        X_train_tensor = torch.FloatTensor(X_train).to(device)

        # Get model
        model = self._get_or_create_model(asset)
        model.train()

        # Simple training loop (minimal)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.MSELoss()

        for epoch in range(5):  # 5 epochs for quick training
            optimizer.zero_grad()

            mu, sigma = model(X_train_tensor)

            # Simple loss: MSE on mu and sigma regularization
            mu_loss = criterion(mu, torch.FloatTensor(np.mean(returns[: self.sequence_length])).to(device))
            sigma_loss = criterion(sigma, torch.FloatTensor(np.ones(len(mu)) * np.std(returns)).to(device))

            loss = mu_loss + 0.1 * sigma_loss
            loss.backward()
            optimizer.step()

        self.is_trained[asset] = True

    def predict(self, asset: str, prices: np.ndarray) -> tuple:
        """
        Predict distribution parameters for the next step.

        Args:
            asset: Asset name
            prices: 1D array of recent prices

        Returns:
            Tuple of (mu, sigma) for the predicted distribution
        """
        if len(prices) < 2:
            return 0.0, 0.01

        # Calculate returns
        returns = np.diff(prices)

        if len(returns) < self.sequence_length:
            # Not enough data, use empirical estimates
            return float(np.mean(returns)), float(np.std(returns)) + 1e-6

        model = self._get_or_create_model(asset)

        # Prepare input sequence
        input_seq = returns[-self.sequence_length :]
        input_tensor = torch.FloatTensor(input_seq).reshape(1, self.sequence_length, 1).to(device)

        # Get LSTM predictions
        model.eval()
        with torch.no_grad():
            mu_lstm, sigma_lstm = model(input_tensor)
            mu = float(mu_lstm.squeeze().cpu().numpy())
            sigma = float(sigma_lstm.squeeze().cpu().numpy())

        # Fallback to empirical estimates if model not trained
        if not self.is_trained.get(asset, False) or sigma <= 0:
            mu = float(np.mean(returns))
            sigma = float(np.std(returns)) + 1e-6

        return mu, max(sigma, 1e-6)


# ============================================================================
# CrunchDAO Interface - Train Function
# ============================================================================


def train(
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
    model_directory_path: str,
) -> None:
    """
    Train LSTM models on historical data.

    Args:
        X_train: Feature dataframe with price data
        y_train: Target dataframe (not used in this implementation)
        model_directory_path: Directory to save trained models
    """
    tracker = LSTMStepTracker(
        sequence_length=48,
        hidden_size=64,
        num_layers=2,
    )

    # Extract unique assets from the data
    if "asset" in X_train.columns:
        assets = X_train["asset"].unique()
    else:
        # Fallback: assume single asset or extract from index
        assets = ["BTC", "SOL"]

    # Train models for each asset
    for asset in assets:
        # Filter data for this asset
        if "asset" in X_train.columns:
            asset_data = X_train[X_train["asset"] == asset]
        else:
            asset_data = X_train

        # Extract prices (assuming there's a price or close column)
        price_col = None
        for col in ["price", "close", "Close", "Price"]:
            if col in asset_data.columns:
                price_col = col
                break

        if price_col is None:
            # Use numeric columns
            numeric_cols = asset_data.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                price_col = numeric_cols[0]

        if price_col is not None:
            prices = asset_data[price_col].values
            if len(prices) > 1:
                tracker.train_step(asset, prices)

    # Save models
    tracker.save_models(model_directory_path)


# ============================================================================
# CrunchDAO Interface - Infer Function
# ============================================================================


def infer(
    X_test: pd.DataFrame,
    model_directory_path: str,
) -> pd.DataFrame:
    """
    Make predictions using trained LSTM models.

    Args:
        X_test: Feature dataframe with test data
        model_directory_path: Directory containing trained models

    Returns:
        DataFrame with predictions
    """
    tracker = LSTMStepTracker(
        sequence_length=48,
        hidden_size=64,
        num_layers=2,
    )

    # Load trained models
    if os.path.exists(model_directory_path):
        assets = tracker.load_models(model_directory_path)
    else:
        # Fallback to default assets if models not found
        assets = ["BTC", "SOL"]
        for asset in assets:
            tracker._get_or_create_model(asset)

    # Extract unique assets from test data
    if "asset" in X_test.columns:
        test_assets = X_test["asset"].unique()
    else:
        test_assets = assets

    # Make predictions for each asset
    predictions = []

    for asset in test_assets:
        # Filter data for this asset
        if "asset" in X_test.columns:
            asset_data = X_test[X_test["asset"] == asset].copy()
        else:
            asset_data = X_test.copy()

        # Extract prices
        price_col = None
        for col in ["price", "close", "Close", "Price"]:
            if col in asset_data.columns:
                price_col = col
                break

        if price_col is None:
            numeric_cols = asset_data.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                price_col = numeric_cols[0]

        if price_col is not None:
            prices = asset_data[price_col].values

            # Get predictions
            mu, sigma = tracker.predict(asset, prices)

            # Add predictions to results
            for idx in range(len(asset_data)):
                predictions.append(
                    {
                        "asset": asset,
                        "mu": mu,
                        "sigma": sigma,
                        "prediction": mu,
                    }
                )

    # Create result dataframe
    result_df = pd.DataFrame(predictions)

    if len(result_df) == 0:
        # Return empty dataframe with expected columns if no predictions
        result_df = pd.DataFrame({"prediction": []})

    return result_df
