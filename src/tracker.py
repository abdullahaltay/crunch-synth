"""
CrunchDAO Synth Competition - LSTM Mixture Density Network Tracker

This module contains an LSTM-based Mixture Density Network (MDN) Tracker
implementation for probabilistic forecasting on the Bittensor subnet.

Features:
- Derived from TrackerBase class
- Compliant with 40-second prediction time limit (model loading in __init__)
- Incremental Returns prediction
- Density package compatible PDF output

Author: CrunchDAO Synth Competition
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Default paths
DEFAULT_MODEL_DIR = Path(__file__).parent.parent / "resources"


# ============================================================================
# TrackerBase Abstract Class
# ============================================================================


class TrackerBase(ABC):
    """
    Base class for all trackers in CrunchDAO Synth competition.

    All tracker implementations must inherit from this class and implement
    the required abstract methods.
    """

    @abstractmethod
    def predict(
        self,
        asset: str,
        horizon: int,
        step: int,
    ) -> List[Dict[str, Any]]:
        """
        Generate probabilistic predictions for the given asset.

        Args:
            asset: Asset identifier (e.g., 'BTC', 'SOL', 'ETH')
            horizon: Total prediction horizon in seconds
            step: Step size in seconds for each prediction

        Returns:
            List of density dictionaries, one per step.
            Each dict must be compatible with the density package format:
            {'type': 'builtin', 'name': 'norm', 'params': {'loc': mu, 'scale': sigma}}
        """
        pass


# ============================================================================
# LSTM Mixture Density Network Model
# ============================================================================


class LSTMDistributionModel(nn.Module):
    """
    LSTM model that outputs distribution parameters (mu, sigma) for MDN.

    Architecture:
    - Multi-layer LSTM for sequence processing
    - Separate output heads for mean (mu) and log-variance (log_sigma)
    - Softplus activation on sigma to ensure positivity

    The model learns to predict the parameters of a Gaussian distribution
    for incremental returns at each time step.
    """

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super(LSTMDistributionModel, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        # Output heads for distribution parameters
        self.fc_mu = nn.Linear(hidden_size, 1)
        self.fc_log_sigma = nn.Linear(hidden_size, 1)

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

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Forward pass through the network.

        Args:
            x: Input tensor of shape (batch, seq_len, input_size)

        Returns:
            Tuple of (mu, sigma) tensors, each of shape (batch,)
        """
        # LSTM forward pass
        lstm_out, (h_n, c_n) = self.lstm(x)

        # Use last hidden state
        last_hidden = lstm_out[:, -1, :]

        # Compute distribution parameters
        mu = self.fc_mu(last_hidden)
        log_sigma = self.fc_log_sigma(last_hidden)

        # Ensure sigma is positive using softplus
        sigma = torch.nn.functional.softplus(log_sigma) + 1e-6

        return mu.squeeze(-1), sigma.squeeze(-1)


# ============================================================================
# Price Store for Data Management
# ============================================================================


class PriceStore:
    """
    Simple price store for managing historical price data.

    Provides utilities for:
    - Storing and retrieving price histories
    - Computing incremental returns
    - Normalizing data for model input
    """

    def __init__(self):
        self._prices: Dict[str, np.ndarray] = {}
        self._stats: Dict[str, Dict[str, float]] = {}

    def update(self, asset: str, prices: np.ndarray) -> None:
        """Update price history for an asset."""
        self._prices[asset] = np.array(prices, dtype=np.float64)
        self._compute_stats(asset)

    def _compute_stats(self, asset: str) -> None:
        """Compute and cache statistics for normalization."""
        prices = self._prices.get(asset, np.array([]))
        if len(prices) < 2:
            self._stats[asset] = {"mean": 0.0, "std": 1.0}
            return

        returns = np.diff(prices)
        self._stats[asset] = {
            "mean": float(np.mean(returns)),
            "std": float(np.std(returns)) if np.std(returns) > 0 else 1.0,
        }

    def get_returns(self, asset: str) -> np.ndarray:
        """Get incremental returns for an asset."""
        prices = self._prices.get(asset, np.array([]))
        if len(prices) < 2:
            return np.array([])
        return np.diff(prices)

    def get_normalized_returns(self, asset: str) -> np.ndarray:
        """Get normalized incremental returns."""
        returns = self.get_returns(asset)
        if len(returns) == 0:
            return np.array([])

        stats = self._stats.get(asset, {"mean": 0.0, "std": 1.0})
        return (returns - stats["mean"]) / stats["std"]

    def get_stats(self, asset: str) -> Dict[str, float]:
        """Get statistics for an asset."""
        return self._stats.get(asset, {"mean": 0.0, "std": 1.0})

    def has_asset(self, asset: str) -> bool:
        """Check if asset data exists."""
        return asset in self._prices and len(self._prices[asset]) > 0


# ============================================================================
# LSTM Step Tracker (Main Implementation)
# ============================================================================


class LSTMStepTracker(TrackerBase):
    """
    LSTM-based Mixture Density Network Tracker for CrunchDAO Synth Competition.

    This tracker uses an LSTM network to predict the parameters of a Gaussian
    distribution for incremental returns. The output is formatted according to
    the density package specification.

    Key Features:
    - Model weights loaded in __init__ for fast inference (<40s requirement)
    - Supports multiple assets with separate models
    - Produces density-compatible PDF output
    - Handles variable horizon and step sizes

    Example Usage:
        >>> tracker = LSTMStepTracker(model_dir="resources/")
        >>> tracker.update_prices("BTC", prices_array)
        >>> predictions = tracker.predict("BTC", horizon=86400, step=3600)
        >>> # predictions = [{'type': 'builtin', 'name': 'norm', 'params': {'loc': 0.01, 'scale': 0.02}}, ...]
    """

    def __init__(
        self,
        model_dir: Optional[Union[str, Path]] = None,
        sequence_length: int = 48,
        hidden_size: int = 64,
        num_layers: int = 2,
        assets: Optional[List[str]] = None,
    ):
        """
        Initialize the LSTM Step Tracker.

        Model weights are loaded here to ensure fast inference time.
        The 40-second prediction limit requires all heavy operations
        to happen during initialization.

        Args:
            model_dir: Directory containing trained model weights
            sequence_length: Number of time steps for LSTM input
            hidden_size: LSTM hidden layer size
            num_layers: Number of LSTM layers
            assets: List of assets to load models for (default: ['BTC', 'SOL'])
        """
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
        self.sequence_length = sequence_length
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.assets = assets or ["BTC", "SOL"]

        # Initialize model storage
        self.models: Dict[str, LSTMDistributionModel] = {}
        self.is_trained: Dict[str, bool] = {}

        # Initialize price store
        self.price_store = PriceStore()

        # Load models at initialization (critical for 40s limit)
        self._load_models()

    def _load_models(self) -> None:
        """
        Load pre-trained models from disk.

        This is called during __init__ to ensure models are ready
        for fast inference.
        """
        for asset in self.assets:
            model_path = self.model_dir / f"lstm_{asset}.pt"

            # Create model instance
            model = LSTMDistributionModel(
                input_size=1,
                hidden_size=self.hidden_size,
                num_layers=self.num_layers,
            ).to(DEVICE)

            if model_path.exists():
                try:
                    checkpoint = torch.load(
                        model_path,
                        map_location=DEVICE,
                        weights_only=False,
                    )

                    # Handle different checkpoint formats
                    if isinstance(checkpoint, dict):
                        if "model_state_dict" in checkpoint:
                            model.load_state_dict(checkpoint["model_state_dict"])
                        elif "state_dict" in checkpoint:
                            model.load_state_dict(checkpoint["state_dict"])
                        else:
                            model.load_state_dict(checkpoint)

                        # Update hyperparameters if available
                        if "sequence_length" in checkpoint:
                            self.sequence_length = checkpoint["sequence_length"]
                        if "hidden_size" in checkpoint:
                            self.hidden_size = checkpoint["hidden_size"]
                        if "num_layers" in checkpoint:
                            self.num_layers = checkpoint["num_layers"]

                        self.is_trained[asset] = checkpoint.get("is_trained", True)
                    else:
                        model.load_state_dict(checkpoint)
                        self.is_trained[asset] = True

                    print(f"✓ Loaded model for {asset} from {model_path}")
                except Exception as e:
                    print(f"✗ Failed to load model for {asset}: {e}")
                    self.is_trained[asset] = False
            else:
                print(f"⚠ No pre-trained model found for {asset}, using untrained model")
                self.is_trained[asset] = False

            # Set model to eval mode
            model.eval()
            self.models[asset] = model

    def update_prices(self, asset: str, prices: np.ndarray) -> None:
        """
        Update price history for an asset.

        Args:
            asset: Asset identifier
            prices: Array of historical prices
        """
        self.price_store.update(asset, prices)

    def _prepare_input(self, asset: str) -> Optional[torch.Tensor]:
        """
        Prepare input tensor for the LSTM model.

        Args:
            asset: Asset identifier

        Returns:
            Input tensor of shape (1, seq_len, 1) or None if insufficient data
        """
        returns = self.price_store.get_returns(asset)

        if len(returns) < self.sequence_length:
            return None

        # Use last sequence_length returns
        input_seq = returns[-self.sequence_length :]

        # Reshape for LSTM: (batch=1, seq_len, features=1)
        input_tensor = torch.FloatTensor(input_seq).reshape(1, self.sequence_length, 1)
        return input_tensor.to(DEVICE)

    def _predict_single_step(self, asset: str) -> Dict[str, Any]:
        """
        Predict distribution parameters for a single step.

        Args:
            asset: Asset identifier

        Returns:
            Density-compatible dictionary with distribution parameters
        """
        # Default fallback values
        default_mu = 0.0
        default_sigma = 0.01

        # Check if we have a model for this asset
        if asset not in self.models:
            return self._create_density_dict(default_mu, default_sigma)

        model = self.models[asset]
        input_tensor = self._prepare_input(asset)

        if input_tensor is None:
            # Not enough data, use empirical estimates
            stats = self.price_store.get_stats(asset)
            mu = stats.get("mean", default_mu)
            sigma = stats.get("std", default_sigma)
            return self._create_density_dict(mu, max(sigma, 1e-6))

        # Model inference
        try:
            with torch.no_grad():
                mu_tensor, sigma_tensor = model(input_tensor)
                mu = float(mu_tensor.cpu().numpy())
                sigma = float(sigma_tensor.cpu().numpy())

            # Validate outputs
            if not np.isfinite(mu):
                mu = default_mu
            if not np.isfinite(sigma) or sigma <= 0:
                sigma = default_sigma

            # If model is not trained, use empirical estimates
            if not self.is_trained.get(asset, False):
                stats = self.price_store.get_stats(asset)
                mu = stats.get("mean", mu)
                sigma = stats.get("std", sigma)

        except Exception as e:
            print(f"Prediction error for {asset}: {e}")
            stats = self.price_store.get_stats(asset)
            mu = stats.get("mean", default_mu)
            sigma = stats.get("std", default_sigma)

        return self._create_density_dict(mu, max(sigma, 1e-6))

    def _create_density_dict(self, loc: float, scale: float) -> Dict[str, Any]:
        """
        Create a density-package compatible dictionary.

        Args:
            loc: Mean of the normal distribution (mu)
            scale: Standard deviation of the normal distribution (sigma)

        Returns:
            Dictionary in density package format
        """
        return {
            "type": "builtin",
            "name": "norm",
            "params": {
                "loc": float(loc),
                "scale": float(scale),
            },
        }

    def predict(
        self,
        asset: str,
        horizon: int,
        step: int,
    ) -> List[Dict[str, Any]]:
        """
        Generate probabilistic predictions for the given asset.

        This method produces a list of probability density functions (PDFs)
        for each step within the prediction horizon. Each PDF is represented
        as a dictionary compatible with the density package.

        Args:
            asset: Asset identifier (e.g., 'BTC', 'SOL', 'ETH')
            horizon: Total prediction horizon in seconds (e.g., 86400 for 1 day)
            step: Step size in seconds for each prediction (e.g., 3600 for 1 hour)

        Returns:
            List of density dictionaries with length = horizon // step.
            Each dictionary has the format:
            {
                'type': 'builtin',
                'name': 'norm',
                'params': {'loc': mu, 'scale': sigma}
            }

        Example:
            >>> tracker = LSTMStepTracker()
            >>> tracker.update_prices("BTC", prices)
            >>> predictions = tracker.predict("BTC", horizon=86400, step=3600)
            >>> len(predictions)  # 24 predictions (one per hour)
            24
        """
        num_steps = horizon // step
        predictions = []

        # Base prediction from current state
        base_prediction = self._predict_single_step(asset)
        base_mu = base_prediction["params"]["loc"]
        base_sigma = base_prediction["params"]["scale"]

        # Generate predictions for each step
        # For multi-step forecasting, we scale uncertainty with sqrt(step_number)
        for i in range(num_steps):
            step_factor = np.sqrt(i + 1)

            # Scale sigma by step factor (uncertainty grows with horizon)
            scaled_sigma = base_sigma * step_factor

            # Mu remains the same (random walk assumption) or can be adjusted
            # For more sophisticated models, you might want to accumulate mu
            scaled_mu = base_mu * (i + 1)

            predictions.append(self._create_density_dict(scaled_mu, scaled_sigma))

        return predictions


# ============================================================================
# Factory Function for Easy Initialization
# ============================================================================


def create_tracker(
    model_dir: Optional[Union[str, Path]] = None,
    assets: Optional[List[str]] = None,
) -> LSTMStepTracker:
    """
    Factory function to create an LSTM Step Tracker.

    Args:
        model_dir: Directory containing trained model weights
        assets: List of assets to support

    Returns:
        Initialized LSTMStepTracker instance
    """
    return LSTMStepTracker(
        model_dir=model_dir,
        assets=assets or ["BTC", "SOL"],
    )


# ============================================================================
# Example Usage and Testing
# ============================================================================


if __name__ == "__main__":
    # Example usage
    print("Creating LSTM Step Tracker...")

    # Initialize tracker (models loaded here)
    tracker = LSTMStepTracker(
        model_dir="models/",
        assets=["BTC", "SOL"],
    )

    # Simulate some price data
    np.random.seed(42)
    btc_prices = 50000 + np.cumsum(np.random.randn(100) * 100)
    sol_prices = 100 + np.cumsum(np.random.randn(100) * 2)

    # Update price store
    tracker.update_prices("BTC", btc_prices)
    tracker.update_prices("SOL", sol_prices)

    # Generate predictions
    print("\n--- BTC Predictions (horizon=86400s, step=3600s) ---")
    btc_predictions = tracker.predict("BTC", horizon=86400, step=3600)
    print(f"Number of predictions: {len(btc_predictions)}")
    print(f"First prediction: {btc_predictions[0]}")
    print(f"Last prediction: {btc_predictions[-1]}")

    print("\n--- SOL Predictions (horizon=86400s, step=3600s) ---")
    sol_predictions = tracker.predict("SOL", horizon=86400, step=3600)
    print(f"Number of predictions: {len(sol_predictions)}")
    print(f"First prediction: {sol_predictions[0]}")
    print(f"Last prediction: {sol_predictions[-1]}")
