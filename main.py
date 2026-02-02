"""
CrunchDAO Synth Competition - LSTM Mixture Density Network Tracker

This module implements the required TrackerBase interface for the CrunchDAO
Synth competition on Bittensor subnet for probabilistic forecasting.

Features:
- Inherits from crunch_synth.TrackerBase
- Model weights loaded in __init__ for fast inference (<40s requirement)
- Predicts incremental returns with Gaussian distribution
- Output compatible with density_pdf specification
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

# CrunchDAO Synth imports
from crunch_synth import TrackerBase

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Default model directory
DEFAULT_MODEL_DIR = Path(__file__).parent / "resources"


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
        lstm_out, (h_n, c_n) = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]

        mu = self.fc_mu(last_hidden)
        log_sigma = self.fc_log_sigma(last_hidden)

        # Ensure sigma is positive
        sigma = torch.nn.functional.softplus(log_sigma) + 1e-6

        return mu.squeeze(-1), sigma.squeeze(-1)


# ============================================================================
# LSTM Step Tracker - Main Implementation
# ============================================================================


class LSTMStepTracker(TrackerBase):
    """
    LSTM-based Mixture Density Network Tracker for CrunchDAO Synth Competition.

    This tracker uses an LSTM network to predict the parameters of a Gaussian
    distribution for incremental returns. The output is formatted according to
    the density_pdf specification.

    Key Features:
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
        """
        super().__init__()

        self.model_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
        self.sequence_length = sequence_length
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Resolution for price data (5 minutes = 300 seconds)
        self.resolution = 5 * 60

        # Initialize model storage
        self.models: Dict[str, LSTMDistributionModel] = {}
        self.is_trained: Dict[str, bool] = {}

        # Supported assets
        self.supported_assets = ["BTC", "SOL", "ETH", "XAUT", "SPYX", "NVDAX", "TSLAX", "AAPLX", "GOOGLX"]

        # Load models at initialization (critical for 40s limit)
        self._load_models()

    def _load_models(self) -> None:
        """
        Load pre-trained models from disk.

        This is called during __init__ to ensure models are ready
        for fast inference.
        """
        for asset in self.supported_assets:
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
                        self.is_trained[asset] = checkpoint.get("is_trained", True)
                    else:
                        model.load_state_dict(checkpoint)
                        self.is_trained[asset] = True

                    print(f"✓ Loaded model for {asset} from {model_path}")
                except Exception as e:
                    print(f"✗ Failed to load model for {asset}: {e}")
                    self.is_trained[asset] = False
            else:
                self.is_trained[asset] = False

            # Set model to eval mode
            model.eval()
            self.models[asset] = model

    def predict(self, asset: str, horizon: int, step: int) -> List[Dict[str, Any]]:
        """
        Produce a sequence of incremental return distributions for a single
        (asset, horizon, step) configuration.

        This method is called automatically by TrackerBase.predict_all()
        for each step resolution requested by the game.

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
                        "name": "norm",
                        "params": {"loc": mu, "scale": sigma}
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

        # Compute historical incremental returns (price differences)
        returns = np.diff(past_prices)

        if len(returns) == 0:
            return []

        # Estimate drift (mean return) and volatility (std dev of returns)
        mu = float(np.mean(returns))
        sigma = float(np.std(returns))

        if sigma <= 0:
            sigma = 1e-6

        # Try LSTM prediction if model is trained and enough data available
        lstm_mu, lstm_sigma = self._predict_with_lstm(asset, returns)

        if lstm_mu is not None and lstm_sigma is not None:
            # Use LSTM predictions
            mu = lstm_mu
            sigma = lstm_sigma

        # Number of prediction segments
        num_segments = horizon // step

        # Construct one predictive distribution per future time step.
        # Each distribution models the incremental return over a `step`-second interval.
        #
        # IMPORTANT:
        # - The returned objects must strictly follow the density_pdf specification.
        # - Each entry corresponds to the return between t + (k−1)·step and t + k·step.
        #
        # We use a single-component Gaussian mixture:
        #   r_{t,k} ~ N( (step / resolution) · μ , sqrt(step / resolution) · σ )
        #
        # where μ and σ are estimated from historical returns or LSTM predictions.

        distributions = []
        for k in range(1, num_segments + 1):
            # Scale parameters for the step size
            scale_factor = step / self.resolution
            scaled_mu = scale_factor * mu
            scaled_sigma = np.sqrt(scale_factor) * sigma

            distributions.append(
                {
                    "step": k * step,
                    "type": "mixture",
                    "components": [
                        {
                            "density": {
                                "type": "builtin",
                                "name": "norm",
                                "params": {"loc": float(scaled_mu), "scale": float(max(scaled_sigma, 1e-6))},
                            },
                            "weight": 1,
                        }
                    ],
                }
            )

        return distributions

    def _predict_with_lstm(self, asset: str, returns: np.ndarray) -> tuple:
        """
        Use LSTM model to predict distribution parameters.

        Args:
            asset: Asset identifier
            returns: Array of historical returns

        Returns:
            Tuple of (mu, sigma) or (None, None) if prediction fails
        """
        # Check if we have a trained model for this asset
        if asset not in self.models or not self.is_trained.get(asset, False):
            return None, None

        # Check if we have enough data
        if len(returns) < self.sequence_length:
            return None, None

        model = self.models[asset]

        # Prepare input sequence
        input_seq = returns[-self.sequence_length :]
        input_tensor = torch.FloatTensor(input_seq).reshape(1, self.sequence_length, 1).to(DEVICE)

        try:
            with torch.no_grad():
                mu_tensor, sigma_tensor = model(input_tensor)
                mu = float(mu_tensor.cpu().numpy())
                sigma = float(sigma_tensor.cpu().numpy())

            # Validate outputs
            if not np.isfinite(mu) or not np.isfinite(sigma) or sigma <= 0:
                return None, None

            return mu, sigma

        except Exception as e:
            print(f"LSTM prediction error for {asset}: {e}")
            return None, None


# ============================================================================
# Fallback Gaussian Tracker (Simple Baseline)
# ============================================================================


class GaussianStepTracker(TrackerBase):
    """
    A simple baseline tracker that models future incremental returns as Gaussian-distributed.

    For each forecast step, the tracker returns a normal distribution:
        r_{t,step} ~ N(a · mu, √a · sigma)
    where:
        - mu = mean historical return
        - sigma = std historical return
        - a = (step / 300) represents the ratio of the forecast step to 5-minute interval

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

        # Compute historical incremental returns
        returns = np.diff(past_prices)

        # Estimate drift and volatility
        mu = float(np.mean(returns))
        sigma = float(np.std(returns))

        if sigma <= 0:
            return []

        num_segments = horizon // step

        distributions = []
        for k in range(1, num_segments + 1):
            scale_factor = step / self.resolution
            scaled_mu = float(scale_factor * mu)
            scaled_sigma = float(np.sqrt(scale_factor) * sigma)

            distributions.append(
                {
                    "step": k * step,
                    "type": "mixture",
                    "components": [
                        {
                            "density": {
                                "type": "builtin",
                                "name": "norm",
                                "params": {"loc": scaled_mu, "scale": max(scaled_sigma, 1e-6)},
                            },
                            "weight": 1,
                        }
                    ],
                }
            )

        return distributions
