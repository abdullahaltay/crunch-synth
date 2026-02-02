# CrunchDAO Synth Competition - LSTM Tracker Submission

## Submission Format

This repository contains a CrunchDAO-compliant submission for the Synth competition using an LSTM-based tracker.

### Folder Structure (for CrunchDAO)

```
.
├── data/
│   ├── X_test.parquet       # Test features (provided by CrunchDAO)
│   ├── X_train.parquet      # Training features (provided by CrunchDAO)
│   └── y_train.parquet      # Training targets (provided by CrunchDAO)
├── main.py                  # Main submission file with train() and infer()
├── requirements.txt         # Python dependencies
└── resources/
    └── model.pt             # Trained model (generated during training)
```

### How to Submit

1. **Via CrunchDAO Platform:**
   - Create a folder with the structure above
   - Upload all files to: https://hub.crunchdao.com/competitions/synth/submit
   - Platform will:
     1. Run `train()` on X_train, y_train → save to resources/
     2. Run `infer()` on X_test using saved models → get predictions

2. **Via Notebook (Alternative):**
   - Use `notebooks/02-lstmtracker-infer.ipynb` 
   - Submit directly at: https://hub.crunchdao.com/competitions/synth/submit/notebook

### Code Interface

The submission implements the required CrunchDAO interface:

```python
def train(
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
    model_directory_path: str,
) -> None:
    """Train LSTM models and save to model_directory_path"""
    ...

def infer(
    X_test: pd.DataFrame,
    model_directory_path: str,
) -> pd.DataFrame:
    """Load models and make predictions"""
    ...
```

### Model Architecture

- **Type:** LSTM (Long Short-Term Memory)
- **Input:** Historical price returns (sequences of 48 steps)
- **Output:** Distribution parameters (mu, sigma) for predicted returns
- **Features:**
  - Multi-layer LSTM (default: 2 layers)
  - Hidden size: 64 units
  - Dropout: 0.2 for regularization
  - Per-asset models (separate for BTC, SOL, etc.)

### Training

The model is trained on historical price data to predict future return distributions. Key steps:

1. Calculate returns from prices
2. Create sequences of length 48
3. Train LSTM to predict mean (mu) and standard deviation (sigma) of future returns
4. Save trained models to `model_directory_path`

### Inference

For inference:

1. Load pre-trained models from disk
2. Get recent price history (last 48 returns)
3. Predict return distribution parameters (mu, sigma)
4. Return predictions as a DataFrame

### Configuration

Hyperparameters can be adjusted in the tracker initialization:

- `sequence_length`: Number of past returns to use (default: 48)
- `hidden_size`: LSTM hidden dimension (default: 64)
- `num_layers`: Number of LSTM layers (default: 2)

### Dependencies

- torch >= 2.0.0
- pandas >= 1.5.0
- numpy >= 1.20.0

All packages are whitelisted on CrunchDAO.

## Training & Inference Pipeline

CrunchDAO will:

1. **Training Phase:**
   ```python
   train(X_train, y_train, model_directory_path='resources/')
   ```
   - Trains LSTM models on historical data
   - Saves trained models to `resources/model.pt`
   - Learns return distributions per asset

2. **Inference Phase:**
   ```python
   predictions = infer(X_test, model_directory_path='resources/')
   ```
   - Loads pre-trained models from `resources/`
   - Makes predictions on test data
   - Returns DataFrame with `prediction` column

## Notes

- Models are stored in PyTorch format (.pt files)
- Predictions include both point estimates (mu) and uncertainty (sigma)
- Fallback to empirical statistics if models are not trained
- GPU acceleration is used if available
