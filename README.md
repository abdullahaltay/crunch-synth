# CrunchDAO Synth - Hybrid Forecasting System

## Architecture Overview

This system uses **two different models** optimized for different asset classes:

### 1. GARCH-LSTM Model (BTC, SOL, ETH)
Deep learning approach for crypto assets with high volatility:

```
Price History (5m resolution, 360 days)
         │
         ▼
Log Returns Calculation
         │
         ▼
Normalization (mean/std from training)
         │
         ▼
GARCH Volatility Layer
(heteroskedasticity modeling)
         │
         ▼
LSTM Network (48-step sequence)
         │
         ▼
Multi-Horizon Output Head
         │
         ▼
Student-t Distribution Parameters (μ, σ, ν)
for each forecast horizon
```

**Key Features:**
- GARCH volatility modeling for time-varying variance
- Multi-horizon forecasting (24 steps ahead)
- Student-t distribution for heavy tails
- Pre-trained models stored in `resources/`

### 2. Student-t Statistical Model (Other Assets)
Optimized CRPS-based approach for XAUT, SPYX, NVDAX, TSLAX, AAPLX, GOOGLX:

```
Price History (per asset, 5m resolution)
         │
         ▼
Rolling Mean/Std Estimation (2-day lookback)
         │
         ▼
EWMA Volatility + Regime Detection
         │
         ▼
Asset-Specific Calibration
(mean_shrinkage, sigma_multiplier, df)
         │
         ▼
Student-t Distribution Parameters
for each requested forecast step
```

**Key Features:**
- Heavy-tailed Student-t distribution
- Asset-specific degrees of freedom
- Fast calibration (no training needed)
- Real-time volatility regime adaptation

## Asset Assignment

| Model Type | Assets |
|------------|--------|
| **GARCH-LSTM** | BTC, SOL, ETH |
| **Student-t** | XAUT, SPYX, NVDAX, TSLAX, AAPLX, GOOGLX |

## Training GARCH-LSTM Models

To train or retrain models for BTC, SOL, ETH:

```bash
# Train all crypto assets (BTC, SOL, ETH)
python train_garch_lstm.py --epochs 100 --days 360

# Train specific asset
python train_garch_lstm.py --asset BTC --epochs 100 --days 360
```

**Note:** Student-t model requires no training - it calibrates automatically at runtime.

## Model Files

Trained GARCH-LSTM models are stored in `resources/`:
- `garch_lstm_BTC.pt`
- `garch_lstm_SOL.pt`
- `garch_lstm_ETH.pt`

Each model file contains:
- Model weights (GARCH + LSTM layers)
- Normalization parameters (mean, std)
- GARCH parameters (ω, α, β)
- Horizon configuration

## Performance Optimization

The system is optimized for CrunchDAO's 30-second inference timeout:

**GARCH-LSTM assets:**
- Pre-trained models loaded at initialization
- Fast GPU inference (~50ms per prediction)
- No calibration needed at runtime

**Student-t assets:**
- Minimal data collection (2-3 days)
- Reduced grid search (8 combinations vs 432)
- Cached price data
- Skip calibration on first run

## Dependencies

```
torch>=2.0.0
numpy
scipy
crunch_synth
```

## Fallback Behavior

If GARCH-LSTM models fail to load or predict:
- BTC, SOL, ETH automatically fall back to Student-t model
- Ensures robustness in production environment

## Validation / Proxy Backtest

Run offline validation for `DEFAULT_SUPPORTED_ASSETS` and export CSV + plots:

```bash
python3 backtest_validation.py --history-days 16 --eval-days 7 --out-dir artifacts/validation
```

Outputs:
- `artifacts/validation/validation_detail.csv`
- `artifacts/validation/validation_summary.csv`
- `artifacts/validation/asset_crps.png`
- `artifacts/validation/asset_crpss.png`
- `artifacts/validation/asset_horizon_ratio_heatmap.png`

Notes:
- Metric is CRPS (lower is better).
- `CRPSS = 1 - (model_crps / baseline_crps)` (higher is better).
- This is a proxy backtest on recent rolling blocks used by calibration logic.
