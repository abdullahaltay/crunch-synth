Raw Log Returns
    │
    ├─────────────────────────────────┐
    │                                 │
    ▼                                 ▼
CEEMDAN Decomposition            GARCH Layer
(Causal, no look-ahead)         (Raw returns)
    │                                 │
    ▼                                 ▼
6 IMFs (normalized)              Volatility (log-normalized)
    │                                 │
    └────────────┬────────────────────┘
                 │
                 ▼
    LSTM Input: [imf1, ..., imf6, volatility]
                    (7 features)
                 │
                 ▼
        Multi-Horizon Output
        (μ, σ, ν) × 24 horizons