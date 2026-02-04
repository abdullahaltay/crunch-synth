IMFs (6) + Volatility (1)
         │
         ▼
    LSTM (all outputs)
         │
         ▼
 Temporal Self-Attention ◄─── "hangi timestep önemli?"
         │
         ├─────────────────────┐
         ▼                     ▼
    Mean Pooling          Residual Proj
         │                     │
         └─────── + ───────────┘
                 │
                 ▼
            LayerNorm
                 │
                 ▼
         Output Heads (μ, σ, ν)