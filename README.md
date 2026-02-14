GaussianStepTracker (No LSTM)

Price History (per asset, 5m resolution)
         │
         ▼
Rolling Mean/Std Estimation (3-day lookback)
         │
         ▼
Global Calibration Search
(mean_shrinkage, sigma_multiplier, horizon_slope)
         │
         ▼
Objective: Minimize 7-day Rolling Average CRPS
across all assets and horizon settings
         │
         ▼
Output: Gaussian Mixture (single component)
for each requested forecast step
