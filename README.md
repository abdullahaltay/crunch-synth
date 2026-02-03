# Kaggle Template

Directory structure
```
├── data
│   ├── processed      <- Final, canonical datasets for modeling.
│   ├── raw            <- Original, immutable data dump.
│   └── submission     <- Final submission files for the Kaggle competition.
├── logs               <- Logs for tracking model training, evaluation, or errors.
├── models             <- Serialized models, model predictions, or model summaries.
├── notebooks          <- Jupyter notebooks for exploration, EDA, or prototyping.
├── reports            <- Generated analysis (HTML, PDF, LaTeX, etc.).
│   └── figures        <- Graphics and figures used in reporting.
├── src                <- Source code for this project.
│   ├── __init__.py
│   ├── config.py               <- Store useful variables and configurations.
│   ├── predict.py              <- Model inference code.
│   ├── prepare_data.py         <- Feature engineering and data preparation.
│   └── train.py                <- Model training code.
├── LICENSE            <- License file (e.g., MIT, Apache 2.0).
├── README.md          <- Project overview and instructions for developers.
└── requirements.txt   <- Requirements file for reproducing the environment.
```

modeli eğitirken Gaussian Negative Log-Likelihood (NLL) kullanmalısın
to(DEVICE) her çağrıda	Sadece init anında (Hız için)
Modelini her step için ayrı tahmin yapacak şekilde (Multi-horizon forecasting) eğitmek veya GARCH kullanarak bu ölçeklendirmeyi dinamik hale getirmek CRPS skorunu ciddi oranda iyileştirir.

Girdi (Input): Modelini eğitirken verileri Log Return olarak besle. Böylece XAUT ve BTC model için "aynı ölçekte" görünür.

Tahmin (Inference): Modelin bir log getiri (μlog​) ve standart sapma (σlog​) tahmin etsin.

Dönüştürme (Output): Yarışmaya göndermeden önce bu değerleri mutlak getiriye geri çevir:

    \mu_{abs} = P_{t-k} \left( e^{\mu_L + \frac{\sigma_L^2}{2}} - 1 \right)​

    \sigma_{abs} = P_{t-k} \cdot e^{\mu_L + \frac{\sigma_L^2}{2}} \cdot \sqrt{e^{\sigma_L^2} - 1}
    
    L = \ln\left(\frac{P_t}{P_{t-k}}\right) \sim \mathcal{N}(\mu_L, \sigma_L^2)​
