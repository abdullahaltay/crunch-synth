# Kaggle'da GARCH-LSTM Model Training

Bu rehber, Kaggle notebook ortamında BTC, SOL ve ETH için GARCH-LSTM modellerini nasıl train edeceğinizi gösterir.

## 🚀 Hızlı Başlangıç

### 1. Kaggle Notebook Oluştur

1. [Kaggle.com](https://www.kaggle.com) 'a git
2. "Code" → "New Notebook" tıkla
3. **Accelerator:** GPU T4 x2 seç (Settings'den)
4. **Internet:** ON olduğundan emin ol (API için gerekli)

### 2. Script'i Upload Et

Kaggle notebook'un sağ tarafındaki "File" bölümünden:
```
Add or Upload Data → Upload Files → train_kaggle.py
```

### 3. Dependency'leri Kur

Notebook'ta yeni bir cell oluştur ve çalıştır:

```python
!pip install -q crunch-synth torch scipy
```

**Not:** `crunch-synth` paketi CrunchDAO'nun resmi veri API'sini içerir.

### 4. Training'i Başlat

Yeni bir cell'de:

```python
# Tüm assetler için (BTC, SOL, ETH)
!python train_kaggle.py --epochs 100 --days 360

# Tek bir asset için
!python train_kaggle.py --asset BTC --epochs 100 --days 360
```

### 5. Model Ağırlıklarını İndir

Training bittikten sonra:

1. Sağ taraftaki "Output" bölümünden `resources/` klasörünü bul
2. Şu dosyaları indir:
   - `garch_lstm_BTC.pt`
   - `garch_lstm_SOL.pt`
   - `garch_lstm_ETH.pt`

**Alternatif:** Notebook'ta son cell'de:

```python
# ZIP olarak indir
!zip -r models.zip resources/
```

Sonra Output'tan `models.zip`'i indir.

---

## ⚙️ Training Parametreleri

### Komut Satırı Argümanları

```bash
python train_kaggle.py [OPTIONS]
```

| Argüman | Tip | Default | Açıklama |
|---------|-----|---------|----------|
| `--epochs` | int | 100 | Training epoch sayısı |
| `--days` | int | 360 | Kaç günlük veri kullanılacağı |
| `--asset` | str | None | Tek bir asset train etmek için (BTC/SOL/ETH) |

### Örnekler

```bash
# Hızlı test (50 epoch)
!python train_kaggle.py --epochs 50 --days 180

# Uzun training (200 epoch, daha fazla data)
!python train_kaggle.py --epochs 200 --days 720

# Sadece Bitcoin
!python train_kaggle.py --asset BTC --epochs 150
```

---

## 🏗️ Model Mimarisi

Training script şu özellikleri içerir:

### 1. **GARCH(1,1) Volatility Layer**
```python
σ²_t = ω + α·r²_{t-1} + β·σ²_{t-1}
```
- Heteroskedasticity (değişken volatilite) modellemesi
- GPU-accelerated PyTorch implementasyonu

### 2. **CEEMDAN Decomposition** (Optional)
- 6 Intrinsic Mode Function (IMF) ekstraksiyonu
- Signal-to-noise separation
- High-frequency vs low-frequency pattern ayrımı

### 3. **Kalman Filter** (State Space Model)
- Smooth derivative estimation (velocity, acceleration)
- Noise filtreleme
- **State vector:** `[value, velocity, acceleration]`
- **Prediction:** `x_k = F @ x_{k-1} + w`
- **Update:** `x̂_k = x̂_{k|k-1} + K_k @ (z_k - H @ x̂_{k|k-1})`

### 4. **LSTM Network**
- **Input features:** 13 (CEEMDAN enabled) veya 8 (CEEMDAN disabled)
  - 6 IMFs (CEEMDAN)
  - 1 GARCH volatility
  - 4 Kalman derivatives (normalized + raw velocity/acceleration)
  - 2 Raw derivatives
- **Hidden size:** 64
- **Layers:** 2
- **Dropout:** 0.2

### 5. **Multi-Horizon Student-t Output**
- **48 horizon** (4 saat) tahmin
- Her horizon için: `(μ, σ, ν)`
- Student-t heavy tails → extreme event handling

---

## 📊 Training Progress

Training sırasında göreceksiniz:

```
============================================================
Training GARCH-LSTM for BTC
Device: cuda, Horizons: 48, Seq Length: 48
============================================================
✓ Fetched 103680 prices for BTC (360 days)
  Applying CEEMDAN with 6 IMFs...
  Created 50000 CEEMDAN sequences

Epoch  10/100 | Val CRPS: 0.8234 | ES: 0/30
Epoch  20/100 | Val CRPS: 0.7891 | ES: 0/30
Epoch  30/100 | Val CRPS: 0.7654* | ES: 0/30
...
Early stopping at epoch 65
✓ Saved to resources/garch_lstm_BTC.pt (CRPS: 0.7423)
```

### Metrikler:
- **Val CRPS:** Continuous Ranked Probability Score (düşük = iyi)
- **ES:** Early Stopping counter (30 epoch improvement yok → dur)

---

## 🔧 Troubleshooting

### 1. **"CUDA out of memory"**

**Çözüm:** Batch size'ı azalt (script içinde satır 531):

```python
batch_size: int = 512,  # 1024'ten 512'ye düşür
```

### 2. **"pricedb not available"**

**Çözüm:** crunch-synth kurulumunu kontrol et:

```python
!pip install --upgrade crunch-synth
```

### 3. **"Not enough data"**

**Çözüm:** Daha fazla gün kullan:

```bash
!python train_kaggle.py --days 720
```

### 4. **Training çok yavaş**

**Çözüm:**
1. GPU aktif olduğundan emin ol (Settings → Accelerator → GPU T4 x2)
2. Epoch sayısını azalt: `--epochs 50`
3. CEEMDAN'ı devre dışı bırak (script içinde `use_ceemdan=False`)

---

## 💾 Modelleri Projeye Ekle

İndirdiğin model dosyalarını local projeye kopyala:

```bash
# Linux/Mac
cp ~/Downloads/garch_lstm_*.pt ./resources/

# Windows
copy %USERPROFILE%\Downloads\garch_lstm_*.pt resources\
```

Sonra `main.py` otomatik olarak bu modelleri yükleyecek:

```python
# main.py'de otomatik yüklenir
self._load_garch_models()  # BTC, SOL, ETH için
```

---

## 📈 Performans Beklentileri

Kaggle GPU T4 x2 ile:

| Asset | Data | Epochs | Training Time | Val CRPS |
|-------|------|--------|---------------|----------|
| BTC | 360 days | 100 | ~15-20 min | ~0.74 |
| SOL | 360 days | 100 | ~15-20 min | ~0.82 |
| ETH | 360 days | 100 | ~15-20 min | ~0.76 |

**Toplam:** ~1 saat (3 asset için)

---

## 🎯 Best Practices

### 1. **Veri Miktarı**
- **Minimum:** 180 gün (test için)
- **Önerilen:** 360 gün (production)
- **Optimal:** 720 gün (maximum generalization)

### 2. **Epoch Sayısı**
- Early stopping var, fazla epoch zarar vermez
- Val CRPS 30 epoch improve etmezse otomatik durur
- Önerilen: `--epochs 150`

### 3. **Validation**
Training sonrası modeli test et:

```python
import torch

# Model yükle
checkpoint = torch.load('resources/garch_lstm_BTC.pt')
print(f"Val CRPS: {checkpoint.get('best_val_crps', 'N/A')}")
print(f"GARCH params: α={checkpoint['garch_alpha']:.4f}, β={checkpoint['garch_beta']:.4f}")
```

---

## 📝 Script İçeriği

`train_kaggle.py` standalone bir script'tir ve şunları içerir:

1. **CEEMDAN Implementation** - GPU accelerated
2. **Kalman Filter** - State Space Model
3. **GARCH Layer** - Learnable volatility
4. **LSTM Model** - Multi-horizon forecasting
5. **Training Loop** - Early stopping, LR scheduling
6. **CRPS Metric** - Student-t distribution
7. **CrunchDAO API** - Automatic data fetching

**Toplam:** ~700 satır, hiçbir dış dependency yok (main.py'den bağımsız)

---

## ❓ SSS

**Q: Neden sadece BTC, SOL, ETH?**  
A: Diğer assetler (XAUT, SPYX, vb.) Student-t model kullanıyor, training gerektirmiyor.

**Q: CEEMDAN kapatabilir miyim?**  
A: Evet, script içinde `use_ceemdan=False` yap. Training 2x hızlanır ama accuracy azalır.

**Q: Kalman Filter nedir?**  
A: State Space Model ile optimal derivative (velocity/acceleration) tahmini. QuantStart makalesine uygun implementasyon.

**Q: GPU olmadan çalışır mı?**  
A: Evet ama çok yavaş (~10x). Kaggle GPU kullanmanız şiddetle önerilir.

---

## 🔗 Kaynaklar

- [CrunchDAO Synth Docs](https://docs.crunchdao.com/)
- [Kalman Filter (QuantStart)](https://www.quantstart.com/articles/State-Space-Models-and-the-Kalman-Filter/)
- [GARCH Models](https://en.wikipedia.org/wiki/Autoregressive_conditional_heteroskedasticity)
- [CEEMDAN](https://en.wikipedia.org/wiki/Hilbert%E2%80%93Huang_transform)

---

**🎉 Hazırsın! Kaggle'da modellerini train et ve yarışmada kullan!**
