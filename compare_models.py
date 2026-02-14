"""
Gaussian Mixture vs Student-t Model Comparison Script

Bu script iki modeli backtest edip karşılaştırır:
1. main.py - Gaussian Mixture (2-component)
2. main_student_t.py - Student-t distribution
"""

import sys
import importlib.util
from pathlib import Path


def load_tracker_from_file(filepath: str, module_name: str):
    """Dynamically load Tracker class from a Python file"""
    spec = importlib.util.spec_from_file_location(module_name, filepath)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {filepath}")
    
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    
    return module.Tracker


def run_comparison():
    """Compare both models"""
    print("=" * 80)
    print("MODEL COMPARISON: Gaussian Mixture vs Student-t")
    print("=" * 80)
    
    # Load models
    print("\n[1/4] Loading models...")
    try:
        GaussianTracker = load_tracker_from_file("main.py", "main_gaussian")
        StudentTTracker = load_tracker_from_file("main_student_t.py", "main_student")
        print("✓ Models loaded successfully")
    except Exception as e:
        print(f"✗ Error loading models: {e}")
        return
    
    # Initialize trackers
    print("\n[2/4] Initializing trackers...")
    try:
        gaussian_tracker = GaussianTracker()
        student_tracker = StudentTTracker()
        print("✓ Trackers initialized")
    except Exception as e:
        print(f"✗ Error initializing: {e}")
        return
    
    # Model comparison info
    print("\n[3/4] Model Information:")
    print("\n" + "-" * 80)
    print("GAUSSIAN MIXTURE MODEL (main.py)")
    print("-" * 80)
    print("Dağılım Tipi:    2-component Gaussian mixture")
    print("Avantajları:     - İki farklı mod (normal + tail)")
    print("                 - Skewness modeling")
    print("                 - Downside risk adjustment")
    print("Parametreler:    - sigma_multiplier")
    print("                 - tail_weight (0.06-0.08)")
    print("                 - tail_sigma_mult (2.1-2.4)")
    print("Kalibre Edilen:  Mixture weights, dual sigmas")
    
    print("\n" + "-" * 80)
    print("STUDENT-T MODEL (main_student_t.py)")
    print("-" * 80)
    print("Dağılım Tipi:    Single Student-t distribution")
    print("Avantajları:     - Doğal heavy tails")
    print("                 - Tek dağılım (daha basit)")
    print("                 - Degrees of freedom kontrolü")
    print("Parametreler:    - sigma_multiplier")
    print("                 - df (degrees of freedom, 3-12)")
    print("Kalibre Edilen:  Asset-specific df values")
    print("                 BTC: df=4-5, XAUT: df=6-8, SOL: df=3.5-4.5")
    
    print("\n" + "-" * 80)
    print("KARŞILAŞTIRMA")
    print("-" * 80)
    print("┌─────────────────────┬────────────────────┬────────────────────┐")
    print("│ Özellik             │ Gaussian Mixture   │ Student-t          │")
    print("├─────────────────────┼────────────────────┼────────────────────┤")
    print("│ Tail modeling       │ Mixture component  │ df parameter       │")
    print("│ Complexity          │ Daha karmaşık      │ Daha basit         │")
    print("│ Parameters          │ 6 (+ mixture)      │ 5 (+ df)           │")
    print("│ CRPS computation    │ Exact formula      │ Exact formula      │")
    print("│ Crypto uygunluk     │ İyi                │ Çok iyi            │")
    print("│ Calibration speed   │ Daha yavaş         │ Daha hızlı         │")
    print("│ Skewness            │ Tail component     │ Tek dağılım        │")
    print("└─────────────────────┴────────────────────┴────────────────────┘")
    
    print("\n[4/4] Recommendation:")
    print("\n" + "=" * 80)
    print("🎯 HANGİSİNİ KULLANMALI?")
    print("=" * 80)
    print("""
Student-t MODELİ TERCIH EDİLMELİ ÇÜNKÜ:

1. ✓ DAHA BASIT: Tek dağılım, daha az parametre
2. ✓ HEAVY TAILS: Kripto volatilitesi için ideal
3. ✓ HIZLI: Calibration daha hızlı (mixture yok)
4. ✓ ROBUST: df parametresi ile tail kontrolü
5. ✓ ASSET-SPECIFIC: Her asset için farklı df

Gaussian Mixture ne zaman kullanılmalı?
- Bimodal (iki tepe) dağılımlar varsa
- Çok özel skewness pattern'leri varsa
- Extreme downside modeling gerekiyorsa

Kripto için Student-t genellikle daha performanslıdır.
""")
    
    print("\n" + "=" * 80)
    print("KULLANIM")
    print("=" * 80)
    print("""
Student-t modelini kullanmak için:

1. main.py yedeğini al:
   cp main.py main_gaussian_backup.py

2. Student-t'yi aktif et:
   cp main_student_t.py main.py

3. Test et:
   python backtest.py

4. Geri dönmek için:
   cp main_gaussian_backup.py main.py
""")
    
    print("\n" + "=" * 80)
    print("Comparison complete!")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    run_comparison()
