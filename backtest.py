#!/usr/bin/env python3
"""
Backtest utility for Synth GaussianStepTracker.

Usage:
  python3 backtest.py --refresh --device cuda --ultra
"""

import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm.auto import tqdm

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAS_MPL = True
except Exception:  # pragma: no cover
    HAS_MPL = False
    plt = None

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

from main import HORIZON_ROUND_WEIGHT, GaussianStepTracker, ROUND_STEPS, _mixture_crps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backtest GaussianStepTracker with 7-day CRPS objective")
    parser.add_argument("--refresh", action="store_true", help="Force calibration refresh before scoring")
    parser.add_argument("--plot-dir", type=str, default="backtest_reports", help="Directory to save backtest plots")
    parser.add_argument("--history-days", type=int, default=None, help="Override tracker.history_days")
    parser.add_argument("--eval-days", type=int, default=None, help="Override tracker.eval_days")
    parser.add_argument("--long-windows", type=str, default="", help="Comma-separated eval windows (days), e.g. 7,14,30")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Scoring device in backtest.py. main.py stays CPU-only.",
    )
    parser.add_argument("--ultra", action="store_true", help="Run ultra diagnostics")
    parser.add_argument("--bootstrap-iters", type=int, default=400, help="Bootstrap iterations for weighted CRPSS CI")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--parallel-windows", action="store_true", help="Run long-window validations in parallel")
    parser.add_argument("--max-workers", type=int, default=4, help="Max worker processes for --parallel-windows")
    return parser.parse_args()


def _resolve_device(device_arg: str) -> str:
    if device_arg == "cpu":
        return "cpu"
    if device_arg == "cuda":
        return "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
    if torch is not None and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _torch_mixture_crps_mean(
    mu: np.ndarray,
    sigma: np.ndarray,
    tail_mu: np.ndarray,
    tail_sigma: np.ndarray,
    w_tail: float,
    y: np.ndarray,
    device: str,
) -> float:
    if torch is None or device != "cuda":
        return float(np.mean(_mixture_crps(mu, sigma, tail_mu, tail_sigma, w_tail, y)))

    dt = torch.float32
    d = torch.device("cuda")
    y_t = torch.as_tensor(y, dtype=dt, device=d)
    mu_t = torch.as_tensor(mu, dtype=dt, device=d)
    s1 = torch.clamp(torch.as_tensor(sigma, dtype=dt, device=d), min=1e-12)
    mu2_t = torch.as_tensor(tail_mu, dtype=dt, device=d)
    s2 = torch.clamp(torch.as_tensor(tail_sigma, dtype=dt, device=d), min=1e-12)

    w2 = float(np.clip(w_tail, 1e-4, 0.45))
    w1 = 1.0 - w2

    sqrt2 = torch.tensor(2.0, dtype=dt, device=d).sqrt()
    sqrt_2pi = torch.tensor(2.0 * np.pi, dtype=dt, device=d).sqrt()

    def aux(delta: torch.Tensor, sig: torch.Tensor) -> torch.Tensor:
        z = delta / sig
        phi = torch.exp(-0.5 * z * z) / sqrt_2pi
        Phi = 0.5 * (1.0 + torch.erf(z / sqrt2))
        return 2.0 * sig * phi + delta * (2.0 * Phi - 1.0)

    a1 = aux(y_t - mu_t, s1)
    a2 = aux(y_t - mu2_t, s2)
    term_expectation = w1 * a1 + w2 * a2

    a11 = aux(mu_t - mu_t, sqrt2 * s1)
    a22 = aux(mu2_t - mu2_t, sqrt2 * s2)
    a12 = aux(mu_t - mu2_t, torch.sqrt(s1 * s1 + s2 * s2))

    term_pair = 0.5 * (w1 * w1 * a11 + 2.0 * w1 * w2 * a12 + w2 * w2 * a22)
    crps = term_expectation - term_pair
    return float(crps.mean().item())


def evaluate_model(
    tracker: GaussianStepTracker,
    device: str,
    show_progress: bool = False,
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    blocks = tracker._latest_blocks
    if not blocks:
        return {}, []

    by_horizon: Dict[str, List[float]] = defaultdict(list)
    by_asset: Dict[str, List[float]] = defaultdict(list)
    by_asset_baseline: Dict[str, List[float]] = defaultdict(list)

    overall: List[float] = []
    overall_baseline: List[float] = []
    weighted_overall: List[float] = []
    weighted_overall_baseline: List[float] = []
    weight_total = 0.0

    detailed: List[Dict[str, float]] = []

    block_iter = tqdm(blocks, desc="Scoring blocks", unit="block", disable=not show_progress)
    for block in block_iter:
        params = tracker.params_by_step[block.horizon_key][block.step]
        sigma_mult = tracker.asset_step_sigma.get(block.asset, {}).get(block.horizon_key, {}).get(block.step, 1.0)
        sigma_mult *= tracker.step_sigma_repair.get(block.horizon_key, {}).get(block.step, 1.0)

        tail_mult = tracker.asset_step_tail_weight.get(block.asset, {}).get(block.horizon_key, {}).get(block.step, 1.0)
        tail_mult *= tracker.step_tail_repair.get(block.horizon_key, {}).get(block.step, 1.0)

        mu, sigma, tail_mu, tail_sigma, w_tail = tracker._predict_arrays(
            params=params,
            block=block,
            sigma_asset_mult=sigma_mult,
            tail_weight_mult=tail_mult,
        )
        score = _torch_mixture_crps_mean(mu, sigma, tail_mu, tail_sigma, w_tail, block.y, device=device)

        mu_b = np.zeros_like(block.y)
        sigma_b = np.maximum(block.sigma_ref, 1e-6)
        tail_sigma_b = np.maximum(2.5 * sigma_b, 1e-6)
        score_b = _torch_mixture_crps_mean(mu_b, sigma_b, mu_b, tail_sigma_b, 0.05, block.y, device=device)

        w = HORIZON_ROUND_WEIGHT.get(block.horizon_key, 1.0)
        overall.append(score)
        overall_baseline.append(score_b)
        weighted_overall.append(w * score)
        weighted_overall_baseline.append(w * score_b)
        weight_total += w

        by_horizon[block.horizon_key].append(score)
        by_horizon[f"{block.horizon_key}:baseline"].append(score_b)
        by_asset[block.asset].append(score)
        by_asset_baseline[block.asset].append(score_b)

        detailed.append(
            {
                "asset": block.asset,
                "horizon": block.horizon_key,
                "step": float(block.step),
                "n": float(len(block.y)),
                "weight": float(w),
                "model_crps": float(score),
                "baseline_crps": float(score_b),
                "crpss": float(1.0 - (score / score_b)) if score_b > 0 else float("nan"),
            }
        )

    overall_mean = float(np.mean(overall))
    baseline_mean = float(np.mean(overall_baseline))
    overall_crpss = float(1.0 - (overall_mean / baseline_mean)) if baseline_mean > 0 else float("nan")

    weighted_mean = float(np.sum(weighted_overall) / max(weight_total, 1e-12))
    weighted_baseline_mean = float(np.sum(weighted_overall_baseline) / max(weight_total, 1e-12))
    weighted_crpss = float(1.0 - (weighted_mean / weighted_baseline_mean)) if weighted_baseline_mean > 0 else float("nan")

    h1 = float(np.mean(by_horizon.get("1h", [np.nan])))
    h1b = float(np.mean(by_horizon.get("1h:baseline", [np.nan])))
    h24 = float(np.mean(by_horizon.get("24h", [np.nan])))
    h24b = float(np.mean(by_horizon.get("24h:baseline", [np.nan])))

    result: Dict[str, float] = {
        "overall": overall_mean,
        "overall_baseline": baseline_mean,
        "overall_crpss": overall_crpss,
        "overall_weighted": weighted_mean,
        "overall_weighted_baseline": weighted_baseline_mean,
        "overall_weighted_crpss": weighted_crpss,
        "1h": h1,
        "1h_baseline": h1b,
        "1h_crpss": float(1.0 - (h1 / h1b)) if np.isfinite(h1) and np.isfinite(h1b) and h1b > 0 else float("nan"),
        "24h": h24,
        "24h_baseline": h24b,
        "24h_crpss": float(1.0 - (h24 / h24b)) if np.isfinite(h24) and np.isfinite(h24b) and h24b > 0 else float("nan"),
    }

    for asset, values in sorted(by_asset.items()):
        m = float(np.mean(values))
        bvals = by_asset_baseline.get(asset, [])
        b = float(np.mean(bvals)) if bvals else float("nan")
        result[f"asset:{asset}"] = m
        result[f"asset:{asset}:baseline"] = b
        result[f"asset:{asset}:crpss"] = float(1.0 - (m / b)) if np.isfinite(m) and np.isfinite(b) and b > 0 else float("nan")

    return result, detailed


def fmt(v: float) -> str:
    if not np.isfinite(v):
        return "nan"
    return f"{v:.8f}"


def _bootstrap_weighted_crpss(
    rows: List[Dict[str, float]],
    iters: int,
    seed: int,
    device: str,
    show_progress: bool = False,
) -> Tuple[float, float, float]:
    if not rows:
        return float("nan"), float("nan"), float("nan")

    vals = np.array([(r["model_crps"], r["baseline_crps"], r["weight"]) for r in rows], dtype=np.float64)
    n = len(vals)

    if torch is not None and device == "cuda":
        v = torch.as_tensor(vals, dtype=torch.float32, device="cuda")
        g = torch.Generator(device="cuda")
        g.manual_seed(seed)
        idx = torch.randint(0, n, (iters, n), generator=g, device="cuda")
        sub = v[idx]
        w = sub[:, :, 2]
        m = torch.sum(w * sub[:, :, 0], dim=1) / torch.clamp(torch.sum(w, dim=1), min=1e-12)
        b = torch.sum(w * sub[:, :, 1], dim=1) / torch.clamp(torch.sum(w, dim=1), min=1e-12)
        samples = 1.0 - (m / torch.clamp(b, min=1e-12))
        s = samples.detach().cpu().numpy()
        return float(np.mean(s)), float(np.percentile(s, 5)), float(np.percentile(s, 95))

    rng = np.random.default_rng(seed)
    samples = np.empty(iters, dtype=np.float64)
    iter_range = tqdm(range(iters), desc="Bootstrap", unit="iter", disable=not show_progress)
    for i in iter_range:
        idx = rng.integers(0, n, size=n)
        sub = vals[idx]
        w = sub[:, 2]
        m = np.sum(w * sub[:, 0]) / max(np.sum(w), 1e-12)
        b = np.sum(w * sub[:, 1]) / max(np.sum(w), 1e-12)
        samples[i] = 1.0 - (m / max(b, 1e-12))
    return float(np.mean(samples)), float(np.percentile(samples, 5)), float(np.percentile(samples, 95))


def _write_detailed_csv(rows: List[Dict[str, float]], out_dir: Path) -> None:
    if not rows:
        return
    p = out_dir / "detailed_scores.csv"
    fields = ["asset", "horizon", "step", "n", "weight", "model_crps", "baseline_crps", "crpss"]
    with p.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _group_mean(rows: List[Dict[str, float]], keys: Tuple[str, ...]) -> Dict[Tuple[str, ...], Dict[str, float]]:
    buckets: Dict[Tuple[str, ...], List[Dict[str, float]]] = defaultdict(list)
    for r in rows:
        buckets[tuple(str(r[k]) for k in keys)].append(r)

    out: Dict[Tuple[str, ...], Dict[str, float]] = {}
    for k, vals in buckets.items():
        w = np.array([v["weight"] for v in vals], dtype=np.float64)
        m = np.array([v["model_crps"] for v in vals], dtype=np.float64)
        b = np.array([v["baseline_crps"] for v in vals], dtype=np.float64)
        wm = float(np.sum(w * m) / max(np.sum(w), 1e-12))
        wb = float(np.sum(w * b) / max(np.sum(w), 1e-12))
        out[k] = {
            "model_crps": wm,
            "baseline_crps": wb,
            "crpss": float(1.0 - (wm / max(wb, 1e-12))),
            "count": float(len(vals)),
        }
    return out


def _save_ultra_plots(rows: List[Dict[str, float]], out_dir: Path) -> None:
    if not rows or not HAS_MPL:
        return

    grouped = _group_mean(rows, ("horizon", "step"))
    for hk in ("1h", "24h"):
        pts = [(int(float(k[1])), v["crpss"]) for k, v in grouped.items() if k[0] == hk]
        pts.sort(key=lambda x: x[0])
        if not pts:
            continue
        x = [str(p[0]) for p in pts]
        y = [p[1] for p in pts]
        plt.figure(figsize=(8, 4))
        plt.plot(x, y, marker="o")
        plt.axhline(0.0, color="black", linewidth=1)
        plt.ylabel("CRPSS")
        plt.xlabel("Step (seconds)")
        plt.title(f"Step-Level CRPSS ({hk})")
        plt.tight_layout()
        plt.savefig(out_dir / f"step_crpss_{hk}.png", dpi=140)
        plt.close()


def save_plots(tracker: GaussianStepTracker, metrics: Dict[str, float], plot_dir: str) -> None:
    if not HAS_MPL:
        return
    out_dir = Path(plot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    horizons = ["1h", "24h"]
    model_vals = [metrics.get("1h", np.nan), metrics.get("24h", np.nan)]
    base_vals = [metrics.get("1h_baseline", np.nan), metrics.get("24h_baseline", np.nan)]

    x = np.arange(len(horizons))
    w = 0.36
    plt.figure(figsize=(8, 4))
    plt.bar(x - w / 2, model_vals, width=w, label="Model")
    plt.bar(x + w / 2, base_vals, width=w, label="Baseline")
    plt.xticks(x, horizons)
    plt.ylabel("CRPS (lower better)")
    plt.title("CRPS by Horizon")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "crps_by_horizon.png", dpi=140)
    plt.close()

    labels = ["1h", "24h", "weighted"]
    crpss_vals = [metrics.get("1h_crpss", np.nan), metrics.get("24h_crpss", np.nan), metrics.get("overall_weighted_crpss", np.nan)]
    plt.figure(figsize=(8, 4))
    plt.bar(labels, crpss_vals)
    plt.axhline(0.0, color="black", linewidth=1)
    plt.ylabel("CRPSS (higher better)")
    plt.title("Skill Score vs Baseline")
    plt.tight_layout()
    plt.savefig(out_dir / "crpss_summary.png", dpi=140)
    plt.close()

    assets = tracker.supported_assets
    asset_crpss = [metrics.get(f"asset:{a}:crpss", np.nan) for a in assets]
    plt.figure(figsize=(10, 4))
    plt.bar(assets, asset_crpss)
    plt.axhline(0.0, color="black", linewidth=1)
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("CRPSS")
    plt.title("Asset-Level Skill")
    plt.tight_layout()
    plt.savefig(out_dir / "asset_crpss.png", dpi=140)
    plt.close()

    for hk in ("1h", "24h"):
        steps = ROUND_STEPS[hk]
        means = []
        for step in steps:
            vals = [tracker.asset_step_sigma.get(a, {}).get(hk, {}).get(step, np.nan) for a in tracker.supported_assets]
            vals = [v for v in vals if np.isfinite(v)]
            means.append(float(np.mean(vals)) if vals else np.nan)
        plt.figure(figsize=(8, 4))
        plt.plot([str(s) for s in steps], means, marker="o")
        plt.ylabel("Mean Asset Sigma Mult")
        plt.xlabel("Step (seconds)")
        plt.title(f"{hk} Sigma Multipliers by Step")
        plt.tight_layout()
        plt.savefig(out_dir / f"sigma_mult_{hk}.png", dpi=140)
        plt.close()


def _run_single_window_eval(window_days: int, history_days: int) -> Tuple[int, Dict[str, float]]:
    tracker = GaussianStepTracker()
    tracker.eval_days = int(window_days)
    tracker.history_days = max(int(history_days), int(window_days) + 9)
    tracker.last_calibration_at = None
    tracker._maybe_refresh_calibration()
    m, _ = evaluate_model(tracker, device="cpu", show_progress=False)
    return int(window_days), m


def main() -> int:
    args = parse_args()

    device = _resolve_device(args.device)
    if args.device == "cuda" and device != "cuda":
        print("Requested CUDA but unavailable; using CPU.")
    print(f"Scoring device: {device}")

    tracker = GaussianStepTracker()
    if args.history_days is not None and args.history_days > 0:
        tracker.history_days = int(args.history_days)
    if args.eval_days is not None and args.eval_days > 0:
        tracker.eval_days = int(args.eval_days)
    if args.refresh:
        tracker.last_calibration_at = None

    tracker._maybe_refresh_calibration()

    print("=== Calibration Summary ===")
    print(f"Last calibration score: {fmt(tracker.last_calibration_score if tracker.last_calibration_score is not None else np.nan)}")
    for hk in ("1h", "24h"):
        for step in ROUND_STEPS[hk]:
            p = tracker.params_by_step.get(hk, {}).get(step)
            if p is None:
                continue
            srep = tracker.step_sigma_repair.get(hk, {}).get(step, 1.0)
            trep = tracker.step_tail_repair.get(hk, {}).get(step, 1.0)
            print(
                f"[{hk}:{step}s] mean_shrinkage={p.mean_shrinkage:.3f} sigma_multiplier={p.sigma_multiplier:.3f} "
                f"horizon_slope={p.horizon_slope:.3f} tail_weight={p.tail_weight:.3f} "
                f"tail_sigma_mult={p.tail_sigma_mult:.3f} regime_beta={p.regime_beta:.3f} "
                f"| step_sigma_repair={srep:.3f} step_tail_repair={trep:.3f}"
            )

    print("\n=== Backtest (lower CRPS is better) ===")
    metrics, detailed = evaluate_model(tracker, device=device, show_progress=True)
    if not metrics:
        print("No samples available")
        print("\n=== Data Availability Debug ===")
        for asset in tracker.supported_assets:
            counts = []
            for step in sorted(set(ROUND_STEPS["1h"] + ROUND_STEPS["24h"])):
                px = tracker._fetch_prices(asset, days=tracker.history_days, resolution=step)
                counts.append(f"{step}s:{len(px)}")
            print(f"{asset}: " + " | ".join(counts))
        return 1

    print(f"overall={fmt(metrics['overall'])} | 1h={fmt(metrics['1h'])} | 24h={fmt(metrics['24h'])}")
    print(
        "baseline_overall="
        f"{fmt(metrics['overall_baseline'])} | baseline_1h={fmt(metrics['1h_baseline'])} | "
        f"baseline_24h={fmt(metrics['24h_baseline'])}"
    )
    print(
        "CRPSS overall="
        f"{fmt(metrics['overall_crpss'])} | CRPSS 1h={fmt(metrics['1h_crpss'])} | CRPSS 24h={fmt(metrics['24h_crpss'])}"
    )
    print(
        "weighted_overall="
        f"{fmt(metrics['overall_weighted'])} | weighted_baseline={fmt(metrics['overall_weighted_baseline'])} | "
        f"weighted_CRPSS={fmt(metrics['overall_weighted_crpss'])}"
    )

    save_plots(tracker, metrics, args.plot_dir)
    print(f"\nPlots saved to: {args.plot_dir}")

    if args.ultra:
        out_dir = Path(args.plot_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        _write_detailed_csv(detailed, out_dir)
        _save_ultra_plots(detailed, out_dir)

        boot_mean, boot_lo, boot_hi = _bootstrap_weighted_crpss(
            detailed,
            args.bootstrap_iters,
            args.seed,
            device=device,
            show_progress=(device != "cuda"),
        )
        print("\n=== Ultra Diagnostics ===")
        print(
            f"Bootstrap weighted CRPSS (n={args.bootstrap_iters}): "
            f"mean={fmt(boot_mean)} | p05={fmt(boot_lo)} | p95={fmt(boot_hi)}"
        )

        by_step = _group_mean(detailed, ("horizon", "step"))
        print("Worst step buckets (by CRPSS):")
        for key, val in sorted(by_step.items(), key=lambda kv: kv[1]["crpss"])[:5]:
            print(
                f"  {key[0]}:{key[1]}s -> CRPSS={fmt(val['crpss'])} "
                f"(model={fmt(val['model_crps'])}, baseline={fmt(val['baseline_crps'])})"
            )

        by_asset_h = _group_mean(detailed, ("asset", "horizon"))
        print("Worst asset-horizon buckets (by CRPSS):")
        for key, val in sorted(by_asset_h.items(), key=lambda kv: kv[1]["crpss"])[:8]:
            print(
                f"  {key[0]}:{key[1]} -> CRPSS={fmt(val['crpss'])} "
                f"(model={fmt(val['model_crps'])}, baseline={fmt(val['baseline_crps'])})"
            )

        print(f"Ultra outputs saved in: {args.plot_dir}")

    print("\n=== Asset x Horizon Sigma Multipliers (mean over steps) ===")
    for asset in tracker.supported_assets:
        if asset not in tracker.asset_step_sigma:
            continue
        s = tracker.asset_step_sigma[asset]
        h1_vals = list(s.get("1h", {}).values())
        h24_vals = list(s.get("24h", {}).values())
        h1_mean = float(np.mean(h1_vals)) if h1_vals else 1.0
        h24_mean = float(np.mean(h24_vals)) if h24_vals else 1.0
        print(f"{asset}: 1h={h1_mean:.3f} 24h={h24_mean:.3f}")

    if args.long_windows.strip():
        windows = []
        for raw in args.long_windows.split(","):
            raw = raw.strip()
            if not raw:
                continue
            try:
                d = int(raw)
                if d > 0:
                    windows.append(d)
            except ValueError:
                continue

        if windows:
            print("\n=== Long-Window Validation ===")
            if args.parallel_windows and len(windows) > 1:
                futures = {}
                with ProcessPoolExecutor(max_workers=max(1, args.max_workers)) as ex:
                    for w in windows:
                        fut = ex.submit(_run_single_window_eval, int(w), int(max(tracker.history_days, w + 9)))
                        futures[fut] = w
                    for fut in tqdm(as_completed(futures), total=len(futures), desc="Long windows", unit="window"):
                        w = futures[fut]
                        try:
                            wd, m = fut.result()
                        except Exception:
                            print(f"{w}d: failed")
                            continue
                        if not m:
                            print(f"{wd}d: no samples")
                            continue
                        print(
                            f"{wd}d -> overall={fmt(m['overall'])} | weighted_CRPSS={fmt(m['overall_weighted_crpss'])} "
                            f"| 1h_CRPSS={fmt(m['1h_crpss'])} | 24h_CRPSS={fmt(m['24h_crpss'])}"
                        )
            else:
                for w in tqdm(windows, desc="Long windows", unit="window"):
                    tracker.eval_days = w
                    tracker.history_days = max(tracker.history_days, w + 9)
                    tracker.last_calibration_at = None
                    tracker._maybe_refresh_calibration()
                    m, _ = evaluate_model(tracker, device=device, show_progress=True)
                    if not m:
                        print(f"{w}d: no samples")
                        continue
                    print(
                        f"{w}d -> overall={fmt(m['overall'])} | weighted_CRPSS={fmt(m['overall_weighted_crpss'])} "
                        f"| 1h_CRPSS={fmt(m['1h_crpss'])} | 24h_CRPSS={fmt(m['24h_crpss'])}"
                    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
