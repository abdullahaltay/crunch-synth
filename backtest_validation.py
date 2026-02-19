#!/usr/bin/env python3
"""
Offline validation helper for CrunchDAO Synth tracker.

This script runs a recent-window proxy backtest using the same block construction
used during tracker calibration. It reports CRPS metrics per asset/horizon/step
and generates charts for DEFAULT_SUPPORTED_ASSETS.
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

from main import (
    DEFAULT_SUPPORTED_ASSETS,
    GaussianStepTracker,
    HORIZON_ROUND_WEIGHT,
    _mixture_crps,
)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_csv(path: str, rows: List[Dict[str, object]], columns: List[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def safe_mean(values: List[float]) -> float:
    if not values:
        return float("nan")
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def evaluate_tracker(tracker: GaussianStepTracker) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    blocks = tracker._collect_blocks()
    if not blocks:
        raise RuntimeError("No sample blocks could be constructed. Price history may be missing.")

    tracker._maybe_refresh_calibration()

    detail_rows: List[Dict[str, object]] = []
    by_asset: Dict[str, List[float]] = {a: [] for a in DEFAULT_SUPPORTED_ASSETS}
    by_asset_baseline: Dict[str, List[float]] = {a: [] for a in DEFAULT_SUPPORTED_ASSETS}

    for b in blocks:
        p = tracker.params_by_step[b.horizon_key][b.step]
        sigma_mult = tracker.asset_step_sigma.get(b.asset, {}).get(b.horizon_key, {}).get(b.step, 1.0)
        sigma_mult *= tracker.step_sigma_repair.get(b.horizon_key, {}).get(b.step, 1.0)
        tail_mult = tracker.asset_step_tail_weight.get(b.asset, {}).get(b.horizon_key, {}).get(b.step, 1.0)
        tail_mult *= tracker.step_tail_repair.get(b.horizon_key, {}).get(b.step, 1.0)

        mu, sigma, tail_mu, tail_sigma, w_tail = tracker._predict_arrays(p, b, sigma_mult, tail_weight_mult=tail_mult)

        model_crps = _mixture_crps(mu, sigma, tail_mu, tail_sigma, w_tail, b.y)

        mu_b = np.zeros_like(b.y)
        sigma_b = np.maximum(b.sigma_ref, 1e-6)
        tail_sigma_b = np.maximum(2.5 * sigma_b, 1e-6)
        baseline_crps = _mixture_crps(mu_b, sigma_b, mu_b, tail_sigma_b, 0.05, b.y)

        model_mean = float(np.mean(model_crps))
        base_mean = float(np.mean(baseline_crps))
        ratio = model_mean / max(base_mean, 1e-12)
        crpss = 1.0 - ratio

        detail_rows.append(
            {
                "asset": b.asset,
                "horizon": b.horizon_key,
                "step": b.step,
                "n_samples": int(len(b.y)),
                "model_crps": model_mean,
                "baseline_crps": base_mean,
                "crps_ratio": ratio,
                "crpss": crpss,
            }
        )

        if b.asset in by_asset:
            by_asset[b.asset].append(model_mean)
            by_asset_baseline[b.asset].append(base_mean)

    summary_rows: List[Dict[str, object]] = []
    for asset in DEFAULT_SUPPORTED_ASSETS:
        m = safe_mean(by_asset[asset])
        b = safe_mean(by_asset_baseline[asset])
        if np.isfinite(m) and np.isfinite(b) and b > 0:
            ratio = m / b
            crpss = 1.0 - ratio
        else:
            ratio = float("nan")
            crpss = float("nan")
        summary_rows.append(
            {
                "asset": asset,
                "model_crps": m,
                "baseline_crps": b,
                "crps_ratio": ratio,
                "crpss": crpss,
            }
        )

    return detail_rows, summary_rows


def aggregate_detail_rows(detail_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[str, str, int], Dict[str, float]] = defaultdict(
        lambda: {"n_samples": 0.0, "model_sum": 0.0, "base_sum": 0.0}
    )
    for r in detail_rows:
        key = (str(r["asset"]), str(r["horizon"]), int(r["step"]))
        n = float(r["n_samples"])
        grouped[key]["n_samples"] += n
        grouped[key]["model_sum"] += float(r["model_crps"]) * n
        grouped[key]["base_sum"] += float(r["baseline_crps"]) * n

    out: List[Dict[str, object]] = []
    for (asset, horizon, step), acc in sorted(grouped.items()):
        n = int(acc["n_samples"])
        if n <= 0:
            continue
        model = float(acc["model_sum"] / n)
        base = float(acc["base_sum"] / n)
        ratio = model / max(base, 1e-12)
        out.append(
            {
                "asset": asset,
                "horizon": horizon,
                "step": step,
                "n_samples": n,
                "model_crps": model,
                "baseline_crps": base,
                "crps_ratio": ratio,
                "crpss": 1.0 - ratio,
            }
        )
    return out


def aggregate_summary_from_detail(detail_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    by_asset: Dict[str, Dict[str, float]] = defaultdict(lambda: {"n": 0.0, "m_sum": 0.0, "b_sum": 0.0})
    for r in detail_rows:
        asset = str(r["asset"])
        n = float(r["n_samples"])
        by_asset[asset]["n"] += n
        by_asset[asset]["m_sum"] += float(r["model_crps"]) * n
        by_asset[asset]["b_sum"] += float(r["baseline_crps"]) * n

    out: List[Dict[str, object]] = []
    for asset in DEFAULT_SUPPORTED_ASSETS:
        acc = by_asset.get(asset)
        if not acc or acc["n"] <= 0:
            out.append(
                {
                    "asset": asset,
                    "model_crps": float("nan"),
                    "baseline_crps": float("nan"),
                    "crps_ratio": float("nan"),
                    "crpss": float("nan"),
                }
            )
            continue
        model = float(acc["m_sum"] / acc["n"])
        base = float(acc["b_sum"] / acc["n"])
        ratio = model / max(base, 1e-12)
        out.append(
            {
                "asset": asset,
                "model_crps": model,
                "baseline_crps": base,
                "crps_ratio": ratio,
                "crpss": 1.0 - ratio,
            }
        )
    return out


def build_fold_robustness_rows(fold_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    vals = [float(r["global_weighted_crps"]) for r in fold_rows if np.isfinite(float(r["global_weighted_crps"]))]
    if not vals:
        return []
    mean_v = float(np.mean(vals))
    std_v = float(np.std(vals))
    cv = float(std_v / mean_v) if mean_v > 0 else float("nan")
    stability = float(1.0 / (1.0 + cv)) if np.isfinite(cv) and cv >= 0 else float("nan")
    return [
        {
            "metric": "global_weighted_crps",
            "folds": len(vals),
            "mean": mean_v,
            "std": std_v,
            "cv": cv,
            "stability_score": stability,
        }
    ]


def build_asset_fold_robustness_rows(detail_rows_by_fold: List[Dict[str, object]]) -> List[Dict[str, object]]:
    # Aggregate CRPSS per (fold, asset) using n_samples-weighted means.
    grouped: Dict[Tuple[int, str], Dict[str, float]] = defaultdict(lambda: {"n": 0.0, "m_sum": 0.0, "b_sum": 0.0})
    for r in detail_rows_by_fold:
        fold = int(r["fold"])
        asset = str(r["asset"])
        n = float(r["n_samples"])
        grouped[(fold, asset)]["n"] += n
        grouped[(fold, asset)]["m_sum"] += float(r["model_crps"]) * n
        grouped[(fold, asset)]["b_sum"] += float(r["baseline_crps"]) * n

    by_asset: Dict[str, List[float]] = defaultdict(list)
    for (fold, asset), acc in grouped.items():
        if acc["n"] <= 0:
            continue
        m = float(acc["m_sum"] / acc["n"])
        b = float(acc["b_sum"] / acc["n"])
        crpss = 1.0 - (m / max(b, 1e-12))
        by_asset[asset].append(crpss)

    out: List[Dict[str, object]] = []
    for asset in DEFAULT_SUPPORTED_ASSETS:
        vals = by_asset.get(asset, [])
        if not vals:
            out.append({"asset": asset, "folds": 0, "mean_crpss": float("nan"), "std_crpss": float("nan"), "min_crpss": float("nan"), "stability_score": float("nan")})
            continue
        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals))
        # Higher is better. Penalize volatility relative to magnitude.
        denom = max(abs(mean_v), 1e-9)
        cv = float(std_v / denom)
        stability = float(1.0 / (1.0 + cv))
        out.append(
            {
                "asset": asset,
                "folds": len(vals),
                "mean_crpss": mean_v,
                "std_crpss": std_v,
                "min_crpss": float(np.min(vals)),
                "stability_score": stability,
            }
        )
    return out


def build_global_score(detail_rows: List[Dict[str, object]]) -> float:
    weighted: List[float] = []
    weights: List[float] = []
    for r in detail_rows:
        hk = str(r["horizon"])
        w = float(HORIZON_ROUND_WEIGHT.get(hk, 1.0))
        weighted.append(float(r["model_crps"]) * w)
        weights.append(w)
    if not weighted:
        return float("nan")
    return float(np.sum(weighted) / max(np.sum(weights), 1e-12))


def maybe_plot(summary_rows: List[Dict[str, object]], detail_rows: List[Dict[str, object]], out_dir: str) -> List[str]:
    outputs: List[str] = []
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return outputs

    assets = [str(r["asset"]) for r in summary_rows]
    crps_vals = [float(r["model_crps"]) for r in summary_rows]
    crpss_vals = [float(r["crpss"]) for r in summary_rows]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(assets, crps_vals, color="#1f77b4")
    ax.set_title("Proxy Validation: Mean CRPS by Asset")
    ax.set_xlabel("Asset")
    ax.set_ylabel("Mean CRPS (lower is better)")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    p1 = os.path.join(out_dir, "asset_crps.png")
    fig.savefig(p1, dpi=140)
    plt.close(fig)
    outputs.append(p1)

    fig, ax = plt.subplots(figsize=(11, 5))
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in crpss_vals]
    ax.bar(assets, crpss_vals, color=colors)
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_title("Proxy Validation: CRPSS by Asset (vs baseline)")
    ax.set_xlabel("Asset")
    ax.set_ylabel("CRPSS = 1 - model/baseline (higher is better)")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    p2 = os.path.join(out_dir, "asset_crpss.png")
    fig.savefig(p2, dpi=140)
    plt.close(fig)
    outputs.append(p2)

    # Horizon split heatmap-like matrix (asset x horizon ratio)
    horizon_keys = ["1h", "24h"]
    mat = np.full((len(assets), len(horizon_keys)), np.nan, dtype=np.float64)
    for i, a in enumerate(assets):
        for j, hk in enumerate(horizon_keys):
            vals = [float(r["crps_ratio"]) for r in detail_rows if str(r["asset"]) == a and str(r["horizon"]) == hk]
            if vals:
                mat[i, j] = float(np.mean(vals))

    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(mat, cmap="RdYlGn_r", vmin=0.8, vmax=1.2, aspect="auto")
    ax.set_xticks(np.arange(len(horizon_keys)))
    ax.set_xticklabels(horizon_keys)
    ax.set_yticks(np.arange(len(assets)))
    ax.set_yticklabels(assets)
    ax.set_title("CRPS Ratio Heatmap (model / baseline)")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("ratio (lower is better)")
    fig.tight_layout()
    p3 = os.path.join(out_dir, "asset_horizon_ratio_heatmap.png")
    fig.savefig(p3, dpi=140)
    plt.close(fig)
    outputs.append(p3)

    return outputs


def print_console_summary(summary_rows: List[Dict[str, object]], global_score: float) -> None:
    print("\n=== Proxy Validation Summary (DEFAULT_SUPPORTED_ASSETS) ===")
    print(f"Global weighted mean CRPS: {global_score:.6f}")
    print("asset    model_crps   baseline_crps   ratio    crpss")
    for r in summary_rows:
        print(
            f"{str(r['asset']):7s} "
            f"{float(r['model_crps']):11.6f} "
            f"{float(r['baseline_crps']):14.6f} "
            f"{float(r['crps_ratio']):7.4f} "
            f"{float(r['crpss']):7.4f}"
        )


def print_fold_robustness(fold_rows: List[Dict[str, object]], fold_rob_rows: List[Dict[str, object]]) -> None:
    if not fold_rows:
        return
    print("\n=== Fold Scores ===")
    print("fold  eval_offset_days  global_weighted_crps")
    for r in fold_rows:
        print(f"{int(r['fold']):4d} {int(r['eval_offset_days']):16d} {float(r['global_weighted_crps']):20.6f}")
    if fold_rob_rows:
        rr = fold_rob_rows[0]
        print("\n=== Robustness ===")
        print(
            f"folds={int(rr['folds'])} mean={float(rr['mean']):.6f} std={float(rr['std']):.6f} "
            f"cv={float(rr['cv']):.6f} stability={float(rr['stability_score']):.6f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Proxy backtest/validation for Synth tracker")
    parser.add_argument("--history-days", type=int, default=16, help="History days used to build calibration blocks")
    parser.add_argument("--eval-days", type=int, default=7, help="Evaluation lookback days inside history")
    parser.add_argument(
        "--folds",
        type=int,
        default=1,
        help="Walk-forward folds (each fold shifts eval window by eval-days into the past)",
    )
    parser.add_argument("--max-samples", type=int, default=500, help="Max samples per lead")
    parser.add_argument("--out-dir", type=str, default="artifacts/validation", help="Output folder for csv/plots")
    args = parser.parse_args()

    ensure_dir(args.out_dir)

    folds = max(1, int(args.folds))
    all_detail_rows: List[Dict[str, object]] = []
    fold_rows: List[Dict[str, object]] = []
    for fold in range(folds):
        tracker = GaussianStepTracker()
        tracker.history_days = int(args.history_days)
        tracker.eval_days = int(args.eval_days)
        tracker.eval_offset_days = int(fold * args.eval_days)
        tracker.max_samples_per_lead = int(args.max_samples)

        detail_rows_fold, _ = evaluate_tracker(tracker)
        fold_score = build_global_score(detail_rows_fold)
        fold_rows.append({"fold": fold, "eval_offset_days": tracker.eval_offset_days, "global_weighted_crps": fold_score})
        for r in detail_rows_fold:
            row = dict(r)
            row["fold"] = fold
            all_detail_rows.append(row)

    detail_rows = aggregate_detail_rows(all_detail_rows)
    summary_rows = aggregate_summary_from_detail(all_detail_rows)
    global_score = build_global_score(detail_rows)

    detail_csv = os.path.join(args.out_dir, "validation_detail.csv")
    summary_csv = os.path.join(args.out_dir, "validation_summary.csv")
    fold_csv = os.path.join(args.out_dir, "validation_folds.csv")
    detail_fold_csv = os.path.join(args.out_dir, "validation_detail_by_fold.csv")
    fold_robust_csv = os.path.join(args.out_dir, "validation_fold_robustness.csv")
    asset_robust_csv = os.path.join(args.out_dir, "validation_asset_robustness.csv")

    write_csv(
        detail_csv,
        detail_rows,
        ["asset", "horizon", "step", "n_samples", "model_crps", "baseline_crps", "crps_ratio", "crpss"],
    )
    write_csv(summary_csv, summary_rows, ["asset", "model_crps", "baseline_crps", "crps_ratio", "crpss"])
    write_csv(fold_csv, fold_rows, ["fold", "eval_offset_days", "global_weighted_crps"])
    write_csv(
        detail_fold_csv,
        all_detail_rows,
        ["fold", "asset", "horizon", "step", "n_samples", "model_crps", "baseline_crps", "crps_ratio", "crpss"],
    )
    fold_rob_rows = build_fold_robustness_rows(fold_rows)
    asset_rob_rows = build_asset_fold_robustness_rows(all_detail_rows)
    write_csv(fold_robust_csv, fold_rob_rows, ["metric", "folds", "mean", "std", "cv", "stability_score"])
    write_csv(
        asset_robust_csv,
        asset_rob_rows,
        ["asset", "folds", "mean_crpss", "std_crpss", "min_crpss", "stability_score"],
    )

    plots = maybe_plot(summary_rows, detail_rows, args.out_dir)
    print_console_summary(summary_rows, global_score)
    print_fold_robustness(fold_rows, fold_rob_rows)

    print("\nSaved files:")
    print(f"- {detail_csv}")
    print(f"- {summary_csv}")
    print(f"- {fold_csv}")
    print(f"- {detail_fold_csv}")
    print(f"- {fold_robust_csv}")
    print(f"- {asset_robust_csv}")
    for p in plots:
        print(f"- {p}")
    if not plots:
        print("- matplotlib not available: plots were skipped")


if __name__ == "__main__":
    main()
