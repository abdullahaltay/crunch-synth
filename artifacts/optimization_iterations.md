# Optimization Iterations (Mini Backtest: BTC/SOL/ETH/XAUT)

Config used for mini loop: `history_days=6`, `eval_days=2`, `max_samples_per_lead=300`.
Metric: weighted CRPSS over generated sample blocks.

## Iteration 0 (baseline)
- weighted CRPSS: `0.0259238696`
- 1h/1800 CRPSS: BTC `-0.009444`, SOL `-0.019877`, ETH `-0.017874`, XAUT `-0.004668`
- negative buckets: `6 / 36`

## Iteration 1
Change: widen target bucket override search grid + include BTC/XAUT in target bucket override fitting.
- weighted CRPSS: `0.0256392009`
- 1h/1800: BTC `-0.007723`, SOL `-0.015748`, ETH `-0.015769`, XAUT `-0.003102`
- negative buckets: `6 / 36`

## Iteration 2
Change: for `1h/1800`, optimize `sigma_multiplier + tail_weight + regime_beta` (broader, but still constrained).
- weighted CRPSS: `0.0254326791`
- 1h/1800: BTC `-0.000103`, SOL `+0.001553`, ETH `-0.003463`, XAUT `+0.003278`
- negative buckets: `4 / 36`

## Iteration 3
Change: reduce tail skew shift for `SOL/ETH` at `1h/1800` in `_predict_arrays`.
- weighted CRPSS: `0.0251099141`
- 1h/1800: BTC `+0.000414`, SOL `+0.004832`, ETH `-0.001798`, XAUT `+0.004158`
- negative buckets: `2 / 36`

## Iteration 4
Change: add small ETH-only sigma bias at `1h/1800` after override fit.
- weighted CRPSS: `0.0246505290`
- 1h/1800: BTC `+0.000876`, SOL `+0.004882`, ETH `-0.001659`, XAUT `+0.004234`
- negative buckets: `2 / 36`

## Iteration 5 (rejected)
Change tried: ETH `1h/1800` tail override uplift (`*1.08`).
- Result regressed target bucket stability; reverted.

## Final selected state
- Keep iterations 1-4 changes.
- Revert iteration 5 tail uplift.
