# Deriv Quant Lab

Rigorous quantitative research, out-of-sample walk-forward validation, calibration diagnostics, and live tick-scoring engine for Deriv digital contracts (`Over/Under`, `Even/Odd`, `Matches/Differs`, `Rise/Fall`).

## Core Principles

- **House-Edge & Break-Even Math**: Every prediction is evaluated against live Deriv `proposal` payouts (`break_even_p = 1 / payout`, `EV = p * (payout - 1) - (1 - p)`).
- **Strict Chronological Splits**: Zero shuffling across time; causal feature extraction uses strictly `ticks <= t` to score `t + 1`.
- **Honest Baselines**: Any MLP must beat both Empirical Base Rate and Lag-1 Markov transition baselines out-of-sample on **log-loss** and **Brier score** before signal trust.
- **No Silent Mock Fallbacks**: Live mode connects strictly to `wss://ws.derivws.com/websockets/v3`. Simulation mode requires explicit `--simulate`.

## Quickstart

```bash
pip install -r deriv_quant_lab/requirements.txt

# Run automated verification tests (FD gradient check, zero leakage, DP math)
python3 -m unittest deriv_quant_lab/tests/test_quant_lab.py

# Check Deriv WebSocket handshake / pong latency (exits non-zero on failure)
python3 -m deriv_quant_lab.live_engine --check-ws --app-id 1089 --ws-url wss://ws.derivws.com/websockets/v3

# Run live scoring engine against Deriv WebSocket (R_100 Over 4)
python3 -m deriv_quant_lab.live_engine --symbol R_100 --contract over_under --barrier 4 --min-edge 0.01 --ws-url wss://ws.derivws.com/websockets/v3

# Run explicit synthetic simulation mode
python3 -m deriv_quant_lab.live_engine --symbol R_100 --contract even_odd --simulate --sim-ticks 100
```
