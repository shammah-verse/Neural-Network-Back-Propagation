from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence
import numpy as np

from deriv_quant_lab.contracts import ContractSpec, TickRecord, decide_signal
from deriv_quant_lab.features import build_dataset
from deriv_quant_lab.model import (
    EmpiricalBaseRateBaseline,
    EvaluationReport,
    Lag1MarkovBaseline,
    ManualMLP,
    binary_log_loss,
    brier_score,
    evaluate_predictions,
    expected_calibration_error,
)


@dataclass(frozen=True)
class ThresholdSweepRow:
    min_edge: float
    n_trades: int
    trade_rate: float
    hit_rate: float
    realized_pnl: float
    roi: float


@dataclass
class WalkForwardSummary:
    n_folds: int
    total_test_samples: int
    mlp_report: EvaluationReport
    markov_report: EvaluationReport
    base_rate_report: EvaluationReport
    threshold_sweep: list[ThresholdSweepRow]
    has_out_of_sample_skill: bool


def chronological_split(
    X: np.ndarray,
    y: np.ndarray,
    t_indices: Sequence[int],
    train_frac: float = 0.6,
    val_frac: float = 0.2,
) -> tuple[
    tuple[np.ndarray, np.ndarray, list[int]],
    tuple[np.ndarray, np.ndarray, list[int]],
    tuple[np.ndarray, np.ndarray, list[int]],
]:
    """Strict chronological 3-way split without shuffling."""
    n = len(X)
    tr_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    if tr_end < 10 or val_end <= tr_end or val_end >= n:
        raise ValueError(f"Dataset size {n} too small for chronological split ({train_frac}, {val_frac})")
    idx_list = list(t_indices)
    return (
        (X[:tr_end], y[:tr_end], idx_list[:tr_end]),
        (X[tr_end:val_end], y[tr_end:val_end], idx_list[tr_end:val_end]),
        (X[val_end:], y[val_end:], idx_list[val_end:]),
    )


def run_walk_forward(
    ticks: Sequence[TickRecord],
    spec: ContractSpec,
    payout: float,
    train_window: int = 800,
    val_window: int = 200,
    test_window: int = 200,
    expanding: bool = False,
    min_edges: Sequence[float] = (0.0, 0.01, 0.02, 0.03, 0.05),
    safety_buffer: float = 0.005,
    min_ev: float = 0.0,
    hidden_dims: Sequence[int] = (32, 16),
    seed: int = 42,
) -> WalkForwardSummary:
    X, y, _, t_indices = build_dataset(ticks, spec)
    n = len(X)
    min_needed = train_window + val_window + test_window
    if n < min_needed:
        raise ValueError(f"Need at least {min_needed} feature rows for walk-forward, got {n}")

    all_y_true: list[np.ndarray] = []
    all_p_mlp: list[np.ndarray] = []
    all_p_markov: list[np.ndarray] = []
    all_p_base: list[np.ndarray] = []

    fold_start = 0
    cursor = train_window + val_window
    fold_idx = 0

    while cursor < n:
        test_end = min(n, cursor + test_window)
        tr_start = 0 if expanding else (cursor - val_window - train_window)
        tr_end = cursor - val_window
        val_start = tr_end
        val_end = cursor

        X_tr, y_tr = X[tr_start:tr_end], y[tr_start:tr_end]
        X_val, y_val = X[val_start:val_end], y[val_start:val_end]
        X_te, y_te = X[cursor:test_end], y[cursor:test_end]
        idx_tr = t_indices[tr_start:tr_end]
        idx_te = t_indices[cursor:test_end]

        mlp = ManualMLP(
            input_dim=X.shape[1],
            hidden_dims=hidden_dims,
            activation="tanh",
            l2_reg=2e-3,
            lr=1e-3,
            seed=seed + fold_idx,
        )
        mlp.fit(X_tr, y_tr, X_val, y_val, epochs=60, batch_size=64, patience=8)
        p_mlp = mlp.predict_proba(X_te)

        base = EmpiricalBaseRateBaseline().fit(y_tr)
        p_base = base.predict_proba(len(y_te))

        markov = Lag1MarkovBaseline(spec).fit(ticks, idx_tr, y_tr)
        p_markov = markov.predict_proba(ticks, idx_te)

        all_y_true.append(y_te)
        all_p_mlp.append(p_mlp)
        all_p_markov.append(p_markov)
        all_p_base.append(p_base)

        cursor = test_end
        fold_idx += 1
        if test_end == n:
            break
        fold_start += test_window

    y_cat = np.concatenate(all_y_true)
    p_mlp_cat = np.concatenate(all_p_mlp)
    p_markov_cat = np.concatenate(all_p_markov)
    p_base_cat = np.concatenate(all_p_base)

    default_edge = min_edges[1] if len(min_edges) > 1 else min_edges[0]
    mlp_rep = evaluate_predictions(y_cat, p_mlp_cat, payout, default_edge, safety_buffer, min_ev)
    markov_rep = evaluate_predictions(y_cat, p_markov_cat, payout, default_edge, safety_buffer, min_ev)
    base_rep = evaluate_predictions(y_cat, p_base_cat, payout, default_edge, safety_buffer, min_ev)

    sweep: list[ThresholdSweepRow] = []
    for me in min_edges:
        rep = evaluate_predictions(y_cat, p_mlp_cat, payout, me, safety_buffer, min_ev)
        sweep.append(
            ThresholdSweepRow(
                min_edge=me,
                n_trades=rep.n_trades,
                trade_rate=rep.trade_rate,
                hit_rate=rep.hit_rate,
                realized_pnl=rep.realized_pnl,
                roi=rep.roi,
            )
        )

    # Genuine OOS skill requires beating BOTH empirical base rate and lag-1 Markov on log-loss & Brier
    beats_baselines = (
        mlp_rep.log_loss < min(base_rep.log_loss, markov_rep.log_loss)
        and mlp_rep.brier_score < min(base_rep.brier_score, markov_rep.brier_score)
    )

    return WalkForwardSummary(
        n_folds=fold_idx,
        total_test_samples=len(y_cat),
        mlp_report=mlp_rep,
        markov_report=markov_rep,
        base_rate_report=base_rep,
        threshold_sweep=sweep,
        has_out_of_sample_skill=beats_baselines,
    )


# ---------------------------------------------------------------------------
# Staking & Risk Guardrail Module (Isolated from Probability Estimation)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StakingOutcome:
    mode: str
    status: Literal["HIT", "BUST", "TIMEOUT"]
    steps: int
    final_bankroll: float
    max_drawdown: float
    peak_stake: float


def simulate_staking_path(
    outcomes: Sequence[int],
    probs: Sequence[float],
    payout: float,
    start_bankroll: float = 100.0,
    target_bankroll: float = 120.0,
    base_stake: float = 1.0,
    mode: Literal["flat", "fractional_kelly", "isolated_martingale"] = "flat",
    kelly_fraction: float = 0.25,
    max_risk_pct: float = 0.05,
    martingale_mult: float = 2.0,
    min_edge: float = 0.01,
    safety_buffer: float = 0.005,
) -> StakingOutcome:
    """
    Simulate bankroll trajectory with explicit HIT / BUST / TIMEOUT accounting.
    Note: Unbounded progressions are explicitly isolated here for risk analysis and
    disallowed in live signal loops.
    """
    bankroll = float(start_bankroll)
    peak = bankroll
    max_dd = 0.0
    peak_stake = 0.0
    curr_mult = 1.0
    steps = 0

    for y_val, p_hat in zip(outcomes, probs):
        if bankroll >= target_bankroll:
            return StakingOutcome(mode, "HIT", steps, bankroll, max_dd, peak_stake)
        if bankroll < base_stake:
            return StakingOutcome(mode, "BUST", steps, bankroll, max_dd, peak_stake)

        sig = decide_signal(p_hat, payout, min_edge=min_edge, safety_buffer=safety_buffer, min_ev=0.0)
        if sig.action != "TRADE":
            continue

        if mode == "flat":
            stake = min(base_stake, bankroll)
        elif mode == "fractional_kelly":
            b = payout - 1.0
            full_k = max(0.0, (p_hat * b - (1.0 - p_hat)) / b)
            frac = min(max_risk_pct, kelly_fraction * full_k)
            stake = max(0.0, min(bankroll, bankroll * frac))
            if stake < 0.01:
                continue
        elif mode == "isolated_martingale":
            desired = base_stake * curr_mult
            if desired > bankroll:
                return StakingOutcome(mode, "BUST", steps, bankroll, max_dd, peak_stake)
            stake = desired
        else:
            raise ValueError(f"Unknown staking mode: {mode}")

        steps += 1
        peak_stake = max(peak_stake, stake)
        if int(y_val) == 1:
            bankroll += stake * (payout - 1.0)
            curr_mult = 1.0
        else:
            bankroll -= stake
            curr_mult *= martingale_mult

        peak = max(peak, bankroll)
        max_dd = max(max_dd, peak - bankroll)

        if bankroll >= target_bankroll:
            return StakingOutcome(mode, "HIT", steps, bankroll, max_dd, peak_stake)
        if bankroll < base_stake:
            return StakingOutcome(mode, "BUST", steps, bankroll, max_dd, peak_stake)

    return StakingOutcome(mode, "TIMEOUT", steps, bankroll, max_dd, peak_stake)


@dataclass(frozen=True)
class ExactDPResult:
    p_hit: float
    p_bust: float
    p_timeout: float
    expected_steps: float
    expected_final_bankroll: float


def exact_markov_dp_streak_probs(
    p_win: float,
    payout: float,
    start_bankroll: float,
    target_bankroll: float,
    base_stake: float,
    max_steps: int,
    multiplier: float = 1.0,
    max_streak_cap: int = 20,
) -> ExactDPResult:
    """
    Exact Dynamic Programming / finite-horizon Markov Chain solver over state
    (bankroll_cents, loss_streak) returning exact HIT, BUST, and TIMEOUT probabilities.
    """
    if not (0.0 <= p_win <= 1.0):
        raise ValueError("p_win must be in [0, 1]")
    if payout <= 1.0:
        raise ValueError("payout must be > 1.0")
    if base_stake <= 0.0 or start_bankroll <= 0.0 or target_bankroll <= start_bankroll:
        raise ValueError("Invalid bankroll/stake bounds")

    scale = 100  # cent discretization
    start_c = int(round(start_bankroll * scale))
    target_c = int(round(target_bankroll * scale))
    base_c = int(round(base_stake * scale))
    net_mult = payout - 1.0

    dist: dict[tuple[int, int], float] = {(start_c, 0): 1.0}
    p_hit = 0.0
    p_bust = 0.0
    exp_steps = 0.0
    exp_terminal_bankroll = 0.0

    for step in range(1, max_steps + 1):
        next_dist: dict[tuple[int, int], float] = {}
        for (bank_c, streak), prob in dist.items():
            if prob <= 1e-15:
                continue
            stake_c = int(round(base_c * (multiplier ** min(streak, max_streak_cap))))
            if stake_c > bank_c or bank_c < base_c:
                p_bust += prob
                exp_steps += prob * (step - 1)
                exp_terminal_bankroll += prob * (bank_c / scale)
                continue

            # Win transition
            win_gain = int(round(stake_c * net_mult))
            win_bank = bank_c + win_gain
            pw = prob * p_win
            if win_bank >= target_c:
                p_hit += pw
                exp_steps += pw * step
                exp_terminal_bankroll += pw * (win_bank / scale)
            else:
                key = (win_bank, 0)
                next_dist[key] = next_dist.get(key, 0.0) + pw

            # Loss transition
            lose_bank = bank_c - stake_c
            pl = prob * (1.0 - p_win)
            next_streak = streak + 1
            next_stake = int(round(base_c * (multiplier ** min(next_streak, max_streak_cap))))
            if lose_bank < base_c or next_stake > lose_bank:
                p_bust += pl
                exp_steps += pl * step
                exp_terminal_bankroll += pl * (lose_bank / scale)
            else:
                key = (lose_bank, next_streak)
                next_dist[key] = next_dist.get(key, 0.0) + pl

        dist = next_dist
        if not dist:
            break

    p_timeout = 0.0
    for (bank_c, _), prob in dist.items():
        p_timeout += prob
        exp_steps += prob * max_steps
        exp_terminal_bankroll += prob * (bank_c / scale)

    return ExactDPResult(
        p_hit=p_hit,
        p_bust=p_bust,
        p_timeout=p_timeout,
        expected_steps=exp_steps,
        expected_final_bankroll=exp_terminal_bankroll,
    )
