from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Optional, Sequence
import numpy as np

from deriv_quant_lab.contracts import ContractSpec, TickRecord, break_even_prob, decide_signal
from deriv_quant_lab.features import ContractFeatureProfile, build_dataset, describe_contract_profile
from deriv_quant_lab.model import (
    EmpiricalBaseRateBaseline,
    EvaluationReport,
    Lag1MarkovBaseline,
    ManualMLP,
    evaluate_predictions,
)
from deriv_quant_lab.stats_diagnostics import (
    HitRateStats,
    SymbolDataDiagnostics,
    compute_hit_rate_stats,
    compute_symbol_diagnostics,
)


@dataclass(frozen=True)
class BaselineGateResult:
    passed: bool
    folds_beating_both_log_loss: int
    folds_beating_both_brier: int
    total_folds: int
    mlp_log_loss: float
    markov_log_loss: float
    base_rate_log_loss: float
    mlp_brier: float
    markov_brier: float
    base_rate_brier: float
    reason: str


@dataclass(frozen=True)
class FoldMetric:
    fold_index: int
    test_samples: int
    mlp_log_loss: float
    markov_log_loss: float
    base_log_loss: float
    mlp_brier: float
    markov_brier: float
    base_brier: float
    mlp_ece: float
    markov_ece: float
    base_ece: float
    mlp_trades: int
    mlp_pnl: float
    cum_mlp_pnl: float


@dataclass(frozen=True)
class ThresholdSweepRow:
    """Descriptive sensitivity diagnostic only (never used for hyperparameter selection)."""
    min_edge: float
    n_trades: int
    trade_rate: float
    hit_rate: float
    realized_pnl: float
    roi: float
    n_wins: int = 0
    hit_rate_ci_low: float = 0.0
    hit_rate_ci_high: float = 0.0
    p_value_vs_base: float = 1.0
    p_value_vs_breakeven: float = 1.0


@dataclass
class WalkForwardSummary:
    n_folds: int
    total_test_samples: int
    feature_profile: ContractFeatureProfile
    mlp_report: EvaluationReport
    markov_report: EvaluationReport
    base_rate_report: EvaluationReport
    baseline_gate: BaselineGateResult
    folds: list[FoldMetric]
    threshold_sweep: list[ThresholdSweepRow]
    diagnostics: Optional[SymbolDataDiagnostics] = None
    raw_mlp_report: Optional[EvaluationReport] = None
    oos_base_hit_stats: Optional[HitRateStats] = None
    empirical_base_rate: float = 0.5
    break_even_rate: float = 0.5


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


def evaluate_baseline_gate(
    mlp_report: EvaluationReport,
    markov_report: EvaluationReport,
    base_rate_report: EvaluationReport,
    folds: Sequence[FoldMetric],
) -> BaselineGateResult:
    """
    Formal walk-forward baseline gate:
      ManualMLP must beat BOTH EmpiricalBaseRateBaseline and Lag1MarkovBaseline
      on aggregate out-of-sample log-loss AND Brier score, AND beat both baselines
      on log-loss and Brier in a strict majority of walk-forward folds.
    """
    total_folds = len(folds)
    if total_folds == 0:
        return BaselineGateResult(
            passed=False,
            folds_beating_both_log_loss=0,
            folds_beating_both_brier=0,
            total_folds=0,
            mlp_log_loss=mlp_report.log_loss,
            markov_log_loss=markov_report.log_loss,
            base_rate_log_loss=base_rate_report.log_loss,
            mlp_brier=mlp_report.brier_score,
            markov_brier=markov_report.brier_score,
            base_rate_brier=base_rate_report.brier_score,
            reason="Zero walk-forward folds evaluated; locked to OBSERVE_ONLY.",
        )

    ll_fold_wins = sum(
        1 for f in folds if f.mlp_log_loss < min(f.markov_log_loss, f.base_log_loss)
    )
    bs_fold_wins = sum(
        1 for f in folds if f.mlp_brier < min(f.markov_brier, f.base_brier)
    )

    agg_ll_ok = mlp_report.log_loss < min(markov_report.log_loss, base_rate_report.log_loss)
    agg_bs_ok = mlp_report.brier_score < min(markov_report.brier_score, base_rate_report.brier_score)
    maj_ll_ok = ll_fold_wins > (total_folds / 2.0)
    maj_bs_ok = bs_fold_wins > (total_folds / 2.0)

    passed = agg_ll_ok and agg_bs_ok and maj_ll_ok and maj_bs_ok
    if passed:
        reason = (
            f"PASSED: MLP beats Base Rate and Lag-1 Markov on aggregate LL "
            f"({mlp_report.log_loss:.5f} < {min(markov_report.log_loss, base_rate_report.log_loss):.5f}), "
            f"Brier ({mlp_report.brier_score:.5f}), and majority of folds ({ll_fold_wins}/{total_folds} LL, {bs_fold_wins}/{total_folds} Brier)."
        )
    else:
        failures: list[str] = []
        if not agg_ll_ok:
            failures.append(
                f"agg log-loss {mlp_report.log_loss:.5f} >= best baseline {min(markov_report.log_loss, base_rate_report.log_loss):.5f}"
            )
        if not agg_bs_ok:
            failures.append(
                f"agg Brier {mlp_report.brier_score:.5f} >= best baseline {min(markov_report.brier_score, base_rate_report.brier_score):.5f}"
            )
        if not maj_ll_ok:
            failures.append(f"LL fold wins {ll_fold_wins}/{total_folds} <= 50%")
        if not maj_bs_ok:
            failures.append(f"Brier fold wins {bs_fold_wins}/{total_folds} <= 50%")
        reason = "FAILED (locked to OBSERVE_ONLY): " + "; ".join(failures)

    return BaselineGateResult(
        passed=passed,
        folds_beating_both_log_loss=ll_fold_wins,
        folds_beating_both_brier=bs_fold_wins,
        total_folds=total_folds,
        mlp_log_loss=mlp_report.log_loss,
        markov_log_loss=markov_report.log_loss,
        base_rate_log_loss=base_rate_report.log_loss,
        mlp_brier=mlp_report.brier_score,
        markov_brier=markov_report.brier_score,
        base_rate_brier=base_rate_report.brier_score,
        reason=reason,
    )


def run_walk_forward(
    ticks: Sequence[TickRecord],
    spec: ContractSpec,
    payout: float,
    train_window: int = 800,
    val_window: int = 200,
    test_window: int = 200,
    expanding: bool = False,
    min_edges: Sequence[float] = (0.0, 0.005, 0.01, 0.02, 0.03),
    active_min_edge: float = 0.01,
    safety_buffer: float = 0.0,
    min_ev: float = 0.0,
    hidden_dims: Sequence[int] = (24, 12),
    seed: int = 42,
) -> WalkForwardSummary:
    X, y, feature_names, t_indices = build_dataset(ticks, spec)
    profile = describe_contract_profile(spec, len(feature_names))
    n = len(X)
    min_needed = train_window + val_window + test_window
    if n < min_needed:
        raise ValueError(f"Need at least {min_needed} feature rows for walk-forward, got {n}")

    all_y_true: list[np.ndarray] = []
    all_p_mlp: list[np.ndarray] = []
    all_p_markov: list[np.ndarray] = []
    all_p_base: list[np.ndarray] = []
    folds: list[FoldMetric] = []

    cursor = train_window + val_window
    fold_idx = 0
    cum_pnl = 0.0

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

        f_mlp = evaluate_predictions(y_te, p_mlp, payout, active_min_edge, safety_buffer, min_ev, gate_passed=True)
        f_mk = evaluate_predictions(y_te, p_markov, payout, active_min_edge, safety_buffer, min_ev, gate_passed=True)
        f_bs = evaluate_predictions(y_te, p_base, payout, active_min_edge, safety_buffer, min_ev, gate_passed=True)
        cum_pnl += f_mlp.realized_pnl

        folds.append(
            FoldMetric(
                fold_index=fold_idx + 1,
                test_samples=len(y_te),
                mlp_log_loss=f_mlp.log_loss,
                markov_log_loss=f_mk.log_loss,
                base_log_loss=f_bs.log_loss,
                mlp_brier=f_mlp.brier_score,
                markov_brier=f_mk.brier_score,
                base_brier=f_bs.brier_score,
                mlp_ece=f_mlp.ece,
                markov_ece=f_mk.ece,
                base_ece=f_bs.ece,
                mlp_trades=f_mlp.n_trades,
                mlp_pnl=f_mlp.realized_pnl,
                cum_mlp_pnl=cum_pnl,
            )
        )

        all_y_true.append(y_te)
        all_p_mlp.append(p_mlp)
        all_p_markov.append(p_markov)
        all_p_base.append(p_base)

        cursor = test_end
        fold_idx += 1
        if test_end == n:
            break

    y_cat = np.concatenate(all_y_true)
    p_mlp_cat = np.concatenate(all_p_mlp)
    p_markov_cat = np.concatenate(all_p_markov)
    p_base_cat = np.concatenate(all_p_base)

    # First evaluate calibration metrics & compute formal baseline gate
    raw_mlp_rep = evaluate_predictions(y_cat, p_mlp_cat, payout, active_min_edge, safety_buffer, min_ev, gate_passed=True)
    markov_rep = evaluate_predictions(y_cat, p_markov_cat, payout, active_min_edge, safety_buffer, min_ev, gate_passed=True)
    base_rep = evaluate_predictions(y_cat, p_base_cat, payout, active_min_edge, safety_buffer, min_ev, gate_passed=True)

    gate = evaluate_baseline_gate(raw_mlp_rep, markov_rep, base_rep, folds)
    # Apply gate lock to realized backtest report (0 trades if gate FAILED)
    mlp_rep = evaluate_predictions(y_cat, p_mlp_cat, payout, active_min_edge, safety_buffer, min_ev, gate_passed=gate.passed)

    # Descriptive threshold sensitivity sweep (never used to select parameters or bypass gate)
    sweep: list[ThresholdSweepRow] = []
    for me in min_edges:
        rep = evaluate_predictions(y_cat, p_mlp_cat, payout, me, safety_buffer, min_ev, gate_passed=True)
        sweep.append(
            ThresholdSweepRow(
                min_edge=me,
                n_trades=rep.n_trades,
                trade_rate=rep.trade_rate,
                hit_rate=rep.hit_rate,
                realized_pnl=rep.realized_pnl,
                roi=rep.roi,
                n_wins=rep.n_wins,
                hit_rate_ci_low=rep.hit_rate_ci_low,
                hit_rate_ci_high=rep.hit_rate_ci_high,
                p_value_vs_base=rep.p_value_vs_base,
                p_value_vs_breakeven=rep.p_value_vs_breakeven,
            )
        )

    diagnostics = compute_symbol_diagnostics(ticks, symbol=spec.symbol)
    empirical_base = float(np.mean(y_cat)) if len(y_cat) > 0 else 0.5
    be_rate = break_even_prob(payout)
    oos_wins_all = int(np.sum(np.round(y_cat)))
    oos_base_stats = compute_hit_rate_stats(oos_wins_all, len(y_cat), empirical_base, be_rate)

    return WalkForwardSummary(
        n_folds=fold_idx,
        total_test_samples=len(y_cat),
        feature_profile=profile,
        mlp_report=mlp_rep,
        markov_report=markov_rep,
        base_rate_report=base_rep,
        baseline_gate=gate,
        folds=folds,
        threshold_sweep=sweep,
        diagnostics=diagnostics,
        raw_mlp_report=raw_mlp_rep,
        oos_base_hit_stats=oos_base_stats,
        empirical_base_rate=empirical_base,
        break_even_rate=be_rate,
    )


def serialize_walk_forward_result(
    summary: WalkForwardSummary,
    spec: ContractSpec,
    payout: float,
    extra_meta: Optional[dict] = None,
) -> dict:
    payload = {
        "schema_version": 1,
        "generated_at_epoch": int(time.time()),
        "symbol": spec.symbol,
        "spec": {
            "family": spec.family.value,
            "side": spec.side.value,
            "symbol": spec.symbol,
            "barrier": spec.barrier,
            "target_digit": spec.target_digit,
            "lookback": spec.lookback,
            "pip_size": spec.pip_size,
        },
        "payout": float(payout),
        "n_folds": summary.n_folds,
        "total_test_samples": summary.total_test_samples,
        "empirical_base_rate": summary.empirical_base_rate,
        "break_even_rate": summary.break_even_rate,
        "feature_profile": asdict(summary.feature_profile),
        "baseline_gate": asdict(summary.baseline_gate),
        "mlp_report": asdict(summary.mlp_report),
        "raw_mlp_report": asdict(summary.raw_mlp_report) if summary.raw_mlp_report is not None else None,
        "markov_report": asdict(summary.markov_report),
        "base_rate_report": asdict(summary.base_rate_report),
        "oos_base_hit_stats": summary.oos_base_hit_stats.to_dict() if summary.oos_base_hit_stats is not None else None,
        "diagnostics": summary.diagnostics.to_dict() if summary.diagnostics is not None else None,
        "folds": [asdict(f) for f in summary.folds],
        "threshold_sweep": [asdict(r) for r in summary.threshold_sweep],
    }
    if extra_meta:
        payload["meta"] = dict(extra_meta)
    return payload


def save_walk_forward_result(
    summary: WalkForwardSummary,
    spec: ContractSpec,
    payout: float,
    results_dir: Path | str = "results",
    extra_meta: Optional[dict] = None,
) -> Path:
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time())
    out_path = out_dir / f"{spec.symbol}_{spec.side.value}_{ts}_walkforward.json"
    data = serialize_walk_forward_result(summary, spec, payout, extra_meta=extra_meta)
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# Staking & Risk Guardrail Module (Offline Simulation Isolated from Live Loop)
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
    mode: Literal["flat_unit", "fractional_kelly", "isolated_martingale"] = "flat_unit",
    kelly_fraction: float = 0.25,
    max_risk_pct: float = 0.02,
    martingale_mult: float = 2.0,
    min_edge: float = 0.01,
    safety_buffer: float = 0.0,
) -> StakingOutcome:
    """
    Simulate bankroll trajectory with explicit HIT / BUST / TIMEOUT accounting.
    Note: `isolated_martingale` is strictly confined to offline simulation research
    and disabled in live/paper scoring engines.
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

        sig = decide_signal(
            p_hat,
            payout,
            min_edge=min_edge,
            min_ev=0.0,
            gate_passed=True,
            safety_buffer=safety_buffer,
        )
        if sig.action != "TRADE":
            continue

        if mode == "flat_unit":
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

    scale = 100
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
