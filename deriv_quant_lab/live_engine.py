from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import numpy as np

from deriv_quant_lab.backtest_and_walkforward import (
    BaselineGateResult,
    WalkForwardSummary,
    chronological_split,
    run_walk_forward,
    save_walk_forward_result,
)
from deriv_quant_lab.contracts import (
    ContractFamily,
    ContractSide,
    ContractSpec,
    HoldReason,
    LiveSizingMode,
    ProposalQuote,
    RolloutStage,
    TickRecord,
    compute_position_stake,
    decide_signal,
    resolve_contract_outcome,
)
from deriv_quant_lab.data_feed import (
    DEFAULT_DERIV_WS_ENDPOINT,
    DEFAULT_PIP_SIZES,
    DerivWebSocketError,
    DerivWebSocketFeed,
    SimulatedTickFeed,
    TickStore,
    WsConnectionState,
    WsPingResult,
)
from deriv_quant_lab.features import build_dataset, build_feature_vector_at
from deriv_quant_lab.model import (
    EmpiricalBaseRateBaseline,
    Lag1MarkovBaseline,
    ManualMLP,
    binary_log_loss,
)
from deriv_quant_lab.digit_softmax import (
    DigitSoftmaxComparisonSummary,
    DigitSoftmaxMLP,
    build_digit_softmax_dataset,
    run_digit_softmax_comparison,
    serialize_digit_softmax_comparison,
)


DEFAULT_SIDE_BY_CONTRACT = {
    ContractFamily.OVER_UNDER: ContractSide.OVER,
    ContractFamily.EVEN_ODD: ContractSide.EVEN,
    ContractFamily.MATCHES_DIFFERS: ContractSide.MATCH,
    ContractFamily.RISE_FALL: ContractSide.RISE,
}


@dataclass
class KillSwitchConfig:
    max_daily_loss: float = 5.0
    max_consecutive_losses: int = 4
    max_log_loss_degradation: float = 0.03
    min_calibration_samples: int = 20


class LiveQuantEngine:
    def __init__(
        self,
        spec: ContractSpec,
        min_edge: float = 0.01,
        safety_buffer: float = 0.0,
        min_ev: float = 0.0,
        retrain_every: int = 200,
        rollout_stage: RolloutStage = RolloutStage.STAGE_2_LIVE_OBSERVE,
        sizing_mode: LiveSizingMode = LiveSizingMode.FLAT_UNIT,
        bankroll: float = 100.0,
        base_stake: float = 1.0,
        kelly_fraction: float = 0.25,
        max_stake_fraction: float = 0.02,
        max_quote_age_sec: float = 5.0,
        kill_switch: Optional[KillSwitchConfig] = None,
        audit_dir: Path = Path("audit_logs"),
        results_dir: Optional[Path] = None,
    ) -> None:
        self.spec = spec
        self.min_edge = min_edge
        self.safety_buffer = safety_buffer
        self.min_ev = min_ev
        self.retrain_every = retrain_every
        self.rollout_stage = rollout_stage
        self.sizing_mode = sizing_mode
        self.bankroll = bankroll
        self.base_stake = base_stake
        self.kelly_fraction = kelly_fraction
        self.max_stake_fraction = max_stake_fraction
        self.max_quote_age_sec = max_quote_age_sec
        self.kill_switch = kill_switch or KillSwitchConfig()
        self.audit_dir = audit_dir
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir = results_dir

        self.ticks: list[TickRecord] = []
        self.mlp: Optional[ManualMLP] = None
        self.markov: Optional[Lag1MarkovBaseline] = None
        self.base_rate: Optional[EmpiricalBaseRateBaseline] = None
        self.gate_result: Optional[BaselineGateResult] = None
        self.last_wf_summary: Optional[WalkForwardSummary] = None
        self.last_result_path: Optional[Path] = None

        self.killed: bool = False
        self.kill_reason: str = ""
        self.consecutive_losses: int = 0
        self.daily_pnl: float = 0.0

        self.pending: Optional[dict] = None
        self.y_history: list[float] = []
        self.p_mlp_history: list[float] = []
        self.p_markov_history: list[float] = []
        self.p_base_history: list[float] = []
        self.realized_pnl: float = 0.0
        self.n_trades: int = 0
        self.ticks_since_retrain: int = 0

        self.csv_path = self.audit_dir / f"{spec.symbol}_{spec.side.value}_audit.csv"
        self.jsonl_path = self.audit_dir / f"{spec.symbol}_{spec.side.value}_audit.jsonl"
        self._init_csv()

    def _init_csv(self) -> None:
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "epoch_t",
                        "quote_t",
                        "digit_t",
                        "epoch_t1",
                        "quote_t1",
                        "digit_t1",
                        "rollout_stage",
                        "session_status",
                        "action",
                        "hold_reason",
                        "stake",
                        "p_mlp",
                        "p_markov",
                        "p_base",
                        "payout",
                        "break_even_p",
                        "edge",
                        "ev",
                        "outcome",
                        "trade_pnl",
                        "cum_pnl",
                        "is_simulated",
                    ]
                )

    @property
    def session_status(self) -> str:
        if self.killed:
            return "KILLED"
        if self.gate_result is None or not self.gate_result.passed:
            return "OBSERVE_ONLY"
        if self.rollout_stage == RolloutStage.STAGE_3_MICRO_PILOT:
            return "MICRO_PILOT_ACTIVE"
        if self.rollout_stage == RolloutStage.STAGE_2_LIVE_OBSERVE:
            return "LIVE_OBSERVE_ACTIVE"
        return "RESEARCH_STAGE_1"

    def evaluate_gate(self, payout: float, source_label: str = "live") -> BaselineGateResult:
        """Run strict walk-forward gate check on buffered historical ticks."""
        n_rows = max(0, len(self.ticks) - self.spec.lookback - 1)
        train_w = min(500, max(120, int(n_rows * 0.5)))
        val_w = min(150, max(40, int(n_rows * 0.15)))
        test_w = min(150, max(40, int(n_rows * 0.15)))
        wf = run_walk_forward(
            self.ticks,
            self.spec,
            payout=payout,
            train_window=train_w,
            val_window=val_w,
            test_window=test_w,
            active_min_edge=self.min_edge,
            safety_buffer=self.safety_buffer,
            min_ev=self.min_ev,
        )
        self.last_wf_summary = wf
        self.gate_result = wf.baseline_gate
        if self.results_dir is not None:
            self.last_result_path = save_walk_forward_result(
                wf,
                self.spec,
                payout=payout,
                results_dir=self.results_dir,
                extra_meta={"source": source_label, "rollout_stage": self.rollout_stage.value},
            )
        return wf.baseline_gate

    def fit_models(self, payout: Optional[float] = None, source_label: str = "live") -> None:
        if payout is not None and len(self.ticks) >= self.spec.lookback + 220:
            self.evaluate_gate(payout, source_label=source_label)
        X, y, _, t_indices = build_dataset(self.ticks, self.spec)
        (X_tr, y_tr, idx_tr), (X_val, y_val, _), _ = chronological_split(
            X, y, t_indices, train_frac=0.7, val_frac=0.299
        )
        self.mlp = ManualMLP(input_dim=X.shape[1], hidden_dims=(24, 12), activation="tanh", l2_reg=2e-3)
        self.mlp.fit(X_tr, y_tr, X_val, y_val, epochs=60, batch_size=64, patience=8)
        self.base_rate = EmpiricalBaseRateBaseline().fit(y_tr)
        self.markov = Lag1MarkovBaseline(self.spec).fit(self.ticks, idx_tr, y_tr)
        self.ticks_since_retrain = 0

    def _check_kill_switch(self) -> None:
        if self.killed:
            return
        if self.daily_pnl <= -abs(self.kill_switch.max_daily_loss):
            self.killed = True
            self.kill_reason = (
                f"Daily loss limit breached ({self.daily_pnl:+.2f} <= -{abs(self.kill_switch.max_daily_loss):.2f})"
            )
            return
        if self.consecutive_losses >= self.kill_switch.max_consecutive_losses:
            self.killed = True
            self.kill_reason = (
                f"Consecutive losses breached ({self.consecutive_losses} >= {self.kill_switch.max_consecutive_losses})"
            )
            return
        if len(self.y_history) >= self.kill_switch.min_calibration_samples:
            w = self.kill_switch.min_calibration_samples
            y_arr = np.asarray(self.y_history[-w:], dtype=np.float64)
            ll_mlp = binary_log_loss(y_arr, np.asarray(self.p_mlp_history[-w:], dtype=np.float64))
            ll_base = binary_log_loss(y_arr, np.asarray(self.p_base_history[-w:], dtype=np.float64))
            if ll_mlp - ll_base > self.kill_switch.max_log_loss_degradation:
                self.killed = True
                self.kill_reason = (
                    f"Rolling log-loss degraded ({ll_mlp:.4f} vs base {ll_base:.4f}, delta > {self.kill_switch.max_log_loss_degradation:.4f})"
                )

    def _persist_record(self, rec: dict) -> None:
        with self.jsonl_path.open("a") as jf:
            jf.write(json.dumps(rec) + "\n")
        with self.csv_path.open("a", newline="") as cf:
            writer = csv.writer(cf)
            writer.writerow(
                [
                    rec["epoch_t"],
                    rec["quote_t"],
                    rec["digit_t"],
                    rec["epoch_t1"],
                    rec["quote_t1"],
                    rec["digit_t1"],
                    rec["rollout_stage"],
                    rec["session_status"],
                    rec["action"],
                    rec["hold_reason"],
                    f"{rec['stake']:.4f}",
                    f"{rec['p_mlp']:.6f}",
                    f"{rec['p_markov']:.6f}",
                    f"{rec['p_base']:.6f}",
                    f"{rec['payout']:.4f}",
                    f"{rec['break_even_p']:.6f}",
                    f"{rec['edge']:.6f}",
                    f"{rec['ev']:.6f}",
                    rec["outcome"],
                    f"{rec['trade_pnl']:.4f}",
                    f"{rec['cum_pnl']:.4f}",
                    rec["is_simulated"],
                ]
            )

    def on_tick(
        self,
        tick: TickRecord,
        proposal: ProposalQuote,
        now_epoch: Optional[float] = None,
    ) -> Optional[dict]:
        # Live-buffer epoch deduplication: ignore duplicates and out-of-order ticks
        if self.ticks and tick.epoch <= self.ticks[-1].epoch:
            return None

        self.ticks.append(tick)
        resolved_audit: Optional[dict] = None

        # 1. Resolve pending prediction from tick t against newly arrived tick t+1
        if self.pending is not None:
            prev_tick: TickRecord = self.pending["tick"]
            outcome = resolve_contract_outcome(prev_tick, tick, self.spec)
            trade_pnl = 0.0
            if self.pending["action"] == "TRADE":
                stake = float(self.pending["stake"])
                self.n_trades += 1
                trade_pnl = stake * (self.pending["payout"] - 1.0) if outcome == 1 else -stake
                self.realized_pnl += trade_pnl
                self.daily_pnl += trade_pnl
                self.bankroll = max(0.0, self.bankroll + trade_pnl)
                if outcome == 1:
                    self.consecutive_losses = 0
                else:
                    self.consecutive_losses += 1

            self.y_history.append(float(outcome))
            self.p_mlp_history.append(self.pending["p_mlp"])
            self.p_markov_history.append(self.pending["p_markov"])
            self.p_base_history.append(self.pending["p_base"])

            self._check_kill_switch()

            resolved_audit = {
                "epoch_t": prev_tick.epoch,
                "quote_t": prev_tick.quote,
                "digit_t": prev_tick.last_digit,
                "epoch_t1": tick.epoch,
                "quote_t1": tick.quote,
                "digit_t1": tick.last_digit,
                "rollout_stage": self.rollout_stage.value,
                "session_status": self.session_status,
                "action": self.pending["action"],
                "hold_reason": self.pending["hold_reason"],
                "stake": self.pending["stake"],
                "p_mlp": self.pending["p_mlp"],
                "p_markov": self.pending["p_markov"],
                "p_base": self.pending["p_base"],
                "payout": self.pending["payout"],
                "break_even_p": self.pending["break_even_p"],
                "edge": self.pending["edge"],
                "ev": self.pending["ev"],
                "outcome": outcome,
                "trade_pnl": trade_pnl,
                "cum_pnl": self.realized_pnl,
                "is_simulated": proposal.is_simulated,
            }
            self._persist_record(resolved_audit)

        # 2. Periodic chronological retrain
        self.ticks_since_retrain += 1
        if self.mlp is None or (self.retrain_every > 0 and self.ticks_since_retrain >= self.retrain_every):
            if len(self.ticks) >= max(100, self.spec.lookback + 40):
                self.fit_models(payout=proposal.payout)

        # 3. Score current tick t for upcoming tick t+1
        if self.mlp is not None and self.markov is not None and self.base_rate is not None:
            t_idx = len(self.ticks) - 1
            x_vec, _ = build_feature_vector_at(self.ticks, t_idx, self.spec)
            p_mlp = float(self.mlp.predict_proba(x_vec.reshape(1, -1))[0])
            p_markov = float(self.markov.predict_proba(self.ticks, [t_idx])[0])
            p_base = float(self.base_rate.predict_proba(1)[0])

            gate_passed = bool(self.gate_result is not None and self.gate_result.passed)
            current_ts = now_epoch if now_epoch is not None else time.time()
            quote_age = max(0.0, current_ts - proposal.timestamp) if not proposal.is_simulated else 0.0

            rec_stake = compute_position_stake(
                prob=p_mlp,
                payout=proposal.payout,
                bankroll=self.bankroll,
                base_stake=self.base_stake,
                sizing_mode=self.sizing_mode,
                kelly_fraction=self.kelly_fraction,
                max_stake_fraction=self.max_stake_fraction,
            )

            sig = decide_signal(
                prob=p_mlp,
                payout=proposal.payout,
                min_edge=self.min_edge,
                min_ev=self.min_ev,
                gate_passed=gate_passed,
                quote_age_sec=quote_age,
                max_quote_age_sec=self.max_quote_age_sec,
                safety_buffer=self.safety_buffer,
                killed=self.killed,
                recommended_stake=rec_stake,
                rollout_stage=self.rollout_stage,
            )

            # Only STAGE_3_MICRO_PILOT emits TRADE; earlier stages emit OBSERVE with stake=0.0
            self.pending = {
                "tick": tick,
                "action": sig.action,
                "hold_reason": sig.hold_reason.value,
                "stake": sig.recommended_stake if sig.action == "TRADE" else 0.0,
                "p_mlp": p_mlp,
                "p_markov": p_markov,
                "p_base": p_base,
                "payout": proposal.payout,
                "break_even_p": sig.break_even_p,
                "edge": sig.edge,
                "ev": sig.expected_value,
            }
        return resolved_audit

    def rolling_calibration_line(self) -> str:
        if len(self.y_history) < 5:
            return f"status={self.session_status} | warming calibration..."
        y_arr = np.asarray(self.y_history[-200:], dtype=np.float64)
        ll_mlp = binary_log_loss(y_arr, np.asarray(self.p_mlp_history[-200:], dtype=np.float64))
        ll_mk = binary_log_loss(y_arr, np.asarray(self.p_markov_history[-200:], dtype=np.float64))
        ll_bs = binary_log_loss(y_arr, np.asarray(self.p_base_history[-200:], dtype=np.float64))
        return (
            f"status={self.session_status} | n={len(self.y_history)} | "
            f"LL(MLP)={ll_mlp:.4f} vs Markov={ll_mk:.4f} / Base={ll_bs:.4f} | "
            f"Trades={self.n_trades} PnL={self.realized_pnl:+.2f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deriv Quant Lab Live Scoring Engine")
    parser.add_argument("--symbol", default="R_100", help="Deriv synthetic index symbol (e.g. R_100, R_50)")
    parser.add_argument(
        "--contract",
        default="over_under",
        choices=[c.value for c in ContractFamily],
        help="Contract family",
    )
    parser.add_argument("--side", default=None, help="Explicit Deriv contract_type (e.g. DIGITOVER, CALL)")
    parser.add_argument("--barrier", type=int, default=4, help="Over/Under digit barrier (0-9)")
    parser.add_argument("--digit", type=int, default=5, help="Target digit for Matches/Differs (0-9)")
    parser.add_argument("--lookback", type=int, default=12, help="Causal feature lookback ticks")
    parser.add_argument("--min-edge", type=float, default=0.01, help="Minimum edge above break_even_p")
    parser.add_argument("--safety-buffer", type=float, default=0.0, help="Optional extra probability buffer")
    parser.add_argument("--min-ev", type=float, default=0.0, help="Minimum EV per $1 stake")
    parser.add_argument("--retrain-every", type=int, default=200, help="Chronological retrain cadence in ticks")
    parser.add_argument(
        "--stage",
        default=RolloutStage.STAGE_2_LIVE_OBSERVE.value,
        choices=[s.value for s in RolloutStage],
        help="Rollout stage",
    )
    parser.add_argument(
        "--sizing",
        default=LiveSizingMode.FLAT_UNIT.value,
        choices=[m.value for m in LiveSizingMode],
        help="Conservative live/paper sizing mode",
    )
    parser.add_argument("--bankroll", type=float, default=100.0, help="Session bankroll ($)")
    parser.add_argument("--base-stake", type=float, default=1.0, help="Base unit stake ($)")
    parser.add_argument("--max-daily-loss", type=float, default=5.0, help="Kill-switch max daily loss ($)")
    parser.add_argument("--max-consec-losses", type=int, default=4, help="Kill-switch max consecutive losses")
    parser.add_argument("--history-count", type=int, default=1200, help="Initial historical tick count")
    parser.add_argument("--app-id", default="1089", help="Deriv App ID for live WebSocket")
    parser.add_argument(
        "--ws-url",
        default=DEFAULT_DERIV_WS_ENDPOINT,
        help=f"Deriv WebSocket endpoint URL (default: {DEFAULT_DERIV_WS_ENDPOINT})",
    )
    parser.add_argument(
        "--ws-retries",
        type=int,
        default=3,
        help="Max bounded retry attempts for RPC / --check-ws handshake",
    )
    parser.add_argument(
        "--max-quote-age",
        type=float,
        default=5.0,
        help="Max proposal/quote age in seconds before stale_quote gate forces HOLD",
    )
    parser.add_argument(
        "--check-ws",
        action="store_true",
        help="Run WebSocket ping self-test against --ws-url and --app-id, then exit",
    )
    parser.add_argument("--audit-dir", default="audit_logs", help="Directory for CSV/JSONL audit logs")
    parser.add_argument("--data-dir", default="data", help="Directory for persistent tick CSV storage")
    parser.add_argument("--results-dir", default="results", help="Directory for saved walk-forward JSON summaries")
    parser.add_argument(
        "--walkforward",
        action="store_true",
        help="Run per-symbol data diagnostics + chronological walk-forward (reloads data/{symbol}_ticks.csv if available), save JSON to results/, and exit",
    )
    parser.add_argument(
        "--collect-ticks",
        type=int,
        default=0,
        help="Optional target total ticks to collect/backfill into data/{symbol}_ticks.csv, print digit counts, and exit",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run explicit synthetic simulation mode (no live WebSocket fallback)",
    )
    parser.add_argument("--sim-ticks", type=int, default=50, help="Number of ticks to stream in --simulate mode")
    return parser.parse_args()


def format_walkforward_stats_lines(summary: WalkForwardSummary) -> list[str]:
    lines: list[str] = []
    diag = summary.diagnostics
    if diag is not None:
        ret_acf_str = ", ".join(f"{v:+.4f}" for v in diag.return_autocorr_lags)
        dig_acf_str = ", ".join(f"{v:+.4f}" for v in diag.digit_autocorr_lags)
        lines.append(
            f"[DATA DIAG] symbol={diag.symbol} n={diag.n_ticks} digits={diag.digit_counts}"
        )
        lines.append(
            f"[DATA DIAG] uniform chi2={diag.uniform_chi2:.3f} (df={diag.uniform_df}, p={diag.uniform_p_value:.4f}) | "
            f"10x10 transition chi2={diag.transition_chi2:.3f} (df={diag.transition_df}, p={diag.transition_p_value:.4f})"
        )
        lines.append(
            f"[DATA DIAG] ret_acf(1..5)=[{ret_acf_str}] LB_Q={diag.return_ljung_box_q:.3f} (p={diag.return_ljung_box_p_value:.4f}) | "
            f"dig_acf(1..5)=[{dig_acf_str}] LB_Q={diag.digit_ljung_box_q:.3f} (p={diag.digit_ljung_box_p_value:.4f})"
        )

    def fmt_rep(label: str, rep) -> str:
        if rep.n_trades <= 0:
            return f"[OOS STATS] {label}: trades=0/{rep.n_samples} | hit=N/A | LL={rep.log_loss:.5f} Brier={rep.brier_score:.5f}"
        return (
            f"[OOS STATS] {label}: wins={rep.n_wins}/{rep.n_trades} (N={rep.n_samples}) "
            f"hit={rep.hit_rate:.2%} 95%CI=[{rep.hit_rate_ci_low:.2%}, {rep.hit_rate_ci_high:.2%}] "
            f"p_base={rep.p_value_vs_base:.4f} p_be={rep.p_value_vs_breakeven:.4f} | "
            f"LL={rep.log_loss:.5f} Brier={rep.brier_score:.5f}"
        )

    lines.append(
        f"[OOS REF] folds={summary.n_folds} test_samples={summary.total_test_samples} "
        f"empirical_base={summary.empirical_base_rate:.4f} break_even={summary.break_even_rate:.4f}"
    )
    lines.append(fmt_rep("MLP(gated)", summary.mlp_report))
    if summary.raw_mlp_report is not None:
        lines.append(fmt_rep("MLP(raw_signal)", summary.raw_mlp_report))
    lines.append(fmt_rep("Markov", summary.markov_report))
    lines.append(fmt_rep("BaseRate", summary.base_rate_report))
    return lines


def format_digit_softmax_lines(comp: DigitSoftmaxComparisonSummary) -> list[str]:
    lines: list[str] = [
        f"[DIGIT-SOFTMAX 10-CLASS] folds={comp.n_folds} test_samples={comp.total_test_samples}"
    ]
    for rep in (comp.softmax_multiclass, comp.markov10_multiclass, comp.uniform_multiclass):
        st = rep.top1_stats
        lines.append(
            f"[10-CLASS] {rep.model_name}: LL={rep.log_loss:.5f} (ref ln10={rep.uniform_log_loss_ref:.5f}) | "
            f"top1={rep.top1_correct}/{rep.n_samples} ({rep.top1_accuracy:.2%}) "
            f"95%CI=[{st.ci_low:.2%}, {st.ci_high:.2%}] p_vs_10%={st.p_value_vs_base:.4f} | "
            f"OvR_ECE={rep.ovr_ece:.4%} Top_ECE={rep.top_class_ece:.4%}"
        )
    lines.append(
        f"[HEAD-TO-HEAD GATE] BinaryManualMLP={'PASSED' if comp.binary_mlp_gate.passed else 'FAILED'} "
        f"({comp.binary_mlp_gate.folds_beating_both_log_loss}/{comp.binary_mlp_gate.total_folds} LL folds) | "
        f"DigitSoftmaxMLP(Marg)={'PASSED' if comp.softmax_marginalized_gate.passed else 'FAILED'} "
        f"({comp.softmax_marginalized_gate.folds_beating_both_log_loss}/{comp.softmax_marginalized_gate.total_folds} LL folds)"
    )
    for label, rep in (
        ("BinaryManualMLP(raw)", comp.raw_binary_mlp_report),
        ("DigitSoftmaxMLP(marg_raw)", comp.raw_softmax_marginalized_report),
        ("Lag1Markov(binary)", comp.markov_binary_report),
        ("Markov10x10(marg)", comp.markov10_marginalized_report),
        ("BaseRate", comp.base_rate_report),
    ):
        hit_str = (
            f"{rep.n_wins}/{rep.n_trades} ({rep.hit_rate:.2%}, CI=[{rep.hit_rate_ci_low:.2%}, {rep.hit_rate_ci_high:.2%}], p_base={rep.p_value_vs_base:.4f})"
            if rep.n_trades > 0
            else f"0/{rep.n_samples}"
        )
        lines.append(
            f"[HEAD-TO-HEAD BIN] {label}: LL={rep.log_loss:.5f} Brier={rep.brier_score:.5f} "
            f"ECE={rep.ece:.4%} | sig={hit_str}"
        )
    return lines


def _run_and_save_digit_softmax_walkforward(
    ticks: list[TickRecord],
    spec: ContractSpec,
    payout: float,
    results_dir: Path,
    min_edge: float,
    safety_buffer: float,
    min_ev: float,
) -> Optional[tuple[DigitSoftmaxComparisonSummary, Path, Path, Path]]:
    if spec.family == ContractFamily.RISE_FALL:
        return None
    n_rows = max(0, len(ticks) - spec.lookback - 1)
    train_w = min(500, max(120, int(n_rows * 0.5)))
    val_w = min(150, max(40, int(n_rows * 0.15)))
    test_w = min(150, max(40, int(n_rows * 0.15)))
    if n_rows < train_w + val_w + test_w:
        return None

    comp = run_digit_softmax_comparison(
        ticks,
        spec,
        payout=payout,
        train_window=train_w,
        val_window=val_w,
        test_window=test_w,
        active_min_edge=min_edge,
        safety_buffer=safety_buffer,
        min_ev=min_ev,
    )

    X_dig, y_dig, t_idx_dig = build_digit_softmax_dataset(ticks, lookback=spec.lookback)
    (X_tr, y_tr, idx_tr), (X_val, y_val, _), _ = chronological_split(
        X_dig, y_dig, t_idx_dig, train_frac=0.7, val_frac=0.299
    )
    ckpt = DigitSoftmaxMLP(lookback=spec.lookback, hidden_dims=(32, 16), activation="tanh", l2_reg=2e-3, lr=1.5e-3)
    ckpt.fit(
        X_tr,
        y_tr,
        X_val,
        y_val,
        epochs=60,
        batch_size=64,
        patience=8,
        epoch_range=(ticks[idx_tr[0]].epoch, ticks[idx_tr[-1]].epoch),
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time())
    stem = f"{spec.symbol}_{spec.side.value}_{ts}_digit_softmax"
    comp_path = results_dir / f"{stem}_comparison.json"
    comp_path.write_text(
        json.dumps(serialize_digit_softmax_comparison(comp, spec, payout), indent=2),
        encoding="utf-8",
    )
    json_ckpt = ckpt.save_checkpoint(results_dir / f"{stem}_checkpoint.json")
    npz_ckpt = ckpt.save_checkpoint(results_dir / f"{stem}_checkpoint.npz")
    return comp, comp_path, json_ckpt, npz_ckpt


def _print_ws_state(state: WsConnectionState) -> None:
    extra = []
    if state.status_code is not None:
        extra.append(f"http={state.status_code}")
    if state.close_code is not None:
        extra.append(f"close={state.close_code}")
    if state.next_retry_sec is not None:
        extra.append(f"backoff={state.next_retry_sec:.2f}s")
    suffix = f" ({', '.join(extra)})" if extra else ""
    print(f"[WS STATE] {state.label} | url={state.url}{suffix}")


async def run_ws_check(
    app_id: str = "1089",
    ws_url: str = DEFAULT_DERIV_WS_ENDPOINT,
    max_retries: int = 3,
    feed: Optional[DerivWebSocketFeed] = None,
) -> tuple[int, WsPingResult]:
    client = feed or DerivWebSocketFeed(
        app_id=app_id,
        endpoint=ws_url,
        max_retries=max_retries,
        on_state_change=_print_ws_state,
    )
    try:
        result = await client.ping_check()
    finally:
        await client.close()

    if result.ok:
        print(
            f"[WS CHECK OK] url={result.url} | attempts={result.attempts} | "
            f"pong_latency_ms={result.latency_ms:.2f} | {result.detail}"
        )
        return 0, result

    code_parts = []
    if result.status_code is not None:
        code_parts.append(f"http_status={result.status_code}")
    if result.close_code is not None:
        code_parts.append(f"close_code={result.close_code}")
    code_str = " ".join(code_parts) if code_parts else "status=unknown"
    print(
        f"[WS CHECK FAILED] url={result.url} | attempts={result.attempts} | {code_str} | {result.detail}",
        file=sys.stderr,
    )
    if result.hint:
        print(f"[WS CHECK HINT] {result.hint}", file=sys.stderr)
    return 1, result


async def run_cli(args: argparse.Namespace) -> int:
    if args.check_ws:
        exit_code, _ = await run_ws_check(
            app_id=args.app_id,
            ws_url=args.ws_url,
            max_retries=args.ws_retries,
        )
        return exit_code

    family = ContractFamily(args.contract)
    side = ContractSide(args.side) if args.side else DEFAULT_SIDE_BY_CONTRACT[family]
    pip_size = DEFAULT_PIP_SIZES.get(args.symbol, 2)

    spec = ContractSpec(
        family=family,
        side=side,
        symbol=args.symbol,
        barrier=args.barrier,
        target_digit=args.digit,
        lookback=args.lookback,
        pip_size=pip_size,
    )
    spec.validate()

    engine = LiveQuantEngine(
        spec=spec,
        min_edge=args.min_edge,
        safety_buffer=args.safety_buffer,
        min_ev=args.min_ev,
        retrain_every=args.retrain_every,
        rollout_stage=RolloutStage(args.stage),
        sizing_mode=LiveSizingMode(args.sizing),
        bankroll=args.bankroll,
        base_stake=args.base_stake,
        max_quote_age_sec=args.max_quote_age,
        kill_switch=KillSwitchConfig(
            max_daily_loss=args.max_daily_loss,
            max_consecutive_losses=args.max_consec_losses,
        ),
        audit_dir=Path(args.audit_dir),
        results_dir=Path(args.results_dir) if args.results_dir else None,
    )

    if args.simulate:
        print(f"[SIMULATION MODE] Symbol={spec.symbol} Contract={spec.side.value} Stage={engine.rollout_stage.value}")
        sim_feed = SimulatedTickFeed(symbol=spec.symbol, pip_size=pip_size)
        engine.ticks = sim_feed.generate_history(count=args.history_count)
        proposal = sim_feed.get_simulated_proposal(spec, stake=1.0)
        engine.fit_models(payout=proposal.payout, source_label="simulate")
        print(f"[GATE] {engine.gate_result.reason if engine.gate_result else 'N/A'}")
        if engine.last_wf_summary is not None:
            for line in format_walkforward_stats_lines(engine.last_wf_summary):
                print(line)
        if engine.last_result_path is not None:
            print(f"[RESULTS SAVED] {engine.last_result_path}")
        if args.walkforward:
            ds_out = _run_and_save_digit_softmax_walkforward(
                engine.ticks,
                engine.spec,
                proposal.payout,
                Path(args.results_dir),
                args.min_edge,
                args.safety_buffer,
                args.min_ev,
            )
            if ds_out is not None:
                comp, comp_path, json_ckpt, npz_ckpt = ds_out
                for line in format_digit_softmax_lines(comp):
                    print(line)
                print(f"[DIGIT-SOFTMAX SAVED] comparison={comp_path} ckpt_json={json_ckpt} ckpt_npz={npz_ckpt}")
            return 0
        count = 0
        async for tk in sim_feed.stream_ticks(interval_sec=0.05):
            audit = engine.on_tick(tk, proposal)
            if audit is not None:
                print(
                    f"[SIM] t={audit['epoch_t1']} q={audit['quote_t1']:.{pip_size}f} "
                    f"d={audit['digit_t1']} | {audit['action']}({audit['hold_reason']}) p={audit['p_mlp']:.4f} "
                    f"be={audit['break_even_p']:.4f} ev={audit['ev']:+.4f} y={audit['outcome']} | {engine.rolling_calibration_line()}"
                )
            count += 1
            if count >= args.sim_ticks:
                break
        return 0

    tick_store = TickStore(spec.symbol, data_dir=args.data_dir)
    if args.walkforward:
        cached = tick_store.load_ticks()
        if len(cached) >= max(args.history_count, spec.lookback + 220):
            feed = DerivWebSocketFeed(
                app_id=args.app_id,
                endpoint=args.ws_url,
                max_retries=args.ws_retries,
                on_state_change=_print_ws_state,
            )
            try:
                resolved_pip = await feed.fetch_pip_size(spec.symbol)
                spec = ContractSpec(
                    family=spec.family,
                    side=spec.side,
                    symbol=spec.symbol,
                    barrier=spec.barrier,
                    target_digit=spec.target_digit,
                    lookback=spec.lookback,
                    pip_size=resolved_pip,
                )
                engine.spec = spec
                proposal = await feed.fetch_proposal(spec, stake=1.0)
            finally:
                await feed.close()
            engine.ticks = cached
            engine.fit_models(payout=proposal.payout, source_label="csv_store")
            print(f"[WALKFORWARD] Loaded {len(cached)} real ticks from {tick_store.csv_path}")
            print(f"[GATE] {engine.gate_result.reason if engine.gate_result else 'N/A'}")
            if engine.last_wf_summary is not None:
                for line in format_walkforward_stats_lines(engine.last_wf_summary):
                    print(line)
            if engine.last_result_path is not None:
                print(f"[RESULTS SAVED] {engine.last_result_path}")
            ds_out = _run_and_save_digit_softmax_walkforward(
                engine.ticks,
                engine.spec,
                proposal.payout,
                Path(args.results_dir),
                args.min_edge,
                args.safety_buffer,
                args.min_ev,
            )
            if ds_out is not None:
                comp, comp_path, json_ckpt, npz_ckpt = ds_out
                for line in format_digit_softmax_lines(comp):
                    print(line)
                print(f"[DIGIT-SOFTMAX SAVED] comparison={comp_path} ckpt_json={json_ckpt} ckpt_npz={npz_ckpt}")
            return 0

    feed = DerivWebSocketFeed(
        app_id=args.app_id,
        endpoint=args.ws_url,
        max_retries=args.ws_retries,
        on_state_change=_print_ws_state,
    )
    try:
        resolved_pip = await feed.fetch_pip_size(spec.symbol)
        spec = ContractSpec(
            family=spec.family,
            side=spec.side,
            symbol=spec.symbol,
            barrier=spec.barrier,
            target_digit=spec.target_digit,
            lookback=spec.lookback,
            pip_size=resolved_pip,
        )
        engine.spec = spec
        target_history = max(args.history_count, args.collect_ticks) if args.collect_ticks > 0 else args.history_count
        print(
            f"[LIVE DERIV WS] Streaming {target_history} historical + live ticks for {spec.symbol} "
            f"(pip_size={resolved_pip}, url={feed.url}, store={tick_store.csv_path})..."
        )

        proposal: Optional[ProposalQuote] = None
        tick_counter = 0
        last_tick_wall_ts: Optional[float] = None

        async for kind, payload_data, stream_pip in feed.stream_ticks_with_history(
            spec.symbol,
            history_count=target_history,
            pip_size=resolved_pip,
            store=tick_store,
        ):
            if stream_pip != spec.pip_size:
                spec = ContractSpec(
                    family=spec.family,
                    side=spec.side,
                    symbol=spec.symbol,
                    barrier=spec.barrier,
                    target_digit=spec.target_digit,
                    lookback=spec.lookback,
                    pip_size=stream_pip,
                )
                engine.spec = spec

            if kind == "history":
                engine.ticks = list(payload_data)
                if args.collect_ticks > 0 and len(engine.ticks) >= args.collect_ticks:
                    counts = [0] * 10
                    for t_rec in engine.ticks:
                        counts[t_rec.last_digit] += 1
                    print(
                        f"[COLLECT COMPLETE] symbol={spec.symbol} total_ticks={len(engine.ticks)} "
                        f"file={tick_store.csv_path} digit_counts={counts}"
                    )
                    return 0
                proposal = await feed.fetch_proposal(spec, stake=1.0)
                engine.fit_models(payout=proposal.payout, source_label="live")
                print(f"[GATE] {engine.gate_result.reason if engine.gate_result else 'N/A'}")
                print(
                    f"[LIVE PROPOSAL] {spec.side.value} payout={proposal.payout:.4f} break_even_p={proposal.break_even_p:.4f}"
                )
                if engine.last_wf_summary is not None:
                    for line in format_walkforward_stats_lines(engine.last_wf_summary):
                        print(line)
                if engine.last_result_path is not None:
                    print(f"[RESULTS SAVED] {engine.last_result_path}")
                if args.walkforward:
                    ds_out = _run_and_save_digit_softmax_walkforward(
                        engine.ticks,
                        engine.spec,
                        proposal.payout,
                        Path(args.results_dir),
                        args.min_edge,
                        args.safety_buffer,
                        args.min_ev,
                    )
                    if ds_out is not None:
                        comp, comp_path, json_ckpt, npz_ckpt = ds_out
                        for line in format_digit_softmax_lines(comp):
                            print(line)
                        print(f"[DIGIT-SOFTMAX SAVED] comparison={comp_path} ckpt_json={json_ckpt} ckpt_npz={npz_ckpt}")
                    return 0
                continue

            tk: TickRecord = payload_data
            if proposal is None:
                proposal = await feed.fetch_proposal(spec, stake=1.0)

            now_wall = time.time()
            tick_counter += 1
            tick_gap = (now_wall - last_tick_wall_ts) if last_tick_wall_ts is not None else 0.0
            last_tick_wall_ts = now_wall

            effective_now = now_wall
            if tick_gap > args.max_quote_age:
                # Preserve stale_quote safety gate whenever quotes pause or reconnect
                effective_now = max(now_wall, proposal.timestamp + tick_gap)

            audit = engine.on_tick(tk, proposal, now_epoch=effective_now)

            if args.collect_ticks > 0 and len(engine.ticks) >= args.collect_ticks:
                counts = [0] * 10
                for t_rec in engine.ticks:
                    counts[t_rec.last_digit] += 1
                print(
                    f"[COLLECT COMPLETE] symbol={spec.symbol} total_ticks={len(engine.ticks)} "
                    f"file={tick_store.csv_path} digit_counts={counts}"
                )
                return 0

            if tick_counter % 15 == 0 or (now_wall - proposal.timestamp) > args.max_quote_age:
                try:
                    proposal = await feed.fetch_proposal(spec, stake=1.0)
                except DerivWebSocketError as prop_err:
                    print(f"[PROPOSAL WARN] {prop_err} (retaining stale_quote check)", file=sys.stderr)

            if audit is not None:
                print(
                    f"[LIVE] t={audit['epoch_t1']} q={audit['quote_t1']:.{spec.pip_size}f} "
                    f"d={audit['digit_t1']} | {audit['action']}({audit['hold_reason']}) p={audit['p_mlp']:.4f} "
                    f"be={audit['break_even_p']:.4f} ev={audit['ev']:+.4f} y={audit['outcome']} | {engine.rolling_calibration_line()}"
                )
    except DerivWebSocketError as err:
        print(f"[LIVE WS ERROR] {err}", file=sys.stderr)
        if err.hint:
            print(f"[LIVE WS HINT] {err.hint}", file=sys.stderr)
        return 1
    finally:
        await feed.close()
    return 0


def main() -> None:
    args = parse_args()
    exit_code = asyncio.run(run_cli(args))
    if exit_code != 0:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
