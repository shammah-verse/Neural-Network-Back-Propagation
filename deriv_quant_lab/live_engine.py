from __future__ import annotations

import argparse
import asyncio
import csv
import json
from pathlib import Path
from typing import Optional
import numpy as np

from deriv_quant_lab.backtest_and_walkforward import chronological_split
from deriv_quant_lab.contracts import (
    ContractFamily,
    ContractSide,
    ContractSpec,
    ProposalQuote,
    TickRecord,
    decide_signal,
    resolve_contract_outcome,
)
from deriv_quant_lab.data_feed import DEFAULT_PIP_SIZES, DerivWebSocketFeed, SimulatedTickFeed
from deriv_quant_lab.features import build_dataset, build_feature_vector_at
from deriv_quant_lab.model import (
    EmpiricalBaseRateBaseline,
    Lag1MarkovBaseline,
    ManualMLP,
    binary_log_loss,
)


DEFAULT_SIDE_BY_CONTRACT = {
    ContractFamily.OVER_UNDER: ContractSide.OVER,
    ContractFamily.EVEN_ODD: ContractSide.EVEN,
    ContractFamily.MATCHES_DIFFERS: ContractSide.MATCH,
    ContractFamily.RISE_FALL: ContractSide.RISE,
}


class LiveQuantEngine:
    def __init__(
        self,
        spec: ContractSpec,
        min_edge: float = 0.01,
        safety_buffer: float = 0.005,
        min_ev: float = 0.0,
        retrain_every: int = 200,
        audit_dir: Path = Path("audit_logs"),
    ) -> None:
        self.spec = spec
        self.min_edge = min_edge
        self.safety_buffer = safety_buffer
        self.min_ev = min_ev
        self.retrain_every = retrain_every
        self.audit_dir = audit_dir
        self.audit_dir.mkdir(parents=True, exist_ok=True)

        self.ticks: list[TickRecord] = []
        self.mlp: Optional[ManualMLP] = None
        self.markov: Optional[Lag1MarkovBaseline] = None
        self.base_rate: Optional[EmpiricalBaseRateBaseline] = None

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
                        "action",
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

    def fit_models(self) -> None:
        X, y, _, t_indices = build_dataset(self.ticks, self.spec)
        (X_tr, y_tr, idx_tr), (X_val, y_val, _), _ = chronological_split(
            X, y, t_indices, train_frac=0.7, val_frac=0.299
        )
        self.mlp = ManualMLP(input_dim=X.shape[1], hidden_dims=(32, 16), activation="tanh", l2_reg=2e-3)
        self.mlp.fit(X_tr, y_tr, X_val, y_val, epochs=60, batch_size=64, patience=8)
        self.base_rate = EmpiricalBaseRateBaseline().fit(y_tr)
        self.markov = Lag1MarkovBaseline(self.spec).fit(self.ticks, idx_tr, y_tr)
        self.ticks_since_retrain = 0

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
                    rec["action"],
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

    def on_tick(self, tick: TickRecord, proposal: ProposalQuote) -> Optional[dict]:
        self.ticks.append(tick)
        resolved_audit: Optional[dict] = None

        # 1. Resolve pending prediction from tick t against newly arrived tick t+1
        if self.pending is not None:
            prev_tick: TickRecord = self.pending["tick"]
            outcome = resolve_contract_outcome(prev_tick, tick, self.spec)
            trade_pnl = 0.0
            if self.pending["action"] == "TRADE":
                self.n_trades += 1
                trade_pnl = (self.pending["payout"] - 1.0) if outcome == 1 else -1.0
                self.realized_pnl += trade_pnl

            self.y_history.append(float(outcome))
            self.p_mlp_history.append(self.pending["p_mlp"])
            self.p_markov_history.append(self.pending["p_markov"])
            self.p_base_history.append(self.pending["p_base"])

            resolved_audit = {
                "epoch_t": prev_tick.epoch,
                "quote_t": prev_tick.quote,
                "digit_t": prev_tick.last_digit,
                "epoch_t1": tick.epoch,
                "quote_t1": tick.quote,
                "digit_t1": tick.last_digit,
                "action": self.pending["action"],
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
                self.fit_models()

        # 3. Score current tick t for upcoming tick t+1
        if self.mlp is not None and self.markov is not None and self.base_rate is not None:
            t_idx = len(self.ticks) - 1
            x_vec, _ = build_feature_vector_at(self.ticks, t_idx, self.spec)
            p_mlp = float(self.mlp.predict_proba(x_vec.reshape(1, -1))[0])
            p_markov = float(self.markov.predict_proba(self.ticks, [t_idx])[0])
            p_base = float(self.base_rate.predict_proba(1)[0])

            sig = decide_signal(
                prob=p_mlp,
                payout=proposal.payout,
                min_edge=self.min_edge,
                safety_buffer=self.safety_buffer,
                min_ev=self.min_ev,
            )
            self.pending = {
                "tick": tick,
                "action": sig.action,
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
            return "warming calibration window..."
        y_arr = np.asarray(self.y_history[-200:], dtype=np.float64)
        ll_mlp = binary_log_loss(y_arr, np.asarray(self.p_mlp_history[-200:], dtype=np.float64))
        ll_mk = binary_log_loss(y_arr, np.asarray(self.p_markov_history[-200:], dtype=np.float64))
        ll_bs = binary_log_loss(y_arr, np.asarray(self.p_base_history[-200:], dtype=np.float64))
        return (
            f"n={len(self.y_history)} | LL(MLP)={ll_mlp:.4f} vs "
            f"Markov={ll_mk:.4f} / Base={ll_bs:.4f} | Trades={self.n_trades} PnL={self.realized_pnl:+.2f}"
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
    parser.add_argument("--lookback", type=int, default=20, help="Causal feature lookback ticks")
    parser.add_argument("--min-edge", type=float, default=0.01, help="Minimum edge above break_even_p")
    parser.add_argument("--safety-buffer", type=float, default=0.005, help="Calibration safety buffer")
    parser.add_argument("--min-ev", type=float, default=0.0, help="Minimum EV per $1 stake")
    parser.add_argument("--retrain-every", type=int, default=200, help="Chronological retrain cadence in ticks")
    parser.add_argument("--history-count", type=int, default=1500, help="Initial historical tick count")
    parser.add_argument("--app-id", default="1089", help="Deriv App ID for live WebSocket")
    parser.add_argument("--audit-dir", default="audit_logs", help="Directory for CSV/JSONL audit logs")
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run explicit synthetic simulation mode (no live WebSocket fallback)",
    )
    parser.add_argument("--sim-ticks", type=int, default=50, help="Number of ticks to stream in --simulate mode")
    return parser.parse_args()


async def run_cli(args: argparse.Namespace) -> None:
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
        audit_dir=Path(args.audit_dir),
    )

    if args.simulate:
        print(f"[SIMULATION MODE] Symbol={spec.symbol} Contract={spec.side.value} (explicit --simulate)")
        sim_feed = SimulatedTickFeed(symbol=spec.symbol, pip_size=pip_size)
        engine.ticks = sim_feed.generate_history(count=args.history_count)
        engine.fit_models()
        proposal = sim_feed.get_simulated_proposal(spec, stake=1.0)
        count = 0
        async for tk in sim_feed.stream_ticks(interval_sec=0.05):
            audit = engine.on_tick(tk, proposal)
            if audit is not None:
                print(
                    f"[SIM] t={audit['epoch_t1']} q={audit['quote_t1']:.{pip_size}f} "
                    f"d={audit['digit_t1']} | {audit['action']} p={audit['p_mlp']:.4f} "
                    f"be={audit['break_even_p']:.4f} y={audit['outcome']} | {engine.rolling_calibration_line()}"
                )
            count += 1
            if count >= args.sim_ticks:
                break
        return

    feed = DerivWebSocketFeed(app_id=args.app_id)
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
    print(f"[LIVE DERIV WS] Fetching {args.history_count} historical ticks for {spec.symbol} (pip_size={resolved_pip})...")
    engine.ticks = await feed.fetch_ticks_history(spec.symbol, count=args.history_count, pip_size=resolved_pip)
    engine.fit_models()
    proposal = await feed.fetch_proposal(spec, stake=1.0)
    print(
        f"[LIVE PROPOSAL] {spec.side.value} payout={proposal.payout:.4f} break_even_p={proposal.break_even_p:.4f}"
    )

    tick_counter = 0
    async for tk in feed.stream_ticks(spec.symbol, pip_size=resolved_pip):
        tick_counter += 1
        if tick_counter % 15 == 0:
            proposal = await feed.fetch_proposal(spec, stake=1.0)
        audit = engine.on_tick(tk, proposal)
        if audit is not None:
            print(
                f"[LIVE] t={audit['epoch_t1']} q={audit['quote_t1']:.{resolved_pip}f} "
                f"d={audit['digit_t1']} | {audit['action']} p={audit['p_mlp']:.4f} "
                f"be={audit['break_even_p']:.4f} y={audit['outcome']} | {engine.rolling_calibration_line()}"
            )


def main() -> None:
    args = parse_args()
    asyncio.run(run_cli(args))


if __name__ == "__main__":
    main()
