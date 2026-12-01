from __future__ import annotations

import asyncio
import json
import random
import tempfile
import unittest
from pathlib import Path
import numpy as np

from deriv_quant_lab.backtest_and_walkforward import (
    chronological_split,
    evaluate_baseline_gate,
    exact_markov_dp_streak_probs,
    FoldMetric,
    simulate_staking_path,
)
from deriv_quant_lab.contracts import (
    ContractFamily,
    ContractSide,
    ContractSpec,
    HoldReason,
    LiveSizingMode,
    ProposalQuote,
    RolloutStage,
    break_even_prob,
    compute_position_stake,
    decide_signal,
    expected_value,
    extract_last_digit,
    normalize_ticks,
)
from deriv_quant_lab.data_feed import (
    DEFAULT_DERIV_WS_ENDPOINT,
    FALLBACK_DERIV_WS_ENDPOINT,
    DerivWebSocketFeed,
    SimulatedTickFeed,
    build_deriv_ws_url,
    compute_backoff_delay,
)
from deriv_quant_lab.features import build_dataset, build_feature_vector_at
from deriv_quant_lab.live_engine import KillSwitchConfig, LiveQuantEngine, run_ws_check
from deriv_quant_lab.model import EvaluationReport, ManualMLP


class TestQuantLab(unittest.TestCase):
    def test_finite_difference_gradient_check(self) -> None:
        """Verify analytical backpropagation gradients match centered finite differences (< 1e-5)."""
        rng = np.random.default_rng(123)
        X_base = rng.normal(0.0, 1.0, size=(12, 6)).astype(np.float64)
        y = rng.integers(0, 2, size=12).astype(np.float64)
        eps = 1e-6

        for activation in ("tanh", "relu"):
            model = ManualMLP(
                input_dim=6,
                hidden_dims=(5, 4),
                activation=activation,
                l2_reg=1e-2,
                seed=7,
            )

            X_test = X_base.copy()
            if activation == "relu":
                # Keep every hidden pre-activation strictly away from the z=0 kink
                # while ensuring both active (z > 0) and inactive (z < 0) units are exercised.
                for _ in range(500):
                    _, pre_acts, _ = model.forward_cache(X_test)
                    hidden_z = pre_acts[:-1]
                    min_abs_z = min(float(np.min(np.abs(z))) for z in hidden_z)
                    both_signs = all(
                        bool(np.any(z > 0.0)) and bool(np.any(z < 0.0))
                        for z in hidden_z
                    )
                    if min_abs_z > 2e-2 and both_signs:
                        break
                    X_test = rng.normal(0.0, 1.0, size=(12, 6)).astype(np.float64)

                _, pre_acts, _ = model.forward_cache(X_test)
                hidden_z = pre_acts[:-1]
                self.assertGreater(min(float(np.min(np.abs(z))) for z in hidden_z), 1e-2)
                for z in hidden_z:
                    self.assertTrue(bool(np.any(z > 0.0)), "ReLU FD test must include active units")
                    self.assertTrue(bool(np.any(z < 0.0)), "ReLU FD test must include inactive units")

            _, dW, db = model.compute_loss_and_grads(X_test, y)

            max_rel_err = 0.0
            for l_idx in range(len(model.weights)):
                W = model.weights[l_idx]
                for i in range(W.shape[0]):
                    for j in range(W.shape[1]):
                        orig = W[i, j]
                        W[i, j] = orig + eps
                        loss_plus, _, _ = model.compute_loss_and_grads(X_test, y)
                        W[i, j] = orig - eps
                        loss_minus, _, _ = model.compute_loss_and_grads(X_test, y)
                        W[i, j] = orig
                        num_grad = (loss_plus - loss_minus) / (2.0 * eps)
                        ana_grad = dW[l_idx][i, j]
                        denom = max(1e-8, abs(num_grad) + abs(ana_grad))
                        rel_err = abs(num_grad - ana_grad) / denom
                        max_rel_err = max(max_rel_err, rel_err)

                B = model.biases[l_idx]
                for j in range(B.shape[1]):
                    orig = B[0, j]
                    B[0, j] = orig + eps
                    loss_plus, _, _ = model.compute_loss_and_grads(X_test, y)
                    B[0, j] = orig - eps
                    loss_minus, _, _ = model.compute_loss_and_grads(X_test, y)
                    B[0, j] = orig
                    num_grad = (loss_plus - loss_minus) / (2.0 * eps)
                    ana_grad = db[l_idx][0, j]
                    denom = max(1e-8, abs(num_grad) + abs(ana_grad))
                    rel_err = abs(num_grad - ana_grad) / denom
                    max_rel_err = max(max_rel_err, rel_err)

            self.assertLess(max_rel_err, 1e-5, f"FD gradient check failed for {activation}: {max_rel_err}")

    def test_zero_target_leakage_and_compact_shapes(self) -> None:
        """Verify compact contract-specific feature shapes and zero future-tick leakage."""
        feed = SimulatedTickFeed(symbol="R_100", pip_size=2, seed=99)
        ticks_orig = feed.generate_history(count=180)

        specs = [
            ContractSpec(ContractFamily.OVER_UNDER, ContractSide.OVER, barrier=4, lookback=12),
            ContractSpec(ContractFamily.EVEN_ODD, ContractSide.EVEN, lookback=12),
            ContractSpec(ContractFamily.MATCHES_DIFFERS, ContractSide.MATCH, target_digit=7, lookback=12),
            ContractSpec(ContractFamily.RISE_FALL, ContractSide.RISE, lookback=12),
        ]

        t_check = 120
        epochs_mut = [tk.epoch for tk in ticks_orig]
        quotes_mut = [tk.quote for tk in ticks_orig]
        for j in range(t_check + 1, len(quotes_mut)):
            quotes_mut[j] = quotes_mut[j] + 53.79
        ticks_mut = normalize_ticks(epochs_mut, quotes_mut, pip_size=2)

        for spec in specs:
            f_orig, names = build_feature_vector_at(ticks_orig, t_check, spec)
            f_mut, _ = build_feature_vector_at(ticks_mut, t_check, spec)
            np.testing.assert_array_equal(f_orig, f_mut)
            self.assertLess(len(names), 60)

            if spec.family == ContractFamily.RISE_FALL:
                self.assertIn("ret_autocorr_lag1", names)
            if spec.family == ContractFamily.MATCHES_DIFFERS:
                self.assertIn("ticks_since_match_norm", names)

            X, y, _, t_idx = build_dataset(ticks_orig, spec)
            (X_tr, _, idx_tr), (X_val, _, idx_val), (X_te, _, idx_te) = chronological_split(X, y, t_idx)
            self.assertLess(max(idx_tr), min(idx_val))
            self.assertLess(max(idx_val), min(idx_te))

    def test_ev_gating_baseline_gate_kelly_and_kill_switch(self) -> None:
        """Verify EV gating, baseline gate forcing HOLD, fractional Kelly clamping, and kill-switch."""
        self.assertEqual(extract_last_digit(1234.56, 2), 6)
        self.assertEqual(extract_last_digit(0.9874, 4), 4)

        payout = 1.953
        be = break_even_prob(payout)
        self.assertAlmostEqual(be, 1.0 / 1.953, places=10)
        self.assertAlmostEqual(expected_value(be, payout, stake=1.0), 0.0, places=10)

        # Gate failed forces HOLD regardless of high p and positive EV
        gated = decide_signal(0.85, payout, min_edge=0.01, min_ev=0.0, gate_passed=False)
        self.assertEqual(gated.action, "HOLD")
        self.assertEqual(gated.hold_reason, HoldReason.GATE_FAILED)

        # Stale quote forces HOLD
        stale = decide_signal(0.75, payout, min_edge=0.01, min_ev=0.0, gate_passed=True, quote_age_sec=8.0, max_quote_age_sec=5.0)
        self.assertEqual(stale.action, "HOLD")
        self.assertEqual(stale.hold_reason, HoldReason.STALE_QUOTE)

        # Below min_edge forces HOLD
        low_edge = decide_signal(be + 0.005, payout, min_edge=0.01, min_ev=0.0, gate_passed=True)
        self.assertEqual(low_edge.action, "HOLD")
        self.assertEqual(low_edge.hold_reason, HoldReason.BELOW_MIN_EDGE)

        # Below min_ev forces HOLD
        low_ev = decide_signal(be + 0.02, payout, min_edge=0.01, min_ev=0.10, gate_passed=True)
        self.assertEqual(low_ev.action, "HOLD")
        self.assertEqual(low_ev.hold_reason, HoldReason.BELOW_MIN_EV)

        # All checks passing emits TRADE
        ok_sig = decide_signal(be + 0.03, payout, min_edge=0.01, min_ev=0.01, gate_passed=True)
        self.assertEqual(ok_sig.action, "TRADE")
        self.assertEqual(ok_sig.hold_reason, HoldReason.NONE)

        # Fractional Kelly clamped to max_stake_fraction
        stake = compute_position_stake(
            prob=0.90,
            payout=payout,
            bankroll=100.0,
            base_stake=1.0,
            sizing_mode=LiveSizingMode.FRACTIONAL_KELLY,
            kelly_fraction=0.5,
            max_stake_fraction=0.02,
        )
        self.assertAlmostEqual(stake, 2.0, places=4)

        # Formal baseline gate evaluation fails when MLP loses to Markov
        mlp_rep = EvaluationReport(200, 10, 0.05, 0.5, 0.701, 0.252, 0.02, 0.0, 0.0)
        mk_rep = EvaluationReport(200, 10, 0.05, 0.5, 0.692, 0.249, 0.01, 0.0, 0.0)
        bs_rep = EvaluationReport(200, 10, 0.05, 0.5, 0.693, 0.250, 0.01, 0.0, 0.0)
        folds = [FoldMetric(1, 200, 0.701, 0.692, 0.693, 0.252, 0.249, 0.250, 0.02, 0.01, 0.01, 0, 0.0, 0.0)]
        gate = evaluate_baseline_gate(mlp_rep, mk_rep, bs_rep, folds)
        self.assertFalse(gate.passed)

        # Kill-switch triggers on consecutive losses in LiveQuantEngine
        with tempfile.TemporaryDirectory() as tmp:
            spec = ContractSpec(ContractFamily.OVER_UNDER, ContractSide.OVER, barrier=4, lookback=12)
            engine = LiveQuantEngine(
                spec=spec,
                rollout_stage=RolloutStage.STAGE_3_MICRO_PILOT,
                kill_switch=KillSwitchConfig(max_daily_loss=50.0, max_consecutive_losses=2),
                audit_dir=Path(tmp),
            )
            feed = SimulatedTickFeed(symbol="R_100", pip_size=2, seed=42)
            ticks = feed.generate_history(100)
            engine.ticks = ticks[:-2]
            prop = ProposalQuote("DIGITOVER", "R_100", 1.0, 1.953, 1.0, break_even_prob(1.953), 1000, is_simulated=True)
            engine.pending = {
                "tick": ticks[-3],
                "action": "TRADE",
                "hold_reason": "none",
                "stake": 1.0,
                "p_mlp": 0.6,
                "p_markov": 0.5,
                "p_base": 0.5,
                "payout": 1.953,
                "break_even_p": prop.break_even_p,
                "edge": 0.08,
                "ev": 0.17,
            }
            # Inject two losing ticks (digit 0 <= 4)
            loss_tick1 = normalize_ticks([2000], [100.00], 2)[0]
            engine.on_tick(loss_tick1, prop)
            engine.pending = {**engine.pending, "tick": loss_tick1, "action": "TRADE", "stake": 1.0}
            loss_tick2 = normalize_ticks([2001], [100.10], 2)[0]
            engine.on_tick(loss_tick2, prop)
            self.assertTrue(engine.killed)
            self.assertEqual(engine.session_status, "KILLED")

        # Exact DP conservation
        dp = exact_markov_dp_streak_probs(0.486, 1.953, 10.0, 13.0, 1.0, 12, 2.0)
        self.assertAlmostEqual(dp.p_hit + dp.p_bust + dp.p_timeout, 1.0, places=9)

    def test_websocket_resilience_and_ping_check(self) -> None:
        """Verify URL config, bounded backoff jitter, HTTP 520 recovery, and --check-ws."""
        url, ep, app_id = build_deriv_ws_url(f"{FALLBACK_DERIV_WS_ENDPOINT}?app_id=old", "5555")
        self.assertEqual(url, "wss://ws.binaryws.com/websockets/v3?app_id=5555")
        self.assertEqual(ep, FALLBACK_DERIV_WS_ENDPOINT)
        self.assertEqual(app_id, "5555")

        rng = random.Random(7)
        delays = [compute_backoff_delay(i, base_backoff=0.5, max_backoff=4.0, jitter_ratio=0.25, rng=rng) for i in range(6)]
        self.assertTrue(all(0.1 <= d <= 4.0 for d in delays))

        class FakeHttp520Error(Exception):
            def __init__(self) -> None:
                super().__init__("server rejected WebSocket connection: HTTP 520")
                self.status_code = 520

        class FakeSocket:
            def __init__(self) -> None:
                self.req_id = 1

            async def __aenter__(self) -> "FakeSocket":
                return self

            async def __aexit__(self, *_: object) -> None:
                return None

            async def send(self, payload: str) -> None:
                self.req_id = json.loads(payload)["req_id"]

            async def recv(self) -> str:
                return json.dumps({"ping": "pong", "req_id": self.req_id})

        class FailingConnect:
            def __init__(self, fail_times: int) -> None:
                self.calls = 0
                self.fail_times = fail_times

            def __call__(self, *_: object, **__: object) -> "FailingConnect":
                return self

            async def __aenter__(self) -> FakeSocket:
                self.calls += 1
                if self.calls <= self.fail_times:
                    raise FakeHttp520Error()
                return FakeSocket()

            async def __aexit__(self, *_: object) -> None:
                return None

        states: list[str] = []
        recovering_feed = DerivWebSocketFeed(
            app_id="1089",
            endpoint=DEFAULT_DERIV_WS_ENDPOINT,
            max_retries=3,
            base_backoff=0.01,
            max_backoff=0.05,
            connect_fn=FailingConnect(fail_times=1),
            on_state_change=lambda st: states.append(st.label),
            rng=random.Random(1),
        )
        ok_code, ok_res = asyncio.run(run_ws_check(feed=recovering_feed))
        self.assertEqual(ok_code, 0)
        self.assertTrue(ok_res.ok)
        self.assertEqual(ok_res.attempts, 2)
        self.assertIn("CONNECTING", states)
        self.assertIn("RECONNECTING (attempt 1/2)", states)
        self.assertIn("CONNECTED", states)

        failing_states: list[str] = []
        failing_feed = DerivWebSocketFeed(
            app_id="1089",
            endpoint=DEFAULT_DERIV_WS_ENDPOINT,
            max_retries=2,
            base_backoff=0.01,
            max_backoff=0.02,
            connect_fn=FailingConnect(fail_times=5),
            on_state_change=lambda st: failing_states.append(st.label),
            rng=random.Random(2),
        )
        fail_code, fail_res = asyncio.run(run_ws_check(feed=failing_feed))
        self.assertEqual(fail_code, 1)
        self.assertFalse(fail_res.ok)
        self.assertEqual(fail_res.status_code, 520)
        self.assertIn("ERROR", failing_states)


if __name__ == "__main__":
    unittest.main()
