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
    run_walk_forward,
    save_walk_forward_result,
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
    format_quote_fixed,
    normalize_ticks,
)
from deriv_quant_lab.data_feed import (
    DEFAULT_DERIV_WS_ENDPOINT,
    DEFAULT_PIP_SIZES,
    FALLBACK_DERIV_WS_ENDPOINT,
    LEGACY_DERIV_WS_ENDPOINT,
    PUBLIC_DERIV_WS_ENDPOINT,
    DerivWebSocketError,
    DerivWebSocketFeed,
    SimulatedTickFeed,
    TickStore,
    build_deriv_ws_url,
    compute_backoff_delay,
    is_legacy_v3_endpoint,
)
from deriv_quant_lab.features import build_dataset, build_feature_vector_at
from deriv_quant_lab.live_engine import KillSwitchConfig, LiveQuantEngine, run_ws_check
from deriv_quant_lab.model import EvaluationReport, ManualMLP
from deriv_quant_lab.stats_diagnostics import (
    chi2_survival,
    compute_symbol_diagnostics,
    exact_binomial_p_value,
    wilson_ci,
)
from deriv_quant_lab.digit_softmax import (
    UNIFORM_10_LOG_LOSS,
    DigitSoftmaxMLP,
    build_digit_softmax_dataset,
    marginalize_digit_probs,
    run_digit_softmax_comparison,
)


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
            # Inject two losing ticks (digit 0 <= 4) with monotonic epochs after engine.ticks[-1]
            base_ep = engine.ticks[-1].epoch
            loss_tick1 = normalize_ticks([base_ep + 1], [100.00], 2)[0]
            engine.on_tick(loss_tick1, prop)
            engine.pending = {**engine.pending, "tick": loss_tick1, "action": "TRADE", "stake": 1.0}
            loss_tick2 = normalize_ticks([base_ep + 2], [100.10], 2)[0]
            engine.on_tick(loss_tick2, prop)
            self.assertTrue(engine.killed)
            self.assertEqual(engine.session_status, "KILLED")

        # Exact DP conservation
        dp = exact_markov_dp_streak_probs(0.486, 1.953, 10.0, 13.0, 1.0, 12, 2.0)
        self.assertAlmostEqual(dp.p_hit + dp.p_bust + dp.p_timeout, 1.0, places=9)

    def test_websocket_resilience_and_ping_check(self) -> None:
        """Verify URL config (public vs legacy), bounded backoff jitter, HTTP 520 recovery, and --check-ws."""
        pub_url, pub_ep, pub_app = build_deriv_ws_url(f"{PUBLIC_DERIV_WS_ENDPOINT}?app_id=999", "1089")
        self.assertEqual(pub_url, PUBLIC_DERIV_WS_ENDPOINT)
        self.assertEqual(pub_ep, PUBLIC_DERIV_WS_ENDPOINT)
        self.assertEqual(pub_app, "")
        self.assertFalse(is_legacy_v3_endpoint(pub_ep))

        leg_url, leg_ep, leg_app = build_deriv_ws_url(LEGACY_DERIV_WS_ENDPOINT, "1089")
        self.assertEqual(leg_url, "wss://ws.derivws.com/websockets/v3?app_id=1089")
        self.assertEqual(leg_ep, LEGACY_DERIV_WS_ENDPOINT)
        self.assertEqual(leg_app, "1089")
        self.assertTrue(is_legacy_v3_endpoint(leg_ep))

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

    def test_multiplexed_single_socket_and_inflight_rejection(self) -> None:
        """Verify single persistent socket serves active_symbols/history/proposal and rejects on close."""

        class QueueSocket:
            def __init__(self, handler) -> None:
                self.inbox: asyncio.Queue[str] = asyncio.Queue()
                self.sent: list[dict] = []
                self.handler = handler
                self.closed = False

            async def send(self, raw: str) -> None:
                payload = json.loads(raw)
                self.sent.append(payload)
                self.handler(payload, self)

            async def recv(self) -> str:
                item = await self.inbox.get()
                if item == "__CLOSE__":
                    raise ConnectionError("socket closed mid-request")
                return item

            async def close(self) -> None:
                if not self.closed:
                    self.closed = True
                    await self.inbox.put("__CLOSE__")

        async def run_test() -> None:
            connect_calls = 0
            sockets: list[QueueSocket] = []
            drop_next_proposal = False

            def handle_req(payload: dict, sock: QueueSocket) -> None:
                req_id = payload["req_id"]
                if "active_symbols" in payload:
                    sock.inbox.put_nowait(
                        json.dumps(
                            {
                                "msg_type": "active_symbols",
                                "req_id": req_id,
                                "active_symbols": [{"underlying_symbol": "R_75", "pip_size": 0.0001}],
                            }
                        )
                    )
                elif "ticks_history" in payload:
                    sock.inbox.put_nowait(
                        json.dumps(
                            {
                                "msg_type": "history",
                                "req_id": req_id,
                                "pip_size": 4,
                                "history": {"times": [100, 102], "prices": [12.3456, 12.3457]},
                            }
                        )
                    )
                elif "proposal" in payload:
                    if drop_next_proposal:
                        sock.inbox.put_nowait("__CLOSE__")
                    else:
                        sock.inbox.put_nowait(
                            json.dumps(
                                {
                                    "msg_type": "proposal",
                                    "req_id": req_id,
                                    "proposal": {"ask_price": 1.0, "payout": 1.95, "date_start": 102},
                                }
                            )
                        )

            async def connect_fn(*_: object, **__: object) -> QueueSocket:
                nonlocal connect_calls
                connect_calls += 1
                s = QueueSocket(handle_req)
                sockets.append(s)
                return s

            feed = DerivWebSocketFeed(
                endpoint=PUBLIC_DERIV_WS_ENDPOINT,
                max_retries=1,
                request_timeout=2.0,
                keepalive_interval=0.0,
                pagination_delay=0.0,
                connect_fn=connect_fn,
            )
            spec = ContractSpec(ContractFamily.EVEN_ODD, ContractSide.EVEN, symbol="R_75", lookback=12, pip_size=4)
            try:
                ticks, prop = await asyncio.gather(
                    feed.fetch_ticks_history("R_75", count=2),
                    feed.fetch_proposal(spec, stake=1.0),
                )
                self.assertEqual(connect_calls, 1)
                self.assertEqual(len(ticks), 2)
                self.assertEqual(ticks[0].pip_size, 4)
                self.assertAlmostEqual(prop.payout, 1.95, places=6)

                # Verify public gateway proposal used underlying_symbol (not symbol)
                prop_reqs = [p for p in sockets[0].sent if "proposal" in p]
                self.assertTrue(prop_reqs and "underlying_symbol" in prop_reqs[0] and "symbol" not in prop_reqs[0])

                # Unknown msg_type must log a warning
                with self.assertLogs("deriv_quant_lab.data_feed", level="WARNING") as cm:
                    feed._dispatch_message({"msg_type": "unexpected_mystery_type", "foo": 1})
                self.assertTrue(any("unexpected_mystery_type" in msg for msg in cm.output))

                # Fallback pip_size table must log a warning when symbol not in active_symbols
                with self.assertLogs("deriv_quant_lab.data_feed", level="WARNING") as cm_pip:
                    r100_pip = await feed.fetch_pip_size("R_100")
                self.assertEqual(r100_pip, 2)
                self.assertTrue(any("DEFAULT_PIP_SIZES" in msg for msg in cm_pip.output))

                # Socket close rejects in-flight request cleanly & quickly (not waiting full request_timeout)
                drop_next_proposal = True
                feed.max_retries = 1
                t0 = asyncio.get_running_loop().time()
                with self.assertRaises(DerivWebSocketError):
                    await feed.fetch_proposal(spec, stake=1.0)
                elapsed = asyncio.get_running_loop().time() - t0
                self.assertLess(elapsed, 1.0)
            finally:
                await feed.close()

        asyncio.run(run_test())

    def test_stall_watchdog_ignores_pong_and_reconnect_backfills_dedup(self) -> None:
        """Verify keepalive pong does not reset stall watchdog and reconnect backfills gap without duplicates."""

        class StreamQueueSocket:
            def __init__(self, handler) -> None:
                self.inbox: asyncio.Queue[str] = asyncio.Queue()
                self.handler = handler
                self.closed = False

            async def send(self, raw: str) -> None:
                payload = json.loads(raw)
                self.handler(payload, self)

            async def recv(self) -> str:
                item = await self.inbox.get()
                if item == "__CLOSE__":
                    raise ConnectionError("socket closed")
                return item

            async def close(self) -> None:
                if not self.closed:
                    self.closed = True
                    await self.inbox.put("__CLOSE__")

        async def run_stream_test() -> None:
            conn_num = 0
            collected_epochs: list[int] = []
            reconnect_happened = False

            def make_handler(this_conn: int):
                def handler(payload: dict, sock: StreamQueueSocket) -> None:
                    nonlocal reconnect_happened
                    req_id = payload["req_id"]
                    if "active_symbols" in payload:
                        sock.inbox.put_nowait(
                            json.dumps(
                                {
                                    "msg_type": "active_symbols",
                                    "req_id": req_id,
                                    "active_symbols": [{"underlying_symbol": "R_100", "pip_size": 0.01}],
                                }
                            )
                        )
                    elif "ping" in payload:
                        # Pong keeps replying while ticks stop -> must NOT reset stall watchdog
                        sock.inbox.put_nowait(json.dumps({"msg_type": "ping", "ping": "pong", "req_id": req_id}))
                    elif "ticks_history" in payload:
                        if this_conn == 1:
                            sock.inbox.put_nowait(
                                json.dumps(
                                    {
                                        "msg_type": "history",
                                        "req_id": req_id,
                                        "pip_size": 2,
                                        "subscription": {"id": "sub-1"},
                                        "history": {"times": [100, 102], "prices": [350.01, 350.02]},
                                    }
                                )
                            )
                            sock.inbox.put_nowait(
                                json.dumps(
                                    {
                                        "msg_type": "tick",
                                        "req_id": req_id,
                                        "subscription": {"id": "sub-1"},
                                        "tick": {"epoch": 104, "quote": 350.04, "pip_size": 2, "id": "sub-1"},
                                    }
                                )
                            )
                        else:
                            reconnect_happened = True
                            sock.inbox.put_nowait(
                                json.dumps(
                                    {
                                        "msg_type": "history",
                                        "req_id": req_id,
                                        "pip_size": 2,
                                        "subscription": {"id": "sub-2"},
                                        "history": {
                                            "times": [102, 104, 106, 108],
                                            "prices": [350.02, 350.04, 350.06, 350.08],
                                        },
                                    }
                                )
                            )
                            sock.inbox.put_nowait(
                                json.dumps(
                                    {
                                        "msg_type": "tick",
                                        "req_id": req_id,
                                        "subscription": {"id": "sub-2"},
                                        "tick": {"epoch": 110, "quote": 350.10, "pip_size": 2, "id": "sub-2"},
                                    }
                                )
                            )

                return handler

            async def connect_fn(*_: object, **__: object) -> StreamQueueSocket:
                nonlocal conn_num
                conn_num += 1
                return StreamQueueSocket(make_handler(conn_num))

            feed = DerivWebSocketFeed(
                endpoint=PUBLIC_DERIV_WS_ENDPOINT,
                max_retries=1,
                max_reconnect_attempts=2,
                base_backoff=0.01,
                max_backoff=0.02,
                quote_stall_timeout=0.09,
                keepalive_interval=0.02,
                pagination_delay=0.0,
                connect_fn=connect_fn,
            )
            try:
                async for kind, payload_data, _ in feed.stream_ticks_with_history("R_100", history_count=2):
                    if kind == "history":
                        collected_epochs.extend(tk.epoch for tk in payload_data)
                    elif kind == "tick":
                        collected_epochs.append(payload_data.epoch)
                        if payload_data.epoch >= 110:
                            break
            finally:
                await feed.close()

            self.assertTrue(reconnect_happened)
            self.assertEqual(collected_epochs, [100, 102, 104, 106, 108, 110])

        asyncio.run(run_stream_test())

    def test_rollout_stage_safety_and_live_dedup(self) -> None:
        """Verify STAGE_1/STAGE_2 log OBSERVE without mutating bankroll/PnL/consec_losses, and on_tick deduplicates epochs."""
        payout = 1.953
        be = break_even_prob(payout)
        for stage in (RolloutStage.STAGE_1_WALKFORWARD, RolloutStage.STAGE_2_LIVE_OBSERVE):
            sig = decide_signal(
                be + 0.05,
                payout,
                min_edge=0.01,
                min_ev=0.0,
                gate_passed=True,
                recommended_stake=2.0,
                rollout_stage=stage,
            )
            self.assertEqual(sig.action, "OBSERVE")
            self.assertEqual(sig.hold_reason, HoldReason.NONE)
            self.assertEqual(sig.recommended_stake, 0.0)

        trade_sig = decide_signal(
            be + 0.05,
            payout,
            min_edge=0.01,
            min_ev=0.0,
            gate_passed=True,
            recommended_stake=2.0,
            rollout_stage=RolloutStage.STAGE_3_MICRO_PILOT,
        )
        self.assertEqual(trade_sig.action, "TRADE")
        self.assertEqual(trade_sig.recommended_stake, 2.0)

        with tempfile.TemporaryDirectory() as tmp:
            spec = ContractSpec(ContractFamily.OVER_UNDER, ContractSide.OVER, barrier=4, lookback=12)
            engine = LiveQuantEngine(
                spec=spec,
                rollout_stage=RolloutStage.STAGE_2_LIVE_OBSERVE,
                bankroll=100.0,
                audit_dir=Path(tmp),
            )
            feed = SimulatedTickFeed(symbol="R_100", pip_size=2, seed=42)
            ticks = feed.generate_history(120)
            engine.ticks = ticks[:-2]
            prop = ProposalQuote("DIGITOVER", "R_100", 1.0, payout, 1.0, be, 1000, is_simulated=True)
            engine.gate_result = evaluate_baseline_gate(
                EvaluationReport(200, 10, 0.1, 0.6, 0.65, 0.22, 0.01, 0.0, 0.0),
                EvaluationReport(200, 10, 0.1, 0.5, 0.69, 0.25, 0.01, 0.0, 0.0),
                EvaluationReport(200, 10, 0.1, 0.5, 0.69, 0.25, 0.01, 0.0, 0.0),
                [FoldMetric(1, 200, 0.65, 0.69, 0.69, 0.22, 0.25, 0.25, 0.01, 0.01, 0.01, 5, 1.0, 1.0)],
            )
            engine.pending = {
                "tick": ticks[-3],
                "action": "OBSERVE",
                "hold_reason": "none",
                "stake": 0.0,
                "p_mlp": 0.6,
                "p_markov": 0.5,
                "p_base": 0.5,
                "payout": payout,
                "break_even_p": be,
                "edge": 0.08,
                "ev": 0.17,
            }

            loss_tk = normalize_ticks([ticks[-3].epoch + 1], [100.00], 2)[0]
            audit = engine.on_tick(loss_tk, prop)
            self.assertIsNotNone(audit)
            self.assertEqual(audit["action"], "OBSERVE")
            self.assertEqual(audit["trade_pnl"], 0.0)
            self.assertEqual(engine.bankroll, 100.0)
            self.assertEqual(engine.realized_pnl, 0.0)
            self.assertEqual(engine.daily_pnl, 0.0)
            self.assertEqual(engine.consecutive_losses, 0)
            self.assertEqual(engine.n_trades, 0)
            self.assertEqual(engine.session_status, "LIVE_OBSERVE_ACTIVE")

            # Live-buffer epoch deduplication: duplicate and out-of-order ticks ignored
            before_len = len(engine.ticks)
            self.assertIsNone(engine.on_tick(loss_tk, prop))
            older_tk = normalize_ticks([loss_tk.epoch - 1], [100.12], 2)[0]
            self.assertIsNone(engine.on_tick(older_tk, prop))
            self.assertEqual(len(engine.ticks), before_len)

    def test_digit_extraction_precision_and_all_symbols(self) -> None:
        """Verify Decimal fixed-point last-digit extraction across trailing zeros, midpoints, and all symbols."""
        self.assertEqual(format_quote_fixed(1234.5, 2), "1234.50")
        self.assertEqual(extract_last_digit(1234.50, 2), 0)
        self.assertEqual(extract_last_digit("1234.50", 2), 0)
        self.assertEqual(extract_last_digit(1.235, 2), 4)
        self.assertEqual(extract_last_digit(1.245, 2), 5)
        self.assertEqual(extract_last_digit("100.005", 2), 1)
        self.assertEqual(extract_last_digit(1234.0, 0), 4)

        for sym, pip in DEFAULT_PIP_SIZES.items():
            val = 100.0 + 0.0
            fixed = format_quote_fixed(val, pip)
            self.assertEqual(len(fixed.split(".")[1]), pip, f"pip decimals mismatch for {sym}")
            self.assertEqual(extract_last_digit(val, pip), 0, f"trailing zero failed for {sym}")
            step_val = 100.0 + 7 * (10 ** (-pip))
            self.assertEqual(extract_last_digit(step_val, pip), 7, f"last digit 7 failed for {sym}")

    def test_tick_store_csv_dedup_and_reload_backfill(self) -> None:
        """Verify TickStore schema, duplicate/out-of-order rejection, and startup reload/backfill."""
        with tempfile.TemporaryDirectory() as tmp:
            store = TickStore("R_100", data_dir=Path(tmp))
            initial = normalize_ticks([100, 102, 104], [1234.50, 1234.57, 1234.60], 2)
            written = store.append_ticks(initial, source="history")
            self.assertEqual(written, 3)

            csv_lines = store.csv_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(csv_lines[0], "symbol,epoch,quote_str,pip_size,digit,source")
            self.assertEqual(csv_lines[1], "R_100,100,1234.50,2,0,history")
            self.assertEqual(csv_lines[2], "R_100,102,1234.57,2,7,history")

            # Reject duplicate and out-of-order epochs
            dup_and_ooo = normalize_ticks([104, 103, 106], [1234.60, 1234.59, 1234.68], 2)
            w2 = store.append_ticks(dup_and_ooo, source="live")
            self.assertEqual(w2, 1)
            self.assertEqual(store.skipped_duplicates, 1)
            self.assertEqual(store.rejected_out_of_order, 1)

            # Reload in a fresh store and backfill missing ticks via mock feed
            class BackfillSocket:
                def __init__(self) -> None:
                    self.inbox: asyncio.Queue[str] = asyncio.Queue()

                async def send(self, raw: str) -> None:
                    payload = json.loads(raw)
                    req_id = payload["req_id"]
                    if "active_symbols" in payload:
                        self.inbox.put_nowait(
                            json.dumps(
                                {
                                    "msg_type": "active_symbols",
                                    "req_id": req_id,
                                    "active_symbols": [{"underlying_symbol": "R_100", "pip_size": 0.01}],
                                }
                            )
                        )
                    elif "ticks_history" in payload:
                        self.inbox.put_nowait(
                            json.dumps(
                                {
                                    "msg_type": "history",
                                    "req_id": req_id,
                                    "pip_size": 2,
                                    "history": {
                                        "times": [104, 106, 108, 110],
                                        "prices": [1234.60, 1234.68, 1234.72, 1234.70],
                                    },
                                }
                            )
                        )

                async def recv(self) -> str:
                    return await self.inbox.get()

                async def close(self) -> None:
                    return None

            async def run_backfill() -> list[int]:
                async def connect_fn(*_: object, **__: object) -> BackfillSocket:
                    return BackfillSocket()

                feed = DerivWebSocketFeed(
                    endpoint=PUBLIC_DERIV_WS_ENDPOINT,
                    keepalive_interval=0.0,
                    pagination_delay=0.0,
                    connect_fn=connect_fn,
                )
                reloaded_store = TickStore("R_100", data_dir=Path(tmp))
                try:
                    loaded, pip = await feed.load_and_backfill_ticks(reloaded_store, min_count=4)
                    self.assertEqual(pip, 2)
                    return [t.epoch for t in loaded]
                finally:
                    await feed.close()

            epochs_after = asyncio.run(run_backfill())
            self.assertEqual(epochs_after, [100, 102, 104, 106, 108, 110])

    def test_phase3_statistical_diagnostics_and_binomial_wilson(self) -> None:
        """Verify chi-square survival, Wilson 95% CI, exact binomial p-value, i.i.d. <= ~5% false-rejection rate, and JSON save."""
        self.assertAlmostEqual(chi2_survival(3.8414588, 1), 0.05, places=4)
        self.assertAlmostEqual(chi2_survival(16.9189776, 9), 0.05, places=4)
        self.assertAlmostEqual(exact_binomial_p_value(5, 10, 0.5), 1.0, places=9)
        self.assertAlmostEqual(exact_binomial_p_value(9, 10, 0.5), 22.0 / 1024.0, places=9)

        lo, hi = wilson_ci(50, 100)
        self.assertGreater(lo, 0.40)
        self.assertLess(hi, 0.60)
        self.assertAlmostEqual(lo + hi, 1.0, places=9)
        self.assertEqual(wilson_ci(0, 0), (0.0, 0.0))

        # Biased sequence must be detected with tiny p-values
        biased_quotes = [100.0 + (0.01 * (i % 3)) for i in range(600)]
        biased_ticks = normalize_ticks(list(range(1000, 1600)), biased_quotes, 2)
        b_diag = compute_symbol_diagnostics(biased_ticks, symbol="BIASED")
        self.assertLess(b_diag.uniform_p_value, 1e-6)
        self.assertLess(b_diag.transition_p_value, 1e-6)

        autocorr_ticks = SimulatedTickFeed(symbol="R_100", pip_size=2, seed=11, injected_autocorr=0.35).generate_history(800)
        ac_diag = compute_symbol_diagnostics(autocorr_ticks, symbol="R_100")
        self.assertGreater(ac_diag.return_autocorr_lags[0], 0.15)
        self.assertLess(ac_diag.return_ljung_box_p_value, 1e-4)

        # Repeated i.i.d. simulator runs must exhibit <= ~5% false-rejection rate at alpha=0.05
        n_runs = 100
        rej_uniform = 0
        rej_ret_lb = 0
        rej_dig_lb = 0
        rej_trans = 0
        for s in range(1, n_runs + 1):
            tk = SimulatedTickFeed(symbol="R_100", pip_size=2, seed=s).generate_history(1200)
            d = compute_symbol_diagnostics(tk, symbol="R_100")
            if d.uniform_p_value < 0.05:
                rej_uniform += 1
            if d.return_ljung_box_p_value < 0.05:
                rej_ret_lb += 1
            if d.digit_ljung_box_p_value < 0.05:
                rej_dig_lb += 1
            if d.transition_p_value < 0.05:
                rej_trans += 1

        # Binomial(100, 0.05) 99.9% upper bound is 12; expected <= 5 (allow <= 9 for seed variance)
        self.assertLessEqual(rej_uniform, 9, f"uniform false rejection too high: {rej_uniform}/{n_runs}")
        self.assertLessEqual(rej_ret_lb, 9, f"return LB false rejection too high: {rej_ret_lb}/{n_runs}")
        self.assertLessEqual(rej_dig_lb, 9, f"digit LB false rejection too high: {rej_dig_lb}/{n_runs}")
        self.assertLessEqual(rej_trans, 9, f"10x10 transition false rejection too high: {rej_trans}/{n_runs}")

        # Walk-forward summary carries diagnostics, OOS hit stats, and saves JSON cleanly
        ticks = SimulatedTickFeed(symbol="R_100", pip_size=2, seed=42).generate_history(1000)
        spec = ContractSpec(ContractFamily.OVER_UNDER, ContractSide.OVER, barrier=4, lookback=12, pip_size=2)
        wf = run_walk_forward(ticks, spec, payout=1.95, train_window=400, val_window=100, test_window=100)
        self.assertIsNotNone(wf.diagnostics)
        self.assertIsNotNone(wf.raw_mlp_report)
        self.assertIsNotNone(wf.oos_base_hit_stats)
        self.assertEqual(wf.diagnostics.n_ticks, 1000)
        self.assertGreaterEqual(wf.threshold_sweep[0].p_value_vs_base, 0.0)
        self.assertLessEqual(wf.threshold_sweep[0].p_value_vs_base, 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            saved_path = save_walk_forward_result(wf, spec, payout=1.95, results_dir=Path(tmp))
            self.assertTrue(saved_path.exists())
            parsed = json.loads(saved_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["symbol"], "R_100")
            self.assertIn("diagnostics", parsed)
            self.assertIn("raw_mlp_report", parsed)
            self.assertIn("oos_base_hit_stats", parsed)

    def test_phase4_digit_softmax_gradients_marginalization_checkpoint_and_comparison(self) -> None:
        """Verify DigitSoftmaxMLP FD gradients (tanh/relu < 1e-5), marginalization, JSON/NPZ checkpoints, and comparison."""
        rng = np.random.default_rng(77)
        X_base = rng.normal(0.0, 1.0, size=(10, 30)).astype(np.float64)
        y_dig = rng.integers(0, 10, size=10, dtype=np.int64)
        eps = 1e-6

        for activation in ("tanh", "relu"):
            model = DigitSoftmaxMLP(
                lookback=3,
                hidden_dims=(6, 4),
                activation=activation,
                l2_reg=1e-2,
                seed=19,
            )
            X_test = X_base.copy()
            if activation == "relu":
                for _ in range(500):
                    _, pre_acts, _ = model.forward_cache(X_test)
                    hidden_z = pre_acts[:-1]
                    min_abs_z = min(float(np.min(np.abs(z))) for z in hidden_z)
                    both_signs = all(bool(np.any(z > 0.0)) and bool(np.any(z < 0.0)) for z in hidden_z)
                    if min_abs_z > 2e-2 and both_signs:
                        break
                    X_test = rng.normal(0.0, 1.0, size=(10, 30)).astype(np.float64)
                _, pre_acts, _ = model.forward_cache(X_test)
                hidden_z = pre_acts[:-1]
                self.assertGreater(min(float(np.min(np.abs(z))) for z in hidden_z), 1e-2)

            probs, _, _ = model.forward_cache(X_test)
            self.assertTrue(np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-12))
            _, dW, db = model.compute_loss_and_grads(X_test, y_dig)

            max_rel_err = 0.0
            for l_idx in range(len(model.weights)):
                W = model.weights[l_idx]
                for i in range(W.shape[0]):
                    for j in range(W.shape[1]):
                        orig = W[i, j]
                        W[i, j] = orig + eps
                        lp, _, _ = model.compute_loss_and_grads(X_test, y_dig)
                        W[i, j] = orig - eps
                        lm, _, _ = model.compute_loss_and_grads(X_test, y_dig)
                        W[i, j] = orig
                        num_g = (lp - lm) / (2.0 * eps)
                        ana_g = dW[l_idx][i, j]
                        rel_err = abs(num_g - ana_g) / max(1e-8, abs(num_g) + abs(ana_g))
                        max_rel_err = max(max_rel_err, rel_err)

                B = model.biases[l_idx]
                for j in range(B.shape[1]):
                    orig = B[0, j]
                    B[0, j] = orig + eps
                    lp, _, _ = model.compute_loss_and_grads(X_test, y_dig)
                    B[0, j] = orig - eps
                    lm, _, _ = model.compute_loss_and_grads(X_test, y_dig)
                    B[0, j] = orig
                    num_g = (lp - lm) / (2.0 * eps)
                    ana_g = db[l_idx][0, j]
                    rel_err = abs(num_g - ana_g) / max(1e-8, abs(num_g) + abs(ana_g))
                    max_rel_err = max(max_rel_err, rel_err)

            self.assertLess(max_rel_err, 1e-5, f"DigitSoftmaxMLP FD grad check failed for {activation}: {max_rel_err}")

        # Marginalization across all 6 digit sides + RISE_FALL rejection
        p10 = np.array([[0.05, 0.08, 0.12, 0.10, 0.15, 0.11, 0.09, 0.13, 0.07, 0.10]], dtype=np.float64)
        self.assertAlmostEqual(float(marginalize_digit_probs(p10, ContractSpec(ContractFamily.OVER_UNDER, ContractSide.OVER, barrier=4))[0]), float(np.sum(p10[0, 5:])), places=12)
        self.assertAlmostEqual(float(marginalize_digit_probs(p10, ContractSpec(ContractFamily.OVER_UNDER, ContractSide.UNDER, barrier=4))[0]), float(np.sum(p10[0, :4])), places=12)
        self.assertAlmostEqual(float(marginalize_digit_probs(p10, ContractSpec(ContractFamily.EVEN_ODD, ContractSide.EVEN))[0]), float(np.sum(p10[0, [0, 2, 4, 6, 8]])), places=12)
        self.assertAlmostEqual(float(marginalize_digit_probs(p10, ContractSpec(ContractFamily.EVEN_ODD, ContractSide.ODD))[0]), float(np.sum(p10[0, [1, 3, 5, 7, 9]])), places=12)
        self.assertAlmostEqual(float(marginalize_digit_probs(p10, ContractSpec(ContractFamily.MATCHES_DIFFERS, ContractSide.MATCH, target_digit=7))[0]), 0.13, places=12)
        self.assertAlmostEqual(float(marginalize_digit_probs(p10, ContractSpec(ContractFamily.MATCHES_DIFFERS, ContractSide.DIFF, target_digit=7))[0]), 0.87, places=12)
        with self.assertRaises(ValueError):
            marginalize_digit_probs(p10, ContractSpec(ContractFamily.RISE_FALL, ContractSide.RISE))

        # Checkpoint save/load roundtrip (.json and .npz) + head-to-head comparison
        ticks = SimulatedTickFeed(symbol="R_100", pip_size=2, seed=42).generate_history(1000)
        X_ds, y_ds, t_idx = build_digit_softmax_dataset(ticks, lookback=12)
        ckpt_model = DigitSoftmaxMLP(lookback=12, hidden_dims=(16, 8), activation="tanh", seed=42)
        ckpt_model.fit(
            X_ds[:600],
            y_ds[:600],
            X_ds[600:750],
            y_ds[600:750],
            epochs=20,
            epoch_range=(ticks[t_idx[0]].epoch, ticks[t_idx[599]].epoch),
        )
        preds_before = ckpt_model.predict_proba(X_ds[750:800])

        with tempfile.TemporaryDirectory() as tmp:
            for ext in ("json", "npz"):
                p = ckpt_model.save_checkpoint(Path(tmp) / f"model.{ext}")
                loaded = DigitSoftmaxMLP.load_checkpoint(p)
                self.assertEqual(loaded.lookback, 12)
                self.assertEqual(loaded.hidden_dims, [16, 8])
                self.assertEqual(loaded.train_epoch_start, ticks[t_idx[0]].epoch)
                self.assertEqual(loaded.train_epoch_end, ticks[t_idx[599]].epoch)
                self.assertEqual(loaded.n_train_samples, 600)
                preds_after = loaded.predict_proba(X_ds[750:800])
                self.assertLess(float(np.max(np.abs(preds_before - preds_after))), 1e-12)

        spec = ContractSpec(ContractFamily.OVER_UNDER, ContractSide.OVER, barrier=4, lookback=12, pip_size=2)
        comp = run_digit_softmax_comparison(ticks, spec, payout=1.95, train_window=400, val_window=100, test_window=100)
        self.assertGreaterEqual(comp.n_folds, 4)
        self.assertEqual(comp.total_test_samples, comp.softmax_multiclass.n_samples)
        self.assertAlmostEqual(comp.uniform_multiclass.log_loss, UNIFORM_10_LOG_LOSS, places=6)
        self.assertEqual(comp.binary_mlp_gate.total_folds, comp.softmax_marginalized_gate.total_folds)
        self.assertGreaterEqual(comp.softmax_multiclass.ovr_ece, 0.0)


if __name__ == "__main__":
    unittest.main()
