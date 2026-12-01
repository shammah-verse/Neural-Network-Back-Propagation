from __future__ import annotations

import unittest
import numpy as np

from deriv_quant_lab.backtest_and_walkforward import (
    chronological_split,
    exact_markov_dp_streak_probs,
    simulate_staking_path,
)
from deriv_quant_lab.contracts import (
    ContractFamily,
    ContractSide,
    ContractSpec,
    break_even_prob,
    decide_signal,
    expected_value,
    extract_last_digit,
    normalize_ticks,
)
from deriv_quant_lab.data_feed import SimulatedTickFeed
from deriv_quant_lab.features import build_dataset, build_feature_vector_at
from deriv_quant_lab.model import ManualMLP


class TestQuantLab(unittest.TestCase):
    def test_finite_difference_gradient_check(self) -> None:
        """Verify analytical backpropagation gradients match centered finite differences (< 1e-5)."""
        rng = np.random.default_rng(123)
        X = rng.normal(0.0, 1.0, size=(12, 6))
        y = rng.integers(0, 2, size=12).astype(np.float64)
        eps = 1e-6

        for activation in ("tanh", "relu"):
            # Shift inputs slightly away from zero for relu kink stability during FD check
            X_test = X + 0.25 if activation == "relu" else X
            model = ManualMLP(
                input_dim=6,
                hidden_dims=(5, 4),
                activation=activation,
                l2_reg=1e-2,
                seed=7,
            )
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

    def test_zero_target_leakage_across_all_contracts(self) -> None:
        """Mutating ticks[t+1:] must leave feature vector at index t bit-for-bit identical."""
        feed = SimulatedTickFeed(symbol="R_100", pip_size=2, seed=99)
        ticks_orig = feed.generate_history(count=180)

        specs = [
            ContractSpec(ContractFamily.OVER_UNDER, ContractSide.OVER, barrier=4, lookback=15),
            ContractSpec(ContractFamily.EVEN_ODD, ContractSide.EVEN, lookback=15),
            ContractSpec(ContractFamily.MATCHES_DIFFERS, ContractSide.MATCH, target_digit=7, lookback=15),
            ContractSpec(ContractFamily.RISE_FALL, ContractSide.RISE, lookback=15),
        ]

        t_check = 120
        epochs_mut = [tk.epoch for tk in ticks_orig]
        quotes_mut = [tk.quote for tk in ticks_orig]
        for j in range(t_check + 1, len(quotes_mut)):
            quotes_mut[j] = quotes_mut[j] + 53.79  # massive future perturbation
        ticks_mut = normalize_ticks(epochs_mut, quotes_mut, pip_size=2)

        for spec in specs:
            f_orig, _ = build_feature_vector_at(ticks_orig, t_check, spec)
            f_mut, _ = build_feature_vector_at(ticks_mut, t_check, spec)
            np.testing.assert_array_equal(
                f_orig,
                f_mut,
                err_msg=f"Lookahead leakage detected in {spec.family.value}",
            )

            # Also verify chronological split preserves strict temporal ordering
            X, y, _, t_idx = build_dataset(ticks_orig, spec)
            (X_tr, _, idx_tr), (X_val, _, idx_val), (X_te, _, idx_te) = chronological_split(X, y, t_idx)
            self.assertLess(max(idx_tr), min(idx_val))
            self.assertLess(max(idx_val), min(idx_te))

    def test_digit_extraction_breakeven_ev_and_dp_probabilities(self) -> None:
        """Verify pip-size digit extraction, break-even, EV, signal gating, and exact DP math."""
        self.assertEqual(extract_last_digit(1234.56, 2), 6)
        self.assertEqual(extract_last_digit(1234.50, 2), 0)
        self.assertEqual(extract_last_digit(0.9874, 4), 4)

        payout = 1.953
        be = break_even_prob(payout)
        self.assertAlmostEqual(be, 1.0 / 1.953, places=10)
        self.assertAlmostEqual(expected_value(be, payout, stake=1.0), 0.0, places=10)

        hold_sig = decide_signal(be + 0.005, payout, min_edge=0.01, safety_buffer=0.005, min_ev=0.0)
        self.assertEqual(hold_sig.action, "HOLD")

        trade_sig = decide_signal(be + 0.02, payout, min_edge=0.01, safety_buffer=0.005, min_ev=0.0)
        self.assertEqual(trade_sig.action, "TRADE")

        # Exact DP conservation: p_hit + p_bust + p_timeout == 1.0
        dp = exact_markov_dp_streak_probs(
            p_win=0.486,
            payout=1.953,
            start_bankroll=10.0,
            target_bankroll=13.0,
            base_stake=1.0,
            max_steps=12,
            multiplier=2.0,
        )
        self.assertAlmostEqual(dp.p_hit + dp.p_bust + dp.p_timeout, 1.0, places=9)
        self.assertGreater(dp.p_bust, 0.0)

        # Verify staking simulator explicit HIT / BUST / TIMEOUT accounting
        bust_res = simulate_staking_path(
            outcomes=[0, 0, 0, 0, 0],
            probs=[0.6, 0.6, 0.6, 0.6, 0.6],
            payout=1.95,
            start_bankroll=3.0,
            target_bankroll=6.0,
            base_stake=1.0,
            mode="isolated_martingale",
        )
        self.assertEqual(bust_res.status, "BUST")

        hit_res = simulate_staking_path(
            outcomes=[1, 1],
            probs=[0.6, 0.6],
            payout=2.0,
            start_bankroll=10.0,
            target_bankroll=12.0,
            base_stake=1.0,
            mode="flat",
        )
        self.assertEqual(hit_res.status, "HIT")
        self.assertEqual(hit_res.steps, 2)


if __name__ == "__main__":
    unittest.main()
