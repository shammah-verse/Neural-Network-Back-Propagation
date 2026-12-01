from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Sequence
import numpy as np

from deriv_quant_lab.contracts import (
    ContractFamily,
    ContractSpec,
    TickRecord,
    break_even_prob,
    decide_signal,
    expected_value,
)
from deriv_quant_lab.stats_diagnostics import compute_hit_rate_stats


EPS = 1e-12


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def binary_log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    p = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(np.mean((y_prob - y_true) ** 2))


@dataclass(frozen=True)
class CalibrationBin:
    bin_lower: float
    bin_upper: float
    count: int
    avg_pred: float
    empirical_rate: float
    abs_error: float


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[CalibrationBin]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y_true)
    ece = 0.0
    bins: list[CalibrationBin] = []

    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            bins.append(CalibrationBin(lo, hi, 0, (lo + hi) / 2.0, 0.0, 0.0))
            continue
        avg_p = float(np.mean(y_prob[mask]))
        emp = float(np.mean(y_true[mask]))
        err = abs(avg_p - emp)
        ece += (cnt / max(1, n)) * err
        bins.append(CalibrationBin(lo, hi, cnt, avg_p, emp, err))
    return float(ece), bins


@dataclass
class EvaluationReport:
    n_samples: int
    n_trades: int
    trade_rate: float
    hit_rate: float
    log_loss: float
    brier_score: float
    ece: float
    realized_pnl: float
    roi: float
    n_wins: int = 0
    hit_rate_ci_low: float = 0.0
    hit_rate_ci_high: float = 0.0
    p_value_vs_base: float = 1.0
    p_value_vs_breakeven: float = 1.0


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    payout: float,
    min_edge: float = 0.01,
    safety_buffer: float = 0.0,
    min_ev: float = 0.0,
    gate_passed: bool = True,
) -> EvaluationReport:
    ll = binary_log_loss(y_true, y_prob)
    bs = brier_score(y_true, y_prob)
    ece, _ = expected_calibration_error(y_true, y_prob)

    n_trades = 0
    wins = 0
    pnl = 0.0
    for yt, yp in zip(y_true, y_prob):
        sig = decide_signal(
            prob=float(yp),
            payout=payout,
            min_edge=min_edge,
            min_ev=min_ev,
            gate_passed=gate_passed,
            safety_buffer=safety_buffer,
        )
        if sig.action == "TRADE":
            n_trades += 1
            if int(round(yt)) == 1:
                wins += 1
                pnl += payout - 1.0
            else:
                pnl -= 1.0

    hit_rate = (wins / n_trades) if n_trades > 0 else 0.0
    roi = (pnl / n_trades) if n_trades > 0 else 0.0
    empirical_base = float(np.mean(y_true)) if len(y_true) > 0 else 0.5
    be_rate = break_even_prob(payout)
    hit_stats = compute_hit_rate_stats(wins, n_trades, empirical_base, be_rate)

    return EvaluationReport(
        n_samples=len(y_true),
        n_trades=n_trades,
        trade_rate=n_trades / max(1, len(y_true)),
        hit_rate=hit_rate,
        log_loss=ll,
        brier_score=bs,
        ece=ece,
        realized_pnl=pnl,
        roi=roi,
        n_wins=wins,
        hit_rate_ci_low=hit_stats.ci_low,
        hit_rate_ci_high=hit_stats.ci_high,
        p_value_vs_base=hit_stats.p_value_vs_base,
        p_value_vs_breakeven=hit_stats.p_value_vs_breakeven,
    )


class CausalStandardScaler:
    """Standardizes features using mean/std fitted strictly on training split."""

    def __init__(self) -> None:
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "CausalStandardScaler":
        self.mean_ = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        self.std_ = np.where(std < 1e-8, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Scaler must be fitted before transform()")
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class EmpiricalBaseRateBaseline:
    """Predicts the smoothed empirical positive base rate observed on training fold."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.p_hat: float = 0.5

    def fit(self, y_train: np.ndarray) -> "EmpiricalBaseRateBaseline":
        wins = float(np.sum(y_train))
        n = float(len(y_train))
        self.p_hat = float(np.clip((wins + self.alpha) / (n + 2.0 * self.alpha), 1e-5, 1.0 - 1e-5))
        return self

    def predict_proba(self, n: int) -> np.ndarray:
        return np.full(n, self.p_hat, dtype=np.float64)


class Lag1MarkovBaseline:
    """
    Smoothed Lag-1 Markov transition baseline: P(win_{t+1} | state_t).
    - Digit contracts: state_t = ticks[t].last_digit (0..9)
    - Even/Odd: state_t = ticks[t].last_digit % 2 (0..1)
    - Rise/Fall: state_t = ticks[t].direction (-1, 0, +1)
    """

    def __init__(self, spec: ContractSpec, smoothing: float = 2.0) -> None:
        self.spec = spec
        self.smoothing = smoothing
        self.state_probs: dict[int, float] = {}
        self.fallback_p: float = 0.5

    def _extract_state(self, tick: TickRecord) -> int:
        if self.spec.family == ContractFamily.EVEN_ODD:
            return tick.last_digit % 2
        if self.spec.family == ContractFamily.RISE_FALL:
            return tick.direction
        return tick.last_digit

    def fit(
        self,
        ticks: Sequence[TickRecord],
        tick_indices: Sequence[int],
        y_train: np.ndarray,
    ) -> "Lag1MarkovBaseline":
        counts: dict[int, list[float]] = {}
        total_wins = 0.0
        for idx, y_val in zip(tick_indices, y_train):
            state = self._extract_state(ticks[idx])
            if state not in counts:
                counts[state] = [0.0, 0.0]
            counts[state][0] += float(y_val)
            counts[state][1] += 1.0
            total_wins += float(y_val)

        n = max(1, len(y_train))
        self.fallback_p = float(np.clip((total_wins + self.smoothing) / (n + 2.0 * self.smoothing), 1e-5, 1.0 - 1e-5))
        self.state_probs = {}
        for state, (wins, cnt) in counts.items():
            # Shrink toward empirical base rate
            prior_w = self.smoothing * self.fallback_p
            prior_l = self.smoothing * (1.0 - self.fallback_p)
            self.state_probs[state] = float(
                np.clip((wins + prior_w) / (cnt + prior_w + prior_l), 1e-5, 1.0 - 1e-5)
            )
        return self

    def predict_proba(self, ticks: Sequence[TickRecord], tick_indices: Sequence[int]) -> np.ndarray:
        preds = [
            self.state_probs.get(self._extract_state(ticks[idx]), self.fallback_p)
            for idx in tick_indices
        ]
        return np.asarray(preds, dtype=np.float64)


class ManualMLP:
    """
    Multi-Layer Perceptron implemented strictly in NumPy with manual backpropagation.
    Supports configurable hidden layers, ReLU/tanh activations, sigmoid output,
    L2 weight decay, mini-batch SGD or Adam, and early stopping on validation log-loss.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (32, 16),
        activation: Literal["relu", "tanh"] = "tanh",
        l2_reg: float = 1e-3,
        lr: float = 1e-3,
        optimizer: Literal["adam", "sgd"] = "adam",
        seed: int = 42,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_dims = list(hidden_dims)
        self.activation = activation
        self.l2_reg = l2_reg
        self.lr = lr
        self.optimizer = optimizer
        self.rng = np.random.default_rng(seed)
        self.scaler = CausalStandardScaler()

        dims = [input_dim, *self.hidden_dims, 1]
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []

        for idx in range(len(dims) - 1):
            fan_in, fan_out = dims[idx], dims[idx + 1]
            if idx < len(dims) - 2 and activation == "relu":
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(1.0 / fan_in)
            self.weights.append(self.rng.normal(0.0, scale, size=(fan_in, fan_out)).astype(np.float64))
            self.biases.append(np.zeros((1, fan_out), dtype=np.float64))

        # Adam state
        self._m_w = [np.zeros_like(w) for w in self.weights]
        self._v_w = [np.zeros_like(w) for w in self.weights]
        self._m_b = [np.zeros_like(b) for b in self.biases]
        self._v_b = [np.zeros_like(b) for b in self.biases]
        self._step = 0

    def _act_forward(self, z: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return np.maximum(0.0, z)
        return np.tanh(z)

    def _act_backward(self, z: np.ndarray, a: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return (z > 0.0).astype(np.float64)
        return 1.0 - a * a

    def forward_cache(self, X: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        """Run forward pass on already-scaled X, returning (probs, pre_acts, acts)."""
        a = np.asarray(X, dtype=np.float64)
        pre_acts: list[np.ndarray] = []
        acts: list[np.ndarray] = [a]

        num_layers = len(self.weights)
        for i in range(num_layers):
            z = a @ self.weights[i] + self.biases[i]
            pre_acts.append(z)
            if i < num_layers - 1:
                a = self._act_forward(z)
            else:
                a = sigmoid(z)
            acts.append(a)

        return a.reshape(-1), pre_acts, acts

    def compute_loss_and_grads(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> tuple[float, list[np.ndarray], list[np.ndarray]]:
        """Compute regularized binary cross-entropy loss and exact manual gradients."""
        X_f64 = np.asarray(X, dtype=np.float64)
        y_col = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        m = float(X_f64.shape[0])

        _, pre_acts, acts = self.forward_cache(X_f64)
        z_out = pre_acts[-1]
        bce = float(np.mean(np.logaddexp(0.0, z_out) - y_col * z_out))
        l2_term = 0.5 * self.l2_reg * sum(float(np.sum(w * w)) for w in self.weights)
        total_loss = float(bce + l2_term)

        num_layers = len(self.weights)
        dW: list[np.ndarray] = [np.zeros_like(w, dtype=np.float64) for w in self.weights]
        db: list[np.ndarray] = [np.zeros_like(b, dtype=np.float64) for b in self.biases]

        # Output layer gradient: d(BCE)/d(z_L) = (sigmoid(z_L) - y) / m
        dz = (acts[-1] - y_col) / m
        for i in range(num_layers - 1, -1, -1):
            a_prev = acts[i]
            dW[i] = (a_prev.T @ dz) + self.l2_reg * self.weights[i]
            db[i] = np.sum(dz, axis=0, keepdims=True)
            if i > 0:
                da_prev = dz @ self.weights[i].T
                dz = da_prev * self._act_backward(pre_acts[i - 1], acts[i])

        return total_loss, dW, db

    def _apply_grads(self, dW: list[np.ndarray], db: list[np.ndarray]) -> None:
        if self.optimizer == "sgd":
            for i in range(len(self.weights)):
                self.weights[i] -= self.lr * dW[i]
                self.biases[i] -= self.lr * db[i]
            return

        # Adam optimizer
        self._step += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for i in range(len(self.weights)):
            self._m_w[i] = beta1 * self._m_w[i] + (1.0 - beta1) * dW[i]
            self._v_w[i] = beta2 * self._v_w[i] + (1.0 - beta2) * (dW[i] ** 2)
            mw_hat = self._m_w[i] / (1.0 - beta1 ** self._step)
            vw_hat = self._v_w[i] / (1.0 - beta2 ** self._step)
            self.weights[i] -= self.lr * mw_hat / (np.sqrt(vw_hat) + eps)

            self._m_b[i] = beta1 * self._m_b[i] + (1.0 - beta1) * db[i]
            self._v_b[i] = beta2 * self._v_b[i] + (1.0 - beta2) * (db[i] ** 2)
            mb_hat = self._m_b[i] / (1.0 - beta1 ** self._step)
            vb_hat = self._v_b[i] / (1.0 - beta2 ** self._step)
            self.biases[i] -= self.lr * mb_hat / (np.sqrt(vb_hat) + eps)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 80,
        batch_size: int = 64,
        patience: int = 10,
    ) -> dict[str, list[float]]:
        Xs_train = self.scaler.fit_transform(X_train)
        Xs_val = self.scaler.transform(X_val) if X_val is not None else None

        history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
        best_val_loss = float("inf")
        best_weights = [w.copy() for w in self.weights]
        best_biases = [b.copy() for b in self.biases]
        wait = 0

        n = Xs_train.shape[0]
        for _ in range(epochs):
            # Shuffle strictly INSIDE the training fold mini-batches (never across split boundaries)
            perm = self.rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                _, dW, db = self.compute_loss_and_grads(Xs_train[idx], y_train[idx])
                self._apply_grads(dW, db)

            train_probs, _, _ = self.forward_cache(Xs_train)
            tr_ll = binary_log_loss(y_train, train_probs)
            history["train_loss"].append(tr_ll)

            if Xs_val is not None and y_val is not None and len(y_val) > 0:
                val_probs, _, _ = self.forward_cache(Xs_val)
                val_ll = binary_log_loss(y_val, val_probs)
                history["val_loss"].append(val_ll)

                if val_ll < best_val_loss - 1e-6:
                    best_val_loss = val_ll
                    best_weights = [w.copy() for w in self.weights]
                    best_biases = [b.copy() for b in self.biases]
                    wait = 0
                else:
                    wait += 1
                    if wait >= patience:
                        break

        if Xs_val is not None and y_val is not None and len(y_val) > 0:
            self.weights = best_weights
            self.biases = best_biases
        return history

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        probs, _, _ = self.forward_cache(Xs)
        return np.clip(probs, 1e-7, 1.0 - 1e-7)
