from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Optional, Sequence

import numpy as np

from deriv_quant_lab.backtest_and_walkforward import (
    BaselineGateResult,
    FoldMetric,
    evaluate_baseline_gate,
)
from deriv_quant_lab.contracts import (
    ContractFamily,
    ContractSide,
    ContractSpec,
    TickRecord,
    resolve_contract_outcome,
)
from deriv_quant_lab.features import build_dataset
from deriv_quant_lab.model import (
    CausalStandardScaler,
    EmpiricalBaseRateBaseline,
    EvaluationReport,
    Lag1MarkovBaseline,
    ManualMLP,
    evaluate_predictions,
    expected_calibration_error,
)
from deriv_quant_lab.stats_diagnostics import HitRateStats, compute_hit_rate_stats


UNIFORM_10_LOG_LOSS = math.log(10.0)


def softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_z = np.exp(np.clip(shifted, -60.0, 60.0))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def multiclass_log_loss(y_digits: np.ndarray, probs_10: np.ndarray) -> float:
    n = len(y_digits)
    if n == 0:
        return UNIFORM_10_LOG_LOSS
    idx = np.arange(n)
    p_true = np.clip(probs_10[idx, y_digits.astype(np.int64)], 1e-7, 1.0)
    return float(-np.mean(np.log(p_true)))


def multiclass_calibration(
    y_digits: np.ndarray,
    probs_10: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, float]:
    """Return (mean_ovr_ece, top_class_confidence_ece)."""
    if len(y_digits) == 0:
        return 0.0, 0.0
    ovr_eces: list[float] = []
    for d in range(10):
        y_bin = (y_digits == d).astype(np.float64)
        ece_d, _ = expected_calibration_error(y_bin, probs_10[:, d], n_bins=n_bins)
        ovr_eces.append(ece_d)
    pred_cls = np.argmax(probs_10, axis=1)
    max_conf = np.max(probs_10, axis=1)
    top_correct = (pred_cls == y_digits).astype(np.float64)
    top_ece, _ = expected_calibration_error(top_correct, max_conf, n_bins=n_bins)
    return float(np.mean(ovr_eces)), float(top_ece)


def build_digit_softmax_dataset(
    ticks: Sequence[TickRecord],
    lookback: int = 12,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """
    Build strictly causal dataset where row `t_idx` encodes one-hot last `lookback` digits
    from `ticks[t_idx - lookback + 1 : t_idx + 1]` and predicts `ticks[t_idx + 1].last_digit`.
    """
    if lookback < 1:
        raise ValueError(f"lookback must be >= 1, got {lookback}")
    n_ticks = len(ticks)
    if n_ticks <= lookback + 1:
        raise ValueError(f"Need > {lookback + 1} ticks, got {n_ticks}")

    n_rows = n_ticks - 1 - lookback
    X = np.zeros((n_rows, 10 * lookback), dtype=np.float64)
    y = np.zeros(n_rows, dtype=np.int64)
    t_indices: list[int] = []

    for row_i, t_idx in enumerate(range(lookback, n_ticks - 1)):
        for lag in range(lookback):
            d = int(ticks[t_idx - lag].last_digit)
            if 0 <= d <= 9:
                X[row_i, lag * 10 + d] = 1.0
        y[row_i] = int(ticks[t_idx + 1].last_digit)
        t_indices.append(t_idx)

    return X, y, t_indices


class UniformDigitBaseline:
    """Predicts exact discrete uniform 10% probability for digits 0..9."""

    def fit(self, y_train: np.ndarray) -> "UniformDigitBaseline":
        return self

    def predict_proba(self, n: int) -> np.ndarray:
        return np.full((n, 10), 0.1, dtype=np.float64)


class DigitLag1MarkovBaseline:
    """Smoothed 10x10 lag-1 transition matrix P(digit_{t+1}=j | digit_t=i)."""

    def __init__(self, smoothing: float = 2.0) -> None:
        self.smoothing = smoothing
        self.transition_matrix = np.full((10, 10), 0.1, dtype=np.float64)
        self.marginal = np.full(10, 0.1, dtype=np.float64)

    def fit(
        self,
        ticks: Sequence[TickRecord],
        tick_indices: Sequence[int],
        y_digits: np.ndarray,
    ) -> "DigitLag1MarkovBaseline":
        counts = np.zeros((10, 10), dtype=np.float64)
        marg_counts = np.zeros(10, dtype=np.float64)
        for t_idx, next_d in zip(tick_indices, y_digits):
            prev_d = int(ticks[t_idx].last_digit)
            nd = int(next_d)
            if 0 <= prev_d <= 9 and 0 <= nd <= 9:
                counts[prev_d, nd] += 1.0
                marg_counts[nd] += 1.0

        total = float(np.sum(marg_counts))
        if total > 0.0:
            self.marginal = (marg_counts + self.smoothing * 0.1) / (total + self.smoothing)
        else:
            self.marginal = np.full(10, 0.1, dtype=np.float64)

        prior = self.smoothing * self.marginal
        for i in range(10):
            row_tot = float(np.sum(counts[i]))
            self.transition_matrix[i] = (counts[i] + prior) / (row_tot + self.smoothing)
        return self

    def predict_proba(
        self,
        ticks: Sequence[TickRecord],
        tick_indices: Sequence[int],
    ) -> np.ndarray:
        out = np.zeros((len(tick_indices), 10), dtype=np.float64)
        for row_i, t_idx in enumerate(tick_indices):
            prev_d = int(ticks[t_idx].last_digit)
            out[row_i] = self.transition_matrix[prev_d] if 0 <= prev_d <= 9 else self.marginal
        return out


class DigitSoftmaxMLP:
    """
    Additive 10-class digit distribution neural network implemented strictly in NumPy
    with manual backpropagation, softmax output, multiclass cross-entropy, L2 decay,
    causal input standardization, and JSON/NPZ checkpoint persistence.
    """

    def __init__(
        self,
        lookback: int = 12,
        hidden_dims: Sequence[int] = (32, 16),
        activation: Literal["relu", "tanh"] = "tanh",
        l2_reg: float = 2e-3,
        lr: float = 1.5e-3,
        optimizer: Literal["adam", "sgd"] = "adam",
        seed: int = 42,
    ) -> None:
        self.lookback = int(lookback)
        self.input_dim = 10 * self.lookback
        self.hidden_dims = [int(h) for h in hidden_dims]
        self.activation = activation
        self.l2_reg = float(l2_reg)
        self.lr = float(lr)
        self.optimizer = optimizer
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.scaler = CausalStandardScaler()

        self.train_epoch_start: Optional[int] = None
        self.train_epoch_end: Optional[int] = None
        self.n_train_samples: int = 0

        dims = [self.input_dim, *self.hidden_dims, 10]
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
                a = softmax_rows(z)
            acts.append(a)

        return a, pre_acts, acts

    def compute_loss_and_grads(
        self,
        X: np.ndarray,
        y_digits: np.ndarray,
    ) -> tuple[float, list[np.ndarray], list[np.ndarray]]:
        X_f64 = np.asarray(X, dtype=np.float64)
        y_int = np.asarray(y_digits, dtype=np.int64).reshape(-1)
        m = float(X_f64.shape[0])

        Y_oh = np.zeros((len(y_int), 10), dtype=np.float64)
        Y_oh[np.arange(len(y_int)), y_int] = 1.0

        probs, pre_acts, acts = self.forward_cache(X_f64)
        z_out = pre_acts[-1]
        z_shift = z_out - np.max(z_out, axis=1, keepdims=True)
        log_probs = z_shift - np.log(np.sum(np.exp(z_shift), axis=1, keepdims=True))
        ce = float(-np.mean(np.sum(Y_oh * log_probs, axis=1)))
        l2_term = 0.5 * self.l2_reg * sum(float(np.sum(w * w)) for w in self.weights)
        total_loss = float(ce + l2_term)

        num_layers = len(self.weights)
        dW: list[np.ndarray] = [np.zeros_like(w, dtype=np.float64) for w in self.weights]
        db: list[np.ndarray] = [np.zeros_like(b, dtype=np.float64) for b in self.biases]

        # Exact softmax cross-entropy gradient wrt output logits: (probs - Y_onehot) / m
        dz = (probs - Y_oh) / m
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

    def set_training_epoch_range(
        self,
        start_epoch: Optional[int],
        end_epoch: Optional[int],
        n_train_samples: int,
    ) -> None:
        self.train_epoch_start = int(start_epoch) if start_epoch is not None else None
        self.train_epoch_end = int(end_epoch) if end_epoch is not None else None
        self.n_train_samples = int(n_train_samples)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 60,
        batch_size: int = 64,
        patience: int = 8,
        epoch_range: Optional[tuple[int, int]] = None,
    ) -> dict[str, list[float]]:
        Xs_train = self.scaler.fit_transform(X_train)
        Xs_val = self.scaler.transform(X_val) if X_val is not None and len(X_val) > 0 else None
        if epoch_range is not None:
            self.set_training_epoch_range(epoch_range[0], epoch_range[1], len(X_train))
        else:
            self.n_train_samples = len(X_train)

        history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
        best_val_loss = float("inf")
        best_weights = [w.copy() for w in self.weights]
        best_biases = [b.copy() for b in self.biases]
        wait = 0

        n = Xs_train.shape[0]
        for _ in range(epochs):
            perm = self.rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                _, dW, db = self.compute_loss_and_grads(Xs_train[idx], y_train[idx])
                self._apply_grads(dW, db)

            train_probs, _, _ = self.forward_cache(Xs_train)
            tr_ll = multiclass_log_loss(y_train, train_probs)
            history["train_loss"].append(tr_ll)

            if Xs_val is not None and y_val is not None and len(y_val) > 0:
                val_probs, _, _ = self.forward_cache(Xs_val)
                val_ll = multiclass_log_loss(y_val, val_probs)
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
        probs = np.clip(probs, 1e-7, 1.0)
        return probs / np.sum(probs, axis=1, keepdims=True)

    def to_dict(self) -> dict:
        if self.scaler.mean_ is None or self.scaler.std_ is None:
            raise RuntimeError("Cannot serialize model checkpoint before scaler is fitted")
        return {
            "model_type": "DigitSoftmaxMLP",
            "schema_version": 1,
            "config": {
                "lookback": self.lookback,
                "input_dim": self.input_dim,
                "hidden_dims": list(self.hidden_dims),
                "activation": self.activation,
                "l2_reg": self.l2_reg,
                "lr": self.lr,
                "optimizer": self.optimizer,
                "seed": self.seed,
            },
            "training_epoch_range": {
                "start_epoch": self.train_epoch_start,
                "end_epoch": self.train_epoch_end,
                "n_train_samples": self.n_train_samples,
            },
            "scaler": {
                "mean": self.scaler.mean_.tolist(),
                "std": self.scaler.std_.tolist(),
            },
            "weights": [w.tolist() for w in self.weights],
            "biases": [b.tolist() for b in self.biases],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DigitSoftmaxMLP":
        cfg = data["config"]
        model = cls(
            lookback=int(cfg["lookback"]),
            hidden_dims=cfg["hidden_dims"],
            activation=cfg["activation"],
            l2_reg=float(cfg["l2_reg"]),
            lr=float(cfg["lr"]),
            optimizer=cfg["optimizer"],
            seed=int(cfg["seed"]),
        )
        ep_info = data.get("training_epoch_range", {})
        model.set_training_epoch_range(
            ep_info.get("start_epoch"),
            ep_info.get("end_epoch"),
            int(ep_info.get("n_train_samples", 0)),
        )
        scaler_data = data["scaler"]
        model.scaler.mean_ = np.asarray(scaler_data["mean"], dtype=np.float64)
        model.scaler.std_ = np.asarray(scaler_data["std"], dtype=np.float64)
        model.weights = [np.asarray(w, dtype=np.float64) for w in data["weights"]]
        model.biases = [np.asarray(b, dtype=np.float64) for b in data["biases"]]
        return model

    def save_checkpoint(self, path: Path | str) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        if out_path.suffix.lower() == ".npz":
            arrays: dict[str, np.ndarray] = {
                "scaler_mean": np.asarray(payload["scaler"]["mean"], dtype=np.float64),
                "scaler_std": np.asarray(payload["scaler"]["std"], dtype=np.float64),
                "metadata_json": np.array(
                    json.dumps(
                        {
                            "model_type": payload["model_type"],
                            "schema_version": payload["schema_version"],
                            "config": payload["config"],
                            "training_epoch_range": payload["training_epoch_range"],
                            "n_layers": len(self.weights),
                        }
                    )
                ),
            }
            for i, (w, b) in enumerate(zip(self.weights, self.biases)):
                arrays[f"w_{i}"] = w
                arrays[f"b_{i}"] = b
            np.savez(out_path, **arrays)
        else:
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load_checkpoint(cls, path: Path | str) -> "DigitSoftmaxMLP":
        in_path = Path(path)
        if in_path.suffix.lower() == ".npz":
            with np.load(in_path, allow_pickle=False) as zf:
                meta = json.loads(str(zf["metadata_json"].item()))
                n_layers = int(meta["n_layers"])
                data = {
                    **meta,
                    "scaler": {
                        "mean": zf["scaler_mean"].tolist(),
                        "std": zf["scaler_std"].tolist(),
                    },
                    "weights": [zf[f"w_{i}"].tolist() for i in range(n_layers)],
                    "biases": [zf[f"b_{i}"].tolist() for i in range(n_layers)],
                }
                return cls.from_dict(data)
        data = json.loads(in_path.read_text(encoding="utf-8"))
        return cls.from_dict(data)


def marginalize_digit_probs(probs_10: np.ndarray, spec: ContractSpec) -> np.ndarray:
    """Marginalize 10-class digit distribution (m, 10) into contract win probability P(win)."""
    probs = np.asarray(probs_10, dtype=np.float64)
    if probs.ndim == 1:
        probs = probs.reshape(1, 10)
    if probs.shape[1] != 10:
        raise ValueError(f"Expected 10 probability columns, got {probs.shape}")

    if spec.side == ContractSide.OVER:
        out = np.sum(probs[:, spec.barrier + 1 :], axis=1)
    elif spec.side == ContractSide.UNDER:
        out = np.sum(probs[:, : spec.barrier], axis=1)
    elif spec.side == ContractSide.EVEN:
        out = np.sum(probs[:, [0, 2, 4, 6, 8]], axis=1)
    elif spec.side == ContractSide.ODD:
        out = np.sum(probs[:, [1, 3, 5, 7, 9]], axis=1)
    elif spec.side == ContractSide.MATCH:
        out = probs[:, spec.target_digit]
    elif spec.side == ContractSide.DIFF:
        out = 1.0 - probs[:, spec.target_digit]
    else:
        raise ValueError(
            f"Digit probability marginalization is undefined for non-digit contract side {spec.side.value}"
        )
    return np.clip(out, 1e-7, 1.0 - 1e-7)


@dataclass(frozen=True)
class MulticlassDigitReport:
    model_name: str
    n_samples: int
    log_loss: float
    uniform_log_loss_ref: float
    top1_correct: int
    top1_accuracy: float
    top1_stats: HitRateStats
    ovr_ece: float
    top_class_ece: float


@dataclass
class DigitSoftmaxComparisonSummary:
    n_folds: int
    total_test_samples: int
    uniform_multiclass: MulticlassDigitReport
    markov10_multiclass: MulticlassDigitReport
    softmax_multiclass: MulticlassDigitReport
    binary_mlp_report: EvaluationReport
    softmax_marginalized_report: EvaluationReport
    raw_binary_mlp_report: EvaluationReport
    raw_softmax_marginalized_report: EvaluationReport
    markov_binary_report: EvaluationReport
    markov10_marginalized_report: EvaluationReport
    base_rate_report: EvaluationReport
    binary_mlp_gate: BaselineGateResult
    softmax_marginalized_gate: BaselineGateResult


def _build_multiclass_report(
    model_name: str,
    y_digits: np.ndarray,
    probs_10: np.ndarray,
) -> MulticlassDigitReport:
    n = len(y_digits)
    ll = multiclass_log_loss(y_digits, probs_10)
    preds = np.argmax(probs_10, axis=1)
    correct = int(np.sum(preds == y_digits))
    acc = correct / float(max(1, n))
    ovr_ece, top_ece = multiclass_calibration(y_digits, probs_10)
    stats = compute_hit_rate_stats(correct, n, base_rate=0.10, break_even_rate=0.10)
    return MulticlassDigitReport(
        model_name=model_name,
        n_samples=n,
        log_loss=ll,
        uniform_log_loss_ref=UNIFORM_10_LOG_LOSS,
        top1_correct=correct,
        top1_accuracy=acc,
        top1_stats=stats,
        ovr_ece=ovr_ece,
        top_class_ece=top_ece,
    )


def run_digit_softmax_comparison(
    ticks: Sequence[TickRecord],
    spec: ContractSpec,
    payout: float,
    train_window: int = 500,
    val_window: int = 150,
    test_window: int = 150,
    expanding: bool = False,
    active_min_edge: float = 0.01,
    safety_buffer: float = 0.0,
    min_ev: float = 0.0,
    seed: int = 42,
) -> DigitSoftmaxComparisonSummary:
    """
    Evaluate 10-class DigitSoftmaxMLP against Uniform (ln(10)) & 10x10 Markov, AND
    marginalize its digit predictions to the binary digit contract on the exact same
    chronological folds and baseline gate as ManualMLP.
    """
    if spec.family == ContractFamily.RISE_FALL:
        raise ValueError("DigitSoftmaxMLP head-to-head comparison applies only to digit contract families")

    X_bin, y_bin, _, t_idx_bin = build_dataset(ticks, spec)
    X_dig, y_dig, t_idx_dig = build_digit_softmax_dataset(ticks, lookback=spec.lookback)

    if len(t_idx_bin) != len(t_idx_dig) or t_idx_bin != t_idx_dig:
        raise RuntimeError("Alignment mismatch between binary dataset and 10-class digit dataset")

    n = len(X_bin)
    min_needed = train_window + val_window + test_window
    if n < min_needed:
        raise ValueError(f"Need at least {min_needed} feature rows for comparison, got {n}")

    all_y_dig: list[np.ndarray] = []
    all_p10_soft: list[np.ndarray] = []
    all_p10_mk: list[np.ndarray] = []
    all_p10_uni: list[np.ndarray] = []

    all_y_bin: list[np.ndarray] = []
    all_p_mlp: list[np.ndarray] = []
    all_p_soft_bin: list[np.ndarray] = []
    all_p_mk_bin: list[np.ndarray] = []
    all_p_mk10_bin: list[np.ndarray] = []
    all_p_base: list[np.ndarray] = []

    folds_mlp: list[FoldMetric] = []
    folds_soft: list[FoldMetric] = []
    cum_mlp_pnl = 0.0
    cum_soft_pnl = 0.0

    cursor = train_window + val_window
    fold_idx = 0

    while cursor < n:
        test_end = min(n, cursor + test_window)
        tr_start = 0 if expanding else (cursor - val_window - train_window)
        tr_end = cursor - val_window
        val_start = tr_end
        val_end = cursor

        idx_tr = t_idx_bin[tr_start:tr_end]
        idx_te = t_idx_bin[cursor:test_end]

        # Binary ManualMLP
        bin_mlp = ManualMLP(
            input_dim=X_bin.shape[1],
            hidden_dims=(24, 12),
            activation="tanh",
            l2_reg=2e-3,
            lr=1e-3,
            seed=seed + fold_idx,
        )
        bin_mlp.fit(
            X_bin[tr_start:tr_end],
            y_bin[tr_start:tr_end],
            X_bin[val_start:val_end],
            y_bin[val_start:val_end],
            epochs=60,
            batch_size=64,
            patience=8,
        )
        p_mlp = bin_mlp.predict_proba(X_bin[cursor:test_end])

        # 10-class DigitSoftmaxMLP
        soft_mlp = DigitSoftmaxMLP(
            lookback=spec.lookback,
            hidden_dims=(32, 16),
            activation="tanh",
            l2_reg=2e-3,
            lr=1.5e-3,
            seed=seed + fold_idx,
        )
        soft_mlp.fit(
            X_dig[tr_start:tr_end],
            y_dig[tr_start:tr_end],
            X_dig[val_start:val_end],
            y_dig[val_start:val_end],
            epochs=60,
            batch_size=64,
            patience=8,
            epoch_range=(ticks[idx_tr[0]].epoch, ticks[idx_tr[-1]].epoch),
        )
        p10_soft = soft_mlp.predict_proba(X_dig[cursor:test_end])
        p10_mk = DigitLag1MarkovBaseline(smoothing=2.0).fit(ticks, idx_tr, y_dig[tr_start:tr_end]).predict_proba(ticks, idx_te)
        p10_uni = UniformDigitBaseline().fit(y_dig[tr_start:tr_end]).predict_proba(len(idx_te))

        p_soft_bin = marginalize_digit_probs(p10_soft, spec)
        p_mk10_bin = marginalize_digit_probs(p10_mk, spec)

        y_tr_bin = y_bin[tr_start:tr_end]
        y_te_bin = y_bin[cursor:test_end]
        p_base = EmpiricalBaseRateBaseline().fit(y_tr_bin).predict_proba(len(y_te_bin))
        p_mk_bin = Lag1MarkovBaseline(spec).fit(ticks, idx_tr, y_tr_bin).predict_proba(ticks, idx_te)

        f_mlp = evaluate_predictions(y_te_bin, p_mlp, payout, active_min_edge, safety_buffer, min_ev, True)
        f_soft = evaluate_predictions(y_te_bin, p_soft_bin, payout, active_min_edge, safety_buffer, min_ev, True)
        f_mk = evaluate_predictions(y_te_bin, p_mk_bin, payout, active_min_edge, safety_buffer, min_ev, True)
        f_bs = evaluate_predictions(y_te_bin, p_base, payout, active_min_edge, safety_buffer, min_ev, True)
        cum_mlp_pnl += f_mlp.realized_pnl
        cum_soft_pnl += f_soft.realized_pnl

        folds_mlp.append(
            FoldMetric(
                fold_index=fold_idx + 1,
                test_samples=len(y_te_bin),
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
                cum_mlp_pnl=cum_mlp_pnl,
            )
        )
        folds_soft.append(
            FoldMetric(
                fold_index=fold_idx + 1,
                test_samples=len(y_te_bin),
                mlp_log_loss=f_soft.log_loss,
                markov_log_loss=f_mk.log_loss,
                base_log_loss=f_bs.log_loss,
                mlp_brier=f_soft.brier_score,
                markov_brier=f_mk.brier_score,
                base_brier=f_bs.brier_score,
                mlp_ece=f_soft.ece,
                markov_ece=f_mk.ece,
                base_ece=f_bs.ece,
                mlp_trades=f_soft.n_trades,
                mlp_pnl=f_soft.realized_pnl,
                cum_mlp_pnl=cum_soft_pnl,
            )
        )

        all_y_dig.append(y_dig[cursor:test_end])
        all_p10_soft.append(p10_soft)
        all_p10_mk.append(p10_mk)
        all_p10_uni.append(p10_uni)

        all_y_bin.append(y_te_bin)
        all_p_mlp.append(p_mlp)
        all_p_soft_bin.append(p_soft_bin)
        all_p_mk_bin.append(p_mk_bin)
        all_p_mk10_bin.append(p_mk10_bin)
        all_p_base.append(p_base)

        cursor = test_end
        fold_idx += 1
        if test_end == n:
            break

    y_dig_cat = np.concatenate(all_y_dig)
    p10_soft_cat = np.vstack(all_p10_soft)
    p10_mk_cat = np.vstack(all_p10_mk)
    p10_uni_cat = np.vstack(all_p10_uni)

    y_bin_cat = np.concatenate(all_y_bin)
    p_mlp_cat = np.concatenate(all_p_mlp)
    p_soft_bin_cat = np.concatenate(all_p_soft_bin)
    p_mk_cat = np.concatenate(all_p_mk_bin)
    p_mk10_cat = np.concatenate(all_p_mk10_bin)
    p_base_cat = np.concatenate(all_p_base)

    raw_bin_mlp = evaluate_predictions(y_bin_cat, p_mlp_cat, payout, active_min_edge, safety_buffer, min_ev, True)
    raw_soft_bin = evaluate_predictions(y_bin_cat, p_soft_bin_cat, payout, active_min_edge, safety_buffer, min_ev, True)
    mk_rep = evaluate_predictions(y_bin_cat, p_mk_cat, payout, active_min_edge, safety_buffer, min_ev, True)
    mk10_rep = evaluate_predictions(y_bin_cat, p_mk10_cat, payout, active_min_edge, safety_buffer, min_ev, True)
    bs_rep = evaluate_predictions(y_bin_cat, p_base_cat, payout, active_min_edge, safety_buffer, min_ev, True)

    bin_gate = evaluate_baseline_gate(raw_bin_mlp, mk_rep, bs_rep, folds_mlp)
    soft_gate = evaluate_baseline_gate(raw_soft_bin, mk_rep, bs_rep, folds_soft)

    gated_bin_mlp = evaluate_predictions(
        y_bin_cat, p_mlp_cat, payout, active_min_edge, safety_buffer, min_ev, bin_gate.passed
    )
    gated_soft_bin = evaluate_predictions(
        y_bin_cat, p_soft_bin_cat, payout, active_min_edge, safety_buffer, min_ev, soft_gate.passed
    )

    return DigitSoftmaxComparisonSummary(
        n_folds=fold_idx,
        total_test_samples=len(y_bin_cat),
        uniform_multiclass=_build_multiclass_report("Uniform (0..9)", y_dig_cat, p10_uni_cat),
        markov10_multiclass=_build_multiclass_report("10x10 Lag-1 Markov", y_dig_cat, p10_mk_cat),
        softmax_multiclass=_build_multiclass_report("DigitSoftmaxMLP (10-class)", y_dig_cat, p10_soft_cat),
        binary_mlp_report=gated_bin_mlp,
        softmax_marginalized_report=gated_soft_bin,
        raw_binary_mlp_report=raw_bin_mlp,
        raw_softmax_marginalized_report=raw_soft_bin,
        markov_binary_report=mk_rep,
        markov10_marginalized_report=mk10_rep,
        base_rate_report=bs_rep,
        binary_mlp_gate=bin_gate,
        softmax_marginalized_gate=soft_gate,
    )


def serialize_digit_softmax_comparison(
    comp: DigitSoftmaxComparisonSummary,
    spec: ContractSpec,
    payout: float,
) -> dict:
    return {
        "schema_version": 1,
        "symbol": spec.symbol,
        "side": spec.side.value,
        "payout": float(payout),
        "n_folds": comp.n_folds,
        "total_test_samples": comp.total_test_samples,
        "uniform_multiclass": asdict(comp.uniform_multiclass),
        "markov10_multiclass": asdict(comp.markov10_multiclass),
        "softmax_multiclass": asdict(comp.softmax_multiclass),
        "binary_mlp_report": asdict(comp.binary_mlp_report),
        "softmax_marginalized_report": asdict(comp.softmax_marginalized_report),
        "raw_binary_mlp_report": asdict(comp.raw_binary_mlp_report),
        "raw_softmax_marginalized_report": asdict(comp.raw_softmax_marginalized_report),
        "markov_binary_report": asdict(comp.markov_binary_report),
        "markov10_marginalized_report": asdict(comp.markov10_marginalized_report),
        "base_rate_report": asdict(comp.base_rate_report),
        "binary_mlp_gate": asdict(comp.binary_mlp_gate),
        "softmax_marginalized_gate": asdict(comp.softmax_marginalized_gate),
    }

