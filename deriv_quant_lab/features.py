from __future__ import annotations

from typing import Sequence
import numpy as np

from deriv_quant_lab.contracts import (
    ContractFamily,
    ContractSide,
    ContractSpec,
    TickRecord,
    resolve_contract_outcome,
)


def _one_hot_digit(digit: int) -> list[float]:
    vec = [0.0] * 10
    vec[digit] = 1.0
    return vec


def _streak_length(flags: list[int]) -> float:
    """Signed streak length ending at the latest flag (positive for 1s, negative for 0s)."""
    if not flags:
        return 0.0
    last = flags[-1]
    count = 0
    for val in reversed(flags):
        if val == last:
            count += 1
        else:
            break
    return float(count if last == 1 else -count)


def build_feature_vector_at(
    ticks: Sequence[TickRecord],
    t_idx: int,
    spec: ContractSpec,
) -> tuple[np.ndarray, list[str]]:
    """
    Construct a strictly causal feature vector at tick index `t_idx` using ONLY `ticks[:t_idx+1]`.
    Never accesses `ticks[t_idx + 1:]`, guaranteeing zero lookahead leakage.
    """
    spec.validate()
    if t_idx < spec.lookback:
        raise ValueError(f"t_idx ({t_idx}) must be >= lookback ({spec.lookback})")

    window = ticks[t_idx - spec.lookback + 1 : t_idx + 1]
    digits = [tk.last_digit for tk in window]
    features: list[float] = []
    names: list[str] = []

    if spec.family == ContractFamily.OVER_UNDER:
        # 1. Lag one-hot digits over lookback
        for lag_i, d in enumerate(reversed(digits)):
            features.extend(_one_hot_digit(d))
            names.extend([f"lag{lag_i}_d{k}" for k in range(10)])

        # 2. Rolling digit frequencies over trailing lookback
        counts = [0.0] * 10
        for d in digits:
            counts[d] += 1.0
        features.extend([c / len(digits) for c in counts])
        names.extend([f"freq_d{k}" for k in range(10)])

        # 3. Rolling over/under rates for chosen barrier across causal sub-windows
        is_over = [1 if d > spec.barrier else 0 for d in digits]
        is_under = [1 if d < spec.barrier else 0 for d in digits]
        for w in (5, 10, 20, spec.lookback):
            sub_start = max(0, t_idx - w + 1)
            sub_digits = [ticks[j].last_digit for j in range(sub_start, t_idx + 1)]
            features.append(sum(1 for d in sub_digits if d > spec.barrier) / len(sub_digits))
            features.append(sum(1 for d in sub_digits if d < spec.barrier) / len(sub_digits))
            names.extend([f"over_rate_{w}", f"under_rate_{w}"])

        # 4. Current over/under run/streak length (normalized)
        target_flags = is_over if spec.side == ContractSide.OVER else is_under
        features.append(_streak_length(target_flags) / 10.0)
        names.append("barrier_streak_norm")

    elif spec.family == ContractFamily.EVEN_ODD:
        parities = [1.0 if d % 2 == 0 else 0.0 for d in digits]
        # 1. Lag parity indicators
        for lag_i, p in enumerate(reversed(parities)):
            features.append(p)
            names.append(f"lag{lag_i}_is_even")

        # 2. Rolling even ratios
        for w in (5, 10, 25, 50):
            sub_start = max(0, t_idx - w + 1)
            sub_digits = [ticks[j].last_digit for j in range(sub_start, t_idx + 1)]
            features.append(sum(1 for d in sub_digits if d % 2 == 0) / len(sub_digits))
            names.append(f"even_ratio_{w}")

        # 3. Alternating vs streak features
        streak = _streak_length([int(p) for p in parities]) / 10.0
        alternations = sum(
            1 for i in range(1, len(parities)) if parities[i] != parities[i - 1]
        ) / max(1, len(parities) - 1)
        features.extend([streak, alternations])
        names.extend(["parity_streak_norm", "alternation_rate"])

        # 4. Lag digit one-hot encoding (last 3 digits to keep dimensionality compact)
        for lag_i, d in enumerate(reversed(digits[-min(3, len(digits)) :])):
            features.extend(_one_hot_digit(d))
            names.extend([f"recent_lag{lag_i}_d{k}" for k in range(10)])

    elif spec.family == ContractFamily.MATCHES_DIFFERS:
        target = spec.target_digit
        match_flags = [1.0 if d == target else 0.0 for d in digits]
        # 1. Lag match indicators
        for lag_i, m in enumerate(reversed(match_flags)):
            features.append(m)
            names.append(f"lag{lag_i}_match_{target}")

        # 2. Empirical match rates over multiple windows
        for w in (10, 25, 50, 100):
            sub_start = max(0, t_idx - w + 1)
            sub_digits = [ticks[j].last_digit for j in range(sub_start, t_idx + 1)]
            features.append(sum(1 for d in sub_digits if d == target) / len(sub_digits))
            names.append(f"match_rate_{w}")

        # 3. Ticks since last match of D (causal scan backward from t_idx)
        ticks_since = 0
        found = False
        for j in range(t_idx, max(-1, t_idx - 100), -1):
            if ticks[j].last_digit == target:
                found = True
                break
            ticks_since += 1
        features.append((ticks_since if found else 100) / 100.0)
        names.append("ticks_since_match_norm")

        # 4. Empirical 10-digit distribution + last digit one-hot
        dist_start = max(0, t_idx - 50 + 1)
        dist_digits = [ticks[j].last_digit for j in range(dist_start, t_idx + 1)]
        features.extend([sum(1 for d in dist_digits if d == k) / len(dist_digits) for k in range(10)])
        names.extend([f"dist50_d{k}" for k in range(10)])
        features.extend(_one_hot_digit(digits[-1]))
        names.extend([f"curr_d{k}" for k in range(10)])

    elif spec.family == ContractFamily.RISE_FALL:
        # Causal trailing normalization strictly using ticks[<= t_idx]
        trail_start = max(1, t_idx - max(50, spec.lookback) + 1)
        trail_deltas = np.array([ticks[j].delta for j in range(trail_start, t_idx + 1)], dtype=np.float64)
        std = float(np.std(trail_deltas))
        scale = std if std > 1e-9 else (10.0 ** (-spec.pip_size))

        deltas = [tk.delta / scale for tk in window]
        dirs = [float(tk.direction) for tk in window]

        # 1. Standardized tick return / delta series
        for lag_i, dz in enumerate(reversed(deltas)):
            features.append(float(np.clip(dz, -5.0, 5.0)))
            names.append(f"lag{lag_i}_zdelta")

        # 2. Sign sequence (+1, 0, -1)
        for lag_i, sgn in enumerate(reversed(dirs)):
            features.append(sgn)
            names.append(f"lag{lag_i}_dir")

        # 3. Rolling up/down ratios & volatility/range
        for w in (5, 10, 25, 50):
            sub_start = max(1, t_idx - w + 1)
            sub_dirs = [ticks[j].direction for j in range(sub_start, t_idx + 1)]
            sub_quotes = [ticks[j].quote for j in range(sub_start, t_idx + 1)]
            up_ratio = sum(1 for s in sub_dirs if s > 0) / max(1, len(sub_dirs))
            dn_ratio = sum(1 for s in sub_dirs if s < 0) / max(1, len(sub_dirs))
            rng = (max(sub_quotes) - min(sub_quotes)) / scale
            features.extend([up_ratio, dn_ratio, float(np.clip(rng, 0.0, 20.0))])
            names.extend([f"up_ratio_{w}", f"dn_ratio_{w}", f"range_{w}"])

        # 4. Last-digit context
        features.append(digits[-1] / 9.0)
        features.append(1.0 if digits[-1] % 2 == 0 else 0.0)
        names.extend(["last_digit_norm", "last_digit_even"])

    return np.asarray(features, dtype=np.float64), names


def build_dataset(
    ticks: Sequence[TickRecord],
    spec: ContractSpec,
) -> tuple[np.ndarray, np.ndarray, list[str], list[int]]:
    """
    Build aligned (X, y, feature_names, tick_indices) dataset.
    Row i uses ticks[:t+1] to predict outcome of ticks[t+1].
    """
    spec.validate()
    if len(ticks) <= spec.lookback + 1:
        raise ValueError(
            f"Need > lookback + 1 ({spec.lookback + 1}) ticks, got {len(ticks)}"
        )

    X_rows: list[np.ndarray] = []
    y_rows: list[int] = []
    t_indices: list[int] = []
    feature_names: list[str] = []

    for t in range(spec.lookback, len(ticks) - 1):
        vec, names = build_feature_vector_at(ticks, t, spec)
        if not feature_names:
            feature_names = names
        y = resolve_contract_outcome(ticks[t], ticks[t + 1], spec)
        X_rows.append(vec)
        y_rows.append(y)
        t_indices.append(t)

    X = np.vstack(X_rows)
    y = np.asarray(y_rows, dtype=np.float64)
    return X, y, feature_names, t_indices
