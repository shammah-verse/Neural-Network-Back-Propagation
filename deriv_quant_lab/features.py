from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np

from deriv_quant_lab.contracts import (
    ContractFamily,
    ContractSide,
    ContractSpec,
    TickRecord,
    resolve_contract_outcome,
)


@dataclass(frozen=True)
class ContractFeatureProfile:
    family: ContractFamily
    side: ContractSide
    feature_count: int
    payoff_symmetry: str
    risk_note: str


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


def _causal_lag_autocorr(values: Sequence[float], lag: int) -> float:
    """Sample Pearson autocorrelation at `lag` computed strictly on trailing causal values."""
    n = len(values)
    if n <= lag + 2:
        return 0.0
    x = np.asarray(values[:-lag], dtype=np.float64)
    y = np.asarray(values[lag:], dtype=np.float64)
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx < 1e-12 or sy < 1e-12:
        return 0.0
    return float(np.clip(np.mean((x - np.mean(x)) * (y - np.mean(y))) / (sx * sy), -1.0, 1.0))


def describe_contract_profile(spec: ContractSpec, feature_count: int) -> ContractFeatureProfile:
    if spec.side == ContractSide.MATCH:
        return ContractFeatureProfile(
            family=spec.family,
            side=spec.side,
            feature_count=feature_count,
            payoff_symmetry="Asymmetric Positive Skew (~10% base hit, ~9.09x payout)",
            risk_note="Rare positive events with long losing streaks; high sensitivity to calibration tail accuracy.",
        )
    if spec.side == ContractSide.DIFF:
        return ContractFeatureProfile(
            family=spec.family,
            side=spec.side,
            feature_count=feature_count,
            payoff_symmetry="Asymmetric Negative Skew (~90% base hit, ~1.098x payout)",
            risk_note="Frequent small wins (+0.098) where a single miss (-1.000) erases ~10 wins.",
        )
    if spec.family == ContractFamily.RISE_FALL:
        return ContractFeatureProfile(
            family=spec.family,
            side=spec.side,
            feature_count=feature_count,
            payoff_symmetry="Symmetric Binary (~50% base hit, ~1.953x payout)",
            risk_note="Driven by price deltas, return volatility, and lag return autocorrelation (ties lose).",
        )
    return ContractFeatureProfile(
        family=spec.family,
        side=spec.side,
        feature_count=feature_count,
        payoff_symmetry="Barrier-Dependent Binary (compact feature dimensionality)",
        risk_note="Compact lag + rolling rate + regime-shift features prevent overfitting noisy digit streams.",
    )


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
        # Compact dimensionality relative to sample size:
        # 1. Binary target-side indicators + normalized digit value over compact lag window (<= 10)
        compact_k = min(10, len(digits))
        recent_digits = digits[-compact_k:]
        is_target = [
            1.0 if (d > spec.barrier if spec.side == ContractSide.OVER else d < spec.barrier) else 0.0
            for d in recent_digits
        ]
        for lag_i, (flag, d) in enumerate(zip(reversed(is_target), reversed(recent_digits))):
            features.extend([flag, d / 9.0])
            names.extend([f"lag{lag_i}_barrier_win", f"lag{lag_i}_digit_norm"])

        # 2. Immediate last digit one-hot (10 dims) for Markov lag-1 parity with compact size
        features.extend(_one_hot_digit(digits[-1]))
        names.extend([f"curr_d{k}" for k in range(10)])

        # 3. Short & medium rolling barrier win rates + regime-shift deltas
        rates: dict[int, float] = {}
        for w in (5, 10, 25, 50):
            sub_start = max(0, t_idx - w + 1)
            sub_digits = [ticks[j].last_digit for j in range(sub_start, t_idx + 1)]
            win_cnt = sum(
                1
                for d in sub_digits
                if (d > spec.barrier if spec.side == ContractSide.OVER else d < spec.barrier)
            )
            r = win_cnt / len(sub_digits)
            rates[w] = r
            features.append(r)
            names.append(f"barrier_rate_{w}")

        features.extend([rates[5] - rates[25], rates[10] - rates[50]])
        names.extend(["regime_shift_5_25", "regime_shift_10_50"])

        # 4. Signed barrier streak counter
        all_flags = [
            1 if (ticks[j].last_digit > spec.barrier if spec.side == ContractSide.OVER else ticks[j].last_digit < spec.barrier) else 0
            for j in range(max(0, t_idx - 30 + 1), t_idx + 1)
        ]
        features.append(_streak_length(all_flags) / 10.0)
        names.append("barrier_streak_norm")

    elif spec.family == ContractFamily.EVEN_ODD:
        # Compact dimensionality:
        # 1. Lag parity indicators over min(12, lookback)
        compact_k = min(12, len(digits))
        parities = [1.0 if d % 2 == 0 else 0.0 for d in digits[-compact_k:]]
        for lag_i, p in enumerate(reversed(parities)):
            features.append(p)
            names.append(f"lag{lag_i}_is_even")

        # 2. Short & medium rolling even ratios + regime-shift indicators
        ratios: dict[int, float] = {}
        for w in (5, 10, 25, 50):
            sub_start = max(0, t_idx - w + 1)
            sub_digits = [ticks[j].last_digit for j in range(sub_start, t_idx + 1)]
            r = sum(1 for d in sub_digits if d % 2 == 0) / len(sub_digits)
            ratios[w] = r
            features.append(r)
            names.append(f"even_ratio_{w}")

        features.extend([ratios[5] - ratios[25], ratios[10] - ratios[50]])
        names.extend(["parity_shift_5_25", "parity_shift_10_50"])

        # 3. Streak & alternation rate
        streak = _streak_length([int(p) for p in parities]) / 10.0
        alternations = sum(
            1 for i in range(1, len(parities)) if parities[i] != parities[i - 1]
        ) / max(1, len(parities) - 1)
        features.extend([streak, alternations])
        names.extend(["parity_streak_norm", "alternation_rate"])

        # 4. Immediate current digit one-hot (10 dims)
        features.extend(_one_hot_digit(digits[-1]))
        names.extend([f"curr_d{k}" for k in range(10)])

    elif spec.family == ContractFamily.MATCHES_DIFFERS:
        target = spec.target_digit
        compact_k = min(10, len(digits))
        match_flags = [1.0 if d == target else 0.0 for d in digits[-compact_k:]]
        # 1. Compact lag match indicators
        for lag_i, m in enumerate(reversed(match_flags)):
            features.append(m)
            names.append(f"lag{lag_i}_match_{target}")

        # 2. Rolling match rates & normalized match counts across multiple horizons
        rates: dict[int, float] = {}
        for w in (10, 25, 50, 100):
            sub_start = max(0, t_idx - w + 1)
            sub_digits = [ticks[j].last_digit for j in range(sub_start, t_idx + 1)]
            cnt = sum(1 for d in sub_digits if d == target)
            r = cnt / len(sub_digits)
            rates[w] = r
            features.extend([r, cnt / 10.0])
            names.extend([f"match_rate_{w}", f"match_count10_{w}"])

        # 3. Ticks elapsed since target digit last appeared
        ticks_since = 0
        found = False
        for j in range(t_idx, max(-1, t_idx - 100), -1):
            if ticks[j].last_digit == target:
                found = True
                break
            ticks_since += 1
        elapsed = ticks_since if found else 100
        features.extend([elapsed / 100.0, float(np.log1p(elapsed) / np.log1p(100))])
        names.extend(["ticks_since_match_norm", "ticks_since_match_log"])

        # 4. Asymmetric payoff indicator + regime shift + immediate digit one-hot
        features.append(rates[10] - rates[100])
        features.append(1.0 if spec.side == ContractSide.MATCH else 0.0)
        names.extend(["match_shift_10_100", "is_rare_match_side"])
        features.extend(_one_hot_digit(digits[-1]))
        names.extend([f"curr_d{k}" for k in range(10)])

    elif spec.family == ContractFamily.RISE_FALL:
        # Engineered strictly from price changes, normalized returns, volatility, direction, and lag autocorrelation
        trail_start = max(1, t_idx - max(50, spec.lookback) + 1)
        trail_deltas = [ticks[j].delta for j in range(trail_start, t_idx + 1)]
        std = float(np.std(np.asarray(trail_deltas, dtype=np.float64)))
        scale = std if std > 1e-9 else (10.0 ** (-spec.pip_size))

        compact_k = min(10, len(window))
        recent_win = window[-compact_k:]

        # 1. Normalized tick returns (price_t - price_{t-1}) / scale & raw log-return proxy
        for lag_i, tk in enumerate(reversed(recent_win)):
            dz = float(np.clip(tk.delta / scale, -5.0, 5.0))
            ret = float(np.clip(tk.delta / max(1e-6, tk.quote), -0.05, 0.05)) * 1000.0
            features.extend([dz, ret, float(tk.direction)])
            names.extend([f"lag{lag_i}_zdelta", f"lag{lag_i}_bps_ret", f"lag{lag_i}_dir"])

        # 2. Rolling volatility, price range, and up/down ratios
        up_ratios: dict[int, float] = {}
        for w in (5, 10, 25, 50):
            sub_start = max(1, t_idx - w + 1)
            sub_dirs = [ticks[j].direction for j in range(sub_start, t_idx + 1)]
            sub_deltas = [ticks[j].delta for j in range(sub_start, t_idx + 1)]
            sub_quotes = [ticks[j].quote for j in range(sub_start, t_idx + 1)]
            up_ratio = sum(1 for s in sub_dirs if s > 0) / max(1, len(sub_dirs))
            dn_ratio = sum(1 for s in sub_dirs if s < 0) / max(1, len(sub_dirs))
            vol = float(np.std(np.asarray(sub_deltas, dtype=np.float64))) / scale
            rng = (max(sub_quotes) - min(sub_quotes)) / scale
            up_ratios[w] = up_ratio
            features.extend([up_ratio, dn_ratio, float(np.clip(vol, 0.0, 5.0)), float(np.clip(rng, 0.0, 20.0))])
            names.extend([f"up_ratio_{w}", f"dn_ratio_{w}", f"vol_{w}", f"range_{w}"])

        # 3. Lag-1 and Lag-2 return autocorrelation + momentum regime shift
        ac_window = [ticks[j].delta for j in range(max(1, t_idx - 40 + 1), t_idx + 1)]
        features.extend(
            [
                _causal_lag_autocorr(ac_window, 1),
                _causal_lag_autocorr(ac_window, 2),
                up_ratios[5] - up_ratios[25],
                _streak_length([1 if tk.direction > 0 else 0 for tk in recent_win]) / 10.0,
            ]
        )
        names.extend(["ret_autocorr_lag1", "ret_autocorr_lag2", "up_shift_5_25", "move_streak_norm"])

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
