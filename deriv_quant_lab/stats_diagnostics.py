from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

from deriv_quant_lab.contracts import TickRecord


Z_95 = 1.959963984540054


def chi2_survival(x: float, df: int) -> float:
    """Upper-tail p-value P(Chi2_df >= x) = regularized upper incomplete gamma Q(df/2, x/2)."""
    if df <= 0:
        raise ValueError(f"Degrees of freedom must be positive, got {df}")
    if x <= 0.0:
        return 1.0

    a = 0.5 * df
    xv = 0.5 * x
    log_gamma_a = math.lgamma(a)

    if xv < a + 1.0:
        # Series expansion for lower incomplete gamma P(a, xv), then Q = 1 - P
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(400):
            ap += 1.0
            term *= xv / ap
            total += term
            if abs(term) <= abs(total) * 1e-14:
                break
        p_val = total * math.exp(-xv + a * math.log(xv) - log_gamma_a)
        return float(max(0.0, min(1.0, 1.0 - p_val)))

    # Modified Lentz continued fraction for upper incomplete gamma Q(a, xv)
    tiny = 1e-30
    b = xv + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / (b if abs(b) > tiny else tiny)
    h = d
    for i in range(1, 400):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 1e-14:
            break
    q_val = math.exp(-xv + a * math.log(xv) - log_gamma_a) * h
    return float(max(0.0, min(1.0, q_val)))


def wilson_ci(wins: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score confidence interval (95% default) for a binomial proportion."""
    if n <= 0:
        return 0.0, 0.0
    k = max(0, min(n, int(wins)))
    p = k / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def exact_binomial_p_value(wins: int, n: int, p0: float) -> float:
    """
    Exact two-sided binomial test p-value against null probability p0.
    Matches the standard two-sided definition: sum_{k: P(X=k) <= P(X=wins)} P(X=k).
    """
    if n <= 0:
        return 1.0
    k_obs = max(0, min(n, int(wins)))
    if p0 <= 0.0:
        return 0.0 if k_obs > 0 else 1.0
    if p0 >= 1.0:
        return 0.0 if k_obs < n else 1.0

    log_p = math.log(p0)
    log_q = math.log(1.0 - p0)
    log_n_fact = math.lgamma(n + 1)

    def log_pmf(k: int) -> float:
        return log_n_fact - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * log_p + (n - k) * log_q

    log_obs = log_pmf(k_obs)
    # Use log-sum-exp for numerical stability across large n
    matching_logs: list[float] = []
    tol = 1e-12
    for k in range(n + 1):
        lp = log_pmf(k)
        if lp <= log_obs + tol:
            matching_logs.append(lp)

    if not matching_logs:
        return 1.0
    max_lp = max(matching_logs)
    p_sum = math.exp(max_lp) * sum(math.exp(lp - max_lp) for lp in matching_logs)
    return float(max(0.0, min(1.0, p_sum)))


@dataclass(frozen=True)
class HitRateStats:
    n_wins: int
    n_trials: int
    hit_rate: float
    ci_low: float
    ci_high: float
    base_rate: float
    break_even_rate: float
    p_value_vs_base: float
    p_value_vs_breakeven: float

    def to_dict(self) -> dict:
        return asdict(self)


def compute_hit_rate_stats(
    n_wins: int,
    n_trials: int,
    base_rate: float,
    break_even_rate: float,
) -> HitRateStats:
    if n_trials <= 0:
        return HitRateStats(
            n_wins=0,
            n_trials=0,
            hit_rate=0.0,
            ci_low=0.0,
            ci_high=0.0,
            base_rate=float(base_rate),
            break_even_rate=float(break_even_rate),
            p_value_vs_base=1.0,
            p_value_vs_breakeven=1.0,
        )
    ci_lo, ci_hi = wilson_ci(n_wins, n_trials)
    return HitRateStats(
        n_wins=int(n_wins),
        n_trials=int(n_trials),
        hit_rate=float(n_wins / n_trials),
        ci_low=ci_lo,
        ci_high=ci_hi,
        base_rate=float(base_rate),
        break_even_rate=float(break_even_rate),
        p_value_vs_base=exact_binomial_p_value(n_wins, n_trials, base_rate),
        p_value_vs_breakeven=exact_binomial_p_value(n_wins, n_trials, break_even_rate),
    )


def compute_autocorr_and_ljung_box(
    series: Sequence[float],
    max_lag: int = 5,
) -> tuple[list[float], float, float]:
    """Compute sample autocorrelations for lags 1..max_lag and Ljung-Box Q statistic + p-value."""
    arr = np.asarray(series, dtype=np.float64)
    n = len(arr)
    if n <= max_lag + 1:
        return [0.0] * max_lag, 0.0, 1.0

    centered = arr - float(np.mean(arr))
    denom = float(np.dot(centered, centered))
    if denom <= 1e-15:
        return [0.0] * max_lag, 0.0, 1.0

    acfs: list[float] = []
    q_stat = 0.0
    for k in range(1, max_lag + 1):
        rk = float(np.dot(centered[k:], centered[:-k]) / denom)
        acfs.append(rk)
        q_stat += (rk * rk) / float(n - k)
    q_stat *= float(n * (n + 2))
    p_val = chi2_survival(q_stat, max_lag)
    return acfs, float(q_stat), float(p_val)


@dataclass(frozen=True)
class SymbolDataDiagnostics:
    symbol: str
    n_ticks: int
    first_epoch: int | None
    last_epoch: int | None
    digit_counts: list[int]
    digit_pcts: list[float]
    uniform_chi2: float
    uniform_df: int
    uniform_p_value: float
    return_autocorr_lags: list[float]
    return_ljung_box_q: float
    return_ljung_box_p_value: float
    digit_autocorr_lags: list[float]
    digit_ljung_box_q: float
    digit_ljung_box_p_value: float
    transition_counts: list[list[int]]
    transition_chi2: float
    transition_df: int
    transition_p_value: float

    def to_dict(self) -> dict:
        return asdict(self)


def compute_symbol_diagnostics(
    ticks: Sequence[TickRecord],
    symbol: str = "R_100",
    max_lag: int = 5,
) -> SymbolDataDiagnostics:
    """Compute per-symbol digit uniformity, lag 1-5 autocorrelation + Ljung-Box, and 10x10 transition chi-square."""
    n = len(ticks)
    if n == 0:
        return SymbolDataDiagnostics(
            symbol=symbol,
            n_ticks=0,
            first_epoch=None,
            last_epoch=None,
            digit_counts=[0] * 10,
            digit_pcts=[0.0] * 10,
            uniform_chi2=0.0,
            uniform_df=9,
            uniform_p_value=1.0,
            return_autocorr_lags=[0.0] * max_lag,
            return_ljung_box_q=0.0,
            return_ljung_box_p_value=1.0,
            digit_autocorr_lags=[0.0] * max_lag,
            digit_ljung_box_q=0.0,
            digit_ljung_box_p_value=1.0,
            transition_counts=[[0] * 10 for _ in range(10)],
            transition_chi2=0.0,
            transition_df=81,
            transition_p_value=1.0,
        )

    digits = [int(t.last_digit) for t in ticks]
    counts = [0] * 10
    for d in digits:
        if 0 <= d <= 9:
            counts[d] += 1
    pcts = [c / float(n) for c in counts]

    expected_u = n / 10.0
    uniform_chi2 = sum(((c - expected_u) ** 2) / expected_u for c in counts)
    uniform_p = chi2_survival(uniform_chi2, 9)

    returns = [float(ticks[i].quote - ticks[i - 1].quote) for i in range(1, n)]
    ret_acfs, ret_q, ret_p = compute_autocorr_and_ljung_box(returns, max_lag=max_lag)
    dig_acfs, dig_q, dig_p = compute_autocorr_and_ljung_box(digits, max_lag=max_lag)

    mat = np.zeros((10, 10), dtype=np.int64)
    for i in range(n - 1):
        a, b = digits[i], digits[i + 1]
        if 0 <= a <= 9 and 0 <= b <= 9:
            mat[a, b] += 1

    total_trans = int(np.sum(mat))
    if total_trans <= 0:
        trans_chi2, trans_df, trans_p = 0.0, 81, 1.0
    else:
        row_sums = mat.sum(axis=1)
        col_sums = mat.sum(axis=0)
        nz_rows = [i for i in range(10) if row_sums[i] > 0]
        nz_cols = [j for j in range(10) if col_sums[j] > 0]
        trans_df = max(1, (len(nz_rows) - 1) * (len(nz_cols) - 1))
        trans_chi2 = 0.0
        for i in nz_rows:
            for j in nz_cols:
                exp_ij = (float(row_sums[i]) * float(col_sums[j])) / float(total_trans)
                if exp_ij > 0.0:
                    diff = float(mat[i, j]) - exp_ij
                    trans_chi2 += (diff * diff) / exp_ij
        trans_p = chi2_survival(trans_chi2, trans_df)

    return SymbolDataDiagnostics(
        symbol=symbol,
        n_ticks=n,
        first_epoch=int(ticks[0].epoch),
        last_epoch=int(ticks[-1].epoch),
        digit_counts=counts,
        digit_pcts=pcts,
        uniform_chi2=float(uniform_chi2),
        uniform_df=9,
        uniform_p_value=float(uniform_p),
        return_autocorr_lags=ret_acfs,
        return_ljung_box_q=float(ret_q),
        return_ljung_box_p_value=float(ret_p),
        digit_autocorr_lags=dig_acfs,
        digit_ljung_box_q=float(dig_q),
        digit_ljung_box_p_value=float(dig_p),
        transition_counts=mat.tolist(),
        transition_chi2=float(trans_chi2),
        transition_df=int(trans_df),
        transition_p_value=float(trans_p),
    )
