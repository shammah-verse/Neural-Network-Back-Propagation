from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from enum import Enum
from typing import Optional


class ContractFamily(str, Enum):
    OVER_UNDER = "over_under"
    EVEN_ODD = "even_odd"
    MATCHES_DIFFERS = "matches_differs"
    RISE_FALL = "rise_fall"


class ContractSide(str, Enum):
    OVER = "DIGITOVER"
    UNDER = "DIGITUNDER"
    EVEN = "DIGITEVEN"
    ODD = "DIGITODD"
    MATCH = "DIGITMATCH"
    DIFF = "DIGITDIFF"
    RISE = "CALL"
    FALL = "PUT"


class HoldReason(str, Enum):
    NONE = "none"
    GATE_FAILED = "gate_failed"
    BELOW_MIN_EDGE = "below_min_edge"
    BELOW_MIN_EV = "below_min_ev"
    STALE_QUOTE = "stale_quote"
    KILLED = "killed"


class RolloutStage(str, Enum):
    STAGE_1_WALKFORWARD = "STAGE_1_WALKFORWARD"
    STAGE_2_LIVE_OBSERVE = "STAGE_2_LIVE_OBSERVE"
    STAGE_3_MICRO_PILOT = "STAGE_3_MICRO_PILOT"


class LiveSizingMode(str, Enum):
    FLAT_UNIT = "flat_unit"
    FRACTIONAL_KELLY = "fractional_kelly"


@dataclass(frozen=True)
class ContractSpec:
    family: ContractFamily
    side: ContractSide
    symbol: str = "R_100"
    barrier: int = 4
    target_digit: int = 5
    lookback: int = 12
    pip_size: int = 2

    def validate(self) -> None:
        if self.lookback < 2:
            raise ValueError(f"lookback must be >= 2, got {self.lookback}")
        if self.pip_size < 0 or self.pip_size > 8:
            raise ValueError(f"pip_size must be in [0, 8], got {self.pip_size}")

        valid_sides = {
            ContractFamily.OVER_UNDER: {ContractSide.OVER, ContractSide.UNDER},
            ContractFamily.EVEN_ODD: {ContractSide.EVEN, ContractSide.ODD},
            ContractFamily.MATCHES_DIFFERS: {ContractSide.MATCH, ContractSide.DIFF},
            ContractFamily.RISE_FALL: {ContractSide.RISE, ContractSide.FALL},
        }
        if self.side not in valid_sides[self.family]:
            raise ValueError(f"Side {self.side} is invalid for family {self.family}")

        if self.family == ContractFamily.OVER_UNDER and not (0 <= self.barrier <= 9):
            raise ValueError(f"barrier must be in [0, 9], got {self.barrier}")
        if self.family == ContractFamily.MATCHES_DIFFERS and not (0 <= self.target_digit <= 9):
            raise ValueError(f"target_digit must be in [0, 9], got {self.target_digit}")

    @property
    def deriv_barrier(self) -> Optional[str]:
        if self.family == ContractFamily.OVER_UNDER:
            return str(self.barrier)
        if self.family == ContractFamily.MATCHES_DIFFERS:
            return str(self.target_digit)
        return None


@dataclass(frozen=True)
class TickRecord:
    epoch: int
    quote: float
    pip_size: int
    last_digit: int
    delta: float
    direction: int  # +1 rise, 0 flat, -1 fall


@dataclass(frozen=True)
class ProposalQuote:
    contract_type: str
    symbol: str
    stake: float
    payout: float
    ask_price: float
    break_even_p: float
    timestamp: int
    is_simulated: bool = False


@dataclass(frozen=True)
class SignalDecision:
    action: str  # "TRADE", "OBSERVE", or "HOLD"
    hold_reason: HoldReason
    predicted_prob: float
    break_even_p: float
    net_multiple_b: float
    edge: float
    expected_value: float
    required_prob: float
    recommended_stake: float
    reason: str


def format_quote_fixed(price: float | int | str | Decimal, pip_size: int) -> str:
    """Format a quote as a fixed-decimal string at the verified pip_size using Decimal ROUND_HALF_UP."""
    if not isinstance(pip_size, int) or isinstance(pip_size, bool) or pip_size < 0 or pip_size > 8:
        raise ValueError(f"pip_size must be an integer in [0, 8], got {pip_size}")
    d = price if isinstance(price, Decimal) else Decimal(str(price))
    if not d.is_finite():
        raise ValueError(f"price must be finite, got {price}")
    quant = Decimal("1") if pip_size == 0 else Decimal(f"1e-{pip_size}")
    return f"{d.quantize(quant, rounding=ROUND_HALF_UP):f}"


def extract_last_digit(price: float | int | str | Decimal, pip_size: int) -> int:
    """Extract the exact last decimal digit from the fixed-decimal string at verified pip_size."""
    fixed = format_quote_fixed(price, pip_size)
    return int(fixed[-1])


def normalize_ticks(
    epochs: list[int],
    quotes: list[float],
    pip_size: int,
) -> list[TickRecord]:
    if len(epochs) != len(quotes):
        raise ValueError("epochs and quotes lengths must match")
    records: list[TickRecord] = []
    prev_quote: Optional[float] = None
    for epoch, quote in zip(epochs, quotes):
        last_digit = extract_last_digit(quote, pip_size)
        if prev_quote is None:
            delta = 0.0
            direction = 0
        else:
            delta = round(quote - prev_quote, pip_size + 2)
            direction = 1 if delta > 0 else (-1 if delta < 0 else 0)
        records.append(
            TickRecord(
                epoch=int(epoch),
                quote=float(quote),
                pip_size=pip_size,
                last_digit=last_digit,
                delta=delta,
                direction=direction,
            )
        )
        prev_quote = float(quote)
    return records


def resolve_contract_outcome(
    prev_tick: TickRecord,
    next_tick: TickRecord,
    spec: ContractSpec,
) -> int:
    """Return 1 if the 1-tick contract entered after prev_tick wins on next_tick, else 0."""
    d = next_tick.last_digit
    if spec.side == ContractSide.OVER:
        return 1 if d > spec.barrier else 0
    if spec.side == ContractSide.UNDER:
        return 1 if d < spec.barrier else 0
    if spec.side == ContractSide.EVEN:
        return 1 if (d % 2 == 0) else 0
    if spec.side == ContractSide.ODD:
        return 1 if (d % 2 == 1) else 0
    if spec.side == ContractSide.MATCH:
        return 1 if d == spec.target_digit else 0
    if spec.side == ContractSide.DIFF:
        return 1 if d != spec.target_digit else 0
    if spec.side == ContractSide.RISE:
        return 1 if next_tick.quote > prev_tick.quote else 0
    if spec.side == ContractSide.FALL:
        return 1 if next_tick.quote < prev_tick.quote else 0
    raise ValueError(f"Unsupported contract side: {spec.side}")


def break_even_prob(payout: float) -> float:
    """Compute implied break-even win probability for unit stake (be = 1 / payout)."""
    if payout <= 1.0:
        raise ValueError(f"payout per unit stake must be > 1.0, got {payout}")
    return 1.0 / payout


def expected_value(prob: float, payout: float, stake: float = 1.0) -> float:
    """Compute expected value: EV = stake * (p * (payout - 1) - (1 - p))."""
    if not (0.0 <= prob <= 1.0):
        raise ValueError(f"prob must be in [0, 1], got {prob}")
    if payout <= 1.0:
        raise ValueError(f"payout must be > 1.0, got {payout}")
    if stake <= 0.0:
        raise ValueError(f"stake must be > 0, got {stake}")
    b = payout - 1.0
    return stake * (prob * b - (1.0 - prob))


def compute_position_stake(
    prob: float,
    payout: float,
    bankroll: float,
    base_stake: float,
    sizing_mode: LiveSizingMode = LiveSizingMode.FLAT_UNIT,
    kelly_fraction: float = 0.25,
    max_stake_fraction: float = 0.02,
) -> float:
    """
    Conservative live/paper sizing: flat_unit or clamped fractional_kelly.
    Martingale/loss-recovery progressions are strictly excluded here.
    """
    if sizing_mode == LiveSizingMode.FLAT_UNIT:
        return min(bankroll, base_stake)

    b = payout - 1.0
    if b <= 0.0 or bankroll <= 0.0:
        return 0.0
    full_kelly = (prob * b - (1.0 - prob)) / b
    if full_kelly <= 0.0:
        return 0.0
    frac = min(max_stake_fraction, max(0.0, kelly_fraction * full_kelly))
    return round(min(bankroll, bankroll * frac), 4)


def decide_signal(
    prob: float,
    payout: float,
    min_edge: float = 0.01,
    min_ev: float = 0.0,
    gate_passed: bool = True,
    quote_age_sec: float = 0.0,
    max_quote_age_sec: float = 5.0,
    safety_buffer: float = 0.0,
    killed: bool = False,
    recommended_stake: float = 1.0,
    rollout_stage: RolloutStage = RolloutStage.STAGE_3_MICRO_PILOT,
) -> SignalDecision:
    """
    Gate signal strictly on:
      1. Kill-switch not triggered
      2. Walk-forward baseline gate PASSED
      3. Quote freshness / latency within max_quote_age_sec
      4. p > be + min_edge + safety_buffer
      5. EV > min_ev
      6. Rollout stage: only STAGE_3_MICRO_PILOT emits TRADE; earlier stages emit OBSERVE
    """
    be = break_even_prob(payout)
    b = payout - 1.0
    req_p = be + min_edge + safety_buffer
    edge = prob - be
    ev = expected_value(prob, payout, stake=1.0)

    if killed:
        return SignalDecision(
            action="HOLD",
            hold_reason=HoldReason.KILLED,
            predicted_prob=prob,
            break_even_p=be,
            net_multiple_b=b,
            edge=edge,
            expected_value=ev,
            required_prob=req_p,
            recommended_stake=0.0,
            reason="Kill-switch active; trading halted",
        )

    if not gate_passed:
        return SignalDecision(
            action="HOLD",
            hold_reason=HoldReason.GATE_FAILED,
            predicted_prob=prob,
            break_even_p=be,
            net_multiple_b=b,
            edge=edge,
            expected_value=ev,
            required_prob=req_p,
            recommended_stake=0.0,
            reason="Walk-forward baseline gate FAILED (OBSERVE_ONLY)",
        )

    if quote_age_sec > max_quote_age_sec:
        return SignalDecision(
            action="HOLD",
            hold_reason=HoldReason.STALE_QUOTE,
            predicted_prob=prob,
            break_even_p=be,
            net_multiple_b=b,
            edge=edge,
            expected_value=ev,
            required_prob=req_p,
            recommended_stake=0.0,
            reason=f"Quote age {quote_age_sec:.2f}s > max {max_quote_age_sec:.2f}s",
        )

    if prob <= req_p:
        return SignalDecision(
            action="HOLD",
            hold_reason=HoldReason.BELOW_MIN_EDGE,
            predicted_prob=prob,
            break_even_p=be,
            net_multiple_b=b,
            edge=edge,
            expected_value=ev,
            required_prob=req_p,
            recommended_stake=0.0,
            reason=f"p={prob:.4f} <= req {req_p:.4f}",
        )

    if ev <= min_ev:
        return SignalDecision(
            action="HOLD",
            hold_reason=HoldReason.BELOW_MIN_EV,
            predicted_prob=prob,
            break_even_p=be,
            net_multiple_b=b,
            edge=edge,
            expected_value=ev,
            required_prob=req_p,
            recommended_stake=0.0,
            reason=f"EV={ev:+.4f} <= min_ev {min_ev:.4f}",
        )

    if rollout_stage != RolloutStage.STAGE_3_MICRO_PILOT:
        return SignalDecision(
            action="OBSERVE",
            hold_reason=HoldReason.NONE,
            predicted_prob=prob,
            break_even_p=be,
            net_multiple_b=b,
            edge=edge,
            expected_value=ev,
            required_prob=req_p,
            recommended_stake=0.0,
            reason=f"{rollout_stage.value} OBSERVE (would-have-traded): p={prob:.4f} > {req_p:.4f}, EV={ev:+.4f}",
        )

    return SignalDecision(
        action="TRADE",
        hold_reason=HoldReason.NONE,
        predicted_prob=prob,
        break_even_p=be,
        net_multiple_b=b,
        edge=edge,
        expected_value=ev,
        required_prob=req_p,
        recommended_stake=recommended_stake,
        reason=f"Gate PASSED, p={prob:.4f} > {req_p:.4f}, EV={ev:+.4f} > {min_ev:.4f}",
    )
