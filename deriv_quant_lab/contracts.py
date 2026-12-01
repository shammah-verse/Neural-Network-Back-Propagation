from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True)
class ContractSpec:
    family: ContractFamily
    side: ContractSide
    symbol: str = "R_100"
    barrier: int = 4
    target_digit: int = 5
    lookback: int = 20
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
    action: str  # "TRADE" or "HOLD"
    predicted_prob: float
    break_even_p: float
    edge: float
    expected_value: float
    required_prob: float
    reason: str


def extract_last_digit(price: float, pip_size: int) -> int:
    """Extract the exact last decimal digit using the instrument's pip_size."""
    scaled = int(round(price * (10 ** pip_size)))
    return abs(scaled) % 10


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
    """Compute implied break-even win probability for unit stake (stake=1 -> payout > 1)."""
    if payout <= 1.0:
        raise ValueError(f"payout per unit stake must be > 1.0, got {payout}")
    return 1.0 / payout


def expected_value(prob: float, payout: float, stake: float = 1.0) -> float:
    """Compute expected value for a binary digital contract paying `payout` total return on win."""
    if not (0.0 <= prob <= 1.0):
        raise ValueError(f"prob must be in [0, 1], got {prob}")
    if payout <= 1.0:
        raise ValueError(f"payout must be > 1.0, got {payout}")
    if stake <= 0.0:
        raise ValueError(f"stake must be > 0, got {stake}")
    net_profit = payout - 1.0
    return stake * (prob * net_profit - (1.0 - prob))


def decide_signal(
    prob: float,
    payout: float,
    min_edge: float = 0.01,
    safety_buffer: float = 0.005,
    min_ev: float = 0.0,
) -> SignalDecision:
    """Gate signal strictly on positive edge above break-even + safety buffer and minimum EV."""
    be = break_even_prob(payout)
    req_p = be + min_edge + safety_buffer
    edge = prob - be
    ev = expected_value(prob, payout, stake=1.0)

    if prob >= req_p and ev > min_ev:
        return SignalDecision(
            action="TRADE",
            predicted_prob=prob,
            break_even_p=be,
            edge=edge,
            expected_value=ev,
            required_prob=req_p,
            reason=f"p={prob:.4f} >= threshold {req_p:.4f} and EV={ev:+.4f} > {min_ev:.4f}",
        )

    reasons: list[str] = []
    if prob < req_p:
        reasons.append(f"p={prob:.4f} < req {req_p:.4f}")
    if ev <= min_ev:
        reasons.append(f"EV={ev:+.4f} <= {min_ev:.4f}")
    return SignalDecision(
        action="HOLD",
        predicted_prob=prob,
        break_even_p=be,
        edge=edge,
        expected_value=ev,
        required_prob=req_p,
        reason="; ".join(reasons),
    )
