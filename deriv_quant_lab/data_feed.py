from __future__ import annotations

import asyncio
import json
import math
import random
import time
from typing import AsyncIterator, Optional

from deriv_quant_lab.contracts import (
    ContractSide,
    ContractSpec,
    ProposalQuote,
    TickRecord,
    break_even_prob,
    extract_last_digit,
    normalize_ticks,
)

try:
    import websockets
except ImportError:  # pragma: no cover - surfaced clearly at runtime when live mode is used
    websockets = None  # type: ignore[assignment]


DEFAULT_PIP_SIZES = {
    "R_10": 3,
    "R_25": 3,
    "R_50": 4,
    "R_75": 4,
    "R_100": 2,
    "1HZ10V": 2,
    "1HZ25V": 2,
    "1HZ50V": 2,
    "1HZ75V": 2,
    "1HZ100V": 2,
}

# Approximate Deriv reference payouts per $1 stake (used ONLY in explicit --simulate mode).
SIMULATED_REFERENCE_PAYOUTS = {
    ContractSide.OVER: lambda b: 1.0 / max(0.05, (9 - b) / 10.0) * 0.955,
    ContractSide.UNDER: lambda b: 1.0 / max(0.05, b / 10.0) * 0.955,
    ContractSide.EVEN: lambda _: 1.953,
    ContractSide.ODD: lambda _: 1.953,
    ContractSide.MATCH: lambda _: 9.09,
    ContractSide.DIFF: lambda _: 1.098,
    ContractSide.RISE: lambda _: 1.953,
    ContractSide.FALL: lambda _: 1.953,
}


class DerivWebSocketError(RuntimeError):
    """Raised when Deriv WebSocket API returns an error or disconnects unexpectedly."""


class DerivWebSocketFeed:
    """Async Deriv WebSocket client for ticks_history, live ticks, and live proposal quotes."""

    def __init__(
        self,
        app_id: str = "1089",
        endpoint: str = "wss://ws.derivws.com/websockets/v3",
        max_retries: int = 5,
        base_backoff: float = 1.0,
    ) -> None:
        if websockets is None:
            raise ImportError(
                "The 'websockets' package is required for live Deriv WebSocket connections. "
                "Install dependencies with `pip install -r deriv_quant_lab/requirements.txt` "
                "or run explicitly with `--simulate`."
            )
        self.app_id = app_id
        self.url = f"{endpoint}?app_id={app_id}"
        self.max_retries = max_retries
        self.base_backoff = base_backoff
        self._req_id = 0

    def _next_req_id(self) -> int:
        self._req_id += 1
        return self._req_id

    async def _request(self, payload: dict) -> dict:
        req_id = self._next_req_id()
        body = {**payload, "req_id": req_id}

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                async with websockets.connect(self.url, ping_interval=20, ping_timeout=20) as ws:
                    await ws.send(json.dumps(body))
                    while True:
                        raw = await asyncio.wait_for(ws.recv(), timeout=20.0)
                        msg = json.loads(raw)
                        if msg.get("req_id") != req_id:
                            continue
                        if "error" in msg:
                            err = msg["error"]
                            code = err.get("code", "UnknownError")
                            message = err.get("message", "Unknown Deriv API error")
                            if code in {"RateLimit", "Busy"} and attempt < self.max_retries - 1:
                                delay = self.base_backoff * (2 ** attempt)
                                await asyncio.sleep(delay)
                                break
                            raise DerivWebSocketError(f"[{code}] {message}")
                        return msg
            except DerivWebSocketError:
                raise
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.base_backoff * (2 ** attempt))
                else:
                    raise DerivWebSocketError(f"Deriv WebSocket request failed: {exc}") from exc
        raise DerivWebSocketError(f"Deriv WebSocket request exhausted retries: {last_err}")

    async def fetch_pip_size(self, symbol: str) -> int:
        msg = await self._request({"active_symbols": "brief", "product_type": "basic"})
        for item in msg.get("active_symbols", []):
            if item.get("symbol") == symbol:
                pip = float(item.get("pip", 0.01))
                if pip > 0:
                    return int(round(-math.log10(pip)))
        if symbol in DEFAULT_PIP_SIZES:
            return DEFAULT_PIP_SIZES[symbol]
        raise DerivWebSocketError(f"Symbol {symbol} not found in Deriv active_symbols")

    async def fetch_ticks_history(
        self,
        symbol: str,
        count: int = 5000,
        end: str | int = "latest",
        batch_size: int = 5000,
        pip_size: Optional[int] = None,
    ) -> list[TickRecord]:
        if pip_size is None:
            pip_size = await self.fetch_pip_size(symbol)

        collected_epochs: list[int] = []
        collected_quotes: list[float] = []
        cursor: str | int = end
        remaining = count

        while remaining > 0:
            req_count = min(remaining, batch_size)
            msg = await self._request(
                {
                    "ticks_history": symbol,
                    "adjust_start_time": 1,
                    "count": req_count,
                    "end": str(cursor),
                    "style": "ticks",
                }
            )
            history = msg.get("history", {})
            prices = history.get("prices", [])
            times = history.get("times", [])
            resolved_pip = msg.get("pip_size")
            if isinstance(resolved_pip, int):
                pip_size = resolved_pip

            if not prices or not times:
                break

            # Prepend chronologically older batch
            batch_pairs = sorted(zip(times, prices), key=lambda x: x[0])
            if collected_epochs:
                earliest_seen = collected_epochs[0]
                batch_pairs = [(t, p) for t, p in batch_pairs if int(t) < earliest_seen]

            if not batch_pairs:
                break

            collected_epochs = [int(t) for t, _ in batch_pairs] + collected_epochs
            collected_quotes = [float(p) for _, p in batch_pairs] + collected_quotes
            remaining -= len(batch_pairs)
            cursor = collected_epochs[0] - 1

            # Respect Deriv API rate limits during backward pagination
            if remaining > 0:
                await asyncio.sleep(0.25)

        return normalize_ticks(collected_epochs[-count:], collected_quotes[-count:], pip_size)

    async def fetch_proposal(self, spec: ContractSpec, stake: float = 1.0) -> ProposalQuote:
        spec.validate()
        payload: dict = {
            "proposal": 1,
            "amount": stake,
            "basis": "stake",
            "contract_type": spec.side.value,
            "currency": "USD",
            "duration": 1,
            "duration_unit": "t",
            "symbol": spec.symbol,
        }
        if spec.deriv_barrier is not None:
            payload["barrier"] = spec.deriv_barrier

        msg = await self._request(payload)
        prop = msg.get("proposal")
        if not prop:
            raise DerivWebSocketError("Missing 'proposal' field in Deriv response")

        payout = float(prop["payout"])
        ask_price = float(prop["ask_price"])
        unit_payout = payout / ask_price if ask_price > 0 else payout / stake
        return ProposalQuote(
            contract_type=spec.side.value,
            symbol=spec.symbol,
            stake=ask_price,
            payout=unit_payout,
            ask_price=ask_price,
            break_even_p=break_even_prob(unit_payout),
            timestamp=int(prop.get("date_start", time.time())),
            is_simulated=False,
        )

    async def stream_ticks(self, symbol: str, pip_size: Optional[int] = None) -> AsyncIterator[TickRecord]:
        if pip_size is None:
            pip_size = await self.fetch_pip_size(symbol)

        prev_quote: Optional[float] = None
        backoff = self.base_backoff
        while True:
            try:
                async with websockets.connect(self.url, ping_interval=20, ping_timeout=20) as ws:
                    await ws.send(json.dumps({"ticks": symbol, "subscribe": 1}))
                    backoff = self.base_backoff
                    while True:
                        raw = await asyncio.wait_for(ws.recv(), timeout=30.0)
                        msg = json.loads(raw)
                        if "error" in msg:
                            err = msg["error"]
                            raise DerivWebSocketError(f"[{err.get('code')}] {err.get('message')}")
                        tick = msg.get("tick")
                        if not tick:
                            continue
                        if isinstance(tick.get("pip_size"), int):
                            pip_size = int(tick["pip_size"])
                        quote = float(tick["quote"])
                        epoch = int(tick["epoch"])
                        last_digit = extract_last_digit(quote, pip_size)
                        if prev_quote is None:
                            delta = 0.0
                            direction = 0
                        else:
                            delta = round(quote - prev_quote, pip_size + 2)
                            direction = 1 if delta > 0 else (-1 if delta < 0 else 0)
                        prev_quote = quote
                        yield TickRecord(
                            epoch=epoch,
                            quote=quote,
                            pip_size=pip_size,
                            last_digit=last_digit,
                            delta=delta,
                            direction=direction,
                        )
            except asyncio.CancelledError:
                raise
            except Exception:
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, 30.0)


class SimulatedTickFeed:
    """
    EXPLICIT SIMULATION FEED (never used silently as a fallback).
    Generates synthetic random-walk ticks with calibrated house-edge payouts.
    By default uses an i.i.d. martingale random walk (true null hypothesis: zero edge).
    """

    def __init__(
        self,
        symbol: str = "R_100",
        pip_size: int = 2,
        seed: int = 42,
        start_price: float = 1000.0,
        vol_ticks: float = 0.12,
        injected_autocorr: float = 0.0,
    ) -> None:
        self.symbol = symbol
        self.pip_size = pip_size
        self.rng = random.Random(seed)
        self.price = start_price
        self.vol_ticks = vol_ticks
        self.injected_autocorr = injected_autocorr
        self.last_step = 0.0
        self.epoch = int(time.time()) - 5000

    def generate_history(self, count: int = 3000) -> list[TickRecord]:
        epochs: list[int] = []
        quotes: list[float] = []
        for _ in range(count):
            self.epoch += 1
            step = self.rng.gauss(0.0, self.vol_ticks) + self.injected_autocorr * self.last_step
            if abs(step) < (10 ** (-self.pip_size)):
                step = (10 ** (-self.pip_size)) * (1 if self.rng.random() >= 0.5 else -1)
            self.price = round(max(10.0, self.price + step), self.pip_size)
            self.last_step = step
            epochs.append(self.epoch)
            quotes.append(self.price)
        return normalize_ticks(epochs, quotes, self.pip_size)

    def get_simulated_proposal(self, spec: ContractSpec, stake: float = 1.0) -> ProposalQuote:
        payout_fn = SIMULATED_REFERENCE_PAYOUTS[spec.side]
        unit_payout = round(payout_fn(spec.barrier), 4)
        return ProposalQuote(
            contract_type=spec.side.value,
            symbol=self.symbol,
            stake=stake,
            payout=unit_payout,
            ask_price=stake,
            break_even_p=break_even_prob(unit_payout),
            timestamp=int(time.time()),
            is_simulated=True,
        )

    async def stream_ticks(self, interval_sec: float = 0.25) -> AsyncIterator[TickRecord]:
        prev_quote = self.price
        while True:
            await asyncio.sleep(interval_sec)
            self.epoch += 1
            step = self.rng.gauss(0.0, self.vol_ticks) + self.injected_autocorr * self.last_step
            self.price = round(max(10.0, self.price + step), self.pip_size)
            self.last_step = step
            delta = round(self.price - prev_quote, self.pip_size + 2)
            direction = 1 if delta > 0 else (-1 if delta < 0 else 0)
            prev_quote = self.price
            yield TickRecord(
                epoch=self.epoch,
                quote=self.price,
                pip_size=self.pip_size,
                last_digit=extract_last_digit(self.price, self.pip_size),
                delta=delta,
                direction=direction,
            )
