from __future__ import annotations

import asyncio
import json
import math
import random
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Optional
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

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


DEFAULT_DERIV_WS_ENDPOINT = "wss://ws.derivws.com/websockets/v3"
FALLBACK_DERIV_WS_ENDPOINT = "wss://ws.binaryws.com/websockets/v3"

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


@dataclass(frozen=True)
class WsConnectionState:
    phase: str  # IDLE | CONNECTING | RECONNECTING | CONNECTED | ERROR
    label: str
    attempt: int
    max_attempts: int
    endpoint: str
    app_id: str
    url: str
    status_code: Optional[int] = None
    close_code: Optional[int] = None
    detail: str = ""
    next_retry_sec: Optional[float] = None


@dataclass(frozen=True)
class WsPingResult:
    ok: bool
    url: str
    endpoint: str
    app_id: str
    latency_ms: Optional[float]
    attempts: int
    status_code: Optional[int] = None
    close_code: Optional[int] = None
    detail: str = ""
    hint: str = ""


class DerivWebSocketError(RuntimeError):
    """Raised when Deriv WebSocket API returns an error or disconnects unexpectedly."""

    def __init__(
        self,
        message: str,
        *,
        endpoint: str = DEFAULT_DERIV_WS_ENDPOINT,
        app_id: str = "1089",
        status_code: Optional[int] = None,
        close_code: Optional[int] = None,
        hint: str = "",
        attempts: int = 1,
        max_attempts: int = 1,
        is_retryable: bool = True,
    ) -> None:
        super().__init__(message)
        self.endpoint = endpoint
        self.app_id = app_id
        self.status_code = status_code
        self.close_code = close_code
        self.hint = hint
        self.attempts = attempts
        self.max_attempts = max_attempts
        self.is_retryable = is_retryable


def build_deriv_ws_url(
    endpoint: str = DEFAULT_DERIV_WS_ENDPOINT,
    app_id: str = "1089",
) -> tuple[str, str, str]:
    """Normalize WebSocket URL and inject/replace app_id cleanly."""
    clean_app_id = (app_id or "").strip() or "1089"
    raw_endpoint = (endpoint or "").strip() or DEFAULT_DERIV_WS_ENDPOINT
    parsed = urlparse(raw_endpoint)
    if parsed.scheme not in {"wss", "ws"} or not parsed.netloc:
        raise ValueError(
            f"Invalid WebSocket URL '{raw_endpoint}'. Expected wss://host/path (e.g. {DEFAULT_DERIV_WS_ENDPOINT})."
        )

    query_pairs = [(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True) if k != "app_id"]
    query_pairs.append(("app_id", clean_app_id))
    full_url = urlunparse(
        (
            parsed.scheme,
            parsed.netloc,
            parsed.path or "/websockets/v3",
            parsed.params,
            urlencode(query_pairs),
            "",
        )
    )
    normalized_endpoint = urlunparse(
        (parsed.scheme, parsed.netloc, (parsed.path or "/websockets/v3").rstrip("/") or "/", "", "", "")
    )
    return full_url, normalized_endpoint, clean_app_id


def compute_backoff_delay(
    attempt: int,
    base_backoff: float = 1.0,
    max_backoff: float = 30.0,
    jitter_ratio: float = 0.25,
    rng: Optional[random.Random] = None,
) -> float:
    """Compute bounded exponential backoff with symmetric jitter."""
    safe_attempt = max(0, int(attempt))
    exp = min(max_backoff, base_backoff * (2 ** safe_attempt))
    rand_u = rng.random() if rng is not None else random.random()
    jitter = (rand_u * 2.0 - 1.0) * jitter_ratio * exp
    return round(max(0.1, min(max_backoff, exp + jitter)), 3)


def classify_ws_exception(
    exc: Exception,
    endpoint: str,
    app_id: str,
) -> tuple[Optional[int], Optional[int], str, str, bool]:
    """Extract HTTP handshake status code or WebSocket close code and actionable diagnostics."""
    status_code: Optional[int] = getattr(exc, "status_code", None)
    if status_code is None:
        resp = getattr(exc, "response", None)
        if resp is not None:
            status_code = getattr(resp, "status_code", None)

    close_code: Optional[int] = getattr(exc, "code", None)
    close_reason: str = str(getattr(exc, "reason", "") or "")
    if close_code is None:
        rcvd = getattr(exc, "rcvd", None)
        if rcvd is not None:
            close_code = getattr(rcvd, "code", None)
            close_reason = str(getattr(rcvd, "reason", "") or "")

    if status_code is not None:
        if 500 <= status_code < 600:
            return (
                int(status_code),
                None,
                f"Handshake rejected with HTTP {status_code} at {endpoint} [app_id={app_id}] ({exc}).",
                (
                    f"Upstream HTTP {status_code} (e.g. Cloudflare/origin 520 handshake failure). "
                    f"Retrying with backoff; try --ws-url {FALLBACK_DERIV_WS_ENDPOINT} or verify --app-id."
                ),
                True,
            )
        if status_code in {401, 403, 404}:
            return (
                int(status_code),
                None,
                f"Handshake rejected with HTTP {status_code} at {endpoint} [app_id={app_id}] ({exc}).",
                "Verify WebSocket endpoint path (/websockets/v3) and Deriv --app-id.",
                False,
            )
        return (
            int(status_code),
            None,
            f"Handshake failed with HTTP {status_code} at {endpoint} [app_id={app_id}] ({exc}).",
            "Inspect upstream status code and endpoint configuration.",
            True,
        )

    if close_code is not None:
        reason_txt = f" ({close_reason})" if close_reason else ""
        retryable = int(close_code) != 1008
        return (
            None,
            int(close_code),
            f"WebSocket closed with code {close_code}{reason_txt} at {endpoint} [app_id={app_id}].",
            (
                "Policy/protocol close; verify --ws-url and --app-id."
                if not retryable
                else "Unexpected socket closure; reconnecting with bounded exponential backoff."
            ),
            retryable,
        )

    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return (
            None,
            None,
            f"WebSocket handshake/frame timed out at {endpoint} [app_id={app_id}].",
            "Network/upstream timeout; retrying with backoff or switch endpoint.",
            True,
        )

    return (
        None,
        None,
        f"WebSocket transport error at {endpoint} [app_id={app_id}]: {exc}",
        f"Check network access, DNS, or try --ws-url {FALLBACK_DERIV_WS_ENDPOINT}.",
        True,
    )


class DerivWebSocketFeed:
    """Async Deriv WebSocket client for ticks_history, live ticks, and live proposal quotes."""

    def __init__(
        self,
        app_id: str = "1089",
        endpoint: str = DEFAULT_DERIV_WS_ENDPOINT,
        max_retries: int = 5,
        base_backoff: float = 1.0,
        max_backoff: float = 30.0,
        jitter_ratio: float = 0.25,
        max_reconnect_attempts: int = 6,
        connect_fn: Optional[Callable[..., Any]] = None,
        on_state_change: Optional[Callable[[WsConnectionState], None]] = None,
        rng: Optional[random.Random] = None,
    ) -> None:
        if connect_fn is None and websockets is None:
            raise ImportError(
                "The 'websockets' package is required for live Deriv WebSocket connections. "
                "Install dependencies with `pip install -r deriv_quant_lab/requirements.txt` "
                "or run explicitly with `--simulate`."
            )
        full_url, normalized_endpoint, clean_app_id = build_deriv_ws_url(endpoint, app_id)
        self.app_id = clean_app_id
        self.endpoint = normalized_endpoint
        self.url = full_url
        self.max_retries = max(1, int(max_retries))
        self.base_backoff = float(base_backoff)
        self.max_backoff = float(max_backoff)
        self.jitter_ratio = float(jitter_ratio)
        self.max_reconnect_attempts = max(1, int(max_reconnect_attempts))
        self._connect_fn = connect_fn if connect_fn is not None else websockets.connect
        self._on_state_change = on_state_change
        self._rng = rng
        self._req_id = 0

    def _emit_state(
        self,
        phase: str,
        label: str,
        attempt: int,
        max_attempts: int,
        *,
        status_code: Optional[int] = None,
        close_code: Optional[int] = None,
        detail: str = "",
        next_retry_sec: Optional[float] = None,
    ) -> None:
        if self._on_state_change is None:
            return
        self._on_state_change(
            WsConnectionState(
                phase=phase,
                label=label,
                attempt=attempt,
                max_attempts=max_attempts,
                endpoint=self.endpoint,
                app_id=self.app_id,
                url=self.url,
                status_code=status_code,
                close_code=close_code,
                detail=detail,
                next_retry_sec=next_retry_sec,
            )
        )

    def _next_req_id(self) -> int:
        self._req_id += 1
        return self._req_id

    async def _request(self, payload: dict, timeout: float = 20.0) -> dict:
        req_id = self._next_req_id()
        body = {**payload, "req_id": req_id}

        last_err: Optional[DerivWebSocketError] = None
        for attempt in range(self.max_retries):
            if attempt == 0:
                self._emit_state("CONNECTING", "CONNECTING", 1, self.max_retries)
            try:
                async with self._connect_fn(self.url, ping_interval=20, ping_timeout=20) as ws:
                    await ws.send(json.dumps(body))
                    while True:
                        raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
                        msg = json.loads(raw)
                        if msg.get("req_id") != req_id:
                            continue
                        if "error" in msg:
                            err = msg["error"]
                            code = str(err.get("code", "UnknownError"))
                            message = str(err.get("message", "Unknown Deriv API error"))
                            retryable = code in {"RateLimit", "Busy"}
                            api_err = DerivWebSocketError(
                                f"[{code}] {message}",
                                endpoint=self.endpoint,
                                app_id=self.app_id,
                                hint=(
                                    "Verify Deriv --app-id is valid."
                                    if code == "InvalidAppID"
                                    else ""
                                ),
                                attempts=attempt + 1,
                                max_attempts=self.max_retries,
                                is_retryable=retryable,
                            )
                            if retryable and attempt < self.max_retries - 1:
                                last_err = api_err
                                delay = compute_backoff_delay(
                                    attempt,
                                    self.base_backoff,
                                    self.max_backoff,
                                    self.jitter_ratio,
                                    self._rng,
                                )
                                self._emit_state(
                                    "RECONNECTING",
                                    f"RECONNECTING (attempt {attempt + 1}/{self.max_retries - 1})",
                                    attempt + 1,
                                    self.max_retries - 1,
                                    detail=str(api_err),
                                    next_retry_sec=delay,
                                )
                                await asyncio.sleep(delay)
                                break
                            self._emit_state(
                                "ERROR",
                                "ERROR",
                                attempt + 1,
                                self.max_retries,
                                detail=str(api_err),
                            )
                            raise api_err
                        self._emit_state("CONNECTED", "CONNECTED", attempt + 1, self.max_retries)
                        return msg
            except DerivWebSocketError:
                raise
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                status_code, close_code, summary, hint, retryable = classify_ws_exception(
                    exc, self.endpoint, self.app_id
                )
                last_err = DerivWebSocketError(
                    summary,
                    endpoint=self.endpoint,
                    app_id=self.app_id,
                    status_code=status_code,
                    close_code=close_code,
                    hint=hint,
                    attempts=attempt + 1,
                    max_attempts=self.max_retries,
                    is_retryable=retryable,
                )
                if retryable and attempt < self.max_retries - 1:
                    delay = compute_backoff_delay(
                        attempt,
                        self.base_backoff,
                        self.max_backoff,
                        self.jitter_ratio,
                        self._rng,
                    )
                    self._emit_state(
                        "RECONNECTING",
                        f"RECONNECTING (attempt {attempt + 1}/{self.max_retries - 1})",
                        attempt + 1,
                        self.max_retries - 1,
                        status_code=status_code,
                        close_code=close_code,
                        detail=summary,
                        next_retry_sec=delay,
                    )
                    await asyncio.sleep(delay)
                else:
                    self._emit_state(
                        "ERROR",
                        "ERROR",
                        attempt + 1,
                        self.max_retries,
                        status_code=status_code,
                        close_code=close_code,
                        detail=summary,
                    )
                    raise last_err from exc
        assert last_err is not None
        raise last_err

    async def ping_check(self, timeout: float = 10.0) -> WsPingResult:
        """Send a Deriv `ping` request and report exact handshake/close status or pong latency."""
        t0 = time.perf_counter()
        attempts_used = 0
        req_id = self._next_req_id()
        body = {"ping": 1, "req_id": req_id}

        for attempt in range(self.max_retries):
            attempts_used = attempt + 1
            if attempt == 0:
                self._emit_state("CONNECTING", "CONNECTING", 1, self.max_retries)
            try:
                async with self._connect_fn(self.url, ping_interval=20, ping_timeout=20) as ws:
                    await ws.send(json.dumps(body))
                    while True:
                        raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
                        msg = json.loads(raw)
                        if msg.get("req_id") != req_id:
                            continue
                        if "error" in msg:
                            err = msg["error"]
                            detail = f"[{err.get('code', 'Error')}] {err.get('message', 'API error')}"
                            self._emit_state("ERROR", "ERROR", attempts_used, self.max_retries, detail=detail)
                            return WsPingResult(
                                ok=False,
                                url=self.url,
                                endpoint=self.endpoint,
                                app_id=self.app_id,
                                latency_ms=None,
                                attempts=attempts_used,
                                detail=detail,
                                hint="Verify Deriv --app-id and WS endpoint.",
                            )
                        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        self._emit_state("CONNECTED", "CONNECTED", attempts_used, self.max_retries)
                        return WsPingResult(
                            ok=True,
                            url=self.url,
                            endpoint=self.endpoint,
                            app_id=self.app_id,
                            latency_ms=latency_ms,
                            attempts=attempts_used,
                            detail=f"pong={msg.get('ping', 'pong')}",
                        )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                status_code, close_code, summary, hint, retryable = classify_ws_exception(
                    exc, self.endpoint, self.app_id
                )
                if retryable and attempt < self.max_retries - 1:
                    delay = compute_backoff_delay(
                        attempt,
                        self.base_backoff,
                        self.max_backoff,
                        self.jitter_ratio,
                        self._rng,
                    )
                    self._emit_state(
                        "RECONNECTING",
                        f"RECONNECTING (attempt {attempt + 1}/{self.max_retries - 1})",
                        attempt + 1,
                        self.max_retries - 1,
                        status_code=status_code,
                        close_code=close_code,
                        detail=summary,
                        next_retry_sec=delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                self._emit_state(
                    "ERROR",
                    "ERROR",
                    attempts_used,
                    self.max_retries,
                    status_code=status_code,
                    close_code=close_code,
                    detail=summary,
                )
                return WsPingResult(
                    ok=False,
                    url=self.url,
                    endpoint=self.endpoint,
                    app_id=self.app_id,
                    latency_ms=None,
                    attempts=attempts_used,
                    status_code=status_code,
                    close_code=close_code,
                    detail=summary,
                    hint=hint,
                )

        return WsPingResult(
            ok=False,
            url=self.url,
            endpoint=self.endpoint,
            app_id=self.app_id,
            latency_ms=None,
            attempts=attempts_used,
            detail=f"WebSocket ping failed at {self.url}",
        )

    async def fetch_pip_size(self, symbol: str) -> int:
        msg = await self._request({"active_symbols": "brief", "product_type": "basic"})
        for item in msg.get("active_symbols", []):
            if item.get("symbol") == symbol:
                pip = float(item.get("pip", 0.01))
                if pip > 0:
                    return int(round(-math.log10(pip)))
        if symbol in DEFAULT_PIP_SIZES:
            return DEFAULT_PIP_SIZES[symbol]
        raise DerivWebSocketError(
            f"Symbol {symbol} not found in Deriv active_symbols",
            endpoint=self.endpoint,
            app_id=self.app_id,
            is_retryable=False,
        )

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
            raise DerivWebSocketError(
                "Missing 'proposal' field in Deriv response",
                endpoint=self.endpoint,
                app_id=self.app_id,
                is_retryable=False,
            )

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
        consecutive_failures = 0
        while True:
            if consecutive_failures == 0:
                self._emit_state("CONNECTING", "CONNECTING", 1, self.max_reconnect_attempts)
            try:
                async with self._connect_fn(self.url, ping_interval=20, ping_timeout=20) as ws:
                    await ws.send(json.dumps({"ticks": symbol, "subscribe": 1}))
                    consecutive_failures = 0
                    self._emit_state("CONNECTED", "CONNECTED", 0, self.max_reconnect_attempts)
                    while True:
                        raw = await asyncio.wait_for(ws.recv(), timeout=30.0)
                        msg = json.loads(raw)
                        if "error" in msg:
                            err = msg["error"]
                            code = str(err.get("code", "DerivError"))
                            message = str(err.get("message", "Unknown Deriv API error"))
                            retryable = code in {"RateLimit", "Busy"}
                            raise DerivWebSocketError(
                                f"[{code}] {message}",
                                endpoint=self.endpoint,
                                app_id=self.app_id,
                                is_retryable=retryable,
                            )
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
            except DerivWebSocketError as exc:
                if not exc.is_retryable:
                    self._emit_state(
                        "ERROR",
                        "ERROR",
                        consecutive_failures + 1,
                        self.max_reconnect_attempts,
                        status_code=exc.status_code,
                        close_code=exc.close_code,
                        detail=str(exc),
                    )
                    raise
                consecutive_failures += 1
                if consecutive_failures > self.max_reconnect_attempts:
                    self._emit_state(
                        "ERROR",
                        "ERROR",
                        self.max_reconnect_attempts,
                        self.max_reconnect_attempts,
                        detail=f"{exc} (exhausted {self.max_reconnect_attempts} reconnect attempts)",
                    )
                    raise DerivWebSocketError(
                        f"{exc} (exhausted {self.max_reconnect_attempts}/{self.max_reconnect_attempts} reconnect attempts)",
                        endpoint=self.endpoint,
                        app_id=self.app_id,
                        attempts=self.max_reconnect_attempts,
                        max_attempts=self.max_reconnect_attempts,
                        is_retryable=False,
                    ) from exc
                delay = compute_backoff_delay(
                    consecutive_failures - 1,
                    self.base_backoff,
                    self.max_backoff,
                    self.jitter_ratio,
                    self._rng,
                )
                self._emit_state(
                    "RECONNECTING",
                    f"RECONNECTING (attempt {consecutive_failures}/{self.max_reconnect_attempts})",
                    consecutive_failures,
                    self.max_reconnect_attempts,
                    detail=str(exc),
                    next_retry_sec=delay,
                )
                await asyncio.sleep(delay)
            except Exception as exc:
                status_code, close_code, summary, hint, retryable = classify_ws_exception(
                    exc, self.endpoint, self.app_id
                )
                if not retryable:
                    self._emit_state(
                        "ERROR",
                        "ERROR",
                        consecutive_failures + 1,
                        self.max_reconnect_attempts,
                        status_code=status_code,
                        close_code=close_code,
                        detail=summary,
                    )
                    raise DerivWebSocketError(
                        summary,
                        endpoint=self.endpoint,
                        app_id=self.app_id,
                        status_code=status_code,
                        close_code=close_code,
                        hint=hint,
                        is_retryable=False,
                    ) from exc
                consecutive_failures += 1
                if consecutive_failures > self.max_reconnect_attempts:
                    self._emit_state(
                        "ERROR",
                        "ERROR",
                        self.max_reconnect_attempts,
                        self.max_reconnect_attempts,
                        status_code=status_code,
                        close_code=close_code,
                        detail=f"{summary} (exhausted {self.max_reconnect_attempts} reconnect attempts)",
                    )
                    raise DerivWebSocketError(
                        f"{summary} Exhausted {self.max_reconnect_attempts}/{self.max_reconnect_attempts} reconnect attempts.",
                        endpoint=self.endpoint,
                        app_id=self.app_id,
                        status_code=status_code,
                        close_code=close_code,
                        hint=hint,
                        attempts=self.max_reconnect_attempts,
                        max_attempts=self.max_reconnect_attempts,
                        is_retryable=False,
                    ) from exc
                delay = compute_backoff_delay(
                    consecutive_failures - 1,
                    self.base_backoff,
                    self.max_backoff,
                    self.jitter_ratio,
                    self._rng,
                )
                self._emit_state(
                    "RECONNECTING",
                    f"RECONNECTING (attempt {consecutive_failures}/{self.max_reconnect_attempts})",
                    consecutive_failures,
                    self.max_reconnect_attempts,
                    status_code=status_code,
                    close_code=close_code,
                    detail=summary,
                    next_retry_sec=delay,
                )
                await asyncio.sleep(delay)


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
