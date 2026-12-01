from __future__ import annotations

import asyncio
import csv
import inspect
import json
import logging
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Optional, Sequence
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from deriv_quant_lab.contracts import (
    ContractSide,
    ContractSpec,
    ProposalQuote,
    TickRecord,
    break_even_prob,
    extract_last_digit,
    format_quote_fixed,
    normalize_ticks,
)

try:
    import websockets
except ImportError:  # pragma: no cover - surfaced clearly at runtime when live mode is used
    websockets = None  # type: ignore[assignment]


logger = logging.getLogger(__name__)

PUBLIC_DERIV_WS_ENDPOINT = "wss://api.derivws.com/trading/v1/options/ws/public"
DEFAULT_DERIV_WS_ENDPOINT = PUBLIC_DERIV_WS_ENDPOINT
LEGACY_DERIV_WS_ENDPOINT = "wss://ws.derivws.com/websockets/v3"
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
        app_id: str = "",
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


def is_legacy_v3_endpoint(endpoint: str) -> bool:
    raw = (endpoint or "").strip() or DEFAULT_DERIV_WS_ENDPOINT
    parsed = urlparse(raw)
    return "/websockets/v3" in (parsed.path or "")


def build_deriv_ws_url(
    endpoint: str = DEFAULT_DERIV_WS_ENDPOINT,
    app_id: str = "1089",
) -> tuple[str, str, str]:
    """
    Normalize WebSocket URL.
    Only append `app_id` to legacy `/websockets/v3` URLs; never append it to the public gateway.
    """
    clean_app_id = (app_id or "").strip() or "1089"
    raw_endpoint = (endpoint or "").strip() or DEFAULT_DERIV_WS_ENDPOINT
    parsed = urlparse(raw_endpoint)
    if parsed.scheme not in {"wss", "ws"} or not parsed.netloc:
        raise ValueError(
            f"Invalid WebSocket URL '{raw_endpoint}'. Expected wss://host/path (e.g. {DEFAULT_DERIV_WS_ENDPOINT})."
        )

    path = parsed.path or "/trading/v1/options/ws/public"
    legacy = "/websockets/v3" in path
    query_pairs = [(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True) if k != "app_id"]
    if legacy:
        query_pairs.append(("app_id", clean_app_id))

    full_url = urlunparse(
        (
            parsed.scheme,
            parsed.netloc,
            path,
            parsed.params,
            urlencode(query_pairs),
            "",
        )
    )
    normalized_endpoint = urlunparse(
        (parsed.scheme, parsed.netloc, path.rstrip("/") or "/", "", "", "")
    )
    return full_url, normalized_endpoint, (clean_app_id if legacy else "")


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

    app_tag = f" [app_id={app_id}]" if app_id else ""

    if status_code is not None:
        if 500 <= status_code < 600:
            return (
                int(status_code),
                None,
                f"Handshake rejected with HTTP {status_code} at {endpoint}{app_tag} ({exc}).",
                (
                    f"Upstream HTTP {status_code}. Retrying with backoff; "
                    f"use --ws-url {PUBLIC_DERIV_WS_ENDPOINT} for the public gateway."
                ),
                True,
            )
        if status_code in {401, 403, 404}:
            return (
                int(status_code),
                None,
                f"Handshake rejected with HTTP {status_code} at {endpoint}{app_tag} ({exc}).",
                "Verify WebSocket endpoint path and parameters.",
                False,
            )
        return (
            int(status_code),
            None,
            f"Handshake failed with HTTP {status_code} at {endpoint}{app_tag} ({exc}).",
            "Inspect upstream status code and endpoint configuration.",
            True,
        )

    if close_code is not None:
        reason_txt = f" ({close_reason})" if close_reason else ""
        retryable = int(close_code) != 1008
        return (
            None,
            int(close_code),
            f"WebSocket closed with code {close_code}{reason_txt} at {endpoint}{app_tag}.",
            (
                "Policy/protocol close; verify --ws-url."
                if not retryable
                else "Unexpected socket closure; reconnecting with bounded exponential backoff."
            ),
            retryable,
        )

    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return (
            None,
            None,
            f"WebSocket handshake/frame timed out at {endpoint}{app_tag}.",
            "Network/upstream timeout; retrying with backoff.",
            True,
        )

    return (
        None,
        None,
        f"WebSocket transport error at {endpoint}{app_tag}: {exc}",
        f"Check network access, DNS, or verify --ws-url {PUBLIC_DERIV_WS_ENDPOINT}.",
        True,
    )


def _pip_step_to_decimal_places(pip_step: float) -> int:
    if not math.isfinite(pip_step) or pip_step <= 0:
        return 2
    if pip_step >= 1:
        return 0
    return max(0, int(round(-math.log10(pip_step))))


TICK_CSV_COLUMNS = ("symbol", "epoch", "quote_str", "pip_size", "digit", "source")


class TickStore:
    """
    Append-only CSV storage at `data/{symbol}_ticks.csv` with schema:
      symbol,epoch,quote_str,pip_size,digit,source
    Deduplicates by epoch, rejects out-of-order epochs, and reloads cleanly on startup.
    """

    def __init__(self, symbol: str, data_dir: Path | str = Path("data")) -> None:
        self.symbol = symbol
        self.data_dir = Path(data_dir)
        self.csv_path = self.data_dir / f"{symbol}_ticks.csv"
        self.last_epoch: Optional[int] = None
        self.last_quote: Optional[float] = None
        self.rejected_out_of_order: int = 0
        self.skipped_duplicates: int = 0

    def load_ticks(self) -> list[TickRecord]:
        if not self.csv_path.exists():
            self.last_epoch = None
            self.last_quote = None
            return []

        records: list[TickRecord] = []
        last_epoch: Optional[int] = None
        last_quote: Optional[float] = None

        with self.csv_path.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if not row:
                    continue
                epoch = int(row["epoch"])
                if last_epoch is not None:
                    if epoch == last_epoch:
                        self.skipped_duplicates += 1
                        continue
                    if epoch < last_epoch:
                        self.rejected_out_of_order += 1
                        logger.warning(
                            "TickStore(%s): rejected out-of-order CSV row epoch=%d < last_epoch=%d",
                            self.symbol,
                            epoch,
                            last_epoch,
                        )
                        continue
                quote_str = str(row["quote_str"]).strip()
                pip_size = int(row["pip_size"])
                quote = float(quote_str)
                digit = extract_last_digit(quote_str, pip_size)
                if last_quote is None:
                    delta = 0.0
                    direction = 0
                else:
                    delta = round(quote - last_quote, pip_size + 2)
                    direction = 1 if delta > 0 else (-1 if delta < 0 else 0)
                records.append(
                    TickRecord(
                        epoch=epoch,
                        quote=quote,
                        pip_size=pip_size,
                        last_digit=digit,
                        delta=delta,
                        direction=direction,
                    )
                )
                last_epoch = epoch
                last_quote = quote

        self.last_epoch = last_epoch
        self.last_quote = last_quote
        return records

    def append_ticks(self, ticks: Sequence[TickRecord], source: str = "history") -> int:
        if not ticks:
            return 0
        if self.last_epoch is None and self.csv_path.exists():
            self.load_ticks()

        self.data_dir.mkdir(parents=True, exist_ok=True)
        need_header = (not self.csv_path.exists()) or (self.csv_path.stat().st_size == 0)
        written = 0

        with self.csv_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if need_header:
                writer.writerow(TICK_CSV_COLUMNS)
            for tk in ticks:
                ep = int(tk.epoch)
                if self.last_epoch is not None:
                    if ep == self.last_epoch:
                        self.skipped_duplicates += 1
                        continue
                    if ep < self.last_epoch:
                        self.rejected_out_of_order += 1
                        logger.warning(
                            "TickStore(%s): rejected out-of-order tick epoch=%d < last_epoch=%d",
                            self.symbol,
                            ep,
                            self.last_epoch,
                        )
                        continue
                quote_str = format_quote_fixed(tk.quote, tk.pip_size)
                digit = extract_last_digit(quote_str, tk.pip_size)
                writer.writerow([self.symbol, ep, quote_str, tk.pip_size, digit, source])
                self.last_epoch = ep
                self.last_quote = float(quote_str)
                written += 1
            fh.flush()

        return written

    def append_tick(self, tick: TickRecord, source: str = "live") -> bool:
        return self.append_ticks([tick], source=source) > 0


class DerivWebSocketFeed:
    """
    Persistent, multiplexed async Deriv WebSocket client.
    Maintains one WebSocket per session with `req_id -> Future` routing,
    explicit `msg_type` dispatch, clean in-flight failure on disconnect,
    `ticks_history` with `subscribe=1` + gap backfill on reconnect, and a
    quote-stall watchdog that resets only on `tick` or `history` frames.
    """

    def __init__(
        self,
        app_id: str = "1089",
        endpoint: str = DEFAULT_DERIV_WS_ENDPOINT,
        max_retries: int = 5,
        base_backoff: float = 1.0,
        max_backoff: float = 30.0,
        jitter_ratio: float = 0.25,
        max_reconnect_attempts: int = 6,
        request_timeout: float = 20.0,
        quote_stall_timeout: float = 20.0,
        keepalive_interval: float = 15.0,
        pagination_delay: float = 0.25,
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
        self.is_legacy = is_legacy_v3_endpoint(normalized_endpoint)
        self.max_retries = max(1, int(max_retries))
        self.base_backoff = float(base_backoff)
        self.max_backoff = float(max_backoff)
        self.jitter_ratio = float(jitter_ratio)
        self.max_reconnect_attempts = max(1, int(max_reconnect_attempts))
        self.request_timeout = float(request_timeout)
        self.quote_stall_timeout = float(quote_stall_timeout)
        self.keepalive_interval = float(keepalive_interval)
        self.pagination_delay = float(pagination_delay)
        self._connect_fn = connect_fn if connect_fn is not None else websockets.connect
        self._on_state_change = on_state_change
        self._rng = rng
        self._req_id = 0

        # Persistent multiplexed socket state
        self._ws: Any = None
        self._ws_cm: Any = None
        self._connect_lock: Optional[asyncio.Lock] = None
        self._reader_task: Optional[asyncio.Task[None]] = None
        self._keepalive_task: Optional[asyncio.Task[None]] = None
        self._pending_requests: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._active_symbols_cache: Optional[dict[str, int]] = None
        self._stream_queue: Optional[asyncio.Queue[dict[str, Any]]] = None
        self._active_sub_id: Optional[str] = None
        self._active_stream_req_id: Optional[int] = None
        self._last_data_msg_monotonic: float = time.monotonic()
        self._last_request_attempts: int = 1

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

    def _reject_all_pending(self, err: Exception) -> None:
        for req_id, fut in list(self._pending_requests.items()):
            self._pending_requests.pop(req_id, None)
            if not fut.done():
                fut.set_exception(err)

    async def _open_socket_once(self) -> Any:
        conn = self._connect_fn(self.url, ping_interval=20, ping_timeout=20)
        if hasattr(conn, "__aenter__"):
            self._ws_cm = conn
            ws = await conn.__aenter__()
        elif inspect.isawaitable(conn):
            self._ws_cm = None
            ws = await conn
        else:
            self._ws_cm = None
            ws = conn
        self._ws = ws
        self._last_data_msg_monotonic = time.monotonic()
        self._reader_task = asyncio.create_task(self._reader_loop(ws))
        if self.keepalive_interval > 0:
            self._keepalive_task = asyncio.create_task(self._keepalive_loop(ws))
        return ws

    async def _teardown_socket(self, reject_err: Optional[Exception] = None) -> None:
        current_task = asyncio.current_task()
        if self._keepalive_task is not None:
            if self._keepalive_task is not current_task and not self._keepalive_task.done():
                self._keepalive_task.cancel()
                try:
                    await self._keepalive_task
                except BaseException:
                    pass
            self._keepalive_task = None

        if self._reader_task is not None:
            if self._reader_task is not current_task and not self._reader_task.done():
                self._reader_task.cancel()
                try:
                    await self._reader_task
                except BaseException:
                    pass
            self._reader_task = None

        ws = self._ws
        cm = self._ws_cm
        self._ws = None
        self._ws_cm = None

        if cm is not None:
            try:
                await cm.__aexit__(None, None, None)
            except Exception:
                pass
        elif ws is not None and hasattr(ws, "close"):
            try:
                res = ws.close()
                if inspect.isawaitable(res):
                    await res
            except Exception:
                pass

        if reject_err is not None:
            self._reject_all_pending(reject_err)

    async def close(self) -> None:
        """Cleanly forget any active subscription and close the persistent WebSocket session."""
        if self._active_sub_id and self._ws is not None:
            try:
                await self._ws.send(
                    json.dumps({"forget": self._active_sub_id, "req_id": self._next_req_id()})
                )
            except Exception:
                pass
        self._active_sub_id = None
        self._active_stream_req_id = None
        await self._teardown_socket(
            DerivWebSocketError(
                "WebSocket client closed",
                endpoint=self.endpoint,
                app_id=self.app_id,
                is_retryable=False,
            )
        )

    async def _ensure_connected(self) -> Any:
        if self._connect_lock is None:
            self._connect_lock = asyncio.Lock()
        async with self._connect_lock:
            if self._ws is not None and self._reader_task is not None and not self._reader_task.done():
                return self._ws
            return await self._open_socket_once()

    async def _keepalive_loop(self, ws: Any) -> None:
        try:
            while self._ws is ws:
                await asyncio.sleep(self.keepalive_interval)
                if self._ws is not ws:
                    break
                try:
                    req_id = self._next_req_id()
                    await ws.send(json.dumps({"ping": 1, "req_id": req_id}))
                except Exception:
                    break
        except asyncio.CancelledError:
            return

    def _dispatch_message(self, msg: dict[str, Any]) -> None:
        req_id = msg.get("req_id")
        msg_type = msg.get("msg_type")

        # 1. Explicit error routing
        if "error" in msg or msg_type == "error":
            err = msg.get("error") or {}
            code = str(err.get("code", "UnknownError"))
            message = str(err.get("message", "Unknown Deriv API error"))
            retryable = code in {"RateLimit", "Busy"}
            api_err = DerivWebSocketError(
                f"[{code}] {message}",
                endpoint=self.endpoint,
                app_id=self.app_id,
                hint=("Verify Deriv --app-id is valid." if code == "InvalidAppID" else ""),
                is_retryable=retryable,
            )
            if isinstance(req_id, int) and req_id in self._pending_requests:
                fut = self._pending_requests.pop(req_id)
                if not fut.done():
                    fut.set_exception(api_err)
                return
            if self._stream_queue is not None and (
                req_id is None or req_id == self._active_stream_req_id
            ):
                self._stream_queue.put_nowait({"__stream_error__": api_err})
                return
            logger.warning("Unmatched Deriv API error (req_id=%r): %s", req_id, api_err)
            return

        # Infer legacy/mock ping if msg_type omitted on simple test sockets
        if msg_type is None and "ping" in msg:
            msg_type = "ping"

        # 2. Explicit routing on msg_type
        if msg_type in {"ping", "pong"}:
            # Keepalive pong MUST NOT reset quote-stall watchdog (_last_data_msg_monotonic)
            if isinstance(req_id, int) and req_id in self._pending_requests:
                fut = self._pending_requests.pop(req_id)
                if not fut.done():
                    fut.set_result(msg)
            return

        if msg_type in {"active_symbols", "proposal", "forget"}:
            if isinstance(req_id, int) and req_id in self._pending_requests:
                fut = self._pending_requests.pop(req_id)
                if not fut.done():
                    fut.set_result(msg)
            else:
                logger.warning("Unmatched %s response (req_id=%r)", msg_type, req_id)
            return

        if msg_type == "history":
            self._last_data_msg_monotonic = time.monotonic()
            if isinstance(req_id, int) and req_id in self._pending_requests:
                fut = self._pending_requests.pop(req_id)
                if not fut.done():
                    fut.set_result(msg)
            else:
                logger.warning("Unmatched history response (req_id=%r)", req_id)
            return

        if msg_type == "tick":
            self._last_data_msg_monotonic = time.monotonic()
            if isinstance(req_id, int) and req_id in self._pending_requests:
                fut = self._pending_requests.pop(req_id)
                if not fut.done():
                    fut.set_result(msg)
                return
            if self._stream_queue is not None:
                self._stream_queue.put_nowait(msg)
                return
            logger.warning("Received tick with no active stream (req_id=%r)", req_id)
            return

        logger.warning("Unknown Deriv msg_type=%r (req_id=%r): %s", msg_type, req_id, msg)
        if isinstance(req_id, int) and req_id in self._pending_requests:
            fut = self._pending_requests.pop(req_id)
            if not fut.done():
                fut.set_result(msg)

    async def _reader_loop(self, ws: Any) -> None:
        try:
            while self._ws is ws:
                raw = await ws.recv()
                msg = json.loads(raw)
                self._dispatch_message(msg)
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            status_code, close_code, summary, hint, retryable = classify_ws_exception(
                exc, self.endpoint, self.app_id
            )
            err = DerivWebSocketError(
                summary,
                endpoint=self.endpoint,
                app_id=self.app_id,
                status_code=status_code,
                close_code=close_code,
                hint=hint,
                is_retryable=retryable,
            )
            self._reject_all_pending(err)
            if self._stream_queue is not None:
                self._stream_queue.put_nowait({"__stream_error__": err})
            if self._ws is ws:
                self._ws = None
                cm = self._ws_cm
                self._ws_cm = None
                if cm is not None:
                    try:
                        await cm.__aexit__(None, None, None)
                    except Exception:
                        pass

    async def _send_on_shared_socket(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        ws = await self._ensure_connected()
        req_id = self._next_req_id()
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending_requests[req_id] = fut
        try:
            await ws.send(json.dumps({**payload, "req_id": req_id}))
            return await asyncio.wait_for(fut, timeout=timeout)
        except asyncio.TimeoutError as exc:
            self._pending_requests.pop(req_id, None)
            raise DerivWebSocketError(
                f"Deriv WebSocket request timed out after {timeout:.1f}s at {self.endpoint}",
                endpoint=self.endpoint,
                app_id=self.app_id,
                hint="Request timed out on multiplexed WebSocket session.",
                is_retryable=True,
            ) from exc
        except Exception:
            self._pending_requests.pop(req_id, None)
            raise

    async def _request(self, payload: dict[str, Any], timeout: Optional[float] = None) -> dict[str, Any]:
        req_timeout = self.request_timeout if timeout is None else timeout
        last_err: Optional[DerivWebSocketError] = None
        for attempt in range(self.max_retries):
            if attempt == 0 and self._ws is None:
                self._emit_state("CONNECTING", "CONNECTING", 1, self.max_retries)
            try:
                res = await self._send_on_shared_socket(payload, req_timeout)
                self._last_request_attempts = attempt + 1
                self._emit_state("CONNECTED", "CONNECTED", attempt + 1, self.max_retries)
                return res
            except asyncio.CancelledError:
                raise
            except DerivWebSocketError as exc:
                last_err = DerivWebSocketError(
                    str(exc),
                    endpoint=self.endpoint,
                    app_id=self.app_id,
                    status_code=exc.status_code,
                    close_code=exc.close_code,
                    hint=exc.hint,
                    attempts=attempt + 1,
                    max_attempts=self.max_retries,
                    is_retryable=exc.is_retryable,
                )
                await self._teardown_socket(last_err)
                if not exc.is_retryable or attempt >= self.max_retries - 1:
                    self._emit_state(
                        "ERROR",
                        "ERROR",
                        attempt + 1,
                        self.max_retries,
                        status_code=exc.status_code,
                        close_code=exc.close_code,
                        detail=str(exc),
                    )
                    raise last_err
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
                await self._teardown_socket(last_err)
                if not retryable or attempt >= self.max_retries - 1:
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
                status_code=last_err.status_code,
                close_code=last_err.close_code,
                detail=str(last_err),
                next_retry_sec=delay,
            )
            await asyncio.sleep(delay)

        assert last_err is not None
        raise last_err

    async def ping_check(self, timeout: float = 10.0) -> WsPingResult:
        """Send a Deriv `ping` request and report exact handshake/close status or pong latency."""
        t0 = time.perf_counter()
        try:
            msg = await self._request({"ping": 1}, timeout=timeout)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return WsPingResult(
                ok=True,
                url=self.url,
                endpoint=self.endpoint,
                app_id=self.app_id,
                latency_ms=latency_ms,
                attempts=self._last_request_attempts,
                detail=f"pong={msg.get('ping', 'pong')}",
            )
        except DerivWebSocketError as exc:
            return WsPingResult(
                ok=False,
                url=self.url,
                endpoint=self.endpoint,
                app_id=self.app_id,
                latency_ms=None,
                attempts=exc.attempts,
                status_code=exc.status_code,
                close_code=exc.close_code,
                detail=str(exc),
                hint=exc.hint,
            )

    async def fetch_active_symbols(self) -> dict[str, int]:
        payload: dict[str, Any] = (
            {"active_symbols": "brief", "product_type": "basic"}
            if self.is_legacy
            else {"active_symbols": "brief"}
        )
        msg = await self._request(payload)
        cache: dict[str, int] = {}
        for item in msg.get("active_symbols", []):
            sym = str(item.get("underlying_symbol") or item.get("symbol") or "").strip()
            if not sym:
                continue
            pip_raw = item.get("pip_size") if item.get("pip_size") is not None else item.get("pip", 0.01)
            cache[sym] = _pip_step_to_decimal_places(float(pip_raw))
        self._active_symbols_cache = cache
        return cache

    async def fetch_pip_size(self, symbol: str) -> int:
        if self._active_symbols_cache is not None and symbol in self._active_symbols_cache:
            return self._active_symbols_cache[symbol]
        try:
            cache = await self.fetch_active_symbols()
            if symbol in cache:
                return cache[symbol]
        except DerivWebSocketError as exc:
            logger.warning(
                "active_symbols lookup failed for %s (%s); checking fallback pip_size table.",
                symbol,
                exc,
            )

        if symbol in DEFAULT_PIP_SIZES:
            logger.warning(
                "Using hardcoded DEFAULT_PIP_SIZES[%s]=%d as last resort (not resolved from active_symbols).",
                symbol,
                DEFAULT_PIP_SIZES[symbol],
            )
            return DEFAULT_PIP_SIZES[symbol]
        raise DerivWebSocketError(
            f"Symbol {symbol} not found in Deriv active_symbols or fallback table",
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
            if isinstance(resolved_pip, (int, float)) and math.isfinite(resolved_pip):
                pip_size = int(round(resolved_pip))

            if not prices or not times:
                break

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

            if remaining > 0 and self.pagination_delay > 0:
                await asyncio.sleep(self.pagination_delay)

        return normalize_ticks(collected_epochs[-count:], collected_quotes[-count:], pip_size)

    async def load_and_backfill_ticks(
        self,
        store: TickStore,
        min_count: int = 1200,
        batch_size: int = 5000,
        pip_size: Optional[int] = None,
    ) -> tuple[list[TickRecord], int]:
        """
        Reload persisted ticks from `data/{symbol}_ticks.csv`, fetch any newer ticks missed
        while offline (paginating backward until bridged), append deduplicated rows, and return
        the full sorted history + verified pip_size.
        """
        if pip_size is None:
            pip_size = await self.fetch_pip_size(store.symbol)

        cached = store.load_ticks()
        if not cached:
            fetched = await self.fetch_ticks_history(
                store.symbol,
                count=min_count,
                batch_size=batch_size,
                pip_size=pip_size,
            )
            store.append_ticks(fetched, source="history")
            loaded = store.load_ticks()
            resolved_pip = loaded[-1].pip_size if loaded else pip_size
            return loaded, resolved_pip

        last_cached_epoch = cached[-1].epoch
        collected_epochs: list[int] = []
        collected_quotes: list[float] = []
        cursor: str | int = "latest"
        pages = 0

        while pages < 20:
            pages += 1
            msg = await self._request(
                {
                    "ticks_history": store.symbol,
                    "adjust_start_time": 1,
                    "count": batch_size,
                    "end": str(cursor),
                    "style": "ticks",
                }
            )
            resolved_pip = msg.get("pip_size")
            if isinstance(resolved_pip, (int, float)) and math.isfinite(resolved_pip):
                pip_size = int(round(resolved_pip))

            history = msg.get("history", {})
            prices = history.get("prices", [])
            times = history.get("times", [])
            if not prices or not times:
                break

            batch_pairs = sorted(((int(t), float(p)) for t, p in zip(times, prices)), key=lambda x: x[0])
            if collected_epochs:
                earliest_seen = collected_epochs[0]
                batch_pairs = [(t, p) for t, p in batch_pairs if t < earliest_seen]
            if not batch_pairs:
                break

            collected_epochs = [t for t, _ in batch_pairs] + collected_epochs
            collected_quotes = [p for _, p in batch_pairs] + collected_quotes

            if collected_epochs[0] <= last_cached_epoch + 1:
                break
            cursor = collected_epochs[0] - 1
            if self.pagination_delay > 0:
                await asyncio.sleep(self.pagination_delay)

        missing_pairs = [(t, q) for t, q in zip(collected_epochs, collected_quotes) if t > last_cached_epoch]
        if missing_pairs:
            missing_ticks = normalize_ticks(
                [t for t, _ in missing_pairs],
                [q for _, q in missing_pairs],
                pip_size,
            )
            store.append_ticks(missing_ticks, source="backfill")

        loaded = store.load_ticks()
        resolved_pip = loaded[-1].pip_size if loaded else pip_size
        return loaded, resolved_pip

    async def fetch_proposal(self, spec: ContractSpec, stake: float = 1.0) -> ProposalQuote:
        spec.validate()
        payload: dict[str, Any] = {
            "proposal": 1,
            "amount": stake,
            "basis": "stake",
            "contract_type": spec.side.value,
            "currency": "USD",
            "duration": 1,
            "duration_unit": "t",
            ("symbol" if self.is_legacy else "underlying_symbol"): spec.symbol,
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
            timestamp=int(prop.get("date_start") or prop.get("spot_time") or time.time()),
            is_simulated=False,
        )

    async def stream_ticks_with_history(
        self,
        symbol: str,
        history_count: int = 1200,
        pip_size: Optional[int] = None,
        batch_size: int = 5000,
        emit_initial_history: bool = True,
        store: Optional[TickStore] = None,
    ) -> AsyncIterator[tuple[str, Any, int]]:
        """
        Single-socket multiplexed stream using `ticks_history` with `subscribe=1`:
        1. Reloads & backfills `store` (if provided), then emits `("history", list[TickRecord], pip_size)`.
        2. Emits `("tick", TickRecord, pip_size)` for each subsequent live tick (deduplicated by epoch), persisting to `store`.
        3. On reconnect/stall, re-subscribes and backfills missed epochs via `ticks_history` with no duplicates.
        """
        if pip_size is None:
            pip_size = await self.fetch_pip_size(symbol)

        cached_ticks: list[TickRecord] = store.load_ticks() if store is not None else []

        self._stream_queue = asyncio.Queue()
        last_delivered_epoch: Optional[int] = None
        last_delivered_quote: Optional[float] = None
        consecutive_failures = 0
        initial_done = False

        def build_live_tick(epoch: int, quote: float, tick_pip: int) -> Optional[TickRecord]:
            nonlocal last_delivered_epoch, last_delivered_quote, pip_size
            if last_delivered_epoch is not None and epoch <= last_delivered_epoch:
                return None
            pip_size = tick_pip
            if last_delivered_quote is None:
                delta = 0.0
                direction = 0
            else:
                delta = round(quote - last_delivered_quote, pip_size + 2)
                direction = 1 if delta > 0 else (-1 if delta < 0 else 0)
            last_delivered_epoch = epoch
            last_delivered_quote = quote
            return TickRecord(
                epoch=epoch,
                quote=quote,
                pip_size=pip_size,
                last_digit=extract_last_digit(quote, pip_size),
                delta=delta,
                direction=direction,
            )

        try:
            while True:
                if consecutive_failures == 0:
                    self._emit_state("CONNECTING", "CONNECTING", 1, self.max_reconnect_attempts)
                try:
                    # Drain stale queue items from prior socket
                    while not self._stream_queue.empty():
                        self._stream_queue.get_nowait()

                    req_count = min(history_count, batch_size) if not initial_done else 500
                    sub_msg = await self._send_on_shared_socket(
                        {
                            "ticks_history": symbol,
                            "adjust_start_time": 1,
                            "count": max(1, req_count),
                            "end": "latest",
                            "style": "ticks",
                            "subscribe": 1,
                        },
                        timeout=self.request_timeout,
                    )
                    self._active_stream_req_id = sub_msg.get("req_id")
                    self._active_sub_id = (sub_msg.get("subscription") or {}).get("id")
                    resolved_pip = sub_msg.get("pip_size")
                    if isinstance(resolved_pip, (int, float)) and math.isfinite(resolved_pip):
                        pip_size = int(round(resolved_pip))

                    history = sub_msg.get("history", {})
                    prices = history.get("prices", [])
                    times = history.get("times", [])
                    pairs = sorted(
                        ((int(t), float(p)) for t, p in zip(times, prices)),
                        key=lambda x: x[0],
                    )

                    if not initial_done:
                        collected_epochs = [t for t, _ in pairs]
                        collected_quotes = [p for _, p in pairs]
                        last_cached_epoch = cached_ticks[-1].epoch if cached_ticks else None

                        if last_cached_epoch is not None:
                            # Paginate backward until we bridge the gap back to cached_ticks[-1]
                            pages = 0
                            while collected_epochs and collected_epochs[0] > last_cached_epoch + 1 and pages < 20:
                                pages += 1
                                if self.pagination_delay > 0:
                                    await asyncio.sleep(self.pagination_delay)
                                batch_msg = await self._send_on_shared_socket(
                                    {
                                        "ticks_history": symbol,
                                        "adjust_start_time": 1,
                                        "count": batch_size,
                                        "end": str(collected_epochs[0] - 1),
                                        "style": "ticks",
                                    },
                                    timeout=self.request_timeout,
                                )
                                bh = batch_msg.get("history", {})
                                bp = bh.get("prices", [])
                                bt = bh.get("times", [])
                                if not bp or not bt:
                                    break
                                b_pairs = sorted(
                                    ((int(t), float(p)) for t, p in zip(bt, bp)),
                                    key=lambda x: x[0],
                                )
                                earliest = collected_epochs[0]
                                filtered = [(t, p) for t, p in b_pairs if t < earliest]
                                if not filtered:
                                    break
                                collected_epochs = [t for t, _ in filtered] + collected_epochs
                                collected_quotes = [p for _, p in filtered] + collected_quotes

                            missing_pairs = [
                                (t, q) for t, q in zip(collected_epochs, collected_quotes) if t > last_cached_epoch
                            ]
                            missing_ticks = (
                                normalize_ticks(
                                    [t for t, _ in missing_pairs],
                                    [q for _, q in missing_pairs],
                                    pip_size,
                                )
                                if missing_pairs
                                else []
                            )
                            if store is not None and missing_ticks:
                                store.append_ticks(missing_ticks, source="backfill")
                            hist_ticks = cached_ticks + missing_ticks
                        else:
                            remaining = history_count - len(collected_epochs)
                            while remaining > 0 and collected_epochs:
                                if self.pagination_delay > 0:
                                    await asyncio.sleep(self.pagination_delay)
                                batch_msg = await self._send_on_shared_socket(
                                    {
                                        "ticks_history": symbol,
                                        "adjust_start_time": 1,
                                        "count": min(remaining, batch_size),
                                        "end": str(collected_epochs[0] - 1),
                                        "style": "ticks",
                                    },
                                    timeout=self.request_timeout,
                                )
                                bh = batch_msg.get("history", {})
                                bp = bh.get("prices", [])
                                bt = bh.get("times", [])
                                if not bp or not bt:
                                    break
                                b_pairs = sorted(
                                    ((int(t), float(p)) for t, p in zip(bt, bp)),
                                    key=lambda x: x[0],
                                )
                                earliest = collected_epochs[0]
                                filtered = [(t, p) for t, p in b_pairs if t < earliest]
                                if not filtered:
                                    break
                                collected_epochs = [t for t, _ in filtered] + collected_epochs
                                collected_quotes = [p for _, p in filtered] + collected_quotes
                                remaining -= len(filtered)

                            hist_ticks = normalize_ticks(
                                collected_epochs[-history_count:],
                                collected_quotes[-history_count:],
                                pip_size,
                            )
                            if store is not None and hist_ticks:
                                store.append_ticks(hist_ticks, source="history")

                        if hist_ticks:
                            last_delivered_epoch = hist_ticks[-1].epoch
                            last_delivered_quote = hist_ticks[-1].quote
                        initial_done = True
                        consecutive_failures = 0
                        self._emit_state("CONNECTED", "CONNECTED", 0, self.max_reconnect_attempts)
                        if emit_initial_history:
                            yield ("history", hist_ticks, pip_size)
                        elif hist_ticks:
                            yield ("tick", hist_ticks[-1], pip_size)
                    else:
                        # Reconnect backfill: paginate backward if gap > 500 ticks
                        backfill_pairs = list(pairs)
                        pages = 0
                        while (
                            last_delivered_epoch is not None
                            and backfill_pairs
                            and backfill_pairs[0][0] > last_delivered_epoch + 1
                            and pages < 5
                        ):
                            pages += 1
                            if self.pagination_delay > 0:
                                await asyncio.sleep(self.pagination_delay)
                            older_msg = await self._send_on_shared_socket(
                                {
                                    "ticks_history": symbol,
                                    "adjust_start_time": 1,
                                    "count": 500,
                                    "end": str(backfill_pairs[0][0] - 1),
                                    "style": "ticks",
                                },
                                timeout=self.request_timeout,
                            )
                            oh = older_msg.get("history", {})
                            op = oh.get("prices", [])
                            ot = oh.get("times", [])
                            if not op or not ot:
                                break
                            o_pairs = sorted(
                                ((int(t), float(p)) for t, p in zip(ot, op)),
                                key=lambda x: x[0],
                            )
                            earliest = backfill_pairs[0][0]
                            filtered = [(t, p) for t, p in o_pairs if t < earliest]
                            if not filtered:
                                break
                            backfill_pairs = filtered + backfill_pairs

                        consecutive_failures = 0
                        self._emit_state("CONNECTED", "CONNECTED", 0, self.max_reconnect_attempts)
                        for ep, qt in backfill_pairs:
                            tk = build_live_tick(ep, qt, pip_size)
                            if tk is not None:
                                if store is not None:
                                    store.append_tick(tk, source="backfill")
                                yield ("tick", tk, pip_size)

                    # Consume live ticks with strict data-only stall watchdog (ignores pong)
                    while True:
                        elapsed = time.monotonic() - self._last_data_msg_monotonic
                        remaining_wait = max(0.05, self.quote_stall_timeout - elapsed)
                        try:
                            msg = await asyncio.wait_for(
                                self._stream_queue.get(),
                                timeout=remaining_wait,
                            )
                        except asyncio.TimeoutError as stall_exc:
                            if time.monotonic() - self._last_data_msg_monotonic >= self.quote_stall_timeout:
                                raise DerivWebSocketError(
                                    f"Quote stall timeout ({self.quote_stall_timeout:.1f}s) without tick/history at {self.endpoint}",
                                    endpoint=self.endpoint,
                                    app_id=self.app_id,
                                    is_retryable=True,
                                ) from stall_exc
                            continue

                        if "__stream_error__" in msg:
                            raise msg["__stream_error__"]

                        tick = msg.get("tick")
                        if not tick:
                            continue
                        sub_id = (msg.get("subscription") or {}).get("id") or tick.get("id")
                        if self._active_sub_id and sub_id and sub_id != self._active_sub_id:
                            continue
                        t_pip = tick.get("pip_size")
                        tick_pip = (
                            int(round(t_pip))
                            if isinstance(t_pip, (int, float)) and math.isfinite(t_pip)
                            else pip_size
                        )
                        tk = build_live_tick(int(tick["epoch"]), float(tick["quote"]), tick_pip)
                        if tk is not None:
                            if store is not None:
                                store.append_tick(tk, source="live")
                            yield ("tick", tk, tick_pip)

                except asyncio.CancelledError:
                    raise
                except DerivWebSocketError as exc:
                    await self._teardown_socket(exc)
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
                        status_code=exc.status_code,
                        close_code=exc.close_code,
                        detail=str(exc),
                        next_retry_sec=delay,
                    )
                    await asyncio.sleep(delay)
                except Exception as exc:
                    status_code, close_code, summary, hint, retryable = classify_ws_exception(
                        exc, self.endpoint, self.app_id
                    )
                    err = DerivWebSocketError(
                        summary,
                        endpoint=self.endpoint,
                        app_id=self.app_id,
                        status_code=status_code,
                        close_code=close_code,
                        hint=hint,
                        is_retryable=retryable,
                    )
                    await self._teardown_socket(err)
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
                        raise err from exc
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
        finally:
            self._stream_queue = None

    async def stream_ticks(self, symbol: str, pip_size: Optional[int] = None) -> AsyncIterator[TickRecord]:
        async for kind, payload_data, _ in self.stream_ticks_with_history(
            symbol,
            history_count=1,
            pip_size=pip_size,
            emit_initial_history=False,
        ):
            if kind == "tick":
                yield payload_data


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
