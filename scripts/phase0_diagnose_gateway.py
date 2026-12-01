#!/usr/bin/env python3
"""
Phase 0 standalone diagnostic script for verifying the Deriv public WebSocket gateway
and capturing handshake behavior of both the new public gateway and legacy v3 endpoint.

This script is intentionally kept separate from the deriv_quant_lab package.
It performs read-only / pricing calls only (no authorize, buy, or sell).
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import websockets
from websockets.exceptions import InvalidStatus

NEW_PUBLIC_URL = "wss://api.derivws.com/trading/v1/options/ws/public"
LEGACY_V3_URL = "wss://ws.derivws.com/websockets/v3?app_id=1089"
LOG_PATH = Path("logs/phase0_gateway_diag.log")


class DiagLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Truncate at start of each diagnostic run
        self.path.write_text("", encoding="utf-8")

    def log(self, event: str, payload: Any) -> None:
        record = {
            "ts": round(time.time(), 6),
            "event": event,
            "payload": payload,
        }
        line = json.dumps(record, ensure_ascii=False)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(f"[{event}] {line[:400]}{'...' if len(line) > 400 else ''}")


def _extract_http_failure(exc: Exception) -> dict[str, Any]:
    if isinstance(exc, InvalidStatus):
        resp = exc.response
        body_bytes = getattr(resp, "body", b"") or b""
        if isinstance(body_bytes, (bytes, bytearray)):
            body_str = body_bytes.decode("utf-8", errors="replace")
        else:
            body_str = str(body_bytes)
        return {
            "error_type": type(exc).__name__,
            "message": str(exc),
            "http_status": getattr(resp, "status_code", None),
            "headers": dict(getattr(resp, "headers", {}) or {}),
            "body": body_str,
        }
    return {
        "error_type": type(exc).__name__,
        "message": str(exc),
        "http_status": getattr(exc, "status_code", None),
        "headers": None,
        "body": None,
    }


async def probe_handshake(url: str, label: str, logger: DiagLogger) -> bool:
    logger.log(f"{label}_handshake_start", {"url": url})
    try:
        async with websockets.connect(url, open_timeout=15) as ws:
            resp = getattr(ws, "response", None)
            logger.log(
                f"{label}_handshake_ok",
                {
                    "url": url,
                    "http_status": getattr(resp, "status_code", None),
                    "headers": dict(getattr(resp, "headers", {}) or {}),
                },
            )
            return True
    except Exception as exc:
        logger.log(f"{label}_handshake_failed", {"url": url, **_extract_http_failure(exc)})
        return False


async def send_and_recv(
    ws: Any,
    logger: DiagLogger,
    label: str,
    request_obj: dict[str, Any],
    timeout: float = 15.0,
) -> dict[str, Any]:
    raw_req = json.dumps(request_obj)
    logger.log(f"send_{label}", request_obj)
    await ws.send(raw_req)
    raw_resp = await asyncio.wait_for(ws.recv(), timeout=timeout)
    parsed = json.loads(raw_resp)
    # Truncate huge active_symbols list only in console print; full raw JSON is saved to log file
    logger.log(f"recv_{label}", parsed)
    return parsed


async def run_new_gateway_checks(logger: DiagLogger) -> None:
    logger.log("new_gateway_connect", {"url": NEW_PUBLIC_URL})
    try:
        async with websockets.connect(NEW_PUBLIC_URL, open_timeout=15, ping_interval=20, ping_timeout=20) as ws:
            resp = getattr(ws, "response", None)
            logger.log(
                "new_gateway_handshake_ok",
                {
                    "url": NEW_PUBLIC_URL,
                    "http_status": getattr(resp, "status_code", None),
                    "headers": dict(getattr(resp, "headers", {}) or {}),
                },
            )

            # 1. ping
            await send_and_recv(ws, logger, "ping", {"ping": 1, "req_id": 1})

            # 2. active_symbols
            await send_and_recv(ws, logger, "active_symbols", {"active_symbols": "brief", "req_id": 2})

            # 3. ticks_history (R_100, end="latest", count=10, style="ticks")
            await send_and_recv(
                ws,
                logger,
                "ticks_history",
                {
                    "ticks_history": "R_100",
                    "end": "latest",
                    "count": 10,
                    "style": "ticks",
                    "req_id": 3,
                },
            )

            # 4. ticks subscription (receive 5 ticks, then forget)
            sub_req = {"ticks": "R_100", "subscribe": 1, "req_id": 4}
            logger.log("send_ticks_subscribe", sub_req)
            await ws.send(json.dumps(sub_req))

            subscription_id: str | None = None
            ticks_received = 0
            while ticks_received < 5:
                raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                msg = json.loads(raw)
                ticks_received += 1
                logger.log(f"recv_tick_{ticks_received}", msg)
                if subscription_id is None:
                    sub = msg.get("subscription") or {}
                    tick_obj = msg.get("tick") or {}
                    subscription_id = sub.get("id") or tick_obj.get("id")
                if "error" in msg:
                    break

            if subscription_id:
                await send_and_recv(
                    ws,
                    logger,
                    "forget",
                    {"forget": subscription_id, "req_id": 5},
                )
            else:
                logger.log("forget_skipped", {"reason": "no subscription id received"})

            # Drain any in-flight tick message briefly before sending proposal, or match by req_id
            proposal_req = {
                "proposal": 1,
                "amount": 1,
                "basis": "stake",
                "contract_type": "DIGITEVEN",
                "currency": "USD",
                "duration": 1,
                "duration_unit": "t",
                "underlying_symbol": "R_100",
                "req_id": 6,
            }
            logger.log("send_proposal", proposal_req)
            await ws.send(json.dumps(proposal_req))
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                msg = json.loads(raw)
                if msg.get("req_id") == 6:
                    logger.log("recv_proposal", msg)
                    break
                else:
                    logger.log("recv_other_while_waiting_proposal", msg)

            # 6. Test ticks_history with subscribe=1 (history + live tick on same subscription)
            hist_sub_req = {
                "ticks_history": "R_100",
                "end": "latest",
                "count": 5,
                "style": "ticks",
                "subscribe": 1,
                "req_id": 7,
            }
            logger.log("send_ticks_history_subscribe", hist_sub_req)
            await ws.send(json.dumps(hist_sub_req))
            hist_sub_id: str | None = None
            seen_history = False
            sub_ticks = 0
            while not (seen_history and sub_ticks >= 2):
                raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                msg = json.loads(raw)
                if "error" in msg:
                    logger.log("recv_ticks_history_subscribe_error", msg)
                    break
                if msg.get("msg_type") == "history":
                    seen_history = True
                    hist_sub_id = (msg.get("subscription") or {}).get("id")
                    logger.log("recv_ticks_history_subscribe_initial", msg)
                elif msg.get("msg_type") == "tick":
                    sub_ticks += 1
                    hist_sub_id = hist_sub_id or (msg.get("subscription") or {}).get("id") or (msg.get("tick") or {}).get("id")
                    logger.log(f"recv_ticks_history_subscribe_tick_{sub_ticks}", msg)
                else:
                    logger.log("recv_ticks_history_subscribe_other", msg)

            if hist_sub_id:
                await send_and_recv(ws, logger, "forget_hist_sub", {"forget": hist_sub_id, "req_id": 8})

            # 7. Probe exact error response shape using an invalid symbol
            err_req = {
                "ticks_history": "INVALID_SYM_XYZ",
                "end": "latest",
                "count": 5,
                "style": "ticks",
                "req_id": 9,
            }
            logger.log("send_error_probe", err_req)
            await ws.send(json.dumps(err_req))
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                msg = json.loads(raw)
                if msg.get("req_id") == 9:
                    logger.log("recv_error_probe", msg)
                    break

    except Exception as exc:
        logger.log("new_gateway_error", _extract_http_failure(exc))


async def main() -> None:
    logger = DiagLogger(LOG_PATH)
    await probe_handshake(LEGACY_V3_URL, "legacy_v3", logger)
    await run_new_gateway_checks(logger)
    print(f"\nFull raw log written to {LOG_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
