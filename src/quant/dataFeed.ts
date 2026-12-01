import {
  ContractFamily,
  ContractSide,
  ContractSpec,
  DEFAULT_PIP_SIZES,
  ProposalQuote,
  TickRecord,
  breakEvenProb,
  extractLastDigit,
  formatQuoteFixed,
  normalizeTicks,
} from './contracts';

export const PUBLIC_DERIV_WS_ENDPOINT = 'wss://api.derivws.com/trading/v1/options/ws/public';
export const DEFAULT_DERIV_WS_ENDPOINT = PUBLIC_DERIV_WS_ENDPOINT;
export const LEGACY_DERIV_WS_ENDPOINT = 'wss://ws.derivws.com/websockets/v3';
export const FALLBACK_DERIV_WS_ENDPOINT = 'wss://ws.binaryws.com/websockets/v3';

export const DERIV_WS_ENDPOINTS = [
  {
    value: PUBLIC_DERIV_WS_ENDPOINT,
    label: 'Public Gateway (wss://api.derivws.com/trading/v1/options/ws/public)',
  },
  {
    value: LEGACY_DERIV_WS_ENDPOINT,
    label: 'Legacy v3 (wss://ws.derivws.com/websockets/v3)',
  },
  {
    value: FALLBACK_DERIV_WS_ENDPOINT,
    label: 'Legacy Fallback (wss://ws.binaryws.com/websockets/v3)',
  },
] as const;

export type WsConnectionPhase = 'IDLE' | 'CONNECTING' | 'RECONNECTING' | 'CONNECTED' | 'ERROR';

export interface WsConnectionState {
  phase: WsConnectionPhase;
  label: string;
  attempt: number;
  maxAttempts: number;
  endpoint: string;
  appId: string;
  url: string;
  nextRetryMs?: number;
  lastCloseCode?: number;
  lastCloseReason?: string;
  lastError?: string;
  handshakeHint?: string;
}

export interface DerivWsClientOptions {
  maxRetries?: number;
  maxReconnectAttempts?: number;
  baseBackoffMs?: number;
  maxBackoffMs?: number;
  jitterRatio?: number;
  requestTimeoutMs?: number;
  quoteStallTimeoutMs?: number;
  keepaliveIntervalMs?: number;
  paginationDelayMs?: number;
  wsFactory?: (url: string) => WebSocket;
  onStateChange?: (state: WsConnectionState) => void;
}

export interface DerivWsErrorDetails {
  endpoint: string;
  appId: string;
  url: string;
  closeCode?: number;
  closeReason?: string;
  wasClean?: boolean;
  handshakeHint?: string;
  attempts?: number;
  maxAttempts?: number;
  isRetryable?: boolean;
}

export class DerivWsError extends Error {
  readonly endpoint: string;
  readonly appId: string;
  readonly url: string;
  readonly closeCode?: number;
  readonly closeReason?: string;
  readonly wasClean?: boolean;
  readonly handshakeHint?: string;
  readonly attempts?: number;
  readonly maxAttempts?: number;
  readonly isRetryable: boolean;

  constructor(message: string, details: DerivWsErrorDetails) {
    super(message);
    this.name = 'DerivWsError';
    this.endpoint = details.endpoint;
    this.appId = details.appId;
    this.url = details.url;
    this.closeCode = details.closeCode;
    this.closeReason = details.closeReason;
    this.wasClean = details.wasClean;
    this.handshakeHint = details.handshakeHint;
    this.attempts = details.attempts;
    this.maxAttempts = details.maxAttempts;
    this.isRetryable = details.isRetryable ?? true;
  }
}

export function isLegacyV3Endpoint(endpoint: string): boolean {
  try {
    const parsed = new URL((endpoint || '').trim() || DEFAULT_DERIV_WS_ENDPOINT);
    return parsed.pathname.includes('/websockets/v3');
  } catch {
    return false;
  }
}

export function buildDerivWsUrl(
  endpoint: string = DEFAULT_DERIV_WS_ENDPOINT,
  appId: string = '1089'
): { url: string; endpoint: string; appId: string } {
  const cleanAppId = (appId || '').trim() || '1089';
  const rawEndpoint = (endpoint || '').trim() || DEFAULT_DERIV_WS_ENDPOINT;

  let parsed: URL;
  try {
    parsed = new URL(rawEndpoint);
  } catch {
    throw new Error(`Invalid WebSocket endpoint URL "${rawEndpoint}". Expected wss://...`);
  }

  if (parsed.protocol !== 'wss:' && parsed.protocol !== 'ws:') {
    throw new Error(`Unsupported WebSocket protocol "${parsed.protocol}" in "${rawEndpoint}". Use wss:// or ws://.`);
  }

  const legacy = parsed.pathname.includes('/websockets/v3');
  if (legacy) {
    parsed.searchParams.set('app_id', cleanAppId);
  } else {
    parsed.searchParams.delete('app_id');
  }

  const normalizedEndpoint = `${parsed.origin}${parsed.pathname}`.replace(/\/+$/, '') || parsed.origin;
  return {
    url: parsed.toString(),
    endpoint: normalizedEndpoint,
    appId: legacy ? cleanAppId : '',
  };
}

export function computeBackoffDelayMs(
  attempt: number,
  baseBackoffMs = 800,
  maxBackoffMs = 15000,
  jitterRatio = 0.25,
  rng: () => number = Math.random
): number {
  const safeAttempt = Math.max(0, attempt);
  const exp = Math.min(maxBackoffMs, baseBackoffMs * Math.pow(2, safeAttempt));
  const jitter = (rng() * 2 - 1) * jitterRatio * exp;
  return Math.round(Math.max(200, Math.min(maxBackoffMs, exp + jitter)));
}

export function describeWsCloseDiagnostic(
  closeCode?: number,
  closeReason?: string,
  sawError = false,
  endpoint = DEFAULT_DERIV_WS_ENDPOINT,
  appId = ''
): { summary: string; hint: string } {
  const reasonSuffix = closeReason ? ` (${closeReason})` : '';
  const appTag = appId ? ` [app_id=${appId}]` : '';
  if (closeCode === 1006 || (closeCode === undefined && sawError)) {
    return {
      summary: `WebSocket handshake/transport failed (close code ${closeCode ?? 1006}${reasonSuffix}) at ${endpoint}${appTag}.`,
      hint: isLegacyV3Endpoint(endpoint)
        ? 'Legacy v3 endpoint may fail with upstream HTTP 520 (masked as 1006). Switch to the primary public gateway wss://api.derivws.com/trading/v1/options/ws/public or verify your Deriv app_id.'
        : 'Handshake or transport failed (close code 1006). Check network connectivity or retry.',
    };
  }
  if (closeCode === 1008 || closeCode === 1002 || closeCode === 1003) {
    return {
      summary: `WebSocket rejected by endpoint (close code ${closeCode}${reasonSuffix}) at ${endpoint}${appTag}.`,
      hint: isLegacyV3Endpoint(endpoint)
        ? 'Verify that the legacy /websockets/v3 path and Deriv app_id are valid.'
        : 'Verify that the WebSocket gateway URL is valid.',
    };
  }
  if (closeCode === 1011 || closeCode === 1012 || closeCode === 1013) {
    return {
      summary: `Upstream server error/overload (close code ${closeCode}${reasonSuffix}) at ${endpoint}${appTag}.`,
      hint: 'Transient Deriv upstream issue; retrying with backoff.',
    };
  }
  if (closeCode !== undefined) {
    return {
      summary: `WebSocket closed (code ${closeCode}${reasonSuffix}) at ${endpoint}${appTag}.`,
      hint: 'Check network stability, endpoint host, or retry connection.',
    };
  }
  return {
    summary: `WebSocket connection failed at ${endpoint}${appTag}.`,
    hint: 'Verify network connectivity and endpoint URL.',
  };
}

function sleepWithAbort(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException('Aborted', 'AbortError'));
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException('Aborted', 'AbortError'));
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

export function getSimulatedPayout(spec: ContractSpec): number {
  switch (spec.side) {
    case ContractSide.OVER:
      return Number(((1.0 / Math.max(0.05, (9 - spec.barrier) / 10.0)) * 0.955).toFixed(4));
    case ContractSide.UNDER:
      return Number(((1.0 / Math.max(0.05, spec.barrier / 10.0)) * 0.955).toFixed(4));
    case ContractSide.EVEN:
    case ContractSide.ODD:
    case ContractSide.RISE:
    case ContractSide.FALL:
      return 1.953;
    case ContractSide.MATCH:
      return 9.09;
    case ContractSide.DIFF:
      return 1.098;
  }
}

export interface ActiveSymbolInfo {
  symbol: string;
  displayName: string;
  pipSize: number;
  market: string;
  exchangeIsOpen: boolean;
  isTradingSuspended: boolean;
}

interface PendingRequest {
  reqId: number;
  resolve: (msg: Record<string, unknown>) => void;
  reject: (err: Error) => void;
  timer: ReturnType<typeof setTimeout> | null;
}

interface StreamSession {
  symbol: string;
  historyCount: number;
  pipSize: number;
  emitInitialHistory: boolean;
  onHistory?: (ticks: TickRecord[], pipSize: number) => void;
  onTick: (tick: TickRecord) => void;
  onError: (err: Error) => void;
  onOpen?: () => void;
  onStateChange?: (state: WsConnectionState) => void;
  closed: boolean;
  subscriptionId: string | null;
  activeReqId: number | null;
  lastDeliveredEpoch: number | null;
  lastDeliveredQuote: number | null;
  consecutiveFailures: number;
  reconnectTimer: ReturnType<typeof setTimeout> | null;
  stallTimer: ReturnType<typeof setTimeout> | null;
  bufferingLiveTicks: boolean;
  bufferedLiveTicks: Array<{ epoch: number; quote: number; pipSize: number }>;
  abortController: AbortController;
}

function pipStepToDecimalPlaces(pipStep: number): number {
  if (!Number.isFinite(pipStep) || pipStep <= 0) return 2;
  if (pipStep >= 1) return 0;
  return Math.max(0, Math.round(-Math.log10(pipStep)));
}

export class DerivWebSocketClient {
  readonly url: string;
  readonly endpoint: string;
  readonly appId: string;
  readonly isLegacy: boolean;
  private readonly options: Required<
    Omit<DerivWsClientOptions, 'onStateChange' | 'wsFactory'>
  > & {
    onStateChange?: (state: WsConnectionState) => void;
    wsFactory: (url: string) => WebSocket;
  };

  private reqCounter = 0;
  private ws: WebSocket | null = null;
  private openPromise: Promise<WebSocket> | null = null;
  private keepaliveTimer: ReturnType<typeof setInterval> | null = null;
  private intentionallyClosed = false;
  private pendingRequests = new Map<number, PendingRequest>();
  private activeSymbolsMap: Map<string, ActiveSymbolInfo> | null = null;
  private activeStream: StreamSession | null = null;

  constructor(
    appId = '1089',
    endpoint: string = DEFAULT_DERIV_WS_ENDPOINT,
    options: DerivWsClientOptions = {}
  ) {
    const normalized = buildDerivWsUrl(endpoint, appId);
    this.url = normalized.url;
    this.endpoint = normalized.endpoint;
    this.appId = normalized.appId;
    this.isLegacy = isLegacyV3Endpoint(normalized.endpoint);
    this.options = {
      maxRetries: options.maxRetries ?? 3,
      maxReconnectAttempts: options.maxReconnectAttempts ?? 5,
      baseBackoffMs: options.baseBackoffMs ?? 800,
      maxBackoffMs: options.maxBackoffMs ?? 15000,
      jitterRatio: options.jitterRatio ?? 0.25,
      requestTimeoutMs: options.requestTimeoutMs ?? 12000,
      quoteStallTimeoutMs: options.quoteStallTimeoutMs ?? 20000,
      keepaliveIntervalMs: options.keepaliveIntervalMs ?? 15000,
      paginationDelayMs: options.paginationDelayMs ?? 250,
      wsFactory: options.wsFactory ?? ((url: string) => new WebSocket(url)),
      onStateChange: options.onStateChange,
    };
  }

  private emitState(
    overrideCb: ((state: WsConnectionState) => void) | undefined,
    state: Omit<WsConnectionState, 'endpoint' | 'appId' | 'url'>
  ): void {
    const full: WsConnectionState = {
      ...state,
      endpoint: this.endpoint,
      appId: this.appId,
      url: this.url,
    };
    overrideCb?.(full);
    this.options.onStateChange?.(full);
  }

  private nextReqId(): number {
    this.reqCounter += 1;
    return this.reqCounter;
  }

  private clearKeepalive(): void {
    if (this.keepaliveTimer !== null) {
      clearInterval(this.keepaliveTimer);
      this.keepaliveTimer = null;
    }
  }

  private startKeepalive(socket: WebSocket): void {
    this.clearKeepalive();
    this.keepaliveTimer = setInterval(() => {
      if (this.intentionallyClosed || this.ws !== socket || socket.readyState !== WebSocket.OPEN) {
        return;
      }
      try {
        const reqId = this.nextReqId();
        socket.send(JSON.stringify({ ping: 1, req_id: reqId }));
      } catch {
        // Socket closure will reject pending requests and trigger reconnect if streaming
      }
    }, this.options.keepaliveIntervalMs);
  }

  private rejectAllPending(err: Error): void {
    for (const [reqId, pending] of this.pendingRequests.entries()) {
      if (pending.timer !== null) {
        clearTimeout(pending.timer);
      }
      this.pendingRequests.delete(reqId);
      pending.reject(err);
    }
  }

  private clearStreamTimers(stream: StreamSession): void {
    if (stream.stallTimer !== null) {
      clearTimeout(stream.stallTimer);
      stream.stallTimer = null;
    }
    if (stream.reconnectTimer !== null) {
      clearTimeout(stream.reconnectTimer);
      stream.reconnectTimer = null;
    }
  }

  private armStallWatchdog(stream: StreamSession, socket: WebSocket): void {
    if (stream.closed) return;
    if (stream.stallTimer !== null) {
      clearTimeout(stream.stallTimer);
    }
    stream.stallTimer = setTimeout(() => {
      if (stream.closed || this.ws !== socket) return;
      console.warn(
        `[DerivWS] Quote stall timeout (${this.options.quoteStallTimeoutMs}ms) without tick/history; closing socket to reconnect.`
      );
      try {
        socket.close(4000, 'quote stall timeout');
      } catch {
        // ignore close failure
      }
    }, this.options.quoteStallTimeoutMs);
  }

  private ensureSocket(
    signal?: AbortSignal,
    onStateChange?: (state: WsConnectionState) => void
  ): Promise<WebSocket> {
    if (this.intentionallyClosed) {
      return Promise.reject(
        new DerivWsError('WebSocket client is closed', {
          endpoint: this.endpoint,
          appId: this.appId,
          url: this.url,
          isRetryable: false,
        })
      );
    }
    if (signal?.aborted) {
      return Promise.reject(new DOMException('Aborted', 'AbortError'));
    }
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      return Promise.resolve(this.ws);
    }
    if (this.openPromise) {
      return this.openPromise;
    }

    const promise = new Promise<WebSocket>((resolve, reject) => {
      const ws = this.options.wsFactory(this.url);
      this.ws = ws;
      let settled = false;
      let sawError = false;
      let errorGraceTimer: ReturnType<typeof setTimeout> | null = null;
      let handshakeTimer: ReturnType<typeof setTimeout> | null = null;

      const clearHandshakeTimers = () => {
        if (errorGraceTimer !== null) {
          clearTimeout(errorGraceTimer);
          errorGraceTimer = null;
        }
        if (handshakeTimer !== null) {
          clearTimeout(handshakeTimer);
          handshakeTimer = null;
        }
        signal?.removeEventListener('abort', onAbort);
      };

      const failSocket = (err: DerivWsError, closeCode?: number, closeReason?: string) => {
        clearHandshakeTimers();
        this.clearKeepalive();
        if (this.ws === ws) {
          this.ws = null;
        }
        if (this.openPromise === promise) {
          this.openPromise = null;
        }

        // Reject all in-flight pending requests immediately so retries never hang
        this.rejectAllPending(err);

        if (!settled) {
          settled = true;
          reject(err);
        }

        if (this.activeStream && !this.activeStream.closed && !this.intentionallyClosed) {
          this.scheduleStreamReconnect(this.activeStream, closeCode, closeReason, sawError, err);
        }
      };

      const onAbort = () => {
        if (!settled) {
          settled = true;
          clearHandshakeTimers();
          if (this.ws === ws) {
            this.ws = null;
          }
          if (this.openPromise === promise) {
            this.openPromise = null;
          }
          try {
            ws.close(1000, 'aborted');
          } catch {
            // ignore
          }
          reject(new DOMException('Aborted', 'AbortError'));
        }
      };
      signal?.addEventListener('abort', onAbort, { once: true });

      handshakeTimer = setTimeout(() => {
        if (settled) return;
        try {
          ws.close(4000, 'handshake timeout');
        } catch {
          // ignore
        }
        failSocket(
          new DerivWsError(
            `Deriv WebSocket handshake timed out after ${this.options.requestTimeoutMs}ms at ${this.endpoint}`,
            {
              endpoint: this.endpoint,
              appId: this.appId,
              url: this.url,
              handshakeHint:
                'Handshake exceeded timeout. Upstream may be dropping frames or unreachable.',
              isRetryable: true,
            }
          )
        );
      }, this.options.requestTimeoutMs);

      ws.onopen = () => {
        if (this.intentionallyClosed || signal?.aborted) {
          try {
            ws.close(1000, 'closed before open');
          } catch {
            // ignore
          }
          return;
        }
        clearHandshakeTimers();
        settled = true;
        this.openPromise = null;
        this.startKeepalive(ws);
        this.emitState(onStateChange, {
          phase: 'CONNECTED',
          label: 'CONNECTED',
          attempt: 1,
          maxAttempts: Math.max(1, this.options.maxRetries + 1),
        });
        resolve(ws);
      };

      ws.onmessage = (event) => {
        this.handleRawMessage(String(event.data), ws);
      };

      ws.onerror = () => {
        sawError = true;
        if (errorGraceTimer === null && !this.intentionallyClosed) {
          errorGraceTimer = setTimeout(() => {
            if (this.ws !== ws && settled) return;
            const diag = describeWsCloseDiagnostic(1006, '', true, this.endpoint, this.appId);
            failSocket(
              new DerivWsError(diag.summary, {
                endpoint: this.endpoint,
                appId: this.appId,
                url: this.url,
                closeCode: 1006,
                wasClean: false,
                handshakeHint: diag.hint,
                isRetryable: true,
              }),
              1006,
              ''
            );
          }, 250);
        }
      };

      ws.onclose = (event) => {
        if (this.intentionallyClosed) {
          clearHandshakeTimers();
          this.clearKeepalive();
          if (this.ws === ws) this.ws = null;
          if (this.openPromise === promise) this.openPromise = null;
          this.rejectAllPending(
            new DerivWsError('WebSocket closed by client', {
              endpoint: this.endpoint,
              appId: this.appId,
              url: this.url,
              closeCode: event.code,
              closeReason: event.reason || undefined,
              wasClean: event.wasClean,
              isRetryable: false,
            })
          );
          if (!settled) {
            settled = true;
            reject(new DOMException('Aborted', 'AbortError'));
          }
          return;
        }
        const diag = describeWsCloseDiagnostic(
          event.code,
          event.reason,
          sawError,
          this.endpoint,
          this.appId
        );
        failSocket(
          new DerivWsError(diag.summary, {
            endpoint: this.endpoint,
            appId: this.appId,
            url: this.url,
            closeCode: event.code,
            closeReason: event.reason || undefined,
            wasClean: event.wasClean,
            handshakeHint: diag.hint,
            isRetryable: event.code !== 1008,
          }),
          event.code,
          event.reason
        );
      };
    });

    this.openPromise = promise;
    return promise;
  }

  private handleRawMessage(rawData: string, socket: WebSocket): void {
    let msg: Record<string, unknown>;
    try {
      msg = JSON.parse(rawData) as Record<string, unknown>;
    } catch (err) {
      console.warn('[DerivWS] Failed to parse incoming WebSocket JSON frame:', err);
      return;
    }

    const reqId = typeof msg.req_id === 'number' ? msg.req_id : undefined;
    const msgType = typeof msg.msg_type === 'string' ? msg.msg_type : undefined;

    // 1. Explicit error routing
    if (msg.error || msgType === 'error') {
      const errObj = (msg.error || {}) as { code?: string; message?: string };
      const code = String(errObj.code || 'DerivError');
      const message = String(errObj.message || 'API error');
      const retryable = code === 'RateLimit' || code === 'Busy';
      const err = new DerivWsError(`[${code}] ${message}`, {
        endpoint: this.endpoint,
        appId: this.appId,
        url: this.url,
        handshakeHint:
          code === 'InvalidAppID'
            ? 'The configured Deriv app_id was rejected. Enter a valid registered Deriv app_id.'
            : undefined,
        isRetryable: retryable,
      });

      if (reqId !== undefined && this.pendingRequests.has(reqId)) {
        const pending = this.pendingRequests.get(reqId)!;
        if (pending.timer !== null) clearTimeout(pending.timer);
        this.pendingRequests.delete(reqId);
        pending.reject(err);
        return;
      }

      if (this.activeStream && !this.activeStream.closed && (reqId === undefined || reqId === this.activeStream.activeReqId)) {
        this.scheduleStreamReconnect(this.activeStream, undefined, message, false, err);
        return;
      }

      console.warn('[DerivWS] Unmatched error frame:', msg);
      return;
    }

    // 2. Explicit routing on msg_type
    switch (msgType) {
      case 'ping':
      case 'pong': {
        // Keepalive pong MUST NOT reset the tick/history stall watchdog.
        if (reqId !== undefined && this.pendingRequests.has(reqId)) {
          const pending = this.pendingRequests.get(reqId)!;
          if (pending.timer !== null) clearTimeout(pending.timer);
          this.pendingRequests.delete(reqId);
          pending.resolve(msg);
        }
        return;
      }

      case 'active_symbols':
      case 'proposal':
      case 'forget': {
        if (reqId !== undefined && this.pendingRequests.has(reqId)) {
          const pending = this.pendingRequests.get(reqId)!;
          if (pending.timer !== null) clearTimeout(pending.timer);
          this.pendingRequests.delete(reqId);
          pending.resolve(msg);
        } else {
          console.warn(`[DerivWS] Unmatched ${msgType} response (req_id=${String(reqId)})`);
        }
        return;
      }

      case 'history': {
        if (this.activeStream && !this.activeStream.closed && this.ws === socket) {
          this.armStallWatchdog(this.activeStream, socket);
        }
        if (reqId !== undefined && this.pendingRequests.has(reqId)) {
          const pending = this.pendingRequests.get(reqId)!;
          if (pending.timer !== null) clearTimeout(pending.timer);
          this.pendingRequests.delete(reqId);
          pending.resolve(msg);
        } else {
          console.warn(`[DerivWS] Unmatched history response (req_id=${String(reqId)})`);
        }
        return;
      }

      case 'tick': {
        if (this.activeStream && !this.activeStream.closed && this.ws === socket) {
          this.armStallWatchdog(this.activeStream, socket);
          this.handleStreamTick(this.activeStream, msg);
          return;
        }
        if (reqId !== undefined && this.pendingRequests.has(reqId)) {
          const pending = this.pendingRequests.get(reqId)!;
          if (pending.timer !== null) clearTimeout(pending.timer);
          this.pendingRequests.delete(reqId);
          pending.resolve(msg);
          return;
        }
        console.warn(`[DerivWS] Received tick with no active stream (req_id=${String(reqId)})`);
        return;
      }

      default: {
        console.warn(`[DerivWS] Unknown msg_type "${String(msgType)}" received:`, msg);
        if (reqId !== undefined && this.pendingRequests.has(reqId)) {
          const pending = this.pendingRequests.get(reqId)!;
          if (pending.timer !== null) clearTimeout(pending.timer);
          this.pendingRequests.delete(reqId);
          pending.resolve(msg);
        }
      }
    }
  }

  private async sendOnSharedSocket(
    payload: Record<string, unknown>,
    timeoutMs: number,
    signal?: AbortSignal,
    onStateChange?: (state: WsConnectionState) => void
  ): Promise<Record<string, unknown>> {
    const ws = await this.ensureSocket(signal, onStateChange);
    if (signal?.aborted) {
      throw new DOMException('Aborted', 'AbortError');
    }

    const reqId = this.nextReqId();
    return new Promise<Record<string, unknown>>((resolve, reject) => {
      let settled = false;

      const cleanup = () => {
        signal?.removeEventListener('abort', onAbort);
        const entry = this.pendingRequests.get(reqId);
        if (entry?.timer !== null && entry?.timer !== undefined) {
          clearTimeout(entry.timer);
        }
        this.pendingRequests.delete(reqId);
      };

      const onAbort = () => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(new DOMException('Aborted', 'AbortError'));
      };
      signal?.addEventListener('abort', onAbort, { once: true });

      const timer = setTimeout(() => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(
          new DerivWsError(
            `Deriv WebSocket request timed out after ${timeoutMs}ms at ${this.endpoint}`,
            {
              endpoint: this.endpoint,
              appId: this.appId,
              url: this.url,
              handshakeHint: 'Request timed out on multiplexed WebSocket session.',
              isRetryable: true,
            }
          )
        );
      }, timeoutMs);

      this.pendingRequests.set(reqId, {
        reqId,
        timer,
        resolve: (msg) => {
          if (settled) return;
          settled = true;
          cleanup();
          resolve(msg);
        },
        reject: (err) => {
          if (settled) return;
          settled = true;
          cleanup();
          reject(err);
        },
      });

      try {
        ws.send(JSON.stringify({ ...payload, req_id: reqId }));
      } catch (err) {
        if (settled) return;
        settled = true;
        cleanup();
        reject(
          new DerivWsError(
            `Failed to send WebSocket frame: ${err instanceof Error ? err.message : String(err)}`,
            {
              endpoint: this.endpoint,
              appId: this.appId,
              url: this.url,
              isRetryable: true,
            }
          )
        );
      }
    });
  }

  private async request(
    payload: Record<string, unknown>,
    timeoutMs = this.options.requestTimeoutMs,
    signal?: AbortSignal,
    onStateChange?: (state: WsConnectionState) => void
  ): Promise<Record<string, unknown>> {
    const maxAttempts = Math.max(1, this.options.maxRetries + 1);
    let lastError: DerivWsError | Error | null = null;

    for (let attempt = 0; attempt < maxAttempts; attempt++) {
      if (signal?.aborted) {
        throw new DOMException('Aborted', 'AbortError');
      }

      if (attempt === 0 && (!this.ws || this.ws.readyState !== WebSocket.OPEN)) {
        this.emitState(onStateChange, {
          phase: 'CONNECTING',
          label: 'CONNECTING',
          attempt: 1,
          maxAttempts,
        });
      }

      try {
        return await this.sendOnSharedSocket(payload, timeoutMs, signal, onStateChange);
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') {
          throw err;
        }
        const derivErr =
          err instanceof DerivWsError
            ? err
            : new DerivWsError(err instanceof Error ? err.message : String(err), {
                endpoint: this.endpoint,
                appId: this.appId,
                url: this.url,
                isRetryable: true,
              });
        lastError = derivErr;

        const hasNextAttempt = attempt + 1 < maxAttempts && derivErr.isRetryable;
        if (!hasNextAttempt) {
          const finalErr = new DerivWsError(derivErr.message, {
            endpoint: this.endpoint,
            appId: this.appId,
            url: this.url,
            closeCode: derivErr.closeCode,
            closeReason: derivErr.closeReason,
            wasClean: derivErr.wasClean,
            handshakeHint: derivErr.handshakeHint,
            attempts: attempt + 1,
            maxAttempts,
            isRetryable: derivErr.isRetryable,
          });
          this.emitState(onStateChange, {
            phase: 'ERROR',
            label: 'ERROR',
            attempt: attempt + 1,
            maxAttempts,
            lastCloseCode: finalErr.closeCode,
            lastCloseReason: finalErr.closeReason,
            lastError: finalErr.message,
            handshakeHint: finalErr.handshakeHint,
          });
          throw finalErr;
        }

        const delayMs = computeBackoffDelayMs(
          attempt,
          this.options.baseBackoffMs,
          this.options.maxBackoffMs,
          this.options.jitterRatio
        );
        const nextRetryNum = attempt + 1;
        this.emitState(onStateChange, {
          phase: 'RECONNECTING',
          label: `RECONNECTING (attempt ${nextRetryNum}/${maxAttempts - 1})`,
          attempt: nextRetryNum,
          maxAttempts: maxAttempts - 1,
          nextRetryMs: delayMs,
          lastCloseCode: derivErr.closeCode,
          lastCloseReason: derivErr.closeReason,
          lastError: derivErr.message,
          handshakeHint: derivErr.handshakeHint,
        });
        await sleepWithAbort(delayMs, signal);
      }
    }

    throw lastError ?? new Error('Deriv WebSocket request failed');
  }

  async ping(
    signal?: AbortSignal,
    onStateChange?: (state: WsConnectionState) => void
  ): Promise<{ latencyMs: number; pong: string }> {
    const start = performance.now();
    const msg = await this.request({ ping: 1 }, this.options.requestTimeoutMs, signal, onStateChange);
    return {
      latencyMs: Math.round((performance.now() - start) * 10) / 10,
      pong: String(msg.ping ?? 'pong'),
    };
  }

  async fetchActiveSymbols(
    signal?: AbortSignal,
    onStateChange?: (state: WsConnectionState) => void
  ): Promise<ActiveSymbolInfo[]> {
    const payload: Record<string, unknown> = this.isLegacy
      ? { active_symbols: 'brief', product_type: 'basic' }
      : { active_symbols: 'brief' };
    const msg = await this.request(payload, this.options.requestTimeoutMs, signal, onStateChange);
    const rawList = Array.isArray(msg.active_symbols) ? msg.active_symbols : [];
    const parsed: ActiveSymbolInfo[] = [];
    const map = new Map<string, ActiveSymbolInfo>();

    for (const entry of rawList) {
      const item = entry as Record<string, unknown>;
      const sym = String(item.underlying_symbol ?? item.symbol ?? '').trim();
      if (!sym) continue;
      const pipRaw = Number(item.pip_size ?? item.pip ?? 0.01);
      const pipPlaces = pipStepToDecimalPlaces(pipRaw);
      const info: ActiveSymbolInfo = {
        symbol: sym,
        displayName: String(item.underlying_symbol_name ?? item.display_name ?? sym),
        pipSize: pipPlaces,
        market: String(item.market ?? ''),
        exchangeIsOpen: Number(item.exchange_is_open ?? 1) === 1,
        isTradingSuspended: Number(item.is_trading_suspended ?? 0) === 1,
      };
      parsed.push(info);
      map.set(sym, info);
    }

    this.activeSymbolsMap = map;
    return parsed;
  }

  async fetchPipSize(
    symbol: string,
    signal?: AbortSignal,
    onStateChange?: (state: WsConnectionState) => void
  ): Promise<number> {
    if (this.activeSymbolsMap?.has(symbol)) {
      return this.activeSymbolsMap.get(symbol)!.pipSize;
    }
    try {
      await this.fetchActiveSymbols(signal, onStateChange);
      if (this.activeSymbolsMap?.has(symbol)) {
        return this.activeSymbolsMap.get(symbol)!.pipSize;
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        throw err;
      }
      console.warn(`[DerivWS] active_symbols lookup failed for ${symbol}; checking fallback pip_size table.`, err);
    }

    const fallback = DEFAULT_PIP_SIZES[symbol];
    if (fallback !== undefined) {
      console.warn(
        `[DerivWS] Using hardcoded DEFAULT_PIP_SIZES[${symbol}]=${fallback} as last resort (not resolved from active_symbols).`
      );
      return fallback;
    }

    console.warn(`[DerivWS] Symbol "${symbol}" not found in active_symbols or DEFAULT_PIP_SIZES; defaulting pip_size=2.`);
    return 2;
  }

  async fetchTicksHistory(
    symbol: string,
    count = 1500,
    signal?: AbortSignal,
    onStateChange?: (state: WsConnectionState) => void
  ): Promise<{ ticks: TickRecord[]; pipSize: number }> {
    let pipSize = await this.fetchPipSize(symbol, signal, onStateChange);
    const collectedEpochs: number[] = [];
    const collectedQuotes: number[] = [];
    let cursor: string | number = 'latest';
    let remaining = count;

    while (remaining > 0) {
      const batchCount = Math.min(remaining, 1500);
      const msg = await this.request(
        {
          ticks_history: symbol,
          adjust_start_time: 1,
          count: batchCount,
          end: String(cursor),
          style: 'ticks',
        },
        this.options.requestTimeoutMs,
        signal,
        onStateChange
      );

      if (typeof msg.pip_size === 'number' && Number.isFinite(msg.pip_size)) {
        pipSize = Math.round(msg.pip_size);
      }

      const history = (msg.history || {}) as { prices?: number[]; times?: number[] };
      const prices = history.prices || [];
      const times = history.times || [];
      if (prices.length === 0 || times.length === 0) break;

      const pairs: Array<[number, number]> = [];
      for (let i = 0; i < times.length; i++) {
        pairs.push([Number(times[i]), Number(prices[i])]);
      }
      pairs.sort((a, b) => a[0] - b[0]);

      const earliest = collectedEpochs.length > 0 ? collectedEpochs[0] : Infinity;
      const filtered = pairs.filter(([t]) => t < earliest);
      if (filtered.length === 0) break;

      const newEpochs = filtered.map(([t]) => t);
      const newQuotes = filtered.map(([, q]) => q);
      collectedEpochs.unshift(...newEpochs);
      collectedQuotes.unshift(...newQuotes);
      remaining -= filtered.length;
      cursor = collectedEpochs[0] - 1;

      if (remaining > 0 && this.options.paginationDelayMs > 0) {
        await sleepWithAbort(this.options.paginationDelayMs, signal);
      }
    }

    const start = Math.max(0, collectedEpochs.length - count);
    return {
      ticks: normalizeTicks(collectedEpochs.slice(start), collectedQuotes.slice(start), pipSize),
      pipSize,
    };
  }

  async fetchProposal(
    spec: ContractSpec,
    stake = 1.0,
    signal?: AbortSignal,
    onStateChange?: (state: WsConnectionState) => void
  ): Promise<ProposalQuote> {
    const payload: Record<string, unknown> = {
      proposal: 1,
      amount: stake,
      basis: 'stake',
      contract_type: spec.side,
      currency: 'USD',
      duration: 1,
      duration_unit: 't',
      ...(this.isLegacy ? { symbol: spec.symbol } : { underlying_symbol: spec.symbol }),
    };
    if (spec.family === ContractFamily.OVER_UNDER) {
      payload.barrier = String(spec.barrier);
    } else if (spec.family === ContractFamily.MATCHES_DIFFERS) {
      payload.barrier = String(spec.targetDigit);
    }

    const msg = await this.request(payload, this.options.requestTimeoutMs, signal, onStateChange);
    const prop = msg.proposal as { payout: number; ask_price: number; date_start?: number; spot_time?: number } | undefined;
    if (!prop) {
      throw new DerivWsError('Missing proposal object in Deriv response', {
        endpoint: this.endpoint,
        appId: this.appId,
        url: this.url,
        isRetryable: false,
      });
    }
    const askPrice = Number(prop.ask_price);
    const unitPayout = askPrice > 0 ? Number(prop.payout) / askPrice : Number(prop.payout) / stake;
    return {
      contractType: spec.side,
      symbol: spec.symbol,
      stake: askPrice,
      payout: unitPayout,
      askPrice,
      breakEvenP: breakEvenProb(unitPayout),
      timestamp: Number(prop.date_start || prop.spot_time || Math.floor(Date.now() / 1000)),
      isSimulated: false,
    };
  }

  private emitNormalizedLiveTick(stream: StreamSession, epoch: number, quote: number, pipSize: number): void {
    if (stream.closed) return;
    if (stream.lastDeliveredEpoch !== null && epoch <= stream.lastDeliveredEpoch) {
      return;
    }

    let delta = 0;
    let direction: -1 | 0 | 1 = 0;
    if (stream.lastDeliveredQuote !== null) {
      const factor = Math.pow(10, pipSize + 2);
      delta = Math.round((quote - stream.lastDeliveredQuote) * factor) / factor;
      direction = delta > 0 ? 1 : delta < 0 ? -1 : 0;
    }
    stream.lastDeliveredEpoch = epoch;
    stream.lastDeliveredQuote = quote;
    stream.pipSize = pipSize;

    stream.onTick({
      epoch,
      quote,
      pipSize,
      lastDigit: extractLastDigit(quote, pipSize),
      delta,
      direction,
    });
  }

  private handleStreamTick(stream: StreamSession, msg: Record<string, unknown>): void {
    const tickObj = msg.tick as { quote?: number; epoch?: number; pip_size?: number; id?: string } | undefined;
    if (!tickObj) return;

    const subObj = msg.subscription as { id?: string } | undefined;
    const msgSubId = subObj?.id ?? tickObj.id;
    if (stream.subscriptionId && msgSubId && msgSubId !== stream.subscriptionId) {
      return;
    }
    if (!stream.subscriptionId && msgSubId) {
      stream.subscriptionId = msgSubId;
    }

    const pipSize =
      typeof tickObj.pip_size === 'number' && Number.isFinite(tickObj.pip_size)
        ? Math.round(tickObj.pip_size)
        : stream.pipSize;
    const epoch = Number(tickObj.epoch);
    const quote = Number(tickObj.quote);

    if (stream.bufferingLiveTicks) {
      stream.bufferedLiveTicks.push({ epoch, quote, pipSize });
      return;
    }
    this.emitNormalizedLiveTick(stream, epoch, quote, pipSize);
  }

  private async startStreamSubscription(stream: StreamSession, isReconnect: boolean): Promise<void> {
    if (stream.closed) return;
    const signal = stream.abortController.signal;
    const maxReconnects = Math.max(1, this.options.maxReconnectAttempts);

    this.emitState(stream.onStateChange, {
      phase: isReconnect ? 'RECONNECTING' : 'CONNECTING',
      label: isReconnect
        ? `RECONNECTING (attempt ${stream.consecutiveFailures}/${maxReconnects})`
        : 'CONNECTING',
      attempt: Math.max(1, stream.consecutiveFailures),
      maxAttempts: maxReconnects,
    });

    try {
      const ws = await this.ensureSocket(signal, stream.onStateChange);
      if (stream.closed || signal.aborted) return;

      // Resolve pipSize via active_symbols before initial history/stream if not yet known
      if (!isReconnect) {
        stream.pipSize = await this.fetchPipSize(stream.symbol, signal, stream.onStateChange);
      }

      stream.bufferingLiveTicks = true;
      stream.bufferedLiveTicks = [];
      stream.subscriptionId = null;

      const initialBatchCount = isReconnect
        ? 500
        : Math.max(1, Math.min(stream.historyCount, 1500));

      const subPayload: Record<string, unknown> = {
        ticks_history: stream.symbol,
        adjust_start_time: 1,
        count: initialBatchCount,
        end: 'latest',
        style: 'ticks',
        subscribe: 1,
      };

      const msg = await this.sendOnSharedSocket(
        subPayload,
        this.options.requestTimeoutMs,
        signal,
        stream.onStateChange
      );
      if (stream.closed || signal.aborted) return;

      if (typeof msg.req_id === 'number') {
        stream.activeReqId = msg.req_id;
      }
      const subObj = msg.subscription as { id?: string } | undefined;
      if (subObj?.id) {
        stream.subscriptionId = subObj.id;
      }
      if (typeof msg.pip_size === 'number' && Number.isFinite(msg.pip_size)) {
        stream.pipSize = Math.round(msg.pip_size);
      }

      const history = (msg.history || {}) as { prices?: number[]; times?: number[] };
      const prices = history.prices || [];
      const times = history.times || [];
      const pairs: Array<[number, number]> = [];
      for (let i = 0; i < times.length; i++) {
        pairs.push([Number(times[i]), Number(prices[i])]);
      }
      pairs.sort((a, b) => a[0] - b[0]);

      if (!isReconnect) {
        let collectedEpochs = pairs.map(([t]) => t);
        let collectedQuotes = pairs.map(([, q]) => q);
        let remaining = stream.historyCount - collectedEpochs.length;
        let cursor = collectedEpochs.length > 0 ? collectedEpochs[0] - 1 : 0;

        while (remaining > 0 && cursor > 0 && !stream.closed) {
          if (this.options.paginationDelayMs > 0) {
            await sleepWithAbort(this.options.paginationDelayMs, signal);
          }
          const batch = await this.sendOnSharedSocket(
            {
              ticks_history: stream.symbol,
              adjust_start_time: 1,
              count: Math.min(remaining, 1500),
              end: String(cursor),
              style: 'ticks',
            },
            this.options.requestTimeoutMs,
            signal,
            stream.onStateChange
          );
          const bh = (batch.history || {}) as { prices?: number[]; times?: number[] };
          const bPrices = bh.prices || [];
          const bTimes = bh.times || [];
          if (bPrices.length === 0 || bTimes.length === 0) break;

          const bPairs: Array<[number, number]> = [];
          for (let i = 0; i < bTimes.length; i++) {
            bPairs.push([Number(bTimes[i]), Number(bPrices[i])]);
          }
          bPairs.sort((a, b) => a[0] - b[0]);
          const earliest = collectedEpochs[0];
          const filtered = bPairs.filter(([t]) => t < earliest);
          if (filtered.length === 0) break;

          collectedEpochs = [...filtered.map(([t]) => t), ...collectedEpochs];
          collectedQuotes = [...filtered.map(([, q]) => q), ...collectedQuotes];
          remaining -= filtered.length;
          cursor = collectedEpochs[0] - 1;
        }

        const startIdx = Math.max(0, collectedEpochs.length - stream.historyCount);
        const histTicks = normalizeTicks(
          collectedEpochs.slice(startIdx),
          collectedQuotes.slice(startIdx),
          stream.pipSize
        );
        if (histTicks.length > 0) {
          const last = histTicks[histTicks.length - 1];
          stream.lastDeliveredEpoch = last.epoch;
          stream.lastDeliveredQuote = last.quote;
        }
        if (stream.emitInitialHistory) {
          stream.onHistory?.(histTicks, stream.pipSize);
        } else if (histTicks.length > 0) {
          // On subscribeTicks without onHistory, emit latest snapshot tick cleanly
          const last = histTicks[histTicks.length - 1];
          stream.lastDeliveredEpoch = last.epoch;
          stream.lastDeliveredQuote = last.quote;
          stream.onTick(last);
        }
      } else if (stream.lastDeliveredEpoch !== null) {
        // Reconnect backfill: fetch any remaining older gap if outage exceeded initialBatchCount
        let backfillPairs = [...pairs];
        let earliest = backfillPairs.length > 0 ? backfillPairs[0][0] : Infinity;
        let pages = 0;
        while (earliest > stream.lastDeliveredEpoch + 1 && backfillPairs.length > 0 && pages < 5 && !stream.closed) {
          pages += 1;
          if (this.options.paginationDelayMs > 0) {
            await sleepWithAbort(this.options.paginationDelayMs, signal);
          }
          const older = await this.sendOnSharedSocket(
            {
              ticks_history: stream.symbol,
              adjust_start_time: 1,
              count: 500,
              end: String(earliest - 1),
              style: 'ticks',
            },
            this.options.requestTimeoutMs,
            signal,
            stream.onStateChange
          );
          const oh = (older.history || {}) as { prices?: number[]; times?: number[] };
          const oPrices = oh.prices || [];
          const oTimes = oh.times || [];
          if (oPrices.length === 0 || oTimes.length === 0) break;
          const oPairs: Array<[number, number]> = [];
          for (let i = 0; i < oTimes.length; i++) {
            oPairs.push([Number(oTimes[i]), Number(oPrices[i])]);
          }
          oPairs.sort((a, b) => a[0] - b[0]);
          const filtered = oPairs.filter(([t]) => t < earliest);
          if (filtered.length === 0) break;
          backfillPairs = [...filtered, ...backfillPairs];
          earliest = backfillPairs[0][0];
        }

        for (const [ep, qt] of backfillPairs) {
          if (ep > stream.lastDeliveredEpoch) {
            this.emitNormalizedLiveTick(stream, ep, qt, stream.pipSize);
          }
        }
      }

      // Flush any live ticks received while history/backfill pagination was in flight
      stream.bufferingLiveTicks = false;
      const buffered = stream.bufferedLiveTicks;
      stream.bufferedLiveTicks = [];
      for (const bt of buffered) {
        this.emitNormalizedLiveTick(stream, bt.epoch, bt.quote, bt.pipSize);
      }

      stream.consecutiveFailures = 0;
      this.armStallWatchdog(stream, ws);
      this.emitState(stream.onStateChange, {
        phase: 'CONNECTED',
        label: 'CONNECTED',
        attempt: 0,
        maxAttempts: maxReconnects,
      });
      stream.onOpen?.();
    } catch (err) {
      if (stream.closed || (err instanceof DOMException && err.name === 'AbortError')) {
        return;
      }
      const derivErr =
        err instanceof DerivWsError
          ? err
          : new DerivWsError(err instanceof Error ? err.message : String(err), {
              endpoint: this.endpoint,
              appId: this.appId,
              url: this.url,
              isRetryable: true,
            });
      this.scheduleStreamReconnect(
        stream,
        derivErr.closeCode,
        derivErr.closeReason,
        false,
        derivErr
      );
    }
  }

  private scheduleStreamReconnect(
    stream: StreamSession,
    closeCode?: number,
    closeReason?: string,
    sawError = false,
    explicitError?: DerivWsError
  ): void {
    if (stream.closed || this.intentionallyClosed) return;
    if (stream.reconnectTimer !== null) return; // already scheduled

    this.clearStreamTimers(stream);
    const maxReconnects = Math.max(1, this.options.maxReconnectAttempts);

    if (explicitError && !explicitError.isRetryable) {
      this.emitState(stream.onStateChange, {
        phase: 'ERROR',
        label: 'ERROR',
        attempt: stream.consecutiveFailures + 1,
        maxAttempts: maxReconnects,
        lastCloseCode: explicitError.closeCode,
        lastCloseReason: explicitError.closeReason,
        lastError: explicitError.message,
        handshakeHint: explicitError.handshakeHint,
      });
      stream.closed = true;
      stream.onError(explicitError);
      return;
    }

    stream.consecutiveFailures += 1;
    const diag = describeWsCloseDiagnostic(closeCode, closeReason, sawError, this.endpoint, this.appId);
    const errMessage = explicitError?.message ?? diag.summary;
    const hint = explicitError?.handshakeHint ?? diag.hint;

    if (stream.consecutiveFailures > maxReconnects) {
      const finalErr = new DerivWsError(
        `${errMessage} Exhausted ${maxReconnects}/${maxReconnects} reconnect attempts.`,
        {
          endpoint: this.endpoint,
          appId: this.appId,
          url: this.url,
          closeCode,
          closeReason: closeReason || undefined,
          handshakeHint: hint,
          attempts: stream.consecutiveFailures - 1,
          maxAttempts: maxReconnects,
          isRetryable: false,
        }
      );
      this.emitState(stream.onStateChange, {
        phase: 'ERROR',
        label: 'ERROR',
        attempt: maxReconnects,
        maxAttempts: maxReconnects,
        lastCloseCode: closeCode,
        lastCloseReason: closeReason || undefined,
        lastError: finalErr.message,
        handshakeHint: hint,
      });
      stream.closed = true;
      stream.onError(finalErr);
      return;
    }

    const delayMs = computeBackoffDelayMs(
      stream.consecutiveFailures - 1,
      this.options.baseBackoffMs,
      this.options.maxBackoffMs,
      this.options.jitterRatio
    );

    this.emitState(stream.onStateChange, {
      phase: 'RECONNECTING',
      label: `RECONNECTING (attempt ${stream.consecutiveFailures}/${maxReconnects})`,
      attempt: stream.consecutiveFailures,
      maxAttempts: maxReconnects,
      nextRetryMs: delayMs,
      lastCloseCode: closeCode,
      lastCloseReason: closeReason || undefined,
      lastError: errMessage,
      handshakeHint: hint,
    });

    stream.reconnectTimer = setTimeout(() => {
      stream.reconnectTimer = null;
      void this.startStreamSubscription(stream, true);
    }, delayMs);
  }

  private stopActiveStream(sendForget: boolean): void {
    const stream = this.activeStream;
    if (!stream) return;
    stream.closed = true;
    this.clearStreamTimers(stream);
    stream.abortController.abort();

    if (sendForget && stream.subscriptionId && this.ws && this.ws.readyState === WebSocket.OPEN) {
      try {
        this.ws.send(JSON.stringify({ forget: stream.subscriptionId, req_id: this.nextReqId() }));
      } catch {
        // ignore forget send failure during teardown
      }
    }
    this.activeStream = null;
  }

  subscribeHistoryAndTicks(
    symbol: string,
    historyCount: number,
    onHistory: (ticks: TickRecord[], pipSize: number) => void,
    onTick: (tick: TickRecord) => void,
    onError: (err: Error) => void,
    onOpen?: () => void,
    onStateChange?: (state: WsConnectionState) => void
  ): () => void {
    this.stopActiveStream(true);
    const stream: StreamSession = {
      symbol,
      historyCount: Math.max(1, historyCount),
      pipSize: DEFAULT_PIP_SIZES[symbol] ?? 2,
      emitInitialHistory: true,
      onHistory,
      onTick,
      onError,
      onOpen,
      onStateChange,
      closed: false,
      subscriptionId: null,
      activeReqId: null,
      lastDeliveredEpoch: null,
      lastDeliveredQuote: null,
      consecutiveFailures: 0,
      reconnectTimer: null,
      stallTimer: null,
      bufferingLiveTicks: false,
      bufferedLiveTicks: [],
      abortController: new AbortController(),
    };
    this.activeStream = stream;
    void this.startStreamSubscription(stream, false);

    return () => {
      if (this.activeStream === stream) {
        this.stopActiveStream(true);
      } else {
        stream.closed = true;
        this.clearStreamTimers(stream);
        stream.abortController.abort();
      }
    };
  }

  subscribeTicks(
    symbol: string,
    initialPipSize: number,
    onTick: (tick: TickRecord) => void,
    onError: (err: Error) => void,
    onOpen?: () => void,
    onStateChange?: (state: WsConnectionState) => void
  ): () => void {
    this.stopActiveStream(true);
    const stream: StreamSession = {
      symbol,
      historyCount: 1,
      pipSize: initialPipSize,
      emitInitialHistory: false,
      onTick,
      onError,
      onOpen,
      onStateChange,
      closed: false,
      subscriptionId: null,
      activeReqId: null,
      lastDeliveredEpoch: null,
      lastDeliveredQuote: null,
      consecutiveFailures: 0,
      reconnectTimer: null,
      stallTimer: null,
      bufferingLiveTicks: false,
      bufferedLiveTicks: [],
      abortController: new AbortController(),
    };
    this.activeStream = stream;
    void this.startStreamSubscription(stream, false);

    return () => {
      if (this.activeStream === stream) {
        this.stopActiveStream(true);
      } else {
        stream.closed = true;
        this.clearStreamTimers(stream);
        stream.abortController.abort();
      }
    };
  }

  close(): void {
    this.intentionallyClosed = true;
    this.stopActiveStream(true);
    this.clearKeepalive();
    this.rejectAllPending(
      new DerivWsError('WebSocket client closed', {
        endpoint: this.endpoint,
        appId: this.appId,
        url: this.url,
        isRetryable: false,
      })
    );
    if (this.ws) {
      const sock = this.ws;
      this.ws = null;
      try {
        sock.close(1000, 'client closed');
      } catch {
        // ignore
      }
    }
    this.openPromise = null;
  }
}

export class SimulatedTickGenerator {
  private price: number;
  private epoch: number;
  private lastStep = 0;
  private state: number;
  readonly pipSize: number;
  readonly autocorr: number;

  constructor(
    pipSize = 2,
    seed = 42,
    startPrice = 1000.0,
    autocorr = 0.0
  ) {
    this.pipSize = pipSize;
    this.state = seed >>> 0;
    this.price = startPrice;
    this.autocorr = autocorr;
    this.epoch = Math.floor(Date.now() / 1000) - 2000;
  }

  private nextUniform(): number {
    this.state = (1664525 * this.state + 1013904223) >>> 0;
    return this.state / 4294967296;
  }

  private nextNormal(): number {
    const u1 = Math.max(1e-9, this.nextUniform());
    const u2 = this.nextUniform();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  }

  generateHistory(count = 1500): TickRecord[] {
    const epochs: number[] = [];
    const quotes: number[] = [];
    const scale = Math.pow(10, this.pipSize);

    for (let i = 0; i < count; i++) {
      this.epoch += 1;
      const step = this.nextNormal() * 0.14 + this.autocorr * this.lastStep;
      this.price = Math.round(Math.max(10.0, this.price + step) * scale) / scale;
      this.lastStep = step;
      epochs.push(this.epoch);
      quotes.push(this.price);
    }
    return normalizeTicks(epochs, quotes, this.pipSize);
  }

  nextTick(prevTick: TickRecord): TickRecord {
    const scale = Math.pow(10, this.pipSize);
    this.epoch = Math.max(this.epoch + 1, prevTick.epoch + 1);
    const step = this.nextNormal() * 0.14 + this.autocorr * this.lastStep;
    this.price = Math.round(Math.max(10.0, prevTick.quote + step) * scale) / scale;
    this.lastStep = step;

    const factor = Math.pow(10, this.pipSize + 2);
    const delta = Math.round((this.price - prevTick.quote) * factor) / factor;
    const direction: -1 | 0 | 1 = delta > 0 ? 1 : delta < 0 ? -1 : 0;

    return {
      epoch: this.epoch,
      quote: this.price,
      pipSize: this.pipSize,
      lastDigit: extractLastDigit(this.price, this.pipSize),
      delta,
      direction,
    };
  }

  getSimulatedProposal(spec: ContractSpec, stake = 1.0): ProposalQuote {
    const payout = getSimulatedPayout(spec);
    return {
      contractType: spec.side,
      symbol: spec.symbol,
      stake,
      payout,
      askPrice: stake,
      breakEvenP: breakEvenProb(payout),
      timestamp: Math.floor(Date.now() / 1000),
      isSimulated: true,
    };
  }
}

export type TickSourceLabel = 'history' | 'backfill' | 'live' | 'simulate';

export function mergeDeduplicatedTicks(
  existing: readonly TickRecord[],
  incoming: readonly TickRecord[],
  maxTicks = 10000
): { ticks: TickRecord[]; added: TickRecord[]; rejectedOutOfOrder: number; skippedDuplicates: number } {
  const out = [...existing];
  const added: TickRecord[] = [];
  let lastEpoch = out.length > 0 ? out[out.length - 1].epoch : -Infinity;
  let rejectedOutOfOrder = 0;
  let skippedDuplicates = 0;

  for (const tk of incoming) {
    if (tk.epoch === lastEpoch) {
      skippedDuplicates += 1;
      continue;
    }
    if (tk.epoch < lastEpoch) {
      rejectedOutOfOrder += 1;
      console.warn(
        `[TickStore] Rejected out-of-order tick epoch=${tk.epoch} < lastEpoch=${lastEpoch}`
      );
      continue;
    }
    out.push(tk);
    added.push(tk);
    lastEpoch = tk.epoch;
  }

  return {
    ticks: out.length > maxTicks ? out.slice(-maxTicks) : out,
    added,
    rejectedOutOfOrder,
    skippedDuplicates,
  };
}

export function formatCollectedTicksCsv(
  symbol: string,
  ticks: readonly TickRecord[],
  sources?: readonly string[]
): string {
  const lines = ['symbol,epoch,quote_str,pip_size,digit,source'];
  let lastEpoch = -Infinity;
  for (let i = 0; i < ticks.length; i++) {
    const tk = ticks[i];
    if (tk.epoch <= lastEpoch) continue;
    lastEpoch = tk.epoch;
    const quoteStr = formatQuoteFixed(tk.quote, tk.pipSize);
    const digit = extractLastDigit(tk.quote, tk.pipSize);
    const source = sources?.[i] ?? 'live';
    lines.push(`${symbol},${tk.epoch},${quoteStr},${tk.pipSize},${digit},${source}`);
  }
  return lines.join('\n');
}

export function parseCollectedTicksCsv(csvText: string): {
  ticks: TickRecord[];
  sources: string[];
  rejectedOutOfOrder: number;
  skippedDuplicates: number;
} {
  const rawLines = csvText.trim().split(/\r?\n/);
  const ticks: TickRecord[] = [];
  const sources: string[] = [];
  let lastEpoch = -Infinity;
  let lastQuote: number | null = null;
  let rejectedOutOfOrder = 0;
  let skippedDuplicates = 0;

  for (let i = 0; i < rawLines.length; i++) {
    const line = rawLines[i].trim();
    if (!line || (i === 0 && line.startsWith('symbol,'))) continue;
    const parts = line.split(',');
    if (parts.length < 6) continue;
    const epoch = Number(parts[1]);
    const quote = Number(parts[2]);
    const pipSize = Number(parts[3]);
    const source = parts[5] || 'history';
    if (!Number.isFinite(epoch) || !Number.isFinite(quote) || !Number.isFinite(pipSize)) continue;

    if (epoch === lastEpoch) {
      skippedDuplicates += 1;
      continue;
    }
    if (epoch < lastEpoch) {
      rejectedOutOfOrder += 1;
      continue;
    }
    const factor = Math.pow(10, pipSize + 2);
    const delta = lastQuote === null ? 0 : Math.round((quote - lastQuote) * factor) / factor;
    const direction: -1 | 0 | 1 = delta > 0 ? 1 : delta < 0 ? -1 : 0;

    ticks.push({
      epoch,
      quote,
      pipSize,
      lastDigit: extractLastDigit(quote, pipSize),
      delta,
      direction,
    });
    sources.push(source);
    lastEpoch = epoch;
    lastQuote = quote;
  }

  return { ticks, sources, rejectedOutOfOrder, skippedDuplicates };
}

export function saveTicksToLocalStorage(
  symbol: string,
  ticks: readonly TickRecord[],
  sources?: readonly string[],
  maxStored = 5000
): void {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return;
    const start = Math.max(0, ticks.length - maxStored);
    const slicedTicks = ticks.slice(start);
    const slicedSources = sources ? sources.slice(start) : undefined;
    const csv = formatCollectedTicksCsv(symbol, slicedTicks, slicedSources);
    window.localStorage.setItem(`deriv_quant_lab_ticks_${symbol}`, csv);
  } catch {
    // Ignore storage quota / private browsing failures gracefully
  }
}

export function loadTicksFromLocalStorage(symbol: string): { ticks: TickRecord[]; sources: string[] } {
  try {
    if (typeof window === 'undefined' || !window.localStorage) {
      return { ticks: [], sources: [] };
    }
    const csv = window.localStorage.getItem(`deriv_quant_lab_ticks_${symbol}`);
    if (!csv) return { ticks: [], sources: [] };
    const parsed = parseCollectedTicksCsv(csv);
    return { ticks: parsed.ticks, sources: parsed.sources };
  } catch {
    return { ticks: [], sources: [] };
  }
}
