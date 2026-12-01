import {
  ContractFamily,
  ContractSide,
  ContractSpec,
  DEFAULT_PIP_SIZES,
  ProposalQuote,
  TickRecord,
  breakEvenProb,
  extractLastDigit,
  normalizeTicks,
} from './contracts';

export const DEFAULT_DERIV_WS_ENDPOINT = 'wss://ws.derivws.com/websockets/v3';
export const FALLBACK_DERIV_WS_ENDPOINT = 'wss://ws.binaryws.com/websockets/v3';

export const DERIV_WS_ENDPOINTS = [
  { value: DEFAULT_DERIV_WS_ENDPOINT, label: 'Primary (wss://ws.derivws.com/websockets/v3)' },
  { value: FALLBACK_DERIV_WS_ENDPOINT, label: 'Fallback (wss://ws.binaryws.com/websockets/v3)' },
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

  parsed.searchParams.set('app_id', cleanAppId);
  const normalizedEndpoint = `${parsed.origin}${parsed.pathname}`.replace(/\/+$/, '') || parsed.origin;
  return {
    url: parsed.toString(),
    endpoint: normalizedEndpoint,
    appId: cleanAppId,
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
  appId = '1089'
): { summary: string; hint: string } {
  const reasonSuffix = closeReason ? ` (${closeReason})` : '';
  if (closeCode === 1006 || (closeCode === undefined && sawError)) {
    return {
      summary: `WebSocket handshake/transport failed (close code ${closeCode ?? 1006}${reasonSuffix}) at ${endpoint} [app_id=${appId}].`,
      hint:
        'Browsers mask upstream HTTP handshake codes (such as Cloudflare/origin HTTP 520) as close code 1006. Try Retry, switch endpoint to wss://ws.binaryws.com/websockets/v3, or test with your own Deriv app_id.',
    };
  }
  if (closeCode === 1008 || closeCode === 1002 || closeCode === 1003) {
    return {
      summary: `WebSocket rejected by endpoint (close code ${closeCode}${reasonSuffix}) at ${endpoint} [app_id=${appId}].`,
      hint: 'Verify that the WebSocket URL path (/websockets/v3) and Deriv app_id are valid.',
    };
  }
  if (closeCode === 1011 || closeCode === 1012 || closeCode === 1013) {
    return {
      summary: `Upstream server error/overload (close code ${closeCode}${reasonSuffix}) at ${endpoint} [app_id=${appId}].`,
      hint: 'Transient Deriv upstream issue; retry with backoff or switch to the fallback endpoint.',
    };
  }
  if (closeCode !== undefined) {
    return {
      summary: `WebSocket closed (code ${closeCode}${reasonSuffix}) at ${endpoint} [app_id=${appId}].`,
      hint: 'Check network stability, endpoint host, or retry connection.',
    };
  }
  return {
    summary: `WebSocket connection failed at ${endpoint} [app_id=${appId}].`,
    hint: 'Verify network connectivity, endpoint URL, and app_id.',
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

export class DerivWebSocketClient {
  readonly url: string;
  readonly endpoint: string;
  readonly appId: string;
  private readonly options: Required<Omit<DerivWsClientOptions, 'onStateChange'>> & {
    onStateChange?: (state: WsConnectionState) => void;
  };
  private reqCounter = 0;

  constructor(
    appId = '1089',
    endpoint: string = DEFAULT_DERIV_WS_ENDPOINT,
    options: DerivWsClientOptions = {}
  ) {
    const normalized = buildDerivWsUrl(endpoint, appId);
    this.url = normalized.url;
    this.endpoint = normalized.endpoint;
    this.appId = normalized.appId;
    this.options = {
      maxRetries: options.maxRetries ?? 3,
      maxReconnectAttempts: options.maxReconnectAttempts ?? 5,
      baseBackoffMs: options.baseBackoffMs ?? 800,
      maxBackoffMs: options.maxBackoffMs ?? 15000,
      jitterRatio: options.jitterRatio ?? 0.25,
      requestTimeoutMs: options.requestTimeoutMs ?? 12000,
      quoteStallTimeoutMs: options.quoteStallTimeoutMs ?? 20000,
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

  private attemptRequest(
    payload: Record<string, unknown>,
    timeoutMs: number,
    signal?: AbortSignal
  ): Promise<Record<string, unknown>> {
    return new Promise((resolve, reject) => {
      if (signal?.aborted) {
        reject(new DOMException('Aborted', 'AbortError'));
        return;
      }

      const ws = new WebSocket(this.url);
      const reqId = this.nextReqId();
      let settled = false;
      let sawError = false;
      let timer: ReturnType<typeof setTimeout> | null = null;
      let errorGraceTimer: ReturnType<typeof setTimeout> | null = null;

      const cleanup = () => {
        if (timer !== null) {
          clearTimeout(timer);
          timer = null;
        }
        if (errorGraceTimer !== null) {
          clearTimeout(errorGraceTimer);
          errorGraceTimer = null;
        }
        signal?.removeEventListener('abort', onAbort);
        ws.onopen = null;
        ws.onmessage = null;
        ws.onerror = null;
        ws.onclose = null;
        if (ws.readyState === WebSocket.CONNECTING || ws.readyState === WebSocket.OPEN) {
          try {
            ws.close(1000, 'request complete');
          } catch {
            // ignore close errors during teardown
          }
        }
      };

      const finishReject = (err: Error) => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(err);
      };

      const finishResolve = (msg: Record<string, unknown>) => {
        if (settled) return;
        settled = true;
        cleanup();
        resolve(msg);
      };

      const onAbort = () => {
        finishReject(new DOMException('Aborted', 'AbortError'));
      };
      signal?.addEventListener('abort', onAbort, { once: true });

      timer = setTimeout(() => {
        finishReject(
          new DerivWsError(
            `Deriv WebSocket request timed out after ${timeoutMs}ms at ${this.endpoint} [app_id=${this.appId}]`,
            {
              endpoint: this.endpoint,
              appId: this.appId,
              url: this.url,
              handshakeHint:
                'Handshake or response exceeded timeout. Upstream may be dropping frames (HTTP 520/504) or blocked by firewall.',
              isRetryable: true,
            }
          )
        );
      }, timeoutMs);

      ws.onopen = () => {
        try {
          ws.send(JSON.stringify({ ...payload, req_id: reqId }));
        } catch (err) {
          finishReject(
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
      };

      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(String(event.data));
          if (msg.req_id !== reqId) return;
          if (msg.error) {
            const code = String(msg.error.code || 'DerivError');
            const message = String(msg.error.message || 'API error');
            const retryable = code === 'RateLimit' || code === 'Busy';
            finishReject(
              new DerivWsError(`[${code}] ${message}`, {
                endpoint: this.endpoint,
                appId: this.appId,
                url: this.url,
                handshakeHint:
                  code === 'InvalidAppID'
                    ? 'The configured Deriv app_id was rejected. Enter a valid registered Deriv app_id.'
                    : undefined,
                isRetryable: retryable,
              })
            );
            return;
          }
          finishResolve(msg);
        } catch (err) {
          finishReject(
            new DerivWsError(err instanceof Error ? err.message : String(err), {
              endpoint: this.endpoint,
              appId: this.appId,
              url: this.url,
              isRetryable: false,
            })
          );
        }
      };

      ws.onerror = () => {
        sawError = true;
        // Wait briefly for onclose so CloseEvent.code / reason are captured accurately
        if (errorGraceTimer === null && !settled) {
          errorGraceTimer = setTimeout(() => {
            const diag = describeWsCloseDiagnostic(1006, '', true, this.endpoint, this.appId);
            finishReject(
              new DerivWsError(diag.summary, {
                endpoint: this.endpoint,
                appId: this.appId,
                url: this.url,
                closeCode: 1006,
                wasClean: false,
                handshakeHint: diag.hint,
                isRetryable: true,
              })
            );
          }, 250);
        }
      };

      ws.onclose = (event) => {
        if (settled) return;
        const diag = describeWsCloseDiagnostic(
          event.code,
          event.reason,
          sawError,
          this.endpoint,
          this.appId
        );
        finishReject(
          new DerivWsError(diag.summary, {
            endpoint: this.endpoint,
            appId: this.appId,
            url: this.url,
            closeCode: event.code,
            closeReason: event.reason || undefined,
            wasClean: event.wasClean,
            handshakeHint: diag.hint,
            isRetryable: event.code !== 1008,
          })
        );
      };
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

      if (attempt === 0) {
        this.emitState(onStateChange, {
          phase: 'CONNECTING',
          label: 'CONNECTING',
          attempt: 1,
          maxAttempts,
        });
      }

      try {
        const res = await this.attemptRequest(payload, timeoutMs, signal);
        this.emitState(onStateChange, {
          phase: 'CONNECTED',
          label: 'CONNECTED',
          attempt: attempt + 1,
          maxAttempts,
        });
        return res;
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

  async fetchTicksHistory(
    symbol: string,
    count = 1500,
    signal?: AbortSignal,
    onStateChange?: (state: WsConnectionState) => void
  ): Promise<{ ticks: TickRecord[]; pipSize: number }> {
    let pipSize = DEFAULT_PIP_SIZES[symbol] ?? 2;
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

      if (typeof msg.pip_size === 'number') {
        pipSize = msg.pip_size;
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
      symbol: spec.symbol,
    };
    if (spec.family === ContractFamily.OVER_UNDER) {
      payload.barrier = String(spec.barrier);
    } else if (spec.family === ContractFamily.MATCHES_DIFFERS) {
      payload.barrier = String(spec.targetDigit);
    }

    const msg = await this.request(payload, this.options.requestTimeoutMs, signal, onStateChange);
    const prop = msg.proposal as { payout: number; ask_price: number; date_start?: number } | undefined;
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
      timestamp: Number(prop.date_start || Math.floor(Date.now() / 1000)),
      isSimulated: false,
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
    let closedByClient = false;
    let activeWs: WebSocket | null = null;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
    let stallTimer: ReturnType<typeof setTimeout> | null = null;
    let keepaliveTimer: ReturnType<typeof setInterval> | null = null;
    let prevQuote: number | null = null;
    let pipSize = initialPipSize;
    let consecutiveFailures = 0;
    const maxReconnects = Math.max(1, this.options.maxReconnectAttempts);

    const clearWatchdogs = () => {
      if (stallTimer !== null) {
        clearTimeout(stallTimer);
        stallTimer = null;
      }
      if (keepaliveTimer !== null) {
        clearInterval(keepaliveTimer);
        keepaliveTimer = null;
      }
    };

    const teardownActiveSocket = () => {
      clearWatchdogs();
      if (activeWs) {
        const oldWs = activeWs;
        activeWs = null;
        oldWs.onopen = null;
        oldWs.onmessage = null;
        oldWs.onerror = null;
        oldWs.onclose = null;
        if (oldWs.readyState === WebSocket.CONNECTING || oldWs.readyState === WebSocket.OPEN) {
          try {
            oldWs.close(1000, 'teardown');
          } catch {
            // ignore close failures
          }
        }
      }
    };

    const armStallWatchdog = (socket: WebSocket) => {
      if (stallTimer !== null) clearTimeout(stallTimer);
      stallTimer = setTimeout(() => {
        if (closedByClient || activeWs !== socket) return;
        try {
          socket.close(4000, 'quote stall timeout');
        } catch {
          // ignore
        }
      }, this.options.quoteStallTimeoutMs);
    };

    const scheduleReconnectOrFail = (
      closeCode?: number,
      closeReason?: string,
      sawError = false,
      explicitError?: DerivWsError
    ) => {
      if (closedByClient) return;
      teardownActiveSocket();

      if (explicitError && !explicitError.isRetryable) {
        this.emitState(onStateChange, {
          phase: 'ERROR',
          label: 'ERROR',
          attempt: consecutiveFailures + 1,
          maxAttempts: maxReconnects,
          lastCloseCode: explicitError.closeCode,
          lastCloseReason: explicitError.closeReason,
          lastError: explicitError.message,
          handshakeHint: explicitError.handshakeHint,
        });
        onError(explicitError);
        return;
      }

      consecutiveFailures += 1;
      const diag = describeWsCloseDiagnostic(
        closeCode,
        closeReason,
        sawError,
        this.endpoint,
        this.appId
      );
      const errMessage = explicitError?.message ?? diag.summary;
      const hint = explicitError?.handshakeHint ?? diag.hint;

      if (consecutiveFailures > maxReconnects) {
        const finalErr = new DerivWsError(
          `${errMessage} Exhausted ${maxReconnects}/${maxReconnects} reconnect attempts.`,
          {
            endpoint: this.endpoint,
            appId: this.appId,
            url: this.url,
            closeCode,
            closeReason: closeReason || undefined,
            handshakeHint: hint,
            attempts: consecutiveFailures - 1,
            maxAttempts: maxReconnects,
            isRetryable: false,
          }
        );
        this.emitState(onStateChange, {
          phase: 'ERROR',
          label: 'ERROR',
          attempt: maxReconnects,
          maxAttempts: maxReconnects,
          lastCloseCode: closeCode,
          lastCloseReason: closeReason || undefined,
          lastError: finalErr.message,
          handshakeHint: hint,
        });
        onError(finalErr);
        return;
      }

      const delayMs = computeBackoffDelayMs(
        consecutiveFailures - 1,
        this.options.baseBackoffMs,
        this.options.maxBackoffMs,
        this.options.jitterRatio
      );

      this.emitState(onStateChange, {
        phase: 'RECONNECTING',
        label: `RECONNECTING (attempt ${consecutiveFailures}/${maxReconnects})`,
        attempt: consecutiveFailures,
        maxAttempts: maxReconnects,
        nextRetryMs: delayMs,
        lastCloseCode: closeCode,
        lastCloseReason: closeReason || undefined,
        lastError: errMessage,
        handshakeHint: hint,
      });

      if (reconnectTimer !== null) clearTimeout(reconnectTimer);
      reconnectTimer = setTimeout(() => {
        reconnectTimer = null;
        connect();
      }, delayMs);
    };

    const connect = () => {
      if (closedByClient) return;
      teardownActiveSocket();

      this.emitState(onStateChange, {
        phase: consecutiveFailures === 0 ? 'CONNECTING' : 'RECONNECTING',
        label:
          consecutiveFailures === 0
            ? 'CONNECTING'
            : `RECONNECTING (attempt ${consecutiveFailures}/${maxReconnects})`,
        attempt: Math.max(1, consecutiveFailures),
        maxAttempts: maxReconnects,
      });

      const ws = new WebSocket(this.url);
      activeWs = ws;
      let sawError = false;
      let handledDisconnect = false;
      let errorGraceTimer: ReturnType<typeof setTimeout> | null = null;

      const handleDisconnect = (
        closeCode?: number,
        closeReason?: string,
        explicitError?: DerivWsError
      ) => {
        if (handledDisconnect || closedByClient || activeWs !== ws) return;
        handledDisconnect = true;
        if (errorGraceTimer !== null) {
          clearTimeout(errorGraceTimer);
          errorGraceTimer = null;
        }
        scheduleReconnectOrFail(closeCode, closeReason, sawError, explicitError);
      };

      ws.onopen = () => {
        if (closedByClient || activeWs !== ws) return;
        consecutiveFailures = 0;
        this.emitState(onStateChange, {
          phase: 'CONNECTED',
          label: 'CONNECTED',
          attempt: 0,
          maxAttempts: maxReconnects,
        });
        onOpen?.();
        try {
          ws.send(JSON.stringify({ ticks: symbol, subscribe: 1 }));
        } catch (err) {
          handleDisconnect(
            1006,
            err instanceof Error ? err.message : String(err),
            undefined
          );
          return;
        }
        armStallWatchdog(ws);
        keepaliveTimer = setInterval(() => {
          if (closedByClient || activeWs !== ws || ws.readyState !== WebSocket.OPEN) return;
          try {
            ws.send(JSON.stringify({ ping: 1 }));
          } catch {
            // handled by close/stall
          }
        }, 15000);
      };

      ws.onmessage = (event) => {
        if (closedByClient || activeWs !== ws) return;
        armStallWatchdog(ws);
        try {
          const msg = JSON.parse(String(event.data));
          if (msg.error) {
            const code = String(msg.error.code || 'DerivError');
            const message = String(msg.error.message || 'API error');
            const retryable = code === 'RateLimit' || code === 'Busy';
            handleDisconnect(
              undefined,
              message,
              new DerivWsError(`[${code}] ${message}`, {
                endpoint: this.endpoint,
                appId: this.appId,
                url: this.url,
                handshakeHint:
                  code === 'InvalidAppID'
                    ? 'The configured Deriv app_id was rejected. Update Deriv App ID and click Retry.'
                    : undefined,
                isRetryable: retryable,
              })
            );
            return;
          }
          if (!msg.tick) return;
          if (typeof msg.tick.pip_size === 'number') {
            pipSize = msg.tick.pip_size;
          }
          const quote = Number(msg.tick.quote);
          const epoch = Number(msg.tick.epoch);
          const lastDigit = extractLastDigit(quote, pipSize);
          let delta = 0;
          let direction: -1 | 0 | 1 = 0;
          if (prevQuote !== null) {
            const factor = Math.pow(10, pipSize + 2);
            delta = Math.round((quote - prevQuote) * factor) / factor;
            direction = delta > 0 ? 1 : delta < 0 ? -1 : 0;
          }
          prevQuote = quote;
          onTick({ epoch, quote, pipSize, lastDigit, delta, direction });
        } catch (err) {
          onError(err instanceof Error ? err : new Error(String(err)));
        }
      };

      ws.onerror = () => {
        if (closedByClient || activeWs !== ws) return;
        sawError = true;
        if (errorGraceTimer === null && !handledDisconnect) {
          errorGraceTimer = setTimeout(() => {
            handleDisconnect(1006, 'WebSocket handshake/transport error');
          }, 250);
        }
      };

      ws.onclose = (event) => {
        if (closedByClient || activeWs !== ws) return;
        handleDisconnect(event.code, event.reason);
      };
    };

    connect();

    return () => {
      closedByClient = true;
      if (reconnectTimer !== null) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
      teardownActiveSocket();
    };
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
    const minStep = Math.pow(10, -this.pipSize);
    const scale = Math.pow(10, this.pipSize);

    for (let i = 0; i < count; i++) {
      this.epoch += 1;
      let step = this.nextNormal() * 0.14 + this.autocorr * this.lastStep;
      if (Math.abs(step) < minStep) {
        step = minStep * (this.nextUniform() >= 0.5 ? 1 : -1);
      }
      this.price = Math.round(Math.max(10.0, this.price + step) * scale) / scale;
      this.lastStep = step;
      epochs.push(this.epoch);
      quotes.push(this.price);
    }
    return normalizeTicks(epochs, quotes, this.pipSize);
  }

  nextTick(prevTick: TickRecord): TickRecord {
    const minStep = Math.pow(10, -this.pipSize);
    const scale = Math.pow(10, this.pipSize);
    this.epoch = Math.max(this.epoch + 1, prevTick.epoch + 1);
    let step = this.nextNormal() * 0.14 + this.autocorr * this.lastStep;
    if (Math.abs(step) < minStep) {
      step = minStep * (this.nextUniform() >= 0.5 ? 1 : -1);
    }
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
