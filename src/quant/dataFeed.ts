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
  private readonly url: string;
  private reqCounter = 0;

  constructor(appId = '1089') {
    this.url = `wss://ws.derivws.com/websockets/v3?app_id=${encodeURIComponent(appId)}`;
  }

  private nextReqId(): number {
    this.reqCounter += 1;
    return this.reqCounter;
  }

  private request(payload: Record<string, unknown>, timeoutMs = 12000): Promise<Record<string, unknown>> {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(this.url);
      const reqId = this.nextReqId();
      const timer = setTimeout(() => {
        ws.close();
        reject(new Error('Deriv WebSocket request timed out'));
      }, timeoutMs);

      ws.onopen = () => {
        ws.send(JSON.stringify({ ...payload, req_id: reqId }));
      };

      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(String(event.data));
          if (msg.req_id !== reqId) return;
          clearTimeout(timer);
          ws.close();
          if (msg.error) {
            reject(new Error(`[${msg.error.code || 'DerivError'}] ${msg.error.message || 'API error'}`));
            return;
          }
          resolve(msg);
        } catch (err) {
          clearTimeout(timer);
          ws.close();
          reject(err);
        }
      };

      ws.onerror = () => {
        clearTimeout(timer);
        reject(new Error('WebSocket connection failed to wss://ws.derivws.com'));
      };
    });
  }

  async fetchTicksHistory(symbol: string, count = 1500): Promise<{ ticks: TickRecord[]; pipSize: number }> {
    let pipSize = DEFAULT_PIP_SIZES[symbol] ?? 2;
    const collectedEpochs: number[] = [];
    const collectedQuotes: number[] = [];
    let cursor: string | number = 'latest';
    let remaining = count;

    while (remaining > 0) {
      const batchCount = Math.min(remaining, 1500);
      const msg = await this.request({
        ticks_history: symbol,
        adjust_start_time: 1,
        count: batchCount,
        end: String(cursor),
        style: 'ticks',
      });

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

  async fetchProposal(spec: ContractSpec, stake = 1.0): Promise<ProposalQuote> {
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

    const msg = await this.request(payload);
    const prop = msg.proposal as { payout: number; ask_price: number; date_start?: number } | undefined;
    if (!prop) {
      throw new Error('Missing proposal object in Deriv response');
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
    onOpen?: () => void
  ): () => void {
    let closedByClient = false;
    let ws: WebSocket | null = null;
    let prevQuote: number | null = null;
    let pipSize = initialPipSize;

    const connect = () => {
      if (closedByClient) return;
      ws = new WebSocket(this.url);
      ws.onopen = () => {
        onOpen?.();
        ws?.send(JSON.stringify({ ticks: symbol, subscribe: 1 }));
      };
      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(String(event.data));
          if (msg.error) {
            onError(new Error(`[${msg.error.code}] ${msg.error.message}`));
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
        if (!closedByClient) {
          onError(new Error('Live Deriv WebSocket stream error'));
        }
      };
      ws.onclose = () => {
        if (!closedByClient) {
          onError(new Error('Live Deriv WebSocket closed unexpectedly'));
        }
      };
    };

    connect();

    return () => {
      closedByClient = true;
      if (ws && ws.readyState <= WebSocket.OPEN) {
        ws.close();
      }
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
