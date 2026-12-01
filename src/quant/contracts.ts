export enum ContractFamily {
  OVER_UNDER = 'over_under',
  EVEN_ODD = 'even_odd',
  MATCHES_DIFFERS = 'matches_differs',
  RISE_FALL = 'rise_fall',
}

export enum ContractSide {
  OVER = 'DIGITOVER',
  UNDER = 'DIGITUNDER',
  EVEN = 'DIGITEVEN',
  ODD = 'DIGITODD',
  MATCH = 'DIGITMATCH',
  DIFF = 'DIGITDIFF',
  RISE = 'CALL',
  FALL = 'PUT',
}

export interface ContractSpec {
  family: ContractFamily;
  side: ContractSide;
  symbol: string;
  barrier: number;
  targetDigit: number;
  lookback: number;
  pipSize: number;
}

export interface TickRecord {
  epoch: number;
  quote: number;
  pipSize: number;
  lastDigit: number;
  delta: number;
  direction: -1 | 0 | 1;
}

export interface ProposalQuote {
  contractType: ContractSide;
  symbol: string;
  stake: number;
  payout: number;
  askPrice: number;
  breakEvenP: number;
  timestamp: number;
  isSimulated: boolean;
}

export interface SignalDecision {
  action: 'TRADE' | 'HOLD';
  predictedProb: number;
  breakEvenP: number;
  edge: number;
  expectedValue: number;
  requiredProb: number;
  reason: string;
}

export const DEFAULT_PIP_SIZES: Record<string, number> = {
  R_10: 3,
  R_25: 3,
  R_50: 4,
  R_75: 4,
  R_100: 2,
  '1HZ10V': 2,
  '1HZ25V': 2,
  '1HZ50V': 2,
  '1HZ75V': 2,
  '1HZ100V': 2,
};

export const SYMBOL_OPTIONS = [
  { value: 'R_100', label: 'Volatility 100 Index (R_100)', pipSize: 2 },
  { value: 'R_75', label: 'Volatility 75 Index (R_75)', pipSize: 4 },
  { value: 'R_50', label: 'Volatility 50 Index (R_50)', pipSize: 4 },
  { value: 'R_25', label: 'Volatility 25 Index (R_25)', pipSize: 3 },
  { value: 'R_10', label: 'Volatility 10 Index (R_10)', pipSize: 3 },
  { value: '1HZ100V', label: 'Volatility 100 (1s) Index', pipSize: 2 },
];

export const VALID_SIDES_BY_FAMILY: Record<ContractFamily, ContractSide[]> = {
  [ContractFamily.OVER_UNDER]: [ContractSide.OVER, ContractSide.UNDER],
  [ContractFamily.EVEN_ODD]: [ContractSide.EVEN, ContractSide.ODD],
  [ContractFamily.MATCHES_DIFFERS]: [ContractSide.MATCH, ContractSide.DIFF],
  [ContractFamily.RISE_FALL]: [ContractSide.RISE, ContractSide.FALL],
};

export function validateContractSpec(spec: ContractSpec): void {
  if (spec.lookback < 2) {
    throw new Error(`lookback must be >= 2, got ${spec.lookback}`);
  }
  if (!VALID_SIDES_BY_FAMILY[spec.family].includes(spec.side)) {
    throw new Error(`Side ${spec.side} is invalid for family ${spec.family}`);
  }
  if (spec.family === ContractFamily.OVER_UNDER && (spec.barrier < 0 || spec.barrier > 9)) {
    throw new Error(`barrier must be in [0, 9], got ${spec.barrier}`);
  }
  if (spec.family === ContractFamily.MATCHES_DIFFERS && (spec.targetDigit < 0 || spec.targetDigit > 9)) {
    throw new Error(`targetDigit must be in [0, 9], got ${spec.targetDigit}`);
  }
}

export function extractLastDigit(price: number, pipSize: number): number {
  const scaled = Math.round(price * Math.pow(10, pipSize));
  return Math.abs(scaled) % 10;
}

export function normalizeTicks(epochs: number[], quotes: number[], pipSize: number): TickRecord[] {
  if (epochs.length !== quotes.length) {
    throw new Error('epochs and quotes lengths must match');
  }
  const out: TickRecord[] = [];
  let prevQuote: number | null = null;
  const factor = Math.pow(10, pipSize + 2);
  for (let i = 0; i < epochs.length; i++) {
    const quote = Number(quotes[i]);
    const lastDigit = extractLastDigit(quote, pipSize);
    let delta = 0;
    let direction: -1 | 0 | 1 = 0;
    if (prevQuote !== null) {
      delta = Math.round((quote - prevQuote) * factor) / factor;
      direction = delta > 0 ? 1 : delta < 0 ? -1 : 0;
    }
    out.push({
      epoch: Number(epochs[i]),
      quote,
      pipSize,
      lastDigit,
      delta,
      direction,
    });
    prevQuote = quote;
  }
  return out;
}

export function resolveContractOutcome(
  prevTick: TickRecord,
  nextTick: TickRecord,
  spec: ContractSpec
): 0 | 1 {
  const d = nextTick.lastDigit;
  switch (spec.side) {
    case ContractSide.OVER:
      return d > spec.barrier ? 1 : 0;
    case ContractSide.UNDER:
      return d < spec.barrier ? 1 : 0;
    case ContractSide.EVEN:
      return d % 2 === 0 ? 1 : 0;
    case ContractSide.ODD:
      return d % 2 === 1 ? 1 : 0;
    case ContractSide.MATCH:
      return d === spec.targetDigit ? 1 : 0;
    case ContractSide.DIFF:
      return d !== spec.targetDigit ? 1 : 0;
    case ContractSide.RISE:
      return nextTick.quote > prevTick.quote ? 1 : 0;
    case ContractSide.FALL:
      return nextTick.quote < prevTick.quote ? 1 : 0;
  }
}

export function breakEvenProb(payout: number): number {
  if (payout <= 1.0) {
    throw new Error(`payout per unit stake must be > 1.0, got ${payout}`);
  }
  return 1.0 / payout;
}

export function expectedValue(prob: number, payout: number, stake = 1.0): number {
  if (prob < 0 || prob > 1) {
    throw new Error(`prob must be in [0, 1], got ${prob}`);
  }
  if (payout <= 1.0) {
    throw new Error(`payout must be > 1.0, got ${payout}`);
  }
  const netProfit = payout - 1.0;
  return stake * (prob * netProfit - (1.0 - prob));
}

export function decideSignal(
  prob: number,
  payout: number,
  minEdge = 0.01,
  safetyBuffer = 0.005,
  minEv = 0.0
): SignalDecision {
  const be = breakEvenProb(payout);
  const reqP = be + minEdge + safetyBuffer;
  const edge = prob - be;
  const ev = expectedValue(prob, payout, 1.0);

  if (prob >= reqP && ev > minEv) {
    return {
      action: 'TRADE',
      predictedProb: prob,
      breakEvenP: be,
      edge,
      expectedValue: ev,
      requiredProb: reqP,
      reason: `p=${prob.toFixed(4)} >= ${reqP.toFixed(4)} and EV=${ev >= 0 ? '+' : ''}${ev.toFixed(4)}`,
    };
  }

  const reasons: string[] = [];
  if (prob < reqP) reasons.push(`p=${prob.toFixed(4)} < req ${reqP.toFixed(4)}`);
  if (ev <= minEv) reasons.push(`EV=${ev >= 0 ? '+' : ''}${ev.toFixed(4)} <= ${minEv.toFixed(4)}`);
  return {
    action: 'HOLD',
    predictedProb: prob,
    breakEvenP: be,
    edge,
    expectedValue: ev,
    requiredProb: reqP,
    reason: reasons.join('; '),
  };
}
