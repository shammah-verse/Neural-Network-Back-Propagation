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

export type HoldReason =
  | 'none'
  | 'gate_failed'
  | 'below_min_edge'
  | 'below_min_ev'
  | 'stale_quote'
  | 'killed';

export type RolloutStage =
  | 'STAGE_1_WALKFORWARD'
  | 'STAGE_2_LIVE_OBSERVE'
  | 'STAGE_3_MICRO_PILOT';

export type LiveSizingMode = 'flat_unit' | 'fractional_kelly';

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
  action: 'TRADE' | 'OBSERVE' | 'HOLD';
  holdReason: HoldReason;
  predictedProb: number;
  breakEvenP: number;
  netMultipleB: number;
  edge: number;
  expectedValue: number;
  requiredProb: number;
  recommendedStake: number;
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

export function formatQuoteFixed(price: number, pipSize: number): string {
  if (!Number.isFinite(price)) {
    throw new Error(`price must be finite, got ${price}`);
  }
  if (!Number.isInteger(pipSize) || pipSize < 0 || pipSize > 8) {
    throw new Error(`pipSize must be an integer in [0, 8], got ${pipSize}`);
  }
  return price.toFixed(pipSize);
}

export function extractLastDigit(price: number, pipSize: number): number {
  const fixed = formatQuoteFixed(price, pipSize);
  return Number(fixed.charAt(fixed.length - 1));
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
  const b = payout - 1.0;
  return stake * (prob * b - (1.0 - prob));
}

export function computePositionStake(
  prob: number,
  payout: number,
  bankroll: number,
  baseStake: number,
  sizingMode: LiveSizingMode = 'flat_unit',
  kellyFraction = 0.25,
  maxStakeFraction = 0.02
): number {
  if (sizingMode === 'flat_unit') {
    return Math.min(bankroll, baseStake);
  }
  const b = payout - 1.0;
  if (b <= 0 || bankroll <= 0) return 0;
  const fullKelly = (prob * b - (1.0 - prob)) / b;
  if (fullKelly <= 0) return 0;
  const frac = Math.min(maxStakeFraction, Math.max(0, kellyFraction * fullKelly));
  return Math.round(Math.min(bankroll, bankroll * frac) * 10000) / 10000;
}

export interface SignalGateOptions {
  prob: number;
  payout: number;
  minEdge?: number;
  minEv?: number;
  gatePassed?: boolean;
  quoteAgeSec?: number;
  maxQuoteAgeSec?: number;
  safetyBuffer?: number;
  killed?: boolean;
  recommendedStake?: number;
  rolloutStage?: RolloutStage;
}

export function decideSignal(opts: SignalGateOptions): SignalDecision {
  const {
    prob,
    payout,
    minEdge = 0.01,
    minEv = 0.0,
    gatePassed = true,
    quoteAgeSec = 0.0,
    maxQuoteAgeSec = 5.0,
    safetyBuffer = 0.0,
    killed = false,
    recommendedStake = 1.0,
    rolloutStage = 'STAGE_3_MICRO_PILOT',
  } = opts;

  const be = breakEvenProb(payout);
  const b = payout - 1.0;
  const reqP = be + minEdge + safetyBuffer;
  const edge = prob - be;
  const ev = expectedValue(prob, payout, 1.0);

  if (killed) {
    return {
      action: 'HOLD',
      holdReason: 'killed',
      predictedProb: prob,
      breakEvenP: be,
      netMultipleB: b,
      edge,
      expectedValue: ev,
      requiredProb: reqP,
      recommendedStake: 0,
      reason: 'Kill-switch active; trading halted',
    };
  }

  if (!gatePassed) {
    return {
      action: 'HOLD',
      holdReason: 'gate_failed',
      predictedProb: prob,
      breakEvenP: be,
      netMultipleB: b,
      edge,
      expectedValue: ev,
      requiredProb: reqP,
      recommendedStake: 0,
      reason: 'Walk-forward baseline gate FAILED (OBSERVE_ONLY)',
    };
  }

  if (quoteAgeSec > maxQuoteAgeSec) {
    return {
      action: 'HOLD',
      holdReason: 'stale_quote',
      predictedProb: prob,
      breakEvenP: be,
      netMultipleB: b,
      edge,
      expectedValue: ev,
      requiredProb: reqP,
      recommendedStake: 0,
      reason: `Quote age ${quoteAgeSec.toFixed(2)}s > max ${maxQuoteAgeSec.toFixed(2)}s`,
    };
  }

  if (prob <= reqP) {
    return {
      action: 'HOLD',
      holdReason: 'below_min_edge',
      predictedProb: prob,
      breakEvenP: be,
      netMultipleB: b,
      edge,
      expectedValue: ev,
      requiredProb: reqP,
      recommendedStake: 0,
      reason: `p=${prob.toFixed(4)} <= req ${reqP.toFixed(4)}`,
    };
  }

  if (ev <= minEv) {
    return {
      action: 'HOLD',
      holdReason: 'below_min_ev',
      predictedProb: prob,
      breakEvenP: be,
      netMultipleB: b,
      edge,
      expectedValue: ev,
      requiredProb: reqP,
      recommendedStake: 0,
      reason: `EV=${ev >= 0 ? '+' : ''}${ev.toFixed(4)} <= min_ev ${minEv.toFixed(4)}`,
    };
  }

  if (rolloutStage !== 'STAGE_3_MICRO_PILOT') {
    return {
      action: 'OBSERVE',
      holdReason: 'none',
      predictedProb: prob,
      breakEvenP: be,
      netMultipleB: b,
      edge,
      expectedValue: ev,
      requiredProb: reqP,
      recommendedStake: 0,
      reason: `${rolloutStage} OBSERVE (would-have-traded): p=${prob.toFixed(4)} > ${reqP.toFixed(4)}, EV=${ev >= 0 ? '+' : ''}${ev.toFixed(4)}`,
    };
  }

  return {
    action: 'TRADE',
    holdReason: 'none',
    predictedProb: prob,
    breakEvenP: be,
    netMultipleB: b,
    edge,
    expectedValue: ev,
    requiredProb: reqP,
    recommendedStake,
    reason: `Gate PASSED, p=${prob.toFixed(4)} > ${reqP.toFixed(4)}, EV=${ev >= 0 ? '+' : ''}${ev.toFixed(4)} > ${minEv.toFixed(4)}`,
  };
}
