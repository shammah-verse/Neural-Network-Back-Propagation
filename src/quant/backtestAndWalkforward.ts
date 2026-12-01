import { ContractSpec, TickRecord, decideSignal } from './contracts';
import { buildDataset } from './features';
import {
  EmpiricalBaseRateBaseline,
  EvaluationReport,
  Lag1MarkovBaseline,
  ManualMLP,
  evaluatePredictions,
} from './model';

export interface ThresholdSweepRow {
  minEdge: number;
  nTrades: number;
  tradeRate: number;
  hitRate: number;
  realizedPnl: number;
  roi: number;
}

export interface FoldMetric {
  foldIndex: number;
  testSamples: number;
  mlpLogLoss: number;
  markovLogLoss: number;
  baseLogLoss: number;
  mlpTrades: number;
  mlpPnl: number;
  cumMlpPnl: number;
}

export interface WalkForwardSummary {
  nFolds: number;
  totalTestSamples: number;
  mlpReport: EvaluationReport;
  markovReport: EvaluationReport;
  baseRateReport: EvaluationReport;
  thresholdSweep: ThresholdSweepRow[];
  folds: FoldMetric[];
  hasOutOfSampleSkill: boolean;
  lastTrainLoss: number[];
  lastValLoss: number[];
}

export function chronologicalSplit(
  X: readonly Float64Array[],
  y: readonly number[],
  tIndices: readonly number[],
  trainFrac = 0.6,
  valFrac = 0.2
) {
  const n = X.length;
  const trEnd = Math.floor(n * trainFrac);
  const valEnd = Math.floor(n * (trainFrac + valFrac));
  if (trEnd < 10 || valEnd <= trEnd || valEnd >= n) {
    throw new Error(`Dataset size ${n} too small for chronological split`);
  }
  return {
    train: { X: X.slice(0, trEnd), y: y.slice(0, trEnd), idx: tIndices.slice(0, trEnd) },
    val: { X: X.slice(trEnd, valEnd), y: y.slice(trEnd, valEnd), idx: tIndices.slice(trEnd, valEnd) },
    test: { X: X.slice(valEnd), y: y.slice(valEnd), idx: tIndices.slice(valEnd) },
  };
}

export function runWalkForward(
  ticks: readonly TickRecord[],
  spec: ContractSpec,
  payout: number,
  options: {
    trainWindow?: number;
    valWindow?: number;
    testWindow?: number;
    expanding?: boolean;
    minEdges?: number[];
    activeMinEdge?: number;
    safetyBuffer?: number;
    minEv?: number;
    hiddenDims?: number[];
    seed?: number;
  } = {}
): WalkForwardSummary {
  const {
    trainWindow = 500,
    valWindow = 150,
    testWindow = 150,
    expanding = false,
    minEdges = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05],
    activeMinEdge = 0.01,
    safetyBuffer = 0.005,
    minEv = 0.0,
    hiddenDims = [24, 12],
    seed = 42,
  } = options;

  const { X, y, tickIndices } = buildDataset(ticks, spec);
  const n = X.length;
  const minNeeded = trainWindow + valWindow + testWindow;
  if (n < minNeeded) {
    throw new Error(`Need at least ${minNeeded} feature rows for walk-forward, got ${n}`);
  }

  const allYTrue: number[] = [];
  const allPMlp: number[] = [];
  const allPMarkov: number[] = [];
  const allPBase: number[] = [];
  const folds: FoldMetric[] = [];

  let cursor = trainWindow + valWindow;
  let foldIdx = 0;
  let cumPnl = 0;
  let lastTrainLoss: number[] = [];
  let lastValLoss: number[] = [];

  while (cursor < n) {
    const testEnd = Math.min(n, cursor + testWindow);
    const trStart = expanding ? 0 : cursor - valWindow - trainWindow;
    const trEnd = cursor - valWindow;
    const valStart = trEnd;
    const valEnd = cursor;

    const XTr = X.slice(trStart, trEnd);
    const yTr = y.slice(trStart, trEnd);
    const XVal = X.slice(valStart, valEnd);
    const yVal = y.slice(valStart, valEnd);
    const XTe = X.slice(cursor, testEnd);
    const yTe = y.slice(cursor, testEnd);
    const idxTr = tickIndices.slice(trStart, trEnd);
    const idxTe = tickIndices.slice(cursor, testEnd);

    const mlp = new ManualMLP(X[0].length, hiddenDims, 'tanh', 2e-3, 1.5e-3, 'adam', seed + foldIdx);
    const hist = mlp.fit(XTr, yTr, XVal, yVal, 45, 64, 7);
    lastTrainLoss = hist.trainLoss;
    lastValLoss = hist.valLoss;
    const pMlp = mlp.predictProba(XTe);

    const base = new EmpiricalBaseRateBaseline().fit(yTr);
    const pBase = base.predictProba(yTe.length);

    const markov = new Lag1MarkovBaseline(spec).fit(ticks, idxTr, yTr);
    const pMarkov = markov.predictProba(ticks, idxTe);

    const fMlpRep = evaluatePredictions(yTe, pMlp, payout, activeMinEdge, safetyBuffer, minEv);
    const fMkRep = evaluatePredictions(yTe, pMarkov, payout, activeMinEdge, safetyBuffer, minEv);
    const fBsRep = evaluatePredictions(yTe, pBase, payout, activeMinEdge, safetyBuffer, minEv);
    cumPnl += fMlpRep.realizedPnl;

    folds.push({
      foldIndex: foldIdx + 1,
      testSamples: yTe.length,
      mlpLogLoss: fMlpRep.logLoss,
      markovLogLoss: fMkRep.logLoss,
      baseLogLoss: fBsRep.logLoss,
      mlpTrades: fMlpRep.nTrades,
      mlpPnl: fMlpRep.realizedPnl,
      cumMlpPnl: cumPnl,
    });

    allYTrue.push(...yTe);
    allPMlp.push(...pMlp);
    allPMarkov.push(...pMarkov);
    allPBase.push(...pBase);

    cursor = testEnd;
    foldIdx += 1;
    if (testEnd === n) break;
  }

  const mlpReport = evaluatePredictions(allYTrue, allPMlp, payout, activeMinEdge, safetyBuffer, minEv);
  const markovReport = evaluatePredictions(allYTrue, allPMarkov, payout, activeMinEdge, safetyBuffer, minEv);
  const baseRateReport = evaluatePredictions(allYTrue, allPBase, payout, activeMinEdge, safetyBuffer, minEv);

  const thresholdSweep: ThresholdSweepRow[] = minEdges.map((me) => {
    const rep = evaluatePredictions(allYTrue, allPMlp, payout, me, safetyBuffer, minEv);
    return {
      minEdge: me,
      nTrades: rep.nTrades,
      tradeRate: rep.tradeRate,
      hitRate: rep.hitRate,
      realizedPnl: rep.realizedPnl,
      roi: rep.roi,
    };
  });

  const hasOutOfSampleSkill =
    mlpReport.logLoss < Math.min(baseRateReport.logLoss, markovReport.logLoss) &&
    mlpReport.brierScore < Math.min(baseRateReport.brierScore, markovReport.brierScore);

  return {
    nFolds: foldIdx,
    totalTestSamples: allYTrue.length,
    mlpReport,
    markovReport,
    baseRateReport,
    thresholdSweep,
    folds,
    hasOutOfSampleSkill,
    lastTrainLoss,
    lastValLoss,
  };
}

export type StakingMode = 'flat' | 'fractional_kelly' | 'isolated_martingale';

export interface StakingOutcome {
  mode: StakingMode;
  status: 'HIT' | 'BUST' | 'TIMEOUT';
  steps: number;
  finalBankroll: number;
  maxDrawdown: number;
  peakStake: number;
  equityCurve: number[];
}

export function simulateStakingPath(
  outcomes: readonly number[],
  probs: readonly number[],
  payout: number,
  options: {
    startBankroll?: number;
    targetBankroll?: number;
    baseStake?: number;
    mode?: StakingMode;
    kellyFraction?: number;
    maxRiskPct?: number;
    martingaleMult?: number;
    minEdge?: number;
    safetyBuffer?: number;
  } = {}
): StakingOutcome {
  const {
    startBankroll = 100,
    targetBankroll = 120,
    baseStake = 1,
    mode = 'flat',
    kellyFraction = 0.25,
    maxRiskPct = 0.05,
    martingaleMult = 2.0,
    minEdge = 0.01,
    safetyBuffer = 0.005,
  } = options;

  let bankroll = startBankroll;
  let peak = bankroll;
  let maxDrawdown = 0;
  let peakStake = 0;
  let currMult = 1.0;
  let steps = 0;
  const equityCurve = [bankroll];

  for (let i = 0; i < outcomes.length; i++) {
    if (bankroll >= targetBankroll) {
      return { mode, status: 'HIT', steps, finalBankroll: bankroll, maxDrawdown, peakStake, equityCurve };
    }
    if (bankroll < baseStake) {
      return { mode, status: 'BUST', steps, finalBankroll: bankroll, maxDrawdown, peakStake, equityCurve };
    }

    const sig = decideSignal(probs[i], payout, minEdge, safetyBuffer, 0.0);
    if (sig.action !== 'TRADE') continue;

    let stake = baseStake;
    if (mode === 'flat') {
      stake = Math.min(baseStake, bankroll);
    } else if (mode === 'fractional_kelly') {
      const b = payout - 1.0;
      const fullK = Math.max(0, (probs[i] * b - (1 - probs[i])) / b);
      const frac = Math.min(maxRiskPct, kellyFraction * fullK);
      stake = Math.max(0, Math.min(bankroll, bankroll * frac));
      if (stake < 0.01) continue;
    } else {
      const desired = baseStake * currMult;
      if (desired > bankroll) {
        return { mode, status: 'BUST', steps, finalBankroll: bankroll, maxDrawdown, peakStake, equityCurve };
      }
      stake = desired;
    }

    steps += 1;
    peakStake = Math.max(peakStake, stake);
    if (outcomes[i] === 1) {
      bankroll += stake * (payout - 1.0);
      currMult = 1.0;
    } else {
      bankroll -= stake;
      currMult *= martingaleMult;
    }
    equityCurve.push(Number(bankroll.toFixed(2)));
    peak = Math.max(peak, bankroll);
    maxDrawdown = Math.max(maxDrawdown, peak - bankroll);

    if (bankroll >= targetBankroll) {
      return { mode, status: 'HIT', steps, finalBankroll: bankroll, maxDrawdown, peakStake, equityCurve };
    }
    if (bankroll < baseStake) {
      return { mode, status: 'BUST', steps, finalBankroll: bankroll, maxDrawdown, peakStake, equityCurve };
    }
  }

  return { mode, status: 'TIMEOUT', steps, finalBankroll: bankroll, maxDrawdown, peakStake, equityCurve };
}

export interface ExactDPResult {
  pHit: number;
  pBust: number;
  pTimeout: number;
  expectedSteps: number;
  expectedFinalBankroll: number;
}

export function exactMarkovDPStreakProbs(
  pWin: number,
  payout: number,
  startBankroll: number,
  targetBankroll: number,
  baseStake: number,
  maxSteps: number,
  multiplier = 1.0,
  maxStreakCap = 20
): ExactDPResult {
  if (pWin < 0 || pWin > 1) throw new Error('pWin must be in [0, 1]');
  if (payout <= 1.0) throw new Error('payout must be > 1.0');
  if (baseStake <= 0 || startBankroll <= 0 || targetBankroll <= startBankroll) {
    throw new Error('Invalid bankroll or stake bounds');
  }

  const scale = 100;
  const startC = Math.round(startBankroll * scale);
  const targetC = Math.round(targetBankroll * scale);
  const baseC = Math.round(baseStake * scale);
  const netMult = payout - 1.0;

  let dist = new Map<string, number>();
  dist.set(`${startC},0`, 1.0);

  let pHit = 0;
  let pBust = 0;
  let expectedSteps = 0;
  let expectedFinalBankroll = 0;

  for (let step = 1; step <= maxSteps; step++) {
    const nextDist = new Map<string, number>();
    for (const [key, prob] of dist.entries()) {
      if (prob <= 1e-15) continue;
      const [bankStr, streakStr] = key.split(',');
      const bankC = Number(bankStr);
      const streak = Number(streakStr);

      const stakeC = Math.round(baseC * Math.pow(multiplier, Math.min(streak, maxStreakCap)));
      if (stakeC > bankC || bankC < baseC) {
        pBust += prob;
        expectedSteps += prob * (step - 1);
        expectedFinalBankroll += prob * (bankC / scale);
        continue;
      }

      const winGain = Math.round(stakeC * netMult);
      const winBank = bankC + winGain;
      const pw = prob * pWin;
      if (winBank >= targetC) {
        pHit += pw;
        expectedSteps += pw * step;
        expectedFinalBankroll += pw * (winBank / scale);
      } else {
        const wKey = `${winBank},0`;
        nextDist.set(wKey, (nextDist.get(wKey) ?? 0) + pw);
      }

      const loseBank = bankC - stakeC;
      const pl = prob * (1 - pWin);
      const nextStreak = streak + 1;
      const nextStake = Math.round(baseC * Math.pow(multiplier, Math.min(nextStreak, maxStreakCap)));
      if (loseBank < baseC || nextStake > loseBank) {
        pBust += pl;
        expectedSteps += pl * step;
        expectedFinalBankroll += pl * (loseBank / scale);
      } else {
        const lKey = `${loseBank},${nextStreak}`;
        nextDist.set(lKey, (nextDist.get(lKey) ?? 0) + pl);
      }
    }
    dist = nextDist;
    if (dist.size === 0) break;
  }

  let pTimeout = 0;
  for (const [key, prob] of dist.entries()) {
    const bankC = Number(key.split(',')[0]);
    pTimeout += prob;
    expectedSteps += prob * maxSteps;
    expectedFinalBankroll += prob * (bankC / scale);
  }

  return {
    pHit,
    pBust,
    pTimeout,
    expectedSteps,
    expectedFinalBankroll,
  };
}
