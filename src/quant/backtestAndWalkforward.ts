import { ContractSpec, TickRecord, breakEvenProb, decideSignal } from './contracts';
import { ContractFeatureProfile, buildDataset, describeContractProfile } from './features';
import {
  EmpiricalBaseRateBaseline,
  EvaluationReport,
  Lag1MarkovBaseline,
  ManualMLP,
  evaluatePredictions,
} from './model';
import {
  HitRateStats,
  SymbolDataDiagnostics,
  computeHitRateStats,
  computeSymbolDiagnostics,
} from './statsDiagnostics';

export interface BaselineGateResult {
  passed: boolean;
  foldsBeatingBothLogLoss: number;
  foldsBeatingBothBrier: number;
  totalFolds: number;
  mlpLogLoss: number;
  markovLogLoss: number;
  baseRateLogLoss: number;
  mlpBrier: number;
  markovBrier: number;
  baseRateBrier: number;
  reason: string;
}

export interface ThresholdSweepRow {
  minEdge: number;
  nTrades: number;
  nWins: number;
  tradeRate: number;
  hitRate: number;
  hitRateCiLow: number;
  hitRateCiHigh: number;
  pValueVsBase: number;
  pValueVsBreakeven: number;
  realizedPnl: number;
  roi: number;
}

export interface FoldMetric {
  foldIndex: number;
  testSamples: number;
  mlpLogLoss: number;
  markovLogLoss: number;
  baseLogLoss: number;
  mlpBrier: number;
  markovBrier: number;
  baseBrier: number;
  mlpEce: number;
  markovEce: number;
  baseEce: number;
  mlpTrades: number;
  mlpPnl: number;
  cumMlpPnl: number;
}

export interface WalkForwardSummary {
  nFolds: number;
  totalTestSamples: number;
  featureProfile: ContractFeatureProfile;
  mlpReport: EvaluationReport;
  rawMlpReport: EvaluationReport;
  markovReport: EvaluationReport;
  baseRateReport: EvaluationReport;
  baselineGate: BaselineGateResult;
  thresholdSweep: ThresholdSweepRow[];
  folds: FoldMetric[];
  lastTrainLoss: number[];
  lastValLoss: number[];
  diagnostics: SymbolDataDiagnostics;
  oosBaseHitStats: HitRateStats;
  empiricalBaseRate: number;
  breakEvenRate: number;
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

export function evaluateBaselineGate(
  mlpReport: EvaluationReport,
  markovReport: EvaluationReport,
  baseRateReport: EvaluationReport,
  folds: readonly FoldMetric[]
): BaselineGateResult {
  const totalFolds = folds.length;
  if (totalFolds === 0) {
    return {
      passed: false,
      foldsBeatingBothLogLoss: 0,
      foldsBeatingBothBrier: 0,
      totalFolds: 0,
      mlpLogLoss: mlpReport.logLoss,
      markovLogLoss: markovReport.logLoss,
      baseRateLogLoss: baseRateReport.logLoss,
      mlpBrier: mlpReport.brierScore,
      markovBrier: markovReport.brierScore,
      baseRateBrier: baseRateReport.brierScore,
      reason: 'Zero walk-forward folds evaluated; locked to OBSERVE_ONLY.',
    };
  }

  let llWins = 0;
  let bsWins = 0;
  for (const f of folds) {
    if (f.mlpLogLoss < Math.min(f.markovLogLoss, f.baseLogLoss)) llWins += 1;
    if (f.mlpBrier < Math.min(f.markovBrier, f.baseBrier)) bsWins += 1;
  }

  const aggLlOk = mlpReport.logLoss < Math.min(markovReport.logLoss, baseRateReport.logLoss);
  const aggBsOk = mlpReport.brierScore < Math.min(markovReport.brierScore, baseRateReport.brierScore);
  const majLlOk = llWins > totalFolds / 2;
  const majBsOk = bsWins > totalFolds / 2;
  const passed = aggLlOk && aggBsOk && majLlOk && majBsOk;

  let reason: string;
  if (passed) {
    reason = `PASSED: MLP beats Base Rate and Lag-1 Markov on aggregate LL (${mlpReport.logLoss.toFixed(5)}), Brier (${mlpReport.brierScore.toFixed(5)}), and majority of folds (${llWins}/${totalFolds} LL, ${bsWins}/${totalFolds} Brier).`;
  } else {
    const failures: string[] = [];
    if (!aggLlOk) {
      failures.push(
        `agg log-loss ${mlpReport.logLoss.toFixed(5)} >= best baseline ${Math.min(markovReport.logLoss, baseRateReport.logLoss).toFixed(5)}`
      );
    }
    if (!aggBsOk) {
      failures.push(
        `agg Brier ${mlpReport.brierScore.toFixed(5)} >= best baseline ${Math.min(markovReport.brierScore, baseRateReport.brierScore).toFixed(5)}`
      );
    }
    if (!majLlOk) failures.push(`LL fold wins ${llWins}/${totalFolds} <= 50%`);
    if (!majBsOk) failures.push(`Brier fold wins ${bsWins}/${totalFolds} <= 50%`);
    reason = `FAILED (OBSERVE_ONLY): ${failures.join('; ')}`;
  }

  return {
    passed,
    foldsBeatingBothLogLoss: llWins,
    foldsBeatingBothBrier: bsWins,
    totalFolds,
    mlpLogLoss: mlpReport.logLoss,
    markovLogLoss: markovReport.logLoss,
    baseRateLogLoss: baseRateReport.logLoss,
    mlpBrier: mlpReport.brierScore,
    markovBrier: markovReport.brierScore,
    baseRateBrier: baseRateReport.brierScore,
    reason,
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
    minEdges = [0.0, 0.005, 0.01, 0.02, 0.03],
    activeMinEdge = 0.01,
    safetyBuffer = 0.0,
    minEv = 0.0,
    hiddenDims = [24, 12],
    seed = 42,
  } = options;

  const { X, y, featureNames, tickIndices } = buildDataset(ticks, spec);
  const featureProfile = describeContractProfile(spec, featureNames.length);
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

    const fMlpRep = evaluatePredictions(yTe, pMlp, payout, activeMinEdge, safetyBuffer, minEv, true);
    const fMkRep = evaluatePredictions(yTe, pMarkov, payout, activeMinEdge, safetyBuffer, minEv, true);
    const fBsRep = evaluatePredictions(yTe, pBase, payout, activeMinEdge, safetyBuffer, minEv, true);
    cumPnl += fMlpRep.realizedPnl;

    folds.push({
      foldIndex: foldIdx + 1,
      testSamples: yTe.length,
      mlpLogLoss: fMlpRep.logLoss,
      markovLogLoss: fMkRep.logLoss,
      baseLogLoss: fBsRep.logLoss,
      mlpBrier: fMlpRep.brierScore,
      markovBrier: fMkRep.brierScore,
      baseBrier: fBsRep.brierScore,
      mlpEce: fMlpRep.ece,
      markovEce: fMkRep.ece,
      baseEce: fBsRep.ece,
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

  const rawMlpReport = evaluatePredictions(allYTrue, allPMlp, payout, activeMinEdge, safetyBuffer, minEv, true);
  const markovReport = evaluatePredictions(allYTrue, allPMarkov, payout, activeMinEdge, safetyBuffer, minEv, true);
  const baseRateReport = evaluatePredictions(allYTrue, allPBase, payout, activeMinEdge, safetyBuffer, minEv, true);

  const baselineGate = evaluateBaselineGate(rawMlpReport, markovReport, baseRateReport, folds);
  const mlpReport = evaluatePredictions(
    allYTrue,
    allPMlp,
    payout,
    activeMinEdge,
    safetyBuffer,
    minEv,
    baselineGate.passed
  );

  // Descriptive threshold sensitivity only (never used for hyperparameter tuning or bypassing gate)
  const thresholdSweep: ThresholdSweepRow[] = minEdges.map((me) => {
    const rep = evaluatePredictions(allYTrue, allPMlp, payout, me, safetyBuffer, minEv, true);
    return {
      minEdge: me,
      nTrades: rep.nTrades,
      nWins: rep.nWins,
      tradeRate: rep.tradeRate,
      hitRate: rep.hitRate,
      hitRateCiLow: rep.hitRateCiLow,
      hitRateCiHigh: rep.hitRateCiHigh,
      pValueVsBase: rep.pValueVsBase,
      pValueVsBreakeven: rep.pValueVsBreakeven,
      realizedPnl: rep.realizedPnl,
      roi: rep.roi,
    };
  });

  const diagnostics = computeSymbolDiagnostics(ticks, spec.symbol);
  let yWinsTotal = 0;
  for (const yv of allYTrue) yWinsTotal += Math.round(yv);
  const empiricalBaseRate = allYTrue.length > 0 ? yWinsTotal / allYTrue.length : 0.5;
  const breakEvenRate = breakEvenProb(payout);
  const oosBaseHitStats = computeHitRateStats(yWinsTotal, allYTrue.length, empiricalBaseRate, breakEvenRate);

  return {
    nFolds: foldIdx,
    totalTestSamples: allYTrue.length,
    featureProfile,
    mlpReport,
    rawMlpReport,
    markovReport,
    baseRateReport,
    baselineGate,
    thresholdSweep,
    folds,
    lastTrainLoss,
    lastValLoss,
    diagnostics,
    oosBaseHitStats,
    empiricalBaseRate,
    breakEvenRate,
  };
}

export function serializeWalkForwardResult(
  summary: WalkForwardSummary,
  spec: ContractSpec,
  payout: number,
  extraMeta?: Record<string, unknown>
): Record<string, unknown> {
  return {
    schema_version: 1,
    generated_at_epoch: Math.floor(Date.now() / 1000),
    symbol: spec.symbol,
    spec: {
      family: spec.family,
      side: spec.side,
      symbol: spec.symbol,
      barrier: spec.barrier,
      target_digit: spec.targetDigit,
      lookback: spec.lookback,
      pip_size: spec.pipSize,
    },
    payout,
    n_folds: summary.nFolds,
    total_test_samples: summary.totalTestSamples,
    empirical_base_rate: summary.empiricalBaseRate,
    break_even_rate: summary.breakEvenRate,
    feature_profile: summary.featureProfile,
    baseline_gate: summary.baselineGate,
    mlp_report: summary.mlpReport,
    raw_mlp_report: summary.rawMlpReport,
    markov_report: summary.markovReport,
    base_rate_report: summary.baseRateReport,
    oos_base_hit_stats: summary.oosBaseHitStats,
    diagnostics: summary.diagnostics,
    folds: summary.folds,
    threshold_sweep: summary.thresholdSweep,
    ...(extraMeta ? { meta: extraMeta } : {}),
  };
}

export type StakingMode = 'flat_unit' | 'fractional_kelly' | 'isolated_martingale';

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
    mode = 'flat_unit',
    kellyFraction = 0.25,
    maxRiskPct = 0.02,
    martingaleMult = 2.0,
    minEdge = 0.01,
    safetyBuffer = 0.0,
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

    const sig = decideSignal({
      prob: probs[i],
      payout,
      minEdge,
      minEv: 0.0,
      gatePassed: true,
      safetyBuffer,
    });
    if (sig.action !== 'TRADE') continue;

    let stake = baseStake;
    if (mode === 'flat_unit') {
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
