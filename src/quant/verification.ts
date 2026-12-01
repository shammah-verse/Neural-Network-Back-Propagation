import {
  ContractFamily,
  ContractSide,
  ContractSpec,
  breakEvenProb,
  computePositionStake,
  decideSignal,
  expectedValue,
  extractLastDigit,
  normalizeTicks,
} from './contracts';
import {
  DEFAULT_DERIV_WS_ENDPOINT,
  FALLBACK_DERIV_WS_ENDPOINT,
  SimulatedTickGenerator,
  buildDerivWsUrl,
  computeBackoffDelayMs,
  describeWsCloseDiagnostic,
} from './dataFeed';
import { buildDataset, buildFeatureVectorAt } from './features';
import { EvaluationReport, ManualMLP } from './model';
import {
  FoldMetric,
  chronologicalSplit,
  evaluateBaselineGate,
  exactMarkovDPStreakProbs,
  simulateStakingPath,
} from './backtestAndWalkforward';

export interface VerificationResult {
  id: string;
  name: string;
  passed: boolean;
  detail: string;
}

export function runQuantVerificationSuite(): VerificationResult[] {
  const results: VerificationResult[] = [];

  // 1. Finite-Difference Gradient Check
  try {
    const X: Float64Array[] = [];
    const y: number[] = [];
    for (let i = 0; i < 10; i++) {
      const row = new Float64Array(6);
      for (let j = 0; j < 6; j++) row[j] = ((i * 7 + j * 3) % 11) / 5 - 1.0 + 0.25;
      X.push(row);
      y.push(i % 2);
    }
    const eps = 1e-6;
    let worstRelErr = 0;
    for (const act of ['tanh', 'relu'] as const) {
      const mlp = new ManualMLP(6, [5, 4], act, 1e-2, 1e-3, 'adam', 7);
      let XCheck = X;
      if (act === 'relu') {
        let seed = 1007;
        for (let attempt = 0; attempt < 500; attempt++) {
          const { preActs } = mlp.forwardCache(XCheck);
          let minAbsZ = Infinity;
          let bothSigns = true;
          for (let l = 0; l < preActs.length - 1; l++) {
            let hasPos = false;
            let hasNeg = false;
            for (const row of preActs[l]) {
              for (let j = 0; j < row.length; j++) {
                minAbsZ = Math.min(minAbsZ, Math.abs(row[j]));
                if (row[j] > 0) hasPos = true;
                if (row[j] < 0) hasNeg = true;
              }
            }
            if (!hasPos || !hasNeg) bothSigns = false;
          }
          if (minAbsZ > 2e-2 && bothSigns) break;
          XCheck = X.map((_, rIdx) => {
            const nextRow = new Float64Array(6);
            for (let c = 0; c < 6; c++) {
              seed = (1664525 * seed + 1013904223) >>> 0;
              nextRow[c] = (seed / 4294967296) * 2.0 - 1.0 + (rIdx % 2 === 0 ? 0.15 : -0.15);
            }
            return nextRow;
          });
        }
        const { preActs } = mlp.forwardCache(XCheck);
        let minAbsZ = Infinity;
        for (let l = 0; l < preActs.length - 1; l++) {
          let hasPos = false;
          let hasNeg = false;
          for (const row of preActs[l]) {
            for (let j = 0; j < row.length; j++) {
              minAbsZ = Math.min(minAbsZ, Math.abs(row[j]));
              if (row[j] > 0) hasPos = true;
              if (row[j] < 0) hasNeg = true;
            }
          }
          if (!hasPos || !hasNeg) throw new Error('ReLU verification must include active and inactive units');
        }
        if (minAbsZ <= 1e-2) throw new Error(`ReLU pre-activation too close to zero kink: ${minAbsZ}`);
      }
      const { dW, db } = mlp.computeLossAndGrads(XCheck, y);
      for (let l = 0; l < mlp.layers.length; l++) {
        const layer = mlp.layers[l];
        for (let k = 0; k < layer.w.length; k++) {
          const orig = layer.w[k];
          layer.w[k] = orig + eps;
          const lp = mlp.computeLossAndGrads(XCheck, y).loss;
          layer.w[k] = orig - eps;
          const lm = mlp.computeLossAndGrads(XCheck, y).loss;
          layer.w[k] = orig;
          const num = (lp - lm) / (2 * eps);
          const ana = dW[l][k];
          const err = Math.abs(num - ana) / Math.max(1e-8, Math.abs(num) + Math.abs(ana));
          worstRelErr = Math.max(worstRelErr, err);
        }
        for (let k = 0; k < layer.b.length; k++) {
          const orig = layer.b[k];
          layer.b[k] = orig + eps;
          const lp = mlp.computeLossAndGrads(XCheck, y).loss;
          layer.b[k] = orig - eps;
          const lm = mlp.computeLossAndGrads(XCheck, y).loss;
          layer.b[k] = orig;
          const num = (lp - lm) / (2 * eps);
          const ana = db[l][k];
          const err = Math.abs(num - ana) / Math.max(1e-8, Math.abs(num) + Math.abs(ana));
          worstRelErr = Math.max(worstRelErr, err);
        }
      }
    }
    results.push({
      id: 'fd-grad',
      name: 'Finite-Difference Gradient Check (tanh + relu)',
      passed: worstRelErr < 1e-5,
      detail: `Max relative error = ${worstRelErr.toExponential(3)} (threshold < 1.000e-5)`,
    });
  } catch (err) {
    results.push({
      id: 'fd-grad',
      name: 'Finite-Difference Gradient Check',
      passed: false,
      detail: String(err),
    });
  }

  // 2. Zero Target Leakage & Compact Contract-Specific Feature Shapes
  try {
    const gen = new SimulatedTickGenerator(2, 99);
    const ticksOrig = gen.generateHistory(180);
    const tCheck = 120;
    const epochsMut = ticksOrig.map((tk) => tk.epoch);
    const quotesMut = ticksOrig.map((tk, idx) => (idx > tCheck ? tk.quote + 53.79 : tk.quote));
    const ticksMut = normalizeTicks(epochsMut, quotesMut, 2);

    const specs: ContractSpec[] = [
      { family: ContractFamily.OVER_UNDER, side: ContractSide.OVER, symbol: 'R_100', barrier: 4, targetDigit: 5, lookback: 12, pipSize: 2 },
      { family: ContractFamily.EVEN_ODD, side: ContractSide.EVEN, symbol: 'R_100', barrier: 4, targetDigit: 5, lookback: 12, pipSize: 2 },
      { family: ContractFamily.MATCHES_DIFFERS, side: ContractSide.MATCH, symbol: 'R_100', barrier: 4, targetDigit: 7, lookback: 12, pipSize: 2 },
      { family: ContractFamily.RISE_FALL, side: ContractSide.RISE, symbol: 'R_100', barrier: 4, targetDigit: 5, lookback: 12, pipSize: 2 },
    ];

    let maxDiff = 0;
    let chronoOk = true;
    let shapesOk = true;
    const dimCounts: string[] = [];

    for (const spec of specs) {
      const a = buildFeatureVectorAt(ticksOrig, tCheck, spec);
      const b = buildFeatureVectorAt(ticksMut, tCheck, spec);
      dimCounts.push(`${spec.family}=${a.features.length}d`);
      if (a.features.length >= 60) shapesOk = false;
      if (spec.family === ContractFamily.RISE_FALL && !a.names.includes('ret_autocorr_lag1')) shapesOk = false;
      if (spec.family === ContractFamily.MATCHES_DIFFERS && !a.names.includes('ticks_since_match_norm')) shapesOk = false;
      for (let i = 0; i < a.features.length; i++) maxDiff = Math.max(maxDiff, Math.abs(a.features[i] - b.features[i]));
      const ds = buildDataset(ticksOrig, spec);
      const sp = chronologicalSplit(ds.X, ds.y, ds.tickIndices);
      if (Math.max(...sp.train.idx) >= Math.min(...sp.val.idx) || Math.max(...sp.val.idx) >= Math.min(...sp.test.idx)) {
        chronoOk = false;
      }
    }
    results.push({
      id: 'zero-leakage',
      name: 'Contract Feature Shapes & Zero Future-Tick Leakage',
      passed: maxDiff === 0 && chronoOk && shapesOk,
      detail: `Mutation delta=${maxDiff}; compact dims (${dimCounts.join(', ')}); chronological=${chronoOk}`,
    });
  } catch (err) {
    results.push({
      id: 'zero-leakage',
      name: 'Contract Feature Shapes & Zero Future-Tick Leakage',
      passed: false,
      detail: String(err),
    });
  }

  // 3. Baseline Gatekeeping, EV Gating, Fractional Kelly & Kill-Switch / DP Checks
  try {
    const d1 = extractLastDigit(1234.56, 2);
    const d2 = extractLastDigit(0.9874, 4);
    const payout = 1.953;
    const be = breakEvenProb(payout);
    const evAtBe = expectedValue(be, payout, 1.0);

    const gateHold = decideSignal({ prob: 0.85, payout, minEdge: 0.01, minEv: 0.0, gatePassed: false });
    const staleHold = decideSignal({
      prob: 0.85,
      payout,
      minEdge: 0.01,
      minEv: 0.0,
      gatePassed: true,
      quoteAgeSec: 8.0,
      maxQuoteAgeSec: 5.0,
    });
    const edgeHold = decideSignal({ prob: be + 0.005, payout, minEdge: 0.01, minEv: 0.0, gatePassed: true });
    const evHold = decideSignal({ prob: be + 0.02, payout, minEdge: 0.01, minEv: 0.1, gatePassed: true });
    const killedHold = decideSignal({ prob: 0.85, payout, minEdge: 0.01, minEv: 0.0, gatePassed: true, killed: true });
    const tradeOk = decideSignal({ prob: be + 0.03, payout, minEdge: 0.01, minEv: 0.01, gatePassed: true });

    const kellyStake = computePositionStake(0.9, payout, 100, 1, 'fractional_kelly', 0.5, 0.02);

    const dummyRep = (ll: number, bs: number): EvaluationReport => ({
      nSamples: 200,
      nTrades: 0,
      tradeRate: 0,
      hitRate: 0,
      logLoss: ll,
      brierScore: bs,
      ece: 0.01,
      bins: [],
      realizedPnl: 0,
      roi: 0,
    });
    const folds: FoldMetric[] = [
      {
        foldIndex: 1,
        testSamples: 200,
        mlpLogLoss: 0.701,
        markovLogLoss: 0.692,
        baseLogLoss: 0.693,
        mlpBrier: 0.252,
        markovBrier: 0.249,
        baseBrier: 0.25,
        mlpEce: 0.02,
        markovEce: 0.01,
        baseEce: 0.01,
        mlpTrades: 0,
        mlpPnl: 0,
        cumMlpPnl: 0,
      },
    ];
    const gateFail = evaluateBaselineGate(dummyRep(0.701, 0.252), dummyRep(0.692, 0.249), dummyRep(0.693, 0.25), folds);

    const dp = exactMarkovDPStreakProbs(0.486, 1.953, 10, 13, 1, 12, 2.0);
    const sumProb = dp.pHit + dp.pBust + dp.pTimeout;

    const bustSim = simulateStakingPath([0, 0, 0, 0, 0], [0.6, 0.6, 0.6, 0.6, 0.6], 1.95, {
      startBankroll: 3,
      targetBankroll: 6,
      baseStake: 1,
      mode: 'isolated_martingale',
    });

    const ok =
      d1 === 6 &&
      d2 === 4 &&
      Math.abs(evAtBe) < 1e-10 &&
      gateHold.action === 'HOLD' &&
      gateHold.holdReason === 'gate_failed' &&
      staleHold.holdReason === 'stale_quote' &&
      edgeHold.holdReason === 'below_min_edge' &&
      evHold.holdReason === 'below_min_ev' &&
      killedHold.holdReason === 'killed' &&
      tradeOk.action === 'TRADE' &&
      tradeOk.holdReason === 'none' &&
      Math.abs(kellyStake - 2.0) < 1e-4 &&
      !gateFail.passed &&
      Math.abs(sumProb - 1.0) < 1e-9 &&
      bustSim.status === 'BUST';

    results.push({
      id: 'gate-ev-kelly-dp',
      name: 'Baseline Gate, EV/Latency Gating, Kelly Clamp & Kill-Switch',
      passed: ok,
      detail: `GateFail=${!gateFail.passed}, HoldReasons=ok, KellyClamp=$${kellyStake.toFixed(2)}, DP=${sumProb.toFixed(8)}`,
    });
  } catch (err) {
    results.push({
      id: 'gate-ev-kelly-dp',
      name: 'Baseline Gate, EV/Latency Gating, Kelly Clamp & Kill-Switch',
      passed: false,
      detail: String(err),
    });
  }

  // 4. WebSocket URL Normalization, Backoff Jitter & Handshake Diagnostics
  try {
    const primary = buildDerivWsUrl(DEFAULT_DERIV_WS_ENDPOINT, '1089');
    const override = buildDerivWsUrl(`${FALLBACK_DERIV_WS_ENDPOINT}?app_id=old`, '9999');
    const d0 = computeBackoffDelayMs(0, 800, 15000, 0.25, () => 0.0);
    const d1 = computeBackoffDelayMs(0, 800, 15000, 0.25, () => 1.0);
    const dMax = computeBackoffDelayMs(10, 800, 15000, 0.25, () => 1.0);
    const diag520 = describeWsCloseDiagnostic(1006, '', true, primary.endpoint, primary.appId);
    const wsOk =
      primary.url === 'wss://ws.derivws.com/websockets/v3?app_id=1089' &&
      override.url === 'wss://ws.binaryws.com/websockets/v3?app_id=9999' &&
      d0 >= 200 &&
      d0 < d1 &&
      dMax <= 15000 &&
      diag520.summary.includes('1006') &&
      diag520.hint.includes('520');

    results.push({
      id: 'ws-resilience',
      name: 'WebSocket URL Config, Bounded Backoff & Handshake Diagnostics',
      passed: wsOk,
      detail: `primary=${primary.endpoint}, backoff=[${d0}ms..${dMax}ms], diag1006=ok`,
    });
  } catch (err) {
    results.push({
      id: 'ws-resilience',
      name: 'WebSocket URL Config, Bounded Backoff & Handshake Diagnostics',
      passed: false,
      detail: String(err),
    });
  }

  return results;
}
