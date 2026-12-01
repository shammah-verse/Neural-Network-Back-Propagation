import {
  ContractFamily,
  ContractSide,
  ContractSpec,
  breakEvenProb,
  decideSignal,
  expectedValue,
  extractLastDigit,
  normalizeTicks,
} from './contracts';
import { SimulatedTickGenerator } from './dataFeed';
import { buildDataset, buildFeatureVectorAt } from './features';
import { ManualMLP } from './model';
import {
  chronologicalSplit,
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
      const { dW, db } = mlp.computeLossAndGrads(X, y);
      for (let l = 0; l < mlp.layers.length; l++) {
        const layer = mlp.layers[l];
        for (let k = 0; k < layer.w.length; k++) {
          const orig = layer.w[k];
          layer.w[k] = orig + eps;
          const lp = mlp.computeLossAndGrads(X, y).loss;
          layer.w[k] = orig - eps;
          const lm = mlp.computeLossAndGrads(X, y).loss;
          layer.w[k] = orig;
          const num = (lp - lm) / (2 * eps);
          const ana = dW[l][k];
          const err = Math.abs(num - ana) / Math.max(1e-8, Math.abs(num) + Math.abs(ana));
          worstRelErr = Math.max(worstRelErr, err);
        }
        for (let k = 0; k < layer.b.length; k++) {
          const orig = layer.b[k];
          layer.b[k] = orig + eps;
          const lp = mlp.computeLossAndGrads(X, y).loss;
          layer.b[k] = orig - eps;
          const lm = mlp.computeLossAndGrads(X, y).loss;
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

  // 2. Zero Target Leakage Check
  try {
    const gen = new SimulatedTickGenerator(2, 99);
    const ticksOrig = gen.generateHistory(180);
    const tCheck = 120;
    const epochsMut = ticksOrig.map((tk) => tk.epoch);
    const quotesMut = ticksOrig.map((tk, idx) => (idx > tCheck ? tk.quote + 53.79 : tk.quote));
    const ticksMut = normalizeTicks(epochsMut, quotesMut, 2);

    const specs: ContractSpec[] = [
      { family: ContractFamily.OVER_UNDER, side: ContractSide.OVER, symbol: 'R_100', barrier: 4, targetDigit: 5, lookback: 15, pipSize: 2 },
      { family: ContractFamily.EVEN_ODD, side: ContractSide.EVEN, symbol: 'R_100', barrier: 4, targetDigit: 5, lookback: 15, pipSize: 2 },
      { family: ContractFamily.MATCHES_DIFFERS, side: ContractSide.MATCH, symbol: 'R_100', barrier: 4, targetDigit: 7, lookback: 15, pipSize: 2 },
      { family: ContractFamily.RISE_FALL, side: ContractSide.RISE, symbol: 'R_100', barrier: 4, targetDigit: 5, lookback: 15, pipSize: 2 },
    ];

    let maxDiff = 0;
    let chronoOk = true;
    for (const spec of specs) {
      const a = buildFeatureVectorAt(ticksOrig, tCheck, spec).features;
      const b = buildFeatureVectorAt(ticksMut, tCheck, spec).features;
      for (let i = 0; i < a.length; i++) maxDiff = Math.max(maxDiff, Math.abs(a[i] - b[i]));
      const ds = buildDataset(ticksOrig, spec);
      const sp = chronologicalSplit(ds.X, ds.y, ds.tickIndices);
      if (Math.max(...sp.train.idx) >= Math.min(...sp.val.idx) || Math.max(...sp.val.idx) >= Math.min(...sp.test.idx)) {
        chronoOk = false;
      }
    }
    results.push({
      id: 'zero-leakage',
      name: 'Zero Future-Tick Leakage & Chronological Split',
      passed: maxDiff === 0 && chronoOk,
      detail: `Future-mutation delta = ${maxDiff} across all 4 contract families; chronological order = ${chronoOk}`,
    });
  } catch (err) {
    results.push({
      id: 'zero-leakage',
      name: 'Zero Future-Tick Leakage & Chronological Split',
      passed: false,
      detail: String(err),
    });
  }

  // 3. Break-Even, EV, Signal Gate, and Exact DP Conservation
  try {
    const d1 = extractLastDigit(1234.56, 2);
    const d2 = extractLastDigit(0.9874, 4);
    const payout = 1.953;
    const be = breakEvenProb(payout);
    const evAtBe = expectedValue(be, payout, 1.0);
    const hold = decideSignal(be + 0.005, payout, 0.01, 0.005, 0.0);
    const trade = decideSignal(be + 0.02, payout, 0.01, 0.005, 0.0);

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
      hold.action === 'HOLD' &&
      trade.action === 'TRADE' &&
      Math.abs(sumProb - 1.0) < 1e-9 &&
      bustSim.status === 'BUST';

    results.push({
      id: 'math-dp',
      name: 'Break-Even, EV Gating & Exact Markov DP Conservation',
      passed: ok,
      detail: `BE=${be.toFixed(5)}, EV(BE)=${evAtBe.toFixed(8)}, DP sum=${sumProb.toFixed(10)}, Bust=${bustSim.status}`,
    });
  } catch (err) {
    results.push({
      id: 'math-dp',
      name: 'Break-Even, EV Gating & Exact Markov DP Conservation',
      passed: false,
      detail: String(err),
    });
  }

  return results;
}
