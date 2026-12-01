import {
  ContractFamily,
  ContractSide,
  ContractSpec,
  DEFAULT_PIP_SIZES,
  breakEvenProb,
  computePositionStake,
  decideSignal,
  expectedValue,
  extractLastDigit,
  formatQuoteFixed,
  normalizeTicks,
} from './contracts';
import {
  DEFAULT_DERIV_WS_ENDPOINT,
  DerivWebSocketClient,
  FALLBACK_DERIV_WS_ENDPOINT,
  LEGACY_DERIV_WS_ENDPOINT,
  SimulatedTickGenerator,
  buildDerivWsUrl,
  computeBackoffDelayMs,
  describeWsCloseDiagnostic,
  formatCollectedTicksCsv,
  isLegacyV3Endpoint,
  mergeDeduplicatedTicks,
  parseCollectedTicksCsv,
} from './dataFeed';
import { buildDataset, buildFeatureVectorAt } from './features';
import { EvaluationReport, ManualMLP } from './model';
import {
  FoldMetric,
  chronologicalSplit,
  evaluateBaselineGate,
  exactMarkovDPStreakProbs,
  runWalkForward,
  serializeWalkForwardResult,
  simulateStakingPath,
} from './backtestAndWalkforward';
import {
  chi2Survival,
  computeSymbolDiagnostics,
  exactBinomialPValue,
  wilsonCI,
} from './statsDiagnostics';
import {
  DigitSoftmaxMLP,
  UNIFORM_10_LOG_LOSS,
  buildDigitSoftmaxDataset,
  marginalizeDigitProbs,
  runDigitSoftmaxComparison,
} from './digitSoftmax';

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
      nWins: 0,
      tradeRate: 0,
      hitRate: 0,
      hitRateCiLow: 0,
      hitRateCiHigh: 0,
      pValueVsBase: 1,
      pValueVsBreakeven: 1,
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
    const primary = buildDerivWsUrl(`${DEFAULT_DERIV_WS_ENDPOINT}?app_id=999`, '1089');
    const legacy = buildDerivWsUrl(LEGACY_DERIV_WS_ENDPOINT, '1089');
    const override = buildDerivWsUrl(`${FALLBACK_DERIV_WS_ENDPOINT}?app_id=old`, '9999');
    const d0 = computeBackoffDelayMs(0, 800, 15000, 0.25, () => 0.0);
    const d1 = computeBackoffDelayMs(0, 800, 15000, 0.25, () => 1.0);
    const dMax = computeBackoffDelayMs(10, 800, 15000, 0.25, () => 1.0);
    const diag1006 = describeWsCloseDiagnostic(1006, '', true, legacy.endpoint, legacy.appId);
    const wsOk =
      primary.url === 'wss://api.derivws.com/trading/v1/options/ws/public' &&
      primary.appId === '' &&
      !isLegacyV3Endpoint(primary.endpoint) &&
      legacy.url === 'wss://ws.derivws.com/websockets/v3?app_id=1089' &&
      isLegacyV3Endpoint(legacy.endpoint) &&
      override.url === 'wss://ws.binaryws.com/websockets/v3?app_id=9999' &&
      d0 >= 200 &&
      d0 < d1 &&
      dMax <= 15000 &&
      diag1006.summary.includes('1006') &&
      diag1006.hint.includes('520');

    results.push({
      id: 'ws-resilience',
      name: 'WebSocket URL Config (Public vs Legacy), Bounded Backoff & Diagnostics',
      passed: wsOk,
      detail: `primary=${primary.url}, legacy=${legacy.url}, backoff=[${d0}ms..${dMax}ms]`,
    });
  } catch (err) {
    results.push({
      id: 'ws-resilience',
      name: 'WebSocket URL Config, Bounded Backoff & Handshake Diagnostics',
      passed: false,
      detail: String(err),
    });
  }

  // 5. Phase 2 Rollout-Stage Gating, Exact Fixed-Decimal Digit Extraction & Tick CSV Deduplication
  try {
    const payout = 1.953;
    const be = breakEvenProb(payout);
    const s1 = decideSignal({
      prob: be + 0.05,
      payout,
      minEdge: 0.01,
      minEv: 0.0,
      gatePassed: true,
      recommendedStake: 2.0,
      rolloutStage: 'STAGE_1_WALKFORWARD',
    });
    const s2 = decideSignal({
      prob: be + 0.05,
      payout,
      minEdge: 0.01,
      minEv: 0.0,
      gatePassed: true,
      recommendedStake: 2.0,
      rolloutStage: 'STAGE_2_LIVE_OBSERVE',
    });
    const s3 = decideSignal({
      prob: be + 0.05,
      payout,
      minEdge: 0.01,
      minEv: 0.0,
      gatePassed: true,
      recommendedStake: 2.0,
      rolloutStage: 'STAGE_3_MICRO_PILOT',
    });

    const stageOk =
      s1.action === 'OBSERVE' &&
      s1.holdReason === 'none' &&
      s1.recommendedStake === 0 &&
      s2.action === 'OBSERVE' &&
      s2.holdReason === 'none' &&
      s2.recommendedStake === 0 &&
      s3.action === 'TRADE' &&
      s3.recommendedStake === 2.0;

    let digitsOk =
      formatQuoteFixed(1234.5, 2) === '1234.50' &&
      extractLastDigit(1234.50, 2) === 0 &&
      extractLastDigit(1.245, 2) === 5 &&
      extractLastDigit(1234.0, 0) === 4;

    for (const [sym, pip] of Object.entries(DEFAULT_PIP_SIZES)) {
      const zeroFixed = formatQuoteFixed(100.0, pip);
      if (zeroFixed.split('.')[1]?.length !== pip) digitsOk = false;
      if (extractLastDigit(100.0, pip) !== 0) digitsOk = false;
      const sevenVal = 100.0 + 7 * Math.pow(10, -pip);
      if (extractLastDigit(sevenVal, pip) !== 7) {
        digitsOk = false;
        throw new Error(`Digit mismatch for ${sym}`);
      }
    }

    const baseTicks = normalizeTicks([100, 102, 104], [1234.5, 1234.57, 1234.6], 2);
    const merged = mergeDeduplicatedTicks(
      baseTicks,
      normalizeTicks([104, 103, 106], [1234.6, 1234.59, 1234.68], 2)
    );
    const csv = formatCollectedTicksCsv('R_100', merged.ticks, ['history', 'history', 'history', 'live']);
    const parsed = parseCollectedTicksCsv(csv);
    const csvLines = csv.split('\n');
    const storeOk =
      merged.ticks.length === 4 &&
      merged.skippedDuplicates === 1 &&
      merged.rejectedOutOfOrder === 1 &&
      csvLines[0] === 'symbol,epoch,quote_str,pip_size,digit,source' &&
      csvLines[1] === 'R_100,100,1234.50,2,0,history' &&
      parsed.ticks.length === 4;

    results.push({
      id: 'phase2-safety-data',
      name: 'Rollout Stage Safety (OBSERVE vs TRADE), Fixed-Decimal Digits & Tick CSV Dedup',
      passed: stageOk && digitsOk && storeOk,
      detail: `stageOk=${stageOk}, digitsOk=${digitsOk}, storeOk=${storeOk} (dedup=${merged.skippedDuplicates}, ooo=${merged.rejectedOutOfOrder})`,
    });
  } catch (err) {
    results.push({
      id: 'phase2-safety-data',
      name: 'Rollout Stage Safety, Fixed-Decimal Digits & Tick CSV Dedup',
      passed: false,
      detail: String(err),
    });
  }

  // 6. Phase 3 Statistical Diagnostics, Binomial/Wilson Tests & <= ~5% i.i.d. False-Rejection Rate
  try {
    const mathOk =
      Math.abs(chi2Survival(3.8414588, 1) - 0.05) < 1e-4 &&
      Math.abs(chi2Survival(16.9189776, 9) - 0.05) < 1e-4 &&
      Math.abs(exactBinomialPValue(5, 10, 0.5) - 1.0) < 1e-9 &&
      Math.abs(exactBinomialPValue(9, 10, 0.5) - 22 / 1024) < 1e-9;

    const [ciLo, ciHi] = wilsonCI(50, 100);
    const ciOk = ciLo > 0.4 && ciHi < 0.6 && Math.abs(ciLo + ciHi - 1.0) < 1e-9;

    const biasedQuotes = Array.from({ length: 600 }, (_, i) => 100.0 + 0.01 * (i % 3));
    const biasedTicks = normalizeTicks(
      Array.from({ length: 600 }, (_, i) => 1000 + i),
      biasedQuotes,
      2
    );
    const biasedDiag = computeSymbolDiagnostics(biasedTicks, 'BIASED');
    const biasDetected = biasedDiag.uniformPValue < 1e-6 && biasedDiag.transitionPValue < 1e-6;

    const acTicks = new SimulatedTickGenerator(2, 11, 1000.0, 0.35).generateHistory(800);
    const acDiag = computeSymbolDiagnostics(acTicks, 'R_100');
    const acDetected = acDiag.returnAutocorrLags[0] > 0.15 && acDiag.returnLjungBoxPValue < 1e-4;

    const nRuns = 100;
    let rejUni = 0;
    let rejRet = 0;
    let rejDig = 0;
    let rejTrans = 0;
    for (let s = 1; s <= nRuns; s++) {
      const tk = new SimulatedTickGenerator(2, s * 17 + 3, 1000.0, 0.0).generateHistory(1200);
      const d = computeSymbolDiagnostics(tk, 'R_100');
      if (d.uniformPValue < 0.05) rejUni += 1;
      if (d.returnLjungBoxPValue < 0.05) rejRet += 1;
      if (d.digitLjungBoxPValue < 0.05) rejDig += 1;
      if (d.transitionPValue < 0.05) rejTrans += 1;
    }
    const falseRejectionOk = rejUni <= 9 && rejRet <= 9 && rejDig <= 9 && rejTrans <= 9;

    const wfTicks = new SimulatedTickGenerator(2, 42, 1000.0, 0.0).generateHistory(1000);
    const wfSpec: ContractSpec = {
      family: ContractFamily.OVER_UNDER,
      side: ContractSide.OVER,
      symbol: 'R_100',
      barrier: 4,
      targetDigit: 5,
      lookback: 12,
      pipSize: 2,
    };
    const wf = runWalkForward(wfTicks, wfSpec, 1.95, {
      trainWindow: 400,
      valWindow: 100,
      testWindow: 100,
    });
    const serialized = serializeWalkForwardResult(wf, wfSpec, 1.95);
    const wfOk =
      wf.diagnostics.nTicks === 1000 &&
      wf.thresholdSweep[0].pValueVsBase >= 0 &&
      wf.thresholdSweep[0].pValueVsBase <= 1 &&
      Boolean(serialized.diagnostics) &&
      Boolean(serialized.raw_mlp_report);

    results.push({
      id: 'phase3-stats-diagnostics',
      name: 'Statistical Diagnostics (Uniform/LB/10x10), Binomial/Wilson & <= ~5% i.i.d. Rejection',
      passed: mathOk && ciOk && biasDetected && acDetected && falseRejectionOk && wfOk,
      detail: `iid_rej(100): uni=${rejUni}%, retLB=${rejRet}%, digLB=${rejDig}%, trans=${rejTrans}%`,
    });
  } catch (err) {
    results.push({
      id: 'phase3-stats-diagnostics',
      name: 'Statistical Diagnostics, Binomial/Wilson & <= ~5% i.i.d. Rejection',
      passed: false,
      detail: String(err),
    });
  }

  // 7. Phase 4 DigitSoftmaxMLP: 10-Class FD Gradients, Marginalization, Checkpoint Roundtrip & Head-to-Head
  try {
    const X: Float64Array[] = [];
    const yDig: number[] = [];
    for (let i = 0; i < 8; i++) {
      const row = new Float64Array(20);
      for (let j = 0; j < 20; j++) row[j] = ((i * 5 + j * 3) % 9) / 4 - 1.0 + 0.12;
      X.push(row);
      yDig.push((i * 3 + 1) % 10);
    }

    const eps = 1e-6;
    let worstRelErr = 0;
    for (const act of ['tanh', 'relu'] as const) {
      const model = new DigitSoftmaxMLP(2, [6, 4], act, 1e-2, 1e-3, 'adam', 19);
      let XCheck = X;
      if (act === 'relu') {
        let seed = 2019;
        for (let attempt = 0; attempt < 500; attempt++) {
          const { preActs } = model.forwardCache(XCheck);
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
            const nextRow = new Float64Array(20);
            for (let c = 0; c < 20; c++) {
              seed = (1664525 * seed + 1013904223) >>> 0;
              nextRow[c] = (seed / 4294967296) * 2.0 - 1.0 + (rIdx % 2 === 0 ? 0.15 : -0.15);
            }
            return nextRow;
          });
        }
      }

      const { probs } = model.forwardCache(XCheck);
      for (const row of probs) {
        let sum = 0;
        for (let d = 0; d < 10; d++) sum += row[d];
        if (Math.abs(sum - 1.0) > 1e-10) throw new Error(`Softmax row sum != 1: ${sum}`);
      }

      const { dW, db } = model.computeLossAndGrads(XCheck, yDig);
      for (let l = 0; l < model.layers.length; l++) {
        const layer = model.layers[l];
        for (let k = 0; k < layer.w.length; k++) {
          const orig = layer.w[k];
          layer.w[k] = orig + eps;
          const lp = model.computeLossAndGrads(XCheck, yDig).loss;
          layer.w[k] = orig - eps;
          const lm = model.computeLossAndGrads(XCheck, yDig).loss;
          layer.w[k] = orig;
          const numG = (lp - lm) / (2 * eps);
          const anaG = dW[l][k];
          const rel = Math.abs(numG - anaG) / Math.max(1e-8, Math.abs(numG) + Math.abs(anaG));
          worstRelErr = Math.max(worstRelErr, rel);
        }
        for (let j = 0; j < layer.b.length; j++) {
          const orig = layer.b[j];
          layer.b[j] = orig + eps;
          const lp = model.computeLossAndGrads(XCheck, yDig).loss;
          layer.b[j] = orig - eps;
          const lm = model.computeLossAndGrads(XCheck, yDig).loss;
          layer.b[j] = orig;
          const numG = (lp - lm) / (2 * eps);
          const anaG = db[l][j];
          const rel = Math.abs(numG - anaG) / Math.max(1e-8, Math.abs(numG) + Math.abs(anaG));
          worstRelErr = Math.max(worstRelErr, rel);
        }
      }
    }

    const p10 = [new Float64Array([0.05, 0.08, 0.12, 0.10, 0.15, 0.11, 0.09, 0.13, 0.07, 0.10])];
    const mkSpec = (family: ContractFamily, side: ContractSide, barrier = 4, targetDigit = 7): ContractSpec => ({
      family,
      side,
      symbol: 'R_100',
      barrier,
      targetDigit,
      lookback: 12,
      pipSize: 2,
    });
    const mOver = marginalizeDigitProbs(p10, mkSpec(ContractFamily.OVER_UNDER, ContractSide.OVER, 4))[0];
    const mUnder = marginalizeDigitProbs(p10, mkSpec(ContractFamily.OVER_UNDER, ContractSide.UNDER, 4))[0];
    const mEven = marginalizeDigitProbs(p10, mkSpec(ContractFamily.EVEN_ODD, ContractSide.EVEN))[0];
    const mOdd = marginalizeDigitProbs(p10, mkSpec(ContractFamily.EVEN_ODD, ContractSide.ODD))[0];
    const mMatch = marginalizeDigitProbs(p10, mkSpec(ContractFamily.MATCHES_DIFFERS, ContractSide.MATCH, 4, 7))[0];
    const mDiff = marginalizeDigitProbs(p10, mkSpec(ContractFamily.MATCHES_DIFFERS, ContractSide.DIFF, 4, 7))[0];
    let riseThrows = false;
    try {
      marginalizeDigitProbs(p10, mkSpec(ContractFamily.RISE_FALL, ContractSide.RISE));
    } catch {
      riseThrows = true;
    }
    const margOk =
      Math.abs(mOver - 0.5) < 1e-12 &&
      Math.abs(mUnder - 0.35) < 1e-12 &&
      Math.abs(mEven - 0.48) < 1e-12 &&
      Math.abs(mOdd - 0.52) < 1e-12 &&
      Math.abs(mMatch - 0.13) < 1e-12 &&
      Math.abs(mDiff - 0.87) < 1e-12 &&
      riseThrows;

    const simTicks = new SimulatedTickGenerator(2, 42, 1000.0, 0.0).generateHistory(1000);
    const ds = buildDigitSoftmaxDataset(simTicks, 12);
    const ckptModel = new DigitSoftmaxMLP(12, [16, 8], 'tanh', 2e-3, 1.5e-3, 'adam', 42);
    ckptModel.fit(
      ds.X.slice(0, 600),
      ds.yDigits.slice(0, 600),
      ds.X.slice(600, 750),
      ds.yDigits.slice(600, 750),
      15,
      64,
      5,
      [simTicks[ds.tickIndices[0]].epoch, simTicks[ds.tickIndices[599]].epoch]
    );
    const predBefore = ckptModel.predictProba(ds.X.slice(750, 800));
    const jsonText = JSON.stringify(ckptModel.toJSON());
    const reloaded = DigitSoftmaxMLP.fromJSON(JSON.parse(jsonText));
    const predAfter = reloaded.predictProba(ds.X.slice(750, 800));
    let maxDiff = 0;
    for (let i = 0; i < predBefore.length; i++) {
      for (let d = 0; d < 10; d++) {
        maxDiff = Math.max(maxDiff, Math.abs(predBefore[i][d] - predAfter[i][d]));
      }
    }
    const ckptOk =
      reloaded.trainEpochStart === simTicks[ds.tickIndices[0]].epoch &&
      reloaded.trainEpochEnd === simTicks[ds.tickIndices[599]].epoch &&
      reloaded.nTrainSamples === 600 &&
      maxDiff < 1e-12;

    const comp = runDigitSoftmaxComparison(simTicks, mkSpec(ContractFamily.OVER_UNDER, ContractSide.OVER, 4), 1.95, {
      trainWindow: 400,
      valWindow: 100,
      testWindow: 100,
      seed: 42,
    });
    const compOk =
      comp.nFolds >= 4 &&
      comp.totalTestSamples === comp.softmaxMulticlass.nSamples &&
      Math.abs(comp.uniformMulticlass.logLoss - UNIFORM_10_LOG_LOSS) < 1e-6 &&
      comp.binaryMlpGate.totalFolds === comp.softmaxMarginalizedGate.totalFolds;

    results.push({
      id: 'phase4-digit-softmax',
      name: '10-Class DigitSoftmaxMLP (FD Grads, Marginalization, Checkpoint & Head-to-Head)',
      passed: worstRelErr < 1e-5 && margOk && ckptOk && compOk,
      detail: `maxRelErr=${worstRelErr.toExponential(2)}, margOk=${margOk}, ckptDiff=${maxDiff.toExponential(1)}, folds=${comp.nFolds}`,
    });
  } catch (err) {
    results.push({
      id: 'phase4-digit-softmax',
      name: '10-Class DigitSoftmaxMLP (FD Grads, Marginalization, Checkpoint & Head-to-Head)',
      passed: false,
      detail: String(err),
    });
  }

  return results;
}

export async function runAsyncConnectionVerificationSuite(): Promise<VerificationResult[]> {
  const results: VerificationResult[] = [];

  class MockSocket {
    static OPEN = 1;
    static CONNECTING = 0;
    static CLOSED = 3;
    readyState = 0;
    onopen: (() => void) | null = null;
    onmessage: ((ev: { data: string }) => void) | null = null;
    onerror: (() => void) | null = null;
    onclose: ((ev: { code: number; reason: string; wasClean: boolean }) => void) | null = null;
    sent: Array<Record<string, unknown>> = [];
    onSend?: (payload: Record<string, unknown>, sock: MockSocket) => void;

    constructor(onSend?: (payload: Record<string, unknown>, sock: MockSocket) => void) {
      this.onSend = onSend;
      setTimeout(() => {
        if (this.readyState === 3) return;
        this.readyState = 1;
        this.onopen?.();
      }, 2);
    }

    send(raw: string): void {
      const parsed = JSON.parse(raw) as Record<string, unknown>;
      this.sent.push(parsed);
      this.onSend?.(parsed, this);
    }

    emitMessage(msg: Record<string, unknown>): void {
      this.onmessage?.({ data: JSON.stringify(msg) });
    }

    close(code = 1000, reason = ''): void {
      if (this.readyState === 3) return;
      this.readyState = 3;
      this.onclose?.({ code, reason, wasClean: code === 1000 });
    }
  }

  // 1. Single multiplexed socket + req_id routing + active_symbols pip_size + in-flight rejection on close
  try {
    let socketsCreated = 0;
    let activeSock: MockSocket | null = null;
    let closeOnProposal = false;

    const client = new DerivWebSocketClient('1089', DEFAULT_DERIV_WS_ENDPOINT, {
      maxRetries: 0,
      requestTimeoutMs: 2000,
      keepaliveIntervalMs: 60000,
      paginationDelayMs: 5,
      wsFactory: () => {
        socketsCreated += 1;
        activeSock = new MockSocket((payload, sock) => {
          const reqId = payload.req_id as number;
          if ('active_symbols' in payload) {
            setTimeout(() => {
              sock.emitMessage({
                msg_type: 'active_symbols',
                req_id: reqId,
                active_symbols: [{ underlying_symbol: 'R_75', pip_size: 0.0001 }],
              });
            }, 2);
          } else if ('ticks_history' in payload) {
            setTimeout(() => {
              sock.emitMessage({
                msg_type: 'history',
                req_id: reqId,
                pip_size: 4,
                history: { times: [100, 102], prices: [12.3456, 12.3457] },
              });
            }, 2);
          } else if ('proposal' in payload) {
            if (closeOnProposal) {
              setTimeout(() => sock.close(1006, 'dropped mid-request'), 3);
            } else {
              setTimeout(() => {
                sock.emitMessage({
                  msg_type: 'proposal',
                  req_id: reqId,
                  proposal: { ask_price: 1.0, payout: 1.95, date_start: 102 },
                });
              }, 2);
            }
          }
        });
        return activeSock as unknown as WebSocket;
      },
    });

    const spec: ContractSpec = {
      family: ContractFamily.EVEN_ODD,
      side: ContractSide.EVEN,
      symbol: 'R_75',
      barrier: 4,
      targetDigit: 5,
      lookback: 12,
      pipSize: 4,
    };
    const [histRes, propRes] = await Promise.all([
      client.fetchTicksHistory('R_75', 2),
      client.fetchProposal(spec, 1.0),
    ]);

    closeOnProposal = true;
    let rejectedCleanly = false;
    const tStart = Date.now();
    try {
      await client.fetchProposal(spec, 1.0);
    } catch {
      rejectedCleanly = Date.now() - tStart < 1000;
    }
    client.close();

    const ok =
      socketsCreated === 1 &&
      histRes.pipSize === 4 &&
      histRes.ticks.length === 2 &&
      Math.abs(propRes.payout - 1.95) < 1e-6 &&
      rejectedCleanly &&
      activeSock !== null;

    results.push({
      id: 'ws-multiplex-inflight',
      name: 'Multiplexed Single Socket, active_symbols & Clean In-Flight Rejection',
      passed: ok,
      detail: `socketsCreated=${socketsCreated}, pipSize=${histRes.pipSize}, payout=${propRes.payout}, fastReject=${rejectedCleanly}`,
    });
  } catch (err) {
    results.push({
      id: 'ws-multiplex-inflight',
      name: 'Multiplexed Single Socket, active_symbols & Clean In-Flight Rejection',
      passed: false,
      detail: String(err),
    });
  }

  // 2. Stall watchdog ignores pong + reconnect backfills gap deduplicated by epoch
  try {
    let connNum = 0;
    const receivedEpochs: number[] = [];
    let stallTriggered = false;

    const client = new DerivWebSocketClient('1089', DEFAULT_DERIV_WS_ENDPOINT, {
      maxRetries: 1,
      maxReconnectAttempts: 2,
      baseBackoffMs: 10,
      maxBackoffMs: 20,
      quoteStallTimeoutMs: 80,
      keepaliveIntervalMs: 20,
      paginationDelayMs: 5,
      wsFactory: () => {
        connNum += 1;
        const thisConn = connNum;
        return new MockSocket((payload, sock) => {
          const reqId = payload.req_id as number;
          if ('active_symbols' in payload) {
            setTimeout(() => {
              sock.emitMessage({
                msg_type: 'active_symbols',
                req_id: reqId,
                active_symbols: [{ underlying_symbol: 'R_100', pip_size: 0.01 }],
              });
            }, 1);
          } else if ('ping' in payload) {
            setTimeout(() => {
              sock.emitMessage({ msg_type: 'ping', ping: 'pong', req_id: reqId });
            }, 1);
          } else if ('ticks_history' in payload) {
            if (thisConn === 1) {
              setTimeout(() => {
                sock.emitMessage({
                  msg_type: 'history',
                  req_id: reqId,
                  pip_size: 2,
                  subscription: { id: 'sub-1' },
                  history: { times: [100, 102], prices: [350.01, 350.02] },
                });
                // Emit one live tick at 104, then go silent while pong keeps replying -> stall watchdog must trigger!
                setTimeout(() => {
                  sock.emitMessage({
                    msg_type: 'tick',
                    req_id: reqId,
                    subscription: { id: 'sub-1' },
                    tick: { epoch: 104, quote: 350.04, pip_size: 2, id: 'sub-1', symbol: 'R_100' },
                  });
                }, 5);
              }, 2);
            } else {
              // On reconnect, return overlapping [102, 104, 106, 108] -> only 106, 108 should be emitted!
              stallTriggered = true;
              setTimeout(() => {
                sock.emitMessage({
                  msg_type: 'history',
                  req_id: reqId,
                  pip_size: 2,
                  subscription: { id: 'sub-2' },
                  history: {
                    times: [102, 104, 106, 108],
                    prices: [350.02, 350.04, 350.06, 350.08],
                  },
                });
                setTimeout(() => {
                  sock.emitMessage({
                    msg_type: 'tick',
                    req_id: reqId,
                    subscription: { id: 'sub-2' },
                    tick: { epoch: 110, quote: 350.10, pip_size: 2, id: 'sub-2', symbol: 'R_100' },
                  });
                }, 5);
              }, 2);
            }
          }
        }) as unknown as WebSocket;
      },
    });

    await new Promise<void>((resolve, reject) => {
      const timeout = setTimeout(() => {
        client.close();
        reject(new Error(`Timed out waiting for backfill ticks: got [${receivedEpochs.join(',')}]`));
      }, 2500);

      client.subscribeHistoryAndTicks(
        'R_100',
        2,
        (hist) => {
          for (const tk of hist) receivedEpochs.push(tk.epoch);
        },
        (tk) => {
          receivedEpochs.push(tk.epoch);
          if (tk.epoch >= 110) {
            clearTimeout(timeout);
            client.close();
            resolve();
          }
        },
        (err) => {
          clearTimeout(timeout);
          client.close();
          reject(err);
        }
      );
    });

    const expected = [100, 102, 104, 106, 108, 110];
    const exactMatch =
      stallTriggered &&
      receivedEpochs.length === expected.length &&
      expected.every((e, i) => receivedEpochs[i] === e);

    results.push({
      id: 'ws-stall-backfill',
      name: 'Stall Watchdog (Ignores Pong) & Reconnect Deduplicated Backfill',
      passed: exactMatch,
      detail: `stallTriggered=${stallTriggered}, epochs=[${receivedEpochs.join(',')}]`,
    });
  } catch (err) {
    results.push({
      id: 'ws-stall-backfill',
      name: 'Stall Watchdog (Ignores Pong) & Reconnect Deduplicated Backfill',
      passed: false,
      detail: String(err),
    });
  }

  return results;
}
