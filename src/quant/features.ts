import {
  ContractFamily,
  ContractSide,
  ContractSpec,
  TickRecord,
  resolveContractOutcome,
  validateContractSpec,
} from './contracts';

export interface ContractFeatureProfile {
  family: ContractFamily;
  side: ContractSide;
  featureCount: number;
  payoffSymmetry: string;
  riskNote: string;
}

function pushOneHotDigit(vec: number[], names: string[], digit: number, prefix: string): void {
  for (let k = 0; k < 10; k++) {
    vec.push(k === digit ? 1 : 0);
    names.push(`${prefix}_d${k}`);
  }
}

function streakLength(flags: number[]): number {
  if (flags.length === 0) return 0;
  const last = flags[flags.length - 1];
  let cnt = 0;
  for (let i = flags.length - 1; i >= 0; i--) {
    if (flags[i] === last) cnt += 1;
    else break;
  }
  return last === 1 ? cnt : -cnt;
}

function causalLagAutocorr(values: readonly number[], lag: number): number {
  const n = values.length;
  if (n <= lag + 2) return 0;
  const len = n - lag;
  let meanX = 0;
  let meanY = 0;
  for (let i = 0; i < len; i++) {
    meanX += values[i];
    meanY += values[i + lag];
  }
  meanX /= len;
  meanY /= len;

  let cov = 0;
  let varX = 0;
  let varY = 0;
  for (let i = 0; i < len; i++) {
    const dx = values[i] - meanX;
    const dy = values[i + lag] - meanY;
    cov += dx * dy;
    varX += dx * dx;
    varY += dy * dy;
  }
  const denom = Math.sqrt(varX * varY);
  if (denom < 1e-12) return 0;
  return Math.max(-1, Math.min(1, cov / denom));
}

export function describeContractProfile(spec: ContractSpec, featureCount: number): ContractFeatureProfile {
  if (spec.side === ContractSide.MATCH) {
    return {
      family: spec.family,
      side: spec.side,
      featureCount,
      payoffSymmetry: 'Asymmetric Positive Skew (~10% base hit, ~9.09x payout)',
      riskNote: 'Rare positive events with long losing streaks; high sensitivity to calibration tail accuracy.',
    };
  }
  if (spec.side === ContractSide.DIFF) {
    return {
      family: spec.family,
      side: spec.side,
      featureCount,
      payoffSymmetry: 'Asymmetric Negative Skew (~90% base hit, ~1.098x payout)',
      riskNote: 'Frequent small wins (+0.098) where a single miss (-1.000) erases ~10 wins.',
    };
  }
  if (spec.family === ContractFamily.RISE_FALL) {
    return {
      family: spec.family,
      side: spec.side,
      featureCount,
      payoffSymmetry: 'Symmetric Binary (~50% base hit, ~1.953x payout)',
      riskNote: 'Engineered from price deltas, return volatility, and lag return autocorrelation (ties lose).',
    };
  }
  return {
    family: spec.family,
    side: spec.side,
    featureCount,
    payoffSymmetry: 'Barrier-Dependent Binary (compact feature dimensionality)',
    riskNote: 'Compact lag + rolling rate + regime-shift features prevent overfitting noisy digit streams.',
  };
}

export function buildFeatureVectorAt(
  ticks: readonly TickRecord[],
  tIdx: number,
  spec: ContractSpec
): { features: Float64Array; names: string[] } {
  validateContractSpec(spec);
  if (tIdx < spec.lookback) {
    throw new Error(`tIdx (${tIdx}) must be >= lookback (${spec.lookback})`);
  }

  const window = ticks.slice(tIdx - spec.lookback + 1, tIdx + 1);
  const digits = window.map((tk) => tk.lastDigit);
  const features: number[] = [];
  const names: string[] = [];

  if (spec.family === ContractFamily.OVER_UNDER) {
    const compactK = Math.min(10, digits.length);
    const recentDigits = digits.slice(-compactK);
    for (let lag = 0; lag < recentDigits.length; lag++) {
      const d = recentDigits[recentDigits.length - 1 - lag];
      const winFlag = spec.side === ContractSide.OVER ? (d > spec.barrier ? 1 : 0) : d < spec.barrier ? 1 : 0;
      features.push(winFlag, d / 9);
      names.push(`lag${lag}_barrier_win`, `lag${lag}_digit_norm`);
    }

    pushOneHotDigit(features, names, digits[digits.length - 1], 'curr');

    const rates: Record<number, number> = {};
    for (const w of [5, 10, 25, 50]) {
      const subStart = Math.max(0, tIdx - w + 1);
      let wins = 0;
      const len = tIdx - subStart + 1;
      for (let j = subStart; j <= tIdx; j++) {
        const d = ticks[j].lastDigit;
        if (spec.side === ContractSide.OVER ? d > spec.barrier : d < spec.barrier) wins += 1;
      }
      const r = wins / len;
      rates[w] = r;
      features.push(r);
      names.push(`barrier_rate_${w}`);
    }
    features.push(rates[5] - rates[25], rates[10] - rates[50]);
    names.push('regime_shift_5_25', 'regime_shift_10_50');

    const streakFlags: number[] = [];
    for (let j = Math.max(0, tIdx - 29); j <= tIdx; j++) {
      const d = ticks[j].lastDigit;
      streakFlags.push(spec.side === ContractSide.OVER ? (d > spec.barrier ? 1 : 0) : d < spec.barrier ? 1 : 0);
    }
    features.push(streakLength(streakFlags) / 10);
    names.push('barrier_streak_norm');
  } else if (spec.family === ContractFamily.EVEN_ODD) {
    const compactK = Math.min(12, digits.length);
    const parities = digits.slice(-compactK).map((d) => (d % 2 === 0 ? 1 : 0));
    for (let lag = 0; lag < parities.length; lag++) {
      features.push(parities[parities.length - 1 - lag]);
      names.push(`lag${lag}_is_even`);
    }

    const ratios: Record<number, number> = {};
    for (const w of [5, 10, 25, 50]) {
      const subStart = Math.max(0, tIdx - w + 1);
      let evens = 0;
      const len = tIdx - subStart + 1;
      for (let j = subStart; j <= tIdx; j++) {
        if (ticks[j].lastDigit % 2 === 0) evens += 1;
      }
      const r = evens / len;
      ratios[w] = r;
      features.push(r);
      names.push(`even_ratio_${w}`);
    }

    features.push(ratios[5] - ratios[25], ratios[10] - ratios[50]);
    names.push('parity_shift_5_25', 'parity_shift_10_50');

    let alt = 0;
    for (let i = 1; i < parities.length; i++) {
      if (parities[i] !== parities[i - 1]) alt += 1;
    }
    features.push(streakLength(parities) / 10, alt / Math.max(1, parities.length - 1));
    names.push('parity_streak_norm', 'alternation_rate');

    pushOneHotDigit(features, names, digits[digits.length - 1], 'curr');
  } else if (spec.family === ContractFamily.MATCHES_DIFFERS) {
    const target = spec.targetDigit;
    const compactK = Math.min(10, digits.length);
    const matchFlags = digits.slice(-compactK).map((d) => (d === target ? 1 : 0));
    for (let lag = 0; lag < matchFlags.length; lag++) {
      features.push(matchFlags[matchFlags.length - 1 - lag]);
      names.push(`lag${lag}_match_${target}`);
    }

    const rates: Record<number, number> = {};
    for (const w of [10, 25, 50, 100]) {
      const subStart = Math.max(0, tIdx - w + 1);
      let matches = 0;
      const len = tIdx - subStart + 1;
      for (let j = subStart; j <= tIdx; j++) {
        if (ticks[j].lastDigit === target) matches += 1;
      }
      const r = matches / len;
      rates[w] = r;
      features.push(r, matches / 10);
      names.push(`match_rate_${w}`, `match_count10_${w}`);
    }

    let ticksSince = 0;
    let found = false;
    const minScan = Math.max(0, tIdx - 99);
    for (let j = tIdx; j >= minScan; j--) {
      if (ticks[j].lastDigit === target) {
        found = true;
        break;
      }
      ticksSince += 1;
    }
    const elapsed = found ? ticksSince : 100;
    features.push(elapsed / 100, Math.log1p(elapsed) / Math.log1p(100));
    names.push('ticks_since_match_norm', 'ticks_since_match_log');

    features.push(rates[10] - rates[100], spec.side === ContractSide.MATCH ? 1 : 0);
    names.push('match_shift_10_100', 'is_rare_match_side');
    pushOneHotDigit(features, names, digits[digits.length - 1], 'curr');
  } else if (spec.family === ContractFamily.RISE_FALL) {
    const trailStart = Math.max(1, tIdx - Math.max(50, spec.lookback) + 1);
    const trailDeltas: number[] = [];
    for (let j = trailStart; j <= tIdx; j++) trailDeltas.push(ticks[j].delta);
    const mean = trailDeltas.reduce((a, b) => a + b, 0) / Math.max(1, trailDeltas.length);
    const variance =
      trailDeltas.reduce((acc, v) => acc + (v - mean) * (v - mean), 0) / Math.max(1, trailDeltas.length);
    const std = Math.sqrt(variance);
    const scale = std > 1e-9 ? std : Math.pow(10, -spec.pipSize);

    const compactK = Math.min(10, window.length);
    const recentWin = window.slice(-compactK);
    for (let lag = 0; lag < recentWin.length; lag++) {
      const tk = recentWin[recentWin.length - 1 - lag];
      const dz = Math.max(-5, Math.min(5, tk.delta / scale));
      const ret = Math.max(-0.05, Math.min(0.05, tk.delta / Math.max(1e-6, tk.quote))) * 1000;
      features.push(dz, ret, tk.direction);
      names.push(`lag${lag}_zdelta`, `lag${lag}_bps_ret`, `lag${lag}_dir`);
    }

    const upRatios: Record<number, number> = {};
    for (const w of [5, 10, 25, 50]) {
      const subStart = Math.max(1, tIdx - w + 1);
      const len = Math.max(1, tIdx - subStart + 1);
      let ups = 0;
      let dns = 0;
      let minQ = Infinity;
      let maxQ = -Infinity;
      const subDeltas: number[] = [];
      for (let j = subStart; j <= tIdx; j++) {
        if (ticks[j].direction > 0) ups += 1;
        if (ticks[j].direction < 0) dns += 1;
        if (ticks[j].quote < minQ) minQ = ticks[j].quote;
        if (ticks[j].quote > maxQ) maxQ = ticks[j].quote;
        subDeltas.push(ticks[j].delta);
      }
      const dMean = subDeltas.reduce((a, b) => a + b, 0) / subDeltas.length;
      const dVol =
        Math.sqrt(subDeltas.reduce((a, b) => a + (b - dMean) * (b - dMean), 0) / subDeltas.length) / scale;
      const rng = Math.max(0, Math.min(20, (maxQ - minQ) / scale));
      const ur = ups / len;
      upRatios[w] = ur;
      features.push(ur, dns / len, Math.min(5, dVol), rng);
      names.push(`up_ratio_${w}`, `dn_ratio_${w}`, `vol_${w}`, `range_${w}`);
    }

    const acWindow: number[] = [];
    for (let j = Math.max(1, tIdx - 39); j <= tIdx; j++) acWindow.push(ticks[j].delta);
    features.push(
      causalLagAutocorr(acWindow, 1),
      causalLagAutocorr(acWindow, 2),
      upRatios[5] - upRatios[25],
      streakLength(recentWin.map((tk) => (tk.direction > 0 ? 1 : 0))) / 10
    );
    names.push('ret_autocorr_lag1', 'ret_autocorr_lag2', 'up_shift_5_25', 'move_streak_norm');
  }

  return { features: Float64Array.from(features), names };
}

export interface FeatureDataset {
  X: Float64Array[];
  y: number[];
  featureNames: string[];
  tickIndices: number[];
}

export function buildDataset(ticks: readonly TickRecord[], spec: ContractSpec): FeatureDataset {
  validateContractSpec(spec);
  if (ticks.length <= spec.lookback + 1) {
    throw new Error(`Need > lookback + 1 (${spec.lookback + 1}) ticks, got ${ticks.length}`);
  }

  const X: Float64Array[] = [];
  const y: number[] = [];
  const tickIndices: number[] = [];
  let featureNames: string[] = [];

  for (let t = spec.lookback; t < ticks.length - 1; t++) {
    const { features, names } = buildFeatureVectorAt(ticks, t, spec);
    if (featureNames.length === 0) featureNames = names;
    X.push(features);
    y.push(resolveContractOutcome(ticks[t], ticks[t + 1], spec));
    tickIndices.push(t);
  }

  return { X, y, featureNames, tickIndices };
}
