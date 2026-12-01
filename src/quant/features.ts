import {
  ContractFamily,
  ContractSide,
  ContractSpec,
  TickRecord,
  resolveContractOutcome,
  validateContractSpec,
} from './contracts';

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
    for (let lag = 0; lag < digits.length; lag++) {
      const d = digits[digits.length - 1 - lag];
      pushOneHotDigit(features, names, d, `lag${lag}`);
    }
    const counts = new Array(10).fill(0);
    for (const d of digits) counts[d] += 1;
    for (let k = 0; k < 10; k++) {
      features.push(counts[k] / digits.length);
      names.push(`freq_d${k}`);
    }
    for (const w of [5, 10, 20, spec.lookback]) {
      const subStart = Math.max(0, tIdx - w + 1);
      let over = 0;
      let under = 0;
      const len = tIdx - subStart + 1;
      for (let j = subStart; j <= tIdx; j++) {
        if (ticks[j].lastDigit > spec.barrier) over += 1;
        if (ticks[j].lastDigit < spec.barrier) under += 1;
      }
      features.push(over / len, under / len);
      names.push(`over_rate_${w}`, `under_rate_${w}`);
    }
    const flags = digits.map((d) =>
      spec.side === ContractSide.OVER ? (d > spec.barrier ? 1 : 0) : d < spec.barrier ? 1 : 0
    );
    features.push(streakLength(flags) / 10);
    names.push('barrier_streak_norm');
  } else if (spec.family === ContractFamily.EVEN_ODD) {
    const parities = digits.map((d) => (d % 2 === 0 ? 1 : 0));
    for (let lag = 0; lag < parities.length; lag++) {
      features.push(parities[parities.length - 1 - lag]);
      names.push(`lag${lag}_is_even`);
    }
    for (const w of [5, 10, 25, 50]) {
      const subStart = Math.max(0, tIdx - w + 1);
      let evens = 0;
      const len = tIdx - subStart + 1;
      for (let j = subStart; j <= tIdx; j++) {
        if (ticks[j].lastDigit % 2 === 0) evens += 1;
      }
      features.push(evens / len);
      names.push(`even_ratio_${w}`);
    }
    let alt = 0;
    for (let i = 1; i < parities.length; i++) {
      if (parities[i] !== parities[i - 1]) alt += 1;
    }
    features.push(streakLength(parities) / 10, alt / Math.max(1, parities.length - 1));
    names.push('parity_streak_norm', 'alternation_rate');

    const recentCount = Math.min(3, digits.length);
    for (let lag = 0; lag < recentCount; lag++) {
      pushOneHotDigit(features, names, digits[digits.length - 1 - lag], `recent_lag${lag}`);
    }
  } else if (spec.family === ContractFamily.MATCHES_DIFFERS) {
    const target = spec.targetDigit;
    const matchFlags = digits.map((d) => (d === target ? 1 : 0));
    for (let lag = 0; lag < matchFlags.length; lag++) {
      features.push(matchFlags[matchFlags.length - 1 - lag]);
      names.push(`lag${lag}_match_${target}`);
    }
    for (const w of [10, 25, 50, 100]) {
      const subStart = Math.max(0, tIdx - w + 1);
      let matches = 0;
      const len = tIdx - subStart + 1;
      for (let j = subStart; j <= tIdx; j++) {
        if (ticks[j].lastDigit === target) matches += 1;
      }
      features.push(matches / len);
      names.push(`match_rate_${w}`);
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
    features.push((found ? ticksSince : 100) / 100);
    names.push('ticks_since_match_norm');

    const distStart = Math.max(0, tIdx - 50 + 1);
    const distLen = tIdx - distStart + 1;
    const distCounts = new Array(10).fill(0);
    for (let j = distStart; j <= tIdx; j++) {
      distCounts[ticks[j].lastDigit] += 1;
    }
    for (let k = 0; k < 10; k++) {
      features.push(distCounts[k] / distLen);
      names.push(`dist50_d${k}`);
    }
    pushOneHotDigit(features, names, digits[digits.length - 1], 'curr');
  } else if (spec.family === ContractFamily.RISE_FALL) {
    const trailStart = Math.max(1, tIdx - Math.max(50, spec.lookback) + 1);
    const trailDeltas: number[] = [];
    for (let j = trailStart; j <= tIdx; j++) {
      trailDeltas.push(ticks[j].delta);
    }
    const mean = trailDeltas.reduce((a, b) => a + b, 0) / Math.max(1, trailDeltas.length);
    const variance =
      trailDeltas.reduce((acc, v) => acc + (v - mean) * (v - mean), 0) /
      Math.max(1, trailDeltas.length);
    const std = Math.sqrt(variance);
    const scale = std > 1e-9 ? std : Math.pow(10, -spec.pipSize);

    for (let lag = 0; lag < window.length; lag++) {
      const dz = window[window.length - 1 - lag].delta / scale;
      features.push(Math.max(-5, Math.min(5, dz)));
      names.push(`lag${lag}_zdelta`);
    }
    for (let lag = 0; lag < window.length; lag++) {
      features.push(window[window.length - 1 - lag].direction);
      names.push(`lag${lag}_dir`);
    }
    for (const w of [5, 10, 25, 50]) {
      const subStart = Math.max(1, tIdx - w + 1);
      const len = Math.max(1, tIdx - subStart + 1);
      let ups = 0;
      let dns = 0;
      let minQ = Infinity;
      let maxQ = -Infinity;
      for (let j = subStart; j <= tIdx; j++) {
        if (ticks[j].direction > 0) ups += 1;
        if (ticks[j].direction < 0) dns += 1;
        if (ticks[j].quote < minQ) minQ = ticks[j].quote;
        if (ticks[j].quote > maxQ) maxQ = ticks[j].quote;
      }
      const rng = Math.max(0, Math.min(20, (maxQ - minQ) / scale));
      features.push(ups / len, dns / len, rng);
      names.push(`up_ratio_${w}`, `dn_ratio_${w}`, `range_${w}`);
    }
    const lastD = digits[digits.length - 1];
    features.push(lastD / 9, lastD % 2 === 0 ? 1 : 0);
    names.push('last_digit_norm', 'last_digit_even');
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
