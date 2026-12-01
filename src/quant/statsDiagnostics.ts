import { TickRecord } from './contracts';

export const Z_95 = 1.959963984540054;

const LANCZOS_G = 7;
const LANCZOS_COEFFS = [
  0.99999999999980993,
  676.5203681218851,
  -1259.1392167224028,
  771.32342877765313,
  -176.61502916214059,
  12.507343278686905,
  -0.13857109526572012,
  9.9843695780195716e-6,
  1.5056327351493116e-7,
];

export function logGamma(z: number): number {
  if (z < 0.5) {
    return Math.log(Math.PI) - Math.log(Math.sin(Math.PI * z)) - logGamma(1 - z);
  }
  const zm1 = z - 1;
  let x = LANCZOS_COEFFS[0];
  for (let i = 1; i < LANCZOS_COEFFS.length; i++) {
    x += LANCZOS_COEFFS[i] / (zm1 + i);
  }
  const t = zm1 + LANCZOS_G + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (zm1 + 0.5) * Math.log(t) - t + Math.log(x);
}

/** Upper-tail chi-square p-value P(Chi2_df >= x) via regularized upper incomplete gamma Q(df/2, x/2). */
export function chi2Survival(x: number, df: number): number {
  if (df <= 0) {
    throw new Error(`Degrees of freedom must be positive, got ${df}`);
  }
  if (x <= 0) return 1.0;

  const a = 0.5 * df;
  const xv = 0.5 * x;
  const logGammaA = logGamma(a);

  if (xv < a + 1.0) {
    let ap = a;
    let term = 1.0 / a;
    let total = term;
    for (let iter = 0; iter < 400; iter++) {
      ap += 1.0;
      term *= xv / ap;
      total += term;
      if (Math.abs(term) <= Math.abs(total) * 1e-14) break;
    }
    const pVal = total * Math.exp(-xv + a * Math.log(xv) - logGammaA);
    return Math.max(0.0, Math.min(1.0, 1.0 - pVal));
  }

  const tiny = 1e-30;
  let b = xv + 1.0 - a;
  let c = 1.0 / tiny;
  let d = 1.0 / (Math.abs(b) > tiny ? b : tiny);
  let h = d;
  for (let i = 1; i <= 400; i++) {
    const an = -i * (i - a);
    b += 2.0;
    d = an * d + b;
    if (Math.abs(d) < tiny) d = tiny;
    c = b + an / c;
    if (Math.abs(c) < tiny) c = tiny;
    d = 1.0 / d;
    const delta = d * c;
    h *= delta;
    if (Math.abs(delta - 1.0) <= 1e-14) break;
  }
  const qVal = Math.exp(-xv + a * Math.log(xv) - logGammaA) * h;
  return Math.max(0.0, Math.min(1.0, qVal));
}

export function wilsonCI(wins: number, n: number, z = Z_95): [number, number] {
  if (n <= 0) return [0.0, 0.0];
  const k = Math.max(0, Math.min(n, Math.round(wins)));
  const p = k / n;
  const z2 = z * z;
  const denom = 1.0 + z2 / n;
  const center = (p + z2 / (2.0 * n)) / denom;
  const half = (z * Math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))) / denom;
  return [Math.max(0.0, center - half), Math.min(1.0, center + half)];
}

export function exactBinomialPValue(wins: number, n: number, p0: number): number {
  if (n <= 0) return 1.0;
  const kObs = Math.max(0, Math.min(n, Math.round(wins)));
  if (p0 <= 0.0) return kObs > 0 ? 0.0 : 1.0;
  if (p0 >= 1.0) return kObs < n ? 0.0 : 1.0;

  const logP = Math.log(p0);
  const logQ = Math.log(1.0 - p0);
  const logNFact = logGamma(n + 1);

  const logPmf = (k: number): number =>
    logNFact - logGamma(k + 1) - logGamma(n - k + 1) + k * logP + (n - k) * logQ;

  const logObs = logPmf(kObs);
  const matchingLogs: number[] = [];
  const tol = 1e-12;
  for (let k = 0; k <= n; k++) {
    const lp = logPmf(k);
    if (lp <= logObs + tol) {
      matchingLogs.push(lp);
    }
  }
  if (matchingLogs.length === 0) return 1.0;
  let maxLp = -Infinity;
  for (const lp of matchingLogs) {
    if (lp > maxLp) maxLp = lp;
  }
  let sumExp = 0;
  for (const lp of matchingLogs) {
    sumExp += Math.exp(lp - maxLp);
  }
  return Math.max(0.0, Math.min(1.0, Math.exp(maxLp) * sumExp));
}

export interface HitRateStats {
  nWins: number;
  nTrials: number;
  hitRate: number;
  ciLow: number;
  ciHigh: number;
  baseRate: number;
  breakEvenRate: number;
  pValueVsBase: number;
  pValueVsBreakeven: number;
}

export function computeHitRateStats(
  nWins: number,
  nTrials: number,
  baseRate: number,
  breakEvenRate: number
): HitRateStats {
  if (nTrials <= 0) {
    return {
      nWins: 0,
      nTrials: 0,
      hitRate: 0,
      ciLow: 0,
      ciHigh: 0,
      baseRate,
      breakEvenRate,
      pValueVsBase: 1.0,
      pValueVsBreakeven: 1.0,
    };
  }
  const [ciLow, ciHigh] = wilsonCI(nWins, nTrials);
  return {
    nWins,
    nTrials,
    hitRate: nWins / nTrials,
    ciLow,
    ciHigh,
    baseRate,
    breakEvenRate,
    pValueVsBase: exactBinomialPValue(nWins, nTrials, baseRate),
    pValueVsBreakeven: exactBinomialPValue(nWins, nTrials, breakEvenRate),
  };
}

export function computeAutocorrAndLjungBox(
  series: readonly number[],
  maxLag = 5
): { acfs: number[]; qStat: number; pValue: number } {
  const n = series.length;
  if (n <= maxLag + 1) {
    return { acfs: new Array(maxLag).fill(0), qStat: 0, pValue: 1.0 };
  }

  let mean = 0;
  for (let i = 0; i < n; i++) mean += series[i];
  mean /= n;

  let denom = 0;
  const centered = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const c = series[i] - mean;
    centered[i] = c;
    denom += c * c;
  }
  if (denom <= 1e-15) {
    return { acfs: new Array(maxLag).fill(0), qStat: 0, pValue: 1.0 };
  }

  const acfs: number[] = [];
  let qStat = 0;
  for (let k = 1; k <= maxLag; k++) {
    let num = 0;
    for (let i = k; i < n; i++) {
      num += centered[i] * centered[i - k];
    }
    const rk = num / denom;
    acfs.push(rk);
    qStat += (rk * rk) / (n - k);
  }
  qStat *= n * (n + 2);
  return { acfs, qStat, pValue: chi2Survival(qStat, maxLag) };
}

export interface SymbolDataDiagnostics {
  symbol: string;
  nTicks: number;
  firstEpoch: number | null;
  lastEpoch: number | null;
  digitCounts: number[];
  digitPcts: number[];
  uniformChi2: number;
  uniformDf: number;
  uniformPValue: number;
  returnAutocorrLags: number[];
  returnLjungBoxQ: number;
  returnLjungBoxPValue: number;
  digitAutocorrLags: number[];
  digitLjungBoxQ: number;
  digitLjungBoxPValue: number;
  transitionCounts: number[][];
  transitionChi2: number;
  transitionDf: number;
  transitionPValue: number;
}

export function computeSymbolDiagnostics(
  ticks: readonly TickRecord[],
  symbol = 'R_100',
  maxLag = 5
): SymbolDataDiagnostics {
  const n = ticks.length;
  if (n === 0) {
    return {
      symbol,
      nTicks: 0,
      firstEpoch: null,
      lastEpoch: null,
      digitCounts: new Array(10).fill(0),
      digitPcts: new Array(10).fill(0),
      uniformChi2: 0,
      uniformDf: 9,
      uniformPValue: 1.0,
      returnAutocorrLags: new Array(maxLag).fill(0),
      returnLjungBoxQ: 0,
      returnLjungBoxPValue: 1.0,
      digitAutocorrLags: new Array(maxLag).fill(0),
      digitLjungBoxQ: 0,
      digitLjungBoxPValue: 1.0,
      transitionCounts: Array.from({ length: 10 }, () => new Array(10).fill(0)),
      transitionChi2: 0,
      transitionDf: 81,
      transitionPValue: 1.0,
    };
  }

  const digits = ticks.map((t) => t.lastDigit);
  const counts = new Array<number>(10).fill(0);
  for (const d of digits) {
    if (d >= 0 && d <= 9) counts[d] += 1;
  }
  const digitPcts = counts.map((c) => c / n);

  const expectedU = n / 10;
  let uniformChi2 = 0;
  for (const c of counts) {
    const diff = c - expectedU;
    uniformChi2 += (diff * diff) / expectedU;
  }
  const uniformPValue = chi2Survival(uniformChi2, 9);

  const returns: number[] = [];
  for (let i = 1; i < n; i++) {
    returns.push(ticks[i].quote - ticks[i - 1].quote);
  }
  const retLb = computeAutocorrAndLjungBox(returns, maxLag);
  const digLb = computeAutocorrAndLjungBox(digits, maxLag);

  const mat = Array.from({ length: 10 }, () => new Array<number>(10).fill(0));
  const rowSums = new Array<number>(10).fill(0);
  const colSums = new Array<number>(10).fill(0);
  let totalTrans = 0;
  for (let i = 0; i < n - 1; i++) {
    const a = digits[i];
    const b = digits[i + 1];
    if (a >= 0 && a <= 9 && b >= 0 && b <= 9) {
      mat[a][b] += 1;
      rowSums[a] += 1;
      colSums[b] += 1;
      totalTrans += 1;
    }
  }

  let transChi2 = 0;
  let transDf = 81;
  let transP = 1.0;
  if (totalTrans > 0) {
    const nzRows: number[] = [];
    const nzCols: number[] = [];
    for (let i = 0; i < 10; i++) {
      if (rowSums[i] > 0) nzRows.push(i);
      if (colSums[i] > 0) nzCols.push(i);
    }
    transDf = Math.max(1, (nzRows.length - 1) * (nzCols.length - 1));
    for (const i of nzRows) {
      for (const j of nzCols) {
        const expIj = (rowSums[i] * colSums[j]) / totalTrans;
        if (expIj > 0) {
          const diff = mat[i][j] - expIj;
          transChi2 += (diff * diff) / expIj;
        }
      }
    }
    transP = chi2Survival(transChi2, transDf);
  }

  return {
    symbol,
    nTicks: n,
    firstEpoch: ticks[0].epoch,
    lastEpoch: ticks[n - 1].epoch,
    digitCounts: counts,
    digitPcts,
    uniformChi2,
    uniformDf: 9,
    uniformPValue,
    returnAutocorrLags: retLb.acfs,
    returnLjungBoxQ: retLb.qStat,
    returnLjungBoxPValue: retLb.pValue,
    digitAutocorrLags: digLb.acfs,
    digitLjungBoxQ: digLb.qStat,
    digitLjungBoxPValue: digLb.pValue,
    transitionCounts: mat,
    transitionChi2: transChi2,
    transitionDf: transDf,
    transitionPValue: transP,
  };
}
