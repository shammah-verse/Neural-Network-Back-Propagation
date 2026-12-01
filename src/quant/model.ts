import { ContractFamily, ContractSpec, TickRecord, breakEvenProb, decideSignal } from './contracts';
import { computeHitRateStats } from './statsDiagnostics';

function sigmoid(z: number): number {
  const zc = Math.max(-40, Math.min(40, z));
  return 1.0 / (1.0 + Math.exp(-zc));
}

class SeededRNG {
  private state: number;
  constructor(seed = 42) {
    this.state = seed >>> 0;
  }
  nextUniform(): number {
    this.state = (1664525 * this.state + 1013904223) >>> 0;
    return this.state / 4294967296;
  }
  nextNormal(): number {
    const u1 = Math.max(1e-12, this.nextUniform());
    const u2 = this.nextUniform();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  }
  permutation(n: number): number[] {
    const arr = Array.from({ length: n }, (_, i) => i);
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(this.nextUniform() * (i + 1));
      const tmp = arr[i];
      arr[i] = arr[j];
      arr[j] = tmp;
    }
    return arr;
  }
}

export function binaryLogLoss(yTrue: readonly number[], yProb: readonly number[]): number {
  let sum = 0;
  const n = Math.max(1, yTrue.length);
  for (let i = 0; i < yTrue.length; i++) {
    const p = Math.max(1e-7, Math.min(1 - 1e-7, yProb[i]));
    sum -= yTrue[i] * Math.log(p) + (1 - yTrue[i]) * Math.log(1 - p);
  }
  return sum / n;
}

export function brierScore(yTrue: readonly number[], yProb: readonly number[]): number {
  let sum = 0;
  const n = Math.max(1, yTrue.length);
  for (let i = 0; i < yTrue.length; i++) {
    const d = yProb[i] - yTrue[i];
    sum += d * d;
  }
  return sum / n;
}

export interface CalibrationBin {
  binLower: number;
  binUpper: number;
  count: number;
  avgPred: number;
  empiricalRate: number;
  absError: number;
}

export function expectedCalibrationError(
  yTrue: readonly number[],
  yProb: readonly number[],
  nBins = 10
): { ece: number; bins: CalibrationBin[] } {
  const bins: CalibrationBin[] = [];
  const n = Math.max(1, yTrue.length);
  let ece = 0;

  for (let b = 0; b < nBins; b++) {
    const lo = b / nBins;
    const hi = (b + 1) / nBins;
    let cnt = 0;
    let sumP = 0;
    let sumY = 0;
    for (let i = 0; i < yTrue.length; i++) {
      const inBin = b === nBins - 1 ? yProb[i] >= lo && yProb[i] <= hi : yProb[i] >= lo && yProb[i] < hi;
      if (inBin) {
        cnt += 1;
        sumP += yProb[i];
        sumY += yTrue[i];
      }
    }
    if (cnt === 0) {
      bins.push({
        binLower: lo,
        binUpper: hi,
        count: 0,
        avgPred: (lo + hi) / 2,
        empiricalRate: 0,
        absError: 0,
      });
    } else {
      const avgP = sumP / cnt;
      const emp = sumY / cnt;
      const err = Math.abs(avgP - emp);
      ece += (cnt / n) * err;
      bins.push({
        binLower: lo,
        binUpper: hi,
        count: cnt,
        avgPred: avgP,
        empiricalRate: emp,
        absError: err,
      });
    }
  }
  return { ece, bins };
}

export interface EvaluationReport {
  nSamples: number;
  nTrades: number;
  nWins: number;
  tradeRate: number;
  hitRate: number;
  hitRateCiLow: number;
  hitRateCiHigh: number;
  pValueVsBase: number;
  pValueVsBreakeven: number;
  logLoss: number;
  brierScore: number;
  ece: number;
  bins: CalibrationBin[];
  realizedPnl: number;
  roi: number;
}

export function evaluatePredictions(
  yTrue: readonly number[],
  yProb: readonly number[],
  payout: number,
  minEdge = 0.01,
  safetyBuffer = 0.0,
  minEv = 0.0,
  gatePassed = true
): EvaluationReport {
  const ll = binaryLogLoss(yTrue, yProb);
  const bs = brierScore(yTrue, yProb);
  const { ece, bins } = expectedCalibrationError(yTrue, yProb, 10);

  let nTrades = 0;
  let wins = 0;
  let pnl = 0;
  let ySum = 0;
  for (let i = 0; i < yTrue.length; i++) {
    ySum += yTrue[i];
    const sig = decideSignal({
      prob: yProb[i],
      payout,
      minEdge,
      minEv,
      gatePassed,
      safetyBuffer,
    });
    if (sig.action === 'TRADE') {
      nTrades += 1;
      if (yTrue[i] === 1) {
        wins += 1;
        pnl += payout - 1.0;
      } else {
        pnl -= 1.0;
      }
    }
  }

  const empiricalBase = yTrue.length > 0 ? ySum / yTrue.length : 0.5;
  const beRate = breakEvenProb(payout);
  const hitStats = computeHitRateStats(wins, nTrades, empiricalBase, beRate);

  return {
    nSamples: yTrue.length,
    nTrades,
    nWins: wins,
    tradeRate: nTrades / Math.max(1, yTrue.length),
    hitRate: hitStats.hitRate,
    hitRateCiLow: hitStats.ciLow,
    hitRateCiHigh: hitStats.ciHigh,
    pValueVsBase: hitStats.pValueVsBase,
    pValueVsBreakeven: hitStats.pValueVsBreakeven,
    logLoss: ll,
    brierScore: bs,
    ece,
    bins,
    realizedPnl: pnl,
    roi: nTrades > 0 ? pnl / nTrades : 0,
  };
}

export class CausalStandardScaler {
  mean: Float64Array | null = null;
  std: Float64Array | null = null;

  fit(X: readonly Float64Array[]): this {
    const n = X.length;
    const d = X[0].length;
    const mean = new Float64Array(d);
    const std = new Float64Array(d);

    for (let i = 0; i < n; i++) {
      const row = X[i];
      for (let j = 0; j < d; j++) mean[j] += row[j];
    }
    for (let j = 0; j < d; j++) mean[j] /= Math.max(1, n);

    for (let i = 0; i < n; i++) {
      const row = X[i];
      for (let j = 0; j < d; j++) {
        const diff = row[j] - mean[j];
        std[j] += diff * diff;
      }
    }
    for (let j = 0; j < d; j++) {
      const s = Math.sqrt(std[j] / Math.max(1, n));
      std[j] = s < 1e-8 ? 1.0 : s;
    }

    this.mean = mean;
    this.std = std;
    return this;
  }

  transform(X: readonly Float64Array[]): Float64Array[] {
    if (!this.mean || !this.std) {
      throw new Error('Scaler must be fitted before transform()');
    }
    const mean = this.mean;
    const std = this.std;
    return X.map((row) => {
      const out = new Float64Array(row.length);
      for (let j = 0; j < row.length; j++) {
        out[j] = (row[j] - mean[j]) / std[j];
      }
      return out;
    });
  }

  fitTransform(X: readonly Float64Array[]): Float64Array[] {
    return this.fit(X).transform(X);
  }
}

export class EmpiricalBaseRateBaseline {
  pHat = 0.5;
  private readonly alpha: number;
  constructor(alpha = 1.0) {
    this.alpha = alpha;
  }
  fit(yTrain: readonly number[]): this {
    let wins = 0;
    for (const y of yTrain) wins += y;
    const n = yTrain.length;
    this.pHat = Math.max(1e-5, Math.min(1 - 1e-5, (wins + this.alpha) / (n + 2 * this.alpha)));
    return this;
  }
  predictProba(n: number): number[] {
    return new Array(n).fill(this.pHat);
  }
}

export class Lag1MarkovBaseline {
  private readonly spec: ContractSpec;
  private readonly smoothing: number;
  stateProbs = new Map<number, number>();
  fallbackP = 0.5;

  constructor(spec: ContractSpec, smoothing = 2.0) {
    this.spec = spec;
    this.smoothing = smoothing;
  }

  private extractState(tick: TickRecord): number {
    if (this.spec.family === ContractFamily.EVEN_ODD) return tick.lastDigit % 2;
    if (this.spec.family === ContractFamily.RISE_FALL) return tick.direction;
    return tick.lastDigit;
  }

  fit(ticks: readonly TickRecord[], tickIndices: readonly number[], yTrain: readonly number[]): this {
    const counts = new Map<number, [number, number]>();
    let totalWins = 0;
    for (let i = 0; i < tickIndices.length; i++) {
      const state = this.extractState(ticks[tickIndices[i]]);
      const prev = counts.get(state) || [0, 0];
      prev[0] += yTrain[i];
      prev[1] += 1;
      counts.set(state, prev);
      totalWins += yTrain[i];
    }

    const n = Math.max(1, yTrain.length);
    this.fallbackP = Math.max(
      1e-5,
      Math.min(1 - 1e-5, (totalWins + this.smoothing) / (n + 2 * this.smoothing))
    );
    this.stateProbs.clear();
    for (const [state, [wins, cnt]] of counts.entries()) {
      const priorW = this.smoothing * this.fallbackP;
      const priorL = this.smoothing * (1 - this.fallbackP);
      this.stateProbs.set(
        state,
        Math.max(1e-5, Math.min(1 - 1e-5, (wins + priorW) / (cnt + priorW + priorL)))
      );
    }
    return this;
  }

  predictProba(ticks: readonly TickRecord[], tickIndices: readonly number[]): number[] {
    return tickIndices.map((idx) => this.stateProbs.get(this.extractState(ticks[idx])) ?? this.fallbackP);
  }
}

export interface LayerWeights {
  rows: number;
  cols: number;
  w: Float64Array;
  b: Float64Array;
}

export class ManualMLP {
  readonly inputDim: number;
  readonly hiddenDims: number[];
  readonly activation: 'relu' | 'tanh';
  readonly l2Reg: number;
  readonly lr: number;
  readonly optimizer: 'adam' | 'sgd';
  layers: LayerWeights[] = [];
  scaler = new CausalStandardScaler();

  private rng: SeededRNG;
  private mW: Float64Array[] = [];
  private vW: Float64Array[] = [];
  private mb: Float64Array[] = [];
  private vb: Float64Array[] = [];
  private step = 0;

  constructor(
    inputDim: number,
    hiddenDims: number[] = [32, 16],
    activation: 'relu' | 'tanh' = 'tanh',
    l2Reg = 2e-3,
    lr = 1e-3,
    optimizer: 'adam' | 'sgd' = 'adam',
    seed = 42
  ) {
    this.inputDim = inputDim;
    this.hiddenDims = hiddenDims;
    this.activation = activation;
    this.l2Reg = l2Reg;
    this.lr = lr;
    this.optimizer = optimizer;
    this.rng = new SeededRNG(seed);

    const dims = [inputDim, ...hiddenDims, 1];
    for (let l = 0; l < dims.length - 1; l++) {
      const fanIn = dims[l];
      const fanOut = dims[l + 1];
      const scale = l < dims.length - 2 && activation === 'relu' ? Math.sqrt(2 / fanIn) : Math.sqrt(1 / fanIn);
      const w = new Float64Array(fanIn * fanOut);
      for (let i = 0; i < w.length; i++) w[i] = this.rng.nextNormal() * scale;
      const b = new Float64Array(fanOut);
      this.layers.push({ rows: fanIn, cols: fanOut, w, b });
      this.mW.push(new Float64Array(w.length));
      this.vW.push(new Float64Array(w.length));
      this.mb.push(new Float64Array(b.length));
      this.vb.push(new Float64Array(b.length));
    }
  }

  forwardCache(X: readonly Float64Array[]): {
    probs: number[];
    preActs: Float64Array[][];
    acts: Float64Array[][];
  } {
    const m = X.length;
    const numLayers = this.layers.length;
    const preActs: Float64Array[][] = Array.from({ length: numLayers }, () => new Array(m));
    const acts: Float64Array[][] = Array.from({ length: numLayers + 1 }, () => new Array(m));
    acts[0] = X.slice();

    const probs = new Array<number>(m);

    for (let row = 0; row < m; row++) {
      let a = X[row];
      for (let l = 0; l < numLayers; l++) {
        const layer = this.layers[l];
        const z = new Float64Array(layer.cols);
        const aNext = new Float64Array(layer.cols);
        for (let j = 0; j < layer.cols; j++) {
          let sum = layer.b[j];
          for (let i = 0; i < layer.rows; i++) {
            sum += a[i] * layer.w[i * layer.cols + j];
          }
          z[j] = sum;
          if (l < numLayers - 1) {
            aNext[j] = this.activation === 'relu' ? (sum > 0 ? sum : 0) : Math.tanh(sum);
          } else {
            aNext[j] = sigmoid(sum);
          }
        }
        preActs[l][row] = z;
        acts[l + 1][row] = aNext;
        a = aNext;
      }
      probs[row] = a[0];
    }

    return { probs, preActs, acts };
  }

  computeLossAndGrads(
    X: readonly Float64Array[],
    y: readonly number[]
  ): { loss: number; dW: Float64Array[]; db: Float64Array[] } {
    const m = X.length;
    const numLayers = this.layers.length;
    const { preActs, acts } = this.forwardCache(X);

    let bce = 0;
    for (let row = 0; row < m; row++) {
      const zOut = preActs[numLayers - 1][row][0];
      const softplus = zOut > 0 ? zOut + Math.log1p(Math.exp(-zOut)) : Math.log1p(Math.exp(zOut));
      bce += softplus - y[row] * zOut;
    }
    bce /= m;

    let wSq = 0;
    for (const layer of this.layers) {
      for (let i = 0; i < layer.w.length; i++) wSq += layer.w[i] * layer.w[i];
    }
    const loss = bce + 0.5 * this.l2Reg * wSq;

    const dW = this.layers.map((l) => new Float64Array(l.w.length));
    const db = this.layers.map((l) => new Float64Array(l.b.length));

    let dzBatch = new Array<Float64Array>(m);
    for (let row = 0; row < m; row++) {
      const dz = new Float64Array(1);
      dz[0] = (acts[numLayers][row][0] - y[row]) / m;
      dzBatch[row] = dz;
    }

    for (let l = numLayers - 1; l >= 0; l--) {
      const layer = this.layers[l];
      const gradW = dW[l];
      const gradB = db[l];

      for (let row = 0; row < m; row++) {
        const aPrev = acts[l][row];
        const dz = dzBatch[row];
        for (let j = 0; j < layer.cols; j++) {
          gradB[j] += dz[j];
          const dzj = dz[j];
          for (let i = 0; i < layer.rows; i++) {
            gradW[i * layer.cols + j] += aPrev[i] * dzj;
          }
        }
      }
      for (let k = 0; k < gradW.length; k++) {
        gradW[k] += this.l2Reg * layer.w[k];
      }

      if (l > 0) {
        const nextDzBatch = new Array<Float64Array>(m);
        for (let row = 0; row < m; row++) {
          const dz = dzBatch[row];
          const prevZ = preActs[l - 1][row];
          const prevA = acts[l][row];
          const dPrev = new Float64Array(layer.rows);
          for (let i = 0; i < layer.rows; i++) {
            let da = 0;
            for (let j = 0; j < layer.cols; j++) {
              da += dz[j] * layer.w[i * layer.cols + j];
            }
            const dAct =
              this.activation === 'relu'
                ? prevZ[i] > 0
                  ? 1
                  : 0
                : 1 - prevA[i] * prevA[i];
            dPrev[i] = da * dAct;
          }
          nextDzBatch[row] = dPrev;
        }
        dzBatch = nextDzBatch;
      }
    }

    return { loss, dW, db };
  }

  private applyGrads(dW: Float64Array[], db: Float64Array[]): void {
    if (this.optimizer === 'sgd') {
      for (let l = 0; l < this.layers.length; l++) {
        const layer = this.layers[l];
        for (let i = 0; i < layer.w.length; i++) layer.w[i] -= this.lr * dW[l][i];
        for (let j = 0; j < layer.b.length; j++) layer.b[j] -= this.lr * db[l][j];
      }
      return;
    }

    this.step += 1;
    const b1 = 0.9;
    const b2 = 0.999;
    const eps = 1e-8;
    const b1Corr = 1 - Math.pow(b1, this.step);
    const b2Corr = 1 - Math.pow(b2, this.step);

    for (let l = 0; l < this.layers.length; l++) {
      const layer = this.layers[l];
      for (let i = 0; i < layer.w.length; i++) {
        this.mW[l][i] = b1 * this.mW[l][i] + (1 - b1) * dW[l][i];
        this.vW[l][i] = b2 * this.vW[l][i] + (1 - b2) * dW[l][i] * dW[l][i];
        const mwHat = this.mW[l][i] / b1Corr;
        const vwHat = this.vW[l][i] / b2Corr;
        layer.w[i] -= (this.lr * mwHat) / (Math.sqrt(vwHat) + eps);
      }
      for (let j = 0; j < layer.b.length; j++) {
        this.mb[l][j] = b1 * this.mb[l][j] + (1 - b1) * db[l][j];
        this.vb[l][j] = b2 * this.vb[l][j] + (1 - b2) * db[l][j] * db[l][j];
        const mbHat = this.mb[l][j] / b1Corr;
        const vbHat = this.vb[l][j] / b2Corr;
        layer.b[j] -= (this.lr * mbHat) / (Math.sqrt(vbHat) + eps);
      }
    }
  }

  fit(
    XTrain: readonly Float64Array[],
    yTrain: readonly number[],
    XVal?: readonly Float64Array[],
    yVal?: readonly number[],
    epochs = 50,
    batchSize = 64,
    patience = 8
  ): { trainLoss: number[]; valLoss: number[] } {
    const XsTrain = this.scaler.fitTransform(XTrain);
    const XsVal = XVal && XVal.length > 0 ? this.scaler.transform(XVal) : null;

    const trainLoss: number[] = [];
    const valLoss: number[] = [];
    let bestVal = Infinity;
    let bestLayers = this.layers.map((l) => ({
      rows: l.rows,
      cols: l.cols,
      w: new Float64Array(l.w),
      b: new Float64Array(l.b),
    }));
    let wait = 0;

    for (let ep = 0; ep < epochs; ep++) {
      const perm = this.rng.permutation(XsTrain.length);
      for (let start = 0; start < XsTrain.length; start += batchSize) {
        const end = Math.min(XsTrain.length, start + batchSize);
        const batchX: Float64Array[] = [];
        const batchY: number[] = [];
        for (let k = start; k < end; k++) {
          batchX.push(XsTrain[perm[k]]);
          batchY.push(yTrain[perm[k]]);
        }
        const { dW, db } = this.computeLossAndGrads(batchX, batchY);
        this.applyGrads(dW, db);
      }

      const trProbs = this.forwardCache(XsTrain).probs;
      trainLoss.push(binaryLogLoss(yTrain, trProbs));

      if (XsVal && yVal && yVal.length > 0) {
        const valProbs = this.forwardCache(XsVal).probs;
        const vll = binaryLogLoss(yVal, valProbs);
        valLoss.push(vll);

        if (vll < bestVal - 1e-6) {
          bestVal = vll;
          bestLayers = this.layers.map((l) => ({
            rows: l.rows,
            cols: l.cols,
            w: new Float64Array(l.w),
            b: new Float64Array(l.b),
          }));
          wait = 0;
        } else {
          wait += 1;
          if (wait >= patience) break;
        }
      }
    }

    if (XsVal && yVal && yVal.length > 0) {
      this.layers = bestLayers;
    }

    return { trainLoss, valLoss };
  }

  predictProba(X: readonly Float64Array[]): number[] {
    const Xs = this.scaler.transform(X);
    const { probs } = this.forwardCache(Xs);
    return probs.map((p) => Math.max(1e-7, Math.min(1 - 1e-7, p)));
  }
}
