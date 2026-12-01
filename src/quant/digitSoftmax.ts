import {
  ContractFamily,
  ContractSide,
  ContractSpec,
  TickRecord,
} from './contracts';
import { buildDataset } from './features';
import {
  CausalStandardScaler,
  EmpiricalBaseRateBaseline,
  EvaluationReport,
  Lag1MarkovBaseline,
  ManualMLP,
  evaluatePredictions,
  expectedCalibrationError,
} from './model';
import {
  BaselineGateResult,
  FoldMetric,
  evaluateBaselineGate,
} from './backtestAndWalkforward';
import { HitRateStats, computeHitRateStats } from './statsDiagnostics';

export const UNIFORM_10_LOG_LOSS = Math.log(10.0);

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

export function softmaxRow(logits: Float64Array): Float64Array {
  let maxZ = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxZ) maxZ = logits[i];
  }
  const out = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const zc = Math.max(-60, Math.min(60, logits[i] - maxZ));
    const e = Math.exp(zc);
    out[i] = e;
    sum += e;
  }
  for (let i = 0; i < logits.length; i++) out[i] /= sum;
  return out;
}

export function multiclassLogLoss(
  yDigits: readonly number[],
  probs10: readonly Float64Array[]
): number {
  const n = yDigits.length;
  if (n === 0) return UNIFORM_10_LOG_LOSS;
  let total = 0;
  for (let i = 0; i < n; i++) {
    const p = Math.max(1e-7, Math.min(1.0, probs10[i][yDigits[i]]));
    total -= Math.log(p);
  }
  return total / n;
}

export function multiclassCalibration(
  yDigits: readonly number[],
  probs10: readonly Float64Array[],
  nBins = 10
): { ovrEce: number; topClassEce: number } {
  const n = yDigits.length;
  if (n === 0) return { ovrEce: 0, topClassEce: 0 };

  let ovrSum = 0;
  for (let d = 0; d < 10; d++) {
    const yBin = yDigits.map((yd) => (yd === d ? 1 : 0));
    const pCol = probs10.map((row) => row[d]);
    ovrSum += expectedCalibrationError(yBin, pCol, nBins).ece;
  }

  const topCorrect: number[] = [];
  const maxConf: number[] = [];
  for (let i = 0; i < n; i++) {
    let bestD = 0;
    let bestP = probs10[i][0];
    for (let d = 1; d < 10; d++) {
      if (probs10[i][d] > bestP) {
        bestP = probs10[i][d];
        bestD = d;
      }
    }
    topCorrect.push(bestD === yDigits[i] ? 1 : 0);
    maxConf.push(bestP);
  }
  const topClassEce = expectedCalibrationError(topCorrect, maxConf, nBins).ece;
  return { ovrEce: ovrSum / 10, topClassEce };
}

export function buildDigitSoftmaxDataset(
  ticks: readonly TickRecord[],
  lookback = 12
): { X: Float64Array[]; yDigits: number[]; tickIndices: number[] } {
  if (lookback < 1) {
    throw new Error(`lookback must be >= 1, got ${lookback}`);
  }
  const nTicks = ticks.length;
  if (nTicks <= lookback + 1) {
    throw new Error(`Need > ${lookback + 1} ticks, got ${nTicks}`);
  }

  const X: Float64Array[] = [];
  const yDigits: number[] = [];
  const tickIndices: number[] = [];

  for (let tIdx = lookback; tIdx < nTicks - 1; tIdx++) {
    const vec = new Float64Array(10 * lookback);
    for (let lag = 0; lag < lookback; lag++) {
      const d = ticks[tIdx - lag].lastDigit;
      if (d >= 0 && d <= 9) {
        vec[lag * 10 + d] = 1.0;
      }
    }
    X.push(vec);
    yDigits.push(ticks[tIdx + 1].lastDigit);
    tickIndices.push(tIdx);
  }

  return { X, yDigits, tickIndices };
}

export class UniformDigitBaseline {
  fit(): this {
    return this;
  }
  predictProba(n: number): Float64Array[] {
    return Array.from({ length: n }, () => new Float64Array(10).fill(0.1));
  }
}

export class DigitLag1MarkovBaseline {
  readonly smoothing: number;
  transitionMatrix: Float64Array[] = Array.from({ length: 10 }, () => new Float64Array(10).fill(0.1));
  marginal = new Float64Array(10).fill(0.1);

  constructor(smoothing = 2.0) {
    this.smoothing = smoothing;
  }

  fit(ticks: readonly TickRecord[], tickIndices: readonly number[], yDigits: readonly number[]): this {
    const counts = Array.from({ length: 10 }, () => new Float64Array(10));
    const margCounts = new Float64Array(10);
    let total = 0;

    for (let i = 0; i < tickIndices.length; i++) {
      const prevD = ticks[tickIndices[i]].lastDigit;
      const nd = yDigits[i];
      if (prevD >= 0 && prevD <= 9 && nd >= 0 && nd <= 9) {
        counts[prevD][nd] += 1;
        margCounts[nd] += 1;
        total += 1;
      }
    }

    for (let j = 0; j < 10; j++) {
      this.marginal[j] = total > 0 ? (margCounts[j] + this.smoothing * 0.1) / (total + this.smoothing) : 0.1;
    }

    for (let i = 0; i < 10; i++) {
      let rowTot = 0;
      for (let j = 0; j < 10; j++) rowTot += counts[i][j];
      for (let j = 0; j < 10; j++) {
        this.transitionMatrix[i][j] =
          (counts[i][j] + this.smoothing * this.marginal[j]) / (rowTot + this.smoothing);
      }
    }
    return this;
  }

  predictProba(ticks: readonly TickRecord[], tickIndices: readonly number[]): Float64Array[] {
    return tickIndices.map((tIdx) => {
      const prevD = ticks[tIdx].lastDigit;
      return prevD >= 0 && prevD <= 9 ? new Float64Array(this.transitionMatrix[prevD]) : new Float64Array(this.marginal);
    });
  }
}

export interface SoftmaxLayerWeights {
  rows: number;
  cols: number;
  w: Float64Array;
  b: Float64Array;
}

export interface DigitSoftmaxCheckpoint {
  model_type: 'DigitSoftmaxMLP';
  schema_version: number;
  config: {
    lookback: number;
    input_dim: number;
    hidden_dims: number[];
    activation: 'relu' | 'tanh';
    l2_reg: number;
    lr: number;
    optimizer: 'adam' | 'sgd';
    seed: number;
  };
  training_epoch_range: {
    start_epoch: number | null;
    end_epoch: number | null;
    n_train_samples: number;
  };
  scaler: {
    mean: number[];
    std: number[];
  };
  weights: number[][][];
  biases: number[][];
}

export class DigitSoftmaxMLP {
  readonly lookback: number;
  readonly inputDim: number;
  readonly hiddenDims: number[];
  readonly activation: 'relu' | 'tanh';
  readonly l2Reg: number;
  readonly lr: number;
  readonly optimizer: 'adam' | 'sgd';
  readonly seed: number;
  layers: SoftmaxLayerWeights[] = [];
  scaler = new CausalStandardScaler();

  trainEpochStart: number | null = null;
  trainEpochEnd: number | null = null;
  nTrainSamples = 0;

  private rng: SeededRNG;
  private mW: Float64Array[] = [];
  private vW: Float64Array[] = [];
  private mb: Float64Array[] = [];
  private vb: Float64Array[] = [];
  private step = 0;

  constructor(
    lookback = 12,
    hiddenDims: number[] = [32, 16],
    activation: 'relu' | 'tanh' = 'tanh',
    l2Reg = 2e-3,
    lr = 1.5e-3,
    optimizer: 'adam' | 'sgd' = 'adam',
    seed = 42
  ) {
    this.lookback = lookback;
    this.inputDim = 10 * lookback;
    this.hiddenDims = [...hiddenDims];
    this.activation = activation;
    this.l2Reg = l2Reg;
    this.lr = lr;
    this.optimizer = optimizer;
    this.seed = seed;
    this.rng = new SeededRNG(seed);

    const dims = [this.inputDim, ...this.hiddenDims, 10];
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
    probs: Float64Array[];
    preActs: Float64Array[][];
    acts: Float64Array[][];
  } {
    const m = X.length;
    const numLayers = this.layers.length;
    const preActs: Float64Array[][] = Array.from({ length: numLayers }, () => new Array(m));
    const acts: Float64Array[][] = Array.from({ length: numLayers + 1 }, () => new Array(m));
    acts[0] = X.slice();

    const probs = new Array<Float64Array>(m);
    for (let row = 0; row < m; row++) {
      let a = X[row];
      for (let l = 0; l < numLayers; l++) {
        const layer = this.layers[l];
        const z = new Float64Array(layer.cols);
        for (let j = 0; j < layer.cols; j++) {
          let sum = layer.b[j];
          for (let i = 0; i < layer.rows; i++) {
            sum += a[i] * layer.w[i * layer.cols + j];
          }
          z[j] = sum;
        }
        preActs[l][row] = z;

        let aNext: Float64Array;
        if (l < numLayers - 1) {
          aNext = new Float64Array(layer.cols);
          for (let j = 0; j < layer.cols; j++) {
            aNext[j] = this.activation === 'relu' ? (z[j] > 0 ? z[j] : 0) : Math.tanh(z[j]);
          }
        } else {
          aNext = softmaxRow(z);
        }
        acts[l + 1][row] = aNext;
        a = aNext;
      }
      probs[row] = a;
    }

    return { probs, preActs, acts };
  }

  computeLossAndGrads(
    X: readonly Float64Array[],
    yDigits: readonly number[]
  ): { loss: number; dW: Float64Array[]; db: Float64Array[] } {
    const m = X.length;
    const numLayers = this.layers.length;
    const { preActs, acts } = this.forwardCache(X);

    let ce = 0;
    for (let row = 0; row < m; row++) {
      const logits = preActs[numLayers - 1][row];
      let maxZ = -Infinity;
      for (let j = 0; j < 10; j++) if (logits[j] > maxZ) maxZ = logits[j];
      let sumExp = 0;
      for (let j = 0; j < 10; j++) sumExp += Math.exp(logits[j] - maxZ);
      const logSumExp = maxZ + Math.log(sumExp);
      ce += logSumExp - logits[yDigits[row]];
    }
    ce /= m;

    let wSq = 0;
    for (const layer of this.layers) {
      for (let i = 0; i < layer.w.length; i++) wSq += layer.w[i] * layer.w[i];
    }
    const loss = ce + 0.5 * this.l2Reg * wSq;

    const dW = this.layers.map((l) => new Float64Array(l.w.length));
    const db = this.layers.map((l) => new Float64Array(l.b.length));

    let dzBatch = new Array<Float64Array>(m);
    for (let row = 0; row < m; row++) {
      const dz = new Float64Array(10);
      const probsRow = acts[numLayers][row];
      const target = yDigits[row];
      for (let j = 0; j < 10; j++) {
        dz[j] = (probsRow[j] - (j === target ? 1 : 0)) / m;
      }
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

  setTrainingEpochRange(startEpoch: number | null, endEpoch: number | null, nTrainSamples: number): void {
    this.trainEpochStart = startEpoch;
    this.trainEpochEnd = endEpoch;
    this.nTrainSamples = nTrainSamples;
  }

  fit(
    XTrain: readonly Float64Array[],
    yTrain: readonly number[],
    XVal?: readonly Float64Array[],
    yVal?: readonly number[],
    epochs = 50,
    batchSize = 64,
    patience = 8,
    epochRange?: [number, number]
  ): { trainLoss: number[]; valLoss: number[] } {
    const XsTrain = this.scaler.fitTransform(XTrain);
    const XsVal = XVal && XVal.length > 0 ? this.scaler.transform(XVal) : null;
    if (epochRange) {
      this.setTrainingEpochRange(epochRange[0], epochRange[1], XTrain.length);
    } else {
      this.nTrainSamples = XTrain.length;
    }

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
      trainLoss.push(multiclassLogLoss(yTrain, trProbs));

      if (XsVal && yVal && yVal.length > 0) {
        const valProbs = this.forwardCache(XsVal).probs;
        const vll = multiclassLogLoss(yVal, valProbs);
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

  predictProba(X: readonly Float64Array[]): Float64Array[] {
    const Xs = this.scaler.transform(X);
    const { probs } = this.forwardCache(Xs);
    return probs.map((row) => {
      const out = new Float64Array(10);
      let s = 0;
      for (let d = 0; d < 10; d++) {
        out[d] = Math.max(1e-7, row[d]);
        s += out[d];
      }
      for (let d = 0; d < 10; d++) out[d] /= s;
      return out;
    });
  }

  toJSON(): DigitSoftmaxCheckpoint {
    if (!this.scaler.mean || !this.scaler.std) {
      throw new Error('Cannot serialize DigitSoftmaxMLP before scaler is fitted');
    }
    const weights: number[][][] = this.layers.map((layer) => {
      const mat: number[][] = [];
      for (let i = 0; i < layer.rows; i++) {
        const row: number[] = [];
        for (let j = 0; j < layer.cols; j++) {
          row.push(layer.w[i * layer.cols + j]);
        }
        mat.push(row);
      }
      return mat;
    });
    const biases: number[][] = this.layers.map((layer) => Array.from(layer.b));
    return {
      model_type: 'DigitSoftmaxMLP',
      schema_version: 1,
      config: {
        lookback: this.lookback,
        input_dim: this.inputDim,
        hidden_dims: [...this.hiddenDims],
        activation: this.activation,
        l2_reg: this.l2Reg,
        lr: this.lr,
        optimizer: this.optimizer,
        seed: this.seed,
      },
      training_epoch_range: {
        start_epoch: this.trainEpochStart,
        end_epoch: this.trainEpochEnd,
        n_train_samples: this.nTrainSamples,
      },
      scaler: {
        mean: Array.from(this.scaler.mean),
        std: Array.from(this.scaler.std),
      },
      weights,
      biases,
    };
  }

  static fromJSON(data: DigitSoftmaxCheckpoint): DigitSoftmaxMLP {
    const cfg = data.config;
    const model = new DigitSoftmaxMLP(
      cfg.lookback,
      cfg.hidden_dims,
      cfg.activation,
      cfg.l2_reg,
      cfg.lr,
      cfg.optimizer,
      cfg.seed
    );
    model.setTrainingEpochRange(
      data.training_epoch_range.start_epoch,
      data.training_epoch_range.end_epoch,
      data.training_epoch_range.n_train_samples
    );
    model.scaler.mean = Float64Array.from(data.scaler.mean);
    model.scaler.std = Float64Array.from(data.scaler.std);
    model.layers = data.weights.map((mat, idx) => {
      const rows = mat.length;
      const cols = mat[0].length;
      const w = new Float64Array(rows * cols);
      for (let i = 0; i < rows; i++) {
        for (let j = 0; j < cols; j++) {
          w[i * cols + j] = mat[i][j];
        }
      }
      const b = Float64Array.from(data.biases[idx]);
      return { rows, cols, w, b };
    });
    return model;
  }
}

export function marginalizeDigitProbs(
  probs10: readonly Float64Array[],
  spec: ContractSpec
): number[] {
  if (spec.family === ContractFamily.RISE_FALL) {
    throw new Error(`Digit probability marginalization is undefined for ${spec.side}`);
  }
  return probs10.map((p) => {
    let win = 0;
    if (spec.side === ContractSide.OVER) {
      for (let d = spec.barrier + 1; d <= 9; d++) win += p[d];
    } else if (spec.side === ContractSide.UNDER) {
      for (let d = 0; d < spec.barrier; d++) win += p[d];
    } else if (spec.side === ContractSide.EVEN) {
      for (const d of [0, 2, 4, 6, 8]) win += p[d];
    } else if (spec.side === ContractSide.ODD) {
      for (const d of [1, 3, 5, 7, 9]) win += p[d];
    } else if (spec.side === ContractSide.MATCH) {
      win = p[spec.targetDigit];
    } else if (spec.side === ContractSide.DIFF) {
      win = 1.0 - p[spec.targetDigit];
    }
    return Math.max(1e-7, Math.min(1 - 1e-7, win));
  });
}

export interface MulticlassDigitReport {
  modelName: string;
  nSamples: number;
  logLoss: number;
  uniformLogLossRef: number;
  top1Correct: number;
  top1Accuracy: number;
  top1Stats: HitRateStats;
  ovrEce: number;
  topClassEce: number;
}

export interface DigitSoftmaxComparisonSummary {
  nFolds: number;
  totalTestSamples: number;
  uniformMulticlass: MulticlassDigitReport;
  markov10Multiclass: MulticlassDigitReport;
  softmaxMulticlass: MulticlassDigitReport;
  binaryMlpReport: EvaluationReport;
  softmaxMarginalizedReport: EvaluationReport;
  rawBinaryMlpReport: EvaluationReport;
  rawSoftmaxMarginalizedReport: EvaluationReport;
  markovBinaryReport: EvaluationReport;
  markov10MarginalizedReport: EvaluationReport;
  baseRateReport: EvaluationReport;
  binaryMlpGate: BaselineGateResult;
  softmaxMarginalizedGate: BaselineGateResult;
}

function buildMulticlassReport(
  modelName: string,
  yDigits: readonly number[],
  probs10: readonly Float64Array[]
): MulticlassDigitReport {
  const n = yDigits.length;
  const ll = multiclassLogLoss(yDigits, probs10);
  let correct = 0;
  for (let i = 0; i < n; i++) {
    let bestD = 0;
    let bestP = probs10[i][0];
    for (let d = 1; d < 10; d++) {
      if (probs10[i][d] > bestP) {
        bestP = probs10[i][d];
        bestD = d;
      }
    }
    if (bestD === yDigits[i]) correct += 1;
  }
  const { ovrEce, topClassEce } = multiclassCalibration(yDigits, probs10);
  const top1Stats = computeHitRateStats(correct, n, 0.1, 0.1);
  return {
    modelName,
    nSamples: n,
    logLoss: ll,
    uniformLogLossRef: UNIFORM_10_LOG_LOSS,
    top1Correct: correct,
    top1Accuracy: n > 0 ? correct / n : 0,
    top1Stats,
    ovrEce,
    topClassEce,
  };
}

export function runDigitSoftmaxComparison(
  ticks: readonly TickRecord[],
  spec: ContractSpec,
  payout: number,
  options: {
    trainWindow?: number;
    valWindow?: number;
    testWindow?: number;
    expanding?: boolean;
    activeMinEdge?: number;
    safetyBuffer?: number;
    minEv?: number;
    seed?: number;
  } = {}
): DigitSoftmaxComparisonSummary {
  if (spec.family === ContractFamily.RISE_FALL) {
    throw new Error('DigitSoftmaxMLP head-to-head comparison applies only to digit contract families');
  }
  const {
    trainWindow = 500,
    valWindow = 150,
    testWindow = 150,
    expanding = false,
    activeMinEdge = 0.01,
    safetyBuffer = 0.0,
    minEv = 0.0,
    seed = 42,
  } = options;

  const binDs = buildDataset(ticks, spec);
  const digDs = buildDigitSoftmaxDataset(ticks, spec.lookback);
  const n = binDs.X.length;
  const minNeeded = trainWindow + valWindow + testWindow;
  if (n < minNeeded) {
    throw new Error(`Need at least ${minNeeded} feature rows for comparison, got ${n}`);
  }

  const allYDig: number[] = [];
  const allP10Soft: Float64Array[] = [];
  const allP10Mk: Float64Array[] = [];
  const allP10Uni: Float64Array[] = [];

  const allYBin: number[] = [];
  const allPMlp: number[] = [];
  const allPSoftBin: number[] = [];
  const allPMkBin: number[] = [];
  const allPMk10Bin: number[] = [];
  const allPBase: number[] = [];

  const foldsMlp: FoldMetric[] = [];
  const foldsSoft: FoldMetric[] = [];
  let cumMlpPnl = 0;
  let cumSoftPnl = 0;

  let cursor = trainWindow + valWindow;
  let foldIdx = 0;

  while (cursor < n) {
    const testEnd = Math.min(n, cursor + testWindow);
    const trStart = expanding ? 0 : cursor - valWindow - trainWindow;
    const trEnd = cursor - valWindow;
    const valStart = trEnd;
    const valEnd = cursor;

    const idxTr = binDs.tickIndices.slice(trStart, trEnd);
    const idxTe = binDs.tickIndices.slice(cursor, testEnd);

    const binMlp = new ManualMLP(binDs.X[0].length, [24, 12], 'tanh', 2e-3, 1.5e-3, 'adam', seed + foldIdx);
    binMlp.fit(
      binDs.X.slice(trStart, trEnd),
      binDs.y.slice(trStart, trEnd),
      binDs.X.slice(valStart, valEnd),
      binDs.y.slice(valStart, valEnd),
      45,
      64,
      7
    );
    const pMlp = binMlp.predictProba(binDs.X.slice(cursor, testEnd));

    const softMlp = new DigitSoftmaxMLP(spec.lookback, [32, 16], 'tanh', 2e-3, 1.5e-3, 'adam', seed + foldIdx);
    softMlp.fit(
      digDs.X.slice(trStart, trEnd),
      digDs.yDigits.slice(trStart, trEnd),
      digDs.X.slice(valStart, valEnd),
      digDs.yDigits.slice(valStart, valEnd),
      45,
      64,
      7,
      [ticks[idxTr[0]].epoch, ticks[idxTr[idxTr.length - 1]].epoch]
    );
    const p10Soft = softMlp.predictProba(digDs.X.slice(cursor, testEnd));
    const p10Mk = new DigitLag1MarkovBaseline(2.0).fit(ticks, idxTr, digDs.yDigits.slice(trStart, trEnd)).predictProba(ticks, idxTe);
    const p10Uni = new UniformDigitBaseline().fit().predictProba(idxTe.length);

    const pSoftBin = marginalizeDigitProbs(p10Soft, spec);
    const pMk10Bin = marginalizeDigitProbs(p10Mk, spec);

    const yTrBin = binDs.y.slice(trStart, trEnd);
    const yTeBin = binDs.y.slice(cursor, testEnd);
    const pBase = new EmpiricalBaseRateBaseline().fit(yTrBin).predictProba(yTeBin.length);
    const pMkBin = new Lag1MarkovBaseline(spec).fit(ticks, idxTr, yTrBin).predictProba(ticks, idxTe);

    const fMlp = evaluatePredictions(yTeBin, pMlp, payout, activeMinEdge, safetyBuffer, minEv, true);
    const fSoft = evaluatePredictions(yTeBin, pSoftBin, payout, activeMinEdge, safetyBuffer, minEv, true);
    const fMk = evaluatePredictions(yTeBin, pMkBin, payout, activeMinEdge, safetyBuffer, minEv, true);
    const fBs = evaluatePredictions(yTeBin, pBase, payout, activeMinEdge, safetyBuffer, minEv, true);
    cumMlpPnl += fMlp.realizedPnl;
    cumSoftPnl += fSoft.realizedPnl;

    foldsMlp.push({
      foldIndex: foldIdx + 1,
      testSamples: yTeBin.length,
      mlpLogLoss: fMlp.logLoss,
      markovLogLoss: fMk.logLoss,
      baseLogLoss: fBs.logLoss,
      mlpBrier: fMlp.brierScore,
      markovBrier: fMk.brierScore,
      baseBrier: fBs.brierScore,
      mlpEce: fMlp.ece,
      markovEce: fMk.ece,
      baseEce: fBs.ece,
      mlpTrades: fMlp.nTrades,
      mlpPnl: fMlp.realizedPnl,
      cumMlpPnl,
    });
    foldsSoft.push({
      foldIndex: foldIdx + 1,
      testSamples: yTeBin.length,
      mlpLogLoss: fSoft.logLoss,
      markovLogLoss: fMk.logLoss,
      baseLogLoss: fBs.logLoss,
      mlpBrier: fSoft.brierScore,
      markovBrier: fMk.brierScore,
      baseBrier: fBs.brierScore,
      mlpEce: fSoft.ece,
      markovEce: fMk.ece,
      baseEce: fBs.ece,
      mlpTrades: fSoft.nTrades,
      mlpPnl: fSoft.realizedPnl,
      cumMlpPnl: cumSoftPnl,
    });

    allYDig.push(...digDs.yDigits.slice(cursor, testEnd));
    allP10Soft.push(...p10Soft);
    allP10Mk.push(...p10Mk);
    allP10Uni.push(...p10Uni);

    allYBin.push(...yTeBin);
    allPMlp.push(...pMlp);
    allPSoftBin.push(...pSoftBin);
    allPMkBin.push(...pMkBin);
    allPMk10Bin.push(...pMk10Bin);
    allPBase.push(...pBase);

    cursor = testEnd;
    foldIdx += 1;
    if (testEnd === n) break;
  }

  const rawBinaryMlpReport = evaluatePredictions(allYBin, allPMlp, payout, activeMinEdge, safetyBuffer, minEv, true);
  const rawSoftmaxMarginalizedReport = evaluatePredictions(
    allYBin,
    allPSoftBin,
    payout,
    activeMinEdge,
    safetyBuffer,
    minEv,
    true
  );
  const markovBinaryReport = evaluatePredictions(allYBin, allPMkBin, payout, activeMinEdge, safetyBuffer, minEv, true);
  const markov10MarginalizedReport = evaluatePredictions(
    allYBin,
    allPMk10Bin,
    payout,
    activeMinEdge,
    safetyBuffer,
    minEv,
    true
  );
  const baseRateReport = evaluatePredictions(allYBin, allPBase, payout, activeMinEdge, safetyBuffer, minEv, true);

  const binaryMlpGate = evaluateBaselineGate(rawBinaryMlpReport, markovBinaryReport, baseRateReport, foldsMlp);
  const softmaxMarginalizedGate = evaluateBaselineGate(
    rawSoftmaxMarginalizedReport,
    markovBinaryReport,
    baseRateReport,
    foldsSoft
  );

  const binaryMlpReport = evaluatePredictions(
    allYBin,
    allPMlp,
    payout,
    activeMinEdge,
    safetyBuffer,
    minEv,
    binaryMlpGate.passed
  );
  const softmaxMarginalizedReport = evaluatePredictions(
    allYBin,
    allPSoftBin,
    payout,
    activeMinEdge,
    safetyBuffer,
    minEv,
    softmaxMarginalizedGate.passed
  );

  return {
    nFolds: foldIdx,
    totalTestSamples: allYBin.length,
    uniformMulticlass: buildMulticlassReport('Uniform (0..9)', allYDig, allP10Uni),
    markov10Multiclass: buildMulticlassReport('10x10 Lag-1 Markov', allYDig, allP10Mk),
    softmaxMulticlass: buildMulticlassReport('DigitSoftmaxMLP (10-class)', allYDig, allP10Soft),
    binaryMlpReport,
    softmaxMarginalizedReport,
    rawBinaryMlpReport,
    rawSoftmaxMarginalizedReport,
    markovBinaryReport,
    markov10MarginalizedReport,
    baseRateReport,
    binaryMlpGate,
    softmaxMarginalizedGate,
  };
}
