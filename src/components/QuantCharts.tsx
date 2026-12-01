import React from 'react';
import { CalibrationBin } from '../quant/model';
import { FoldMetric } from '../quant/backtestAndWalkforward';
import { TickRecord } from '../quant/contracts';

export const CalibrationChart: React.FC<{ bins: CalibrationBin[]; title?: string }> = ({
  bins,
  title = 'Reliability Diagram (Predicted vs Empirical Win Rate)',
}) => {
  const w = 520;
  const h = 280;
  const pad = { top: 24, right: 24, bottom: 40, left: 48 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const nonEmpty = bins.filter((b) => b.count > 0);
  const maxCnt = Math.max(1, ...bins.map((b) => b.count));

  const xScale = (v: number) => pad.left + v * plotW;
  const yScale = (v: number) => pad.top + (1 - v) * plotH;

  return (
    <div className="w-full">
      <div className="flex items-center justify-between mb-3">
        <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
        <span className="text-xs text-slate-500 font-mono tabular-nums">
          Dashed: Perfect Calibration (y = x)
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto overflow-visible">
        {[0, 0.25, 0.5, 0.75, 1.0].map((tick) => (
          <g key={tick}>
            <line
              x1={pad.left}
              y1={yScale(tick)}
              x2={w - pad.right}
              y2={yScale(tick)}
              stroke="#e2e8f0"
              strokeWidth="1"
            />
            <text
              x={pad.left - 8}
              y={yScale(tick) + 4}
              textAnchor="end"
              className="fill-slate-500 text-[10px] font-mono"
            >
              {(tick * 100).toFixed(0)}%
            </text>
            <text
              x={xScale(tick)}
              y={h - pad.bottom + 16}
              textAnchor="middle"
              className="fill-slate-500 text-[10px] font-mono"
            >
              {(tick * 100).toFixed(0)}%
            </text>
          </g>
        ))}

        {/* Histogram sample density at bottom */}
        {bins.map((b, i) => {
          const barH = (b.count / maxCnt) * (plotH * 0.22);
          const bx = xScale(b.binLower) + 2;
          const bw = Math.max(4, plotW / bins.length - 4);
          return (
            <rect
              key={i}
              x={bx}
              y={pad.top + plotH - barH}
              width={bw}
              height={barH}
              fill="#cbd5e1"
              opacity={0.5}
              rx={2}
            />
          );
        })}

        {/* Perfect calibration line */}
        <line
          x1={xScale(0)}
          y1={yScale(0)}
          x2={xScale(1)}
          y2={yScale(1)}
          stroke="#64748b"
          strokeWidth="1.5"
          strokeDasharray="4 4"
        />

        {/* Empirical line */}
        {nonEmpty.length > 1 && (
          <polyline
            fill="none"
            stroke="#0f766e"
            strokeWidth="2"
            points={nonEmpty.map((b) => `${xScale(b.avgPred)},${yScale(b.empiricalRate)}`).join(' ')}
          />
        )}

        {nonEmpty.map((b, idx) => (
          <circle
            key={idx}
            cx={xScale(b.avgPred)}
            cy={yScale(b.empiricalRate)}
            r={Math.max(3.5, Math.min(7, 2.5 + Math.sqrt(b.count) * 0.35))}
            fill="#0f766e"
            stroke="#ffffff"
            strokeWidth="1.5"
          />
        ))}

        <text
          x={pad.left + plotW / 2}
          y={h - 4}
          textAnchor="middle"
          className="fill-slate-500 text-[11px]"
        >
          Predicted Probability Bin
        </text>
      </svg>
    </div>
  );
};

export const WalkForwardChart: React.FC<{ folds: FoldMetric[] }> = ({ folds }) => {
  if (folds.length === 0) {
    return (
      <div className="h-56 flex items-center justify-center text-sm text-slate-500">
        No walk-forward folds evaluated yet.
      </div>
    );
  }

  const w = 560;
  const h = 260;
  const pad = { top: 24, right: 24, bottom: 36, left: 54 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const allLL = folds.flatMap((f) => [f.mlpLogLoss, f.markovLogLoss, f.baseLogLoss]);
  const minLL = Math.max(0, Math.min(...allLL) - 0.03);
  const maxLL = Math.max(...allLL) + 0.03;
  const span = Math.max(0.05, maxLL - minLL);

  const xScale = (idx: number) =>
    folds.length === 1 ? pad.left + plotW / 2 : pad.left + (idx / (folds.length - 1)) * plotW;
  const yScale = (val: number) => pad.top + ((maxLL - val) / span) * plotH;

  const makePoints = (fn: (f: FoldMetric) => number) =>
    folds.map((f, idx) => `${xScale(idx)},${yScale(fn(f))}`).join(' ');

  return (
    <div className="w-full">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <h3 className="text-sm font-semibold text-slate-900">
          Out-of-Sample Fold Log-Loss (Lower is Better)
        </h3>
        <div className="flex items-center gap-4 text-xs text-slate-600 font-mono">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-teal-700 inline-block" /> MLP
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-amber-600 inline-block" /> Lag-1 Markov
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-slate-400 inline-block" /> Base Rate
          </span>
        </div>
      </div>

      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto overflow-visible">
        {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
          const val = minLL + frac * span;
          const y = yScale(val);
          return (
            <g key={frac}>
              <line x1={pad.left} y1={y} x2={w - pad.right} y2={y} stroke="#e2e8f0" strokeWidth="1" />
              <text x={pad.left - 8} y={y + 4} textAnchor="end" className="fill-slate-500 text-[10px] font-mono">
                {val.toFixed(3)}
              </text>
            </g>
          );
        })}

        <polyline fill="none" stroke="#94a3b8" strokeWidth="1.5" strokeDasharray="4 3" points={makePoints((f) => f.baseLogLoss)} />
        <polyline fill="none" stroke="#d97706" strokeWidth="1.75" points={makePoints((f) => f.markovLogLoss)} />
        <polyline fill="none" stroke="#0f766e" strokeWidth="2.25" points={makePoints((f) => f.mlpLogLoss)} />

        {folds.map((f, idx) => (
          <g key={f.foldIndex}>
            <circle cx={xScale(idx)} cy={yScale(f.mlpLogLoss)} r="3.5" fill="#0f766e" />
            <text x={xScale(idx)} y={h - 12} textAnchor="middle" className="fill-slate-500 text-[10px] font-mono">
              F{f.foldIndex}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
};

export const LivePriceSparkline: React.FC<{ ticks: TickRecord[] }> = ({ ticks }) => {
  const slice = ticks.slice(-60);
  if (slice.length < 2) {
    return (
      <div className="h-36 flex items-center justify-center text-xs text-slate-500">
        Waiting for tick stream...
      </div>
    );
  }
  const w = 560;
  const h = 150;
  const pad = { top: 14, right: 16, bottom: 20, left: 56 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const quotes = slice.map((t) => t.quote);
  const minQ = Math.min(...quotes);
  const maxQ = Math.max(...quotes);
  const span = Math.max(1e-6, maxQ - minQ);
  const pip = slice[slice.length - 1].pipSize;

  const xScale = (i: number) => pad.left + (i / (slice.length - 1)) * plotW;
  const yScale = (q: number) => pad.top + ((maxQ - q) / span) * plotH;

  const points = slice.map((t, i) => `${xScale(i)},${yScale(t.quote)}`).join(' ');

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto overflow-visible">
      {[0, 0.5, 1].map((f) => {
        const val = minQ + f * span;
        const y = yScale(val);
        return (
          <g key={f}>
            <line x1={pad.left} y1={y} x2={w - pad.right} y2={y} stroke="#e2e8f0" strokeWidth="1" />
            <text x={pad.left - 8} y={y + 3} textAnchor="end" className="fill-slate-500 text-[10px] font-mono">
              {val.toFixed(pip)}
            </text>
          </g>
        );
      })}
      <polyline fill="none" stroke="#0f172a" strokeWidth="1.75" points={points} />
      <circle
        cx={xScale(slice.length - 1)}
        cy={yScale(slice[slice.length - 1].quote)}
        r="4"
        fill="#0f766e"
      />
    </svg>
  );
};

export const StakingEquityChart: React.FC<{
  equityCurve: number[];
  startBankroll: number;
  targetBankroll: number;
}> = ({ equityCurve, startBankroll, targetBankroll }) => {
  if (equityCurve.length < 2) {
    return (
      <div className="h-44 flex items-center justify-center text-xs text-slate-500">
        No trades triggered on current signal gate thresholds (all HOLD).
      </div>
    );
  }
  const w = 560;
  const h = 210;
  const pad = { top: 20, right: 20, bottom: 28, left: 52 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const minE = Math.min(0, ...equityCurve);
  const maxE = Math.max(targetBankroll * 1.05, ...equityCurve);
  const span = Math.max(1, maxE - minE);

  const xScale = (i: number) => pad.left + (i / (equityCurve.length - 1)) * plotW;
  const yScale = (v: number) => pad.top + ((maxE - v) / span) * plotH;

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto overflow-visible">
      <line
        x1={pad.left}
        y1={yScale(targetBankroll)}
        x2={w - pad.right}
        y2={yScale(targetBankroll)}
        stroke="#16a34a"
        strokeDasharray="4 3"
        strokeWidth="1.25"
      />
      <text x={w - pad.right} y={yScale(targetBankroll) - 4} textAnchor="end" className="fill-emerald-700 text-[10px] font-mono">
        Target ${targetBankroll.toFixed(0)}
      </text>

      <line
        x1={pad.left}
        y1={yScale(startBankroll)}
        x2={w - pad.right}
        y2={yScale(startBankroll)}
        stroke="#94a3b8"
        strokeDasharray="3 3"
        strokeWidth="1"
      />

      <polyline
        fill="none"
        stroke="#0f172a"
        strokeWidth="2"
        points={equityCurve.map((v, i) => `${xScale(i)},${yScale(v)}`).join(' ')}
      />
    </svg>
  );
};
