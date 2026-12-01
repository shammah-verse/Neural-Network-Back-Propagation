import React, { useMemo, useState } from 'react';
import {
  exactMarkovDPStreakProbs,
  simulateStakingPath,
  StakingMode,
} from '../quant/backtestAndWalkforward';
import { breakEvenProb, expectedValue } from '../quant/contracts';
import { StakingEquityChart } from './QuantCharts';

interface StakingDPViewProps {
  defaultPayout: number;
  defaultWinProb: number;
  lastOosOutcomes: number[];
  lastOosProbs: number[];
}

export const StakingDPView: React.FC<StakingDPViewProps> = ({
  defaultPayout,
  defaultWinProb,
  lastOosOutcomes,
  lastOosProbs,
}) => {
  const [pWin, setPWin] = useState(Number(defaultWinProb.toFixed(4)));
  const [payout, setPayout] = useState(Number(defaultPayout.toFixed(4)));
  const [startBankroll, setStartBankroll] = useState(100);
  const [targetBankroll, setTargetBankroll] = useState(125);
  const [baseStake, setBaseStake] = useState(1);
  const [maxSteps, setMaxSteps] = useState(60);
  const [multiplier, setMultiplier] = useState(1.0);
  const [stakingMode, setStakingMode] = useState<StakingMode>('fractional_kelly');
  const [kellyFraction, setKellyFraction] = useState(0.25);

  const beProb = useMemo(() => (payout > 1.0 ? breakEvenProb(payout) : 0.5), [payout]);
  const unitEv = useMemo(() => (payout > 1.0 ? expectedValue(pWin, payout, 1.0) : 0), [pWin, payout]);

  const dpResult = useMemo(() => {
    try {
      return exactMarkovDPStreakProbs(
        pWin,
        payout,
        startBankroll,
        Math.max(startBankroll + 1, targetBankroll),
        baseStake,
        maxSteps,
        multiplier
      );
    } catch {
      return null;
    }
  }, [pWin, payout, startBankroll, targetBankroll, baseStake, maxSteps, multiplier]);

  const pathOutcome = useMemo(() => {
    if (lastOosOutcomes.length === 0) return null;
    return simulateStakingPath(lastOosOutcomes, lastOosProbs, payout, {
      startBankroll,
      targetBankroll: Math.max(startBankroll + 1, targetBankroll),
      baseStake,
      mode: stakingMode,
      kellyFraction,
      maxRiskPct: 0.05,
      martingaleMult: Math.max(1.0, multiplier),
    });
  }, [
    lastOosOutcomes,
    lastOosProbs,
    payout,
    startBankroll,
    targetBankroll,
    baseStake,
    stakingMode,
    kellyFraction,
    multiplier,
  ]);

  const fullKelly = Math.max(0, (pWin * (payout - 1) - (1 - pWin)) / Math.max(1e-9, payout - 1));

  return (
    <div className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-start justify-between gap-4 mb-5">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Exact Finite-Horizon Markov / DP Streak & Ruin Solver
            </h2>
            <p className="text-sm text-slate-600 mt-0.5">
              Separates probability estimation from position sizing. Computes exact absorption probabilities (HIT, BUST, TIMEOUT) over (bankroll, loss-streak) states.
            </p>
          </div>
          <div className="text-xs font-mono tabular-nums text-slate-600">
            Break-Even p: <strong className="text-slate-900">{(beProb * 100).toFixed(2)}%</strong>
            <span className="mx-2 text-slate-300">·</span>
            Unit EV:{' '}
            <strong className={unitEv > 0 ? 'text-emerald-700' : 'text-rose-700'}>
              {unitEv >= 0 ? '+' : ''}
              {unitEv.toFixed(4)}
            </strong>
          </div>
        </div>

        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-6">
          <label className="block">
            <span className="text-xs font-medium text-slate-600">Win Prob (p)</span>
            <input
              type="number"
              step="0.005"
              min="0.01"
              max="0.99"
              value={pWin}
              onChange={(e) => setPWin(Math.max(0.01, Math.min(0.99, Number(e.target.value) || 0.5)))}
              className="mt-1 w-full px-3 py-2 text-sm font-mono tabular-nums bg-white border border-slate-200 rounded-md focus:outline-none focus:ring-2 focus:ring-slate-900"
            />
          </label>
          <label className="block">
            <span className="text-xs font-medium text-slate-600">Total Payout / $1</span>
            <input
              type="number"
              step="0.01"
              min="1.02"
              max="15"
              value={payout}
              onChange={(e) => setPayout(Math.max(1.02, Number(e.target.value) || 1.95))}
              className="mt-1 w-full px-3 py-2 text-sm font-mono tabular-nums bg-white border border-slate-200 rounded-md focus:outline-none focus:ring-2 focus:ring-slate-900"
            />
          </label>
          <label className="block">
            <span className="text-xs font-medium text-slate-600">Start / Target ($)</span>
            <div className="mt-1 flex gap-2">
              <input
                type="number"
                min="5"
                max="1000"
                value={startBankroll}
                onChange={(e) => setStartBankroll(Math.max(5, Number(e.target.value) || 100))}
                className="w-1/2 px-2.5 py-2 text-sm font-mono tabular-nums bg-white border border-slate-200 rounded-md"
              />
              <input
                type="number"
                min="6"
                max="2000"
                value={targetBankroll}
                onChange={(e) => setTargetBankroll(Math.max(startBankroll + 1, Number(e.target.value) || 125))}
                className="w-1/2 px-2.5 py-2 text-sm font-mono tabular-nums bg-white border border-slate-200 rounded-md"
              />
            </div>
          </label>
          <label className="block">
            <span className="text-xs font-medium text-slate-600">Base Stake / Horizon / Mult</span>
            <div className="mt-1 flex gap-1.5">
              <input
                type="number"
                min="1"
                max="50"
                value={baseStake}
                onChange={(e) => setBaseStake(Math.max(1, Number(e.target.value) || 1))}
                className="w-1/3 px-2 py-2 text-sm font-mono tabular-nums bg-white border border-slate-200 rounded-md"
                title="Base stake"
              />
              <input
                type="number"
                min="5"
                max="150"
                value={maxSteps}
                onChange={(e) => setMaxSteps(Math.max(5, Math.min(150, Number(e.target.value) || 60)))}
                className="w-1/3 px-2 py-2 text-sm font-mono tabular-nums bg-white border border-slate-200 rounded-md"
                title="Max steps"
              />
              <input
                type="number"
                step="0.25"
                min="1"
                max="3"
                value={multiplier}
                onChange={(e) => setMultiplier(Math.max(1, Math.min(3, Number(e.target.value) || 1)))}
                className="w-1/3 px-2 py-2 text-sm font-mono tabular-nums bg-white border border-slate-200 rounded-md"
                title="Loss multiplier (1.0 = flat)"
              />
            </div>
          </label>
        </div>

        {dpResult && (
          <div className="grid grid-cols-2 md:grid-cols-5 gap-4 pt-4 border-t border-slate-200">
            <div>
              <div className="text-xs text-slate-500">P(HIT Target)</div>
              <div className="text-xl font-semibold font-mono tabular-nums text-emerald-700 mt-1">
                {(dpResult.pHit * 100).toFixed(2)}%
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">P(BUST Ruin)</div>
              <div className="text-xl font-semibold font-mono tabular-nums text-rose-700 mt-1">
                {(dpResult.pBust * 100).toFixed(2)}%
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">P(TIMEOUT)</div>
              <div className="text-xl font-semibold font-mono tabular-nums text-slate-800 mt-1">
                {(dpResult.pTimeout * 100).toFixed(2)}%
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Expected Steps</div>
              <div className="text-xl font-semibold font-mono tabular-nums text-slate-900 mt-1">
                {dpResult.expectedSteps.toFixed(1)}
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">E[Terminal Bankroll]</div>
              <div
                className={`text-xl font-semibold font-mono tabular-nums mt-1 ${
                  dpResult.expectedFinalBankroll >= startBankroll ? 'text-emerald-700' : 'text-rose-700'
                }`}
              >
                ${dpResult.expectedFinalBankroll.toFixed(2)}
              </div>
            </div>
          </div>
        )}

        <div className="mt-4 pt-3 border-t border-slate-100 text-xs text-slate-600">
          Mathematical invariant: By Optional Stopping / Martingale Conservation, when unit EV is negative (
          <span className="font-mono tabular-nums">p &lt; 1/payout</span>), increasing loss multiplier reshapes variance toward high-frequency small wins plus catastrophic tail ruin without raising{' '}
          <span className="font-mono">E[Terminal Bankroll]</span> above start bankroll. Full Kelly fraction at current inputs:{' '}
          <span className="font-mono tabular-nums font-semibold text-slate-900">
            {(fullKelly * 100).toFixed(2)}%
          </span>
          .
        </div>
      </div>

      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Out-of-Sample Staking Trajectory Simulation
            </h2>
            <p className="text-sm text-slate-600 mt-0.5">
              Applies selected sizing guardrail to the out-of-sample predictions from the latest walk-forward run.
            </p>
          </div>
          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
            {(
              [
                { id: 'flat_unit', label: 'Flat Unit' },
                { id: 'fractional_kelly', label: 'Fractional Kelly' },
                { id: 'isolated_martingale', label: 'Isolated Progression' },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => setStakingMode(opt.id)}
                className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  stakingMode === opt.id
                    ? 'bg-white text-slate-900 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        {stakingMode === 'fractional_kelly' && (
          <div className="mb-4 flex items-center gap-4 text-xs text-slate-600">
            <span>Kelly Fraction:</span>
            <input
              type="range"
              min="0.05"
              max="0.5"
              step="0.05"
              value={kellyFraction}
              onChange={(e) => setKellyFraction(Number(e.target.value))}
              className="w-40"
            />
            <span className="font-mono tabular-nums text-slate-900">{kellyFraction.toFixed(2)}x (capped 5%/trade)</span>
          </div>
        )}

        {pathOutcome ? (
          <>
            <StakingEquityChart
              equityCurve={pathOutcome.equityCurve}
              startBankroll={startBankroll}
              targetBankroll={targetBankroll}
            />
            <div className="grid grid-cols-2 md:grid-cols-5 gap-4 mt-4 pt-4 border-t border-slate-200 text-xs">
              <div>
                <span className="text-slate-500">Terminal Status</span>
                <div
                  className={`font-mono font-semibold mt-0.5 ${
                    pathOutcome.status === 'HIT'
                      ? 'text-emerald-700'
                      : pathOutcome.status === 'BUST'
                        ? 'text-rose-700'
                        : 'text-slate-800'
                  }`}
                >
                  {pathOutcome.status}
                </div>
              </div>
              <div>
                <span className="text-slate-500">Executed Trades</span>
                <div className="font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                  {pathOutcome.steps}
                </div>
              </div>
              <div>
                <span className="text-slate-500">Final Bankroll</span>
                <div className="font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                  ${pathOutcome.finalBankroll.toFixed(2)}
                </div>
              </div>
              <div>
                <span className="text-slate-500">Max Drawdown</span>
                <div className="font-mono tabular-nums font-semibold text-rose-700 mt-0.5">
                  -${pathOutcome.maxDrawdown.toFixed(2)}
                </div>
              </div>
              <div>
                <span className="text-slate-500">Peak Stake</span>
                <div className="font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                  ${pathOutcome.peakStake.toFixed(2)}
                </div>
              </div>
            </div>
          </>
        ) : (
          <div className="py-10 text-center text-sm text-slate-500">
            Run a Walk-Forward evaluation to inspect out-of-sample staking trajectories.
          </div>
        )}
      </div>
    </div>
  );
};
