import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Download, Play, RefreshCw, RotateCcw, ShieldAlert, Square, Wifi, WifiOff } from 'lucide-react';
import {
  ContractFamily,
  ContractSide,
  ContractSpec,
  DEFAULT_PIP_SIZES,
  HoldReason,
  LiveSizingMode,
  ProposalQuote,
  RolloutStage,
  SYMBOL_OPTIONS,
  TickRecord,
  VALID_SIDES_BY_FAMILY,
  breakEvenProb,
  computePositionStake,
  decideSignal,
  resolveContractOutcome,
} from './quant/contracts';
import {
  DerivWebSocketClient,
  SimulatedTickGenerator,
  getSimulatedPayout,
} from './quant/dataFeed';
import { buildDataset, buildFeatureVectorAt } from './quant/features';
import {
  EmpiricalBaseRateBaseline,
  Lag1MarkovBaseline,
  ManualMLP,
  binaryLogLoss,
} from './quant/model';
import {
  BaselineGateResult,
  WalkForwardSummary,
  chronologicalSplit,
  runWalkForward,
} from './quant/backtestAndWalkforward';
import {
  CalibrationChart,
  LivePriceSparkline,
  WalkForwardChart,
} from './components/QuantCharts';
import { StakingDPView } from './components/StakingDPView';
import { PythonPackageView } from './components/PythonPackageView';

type ActiveTab = 'live' | 'walkforward' | 'calibration' | 'staking' | 'python';
type FeedMode = 'live' | 'simulate';
type SimRegime = 'iid_null' | 'weak_markov';

interface LiveAuditRow {
  id: number;
  epochT: number;
  quoteT: number;
  digitT: number;
  epochT1: number;
  quoteT1: number;
  digitT1: number;
  rolloutStage: RolloutStage;
  sessionStatus: string;
  action: 'TRADE' | 'HOLD';
  holdReason: HoldReason;
  stake: number;
  pMlp: number;
  pMarkov: number;
  pBase: number;
  payout: number;
  breakEvenP: number;
  edge: number;
  ev: number;
  outcome: 0 | 1;
  tradePnl: number;
  cumPnl: number;
  isSimulated: boolean;
}

interface PendingScore {
  tick: TickRecord;
  action: 'TRADE' | 'HOLD';
  holdReason: HoldReason;
  stake: number;
  pMlp: number;
  pMarkov: number;
  pBase: number;
  payout: number;
  breakEvenP: number;
  edge: number;
  ev: number;
}

const SIDE_LABELS: Record<ContractSide, string> = {
  [ContractSide.OVER]: 'Over (DIGITOVER)',
  [ContractSide.UNDER]: 'Under (DIGITUNDER)',
  [ContractSide.EVEN]: 'Even (DIGITEVEN)',
  [ContractSide.ODD]: 'Odd (DIGITODD)',
  [ContractSide.MATCH]: 'Matches (DIGITMATCH)',
  [ContractSide.DIFF]: 'Differs (DIGITDIFF)',
  [ContractSide.RISE]: 'Rise (CALL)',
  [ContractSide.FALL]: 'Fall (PUT)',
};

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('live');

  // Contract & Research Spec
  const [feedMode, setFeedMode] = useState<FeedMode>('simulate');
  const [simRegime, setSimRegime] = useState<SimRegime>('iid_null');
  const [symbol, setSymbol] = useState<string>('R_100');
  const [family, setFamily] = useState<ContractFamily>(ContractFamily.OVER_UNDER);
  const [side, setSide] = useState<ContractSide>(ContractSide.OVER);
  const [barrier, setBarrier] = useState<number>(4);
  const [targetDigit, setTargetDigit] = useState<number>(5);
  const [lookback, setLookback] = useState<number>(12);
  const [minEdge, setMinEdge] = useState<number>(0.01);
  const [minEv, setMinEv] = useState<number>(0.0);
  const [maxQuoteAgeSec, setMaxQuoteAgeSec] = useState<number>(5.0);
  const [retrainEvery, setRetrainEvery] = useState<number>(200);
  const [appId, setAppId] = useState<string>('1089');

  // Conservative Sizing, Rollout Stage & Kill-Switch Controls
  const [rolloutStage, setRolloutStage] = useState<RolloutStage>('STAGE_2_LIVE_OBSERVE');
  const [sizingMode, setSizingMode] = useState<LiveSizingMode>('flat_unit');
  const [baseStake, setBaseStake] = useState<number>(1.0);
  const [kellyFraction, setKellyFraction] = useState<number>(0.25);
  const [maxStakeFraction, setMaxStakeFraction] = useState<number>(0.02);
  const [maxDailyLoss, setMaxDailyLoss] = useState<number>(5.0);
  const [maxConsecLosses, setMaxConsecLosses] = useState<number>(4);
  const [maxLogLossDeg, setMaxLogLossDeg] = useState<number>(0.03);

  const pipSize = DEFAULT_PIP_SIZES[symbol] ?? 2;

  const spec: ContractSpec = useMemo(
    () => ({
      family,
      side,
      symbol,
      barrier,
      targetDigit,
      lookback,
      pipSize,
    }),
    [family, side, symbol, barrier, targetDigit, lookback, pipSize]
  );

  // Tick buffer, Proposal, Model & Walk-Forward state
  const [ticks, setTicks] = useState<TickRecord[]>([]);
  const [proposal, setProposal] = useState<ProposalQuote | null>(null);
  const [wfSummary, setWfSummary] = useState<WalkForwardSummary | null>(null);
  const [wfRunning, setWfRunning] = useState(false);
  const [wfError, setWfError] = useState<string | null>(null);

  // Live streaming & Kill-switch state
  const [streamStatus, setStreamStatus] = useState<'idle' | 'connecting' | 'streaming' | 'error'>('idle');
  const [streamError, setStreamError] = useState<string | null>(null);
  const [auditRows, setAuditRows] = useState<LiveAuditRow[]>([]);
  const [pendingScore, setPendingScore] = useState<PendingScore | null>(null);
  const [killed, setKilled] = useState<boolean>(false);
  const [killReason, setKillReason] = useState<string>('');

  // Refs for closed-loop live scoring
  const ticksRef = useRef<TickRecord[]>([]);
  const mlpRef = useRef<ManualMLP | null>(null);
  const markovRef = useRef<Lag1MarkovBaseline | null>(null);
  const baseRef = useRef<EmpiricalBaseRateBaseline | null>(null);
  const gateRef = useRef<BaselineGateResult | null>(null);
  const pendingRef = useRef<PendingScore | null>(null);
  const proposalRef = useRef<ProposalQuote | null>(null);
  const cumPnlRef = useRef<number>(0);
  const bankrollRef = useRef<number>(100.0);
  const consecLossesRef = useRef<number>(0);
  const killedRef = useRef<boolean>(false);
  const resolvedYRef = useRef<number[]>([]);
  const resolvedMlpPRef = useRef<number[]>([]);
  const resolvedBasePRef = useRef<number[]>([]);
  const ticksSinceRetrainRef = useRef<number>(0);
  const stopStreamRef = useRef<(() => void) | null>(null);

  const sessionStatus = useMemo(() => {
    if (killed) return 'KILLED';
    if (!wfSummary?.baselineGate.passed) return 'OBSERVE_ONLY';
    if (rolloutStage === 'STAGE_3_MICRO_PILOT') return 'MICRO_PILOT_ACTIVE';
    if (rolloutStage === 'STAGE_2_LIVE_OBSERVE') return 'LIVE_OBSERVE_ACTIVE';
    return 'RESEARCH_STAGE_1';
  }, [killed, rolloutStage, wfSummary]);

  const handleFamilyChange = (nextFam: ContractFamily) => {
    setFamily(nextFam);
    setSide(VALID_SIDES_BY_FAMILY[nextFam][0]);
  };

  const stopStream = useCallback(() => {
    if (stopStreamRef.current) {
      stopStreamRef.current();
      stopStreamRef.current = null;
    }
    setStreamStatus('idle');
  }, []);

  const resetKillSwitch = () => {
    killedRef.current = false;
    consecLossesRef.current = 0;
    cumPnlRef.current = 0;
    bankrollRef.current = 100.0;
    setKilled(false);
    setKillReason('');
  };

  const fitLiveModels = useCallback((tickBuffer: TickRecord[], currentSpec: ContractSpec) => {
    if (tickBuffer.length < currentSpec.lookback + 60) return;
    const ds = buildDataset(tickBuffer, currentSpec);
    const split = chronologicalSplit(ds.X, ds.y, ds.tickIndices, 0.7, 0.295);
    const mlp = new ManualMLP(ds.X[0].length, [24, 12], 'tanh', 2e-3, 1.5e-3, 'adam', 42);
    mlp.fit(split.train.X, split.train.y, split.val.X, split.val.y, 45, 64, 7);
    const base = new EmpiricalBaseRateBaseline().fit(split.train.y);
    const markov = new Lag1MarkovBaseline(currentSpec).fit(tickBuffer, split.train.idx, split.train.y);
    mlpRef.current = mlp;
    baseRef.current = base;
    markovRef.current = markov;
    ticksSinceRetrainRef.current = 0;
  }, []);

  const processIncomingTick = useCallback(
    (tk: TickRecord, activeProposal: ProposalQuote, currentSpec: ContractSpec) => {
      const nextBuffer = [...ticksRef.current, tk].slice(-2500);
      ticksRef.current = nextBuffer;
      setTicks(nextBuffer);

      // 1. Resolve pending score from tick t using newly arrived tick t+1
      const pend = pendingRef.current;
      if (pend) {
        const outcome = resolveContractOutcome(pend.tick, tk, currentSpec);
        let tradePnl = 0.0;
        if (pend.action === 'TRADE') {
          tradePnl = outcome === 1 ? pend.stake * (pend.payout - 1.0) : -pend.stake;
          cumPnlRef.current += tradePnl;
          bankrollRef.current = Math.max(0, bankrollRef.current + tradePnl);
          consecLossesRef.current = outcome === 1 ? 0 : consecLossesRef.current + 1;
        }

        resolvedYRef.current.push(outcome);
        resolvedMlpPRef.current.push(pend.pMlp);
        resolvedBasePRef.current.push(pend.pBase);

        // Evaluate automatic Kill-Switch guardrails
        if (!killedRef.current) {
          if (cumPnlRef.current <= -Math.abs(maxDailyLoss)) {
            killedRef.current = true;
            const r = `Daily loss limit breached (${cumPnlRef.current.toFixed(2)} <= -${Math.abs(maxDailyLoss).toFixed(2)})`;
            setKilled(true);
            setKillReason(r);
          } else if (consecLossesRef.current >= maxConsecLosses) {
            killedRef.current = true;
            const r = `Consecutive losses breached (${consecLossesRef.current} >= ${maxConsecLosses})`;
            setKilled(true);
            setKillReason(r);
          } else if (resolvedYRef.current.length >= 20) {
            const ys = resolvedYRef.current.slice(-20);
            const pm = resolvedMlpPRef.current.slice(-20);
            const pb = resolvedBasePRef.current.slice(-20);
            const llM = binaryLogLoss(ys, pm);
            const llB = binaryLogLoss(ys, pb);
            if (llM - llB > maxLogLossDeg) {
              killedRef.current = true;
              const r = `Rolling log-loss degraded (+${(llM - llB).toFixed(4)} > ${maxLogLossDeg.toFixed(4)})`;
              setKilled(true);
              setKillReason(r);
            }
          }
        }

        const currStatus = killedRef.current
          ? 'KILLED'
          : !gateRef.current?.passed
            ? 'OBSERVE_ONLY'
            : rolloutStage === 'STAGE_3_MICRO_PILOT'
              ? 'MICRO_PILOT_ACTIVE'
              : 'LIVE_OBSERVE_ACTIVE';

        const row: LiveAuditRow = {
          id: Date.now() + Math.floor(Math.random() * 10000),
          epochT: pend.tick.epoch,
          quoteT: pend.tick.quote,
          digitT: pend.tick.lastDigit,
          epochT1: tk.epoch,
          quoteT1: tk.quote,
          digitT1: tk.lastDigit,
          rolloutStage,
          sessionStatus: currStatus,
          action: pend.action,
          holdReason: pend.holdReason,
          stake: pend.stake,
          pMlp: pend.pMlp,
          pMarkov: pend.pMarkov,
          pBase: pend.pBase,
          payout: pend.payout,
          breakEvenP: pend.breakEvenP,
          edge: pend.edge,
          ev: pend.ev,
          outcome,
          tradePnl,
          cumPnl: cumPnlRef.current,
          isSimulated: activeProposal.isSimulated,
        };
        setAuditRows((prev) => [row, ...prev].slice(0, 200));
      }

      // 2. Retrain chronologically if needed
      ticksSinceRetrainRef.current += 1;
      if (!mlpRef.current || ticksSinceRetrainRef.current >= retrainEvery) {
        fitLiveModels(nextBuffer, currentSpec);
      }

      // 3. Score current tick t for tick t+1
      if (mlpRef.current && markovRef.current && baseRef.current && nextBuffer.length > currentSpec.lookback) {
        const tIdx = nextBuffer.length - 1;
        const { features } = buildFeatureVectorAt(nextBuffer, tIdx, currentSpec);
        const pMlp = mlpRef.current.predictProba([features])[0];
        const pMarkov = markovRef.current.predictProba(nextBuffer, [tIdx])[0];
        const pBase = baseRef.current.predictProba(1)[0];

        const gatePassed = Boolean(gateRef.current?.passed);
        const quoteAgeSec = activeProposal.isSimulated
          ? 0
          : Math.max(0, Math.floor(Date.now() / 1000) - activeProposal.timestamp);

        const recStake = computePositionStake(
          pMlp,
          activeProposal.payout,
          bankrollRef.current,
          baseStake,
          sizingMode,
          kellyFraction,
          maxStakeFraction
        );

        const sig = decideSignal({
          prob: pMlp,
          payout: activeProposal.payout,
          minEdge,
          minEv,
          gatePassed,
          quoteAgeSec,
          maxQuoteAgeSec,
          safetyBuffer: 0.0,
          killed: killedRef.current,
          recommendedStake: recStake,
        });

        const nextPend: PendingScore = {
          tick: tk,
          action: sig.action,
          holdReason: sig.holdReason,
          stake: sig.action === 'TRADE' ? sig.recommendedStake : 0,
          pMlp,
          pMarkov,
          pBase,
          payout: activeProposal.payout,
          breakEvenP: sig.breakEvenP,
          edge: sig.edge,
          ev: sig.expectedValue,
        };
        pendingRef.current = nextPend;
        setPendingScore(nextPend);
      }
    },
    [
      baseStake,
      fitLiveModels,
      kellyFraction,
      maxConsecLosses,
      maxDailyLoss,
      maxLogLossDeg,
      maxQuoteAgeSec,
      maxStakeFraction,
      minEdge,
      minEv,
      retrainEvery,
      rolloutStage,
      sizingMode,
    ]
  );

  // Execute Walk-Forward Validation & Baseline Gatekeeper
  const handleRunWalkForward = useCallback(async () => {
    stopStream();
    setWfRunning(true);
    setWfError(null);
    resetKillSwitch();
    resolvedYRef.current = [];
    resolvedMlpPRef.current = [];
    resolvedBasePRef.current = [];

    try {
      let histTicks: TickRecord[];
      let activeProp: ProposalQuote;

      if (feedMode === 'live') {
        const client = new DerivWebSocketClient(appId);
        const { ticks: fetched, pipSize: resolvedPip } = await client.fetchTicksHistory(symbol, 1200);
        const liveSpec = { ...spec, pipSize: resolvedPip };
        activeProp = await client.fetchProposal(liveSpec, 1.0);
        histTicks = fetched;
      } else {
        const autocorr = simRegime === 'weak_markov' ? 0.18 : 0.0;
        const gen = new SimulatedTickGenerator(pipSize, 42, 1000.0, autocorr);
        histTicks = gen.generateHistory(1200);
        activeProp = gen.getSimulatedProposal(spec, 1.0);
      }

      ticksRef.current = histTicks;
      setTicks(histTicks);
      proposalRef.current = activeProp;
      setProposal(activeProp);
      setAuditRows([]);
      pendingRef.current = null;
      setPendingScore(null);

      const resolvedSpec = { ...spec, pipSize: histTicks[0]?.pipSize ?? pipSize };
      fitLiveModels(histTicks, resolvedSpec);

      const summary = runWalkForward(histTicks, resolvedSpec, activeProp.payout, {
        trainWindow: 500,
        valWindow: 150,
        testWindow: 150,
        expanding: false,
        activeMinEdge: minEdge,
        safetyBuffer: 0.0,
        minEv,
        hiddenDims: [24, 12],
        seed: 42,
      });
      gateRef.current = summary.baselineGate;
      setWfSummary(summary);
    } catch (err) {
      setWfError(err instanceof Error ? err.message : String(err));
    } finally {
      setWfRunning(false);
    }
  }, [appId, feedMode, fitLiveModels, minEdge, minEv, pipSize, simRegime, spec, stopStream, symbol]);

  useEffect(() => {
    handleRunWalkForward();
    return () => {
      if (stopStreamRef.current) stopStreamRef.current();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleStartStream = async () => {
    stopStream();
    setStreamError(null);
    setStreamStatus('connecting');
    setAuditRows([]);
    pendingRef.current = null;
    setPendingScore(null);
    resolvedYRef.current = [];
    resolvedMlpPRef.current = [];
    resolvedBasePRef.current = [];
    resetKillSwitch();

    if (feedMode === 'simulate') {
      const autocorr = simRegime === 'weak_markov' ? 0.18 : 0.0;
      const gen = new SimulatedTickGenerator(pipSize, 101, 1000.0, autocorr);
      const hist = ticksRef.current.length >= 400 ? ticksRef.current : gen.generateHistory(1000);
      ticksRef.current = hist;
      setTicks(hist);
      const simProp = gen.getSimulatedProposal(spec, 1.0);
      proposalRef.current = simProp;
      setProposal(simProp);
      fitLiveModels(hist, spec);
      setStreamStatus('streaming');

      const timer = window.setInterval(() => {
        const last = ticksRef.current[ticksRef.current.length - 1];
        const nextTk = gen.nextTick(last);
        if (proposalRef.current) {
          processIncomingTick(nextTk, proposalRef.current, spec);
        }
      }, 900);

      stopStreamRef.current = () => window.clearInterval(timer);
      return;
    }

    try {
      const client = new DerivWebSocketClient(appId);
      const { ticks: hist, pipSize: resolvedPip } = await client.fetchTicksHistory(symbol, 900);
      const liveSpec = { ...spec, pipSize: resolvedPip };
      const liveProp = await client.fetchProposal(liveSpec, 1.0);
      ticksRef.current = hist;
      setTicks(hist);
      proposalRef.current = liveProp;
      setProposal(liveProp);
      fitLiveModels(hist, liveSpec);

      let tickCount = 0;
      const unsub = client.subscribeTicks(
        symbol,
        resolvedPip,
        (tk) => {
          tickCount += 1;
          if (tickCount % 15 === 0) {
            client
              .fetchProposal(liveSpec, 1.0)
              .then((p) => {
                proposalRef.current = p;
                setProposal(p);
              })
              .catch(() => {});
          }
          if (proposalRef.current) {
            processIncomingTick(tk, proposalRef.current, liveSpec);
          }
        },
        (err) => {
          setStreamError(err.message);
          setStreamStatus('error');
        },
        () => {
          setStreamStatus('streaming');
        }
      );
      stopStreamRef.current = unsub;
    } catch (err) {
      setStreamError(err instanceof Error ? err.message : String(err));
      setStreamStatus('error');
    }
  };

  const liveCalibration = useMemo(() => {
    if (auditRows.length === 0) return null;
    const ys = auditRows.map((r) => r.outcome);
    const pMlp = auditRows.map((r) => r.pMlp);
    const pMk = auditRows.map((r) => r.pMarkov);
    const pBs = auditRows.map((r) => r.pBase);
    const trades = auditRows.filter((r) => r.action === 'TRADE');
    const wins = trades.filter((r) => r.outcome === 1).length;
    return {
      n: auditRows.length,
      llMlp: binaryLogLoss(ys, pMlp),
      llMarkov: binaryLogLoss(ys, pMk),
      llBase: binaryLogLoss(ys, pBs),
      nTrades: trades.length,
      hitRate: trades.length > 0 ? wins / trades.length : 0,
      cumPnl: auditRows[0].cumPnl,
    };
  }, [auditRows]);

  const digitHistogram = useMemo(() => {
    const counts = new Array(10).fill(0);
    for (const tk of ticks) counts[tk.lastDigit] += 1;
    const total = Math.max(1, ticks.length);
    return counts.map((c, d) => ({ digit: d, count: c, pct: c / total }));
  }, [ticks]);

  const handleExportAudit = (format: 'csv' | 'jsonl') => {
    if (auditRows.length === 0) return;
    const ordered = [...auditRows].reverse();
    let content = '';
    if (format === 'jsonl') {
      content = ordered.map((r) => JSON.stringify(r)).join('\n');
    } else {
      const headers = Object.keys(ordered[0]).join(',');
      const lines = ordered.map((r) => Object.values(r).join(','));
      content = [headers, ...lines].join('\n');
    }
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${symbol}_${side}_audit.${format}`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const activePayout = proposal?.payout ?? getSimulatedPayout(spec);
  const activeBE = breakEvenProb(activePayout);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      {/* Top Bar Contract: 3 zones separated by gap-8 */}
      <header className="bg-white border-b border-slate-200 px-6 py-3.5 flex items-center justify-between gap-8 sticky top-0 z-20">
        <a
          href="#top"
          onClick={(e) => {
            e.preventDefault();
            setActiveTab('live');
          }}
          className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
        >
          Deriv Quant Lab
        </a>

        <nav className="hidden md:flex items-center gap-6 text-sm font-medium">
          {(
            [
              { id: 'live', label: 'Live Engine' },
              { id: 'walkforward', label: 'Walk-Forward' },
              { id: 'calibration', label: 'Calibration' },
              { id: 'staking', label: 'Staking & DP' },
              { id: 'python', label: 'Python Package' },
            ] as const
          ).map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setActiveTab(item.id)}
              className={`py-1 border-b-2 transition-colors whitespace-nowrap shrink-0 ${
                activeTab === item.id
                  ? 'border-slate-900 text-slate-900'
                  : 'border-transparent text-slate-500 hover:text-slate-900'
              }`}
            >
              {item.label}
            </button>
          ))}
        </nav>

        <div className="shrink-0">
          <button
            type="button"
            onClick={handleRunWalkForward}
            disabled={wfRunning}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-slate-900 rounded-md hover:bg-slate-800 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${wfRunning ? 'animate-spin' : ''}`} />
            {wfRunning ? 'Evaluating...' : 'Run Walk-Forward'}
          </button>
        </div>
      </header>

      {/* Mobile Nav Row */}
      <div className="md:hidden bg-white border-b border-slate-200 px-4 py-2 flex items-center gap-3 overflow-x-auto">
        {(
          [
            { id: 'live', label: 'Live Engine' },
            { id: 'walkforward', label: 'Walk-Forward' },
            { id: 'calibration', label: 'Calibration' },
            { id: 'staking', label: 'Staking & DP' },
            { id: 'python', label: 'Python Package' },
          ] as const
        ).map((item) => (
          <button
            key={item.id}
            type="button"
            onClick={() => setActiveTab(item.id)}
            className={`px-2.5 py-1 text-xs font-medium rounded whitespace-nowrap shrink-0 ${
              activeTab === item.id ? 'bg-slate-900 text-white' : 'text-slate-600'
            }`}
          >
            {item.label}
          </button>
        ))}
      </div>

      {/* Main Workspace */}
      <div className="flex-1 max-w-[1440px] w-full mx-auto px-6 py-6 flex flex-col lg:flex-row gap-6 items-start">
        {/* Left Control Rail */}
        <aside className="w-full lg:w-72 shrink-0 bg-white border border-slate-200 rounded-lg p-5 space-y-5">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Feed, Contract & Guardrails</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Live WebSocket uses real Deriv quotes; simulation mode is always explicitly labeled.
            </p>
          </div>

          <div className="space-y-3">
            <div>
              <span className="block text-xs font-medium text-slate-600 mb-1.5">Data Source</span>
              <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-md">
                <button
                  type="button"
                  onClick={() => {
                    stopStream();
                    setFeedMode('live');
                  }}
                  className={`py-1.5 px-2 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                    feedMode === 'live' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600'
                  }`}
                >
                  Live Deriv WS
                </button>
                <button
                  type="button"
                  onClick={() => {
                    stopStream();
                    setFeedMode('simulate');
                  }}
                  className={`py-1.5 px-2 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                    feedMode === 'simulate' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600'
                  }`}
                >
                  --simulate
                </button>
              </div>
            </div>

            {feedMode === 'live' ? (
              <label className="block">
                <span className="text-xs font-medium text-slate-600">Deriv App ID</span>
                <input
                  type="text"
                  value={appId}
                  onChange={(e) => setAppId(e.target.value)}
                  className="mt-1 w-full px-3 py-1.5 text-sm font-mono bg-white border border-slate-200 rounded-md"
                />
              </label>
            ) : (
              <label className="block">
                <span className="text-xs font-medium text-slate-600">Synthetic Regime</span>
                <select
                  value={simRegime}
                  onChange={(e) => setSimRegime(e.target.value as SimRegime)}
                  className="mt-1 w-full px-3 py-1.5 text-xs bg-white border border-slate-200 rounded-md"
                >
                  <option value="iid_null">Fair i.i.d. Null (0% true edge)</option>
                  <option value="weak_markov">Injected Autocorrelation (+0.18)</option>
                </select>
              </label>
            )}

            <label className="block">
              <span className="text-xs font-medium text-slate-600">Instrument Symbol</span>
              <select
                value={symbol}
                onChange={(e) => setSymbol(e.target.value)}
                className="mt-1 w-full px-3 py-1.5 text-xs font-mono bg-white border border-slate-200 rounded-md"
              >
                {SYMBOL_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </label>

            <label className="block">
              <span className="text-xs font-medium text-slate-600">Contract Family</span>
              <select
                value={family}
                onChange={(e) => handleFamilyChange(e.target.value as ContractFamily)}
                className="mt-1 w-full px-3 py-1.5 text-xs bg-white border border-slate-200 rounded-md"
              >
                <option value={ContractFamily.OVER_UNDER}>Over / Under</option>
                <option value={ContractFamily.EVEN_ODD}>Even / Odd</option>
                <option value={ContractFamily.MATCHES_DIFFERS}>Matches / Differs</option>
                <option value={ContractFamily.RISE_FALL}>Rise / Fall (1-Tick)</option>
              </select>
            </label>

            <label className="block">
              <span className="text-xs font-medium text-slate-600">Contract Side</span>
              <select
                value={side}
                onChange={(e) => setSide(e.target.value as ContractSide)}
                className="mt-1 w-full px-3 py-1.5 text-xs font-mono bg-white border border-slate-200 rounded-md"
              >
                {VALID_SIDES_BY_FAMILY[family].map((s) => (
                  <option key={s} value={s}>
                    {SIDE_LABELS[s]}
                  </option>
                ))}
              </select>
            </label>

            {family === ContractFamily.OVER_UNDER && (
              <label className="block">
                <span className="text-xs font-medium text-slate-600">Digit Barrier (0–9)</span>
                <input
                  type="number"
                  min={0}
                  max={9}
                  value={barrier}
                  onChange={(e) => setBarrier(Math.max(0, Math.min(9, Number(e.target.value) || 0)))}
                  className="mt-1 w-full px-3 py-1.5 text-sm font-mono tabular-nums bg-white border border-slate-200 rounded-md"
                />
              </label>
            )}

            {family === ContractFamily.MATCHES_DIFFERS && (
              <label className="block">
                <span className="text-xs font-medium text-slate-600">Target Digit (0–9)</span>
                <input
                  type="number"
                  min={0}
                  max={9}
                  value={targetDigit}
                  onChange={(e) => setTargetDigit(Math.max(0, Math.min(9, Number(e.target.value) || 0)))}
                  className="mt-1 w-full px-3 py-1.5 text-sm font-mono tabular-nums bg-white border border-slate-200 rounded-md"
                />
              </label>
            )}

            <div className="grid grid-cols-2 gap-3 pt-2 border-t border-slate-200">
              <label className="block">
                <span className="text-xs font-medium text-slate-600">Lookback</span>
                <input
                  type="number"
                  min={5}
                  max={30}
                  value={lookback}
                  onChange={(e) => setLookback(Math.max(5, Math.min(30, Number(e.target.value) || 12)))}
                  className="mt-1 w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-200 rounded-md"
                />
              </label>
              <label className="block">
                <span className="text-xs font-medium text-slate-600">Min Edge</span>
                <input
                  type="number"
                  step="0.005"
                  min={0}
                  max={0.2}
                  value={minEdge}
                  onChange={(e) => setMinEdge(Math.max(0, Number(e.target.value) || 0))}
                  className="mt-1 w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-200 rounded-md"
                />
              </label>
              <label className="block">
                <span className="text-xs font-medium text-slate-600">Min EV ($1)</span>
                <input
                  type="number"
                  step="0.005"
                  min={0}
                  max={0.5}
                  value={minEv}
                  onChange={(e) => setMinEv(Math.max(0, Number(e.target.value) || 0))}
                  className="mt-1 w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-200 rounded-md"
                />
              </label>
              <label className="block">
                <span className="text-xs font-medium text-slate-600">Max Quote Age (s)</span>
                <input
                  type="number"
                  step="1"
                  min={1}
                  max={30}
                  value={maxQuoteAgeSec}
                  onChange={(e) => setMaxQuoteAgeSec(Math.max(1, Number(e.target.value) || 5))}
                  className="mt-1 w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-200 rounded-md"
                />
              </label>
            </div>

            {/* Rollout Stage & Conservative Sizing */}
            <div className="pt-3 border-t border-slate-200 space-y-3">
              <label className="block">
                <span className="text-xs font-medium text-slate-600">Rollout Stage</span>
                <select
                  value={rolloutStage}
                  onChange={(e) => setRolloutStage(e.target.value as RolloutStage)}
                  className="mt-1 w-full px-2.5 py-1.5 text-xs font-mono bg-white border border-slate-200 rounded-md"
                >
                  <option value="STAGE_1_WALKFORWARD">Stage 1 · Walk-Forward</option>
                  <option value="STAGE_2_LIVE_OBSERVE">Stage 2 · Live Observe</option>
                  <option value="STAGE_3_MICRO_PILOT">Stage 3 · Micro Pilot</option>
                </select>
              </label>

              <div>
                <span className="block text-xs font-medium text-slate-600 mb-1">Live/Paper Sizing</span>
                <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-md">
                  <button
                    type="button"
                    onClick={() => setSizingMode('flat_unit')}
                    className={`py-1 px-2 text-xs font-medium rounded transition-colors ${
                      sizingMode === 'flat_unit' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600'
                    }`}
                  >
                    flat_unit
                  </button>
                  <button
                    type="button"
                    onClick={() => setSizingMode('fractional_kelly')}
                    className={`py-1 px-2 text-xs font-medium rounded transition-colors ${
                      sizingMode === 'fractional_kelly' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600'
                    }`}
                  >
                    frac_kelly
                  </button>
                </div>
              </div>

              {sizingMode === 'flat_unit' ? (
                <label className="block">
                  <span className="text-xs font-medium text-slate-600">Fixed Unit Stake ($)</span>
                  <input
                    type="number"
                    step="0.5"
                    min={0.35}
                    max={25}
                    value={baseStake}
                    onChange={(e) => setBaseStake(Math.max(0.35, Number(e.target.value) || 1))}
                    className="mt-1 w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-200 rounded-md"
                  />
                </label>
              ) : (
                <div className="grid grid-cols-2 gap-2">
                  <label className="block">
                    <span className="text-xs font-medium text-slate-600">Kelly Mult</span>
                    <input
                      type="number"
                      step="0.05"
                      min={0.05}
                      max={0.5}
                      value={kellyFraction}
                      onChange={(e) => setKellyFraction(Math.max(0.05, Math.min(0.5, Number(e.target.value) || 0.25)))}
                      className="mt-1 w-full px-2 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-200 rounded-md"
                    />
                  </label>
                  <label className="block">
                    <span className="text-xs font-medium text-slate-600">Max Cap %</span>
                    <input
                      type="number"
                      step="0.005"
                      min={0.005}
                      max={0.1}
                      value={maxStakeFraction}
                      onChange={(e) =>
                        setMaxStakeFraction(Math.max(0.005, Math.min(0.1, Number(e.target.value) || 0.02)))
                      }
                      className="mt-1 w-full px-2 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-200 rounded-md"
                    />
                  </label>
                </div>
              )}

              {/* Kill-Switch Limits */}
              <div className="grid grid-cols-3 gap-2 pt-2 border-t border-slate-200">
                <label className="block">
                  <span className="text-[11px] font-medium text-slate-600">Max Loss $</span>
                  <input
                    type="number"
                    min={1}
                    max={100}
                    value={maxDailyLoss}
                    onChange={(e) => setMaxDailyLoss(Math.max(1, Number(e.target.value) || 5))}
                    className="mt-1 w-full px-2 py-1 text-xs font-mono tabular-nums bg-white border border-slate-200 rounded"
                  />
                </label>
                <label className="block">
                  <span className="text-[11px] font-medium text-slate-600">Max Streak</span>
                  <input
                    type="number"
                    min={1}
                    max={20}
                    value={maxConsecLosses}
                    onChange={(e) => setMaxConsecLosses(Math.max(1, Number(e.target.value) || 4))}
                    className="mt-1 w-full px-2 py-1 text-xs font-mono tabular-nums bg-white border border-slate-200 rounded"
                  />
                </label>
                <label className="block">
                  <span className="text-[11px] font-medium text-slate-600">LL Deg</span>
                  <input
                    type="number"
                    step="0.01"
                    min={0.01}
                    max={0.2}
                    value={maxLogLossDeg}
                    onChange={(e) => setMaxLogLossDeg(Math.max(0.01, Number(e.target.value) || 0.03))}
                    className="mt-1 w-full px-2 py-1 text-xs font-mono tabular-nums bg-white border border-slate-200 rounded"
                  />
                </label>
              </div>
            </div>
          </div>

          <div className="pt-3 border-t border-slate-200 space-y-2 text-xs">
            <div className="flex justify-between">
              <span className="text-slate-500">Proposal Payout</span>
              <span className="font-mono tabular-nums font-semibold text-slate-900">
                {activePayout.toFixed(4)}x
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">Break-Even (1/payout)</span>
              <span className="font-mono tabular-nums font-semibold text-slate-900">
                {(activeBE * 100).toFixed(2)}%
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">Required Prob (be+edge)</span>
              <span className="font-mono tabular-nums font-semibold text-teal-800">
                {((activeBE + minEdge) * 100).toFixed(2)}%
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">Retrain Cadence</span>
              <input
                type="number"
                min={50}
                max={1000}
                step={50}
                value={retrainEvery}
                onChange={(e) => setRetrainEvery(Math.max(50, Number(e.target.value) || 200))}
                className="w-20 px-1.5 py-0.5 text-right text-xs font-mono tabular-nums border border-slate-200 rounded"
              />
            </div>
          </div>
        </aside>

        {/* Main Viewport */}
        <main className="flex-1 min-w-0 space-y-6">
          {/* Context Metadata Strip (Unboxed typography with · separators, zero pills) */}
          <div className="flex flex-wrap items-center justify-between gap-4 pb-3 border-b border-slate-200">
            <div className="flex flex-wrap items-center gap-2 text-xs text-slate-600 font-mono tabular-nums">
              <span className={`font-semibold ${feedMode === 'simulate' ? 'text-amber-700' : 'text-emerald-700'}`}>
                {feedMode === 'simulate' ? 'SIMULATION MODE (--simulate)' : 'LIVE DERIV WEBSOCKET'}
              </span>
              <span aria-hidden="true">·</span>
              <span>{symbol}</span>
              <span aria-hidden="true">·</span>
              <span>
                {side}
                {family === ContractFamily.OVER_UNDER ? ` ${barrier}` : ''}
                {family === ContractFamily.MATCHES_DIFFERS ? ` ${targetDigit}` : ''}
              </span>
              <span aria-hidden="true">·</span>
              <span>{rolloutStage}</span>
              <span aria-hidden="true">·</span>
              <span
                className={`font-semibold ${
                  sessionStatus === 'KILLED'
                    ? 'text-rose-700'
                    : sessionStatus === 'OBSERVE_ONLY'
                      ? 'text-amber-700'
                      : 'text-emerald-700'
                }`}
              >
                STATUS: {sessionStatus}
              </span>
            </div>

            {wfSummary && (
              <div className="text-xs font-mono tabular-nums">
                <span className="text-slate-500 mr-1.5">Baseline Gate:</span>
                <span
                  className={
                    wfSummary.baselineGate.passed ? 'text-emerald-700 font-semibold' : 'text-amber-700 font-semibold'
                  }
                >
                  {wfSummary.baselineGate.passed
                    ? `PASSED (${wfSummary.baselineGate.foldsBeatingBothLogLoss}/${wfSummary.baselineGate.totalFolds} LL folds)`
                    : `FAILED · LOCKED TO OBSERVE_ONLY`}
                </span>
              </div>
            )}
          </div>

          {killed && (
            <div className="bg-rose-50 border border-rose-200 rounded-lg p-4 flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-center gap-2.5 text-sm text-rose-900">
                <ShieldAlert className="w-4 h-4 text-rose-700 shrink-0" />
                <span>
                  <strong>Kill-Switch Triggered (KILLED):</strong> {killReason}. All signals forced to HOLD.
                </span>
              </div>
              <button
                type="button"
                onClick={resetKillSwitch}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-900 bg-white border border-rose-300 rounded-md hover:bg-rose-100 whitespace-nowrap"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Reset Kill-Switch
              </button>
            </div>
          )}

          {wfError && (
            <div className="bg-rose-50 border border-rose-200 rounded-lg p-4 flex flex-wrap items-center justify-between gap-4">
              <div className="text-sm text-rose-800">
                <strong>Feed / Evaluation Error:</strong> {wfError}
              </div>
              {feedMode === 'live' && (
                <button
                  type="button"
                  onClick={() => {
                    setFeedMode('simulate');
                    setWfError(null);
                  }}
                  className="px-3 py-1.5 text-xs font-medium text-slate-900 bg-white border border-slate-300 rounded-md hover:bg-slate-50 whitespace-nowrap"
                >
                  Switch Explicitly to --simulate
                </button>
              )}
            </div>
          )}

          {/* TAB 1: LIVE ENGINE */}
          {activeTab === 'live' && (
            <div className="space-y-6">
              <div className="bg-white border border-slate-200 rounded-lg p-5">
                <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
                  <div>
                    <h1 className="text-base font-semibold text-slate-900">
                      Closed-Loop Tick Scoring, EV Gate & Audit Engine
                    </h1>
                    <p className="text-sm text-slate-600 mt-0.5">
                      {wfSummary
                        ? `${wfSummary.featureProfile.featureCount} causal features · ${wfSummary.featureProfile.payoffSymmetry}`
                        : 'Scores tick t strictly from causal history <= t, enforces walk-forward baseline gate, and resolves on tick t+1.'}
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    {streamStatus === 'streaming' || streamStatus === 'connecting' ? (
                      <button
                        type="button"
                        onClick={stopStream}
                        className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-rose-700 rounded-md hover:bg-rose-800 whitespace-nowrap shrink-0"
                      >
                        <Square className="w-3.5 h-3.5" />
                        Stop Stream
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={handleStartStream}
                        className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-teal-700 rounded-md hover:bg-teal-800 whitespace-nowrap shrink-0"
                      >
                        {feedMode === 'live' ? <Wifi className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                        {feedMode === 'live' ? 'Connect Live Stream' : 'Start Simulated Stream'}
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => handleExportAudit('csv')}
                      disabled={auditRows.length === 0}
                      className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50 disabled:opacity-40 whitespace-nowrap shrink-0"
                    >
                      <Download className="w-3.5 h-3.5" />
                      CSV
                    </button>
                    <button
                      type="button"
                      onClick={() => handleExportAudit('jsonl')}
                      disabled={auditRows.length === 0}
                      className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50 disabled:opacity-40 whitespace-nowrap shrink-0"
                    >
                      <Download className="w-3.5 h-3.5" />
                      JSONL
                    </button>
                  </div>
                </div>

                {wfSummary && !wfSummary.baselineGate.passed && (
                  <div className="mb-4 px-4 py-2.5 bg-amber-50 border border-amber-200 rounded-md text-xs text-amber-900">
                    <strong>OBSERVE_ONLY Lock Active:</strong> {wfSummary.baselineGate.reason}
                  </div>
                )}

                {streamError && (
                  <div className="mb-4 p-3 bg-rose-50 border border-rose-200 rounded-md flex items-center justify-between gap-3 text-xs text-rose-800">
                    <span className="inline-flex items-center gap-2">
                      <WifiOff className="w-4 h-4 shrink-0" />
                      {streamError}
                    </span>
                    <button
                      type="button"
                      onClick={handleStartStream}
                      className="px-2.5 py-1 bg-white border border-rose-300 rounded text-rose-900 font-medium hover:bg-rose-100 whitespace-nowrap"
                    >
                      Retry
                    </button>
                  </div>
                )}

                {/* Primary KPI Grid */}
                <div className="grid grid-cols-2 md:grid-cols-5 gap-4 py-4 border-y border-slate-200">
                  <div>
                    <div className="text-xs text-slate-500">Signal Gate &amp; Hold Reason</div>
                    <div
                      className={`text-xl font-bold font-mono mt-1 ${
                        pendingScore?.action === 'TRADE' ? 'text-emerald-700' : 'text-slate-900'
                      }`}
                    >
                      {pendingScore ? pendingScore.action : 'IDLE'}
                    </div>
                    <div className="text-[11px] font-mono tabular-nums text-slate-500 mt-0.5">
                      {pendingScore ? `reason: ${pendingScore.holdReason}` : 'Awaiting stream tick'}
                    </div>
                  </div>

                  <div>
                    <div className="text-xs text-slate-500">p(MLP) vs Break-Even</div>
                    <div className="text-xl font-semibold font-mono tabular-nums text-slate-900 mt-1">
                      {pendingScore ? `${(pendingScore.pMlp * 100).toFixed(2)}%` : '—'}
                    </div>
                    <div className="text-[11px] font-mono tabular-nums text-slate-500 mt-0.5">
                      BE {(activeBE * 100).toFixed(2)}% · Req {((activeBE + minEdge) * 100).toFixed(2)}%
                    </div>
                  </div>

                  <div>
                    <div className="text-xs text-slate-500">Unit EV &amp; Rec Stake</div>
                    <div
                      className={`text-xl font-semibold font-mono tabular-nums mt-1 ${
                        (pendingScore?.ev ?? 0) > 0 ? 'text-emerald-700' : 'text-slate-900'
                      }`}
                    >
                      {pendingScore
                        ? `${pendingScore.ev >= 0 ? '+' : ''}${pendingScore.ev.toFixed(4)}`
                        : '—'}
                    </div>
                    <div className="text-[11px] font-mono tabular-nums text-slate-500 mt-0.5">
                      {pendingScore ? `Stake $${pendingScore.stake.toFixed(2)} (${sizingMode})` : `Mode: ${sizingMode}`}
                    </div>
                  </div>

                  <div>
                    <div className="text-xs text-slate-500">Rolling Log-Loss (MLP)</div>
                    <div className="text-xl font-semibold font-mono tabular-nums text-slate-900 mt-1">
                      {liveCalibration ? liveCalibration.llMlp.toFixed(4) : '—'}
                    </div>
                    <div className="text-[11px] font-mono tabular-nums text-slate-500 mt-0.5">
                      {liveCalibration
                        ? `Mk ${liveCalibration.llMarkov.toFixed(4)} · Base ${liveCalibration.llBase.toFixed(4)}`
                        : 'Need >= 1 resolved tick'}
                    </div>
                  </div>

                  <div>
                    <div className="text-xs text-slate-500">Session P&amp;L / Trades</div>
                    <div
                      className={`text-xl font-semibold font-mono tabular-nums mt-1 ${
                        (liveCalibration?.cumPnl ?? 0) >= 0 ? 'text-emerald-700' : 'text-rose-700'
                      }`}
                    >
                      {liveCalibration
                        ? `${liveCalibration.cumPnl >= 0 ? '+' : ''}${liveCalibration.cumPnl.toFixed(2)}`
                        : '+0.00'}
                    </div>
                    <div className="text-[11px] font-mono tabular-nums text-slate-500 mt-0.5">
                      {liveCalibration
                        ? `${liveCalibration.nTrades} trades / ${liveCalibration.n} ticks`
                        : `Stream: ${streamStatus.toUpperCase()}`}
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mt-5">
                  <div>
                    <div className="text-xs font-medium text-slate-700 mb-2">
                      Recent Tick Quote Trajectory (Last 60 Ticks)
                    </div>
                    <LivePriceSparkline ticks={ticks} />
                  </div>
                  <div>
                    <div className="flex items-center justify-between text-xs mb-2">
                      <span className="font-medium text-slate-700">
                        Empirical Last-Digit Distribution ({ticks.length} ticks)
                      </span>
                      <span className="font-mono text-slate-500">Uniform ref: 10.0%</span>
                    </div>
                    <div className="grid grid-cols-10 gap-1.5 items-end h-32 pt-4">
                      {digitHistogram.map((d) => {
                        const heightPct = Math.min(100, (d.pct / 0.16) * 100);
                        return (
                          <div key={d.digit} className="flex flex-col items-center h-full justify-end">
                            <span className="text-[10px] font-mono tabular-nums text-slate-500 mb-1">
                              {(d.pct * 100).toFixed(1)}
                            </span>
                            <div
                              className="w-full bg-slate-800 rounded-t transition-all"
                              style={{ height: `${Math.max(4, heightPct)}%` }}
                            />
                            <span className="text-xs font-mono font-semibold text-slate-700 mt-1">
                              {d.digit}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </div>
              </div>

              {/* Closed-loop Audit Log Table */}
              <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
                <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
                  <h2 className="text-sm font-semibold text-slate-900">
                    Closed-Loop Prediction &amp; EV Audit Log (Tick t &rarr; Tick t+1)
                  </h2>
                  <span className="text-xs font-mono tabular-nums text-slate-500">
                    Showing latest {auditRows.length} resolved ticks
                  </span>
                </div>
                {auditRows.length === 0 ? (
                  <div className="p-8 text-center text-sm text-slate-500">
                    Start the stream above to score incoming ticks in real time and record closed-loop outcomes.
                  </div>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs">
                      <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                        <tr>
                          <th className="text-left font-medium px-4 py-2.5">Epoch (t &rarr; t+1)</th>
                          <th className="text-right font-medium px-3 py-2.5">Quote t+1</th>
                          <th className="text-right font-medium px-3 py-2.5">Digit</th>
                          <th className="text-left font-medium px-3 py-2.5">Gate</th>
                          <th className="text-left font-medium px-3 py-2.5">Hold Reason</th>
                          <th className="text-right font-medium px-3 py-2.5">Stake</th>
                          <th className="text-right font-medium px-3 py-2.5">p(MLP)</th>
                          <th className="text-right font-medium px-3 py-2.5">BE Prob</th>
                          <th className="text-right font-medium px-3 py-2.5">EV/$1</th>
                          <th className="text-right font-medium px-3 py-2.5">Outcome</th>
                          <th className="text-right font-medium px-4 py-2.5">Cum P&amp;L</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                        {auditRows.slice(0, 40).map((row) => (
                          <tr key={row.id} className="hover:bg-slate-50/70">
                            <td className="px-4 py-2 text-slate-600">
                              {row.epochT} &rarr; {row.epochT1}
                            </td>
                            <td className="px-3 py-2 text-right text-slate-900">
                              {row.quoteT1.toFixed(pipSize)}
                            </td>
                            <td className="px-3 py-2 text-right font-semibold text-slate-900">
                              {row.digitT1}
                            </td>
                            <td
                              className={`px-3 py-2 font-semibold ${
                                row.action === 'TRADE' ? 'text-emerald-700' : 'text-slate-500'
                              }`}
                            >
                              {row.action}
                            </td>
                            <td className="px-3 py-2 text-slate-600">{row.holdReason}</td>
                            <td className="px-3 py-2 text-right">${row.stake.toFixed(2)}</td>
                            <td className="px-3 py-2 text-right">{(row.pMlp * 100).toFixed(2)}%</td>
                            <td className="px-3 py-2 text-right text-slate-600">
                              {(row.breakEvenP * 100).toFixed(2)}%
                            </td>
                            <td
                              className={`px-3 py-2 text-right ${
                                row.ev > 0 ? 'text-emerald-700' : 'text-slate-500'
                              }`}
                            >
                              {row.ev >= 0 ? '+' : ''}
                              {row.ev.toFixed(4)}
                            </td>
                            <td
                              className={`px-3 py-2 text-right font-semibold ${
                                row.outcome === 1 ? 'text-emerald-700' : 'text-rose-700'
                              }`}
                            >
                              {row.outcome === 1 ? 'WIN' : 'LOSS'}
                            </td>
                            <td className="px-4 py-2 text-right text-slate-900">
                              {row.cumPnl >= 0 ? '+' : ''}
                              {row.cumPnl.toFixed(2)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* TAB 2: WALK-FORWARD EVALUATION */}
          {activeTab === 'walkforward' && (
            <div className="space-y-6">
              {wfSummary ? (
                <>
                  {/* Formal Baseline Gatekeeper Card */}
                  <div className="bg-white border border-slate-200 rounded-lg p-5">
                    <div className="flex flex-wrap items-start justify-between gap-4 mb-3">
                      <div>
                        <h2 className="text-base font-semibold text-slate-900">
                          Walk-Forward Baseline Gatekeeper &amp; Feature Profile
                        </h2>
                        <p className="text-sm text-slate-600 mt-0.5">
                          Requires ManualMLP to beat both EmpiricalBaseRateBaseline and Lag1MarkovBaseline on aggregate log-loss, Brier score, and strict majority of chronological folds.
                        </p>
                      </div>
                      <span
                        className={`text-xs font-mono font-semibold px-3 py-1.5 rounded border ${
                          wfSummary.baselineGate.passed
                            ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
                            : 'bg-amber-50 border-amber-200 text-amber-900'
                        }`}
                      >
                        {wfSummary.baselineGate.passed ? 'GATE PASSED' : 'GATE FAILED · OBSERVE_ONLY'}
                      </span>
                    </div>

                    <div className="text-xs font-mono text-slate-700 bg-slate-50 border border-slate-200 rounded-md px-3.5 py-2.5 mb-4">
                      {wfSummary.baselineGate.reason}
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs border-t border-slate-200 pt-4">
                      <div>
                        <div className="text-slate-500">Fold Wins (Log-Loss / Brier)</div>
                        <div className="font-mono tabular-nums font-semibold text-slate-900 mt-1">
                          {wfSummary.baselineGate.foldsBeatingBothLogLoss}/{wfSummary.baselineGate.totalFolds} LL ·{' '}
                          {wfSummary.baselineGate.foldsBeatingBothBrier}/{wfSummary.baselineGate.totalFolds} Brier
                        </div>
                      </div>
                      <div>
                        <div className="text-slate-500">Feature Profile ({wfSummary.featureProfile.featureCount} dims)</div>
                        <div className="font-medium text-slate-900 mt-1">
                          {wfSummary.featureProfile.payoffSymmetry}
                        </div>
                      </div>
                      <div>
                        <div className="text-slate-500">Contract Risk Characteristic</div>
                        <div className="text-slate-700 mt-1">{wfSummary.featureProfile.riskNote}</div>
                      </div>
                    </div>
                  </div>

                  {/* Aggregate Model Comparison */}
                  <div className="bg-white border border-slate-200 rounded-lg p-5">
                    <h2 className="text-base font-semibold text-slate-900 mb-3">
                      Out-of-Sample Walk-Forward Model Comparison ({wfSummary.nFolds} folds · {wfSummary.totalTestSamples} ticks)
                    </h2>

                    <div className="overflow-x-auto">
                      <table className="w-full text-xs">
                        <thead className="bg-slate-50 border-y border-slate-200 text-slate-600">
                          <tr>
                            <th className="text-left font-medium px-4 py-2.5">Model / Baseline</th>
                            <th className="text-right font-medium px-3 py-2.5">Log-Loss</th>
                            <th className="text-right font-medium px-3 py-2.5">Brier Score</th>
                            <th className="text-right font-medium px-3 py-2.5">ECE</th>
                            <th className="text-right font-medium px-3 py-2.5">Gated Trades</th>
                            <th className="text-right font-medium px-3 py-2.5">Hit Rate</th>
                            <th className="text-right font-medium px-3 py-2.5">Realized P&amp;L</th>
                            <th className="text-right font-medium px-4 py-2.5">ROI / Trade</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-200 font-mono tabular-nums">
                          {[
                            { name: 'ManualMLP (Backprop)', rep: wfSummary.mlpReport },
                            { name: 'Lag-1 Markov Transition', rep: wfSummary.markovReport },
                            { name: 'Empirical Base Rate', rep: wfSummary.baseRateReport },
                          ].map((row) => (
                            <tr key={row.name}>
                              <td className="px-4 py-3 font-sans font-medium text-slate-900">{row.name}</td>
                              <td className="px-3 py-3 text-right font-semibold text-slate-900">
                                {row.rep.logLoss.toFixed(5)}
                              </td>
                              <td className="px-3 py-3 text-right">{row.rep.brierScore.toFixed(5)}</td>
                              <td className="px-3 py-3 text-right">{(row.rep.ece * 100).toFixed(2)}%</td>
                              <td className="px-3 py-3 text-right">{row.rep.nTrades}</td>
                              <td className="px-3 py-3 text-right">
                                {row.rep.nTrades > 0 ? `${(row.rep.hitRate * 100).toFixed(2)}%` : '—'}
                              </td>
                              <td
                                className={`px-3 py-3 text-right font-semibold ${
                                  row.rep.realizedPnl >= 0 ? 'text-emerald-700' : 'text-rose-700'
                                }`}
                              >
                                {row.rep.realizedPnl >= 0 ? '+' : ''}
                                {row.rep.realizedPnl.toFixed(2)}
                              </td>
                              <td className="px-4 py-3 text-right">
                                {row.rep.nTrades > 0 ? `${(row.rep.roi * 100).toFixed(2)}%` : '—'}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                    <div className="bg-white border border-slate-200 rounded-lg p-5">
                      <WalkForwardChart folds={wfSummary.folds} />
                    </div>

                    <div className="bg-white border border-slate-200 rounded-lg p-5">
                      <h3 className="text-sm font-semibold text-slate-900 mb-1">
                        Descriptive Edge Sensitivity (Non-Tuning Diagnostic)
                      </h3>
                      <p className="text-xs text-slate-500 mb-3">
                        Inspects trade count (nTrades) across edge thresholds; never used for parameter selection or bypassing the baseline gate.
                      </p>
                      <table className="w-full text-xs">
                        <thead className="bg-slate-50 border-y border-slate-200 text-slate-600">
                          <tr>
                            <th className="text-left font-medium px-3 py-2">Min Edge</th>
                            <th className="text-right font-medium px-3 py-2">nTrades</th>
                            <th className="text-right font-medium px-3 py-2">Trade %</th>
                            <th className="text-right font-medium px-3 py-2">Hit Rate</th>
                            <th className="text-right font-medium px-3 py-2">P&amp;L</th>
                            <th className="text-right font-medium px-3 py-2">ROI</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                          {wfSummary.thresholdSweep.map((r) => (
                            <tr key={r.minEdge}>
                              <td className="px-3 py-2 text-slate-900">+{(r.minEdge * 100).toFixed(1)}%</td>
                              <td className="px-3 py-2 text-right font-semibold">{r.nTrades}</td>
                              <td className="px-3 py-2 text-right text-slate-600">
                                {(r.tradeRate * 100).toFixed(1)}%
                              </td>
                              <td className="px-3 py-2 text-right">
                                {r.nTrades > 0 ? `${(r.hitRate * 100).toFixed(1)}%` : '—'}
                              </td>
                              <td
                                className={`px-3 py-2 text-right ${
                                  r.realizedPnl >= 0 ? 'text-emerald-700' : 'text-rose-700'
                                }`}
                              >
                                {r.realizedPnl >= 0 ? '+' : ''}
                                {r.realizedPnl.toFixed(2)}
                              </td>
                              <td className="px-3 py-2 text-right">
                                {r.nTrades > 0 ? `${(r.roi * 100).toFixed(2)}%` : '—'}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </>
              ) : (
                <div className="bg-white border border-slate-200 rounded-lg p-10 text-center text-sm text-slate-500">
                  Click Run Walk-Forward in the top bar to evaluate chronological folds.
                </div>
              )}
            </div>
          )}

          {/* TAB 3: CALIBRATION */}
          {activeTab === 'calibration' && (
            <div className="space-y-6">
              {wfSummary ? (
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  <div className="bg-white border border-slate-200 rounded-lg p-5">
                    <CalibrationChart bins={wfSummary.mlpReport.bins} />
                    <div className="mt-4 pt-3 border-t border-slate-200 flex items-center justify-between text-xs font-mono tabular-nums">
                      <span className="text-slate-600">
                        Expected Calibration Error (ECE):{' '}
                        <strong className="text-slate-900">
                          {(wfSummary.mlpReport.ece * 100).toFixed(3)}%
                        </strong>
                      </span>
                      <span className="text-slate-600">
                        Brier Score:{' '}
                        <strong className="text-slate-900">{wfSummary.mlpReport.brierScore.toFixed(5)}</strong>
                      </span>
                    </div>
                  </div>

                  <div className="bg-white border border-slate-200 rounded-lg p-5">
                    <h3 className="text-sm font-semibold text-slate-900 mb-3">
                      Decile Reliability Breakdown
                    </h3>
                    <table className="w-full text-xs">
                      <thead className="bg-slate-50 border-y border-slate-200 text-slate-600">
                        <tr>
                          <th className="text-left font-medium px-3 py-2">Prob Bin</th>
                          <th className="text-right font-medium px-3 py-2">Samples</th>
                          <th className="text-right font-medium px-3 py-2">Avg Pred</th>
                          <th className="text-right font-medium px-3 py-2">Empirical</th>
                          <th className="text-right font-medium px-3 py-2">Abs Error</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                        {wfSummary.mlpReport.bins.map((b, idx) => (
                          <tr key={idx}>
                            <td className="px-3 py-2 text-slate-700">
                              [{(b.binLower * 100).toFixed(0)}%, {(b.binUpper * 100).toFixed(0)}%]
                            </td>
                            <td className="px-3 py-2 text-right">{b.count}</td>
                            <td className="px-3 py-2 text-right">
                              {b.count > 0 ? `${(b.avgPred * 100).toFixed(2)}%` : '—'}
                            </td>
                            <td className="px-3 py-2 text-right">
                              {b.count > 0 ? `${(b.empiricalRate * 100).toFixed(2)}%` : '—'}
                            </td>
                            <td className="px-3 py-2 text-right">
                              {b.count > 0 ? `${(b.absError * 100).toFixed(2)}%` : '—'}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              ) : (
                <div className="bg-white border border-slate-200 rounded-lg p-10 text-center text-sm text-slate-500">
                  Run Walk-Forward to generate out-of-sample calibration diagnostics.
                </div>
              )}
            </div>
          )}

          {/* TAB 4: STAKING & DP */}
          {activeTab === 'staking' && (
            <StakingDPView
              defaultPayout={activePayout}
              defaultWinProb={
                wfSummary
                  ? wfSummary.baseRateReport.hitRate > 0
                    ? wfSummary.baseRateReport.hitRate
                    : Math.max(0.08, Math.min(0.92, activeBE - 0.02))
                  : Math.max(0.08, Math.min(0.92, activeBE - 0.02))
              }
              lastOosOutcomes={auditRows.map((r) => r.outcome).reverse()}
              lastOosProbs={auditRows.map((r) => r.pMlp).reverse()}
            />
          )}

          {/* TAB 5: PYTHON PACKAGE & VERIFICATION */}
          {activeTab === 'python' && <PythonPackageView />}
        </main>
      </div>
    </div>
  );
}
