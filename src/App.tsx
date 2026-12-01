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
  DEFAULT_DERIV_WS_ENDPOINT,
  DERIV_WS_ENDPOINTS,
  DerivWebSocketClient,
  DerivWsError,
  SimulatedTickGenerator,
  WsConnectionState,
  buildDerivWsUrl,
  formatCollectedTicksCsv,
  getSimulatedPayout,
  isLegacyV3Endpoint,
  loadTicksFromLocalStorage,
  mergeDeduplicatedTicks,
  saveTicksToLocalStorage,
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
  serializeWalkForwardResult,
} from './quant/backtestAndWalkforward';
import {
  DigitSoftmaxComparisonSummary,
  DigitSoftmaxMLP,
  buildDigitSoftmaxDataset,
  runDigitSoftmaxComparison,
} from './quant/digitSoftmax';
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
  action: 'TRADE' | 'OBSERVE' | 'HOLD';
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
  action: 'TRADE' | 'OBSERVE' | 'HOLD';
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
  const [wsEndpoint, setWsEndpoint] = useState<string>(DEFAULT_DERIV_WS_ENDPOINT);
  const [wsEndpointPreset, setWsEndpointPreset] = useState<string>(DEFAULT_DERIV_WS_ENDPOINT);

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
  const [digitSoftmaxSummary, setDigitSoftmaxSummary] = useState<DigitSoftmaxComparisonSummary | null>(null);
  const [wfRunning, setWfRunning] = useState(false);
  const [wfError, setWfError] = useState<string | null>(null);

  // Live streaming & Kill-switch state
  const [streamStatus, setStreamStatus] = useState<'idle' | 'connecting' | 'reconnecting' | 'streaming' | 'error'>('idle');
  const [streamError, setStreamError] = useState<string | null>(null);
  const [proposalWarning, setProposalWarning] = useState<string | null>(null);
  const [wsConnState, setWsConnState] = useState<WsConnectionState | null>(null);
  const [wfDiag, setWfDiag] = useState<{
    message: string;
    endpoint?: string;
    appId?: string;
    closeCode?: number;
    hint?: string;
  } | null>(null);
  const [streamDiag, setStreamDiag] = useState<{
    message: string;
    endpoint?: string;
    appId?: string;
    closeCode?: number;
    hint?: string;
    retryLabel?: string;
  } | null>(null);
  const [auditRows, setAuditRows] = useState<LiveAuditRow[]>([]);
  const [pendingScore, setPendingScore] = useState<PendingScore | null>(null);
  const [killed, setKilled] = useState<boolean>(false);
  const [killReason, setKillReason] = useState<string>('');

  // Refs for closed-loop live scoring
  const ticksRef = useRef<TickRecord[]>([]);
  const tickSourcesRef = useRef<string[]>([]);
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
  const wsClientRef = useRef<DerivWebSocketClient | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const lastLiveTickAtMsRef = useRef<number | null>(null);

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
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
    if (stopStreamRef.current) {
      stopStreamRef.current();
      stopStreamRef.current = null;
    }
    if (wsClientRef.current) {
      wsClientRef.current.close();
      wsClientRef.current = null;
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

  const fitLiveModels = useCallback(
    (tickBuffer: TickRecord[], currentSpec: ContractSpec, payout?: number) => {
      if (payout !== undefined && tickBuffer.length >= currentSpec.lookback + 220) {
        const nRows = Math.max(0, tickBuffer.length - currentSpec.lookback - 1);
        const trainWindow = Math.min(500, Math.max(120, Math.floor(nRows * 0.5)));
        const valWindow = Math.min(150, Math.max(40, Math.floor(nRows * 0.15)));
        const testWindow = Math.min(150, Math.max(40, Math.floor(nRows * 0.15)));
        const wf = runWalkForward(tickBuffer, currentSpec, payout, {
          trainWindow,
          valWindow,
          testWindow,
          expanding: false,
          activeMinEdge: minEdge,
          safetyBuffer: 0.0,
          minEv,
          hiddenDims: [24, 12],
          seed: 42,
        });
        gateRef.current = wf.baselineGate;
        setWfSummary(wf);
      }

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
    },
    [minEdge, minEv]
  );

  const processIncomingTick = useCallback(
    (tk: TickRecord, activeProposal: ProposalQuote, currentSpec: ContractSpec) => {
      // Live-buffer epoch deduplication: ignore duplicates and out-of-order ticks
      const prevBuf = ticksRef.current;
      if (prevBuf.length > 0 && tk.epoch <= prevBuf[prevBuf.length - 1].epoch) {
        return;
      }

      const nextBuffer = [...prevBuf, tk].slice(-5000);
      const nextSources = [
        ...tickSourcesRef.current,
        activeProposal.isSimulated ? 'simulate' : 'live',
      ].slice(-5000);
      ticksRef.current = nextBuffer;
      tickSourcesRef.current = nextSources;
      setTicks(nextBuffer);
      if (!activeProposal.isSimulated) {
        saveTicksToLocalStorage(currentSpec.symbol, nextBuffer, nextSources);
      }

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

      // 2. Retrain chronologically & re-evaluate baseline gate on every live retrain
      ticksSinceRetrainRef.current += 1;
      if (!mlpRef.current || ticksSinceRetrainRef.current >= retrainEvery) {
        fitLiveModels(nextBuffer, currentSpec, activeProposal.payout);
      }

      // 3. Score current tick t for tick t+1
      if (mlpRef.current && markovRef.current && baseRef.current && nextBuffer.length > currentSpec.lookback) {
        const tIdx = nextBuffer.length - 1;
        const { features } = buildFeatureVectorAt(nextBuffer, tIdx, currentSpec);
        const pMlp = mlpRef.current.predictProba([features])[0];
        const pMarkov = markovRef.current.predictProba(nextBuffer, [tIdx])[0];
        const pBase = baseRef.current.predictProba(1)[0];

        const gatePassed = Boolean(gateRef.current?.passed);
        const nowMs = Date.now();
        const proposalAgeSec = activeProposal.isSimulated
          ? 0
          : Math.max(0, Math.floor(nowMs / 1000) - activeProposal.timestamp);
        const tickPauseSec =
          !activeProposal.isSimulated && lastLiveTickAtMsRef.current !== null
            ? Math.max(0, (nowMs - lastLiveTickAtMsRef.current) / 1000)
            : 0;
        if (!activeProposal.isSimulated) {
          lastLiveTickAtMsRef.current = nowMs;
        }
        const quoteAgeSec = activeProposal.isSimulated ? 0 : Math.max(proposalAgeSec, tickPauseSec);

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
          rolloutStage,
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

  // Preserve stale_quote safety gate whenever live quotes pause or disconnect
  useEffect(() => {
    if (feedMode !== 'live') return;
    if (streamStatus !== 'streaming' && streamStatus !== 'reconnecting' && streamStatus !== 'error') return;

    const timer = window.setInterval(() => {
      const prop = proposalRef.current;
      const pend = pendingRef.current;
      if (!prop || prop.isSimulated || !pend) return;

      const nowMs = Date.now();
      const proposalAgeSec = Math.max(0, Math.floor(nowMs / 1000) - prop.timestamp);
      const tickPauseSec =
        lastLiveTickAtMsRef.current !== null
          ? Math.max(0, (nowMs - lastLiveTickAtMsRef.current) / 1000)
          : 0;
      const effectiveAgeSec = Math.max(proposalAgeSec, tickPauseSec);

      if (
        effectiveAgeSec > maxQuoteAgeSec &&
        pend.holdReason !== 'stale_quote' &&
        pend.holdReason !== 'gate_failed' &&
        pend.holdReason !== 'killed'
      ) {
        const staleSig = decideSignal({
          prob: pend.pMlp,
          payout: pend.payout,
          minEdge,
          minEv,
          gatePassed: Boolean(gateRef.current?.passed),
          quoteAgeSec: effectiveAgeSec,
          maxQuoteAgeSec,
          safetyBuffer: 0.0,
          killed: killedRef.current,
          recommendedStake: pend.stake,
          rolloutStage,
        });
        const nextPend: PendingScore = {
          ...pend,
          action: staleSig.action,
          holdReason: staleSig.holdReason,
          stake: 0,
        };
        pendingRef.current = nextPend;
        setPendingScore(nextPend);
      }
    }, 1000);

    return () => window.clearInterval(timer);
  }, [feedMode, maxQuoteAgeSec, minEdge, minEv, rolloutStage, streamStatus]);

  // Execute Walk-Forward Validation & Baseline Gatekeeper
  const handleRunWalkForward = useCallback(async () => {
    stopStream();
    setWfRunning(true);
    setWfError(null);
    setWfDiag(null);
    setDigitSoftmaxSummary(null);
    setStreamError(null);
    setStreamDiag(null);
    setWsConnState(null);
    resetKillSwitch();
    resolvedYRef.current = [];
    resolvedMlpPRef.current = [];
    resolvedBasePRef.current = [];

    const controller = new AbortController();
    abortControllerRef.current = controller;

    try {
      let histTicks: TickRecord[];
      let activeProp: ProposalQuote;

      if (feedMode === 'live') {
        const client = new DerivWebSocketClient(appId, wsEndpoint, {
          onStateChange: setWsConnState,
        });
        try {
          const { ticks: fetched, pipSize: resolvedPip } = await client.fetchTicksHistory(
            symbol,
            1200,
            controller.signal
          );
          const liveSpec = { ...spec, pipSize: resolvedPip };
          activeProp = await client.fetchProposal(liveSpec, 1.0, controller.signal);
          histTicks = fetched;
        } finally {
          client.close();
        }
      } else {
        const autocorr = simRegime === 'weak_markov' ? 0.18 : 0.0;
        const gen = new SimulatedTickGenerator(pipSize, 42, 1000.0, autocorr);
        histTicks = gen.generateHistory(1200);
        activeProp = gen.getSimulatedProposal(spec, 1.0);
      }

      const initSources = histTicks.map(() => (feedMode === 'live' ? 'history' : 'simulate'));
      ticksRef.current = histTicks;
      tickSourcesRef.current = initSources;
      setTicks(histTicks);
      if (feedMode === 'live') {
        saveTicksToLocalStorage(symbol, histTicks, initSources);
      }
      proposalRef.current = activeProp;
      setProposal(activeProp);
      setAuditRows([]);
      pendingRef.current = null;
      setPendingScore(null);
      lastLiveTickAtMsRef.current = null;

      const resolvedSpec = { ...spec, pipSize: histTicks[0]?.pipSize ?? pipSize };
      fitLiveModels(histTicks, resolvedSpec, activeProp.payout);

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
      if (resolvedSpec.family !== ContractFamily.RISE_FALL) {
        const comp = runDigitSoftmaxComparison(histTicks, resolvedSpec, activeProp.payout, {
          trainWindow: 500,
          valWindow: 150,
          testWindow: 150,
          expanding: false,
          activeMinEdge: minEdge,
          safetyBuffer: 0.0,
          minEv,
          seed: 42,
        });
        setDigitSoftmaxSummary(comp);
      } else {
        setDigitSoftmaxSummary(null);
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        return;
      }
      if (err instanceof DerivWsError) {
        setWfError(err.message);
        setWfDiag({
          message: err.message,
          endpoint: err.endpoint,
          appId: err.appId,
          closeCode: err.closeCode,
          hint: err.handshakeHint,
        });
      } else {
        const msg = err instanceof Error ? err.message : String(err);
        setWfError(msg);
        setWfDiag({ message: msg, endpoint: wsEndpoint, appId });
      }
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
      setWfRunning(false);
    }
  }, [appId, feedMode, fitLiveModels, minEdge, minEv, pipSize, simRegime, spec, stopStream, symbol, wsEndpoint]);

  useEffect(() => {
    handleRunWalkForward();
    return () => {
      if (abortControllerRef.current) abortControllerRef.current.abort();
      if (stopStreamRef.current) stopStreamRef.current();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleStartStream = async () => {
    // Cleanly tear down any stale socket, listeners, or retry timers before opening a new connection
    stopStream();
    setStreamError(null);
    setProposalWarning(null);
    setStreamDiag(null);
    setWsConnState(null);
    setStreamStatus('connecting');
    setAuditRows([]);
    pendingRef.current = null;
    setPendingScore(null);
    lastLiveTickAtMsRef.current = null;
    resolvedYRef.current = [];
    resolvedMlpPRef.current = [];
    resolvedBasePRef.current = [];
    resetKillSwitch();

    if (feedMode === 'simulate') {
      const autocorr = simRegime === 'weak_markov' ? 0.18 : 0.0;
      const gen = new SimulatedTickGenerator(pipSize, 101, 1000.0, autocorr);
      const hist = ticksRef.current.length >= 400 ? ticksRef.current : gen.generateHistory(1000);
      const simSources = hist.map(() => 'simulate');
      ticksRef.current = hist;
      tickSourcesRef.current = simSources;
      setTicks(hist);
      const simProp = gen.getSimulatedProposal(spec, 1.0);
      proposalRef.current = simProp;
      setProposal(simProp);
      fitLiveModels(hist, spec, simProp.payout);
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

    const controller = new AbortController();
    abortControllerRef.current = controller;

    const handleWsState = (st: WsConnectionState) => {
      if (controller.signal.aborted) return;
      setWsConnState(st);
      if (st.phase === 'CONNECTING') {
        setStreamStatus('connecting');
      } else if (st.phase === 'RECONNECTING') {
        setStreamStatus('reconnecting');
        setStreamDiag({
          message: st.lastError || `Reconnecting to ${st.endpoint}...`,
          endpoint: st.endpoint,
          appId: st.appId,
          closeCode: st.lastCloseCode,
          hint: st.handshakeHint,
          retryLabel: st.label,
        });
      } else if (st.phase === 'CONNECTED') {
        setStreamStatus('streaming');
        setStreamError(null);
        setStreamDiag(null);
      } else if (st.phase === 'ERROR') {
        setStreamStatus('error');
      }
    };

    try {
      const client = new DerivWebSocketClient(appId, wsEndpoint, {
        onStateChange: handleWsState,
      });
      wsClientRef.current = client;

      const refreshProposal = (liveSpec: ContractSpec, context: string, reevaluateOnInitial = false) => {
        client
          .fetchProposal(liveSpec, 1.0, controller.signal)
          .then((p) => {
            if (controller.signal.aborted) return;
            proposalRef.current = p;
            setProposal(p);
            setProposalWarning(null);
            if (reevaluateOnInitial && ticksRef.current.length >= liveSpec.lookback + 220) {
              fitLiveModels(ticksRef.current, liveSpec, p.payout);
            }
          })
          .catch((err) => {
            if (err instanceof DOMException && err.name === 'AbortError') return;
            const msg = err instanceof Error ? err.message : String(err);
            console.warn(`[DerivWS] Proposal refresh failed (${context}):`, err);
            setProposalWarning(`Proposal refresh failed (${context}): ${msg}`);
          });
      };

      let liveSpec: ContractSpec = { ...spec };
      let tickCount = 0;

      const unsub = client.subscribeHistoryAndTicks(
        symbol,
        900,
        (hist, resolvedPip) => {
          if (controller.signal.aborted) return;
          liveSpec = { ...spec, pipSize: resolvedPip };
          const cached = loadTicksFromLocalStorage(symbol);
          let mergedTicks = hist;
          let mergedSources = hist.map(() => 'history');
          if (cached.ticks.length > 0) {
            const merged = mergeDeduplicatedTicks(cached.ticks, hist, 5000);
            mergedTicks = merged.ticks;
            mergedSources = [
              ...cached.sources,
              ...merged.added.map(() => 'backfill'),
            ].slice(-5000);
          }
          ticksRef.current = mergedTicks;
          tickSourcesRef.current = mergedSources;
          setTicks(mergedTicks);
          saveTicksToLocalStorage(symbol, mergedTicks, mergedSources);
          lastLiveTickAtMsRef.current = Date.now();
          fitLiveModels(mergedTicks, liveSpec, proposalRef.current?.payout);
          refreshProposal(liveSpec, 'initial', true);
        },
        (tk) => {
          if (controller.signal.aborted) return;
          tickCount += 1;
          const activeSpec = { ...spec, pipSize: tk.pipSize };
          if (tickCount % 15 === 0) {
            refreshProposal(activeSpec, `tick #${tickCount}`);
          }
          if (proposalRef.current) {
            processIncomingTick(tk, proposalRef.current, activeSpec);
          }
        },
        (err) => {
          if (err instanceof DerivWsError) {
            setStreamError(err.message);
            setStreamDiag({
              message: err.message,
              endpoint: err.endpoint,
              appId: err.appId,
              closeCode: err.closeCode,
              hint: err.handshakeHint,
              retryLabel:
                err.attempts !== undefined && err.maxAttempts !== undefined
                  ? `Exhausted ${err.attempts}/${err.maxAttempts} reconnect attempts`
                  : undefined,
            });
          } else {
            setStreamError(err.message);
            setStreamDiag({
              message: err.message,
              endpoint: client.endpoint,
              appId: client.appId,
            });
          }
          setStreamStatus('error');
        },
        () => {
          setStreamStatus('streaming');
          setStreamError(null);
          setStreamDiag(null);
          // Refresh proposal quote immediately on (re)connect
          refreshProposal(liveSpec, 'reconnect');
        },
        handleWsState
      );
      stopStreamRef.current = unsub;
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        return;
      }
      if (err instanceof DerivWsError) {
        setStreamError(err.message);
        setStreamDiag({
          message: err.message,
          endpoint: err.endpoint,
          appId: err.appId,
          closeCode: err.closeCode,
          hint: err.handshakeHint,
          retryLabel:
            err.attempts !== undefined && err.maxAttempts !== undefined
              ? `Failed after ${err.attempts}/${err.maxAttempts} attempts`
              : undefined,
        });
      } else {
        const msg = err instanceof Error ? err.message : String(err);
        setStreamError(msg);
        setStreamDiag({
          message: msg,
          endpoint: wsEndpoint,
          appId: isLegacyV3Endpoint(wsEndpoint) ? appId : '',
        });
      }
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

  const handleExportTicksCsv = () => {
    if (ticksRef.current.length === 0) return;
    const content = formatCollectedTicksCsv(symbol, ticksRef.current, tickSourcesRef.current);
    const blob = new Blob([content], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${symbol}_ticks.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const activePayout = proposal?.payout ?? getSimulatedPayout(spec);

  const handleExportWalkForwardJson = () => {
    if (!wfSummary) return;
    const payload = serializeWalkForwardResult(wfSummary, spec, activePayout, {
      feedMode,
      rolloutStage,
      digitSoftmaxComparison: digitSoftmaxSummary ?? undefined,
    });
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${symbol}_${side}_walkforward.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleExportDigitSoftmaxCheckpoint = () => {
    const curTicks = ticksRef.current;
    if (curTicks.length < lookback + 60) return;
    const ds = buildDigitSoftmaxDataset(curTicks, lookback);
    const split = chronologicalSplit(ds.X, ds.yDigits, ds.tickIndices, 0.7, 0.299);
    const startEpoch = curTicks[split.train.idx[0]].epoch;
    const endEpoch = curTicks[split.train.idx[split.train.idx.length - 1]].epoch;
    const model = new DigitSoftmaxMLP(lookback, [32, 16], 'tanh', 2e-3, 1.5e-3, 'adam', 42);
    model.fit(
      split.train.X,
      split.train.y,
      split.val.X,
      split.val.y,
      45,
      64,
      7,
      [startEpoch, endEpoch]
    );
    const ckpt = model.toJSON();
    const blob = new Blob([JSON.stringify(ckpt, null, 2)], { type: 'application/json;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${symbol}_digit_softmax_checkpoint.json`;
    a.click();
    URL.revokeObjectURL(url);
  };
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
              <div className="space-y-2.5">
                {isLegacyV3Endpoint(wsEndpoint) ? (
                  <label className="block">
                    <span className="text-xs font-medium text-slate-600">Deriv App ID (Legacy /websockets/v3)</span>
                    <input
                      type="text"
                      value={appId}
                      onChange={(e) => setAppId(e.target.value)}
                      placeholder="1089"
                      className="mt-1 w-full px-3 py-1.5 text-sm font-mono bg-white border border-slate-200 rounded-md"
                    />
                  </label>
                ) : (
                  <div className="text-[11px] text-slate-600 bg-slate-50 border border-slate-200 rounded px-2.5 py-1.5">
                    Public market-data gateway (no <span className="font-mono">app_id</span> required).
                  </div>
                )}

                <label className="block">
                  <span className="text-xs font-medium text-slate-600">WebSocket Endpoint</span>
                  <select
                    value={wsEndpointPreset}
                    onChange={(e) => {
                      const val = e.target.value;
                      setWsEndpointPreset(val);
                      if (val !== 'custom') {
                        setWsEndpoint(val);
                      }
                    }}
                    className="mt-1 w-full px-2.5 py-1.5 text-xs font-mono bg-white border border-slate-200 rounded-md"
                  >
                    {DERIV_WS_ENDPOINTS.map((ep) => (
                      <option key={ep.value} value={ep.value}>
                        {ep.label}
                      </option>
                    ))}
                    <option value="custom">Custom WS URL...</option>
                  </select>
                </label>

                {wsEndpointPreset === 'custom' && (
                  <label className="block">
                    <span className="text-xs font-medium text-slate-600">Custom WS URL</span>
                    <input
                      type="text"
                      value={wsEndpoint}
                      onChange={(e) => setWsEndpoint(e.target.value)}
                      placeholder="wss://ws.derivws.com/websockets/v3"
                      className="mt-1 w-full px-3 py-1.5 text-xs font-mono bg-white border border-slate-200 rounded-md"
                    />
                  </label>
                )}

                <div className="text-[10px] font-mono text-slate-500 break-all bg-slate-50 border border-slate-200 rounded px-2 py-1">
                  {(() => {
                    try {
                      return buildDerivWsUrl(wsEndpoint, appId).url;
                    } catch (err) {
                      return err instanceof Error ? err.message : String(err);
                    }
                  })()}
                </div>
              </div>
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
            <div className="bg-rose-50 border border-rose-200 rounded-lg p-4 flex flex-wrap items-start justify-between gap-4">
              <div className="text-xs text-rose-900 space-y-1 max-w-3xl">
                <div className="text-sm font-semibold text-rose-900">
                  Feed / Walk-Forward Error
                </div>
                <div className="font-mono break-all">{wfDiag?.message ?? wfError}</div>
                {wfDiag && (
                  <div className="font-mono text-[11px] text-rose-700 flex flex-wrap gap-x-3 gap-y-0.5">
                    {wfDiag.endpoint && <span>endpoint={wfDiag.endpoint}</span>}
                    {wfDiag.appId && <span>app_id={wfDiag.appId}</span>}
                    {wfDiag.closeCode !== undefined && <span>close_code={wfDiag.closeCode}</span>}
                  </div>
                )}
                {wfDiag?.hint && <div className="text-rose-800">{wfDiag.hint}</div>}
              </div>
              <div className="flex items-center gap-2 shrink-0">
                <button
                  type="button"
                  onClick={handleRunWalkForward}
                  className="px-3 py-1.5 text-xs font-medium text-rose-900 bg-white border border-rose-300 rounded-md hover:bg-rose-100 whitespace-nowrap"
                >
                  Retry
                </button>
                {feedMode === 'live' && (
                  <button
                    type="button"
                    onClick={() => {
                      setFeedMode('simulate');
                      setWfError(null);
                      setWfDiag(null);
                    }}
                    className="px-3 py-1.5 text-xs font-medium text-slate-900 bg-white border border-slate-300 rounded-md hover:bg-slate-50 whitespace-nowrap"
                  >
                    Switch Explicitly to --simulate
                  </button>
                )}
              </div>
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
                    {streamStatus === 'streaming' || streamStatus === 'connecting' || streamStatus === 'reconnecting' ? (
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
                      Audit CSV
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
                    <button
                      type="button"
                      onClick={handleExportTicksCsv}
                      disabled={ticks.length === 0}
                      className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50 disabled:opacity-40 whitespace-nowrap shrink-0"
                    >
                      <Download className="w-3.5 h-3.5" />
                      Ticks CSV
                    </button>
                  </div>
                </div>

                {wfSummary && !wfSummary.baselineGate.passed && (
                  <div className="mb-4 px-4 py-2.5 bg-amber-50 border border-amber-200 rounded-md text-xs text-amber-900">
                    <strong>OBSERVE_ONLY Lock Active:</strong> {wfSummary.baselineGate.reason}
                  </div>
                )}

                {feedMode === 'live' && streamStatus === 'reconnecting' && wsConnState && (
                  <div className="mb-4 p-3.5 bg-amber-50 border border-amber-200 rounded-md flex flex-wrap items-start justify-between gap-3 text-xs text-amber-900">
                    <div className="space-y-1">
                      <div className="inline-flex items-center gap-2 font-semibold">
                        <RefreshCw className="w-3.5 h-3.5 animate-spin shrink-0" />
                        <span>{wsConnState.label}</span>
                        {wsConnState.nextRetryMs !== undefined && (
                          <span className="font-mono font-normal text-amber-800">
                            · next attempt in {(wsConnState.nextRetryMs / 1000).toFixed(1)}s
                          </span>
                        )}
                      </div>
                      <div className="font-mono text-[11px] text-amber-800 flex flex-wrap gap-x-3 gap-y-0.5">
                        <span>endpoint={wsConnState.endpoint}</span>
                        <span>app_id={wsConnState.appId}</span>
                        {wsConnState.lastCloseCode !== undefined && (
                          <span>close_code={wsConnState.lastCloseCode}</span>
                        )}
                      </div>
                      {wsConnState.handshakeHint && (
                        <div className="text-amber-800">{wsConnState.handshakeHint}</div>
                      )}
                    </div>
                    <button
                      type="button"
                      onClick={handleStartStream}
                      className="px-2.5 py-1 bg-white border border-amber-300 rounded text-amber-900 font-medium hover:bg-amber-100 whitespace-nowrap shrink-0"
                    >
                      Retry Now
                    </button>
                  </div>
                )}

                {proposalWarning && (
                  <div className="mb-4 px-4 py-2.5 bg-amber-50 border border-amber-200 rounded-md text-xs text-amber-900 font-mono">
                    <strong>Proposal Warning:</strong> {proposalWarning} (stale-quote safety gate remains active).
                  </div>
                )}

                {streamError && (
                  <div className="mb-4 p-3.5 bg-rose-50 border border-rose-200 rounded-md flex flex-wrap items-start justify-between gap-3 text-xs text-rose-900">
                    <div className="space-y-1 max-w-3xl">
                      <div className="inline-flex items-center gap-2 font-semibold text-rose-900">
                        <WifiOff className="w-4 h-4 shrink-0" />
                        <span>Live WebSocket Error</span>
                        {streamDiag?.retryLabel && (
                          <span className="font-mono font-normal text-rose-700">
                            · {streamDiag.retryLabel}
                          </span>
                        )}
                      </div>
                      <div className="font-mono break-all text-rose-800">
                        {streamDiag?.message ?? streamError}
                      </div>
                      {streamDiag && (
                        <div className="font-mono text-[11px] text-rose-700 flex flex-wrap gap-x-3 gap-y-0.5">
                          {streamDiag.endpoint && <span>endpoint={streamDiag.endpoint}</span>}
                          {streamDiag.appId && <span>app_id={streamDiag.appId}</span>}
                          {streamDiag.closeCode !== undefined && (
                            <span>close_code={streamDiag.closeCode}</span>
                          )}
                        </div>
                      )}
                      {streamDiag?.hint && (
                        <div className="text-rose-800">{streamDiag.hint}</div>
                      )}
                    </div>
                    <div className="flex items-center gap-2 shrink-0">
                      <button
                        type="button"
                        onClick={handleStartStream}
                        className="px-2.5 py-1 bg-white border border-rose-300 rounded text-rose-900 font-medium hover:bg-rose-100 whitespace-nowrap"
                      >
                        Retry
                      </button>
                      {feedMode === 'live' && (
                        <button
                          type="button"
                          onClick={() => {
                            stopStream();
                            setStreamError(null);
                            setStreamDiag(null);
                            setFeedMode('simulate');
                          }}
                          className="px-2.5 py-1 bg-white border border-slate-300 rounded text-slate-800 font-medium hover:bg-slate-50 whitespace-nowrap"
                        >
                          Use --simulate
                        </button>
                      )}
                    </div>
                  </div>
                )}

                {/* Primary KPI Grid */}
                <div className="grid grid-cols-2 md:grid-cols-5 gap-4 py-4 border-y border-slate-200">
                  <div>
                    <div className="text-xs text-slate-500">Signal Gate &amp; Hold Reason</div>
                    <div
                      className={`text-xl font-bold font-mono mt-1 ${
                        pendingScore?.action === 'TRADE'
                          ? 'text-emerald-700'
                          : pendingScore?.action === 'OBSERVE'
                            ? 'text-amber-700'
                            : 'text-slate-900'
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
                        ? `${liveCalibration.nTrades} trades / ${liveCalibration.n} ticks · ${
                            feedMode === 'live'
                              ? wsConnState?.label ?? streamStatus.toUpperCase()
                              : streamStatus === 'streaming'
                                ? 'SIMULATED'
                                : streamStatus.toUpperCase()
                          }`
                        : `Stream: ${
                            feedMode === 'live'
                              ? wsConnState?.label ?? streamStatus.toUpperCase()
                              : streamStatus.toUpperCase()
                          }`}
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
                                row.action === 'TRADE'
                                  ? 'text-emerald-700'
                                  : row.action === 'OBSERVE'
                                    ? 'text-amber-700'
                                    : 'text-slate-500'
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
                    <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
                      <div>
                        <h2 className="text-base font-semibold text-slate-900">
                          Out-of-Sample Walk-Forward Model Comparison ({wfSummary.nFolds} folds · {wfSummary.totalTestSamples} ticks)
                        </h2>
                        <p className="text-xs font-mono text-slate-500 mt-0.5">
                          OOS Empirical Base Rate: {(wfSummary.empiricalBaseRate * 100).toFixed(2)}% ({wfSummary.oosBaseHitStats.nWins}/{wfSummary.oosBaseHitStats.nTrials}) · Break-Even: {(wfSummary.breakEvenRate * 100).toFixed(2)}%
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={handleExportWalkForwardJson}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50 whitespace-nowrap"
                      >
                        <Download className="w-3.5 h-3.5" />
                        Results JSON
                      </button>
                    </div>

                    <div className="overflow-x-auto">
                      <table className="w-full text-xs">
                        <thead className="bg-slate-50 border-y border-slate-200 text-slate-600">
                          <tr>
                            <th className="text-left font-medium px-4 py-2.5">Model / Baseline</th>
                            <th className="text-right font-medium px-3 py-2.5">Log-Loss</th>
                            <th className="text-right font-medium px-3 py-2.5">Brier</th>
                            <th className="text-right font-medium px-3 py-2.5">ECE</th>
                            <th className="text-right font-medium px-3 py-2.5">Wins / Trades</th>
                            <th className="text-right font-medium px-3 py-2.5">Hit Rate (95% Wilson CI)</th>
                            <th className="text-right font-medium px-3 py-2.5">p vs Base</th>
                            <th className="text-right font-medium px-3 py-2.5">p vs BE</th>
                            <th className="text-right font-medium px-3 py-2.5">Realized P&amp;L</th>
                            <th className="text-right font-medium px-4 py-2.5">ROI / Trade</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-200 font-mono tabular-nums">
                          {[
                            { name: 'ManualMLP (Gated)', rep: wfSummary.mlpReport },
                            { name: 'ManualMLP (Pre-Gate Signals)', rep: wfSummary.rawMlpReport },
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
                              <td className="px-3 py-3 text-right">
                                {row.rep.nWins}/{row.rep.nTrades}
                              </td>
                              <td className="px-3 py-3 text-right">
                                {row.rep.nTrades > 0
                                  ? `${(row.rep.hitRate * 100).toFixed(2)}% [${(row.rep.hitRateCiLow * 100).toFixed(1)}%, ${(row.rep.hitRateCiHigh * 100).toFixed(1)}%]`
                                  : '—'}
                              </td>
                              <td className="px-3 py-3 text-right">
                                {row.rep.nTrades > 0 ? row.rep.pValueVsBase.toFixed(4) : '—'}
                              </td>
                              <td className="px-3 py-3 text-right">
                                {row.rep.nTrades > 0 ? row.rep.pValueVsBreakeven.toFixed(4) : '—'}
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

                  {/* Phase 4: 10-Class DigitSoftmaxMLP & Head-to-Head Comparison */}
                  {digitSoftmaxSummary && (
                    <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-5">
                      <div className="flex flex-wrap items-start justify-between gap-3">
                        <div>
                          <h3 className="text-base font-semibold text-slate-900">
                            10-Class DigitSoftmaxMLP &amp; Head-to-Head Marginalized Comparison
                          </h3>
                          <p className="text-xs text-slate-500 mt-0.5">
                            Causal one-hot last-{lookback} digits ({10 * lookback} dims) predicting 0–9 softmax distribution, compared vs 10x10 Markov &amp; Uniform (ln 10 = {digitSoftmaxSummary.uniformMulticlass.uniformLogLossRef.toFixed(5)}), then marginalized to {side} on the exact same {digitSoftmaxSummary.nFolds} folds.
                          </p>
                        </div>
                        <button
                          type="button"
                          onClick={handleExportDigitSoftmaxCheckpoint}
                          className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50 whitespace-nowrap"
                        >
                          <Download className="w-3.5 h-3.5" />
                          Save DigitSoftmaxMLP JSON
                        </button>
                      </div>

                      <div className="overflow-x-auto">
                        <table className="w-full text-xs">
                          <thead className="bg-slate-50 border-y border-slate-200 text-slate-600">
                            <tr>
                              <th className="text-left font-medium px-4 py-2">10-Class Model</th>
                              <th className="text-right font-medium px-3 py-2">OOS Log-Loss</th>
                              <th className="text-right font-medium px-3 py-2">Top-1 Acc (vs 10%)</th>
                              <th className="text-right font-medium px-3 py-2">95% Wilson CI</th>
                              <th className="text-right font-medium px-3 py-2">p vs 10%</th>
                              <th className="text-right font-medium px-3 py-2">OvR ECE</th>
                              <th className="text-right font-medium px-4 py-2">Top-Class ECE</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-200 font-mono tabular-nums">
                            {[
                              digitSoftmaxSummary.softmaxMulticlass,
                              digitSoftmaxSummary.markov10Multiclass,
                              digitSoftmaxSummary.uniformMulticlass,
                            ].map((rep) => (
                              <tr key={rep.modelName}>
                                <td className="px-4 py-2.5 font-sans font-medium text-slate-900">{rep.modelName}</td>
                                <td className="px-3 py-2.5 text-right font-semibold text-slate-900">
                                  {rep.logLoss.toFixed(5)}
                                </td>
                                <td className="px-3 py-2.5 text-right">
                                  {rep.top1Correct}/{rep.nSamples} ({(rep.top1Accuracy * 100).toFixed(2)}%)
                                </td>
                                <td className="px-3 py-2.5 text-right">
                                  [{(rep.top1Stats.ciLow * 100).toFixed(2)}%, {(rep.top1Stats.ciHigh * 100).toFixed(2)}%]
                                </td>
                                <td className="px-3 py-2.5 text-right">
                                  {rep.top1Stats.pValueVsBase.toFixed(4)}
                                </td>
                                <td className="px-3 py-2.5 text-right">{(rep.ovrEce * 100).toFixed(3)}%</td>
                                <td className="px-4 py-2.5 text-right">{(rep.topClassEce * 100).toFixed(3)}%</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>

                      <div className="pt-2 border-t border-slate-200 space-y-3">
                        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                          <span className="font-semibold text-slate-800">
                            Marginalized Binary Head-to-Head on Same Folds &amp; Baseline Gate ({side})
                          </span>
                          <div className="flex flex-wrap gap-3 font-mono">
                            <span
                              className={
                                digitSoftmaxSummary.binaryMlpGate.passed
                                  ? 'text-emerald-700 font-semibold'
                                  : 'text-amber-700 font-semibold'
                              }
                            >
                              Binary ManualMLP: {digitSoftmaxSummary.binaryMlpGate.passed ? 'PASSED' : 'FAILED'} (
                              {digitSoftmaxSummary.binaryMlpGate.foldsBeatingBothLogLoss}/
                              {digitSoftmaxSummary.binaryMlpGate.totalFolds} folds)
                            </span>
                            <span
                              className={
                                digitSoftmaxSummary.softmaxMarginalizedGate.passed
                                  ? 'text-emerald-700 font-semibold'
                                  : 'text-amber-700 font-semibold'
                              }
                            >
                              DigitSoftmaxMLP (Marg):{' '}
                              {digitSoftmaxSummary.softmaxMarginalizedGate.passed ? 'PASSED' : 'FAILED'} (
                              {digitSoftmaxSummary.softmaxMarginalizedGate.foldsBeatingBothLogLoss}/
                              {digitSoftmaxSummary.softmaxMarginalizedGate.totalFolds} folds)
                            </span>
                          </div>
                        </div>

                        <div className="overflow-x-auto">
                          <table className="w-full text-xs">
                            <thead className="bg-slate-50 border-y border-slate-200 text-slate-600">
                              <tr>
                                <th className="text-left font-medium px-4 py-2">Marginalized / Binary Model</th>
                                <th className="text-right font-medium px-3 py-2">Log-Loss</th>
                                <th className="text-right font-medium px-3 py-2">Brier</th>
                                <th className="text-right font-medium px-3 py-2">ECE</th>
                                <th className="text-right font-medium px-3 py-2">Wins / Signals</th>
                                <th className="text-right font-medium px-3 py-2">Hit Rate (95% CI)</th>
                                <th className="text-right font-medium px-4 py-2">p vs Base</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-200 font-mono tabular-nums">
                              {[
                                { name: 'ManualMLP (Binary Raw)', rep: digitSoftmaxSummary.rawBinaryMlpReport },
                                {
                                  name: 'DigitSoftmaxMLP (Marginalized Raw)',
                                  rep: digitSoftmaxSummary.rawSoftmaxMarginalizedReport,
                                },
                                { name: 'Lag-1 Markov (Binary)', rep: digitSoftmaxSummary.markovBinaryReport },
                                {
                                  name: '10x10 Markov (Marginalized)',
                                  rep: digitSoftmaxSummary.markov10MarginalizedReport,
                                },
                                { name: 'Empirical Base Rate', rep: digitSoftmaxSummary.baseRateReport },
                              ].map((row) => (
                                <tr key={row.name}>
                                  <td className="px-4 py-2 font-sans font-medium text-slate-900">{row.name}</td>
                                  <td className="px-3 py-2 text-right font-semibold text-slate-900">
                                    {row.rep.logLoss.toFixed(5)}
                                  </td>
                                  <td className="px-3 py-2 text-right">{row.rep.brierScore.toFixed(5)}</td>
                                  <td className="px-3 py-2 text-right">{(row.rep.ece * 100).toFixed(2)}%</td>
                                  <td className="px-3 py-2 text-right">
                                    {row.rep.nWins}/{row.rep.nTrades}
                                  </td>
                                  <td className="px-3 py-2 text-right">
                                    {row.rep.nTrades > 0
                                      ? `${(row.rep.hitRate * 100).toFixed(2)}% [${(row.rep.hitRateCiLow * 100).toFixed(1)}%, ${(row.rep.hitRateCiHigh * 100).toFixed(1)}%]`
                                      : '—'}
                                  </td>
                                  <td className="px-4 py-2 text-right">
                                    {row.rep.nTrades > 0 ? row.rep.pValueVsBase.toFixed(4) : '—'}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    </div>
                  )}

                  {/* Per-Symbol Statistical Data Diagnostics */}
                  <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h3 className="text-sm font-semibold text-slate-900">
                          Per-Symbol Data Diagnostics ({wfSummary.diagnostics.symbol} · n={wfSummary.diagnostics.nTicks} ticks)
                        </h3>
                        <p className="text-xs text-slate-500 mt-0.5">
                          Pearson uniformity test vs 10% discrete uniform, lag 1–5 autocorrelation + Ljung-Box Q(5), and 10x10 digit transition independence chi-square.
                        </p>
                      </div>
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-4 gap-4 text-xs border-t border-slate-200 pt-3 font-mono tabular-nums">
                      <div>
                        <div className="text-slate-500 font-sans">Uniformity Chi2 (df={wfSummary.diagnostics.uniformDf})</div>
                        <div className="font-semibold text-slate-900 mt-1">
                          chi2={wfSummary.diagnostics.uniformChi2.toFixed(3)} · p={wfSummary.diagnostics.uniformPValue.toFixed(4)}
                        </div>
                      </div>
                      <div>
                        <div className="text-slate-500 font-sans">Return Ljung-Box Q(5)</div>
                        <div className="font-semibold text-slate-900 mt-1">
                          Q={wfSummary.diagnostics.returnLjungBoxQ.toFixed(3)} · p={wfSummary.diagnostics.returnLjungBoxPValue.toFixed(4)}
                        </div>
                      </div>
                      <div>
                        <div className="text-slate-500 font-sans">Digit Ljung-Box Q(5)</div>
                        <div className="font-semibold text-slate-900 mt-1">
                          Q={wfSummary.diagnostics.digitLjungBoxQ.toFixed(3)} · p={wfSummary.diagnostics.digitLjungBoxPValue.toFixed(4)}
                        </div>
                      </div>
                      <div>
                        <div className="text-slate-500 font-sans">10x10 Transition Chi2 (df={wfSummary.diagnostics.transitionDf})</div>
                        <div className="font-semibold text-slate-900 mt-1">
                          chi2={wfSummary.diagnostics.transitionChi2.toFixed(3)} · p={wfSummary.diagnostics.transitionPValue.toFixed(4)}
                        </div>
                      </div>
                    </div>

                    <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs font-mono tabular-nums">
                      <div className="bg-slate-50 border border-slate-200 rounded p-3">
                        <div className="font-sans font-medium text-slate-700 mb-1.5">Digit Counts (0–9)</div>
                        <div className="grid grid-cols-5 gap-2">
                          {wfSummary.diagnostics.digitCounts.map((cnt, d) => (
                            <div key={d} className="flex justify-between bg-white border border-slate-200 rounded px-2 py-1">
                              <span className="text-slate-500">{d}:</span>
                              <span className="font-semibold text-slate-900">{cnt}</span>
                            </div>
                          ))}
                        </div>
                      </div>
                      <div className="bg-slate-50 border border-slate-200 rounded p-3 space-y-2">
                        <div>
                          <span className="font-sans font-medium text-slate-700">Return Autocorr (lags 1–5): </span>
                          <span className="text-slate-900">
                            {wfSummary.diagnostics.returnAutocorrLags.map((v, i) => `L${i + 1}:${v >= 0 ? '+' : ''}${v.toFixed(4)}`).join(' · ')}
                          </span>
                        </div>
                        <div>
                          <span className="font-sans font-medium text-slate-700">Digit Autocorr (lags 1–5): </span>
                          <span className="text-slate-900">
                            {wfSummary.diagnostics.digitAutocorrLags.map((v, i) => `L${i + 1}:${v >= 0 ? '+' : ''}${v.toFixed(4)}`).join(' · ')}
                          </span>
                        </div>
                      </div>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                    <div className="bg-white border border-slate-200 rounded-lg p-5">
                      <WalkForwardChart folds={wfSummary.folds} />
                    </div>

                    <div className="bg-white border border-slate-200 rounded-lg p-5 overflow-x-auto">
                      <h3 className="text-sm font-semibold text-slate-900 mb-1">
                        Descriptive Edge Sensitivity (Non-Tuning Diagnostic)
                      </h3>
                      <p className="text-xs text-slate-500 mb-3">
                        Inspects trade count, Wilson 95% CI, and exact two-sided binomial p-values across edge thresholds; never used for parameter selection or bypassing the baseline gate.
                      </p>
                      <table className="w-full text-xs">
                        <thead className="bg-slate-50 border-y border-slate-200 text-slate-600">
                          <tr>
                            <th className="text-left font-medium px-2.5 py-2">Min Edge</th>
                            <th className="text-right font-medium px-2.5 py-2">Wins/Trades</th>
                            <th className="text-right font-medium px-2.5 py-2">Hit Rate (95% CI)</th>
                            <th className="text-right font-medium px-2.5 py-2">p vs Base</th>
                            <th className="text-right font-medium px-2.5 py-2">p vs BE</th>
                            <th className="text-right font-medium px-2.5 py-2">P&amp;L</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                          {wfSummary.thresholdSweep.map((r) => (
                            <tr key={r.minEdge}>
                              <td className="px-2.5 py-2 text-slate-900">+{(r.minEdge * 100).toFixed(1)}%</td>
                              <td className="px-2.5 py-2 text-right font-semibold">
                                {r.nWins}/{r.nTrades}
                              </td>
                              <td className="px-2.5 py-2 text-right">
                                {r.nTrades > 0
                                  ? `${(r.hitRate * 100).toFixed(1)}% [${(r.hitRateCiLow * 100).toFixed(1)}%, ${(r.hitRateCiHigh * 100).toFixed(1)}%]`
                                  : '—'}
                              </td>
                              <td className="px-2.5 py-2 text-right">
                                {r.nTrades > 0 ? r.pValueVsBase.toFixed(4) : '—'}
                              </td>
                              <td className="px-2.5 py-2 text-right">
                                {r.nTrades > 0 ? r.pValueVsBreakeven.toFixed(4) : '—'}
                              </td>
                              <td
                                className={`px-2.5 py-2 text-right ${
                                  r.realizedPnl >= 0 ? 'text-emerald-700' : 'text-rose-700'
                                }`}
                              >
                                {r.realizedPnl >= 0 ? '+' : ''}
                                {r.realizedPnl.toFixed(2)}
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
