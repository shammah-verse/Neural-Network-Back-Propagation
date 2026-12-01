import React, { useState } from 'react';
import { CheckCircle2, Copy, Check, Play, XCircle } from 'lucide-react';
import contractsPy from '../../deriv_quant_lab/contracts.py?raw';
import dataFeedPy from '../../deriv_quant_lab/data_feed.py?raw';
import featuresPy from '../../deriv_quant_lab/features.py?raw';
import modelPy from '../../deriv_quant_lab/model.py?raw';
import walkforwardPy from '../../deriv_quant_lab/backtest_and_walkforward.py?raw';
import liveEnginePy from '../../deriv_quant_lab/live_engine.py?raw';
import testsPy from '../../deriv_quant_lab/tests/test_quant_lab.py?raw';
import requirementsTxt from '../../deriv_quant_lab/requirements.txt?raw';
import { runQuantVerificationSuite, VerificationResult } from '../quant/verification';

const PYTHON_FILES = [
  { path: 'deriv_quant_lab/contracts.py', label: 'contracts.py', content: contractsPy },
  { path: 'deriv_quant_lab/data_feed.py', label: 'data_feed.py', content: dataFeedPy },
  { path: 'deriv_quant_lab/features.py', label: 'features.py', content: featuresPy },
  { path: 'deriv_quant_lab/model.py', label: 'model.py', content: modelPy },
  { path: 'deriv_quant_lab/backtest_and_walkforward.py', label: 'backtest_and_walkforward.py', content: walkforwardPy },
  { path: 'deriv_quant_lab/live_engine.py', label: 'live_engine.py', content: liveEnginePy },
  { path: 'deriv_quant_lab/tests/test_quant_lab.py', label: 'test_quant_lab.py', content: testsPy },
  { path: 'deriv_quant_lab/requirements.txt', label: 'requirements.txt', content: requirementsTxt },
];

export const PythonPackageView: React.FC = () => {
  const [selectedPath, setSelectedPath] = useState(PYTHON_FILES[0].path);
  const [copied, setCopied] = useState(false);
  const [testResults, setTestResults] = useState<VerificationResult[]>(() => runQuantVerificationSuite());

  const activeFile = PYTHON_FILES.find((f) => f.path === selectedPath) ?? PYTHON_FILES[0];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(activeFile.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Automated Mathematical Verification Suite
            </h2>
            <p className="text-sm text-slate-600 mt-0.5">
              Executes the TypeScript mirror of the Python verification tests in-browser: centered finite-difference gradients, causal feature invariance, and DP probability conservation.
            </p>
          </div>
          <button
            type="button"
            onClick={() => setTestResults(runQuantVerificationSuite())}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-slate-900 rounded-md hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
          >
            <Play className="w-3.5 h-3.5" />
            Re-run Verification
          </button>
        </div>

        <div className="divide-y divide-slate-200 border border-slate-200 rounded-md">
          {testResults.map((res) => (
            <div key={res.id} className="flex items-start justify-between gap-4 px-4 py-3 bg-white">
              <div className="flex items-start gap-3">
                {res.passed ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-600 mt-0.5 shrink-0" />
                ) : (
                  <XCircle className="w-4 h-4 text-rose-600 mt-0.5 shrink-0" />
                )}
                <div>
                  <div className="text-sm font-medium text-slate-900">{res.name}</div>
                  <div className="text-xs font-mono tabular-nums text-slate-600 mt-0.5">{res.detail}</div>
                </div>
              </div>
              <span
                className={`text-xs font-mono font-semibold whitespace-nowrap shrink-0 ${
                  res.passed ? 'text-emerald-700' : 'text-rose-700'
                }`}
              >
                {res.passed ? 'PASS' : 'FAIL'}
              </span>
            </div>
          ))}
        </div>
      </div>

      <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-4 px-5 py-3.5 border-b border-slate-200 bg-slate-50">
          <div className="flex flex-wrap items-center gap-1.5">
            {PYTHON_FILES.map((file) => (
              <button
                key={file.path}
                type="button"
                onClick={() => setSelectedPath(file.path)}
                className={`px-3 py-1.5 text-xs font-mono rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  selectedPath === file.path
                    ? 'bg-slate-900 text-white'
                    : 'text-slate-600 hover:bg-slate-200/70 hover:text-slate-900'
                }`}
              >
                {file.label}
              </button>
            ))}
          </div>
          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
          >
            {copied ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
            {copied ? 'Copied' : 'Copy Source'}
          </button>
        </div>

        <div className="px-5 py-2.5 border-b border-slate-200 text-xs font-mono text-slate-500 flex items-center justify-between">
          <span>{activeFile.path}</span>
          <span>{activeFile.content.split('\n').length} lines</span>
        </div>

        <pre className="p-5 overflow-x-auto text-xs font-mono leading-relaxed text-slate-800 bg-white max-h-[540px]">
          <code>{activeFile.content}</code>
        </pre>
      </div>
    </div>
  );
};
