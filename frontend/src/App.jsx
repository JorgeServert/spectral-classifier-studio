import React, { useEffect } from 'react'
import {
  ArrowLeft, ArrowRight, Brain, Check, CheckCircle2, Database, FileText, Filter, Info, Loader2, MousePointer2,
  PlugZap, Power, RotateCcw, ScatterChart, SlidersHorizontal, X, XCircle,
} from 'lucide-react'
import { APP_NAME, STEPS, useStore } from './store'
import DataStep from './steps/DataStep'
import PreprocessStep from './steps/PreprocessStep'
import ExploreStep from './steps/ExploreStep'
import FeatureStep from './steps/FeatureStep'
import ClassifyStep from './steps/ClassifyStep'
import ReportStep from './steps/ReportStep'
import { Button, Empty, Modal } from './components/ui'


const ICONS = { data: Database, preprocess: SlidersHorizontal, explore: ScatterChart, features: Filter, classify: Brain, report: FileText }
const VIEWS = { data: DataStep, preprocess: PreprocessStep, explore: ExploreStep, features: FeatureStep, classify: ClassifyStep, report: ReportStep }

function useStepStatus() {
  const s = useStore()
  const classes = s.dataset.summary.classes || []
  const active = classes.filter((c) => c.count > 0).length
  return {
    data: s.dataset.summary.n_spectra > 0 && active >= 2,
    preprocess: !!s.prep,
    explore: !!s.explore,
    features: !!s.fs,
    classify: s.runs.length > 0,
    report: false,
  }
}

export function Logo({ size = 30 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <rect width="32" height="32" rx="8" fill="#ffffff" fillOpacity="0.1" />
      <path d="M4 22 L9 20 L12 8 L15 21 L18 16 L21 19 L24 11 L28 20" stroke="#ffffff" strokeWidth="2.2" fill="none" strokeLinejoin="round" strokeLinecap="round" />
    </svg>
  )
}

function Sidebar() {
  const step = useStore((s) => s.step)
  const setStep = useStore((s) => s.setStep)
  const resetAll = useStore((s) => s.resetAll)
  const ask = useStore((s) => s.ask)
  const n = useStore((s) => s.dataset.summary.n_spectra)
  const appMode = useStore((s) => s.meta?.app_mode)
  const quitApp = useStore((s) => s.quitApp)
  const status = useStepStatus()
  return (
    <aside className="sidebar">
      <div className="brand">
        <Logo />
        <div>
          <span className="brand-top">Miyan's Lab</span>
          <strong>Spectral Classifier</strong>
          <span>Studio</span>
        </div>
      </div>
      <nav className="stepper">
        {STEPS.map((st, i) => {
          const Icon = ICONS[st.key]
          const done = status[st.key]
          return (
            <button key={st.key} className={`step ${step === st.key ? 'active' : ''} ${done ? 'done' : ''}`}
              onClick={() => setStep(st.key)}>
              <span className="step-num">{done && step !== st.key ? <Check size={14} /> : i + 1}</span>
              <span className="step-text">
                <span className="step-label">{st.label}</span>
                <span className="step-desc">{st.desc}</span>
              </span>
              <Icon size={15} className="step-icon" aria-hidden="true" />
            </button>
          )
        })}
      </nav>
      <div className="sidebar-foot">
        {n > 0 && (
          <button className="ghost-link" onClick={async () => { if (await ask('Remove all spectra, classes and model runs?', { okLabel: 'Start over', danger: true })) resetAll() }}>
            <RotateCcw size={13} /> Start over
          </button>
        )}
        {appMode && (
          <button className="ghost-link" onClick={quitApp}><Power size={13} /> Quit app</button>
        )}
        <p>Local analysis — your data stays on this computer.</p>
      </div>
    </aside>
  )
}

function TopBar() {
  const step = useStore((s) => s.step)
  const summary = useStore((s) => s.dataset.summary)
  const selection = useStore((s) => s.selection)
  const clearSelection = useStore((s) => s.clearSelection)
  const meta = STEPS.find((s) => s.key === step)
  const active = (summary.classes || []).filter((c) => c.count > 0).length
  return (
    <header className="topbar">
      <div>
        <h1>{meta.label}</h1>
        <p>{meta.hint}</p>
      </div>
      <div className="topbar-chips">
        {summary.n_spectra > 0 && (
          <span className="chip" title={summary.n_points ? `${summary.n_points} points per spectrum` : 'Dataset'}>
            <Database size={13} /> {summary.n_spectra} spectra · {active} classes

          </span>
        )}
        {selection.size > 0 && (
          <span className="chip chip-sel" title="Selected spectra: highlighted in every plot and usable as the report scope">
            <MousePointer2 size={13} /> {selection.size} selected
            <button onClick={clearSelection} aria-label="Clear selection"><X size={12} /></button>
          </span>
        )}
      </div>
    </header>
  )
}

function StepNav() {
  const step = useStore((s) => s.step)
  const setStep = useStore((s) => s.setStep)
  const i = STEPS.findIndex((s) => s.key === step)
  const prev = STEPS[i - 1]
  const next = STEPS[i + 1]
  return (
    <footer className="stepnav">
      {prev ? <Button icon={ArrowLeft} onClick={() => setStep(prev.key)}>{prev.short}</Button> : <span />}
      <div className="stepnav-dots">
        {STEPS.map((s, k) => <span key={s.key} className={k === i ? 'on' : ''} />)}
      </div>
      {next ? (
        <Button variant="primary" onClick={() => setStep(next.key)}>
          Next: {next.short} <ArrowRight size={15} />
        </Button>
      ) : <span />}
    </footer>
  )
}

function ConnectionBanner() {
  const connection = useStore((s) => s.connection)
  if (connection === 'online') return null
  if (connection === 'connecting') {
    return <div className="conn-banner conn-wait"><Loader2 size={16} className="spin" /> Connecting to the analysis engine…</div>
  }
  return (
    <div className="conn-banner conn-off" role="alert">
      <PlugZap size={18} />
      <div>
        <strong>The analysis engine is not running.</strong>
        <span>Open <b>{APP_NAME}</b> (the app in the project folder) to start it. This page reconnects by itself as soon as it is up.</span>
      </div>
      <Loader2 size={16} className="spin muted" />
    </div>
  )
}

function ClosedScreen() {
  return (
    <div className="closed-screen">
      <div className="closed-logo"><Logo size={56} /></div>
      <h1>{APP_NAME} is closed</h1>
      <p>You can close this browser tab. To use it again, open the app from its folder.</p>
    </div>
  )
}

function ConfirmDialog() {
  const c = useStore((s) => s.confirmState)
  const answer = useStore((s) => s.answer)
  if (!c) return null
  return (
    <Modal title={c.title} onClose={() => answer(false)} width={440}
      footer={<>
        <Button onClick={() => answer(false)}>Cancel</Button>
        <Button variant={c.danger ? 'danger' : 'primary'} autoFocus onClick={() => answer(true)}>{c.okLabel}</Button>
      </>}>
      <p>{c.message}</p>
    </Modal>
  )
}

function Toasts() {
  const toasts = useStore((s) => s.toasts)
  return (
    <div className="toasts" aria-live="polite">
      {toasts.map((t) => {
        const Icon = t.kind === 'error' ? XCircle : t.kind === 'success' ? CheckCircle2 : Info
        return <div key={t.id} className={`toast toast-${t.kind}`}><Icon size={16} /><span>{t.msg}</span></div>
      })}
    </div>
  )
}

export default function App() {
  const init = useStore((s) => s.init)
  const step = useStore((s) => s.step)
  const meta = useStore((s) => s.meta)
  const n = useStore((s) => s.dataset.summary.n_spectra)
  const setStep = useStore((s) => s.setStep)
  const closed = useStore((s) => s.closed)
  useEffect(() => { init() }, [init])
  useEffect(() => { document.title = APP_NAME }, [])
  const View = VIEWS[step]
  const needsData = step !== 'data' && n === 0
  if (closed) return <ClosedScreen />
  return (
    <div className="app">
      <Sidebar />
      <main className="main">
        <TopBar />
        <div className="content" key={step}>
          <ConnectionBanner />
          {!meta && step !== 'data' ? (
            <Empty icon={PlugZap} title="Waiting for the analysis engine…">This step needs the analysis engine. Open <b>{APP_NAME}</b> from the project folder; this page connects automatically.</Empty>
          ) : needsData ? (
            <Empty icon={Database} title="No spectra loaded yet"
              action={<Button variant="primary" onClick={() => setStep('data')}>Go to Data & classes</Button>}>
              Upload your spectra (or load the demo dataset) to start.
            </Empty>
          ) : (
            <View />
          )}
        </div>
        <StepNav />
      </main>
      <Toasts />
      <ConfirmDialog />
    </div>
  )
}
