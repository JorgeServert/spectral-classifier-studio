import React, { useEffect, useMemo, useRef, useState } from 'react'
import { ChevronDown, ChevronLeft, ChevronRight } from 'lucide-react'
import { classMap, useStore } from '../store'
import * as api from '../api'
import { Card, Field, InfoTip, NumberInput, Segmented, Select, Slider, Spinner, Switch, Tabs } from '../components/ui'
import Plot from '../components/Plot'
import { baseLayout, classColor, fmtSci, hexA, INK2, PALETTE, RAMAN_X } from '../theme'

const PRESETS = {
  raman: {
    label: 'Standard',
    title: 'Smoothing, ALS baseline removal and SNV normalisation: the default for Raman spectra',
    cfg: { despike: { enabled: false }, smooth: { enabled: true, window: 11, polyorder: 3 },
      baseline: { enabled: true, method: 'als', lam: 1e5, p: 0.01 }, normalize: { enabled: true, method: 'snv' },
      derivative: { enabled: false }, binning: { enabled: false } },
  },
  derivative: {
    label: 'Derivative',
    title: 'Cosmic-ray removal, smoothing, SNV and a 1st derivative instead of baseline removal',
    cfg: { despike: { enabled: true }, smooth: { enabled: true, window: 11, polyorder: 3 }, baseline: { enabled: false },
      normalize: { enabled: true, method: 'snv' }, derivative: { enabled: true, order: 1, window: 15, polyorder: 3 }, binning: { enabled: false } },
  },
  minimal: {
    label: 'Raw',
    title: 'No processing at all',
    cfg: { despike: { enabled: false }, smooth: { enabled: false }, baseline: { enabled: false }, normalize: { enabled: false },
      derivative: { enabled: false }, binning: { enabled: false } },
  },
}

/** Which preset matches the current settings (null = custom). */
function activePreset(cfg) {
  const same = (want, have) => Object.entries(want).every(([k, v]) => have?.[k] === v)
  return Object.keys(PRESETS).find((k) => Object.entries(PRESETS[k].cfg).every(([step, want]) => same(want, cfg[step]))) || null
}

const NORM_SHORT = { snv: 'SNV', vector: 'Vector', area: 'Area', max: 'Maximum', minmax: 'Min–max', peak: 'Reference peak' }

/** One pipeline step: switch + name + a summary of its settings; click to open its controls. */
function StepRow({ title, help, summary, enabled, onToggle, open, onOpen, children }) {
  const expandable = enabled && !!children
  return (
    <div className={`pstep ${enabled ? 'on' : ''} ${open && expandable ? 'open' : ''}`}>
      <div className="pstep-head">
        <Switch checked={enabled} onChange={onToggle} />
        <button type="button" className="pstep-main" onClick={() => (expandable ? onOpen() : onToggle(true))} aria-expanded={expandable ? open : undefined}>
          <span className="pstep-title">{title}</span>
          <span className="pstep-sum">{enabled ? summary : 'off'}</span>
        </button>
        <InfoTip text={help} />
        {expandable && (
          <button type="button" className="icon-btn pstep-chev" onClick={onOpen} aria-label={open ? `Hide ${title} settings` : `Show ${title} settings`}>
            <ChevronDown size={15} />
          </button>
        )}
      </div>
      {open && expandable && <div className="pstep-body">{children}</div>}
    </div>
  )
}

export default function PreprocessStep() {
  const cfg = useStore((s) => s.prepConfig)
  const prep = useStore((s) => s.prep)
  const dataset = useStore((s) => s.dataset)
  const selection = useStore((s) => s.selection)
  const fail = useStore((s) => s.fail)
  const [loading, setLoading] = useState(false)
  const [previewId, setPreviewId] = useState(null)
  const [view, setView] = useState('means')
  const [tab, setTab] = useState('one')
  const [open, setOpen] = useState(null)
  const reqId = useRef(0)
  const cmap = useMemo(() => classMap(dataset.summary.classes || []), [dataset.summary.classes])

  const setCfg = (patch) => useStore.setState((s) => {
    const next = JSON.parse(JSON.stringify(s.prepConfig))
    for (const [k, v] of Object.entries(patch)) next[k] = { ...next[k], ...v }
    return { prepConfig: next }
  })
  const upd = (step) => (patch) => setCfg({ [step]: patch })
  const toggle = (step, extra = {}) => (v) => { upd(step)({ enabled: v, ...extra }); setOpen(v ? step : null) }
  const row = (step) => ({ enabled: cfg[step].enabled, open: open === step, onOpen: () => setOpen(open === step ? null : step), onToggle: toggle(step) })

  // initial preview spectrum: first selected, else first spectrum
  useEffect(() => {
    if (!previewId || !dataset.spectra.find((s) => s.id === previewId)) {
      const first = [...selection][0] || dataset.spectra[0]?.id
      setPreviewId(first || null)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dataset.spectra])

  const cfgKey = JSON.stringify(cfg)
  useEffect(() => {
    if (!cfg || !previewId) return
    const id = ++reqId.current
    setLoading(true)
    const t = setTimeout(() => {
      api.send('/preprocess', { config: cfg, preview_id: previewId })
        .then((r) => { if (id === reqId.current) useStore.setState({ prep: r }) })
        .catch((e) => id === reqId.current && fail(e))
        .finally(() => id === reqId.current && setLoading(false))
    }, 300)
    return () => clearTimeout(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cfgKey, previewId])

  if (!cfg) return <Spinner />
  const range = prep?.raw_range || [dataset.spectra[0]?.x_min ?? 0, dataset.spectra[0]?.x_max ?? 4000]
  const idx = dataset.spectra.findIndex((s) => s.id === previewId)
  const step = (d) => {
    const n = dataset.spectra.length
    setPreviewId(dataset.spectra[(idx + d + n) % n].id)
  }

  // ---------- plots
  const pv = prep?.preview
  const previewData = pv ? [
    { x: pv.raw_axis, y: pv.raw, type: 'scattergl', mode: 'lines', name: 'Raw', line: { color: '#9c9c9c', width: 1.2 }, xaxis: 'x', yaxis: 'y' },
    pv.baseline && { x: pv.raw_axis, y: pv.before_baseline, type: 'scattergl', mode: 'lines', name: 'Before baseline removal', line: { color: PALETTE[0], width: 1.2 }, xaxis: 'x', yaxis: 'y' },
    pv.baseline && { x: pv.raw_axis, y: pv.baseline, type: 'scattergl', mode: 'lines', name: 'Baseline', line: { color: PALETTE[1], width: 2 }, xaxis: 'x', yaxis: 'y' },
    { x: pv.axis, y: pv.processed, type: 'scattergl', mode: 'lines', name: 'Result', line: { color: '#1f3a5f', width: 1.4 }, xaxis: 'x2', yaxis: 'y2' },
  ].filter(Boolean) : []
  const previewLayout = baseLayout({
    height: 420, margin: { l: 60, r: 16, t: 28, b: 48 },
    xaxis: { matches: 'x2', showticklabels: false, anchor: 'y' },
    yaxis: { title: { text: 'Before' }, domain: [0.55, 1] },
    xaxis2: { anchor: 'y2', title: { text: RAMAN_X }, gridcolor: '#e7e7e7', linecolor: '#c2c2c2', showline: true, tickfont: { color: INK2, size: 11 }, automargin: true },
    yaxis2: { title: { text: 'After', font: { color: INK2, size: 12 } }, domain: [0, 0.45], gridcolor: '#e7e7e7', linecolor: '#c2c2c2', zerolinecolor: '#e7e7e7', showline: true, tickfont: { color: INK2, size: 11 }, automargin: true },
    hovermode: 'x unified',
  })

  let allData = []
  if (prep && view === 'means') {
    prep.class_stats.forEach((c) => {
      const col = c.class_id ? classColor(c.color) : '#9c9c9c'
      const lo = c.mean.map((m, i) => m - c.std[i])
      const hi = c.mean.map((m, i) => m + c.std[i])
      allData.push({ x: [...prep.axis, ...[...prep.axis].reverse()], y: [...hi, ...lo.reverse()], fill: 'toself', type: 'scatter',
        fillcolor: hexA(col.startsWith('#') ? col : '#9c9c9c', 0.14), line: { width: 0 }, hoverinfo: 'skip', showlegend: false, legendgroup: c.name })
      allData.push({ x: prep.axis, y: c.mean, type: 'scatter', mode: 'lines', name: `${c.name} (n=${c.n})`, legendgroup: c.name,
        line: { color: col, width: 2 }, hovertemplate: `${c.name}: %{y:.3g}<extra></extra>` })
    })
  } else if (prep) {
    const seen = new Set()
    prep.overlay.y.forEach((y, i) => {
      const cid = prep.overlay.class_ids[i]
      const c = cmap[cid]
      const key = cid || 'none'
      allData.push({ x: prep.overlay.x, y, type: 'scattergl', mode: 'lines', name: c ? c.name : 'Unassigned', legendgroup: key,
        showlegend: !seen.has(key), line: { color: classColor(c?.color ?? -1), width: 1 }, opacity: 0.45,
        hovertemplate: `${dataset.spectra.find((s) => s.id === prep.overlay.ids[i])?.name || ''}<extra></extra>` })
      seen.add(key)
    })
  }

  const preset = activePreset(cfg)
  const b = cfg.baseline
  return (
    <div className="split">
      <aside className="panel">
        <Card title="Recipe">
          <Segmented full size="sm" value={preset || 'custom'} onChange={(k) => { if (PRESETS[k]) { setCfg(PRESETS[k].cfg); setOpen(null) } }}
            options={[...Object.entries(PRESETS).map(([k, p]) => ({ value: k, label: p.label, title: p.title })), { value: 'custom', label: 'Custom', disabled: !!preset, title: 'Change any step below to make your own recipe' }]} />
          <p className="muted small">The steps run from top to bottom. Click a step to adjust it.</p>
          <div className="pstep-list">
            <StepRow title="Crop range" {...row('crop')} onToggle={toggle('crop', { min: cfg.crop.min ?? Math.round(range[0]), max: cfg.crop.max ?? Math.round(range[1]) })}
              summary={`${cfg.crop.min ?? '…'}–${cfg.crop.max ?? '…'} cm⁻¹`}
              help="Keep only the informative region, e.g. the fingerprint region 600–1800 cm⁻¹.">
              <div className="row gap">
                <Field label="From"><NumberInput value={cfg.crop.min} onChange={(v) => upd('crop')({ min: v })} min={range[0]} max={range[1]} /></Field>
                <Field label="To"><NumberInput value={cfg.crop.max} onChange={(v) => upd('crop')({ max: v })} min={range[0]} max={range[1]} /></Field>
                <span className="muted small">cm⁻¹ (data: {range[0].toFixed(0)}–{range[1].toFixed(0)})</span>
              </div>
            </StepRow>
            <StepRow title="Cosmic-ray removal" {...row('despike')} summary={`threshold ${cfg.despike.threshold}`}
              help="Removes sharp single-pixel spikes caused by cosmic rays (Whitaker–Hayes).">
              <Slider label="Spike threshold (z-score)" value={cfg.despike.threshold} min={3} max={20} step={0.5}
                onChange={(v) => upd('despike')({ threshold: v })} help="Lower = more aggressive removal. 6–8 is typical." />
            </StepRow>
            <StepRow title="Smoothing" {...row('smooth')} summary={`${cfg.smooth.window} points, order ${cfg.smooth.polyorder}`}
              help="Savitzky–Golay filter: reduces noise while keeping peak shapes.">
              <Slider label="Window (points)" value={cfg.smooth.window} min={3} max={51} step={2} onChange={(v) => upd('smooth')({ window: v })}
                help="Wider windows smooth more but can flatten narrow peaks." />
              <Slider label="Polynomial order" value={cfg.smooth.polyorder} min={1} max={5} step={1} onChange={(v) => upd('smooth')({ polyorder: v })} />
            </StepRow>
            <StepRow title="Baseline removal" {...row('baseline')}
              summary={b.method === 'als' ? `ALS, λ ${fmtSci(b.lam)}` : b.method === 'modpoly' ? `Polynomial, degree ${b.degree}` : 'Rubberband'}
              help="Removes the broad fluorescence background under the Raman peaks.">
              <Segmented full size="sm" value={b.method} onChange={(v) => upd('baseline')({ method: v })}
                options={[{ value: 'als', label: 'ALS' }, { value: 'modpoly', label: 'Polynomial' }, { value: 'rubberband', label: 'Rubberband' }]} />
              {b.method === 'als' && (<>
                <Slider label="Smoothness λ" log value={b.lam} min={1e2} max={1e9} onChange={(v) => upd('baseline')({ lam: v })}
                  help="Higher λ = stiffer, smoother baseline. 1e4–1e7 is typical for Raman." />
                <Slider label="Asymmetry p" log value={b.p} min={0.001} max={0.1} onChange={(v) => upd('baseline')({ p: v })}
                  help="Smaller p pushes the baseline further below the peaks." />
              </>)}
              {b.method === 'modpoly' && (
                <Slider label="Polynomial degree" value={b.degree} min={1} max={10} onChange={(v) => upd('baseline')({ degree: v })}
                  help="Iteratively fitted polynomial (Lieber & Mahadevan-Jansen). 3–6 is typical." />
              )}
              {b.method === 'rubberband' && <p className="muted small">Stretches a “rubber band” under the spectrum (lower convex hull). No settings needed.</p>}
            </StepRow>
            <StepRow title="Normalisation" {...row('normalize')}
              summary={cfg.normalize.method === 'peak' ? `peak at ${cfg.normalize.peak ?? '…'} cm⁻¹` : NORM_SHORT[cfg.normalize.method]}
              help="Removes intensity differences caused by laser power, focus or concentration.">
              <Select value={cfg.normalize.method} onChange={(v) => upd('normalize')({ method: v })} options={[
                { value: 'snv', label: 'SNV (standard normal variate)' }, { value: 'vector', label: 'Vector (unit L2 norm)' },
                { value: 'area', label: 'Area under curve' }, { value: 'max', label: 'Maximum intensity' },
                { value: 'minmax', label: 'Min–max (0–1)' }, { value: 'peak', label: 'Reference peak' }]} />
              {cfg.normalize.method === 'peak' && (
                <Field label="Peak position (cm⁻¹)" help="e.g. 1003 (phenylalanine) or 1450 (CH₂ bending)">
                  <NumberInput value={cfg.normalize.peak} onChange={(v) => upd('normalize')({ peak: v })} placeholder="1003" />
                </Field>
              )}
            </StepRow>
            <StepRow title="Derivative" {...row('derivative')} summary={`${cfg.derivative.order === 2 ? '2nd' : '1st'} order, ${cfg.derivative.window} points`}
              help="Savitzky–Golay derivative: removes leftover baseline and sharpens overlapping bands.">
              <Segmented size="sm" value={cfg.derivative.order} onChange={(v) => upd('derivative')({ order: v })}
                options={[{ value: 1, label: '1st derivative' }, { value: 2, label: '2nd derivative' }]} />
              <Slider label="Window (points)" value={cfg.derivative.window} min={5} max={51} step={2} onChange={(v) => upd('derivative')({ window: v })} />
            </StepRow>
            <StepRow title="Binning" {...row('binning')} summary={`${cfg.binning.factor} points per bin`}
              help="Averages neighbouring points to reduce the number of features.">
              <Slider label="Bin size (points)" value={cfg.binning.factor} min={2} max={10} onChange={(v) => upd('binning')({ factor: v })} />
            </StepRow>
          </div>
        </Card>
      </aside>

      <Card pad={false} className="result-card">
        <div className="card-tabs row space-between">
          <Tabs value={tab} onChange={setTab} tabs={[{ key: 'one', label: 'Before / after' }, { key: 'all', label: 'All spectra' }]} />
          <div className="row gap-sm tab-actions">
            {loading && <Spinner />}
            {tab === 'one' ? (<>
              <button className="icon-btn" onClick={() => step(-1)} aria-label="Previous spectrum"><ChevronLeft size={16} /></button>
              <select className="input select" style={{ width: 200 }} value={previewId || ''} onChange={(e) => setPreviewId(e.target.value)} aria-label="Spectrum to preview">
                {dataset.spectra.slice(0, 2000).map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
              </select>
              <button className="icon-btn" onClick={() => step(1)} aria-label="Next spectrum"><ChevronRight size={16} /></button>
            </>) : (
              <Segmented size="sm" value={view} onChange={setView} options={[{ value: 'means', label: 'Class means ± SD' }, { value: 'all', label: 'Every spectrum' }]} />
            )}
          </div>
        </div>
        <div className="card-body">
          {tab === 'one' && (pv ? <Plot data={previewData} layout={previewLayout} height={470} /> : <Spinner label="Processing…" />)}
          {tab === 'all' && (prep ? (<>
            <p className="muted small">{prep.n_spectra} spectra · {prep.n_points} points each after preprocessing</p>
            <Plot data={allData} height={440} layout={baseLayout({ xaxis: { title: { text: RAMAN_X } }, yaxis: { title: { text: 'Processed intensity' } }, hovermode: view === 'means' ? 'x unified' : 'closest' })} />
          </>) : <Spinner label="Processing…" />)}
        </div>
      </Card>
    </div>
  )
}
