import React, { useEffect, useMemo, useRef, useState } from 'react'
import { ArrowRight, Plus, Trash2 } from 'lucide-react'
import { classMap, useStore } from '../store'
import * as api from '../api'
import { Button, Callout, Card, ChoiceList, InfoTip, More, NumberInput, Segmented, Select, Slider, Spinner } from '../components/ui'
import Plot from '../components/Plot'
import { baseLayout, classColor, hexA, PALETTE, RAMAN_X, STATUS } from '../theme'

function runs(mask, axis) {
  // contiguous runs of true values -> [x0, x1]
  const out = []
  let start = null
  for (let i = 0; i <= mask.length; i++) {
    if (i < mask.length && mask[i]) { if (start === null) start = i }
    else if (start !== null) {
      const a = axis[start], b = axis[i - 1]
      const half = axis.length > 1 ? Math.abs(axis[1] - axis[0]) / 2 : 0.5
      out.push([Math.min(a, b) - half, Math.max(a, b) + half])
      start = null
    }
  }
  return out
}

export default function FeatureStep() {
  const meta = useStore((s) => s.meta)
  const cfg = useStore((s) => s.fsConfig)
  const fs = useStore((s) => s.fs)
  const dataset = useStore((s) => s.dataset)
  const fail = useStore((s) => s.fail)
  const [loading, setLoading] = useState(false)
  const [from, setFrom] = useState(null)
  const [to, setTo] = useState(null)
  const reqId = useRef(0)
  const classes = dataset.summary.classes || []
  const cmap = useMemo(() => classMap(classes), [classes])
  const nActive = classes.filter((c) => c.count > 0).length
  const methods = meta.feature_methods
  const m = methods.find((x) => x.key === cfg.method)
  const setCfg = (patch) => useStore.setState((s) => ({ fsConfig: { ...s.fsConfig, ...patch } }))
  // three plain-language groups; remember the last method picked inside each
  const groupOf = (key) => methods.find((x) => x.key === key)?.kind
  const lastIn = useRef({ project: 'pca', select: 'anova' })
  if (m.kind !== 'none') lastIn.current[m.kind] = m.key
  const inGroup = (kind) => methods.filter((x) => x.kind === kind)

  const key = JSON.stringify(cfg) + dataset.spectra.length
  useEffect(() => {
    if (m.supervised && nActive < 2) return
    const id = ++reqId.current
    setLoading(true)
    const t = setTimeout(() => {
      api.send('/features', { config: cfg })
        .then((r) => id === reqId.current && useStore.setState({ fs: r }))
        .catch((e) => id === reqId.current && fail(e))
        .finally(() => id === reqId.current && setLoading(false))
    }, 400)
    return () => clearTimeout(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])

  const nRegion = fs?.n_region ?? dataset.summary.n_points ?? 1000
  const addRegion = (a, b) => {
    if (a == null || b == null || a === b) return
    setCfg({ regions: [...(cfg.regions || []), [Math.min(a, b), Math.max(a, b)].map((v) => Math.round(v * 10) / 10)] })
    setFrom(null); setTo(null)
  }

  // ---------- plots
  const axis = fs?.axis || []
  const top = []
  const shapes = []
  if (fs) {
    fs.class_stats.forEach((c) => top.push({
      type: 'scattergl', mode: 'lines', x: axis, y: c.mean, name: c.name, line: { color: c.class_id ? classColor(c.color) : '#9c9c9c', width: 1.6 },
      hovertemplate: `${c.name}: %{y:.3g}<extra></extra>`,
    }))
    if (fs.kind === 'select') {
      runs(fs.selected, axis).forEach(([a, b]) => shapes.push({ type: 'rect', xref: 'x', yref: 'paper', x0: a, x1: b, y0: 0, y1: 1, fillcolor: hexA(PALETTE[0], 0.16), line: { width: 0 }, layer: 'below' }))
    }
    if (cfg.regions?.length) {
      runs(fs.region_mask.map((v) => !v), axis).forEach(([a, b]) => shapes.push({ type: 'rect', xref: 'x', yref: 'paper', x0: a, x1: b, y0: 0, y1: 1, fillcolor: 'rgba(25,25,25,0.06)', line: { width: 0 }, layer: 'below' }))
    }
  }
  const bottom = []
  let bottomTitle = 'Feature score'
  if (fs?.kind === 'select') {
    const sel = fs.selected
    bottom.push({ type: 'scattergl', mode: 'lines', x: axis, y: fs.scores, name: 'Score', line: { color: '#9c9c9c', width: 1.2 }, hovertemplate: '%{x:.1f} cm⁻¹: %{y:.3g}<extra></extra>' })
    bottom.push({ type: 'scattergl', mode: 'markers', x: axis.filter((_, i) => sel[i]), y: fs.scores.filter((_, i) => sel[i]), name: 'Selected', marker: { color: PALETTE[0], size: 6 }, hovertemplate: '%{x:.1f} cm⁻¹: %{y:.3g}<extra>selected</extra>' })
    bottomTitle = { anova: 'F-statistic', mi: 'Mutual information', vip: 'VIP score', rf: 'RF importance', rfe: 'RFE rank (higher = kept longer)', variance: 'Variance' }[fs.method] || 'Score'
  } else if (fs?.kind === 'project') {
    fs.loadings.slice(0, 3).forEach((l, k) => bottom.push({ type: 'scattergl', mode: 'lines', x: axis, y: l, name: `Component ${k + 1} (${(100 * fs.explained[k]).toFixed(1)}%)`, line: { color: PALETTE[k], width: 1.4 } }))
    bottomTitle = 'Loading'
  }

  const supervisedBlocked = m.supervised && nActive < 2
  const paramControl = (<>
    {m.param === 'k' && (
      <Slider label="Wavenumbers to keep" value={Math.min(cfg.k, nRegion)} min={1} max={Math.max(2, nRegion)} step={1}
        onChange={(v) => setCfg({ k: v })} help="Fewer features = simpler models and less over-fitting, but too few lose information. You can tune it in Classification." />
    )}
    {m.param === 'n_components' && (
      <Slider label="Components" value={cfg.n_components} min={1} max={40} onChange={(v) => setCfg({ n_components: v })}
        help="Number of components passed to the classifier. You can tune it in Classification." />
    )}
    {cfg.method === 'vip' && (
      <Slider label="PLS components for VIP" value={cfg.vip_components} min={1} max={15} onChange={(v) => setCfg({ vip_components: v })} />
    )}
  </>)
  const groups = [
    { value: 'none', label: 'Whole spectrum', tag: 'start here', desc: 'Use every wavenumber.' },
    { value: 'project', label: 'Compress into components', desc: 'Summarise each spectrum with a few numbers.',
      body: (<>
        <Segmented full size="sm" value={cfg.method} onChange={(v) => setCfg({ method: v })}
          options={inGroup('project').map((x) => ({ value: x.key, label: x.key === 'pca' ? 'PCA' : x.key === 'pls' ? 'PLS' : x.name }))} />
        {paramControl}
        <p className="muted small">{m.description}</p>
      </>) },
    { value: 'select', label: 'Keep the most informative wavenumbers', desc: 'Score each wavenumber and keep the best ones.',
      body: (<>
        <Select value={cfg.method} onChange={(v) => setCfg({ method: v })} options={inGroup('select').map((x) => ({ value: x.key, label: x.name }))} />
        {paramControl}
        <p className="muted small">{m.description}</p>
      </>) },
  ]
  const nReg = (cfg.regions || []).length
  return (
    <div className="split">
      <aside className="panel">
        <Card title="What should the models see?">
          <ChoiceList value={groupOf(cfg.method)} options={groups}
            onChange={(g) => setCfg({ method: g === 'none' ? 'none' : lastIn.current[g] })} />
          <More label="Limit to spectral regions" count={nReg || null} defaultOpen={nReg > 0}>
            <p className="muted small">{nReg ? 'Only these ranges are used:' : 'Optional. Drag across the top plot, or type a range:'}</p>
            <div className="regions">
              {(cfg.regions || []).map((r, i) => (
                <div key={i} className="region">
                  <span>{r[0]} – {r[1]} cm⁻¹</span>
                  <button className="icon-btn" onClick={() => setCfg({ regions: cfg.regions.filter((_, k) => k !== i) })} aria-label="Remove region"><Trash2 size={14} /></button>
                </div>
              ))}
            </div>
            <div className="row gap-sm">
              <NumberInput value={from} onChange={setFrom} placeholder="from" width={80} />
              <NumberInput value={to} onChange={setTo} placeholder="to" width={80} />
              <Button size="sm" icon={Plus} onClick={() => addRegion(from, to)} disabled={from == null || to == null}>Add</Button>
            </div>
            {nReg > 0 && <Button size="sm" variant="ghost" onClick={() => setCfg({ regions: [] })}>Use the full range again</Button>}
          </More>
        </Card>
      </aside>
      <div className="stack">
        {supervisedBlocked && <Callout kind="warning">This method uses the class labels: assign spectra to at least two classes first.</Callout>}
        {fs && (
          <div className="summary-line">
            <span><b>{fs.n_total}</b> wavenumbers{nReg ? <> → <b>{fs.n_region}</b> in your regions</> : null}</span>
            <ArrowRight size={15} />
            <span className="summary-strong"><b>{fs.n_features}</b> {fs.kind === 'project' ? 'components' : 'features'} for the models</span>
            <span className="muted">
              {fs.kind === 'project' ? `${(100 * fs.explained.reduce((a, b) => a + b, 0)).toFixed(0)}% of the variance kept` : fs.n_features < fs.n_total ? `${(100 * (1 - fs.n_features / fs.n_total)).toFixed(0)}% fewer` : 'nothing removed'}
            </span>
            {m.supervised && <InfoTip text="This method uses the class labels. In Classification it is re-fitted inside every training fold, so test spectra never influence which features are chosen. The view here is fitted on all labelled data for illustration." />}
          </div>
        )}
        <Card title="Mean spectra" actions={loading && <Spinner />}
          subtitle={fs?.kind === 'select' ? 'Blue bands = wavenumbers kept · grey = outside your regions · drag to add a region' : 'Drag across the plot to limit the analysis to a region'}>
          {fs ? (
            <Plot height={300} data={top} onSelected={(e) => e?.range?.x && addRegion(e.range.x[0], e.range.x[1])}
              layout={baseLayout({ dragmode: 'select', selectdirection: 'h', shapes, xaxis: { title: { text: RAMAN_X } }, yaxis: { title: { text: 'Mean intensity' } }, hovermode: 'x unified' })} />
          ) : !supervisedBlocked && <Spinner label="Computing…" />}
        </Card>
        {fs && fs.kind !== 'none' && (
          <Card title={fs.kind === 'project' ? 'What each component looks at' : 'Score of each wavenumber'}
            subtitle={fs.kind === 'project' ? 'Component loadings: how much each wavenumber contributes' : 'Higher = more useful for telling the classes apart; blue dots are kept'}>
            <Plot height={260} data={bottom} layout={baseLayout({
              xaxis: { title: { text: RAMAN_X } }, yaxis: { title: { text: bottomTitle } }, hovermode: 'closest',
              shapes: fs.threshold ? [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: fs.threshold, y1: fs.threshold, line: { color: STATUS.critical, width: 1.2 } }] : [],
            })} />
          </Card>
        )}
      </div>
    </div>
  )
}
