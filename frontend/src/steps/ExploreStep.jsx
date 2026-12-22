import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Lasso, Play, Trash2 } from 'lucide-react'
import { classMap, useStore } from '../store'
import * as api from '../api'
import { Button, Callout, Card, ChoiceList, Field, InfoTip, More, Segmented, Select, Slider, Spinner, Tabs } from '../components/ui'
import Plot from '../components/Plot'
import { baseLayout, classColor, classSymbol, ellipse, INK, PALETTE, RAMAN_X, STATUS } from '../theme'

const METHODS = [
  { value: 'pca', label: 'PCA', tag: 'start here', short: 'Overview of the main differences. Ignores the class labels.', desc: 'Principal Component Analysis — unsupervised. Finds the directions of largest variance; classes are only used for colouring. The honest first look at your data.' },
  { value: 'plsda', label: 'PLS-DA', short: 'Looks for directions that separate your classes.', desc: 'Partial Least Squares Discriminant Analysis — supervised. Finds latent variables that separate the labelled classes. Separation here can be optimistic: always validate in Classification.' },
  { value: 'lda', label: 'PCA-LDA', short: 'Maximises the separation between classes.', desc: 'PCA followed by Linear Discriminant Analysis — supervised. Maximises between-class vs within-class variance. At most (classes − 1) discriminant axes.' },
  { value: 'tsne', label: 't-SNE', short: 'Non-linear map that keeps similar spectra together.', desc: 't-distributed Stochastic Neighbour Embedding — unsupervised, non-linear. Preserves local neighbourhoods; distances between clusters are not meaningful.' },
]
const SCALINGS = [
  { value: 'mean', label: 'Mean-centring' }, { value: 'autoscale', label: 'Autoscaling (unit variance)' },
  { value: 'pareto', label: 'Pareto scaling' }, { value: 'none', label: 'None' },
]

const NO_EXTRA = {}

export function useClassTraces(ids, classIds, cmap, xs, ys, { selection, zs, gl, names, extra = NO_EXTRA }) {
  return useMemo(() => {
    const groups = new Map()
    ids.forEach((id, i) => {
      const cid = classIds[i] && cmap[classIds[i]] ? classIds[i] : null
      if (!groups.has(cid)) groups.set(cid, [])
      groups.get(cid).push(i)
    })
    const order = [...groups.keys()].sort((a, b) => (a === null) - (b === null) || (cmap[a]?.color ?? 0) - (cmap[b]?.color ?? 0))
    return order.map((cid) => {
      const idx = groups.get(cid)
      const c = cmap[cid]
      const sel = selection.size ? idx.map((i, k) => (selection.has(ids[i]) ? k : -1)).filter((k) => k >= 0) : undefined
      const t = {
        type: zs ? 'scatter3d' : gl ? 'scattergl' : 'scatter', mode: 'markers', name: c ? c.name : 'Unassigned',
        legendgroup: cid || 'none', x: idx.map((i) => xs[i]), y: idx.map((i) => ys[i]), customdata: idx.map((i) => ids[i]),
        text: idx.map((i) => names?.[i] ?? ''),
        marker: { color: classColor(c?.color ?? -1), symbol: classSymbol(c?.color ?? -1), size: zs ? 5 : 9, line: { color: '#ffffff', width: zs ? 0.5 : 1 }, opacity: c ? 0.9 : 0.6 },
        hovertemplate: `<b>%{text}</b><br>${c ? c.name : 'Unassigned'}<extra></extra>`,
        ...extra,
      }
      if (zs) t.z = idx.map((i) => zs[i])
      if (sel) {
        t.selectedpoints = sel
        t.selected = { marker: { opacity: 1, size: zs ? 7 : 11 } }
        t.unselected = { marker: { opacity: 0.18 } }
      }
      return t
    })
  }, [ids, classIds, cmap, xs, ys, zs, gl, names, selection, extra])
}

export function SelectionActions({ classes, onExclude }) {
  const selection = useStore((s) => s.selection)
  const assign = useStore((s) => s.assign)
  const clearSelection = useStore((s) => s.clearSelection)
  if (!selection.size) return (
    <p className="muted small sel-hint"><Lasso size={13} /> Drag around points to select them. Click a point to add or remove it; double-click to clear.</p>
  )
  return (
    <div className="selbar compact">
      <strong>{selection.size} selected</strong>
      <span className="muted">Assign to:</span>
      {classes.map((c) => (
        <button key={c.id} className="selbar-class" onClick={() => assign([...selection], c.id)}>
          <span className="swatch" style={{ background: classColor(c.color) }} />{c.name}
        </button>
      ))}
      <div className="toolbar-grow" />
      {onExclude && <Button size="sm" variant="danger-ghost" icon={Trash2} onClick={onExclude}>Exclude from dataset</Button>}
      <Button size="sm" onClick={clearSelection}>Clear</Button>
    </div>
  )
}

function SelectedSpectra({ cmap }) {
  const selection = useStore((s) => s.selection)
  const fail = useStore((s) => s.fail)
  const [series, setSeries] = useState([])
  const key = [...selection].slice(0, 80).join(',')
  useEffect(() => {
    if (!selection.size) { setSeries([]); return }
    api.send('/spectra/plot', { ids: [...selection].slice(0, 80), processed: true, max_points: 700 }).then((r) => setSeries(r.series)).catch(fail)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])
  if (!selection.size) return <p className="muted pad">Select points on the score plot to see their processed spectra here.</p>
  const seen = new Set()
  return (
    <Plot height={300} layout={baseLayout({ xaxis: { title: { text: RAMAN_X } }, yaxis: { title: { text: 'Processed intensity' } } })}
      data={series.map((s) => {
        const c = cmap[s.class_id]
        const k = s.class_id || 'none'
        const show = !seen.has(k); seen.add(k)
        return { type: 'scattergl', mode: 'lines', x: s.x, y: s.y, name: c ? c.name : 'Unassigned', legendgroup: k, showlegend: show,
          line: { color: classColor(c?.color ?? -1), width: 1.1 }, opacity: 0.8, hovertemplate: `${s.name}<extra></extra>` }
      })} />
  )
}

export default function ExploreStep() {
  const cfg = useStore((s) => s.exploreConfig)
  const ex = useStore((s) => s.explore)
  const dataset = useStore((s) => s.dataset)
  const selection = useStore((s) => s.selection)
  const setSelection = useStore((s) => s.setSelection)
  const toggleSelect = useStore((s) => s.toggleSelect)
  const clearSelection = useStore((s) => s.clearSelection)
  const deleteSpectra = useStore((s) => s.deleteSpectra)
  const fail = useStore((s) => s.fail)
  const [loading, setLoading] = useState(false)
  const [axes, setAxes] = useState({ x: 0, y: 1, z: 2 })
  const [three, setThree] = useState(false)
  const [ellipses, setEllipses] = useState(true)
  const [tab, setTab] = useState('variance')
  const reqId = useRef(0)

  const classes = dataset.summary.classes || []
  const activeClasses = classes.filter((c) => c.count > 0)
  const cmap = useMemo(() => classMap(classes), [classes])
  const setCfg = (patch) => useStore.setState((s) => ({ exploreConfig: { ...s.exploreConfig, ...patch } }))
  const supervised = cfg.method === 'plsda' || cfg.method === 'lda'
  const canSupervised = activeClasses.length >= 2
  const maxComp = cfg.method === 'lda' ? Math.max(1, activeClasses.length - 1) : 20

  const run = () => {
    if (supervised && !canSupervised) return
    const id = ++reqId.current
    setLoading(true)
    const body = {
      method: cfg.method, scaling: cfg.scaling, seed: 0,
      n_components: cfg.method === 'tsne' ? cfg.tsne_dims : Math.min(cfg.n_components, maxComp),
      perplexity: cfg.perplexity, params: { pca_components: cfg.pca_components },
    }
    api.send('/explore', body)
      .then((r) => { if (id === reqId.current) useStore.setState({ explore: r }) })
      .catch((e) => id === reqId.current && fail(e))
      .finally(() => id === reqId.current && setLoading(false))
  }
  const autoKey = JSON.stringify([cfg.method, cfg.n_components, cfg.scaling, cfg.pca_components, dataset.spectra.length])
  useEffect(() => {
    if (cfg.method === 'tsne') return
    const t = setTimeout(run, 250)
    return () => clearTimeout(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoKey])

  const nComp = ex?.scores?.[0]?.length || 0
  useEffect(() => {
    if (nComp) setAxes((a) => ({ x: Math.min(a.x, nComp - 1), y: Math.min(a.y, Math.max(0, nComp - 1)), z: Math.min(a.z, nComp - 1) }))
    if (nComp < 3) setThree(false)
  }, [nComp])

  const lab = ex?.axis_label?.trim() || 'PC'
  const compOpts = Array.from({ length: nComp }, (_, i) => ({ value: i, label: `${lab}${i + 1}${ex?.explained ? ` (${(100 * ex.explained[i]).toFixed(1)}%)` : ''}` }))
  const one = nComp === 1
  const xs = useMemo(() => ex ? ex.scores.map((s) => s[axes.x]) : [], [ex, axes.x])
  const ys = useMemo(() => {
    if (!ex) return []
    if (!one) return ex.scores.map((s) => s[axes.y])
    // 1-D (e.g. LDA with two classes): strip plot, one row per class
    const order = Object.fromEntries(activeClasses.map((c, k) => [c.id, k]))
    return ex.ids.map((id, i) => {
      const base = ex.class_ids[i] in order ? order[ex.class_ids[i]] : activeClasses.length
      const h = Math.sin(i * 12.9898) * 43758.5453
      return base + (h - Math.floor(h) - 0.5) * 0.5
    })
  }, [ex, axes.y, one, activeClasses])
  const zs = useMemo(() => (ex && three ? ex.scores.map((s) => s[axes.z]) : null), [ex, three, axes.z])
  const traces = useClassTraces(ex?.ids || [], ex?.class_ids || [], cmap, xs, ys,
    { selection, zs, gl: (ex?.ids.length || 0) > 1500, names: ex?.names })

  const ellipseTraces = useMemo(() => {
    if (!ex || three || one || !ellipses) return []
    return traces.filter((t) => t.name !== 'Unassigned').map((t) => {
      const e = ellipse(t.x, t.y)
      return e && { type: 'scatter', mode: 'lines', x: e.x, y: e.y, line: { color: t.marker.color, width: 1.5 }, hoverinfo: 'skip',
        showlegend: false, legendgroup: t.legendgroup }
    }).filter(Boolean)
  }, [traces, ex, three, one, ellipses])

  const axTitle = (i) => `${lab}${i + 1}${ex?.explained ? ` (${(100 * ex.explained[i]).toFixed(1)}%)` : ''}`
  const scoreLayout = three
    ? baseLayout({ height: 520, margin: { l: 0, r: 0, t: 10, b: 0 }, scene: {
        xaxis: { title: { text: axTitle(axes.x) }, gridcolor: '#e7e7e7' }, yaxis: { title: { text: axTitle(axes.y) }, gridcolor: '#e7e7e7' },
        zaxis: { title: { text: axTitle(axes.z) }, gridcolor: '#e7e7e7' } } })
    : baseLayout({
        dragmode: 'lasso', hovermode: 'closest', height: 520,
        xaxis: { title: { text: axTitle(axes.x) }, zeroline: true },
        yaxis: one ? { title: { text: '' }, tickvals: activeClasses.map((_, k) => k), ticktext: activeClasses.map((c) => c.name), zeroline: false }
          : { title: { text: axTitle(axes.y) }, zeroline: true, scaleanchor: undefined },
      })

  const onSelected = (e) => {
    if (!e || !e.points) return
    const ids = e.points.map((p) => p.customdata).filter(Boolean)
    if (ids.length) setSelection(ids)
  }

  // ---------- bottom tabs
  const tabs = [
    ex?.explained && { key: 'variance', label: 'Explained variance' },
    ex?.loadings && { key: 'loadings', label: 'Loadings' },
    ex?.vip && { key: 'vip', label: 'VIP scores' },
    ex?.t2 && { key: 'outliers', label: 'Outliers' },
    { key: 'spectra', label: 'Selected spectra', badge: selection.size || null },
  ].filter(Boolean)
  const curTab = tabs.find((t) => t.key === tab) ? tab : tabs[0]?.key

  let bottom = null
  if (ex && curTab === 'variance') {
    const ev = ex.explained.map((v) => 100 * v)
    let cum = 0
    const cumv = ev.map((v) => (cum += v))
    bottom = <Plot height={280} data={[
      { type: 'bar', x: ev.map((_, i) => `${lab}${i + 1}`), y: ev, name: 'Per component', marker: { color: PALETTE[0] }, hovertemplate: '%{x}: %{y:.1f}%<extra></extra>' },
      { type: 'scatter', mode: 'lines+markers', x: ev.map((_, i) => `${lab}${i + 1}`), y: cumv, name: 'Cumulative', line: { color: PALETTE[1], width: 2 }, marker: { size: 7 }, hovertemplate: 'Cumulative: %{y:.1f}%<extra></extra>' },
    ]} layout={baseLayout({ yaxis: { title: { text: cfg.method === 'lda' ? 'Discriminant ratio (%)' : 'Explained variance (%)' }, range: [0, 105] }, bargap: 0.45 })} />
  } else if (ex && curTab === 'loadings') {
    const comps = [...new Set([axes.x, one ? null : axes.y, three ? axes.z : null].filter((v) => v != null))]
    bottom = <Plot height={280} data={comps.map((k, j) => ({
      type: 'scattergl', mode: 'lines', x: ex.axis, y: ex.loadings[k], name: `${lab}${k + 1}`, line: { color: PALETTE[j], width: 1.6 },
    }))} layout={baseLayout({ xaxis: { title: { text: RAMAN_X } }, yaxis: { title: { text: 'Loading' }, zeroline: true, zerolinecolor: '#c2c2c2' }, hovermode: 'x unified' })} />
  } else if (ex && curTab === 'vip') {
    bottom = <Plot height={280} data={[
      { type: 'scattergl', mode: 'lines', x: ex.axis, y: ex.vip, name: 'VIP', line: { color: PALETTE[0], width: 1.6 }, hovertemplate: '%{x:.1f} cm⁻¹: VIP %{y:.2f}<extra></extra>' },
    ]} layout={baseLayout({ showlegend: false, xaxis: { title: { text: RAMAN_X } }, yaxis: { title: { text: 'VIP score' } },
      shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 1, y1: 1, line: { color: STATUS.critical, width: 1.2 } }],
      annotations: [{ xref: 'paper', x: 1, y: 1, text: 'VIP = 1', showarrow: false, xanchor: 'right', yanchor: 'bottom', font: { color: INK, size: 11 } }] })} />
  } else if (ex && curTab === 'outliers') {
    bottom = <OutlierPlot ex={ex} cmap={cmap} selection={selection} onSelected={onSelected} onDeselect={clearSelection} />
  } else if (curTab === 'spectra') {
    bottom = <SelectedSpectra cmap={cmap} />
  }

  const mdesc = METHODS.find((m) => m.value === cfg.method)
  const canThree = nComp >= 3
  return (
    <div className="split">
      <aside className="panel">
        <Card title="Method">
          <ChoiceList value={cfg.method} onChange={(v) => setCfg({ method: v })}
            options={METHODS.map((m) => ({ value: m.value, label: <>{m.label}<InfoTip text={m.desc} /></>, tag: m.tag, desc: m.short }))} />
          {supervised && !canSupervised && <Callout kind="warning">Assign spectra to at least two classes to use a supervised method.</Callout>}
          {supervised && canSupervised && <p className="muted small">Supervised methods use the labels, so the separation here can look better than it is. Check it in Classification.</p>}
          {cfg.method === 'tsne' && (<>
            <Slider label="Perplexity" value={cfg.perplexity} min={5} max={50} onChange={(v) => setCfg({ perplexity: v })}
              help="Roughly the number of neighbours each point considers. 5–50; larger values emphasise global structure." />
            <Field label="Dimensions"><Segmented size="sm" value={cfg.tsne_dims} onChange={(v) => setCfg({ tsne_dims: v })} options={[{ value: 2, label: '2-D' }, { value: 3, label: '3-D' }]} /></Field>
            <Button variant="primary" icon={Play} loading={loading} onClick={run} className="w-full">Run t-SNE</Button>
          </>)}
          <More label="More options">
            {cfg.method !== 'tsne' && (
              <Slider label={cfg.method === 'lda' ? 'Discriminant axes' : 'Components'} value={Math.min(cfg.n_components, maxComp)} min={1} max={maxComp}
                onChange={(v) => setCfg({ n_components: v })} help="How many components to compute. Explore the first few; later ones usually carry noise." />
            )}
            {cfg.method === 'lda' && (
              <Slider label="PCA components before LDA" value={cfg.pca_components} min={2} max={60} onChange={(v) => setCfg({ pca_components: v })}
                help="LDA is unstable with more features than spectra; compressing to a few PCs first (PCA-LDA) is the standard remedy." />
            )}
            <Field label="Column scaling" help="Mean-centring is standard for spectra. Autoscaling gives every wavenumber equal weight (including noisy ones).">
              <Select value={cfg.scaling} onChange={(v) => setCfg({ scaling: v })} options={SCALINGS} />
            </Field>
          </More>
        </Card>
      </aside>
      <div className="stack">
        <Card title={`${mdesc.label} scores`}
          subtitle={ex ? `${ex.ids.length} spectra, one dot each` : ''}
          actions={loading && <Spinner />}>
          {ex ? (
            <>
              <div className="plot-bar">
                {!one && (<>
                  <label>X <Select value={axes.x} onChange={(v) => setAxes({ ...axes, x: Number(v) })} options={compOpts} /></label>
                  <label>Y <Select value={axes.y} onChange={(v) => setAxes({ ...axes, y: Number(v) })} options={compOpts} /></label>
                  {three && <label>Z <Select value={axes.z} onChange={(v) => setAxes({ ...axes, z: Number(v) })} options={compOpts} /></label>}
                </>)}
                <div className="toolbar-grow" />
                <button type="button" className={`toggle-chip ${ellipses && !three && !one ? 'on' : ''}`} disabled={three || one} onClick={() => setEllipses(!ellipses)}
                  title="Ellipse containing ~95% of each class">95% ellipses</button>
                <button type="button" className={`toggle-chip ${three ? 'on' : ''}`} disabled={!canThree} onClick={() => setThree(!three)}
                  title={canThree ? 'Rotate the scores in 3-D' : 'Needs 3 or more components'}>3-D</button>
              </div>
              <Plot data={[...ellipseTraces, ...traces]} layout={scoreLayout} height={500}
                onSelected={onSelected} onDeselect={clearSelection}
                onClick={(e) => { const id = e?.points?.[0]?.customdata; if (id) toggleSelect(id) }} />
              <SelectionActions classes={classes} onExclude={async () => {
                const ids = [...selection]
                if (await useStore.getState().ask(`Remove ${ids.length} spectra from the dataset (e.g. outliers)?`, { okLabel: 'Exclude', danger: true })) deleteSpectra(ids)
              }} />
            </>
          ) : cfg.method === 'tsne' && !loading ? (
            <p className="muted pad">Set the perplexity and press <b>Run t-SNE</b>.</p>
          ) : <Spinner label="Computing…" />}
        </Card>
        {ex && tabs.length > 0 && (
          <Card pad={false}>
            <div className="card-tabs"><Tabs tabs={tabs} value={curTab} onChange={setTab} /></div>
            <div className="card-body">{bottom}</div>
          </Card>
        )}
      </div>
    </div>
  )
}

function OutlierPlot({ ex, cmap, selection, onSelected, onDeselect }) {
  const traces = useClassTraces(ex.ids, ex.class_ids, cmap, ex.t2, ex.q, { selection, gl: ex.ids.length > 1500, names: ex.names })
  const shapes = []
  if (ex.t2_limit) shapes.push({ type: 'line', x0: ex.t2_limit, x1: ex.t2_limit, yref: 'paper', y0: 0, y1: 1, line: { color: STATUS.critical, width: 1.2 } })
  if (ex.q_limit) shapes.push({ type: 'line', y0: ex.q_limit, y1: ex.q_limit, xref: 'paper', x0: 0, x1: 1, line: { color: STATUS.critical, width: 1.2 } })
  return (
    <>
      <p className="muted small">Spectra beyond the red lines are unusual: far right = extreme, far up = odd shape or artefact. Lasso them to inspect or exclude.<InfoTip wide text="T² measures distance from the centre in the space of the retained PCs; Q (squared prediction error) measures the residual not captured by them. Limits: F-distribution for T², Jackson–Mudholkar χ² approximation for Q." /></p>
      <Plot height={300} data={traces} onSelected={onSelected} onDeselect={onDeselect}
        layout={baseLayout({ dragmode: 'lasso', xaxis: { title: { text: `Hotelling T² (${ex.scores[0].length} PCs)` } }, yaxis: { title: { text: 'Q residuals' } }, shapes })} />
    </>
  )
}
