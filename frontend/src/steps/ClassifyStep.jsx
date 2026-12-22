import React, { useEffect, useMemo, useState } from 'react'
import { AlertTriangle, Brain, Check, Map, Minus, MousePointer2, Play, Plus, Star, Target, Trash2, X } from 'lucide-react'
import { classMap, useStore } from '../store'
import * as api from '../api'
import { Button, Callout, Card, Empty, Field, InfoTip, More, NumberInput, Segmented, Select, Slider, Switch, Tabs } from '../components/ui'
import Plot from '../components/Plot'
import { AXIS, baseLayout, BLUE_RAMP, classColor, fmtNum, fmtPct, fmtSci, hexA, INK, PALETTE, STATUS } from '../theme'

const SCALINGS = [
  { value: 'autoscale', label: 'Autoscaling (unit variance)' }, { value: 'mean', label: 'Mean-centring' },
  { value: 'pareto', label: 'Pareto scaling' }, { value: 'none', label: 'None' },
]
const validationText = (v) => (v.kind === 'holdout' ? `hold-out (${Math.round(100 * v.test_size)}% test)` : v.kind === 'loo' ? 'leave-one-out'
  : `${v.k}-fold ${v.kind === 'group' ? 'group ' : ''}cross-validation`)

const visible = (p, params) => !p.visible_if || Object.entries(p.visible_if).every(([k, vals]) => vals.includes(params[k]))

// ---------------------------------------------------------------------------- parameter controls
function LayerBuilder({ p, value, onChange }) {
  const layers = Array.isArray(value) ? value : [value || 64]
  const set = (i, v) => onChange(layers.map((l, k) => (k === i ? Math.round(v) : l)))
  return (
    <div className="layers">
      <div className="slider-head"><span className="slider-label">{p.label}<InfoTip text={p.help} /></span>
        <span className="slider-value">{layers.length} layer{layers.length > 1 ? 's' : ''}</span></div>
      <div className="nn-diagram">
        <span className="nn-node io">in</span>
        {layers.map((l, i) => (
          <React.Fragment key={i}><span className="nn-arrow">→</span>
            <span className="nn-node" style={{ height: 14 + Math.log2(l) * 4 }}>{l}</span></React.Fragment>
        ))}
        <span className="nn-arrow">→</span><span className="nn-node io">out</span>
      </div>
      {layers.map((l, i) => (
        <div key={i} className="layer-row">
          <Slider label={`Layer ${i + 1} neurons`} value={l} min={p.min} max={p.max} log format={(v) => Math.round(v)} onChange={(v) => set(i, v)} />
          {layers.length > 1 && <button className="icon-btn" onClick={() => onChange(layers.filter((_, k) => k !== i))} aria-label="Remove layer"><Minus size={14} /></button>}
        </div>
      ))}
      {layers.length < (p.max_layers || 4) && (
        <Button size="sm" variant="ghost" icon={Plus} onClick={() => onChange([...layers, Math.max(4, Math.round(layers[layers.length - 1] / 2))])}>Add hidden layer</Button>
      )}
    </div>
  )
}

function TuneRange({ p, t, onChange }) {
  const log = p.type === 'logfloat'
  return (
    <div className="tune-range">
      <div className="row gap-sm">
        <Field label="From"><NumberInput value={t.min} width={84} onChange={(v) => onChange({ ...t, min: v ?? p.min })} /></Field>
        <Field label="To"><NumberInput value={t.max} width={84} onChange={(v) => onChange({ ...t, max: v ?? p.max })} /></Field>
        <Field label="Steps"><NumberInput value={t.steps} width={60} min={2} max={15} step={1} onChange={(v) => onChange({ ...t, steps: v ?? 7 })} /></Field>
      </div>
      <span className="muted small">{log ? 'log-spaced' : 'evenly spaced'} grid · cross-validated</span>
    </div>
  )
}

function ParamControl({ p, value, onChange, tune, onTune, canTune }) {
  let ctrl
  if (tune) {
    ctrl = (
      <div className="param-tuning">
        <div className="slider-head"><span className="slider-label"><Target size={13} className="accent" /> {p.label}<InfoTip text={p.help} /></span></div>
        <TuneRange p={p} t={tune} onChange={onTune} />
      </div>
    )
  } else if (p.type === 'choice') {
    const short = p.options.length <= 4 && p.options.every((o) => o.label.length <= 12)
    ctrl = (
      <Field label={p.label} help={p.help}>
        {short ? <Segmented size="sm" full value={value} onChange={onChange} options={p.options} />
          : <Select value={value} onChange={onChange} options={p.options} />}
      </Field>
    )
  } else if (p.type === 'bool') {
    ctrl = <div className="param-bool"><Switch checked={value} onChange={onChange} label={p.label} /><InfoTip text={p.help} /></div>
  } else if (p.type === 'layers') {
    ctrl = <LayerBuilder p={p} value={value} onChange={onChange} />
  } else {
    const isNull = p.nullable && value == null
    ctrl = (
      <div>
        <Slider label={p.label} help={p.help} value={isNull ? p.max : value} min={p.min} max={p.max} step={p.step || (p.type === 'int' ? 1 : 0.01)}
          log={p.type === 'logfloat'} disabled={isNull} onChange={onChange}
          format={isNull ? () => p.null_label : p.type === 'logfloat' ? fmtSci : p.type === 'float' ? (v) => Number(v).toFixed(2) : undefined} />
        {p.nullable && <label className="check small"><input type="checkbox" checked={isNull} onChange={(e) => onChange(e.target.checked ? null : Math.round((p.min + p.max) / 4))} /> {p.null_label}</label>}
      </div>
    )
  }
  return (
    <div className={`param ${tune ? 'is-tuning' : ''}`}>
      {ctrl}
      {canTune && p.tunable && (
        <button className={`tune-toggle ${tune ? 'on' : ''}`} onClick={() => onTune(tune ? null : { name: p.name, min: p.min, max: p.max, steps: p.type === 'int' ? Math.min(8, p.max - p.min + 1) : 7 })}
          title={tune ? 'Stop tuning — use a single value' : 'Tune: search a range of values with cross-validation'}>
          <Target size={13} />{tune ? 'Tuning' : 'Tune'}
        </button>
      )}
    </div>
  )
}

// ---------------------------------------------------------------------------- result views
function ConfusionMatrix({ run }) {
  const [norm, setNorm] = useState(true)
  const cm = run.confusion
  const n = cm.length
  const rows = cm.map((r) => r.reduce((a, b) => a + b, 0) || 1)
  const frac = cm.map((r, i) => r.map((v) => v / rows[i]))
  const names = run.classes
  const z = norm ? frac : cm
  const zmax = norm ? 1 : Math.max(...cm.flat(), 1)
  const ann = []
  cm.forEach((r, i) => r.forEach((v, j) => ann.push({
    x: names[j], y: names[i], text: `<b>${v}</b><br><span style="font-size:10px">${(100 * frac[i][j]).toFixed(0)}%</span>`, showarrow: false,
    font: { color: z[i][j] / zmax > 0.55 ? '#ffffff' : INK, size: 12 },
  })))
  const scale = BLUE_RAMP.map((c, i) => [i / (BLUE_RAMP.length - 1), c])
  return (
    <div>
      <div className="row space-between">
        <p className="muted small">Rows = true class, columns = predicted class. The diagonal holds the correct predictions.</p>
        <Segmented size="sm" value={norm} onChange={setNorm} options={[{ value: true, label: 'Row %' }, { value: false, label: 'Counts' }]} />
      </div>
      <Plot height={Math.max(300, 70 * n + 120)} data={[{
        type: 'heatmap', z, x: names, y: names, colorscale: scale, zmin: 0, zmax, xgap: 2, ygap: 2, showscale: false,
        hovertemplate: 'True %{y} → predicted %{x}<extra></extra>',
      }]} layout={baseLayout({
        annotations: ann, margin: { l: 110, r: 16, t: 16, b: 90 },
        xaxis: { title: { text: 'Predicted class' }, showgrid: false, showline: false, tickangle: n > 4 ? -30 : 0 },
        yaxis: { title: { text: 'True class' }, autorange: 'reversed', showgrid: false, showline: false },
      })} />
    </div>
  )
}

function PerClassTable({ run }) {
  return (
    <table className="table">
      <thead><tr><th>Class</th><th>Precision</th><th>Recall<InfoTip text="Sensitivity: fraction of this class correctly found." /></th>
        <th>Specificity<InfoTip text="Fraction of other classes correctly NOT labelled as this class." /></th><th>F1</th><th>Support</th></tr></thead>
      <tbody>
        {run.per_class.map((p, i) => (
          <tr key={p.class}>
            <td><span className="swatch" style={{ background: classColor(run.class_colors[i]) }} />{p.class}</td>
            {['precision', 'recall', 'specificity', 'f1'].map((k) => (
              <td key={k}><div className="meter"><span style={{ width: `${100 * p[k]}%` }} /></div>{fmtNum(p[k])}</td>
            ))}
            <td>{p.support}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function RocPlot({ run }) {
  const data = run.roc.map((r) => ({
    type: 'scatter', mode: 'lines', x: r.fpr, y: r.tpr, name: `${r.class} · AUC ${r.auc.toFixed(3)}`,
    line: { color: classColor(run.class_colors[r.class_index]), width: 2, shape: 'hv' },
    hovertemplate: `${r.class}<br>FPR %{x:.2f}, TPR %{y:.2f}<extra></extra>`,
  }))
  data.push({ type: 'scatter', mode: 'lines', x: [0, 1], y: [0, 1], line: { color: AXIS, width: 1 }, hoverinfo: 'skip', showlegend: false })
  return (
    <Plot height={380} data={data} layout={baseLayout({
      xaxis: { title: { text: 'False positive rate (1 − specificity)' }, range: [0, 1] },
      yaxis: { title: { text: 'True positive rate (sensitivity)' }, range: [0, 1.02] },
      legend: { x: 0.98, xanchor: 'right', y: 0.04, yanchor: 'bottom', orientation: 'v', bgcolor: 'rgba(255,255,255,0.8)' },
    })} />
  )
}

function FoldPlot({ run }) {
  const f = run.fold_scores
  const labels = f.map((_, i) => `Fold ${i + 1}`)
  return (
    <div>
      <p className="muted small">A large gap between training and validation accuracy means over-fitting; a large spread between folds means the estimate is uncertain.</p>
      <Plot height={300} data={[
        { type: 'bar', x: labels, y: run.fold_train_scores, name: 'Training', marker: { color: PALETTE[1] }, hovertemplate: 'Training %{y:.1%}<extra></extra>' },
        { type: 'bar', x: labels, y: f, name: 'Validation', marker: { color: PALETTE[0] }, hovertemplate: 'Validation %{y:.1%}<extra></extra>' },
      ]} layout={baseLayout({ barmode: 'group', bargap: 0.35, bargroupgap: 0.08, yaxis: { title: { text: 'Accuracy' }, range: [0, 1.05], tickformat: '.0%' } })} />
    </div>
  )
}

function TuningPlot({ run, onApply }) {
  const g = run.tuning
  const label = (n) => (n.startsWith('fs.') ? `Feature selection: ${n.slice(3)}` : n)
  const isLog = (vals) => vals.length > 2 && vals[0] > 0 && vals[vals.length - 1] / vals[0] > 50
  let plot
  if (g.values.length === 1) {
    const x = g.values[0]
    const up = g.mean.map((m, i) => m + g.std[i])
    const lo = g.mean.map((m, i) => m - g.std[i])
    const bi = g.mean.indexOf(Math.max(...g.mean))
    plot = <Plot height={320} data={[
      { x: [...x, ...[...x].reverse()], y: [...up, ...lo.reverse()], fill: 'toself', type: 'scatter', fillcolor: hexA(PALETTE[0], 0.14), line: { width: 0 }, hoverinfo: 'skip', showlegend: false },
      { x, y: g.mean, type: 'scatter', mode: 'lines+markers', name: 'Mean CV score', line: { color: PALETTE[0], width: 2 }, marker: { size: 8 }, hovertemplate: `${g.params[0]} = %{x:.4g}<br>score %{y:.3f}<extra></extra>` },
      { x: [x[bi]], y: [g.mean[bi]], type: 'scatter', mode: 'markers', name: 'Best', marker: { color: PALETTE[1], size: 14, symbol: 'star', line: { color: '#fff', width: 1 } } },
    ]} layout={baseLayout({ xaxis: { title: { text: label(g.params[0]) }, type: isLog(x) ? 'log' : 'linear' }, yaxis: { title: { text: g.metric.replace('_', ' ') + ' (CV)' } } })} />
  } else {
    const [a, b] = g.values
    let best = [0, 0]
    g.mean.forEach((r, i) => r.forEach((v, j) => { if (v > g.mean[best[0]][best[1]]) best = [i, j] }))
    const fmt = (v) => fmtSci(v)
    plot = <Plot height={360} data={[{
      type: 'heatmap', z: g.mean, x: b.map(fmt), y: a.map(fmt), colorscale: BLUE_RAMP.slice(1).map((c, i, arr) => [i / (arr.length - 1), c]),
      xgap: 2, ygap: 2, colorbar: { title: { text: 'score', side: 'right' }, thickness: 12 },
      hovertemplate: `${g.params[0]} = %{y}<br>${g.params[1]} = %{x}<br>score %{z:.3f}<extra></extra>`,
    }]} layout={baseLayout({
      xaxis: { title: { text: label(g.params[1]) }, type: 'category', showgrid: false }, yaxis: { title: { text: label(g.params[0]) }, type: 'category', showgrid: false },
      // category axes: position annotations by index (numeric-looking labels would be read as coordinates)
      annotations: [{ x: best[1], y: best[0], text: '★', showarrow: false, font: { size: 20, color: PALETTE[1] } }],
    })} />
  }
  return (
    <div>
      <div className="row space-between">
        <p className="small">Best: {Object.entries(g.best).map(([k, v]) => <b key={k} className="best-chip">{label(k)} = {typeof v === 'number' ? fmtSci(v) : String(v)}</b>)} → {g.metric.replace('_', ' ')} <b>{g.best_score.toFixed(3)}</b></p>
        <Button size="sm" variant="primary" icon={Check} onClick={() => onApply(g.best)}>Use these values</Button>
      </div>
      {plot}
      <p className="muted small">{g.note}</p>
    </div>
  )
}

function Predictions({ run }) {
  const selection = useStore((s) => s.selection)
  const setSelection = useStore((s) => s.setSelection)
  const toggleSelect = useStore((s) => s.toggleSelect)
  const [filter, setFilter] = useState('all')
  const [limit, setLimit] = useState(150)
  const rows = useMemo(() => {
    let r = run.points.map((p) => ({ ...p, conf: p.proba ? Math.max(...p.proba) : null, ok: p.true === p.pred }))
    if (filter === 'wrong') r = r.filter((p) => !p.ok)
    if (filter === 'unsure') r = r.filter((p) => p.conf != null).sort((a, b) => a.conf - b.conf)
    return r
  }, [run, filter])
  const wrong = run.points.filter((p) => p.true !== p.pred)
  return (
    <div>
      <div className="row space-between wrap gap-sm">
        <Segmented size="sm" value={filter} onChange={setFilter} options={[
          { value: 'all', label: `All (${run.points.length})` }, { value: 'wrong', label: `Misclassified (${wrong.length})` },
          { value: 'unsure', label: 'Least confident first', disabled: !run.points[0]?.proba }]} />
        <div className="row gap-sm">
          <Button size="sm" icon={MousePointer2} disabled={!wrong.length} onClick={() => setSelection(wrong.map((p) => p.id))}>Select misclassified</Button>
          <Button size="sm" icon={MousePointer2} onClick={() => setSelection(rows.map((p) => p.id))}>Select shown</Button>
        </div>
      </div>
      <p className="muted small">Out-of-fold predictions: each spectrum is predicted by a model that never saw it. Click rows to add them to your selection (for the report or to inspect in Explore).</p>
      <div className="table-wrap">
        <table className="table table-click">
          <thead><tr><th /><th>Spectrum</th><th>True class</th><th>Predicted</th><th>Confidence</th></tr></thead>
          <tbody>
            {rows.slice(0, limit).map((p) => (
              <tr key={p.id} className={selection.has(p.id) ? 'sel' : ''} onClick={() => toggleSelect(p.id)}>
                <td>{p.ok ? <Check size={14} className="ok" aria-label="correct" /> : <X size={14} className="bad" aria-label="wrong" />}</td>
                <td className="mono">{p.name}</td>
                <td><span className="swatch" style={{ background: classColor(run.class_colors[p.true]) }} />{run.classes[p.true]}</td>
                <td><span className="swatch" style={{ background: classColor(run.class_colors[p.pred]) }} />{run.classes[p.pred]}</td>
                <td>{p.conf == null ? '—' : <><div className="meter"><span style={{ width: `${100 * p.conf}%` }} /></div>{fmtPct(p.conf, 0)}</>}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {rows.length > limit && <button className="show-more" onClick={() => setLimit(limit + 300)}>Show more ({rows.length - limit} remaining)</button>}
      </div>
    </div>
  )
}

function DecisionMap({ run }) {
  const [dm, setDm] = useState(null)
  const [loading, setLoading] = useState(false)
  const fail = useStore((s) => s.fail)
  const compute = () => {
    setLoading(true)
    api.send(`/runs/${run.id}/decision-map`).then(setDm).catch(fail).finally(() => setLoading(false))
  }
  useEffect(() => setDm(null), [run.id])
  if (!dm) return (
    <div className="center-pad">
      <p className="muted">Visualise how this model type carves up the PC1–PC2 plane. The classifier is re-fitted on just two principal components, so this is an illustration of its boundary shapes, not the full model.</p>
      <Button variant="primary" icon={Map} loading={loading} onClick={compute}>Compute decision map</Button>
    </div>
  )
  const k = run.classes.length
  const colors = run.class_colors.map(classColor)
  const scale = []
  colors.forEach((c, i) => { scale.push([i / k, hexA(c, 0.28)]); scale.push([(i + 1) / k, hexA(c, 0.28)]) })
  const pts = run.classes.map((name, ci) => {
    const idx = dm.true.map((t, i) => (t === ci ? i : -1)).filter((i) => i >= 0)
    return { type: 'scatter', mode: 'markers', name, x: idx.map((i) => dm.points[i][0]), y: idx.map((i) => dm.points[i][1]),
      marker: { color: colors[ci], size: 8, line: { color: '#fff', width: 1 } }, hovertemplate: `${name}<extra></extra>` }
  })
  return (
    <div>
      <p className="muted small">Shaded regions = class predicted by a {run.short} trained on PC1/PC2 of the mean-centred spectra (training accuracy in 2-D: {fmtPct(dm.train_accuracy_2d)}). Points = true classes.{dm.note ? ` ${dm.note}` : ''}</p>
      <Plot height={440} data={[{ type: 'heatmap', x: dm.x, y: dm.y, z: dm.z, colorscale: scale, zmin: 0, zmax: k, showscale: false, hoverinfo: 'skip',
        zsmooth: false }, ...pts]}
        layout={baseLayout({ xaxis: { title: { text: `PC1 (${(100 * dm.explained[0]).toFixed(1)}%)` }, showgrid: false }, yaxis: { title: { text: `PC2 (${(100 * dm.explained[1]).toFixed(1)}%)` }, showgrid: false } })} />
    </div>
  )
}

function UnknownPredictions({ run }) {
  const setSelection = useStore((s) => s.setSelection)
  const u = run.unknown_predictions
  return (
    <div>
      <div className="row space-between">
        <p className="muted small">The model, re-trained on all labelled spectra, predicts the {u.length} unassigned spectra:</p>
        <Button size="sm" icon={MousePointer2} onClick={() => setSelection(u.map((p) => p.id))}>Select these</Button>
      </div>
      <div className="table-wrap">
        <table className="table">
          <thead><tr><th>Spectrum</th><th>Predicted class</th><th>Confidence</th></tr></thead>
          <tbody>{u.slice(0, 500).map((p) => (
            <tr key={p.id}><td className="mono">{p.name}</td>
              <td><span className="swatch" style={{ background: classColor(run.class_colors[p.pred]) }} />{run.classes[p.pred]}</td>
              <td>{p.confidence == null ? '—' : fmtPct(p.confidence, 0)}</td></tr>
          ))}</tbody>
        </table>
      </div>
    </div>
  )
}

function RunHistory() {
  const runs = useStore((s) => s.runs)
  const current = useStore((s) => s.currentRun)
  const loadRun = useStore((s) => s.loadRun)
  const deleteRun = useStore((s) => s.deleteRun)
  const meta = useStore((s) => s.meta)
  if (!runs.length) return null
  const best = runs.reduce((a, b) => (b.metrics.balanced_accuracy > a.metrics.balanced_accuracy ? b : a), runs[0])
  const fsName = (f) => meta.feature_methods.find((m) => m.key === f.method)?.name || f.method
  return (
    <Card title="Run history" subtitle="Click a run to see its results again. All runs can go into the report.">
      {runs.length > 1 && (
        <Plot height={Math.max(160, 34 * runs.length + 70)} data={[
          { type: 'bar', orientation: 'h', y: runs.map((r) => `#${r.id} ${r.short}`), x: runs.map((r) => r.metrics.balanced_accuracy), name: 'Balanced accuracy', marker: { color: PALETTE[0] }, hovertemplate: '%{x:.1%}<extra>balanced accuracy</extra>' },
          { type: 'bar', orientation: 'h', y: runs.map((r) => `#${r.id} ${r.short}`), x: runs.map((r) => r.metrics.accuracy), name: 'Accuracy', marker: { color: PALETTE[1] }, hovertemplate: '%{x:.1%}<extra>accuracy</extra>' },
        ]} layout={baseLayout({ barmode: 'group', bargap: 0.3, margin: { l: 90, r: 16, t: 8, b: 40 }, xaxis: { range: [0, 1], tickformat: '.0%' }, yaxis: { autorange: 'reversed', showgrid: false } })} />
      )}
      <div className="table-wrap">
        <table className="table table-click">
          <thead><tr><th>Run</th><th>Model</th><th>Features</th><th>Validation</th><th>Accuracy</th><th>Balanced</th><th>F1</th><th>Time</th><th /></tr></thead>
          <tbody>
            {[...runs].reverse().map((r) => (
              <tr key={r.id} className={current?.id === r.id ? 'sel' : ''} onClick={() => loadRun(r.id)}>
                <td>#{r.id} {r.id === best.id && <Star size={12} className="star" aria-label="best" />}</td>
                <td>{r.model_name}</td>
                <td className="small">{fsName(r.feature_selection)}{r.feature_selection.method === 'pca' || r.feature_selection.method === 'pls' ? ` (${r.feature_selection.n_components})` : r.feature_selection.method !== 'none' ? ` (k=${r.feature_selection.k})` : ''}</td>
                <td className="small">{r.validation.kind === 'kfold' ? `${r.validation.k}-fold` : r.validation.kind === 'group' ? `group ${r.validation.k}-fold` : r.validation.kind === 'loo' ? 'LOO' : `hold-out ${Math.round(100 * r.validation.test_size)}%`}</td>
                <td>{fmtPct(r.metrics.accuracy)}</td><td>{fmtPct(r.metrics.balanced_accuracy)}</td><td>{fmtNum(r.metrics.f1_macro)}</td>
                <td className="small">{r.duration_s}s</td>
                <td><button className="icon-btn" onClick={(e) => { e.stopPropagation(); deleteRun(r.id) }} aria-label="Delete run"><Trash2 size={13} /></button></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  )
}

// ---------------------------------------------------------------------------- main
export default function ClassifyStep() {
  const meta = useStore((s) => s.meta)
  const cc = useStore((s) => s.classifyConfig)
  const fsConfig = useStore((s) => s.fsConfig)
  const run = useStore((s) => s.currentRun)
  const dataset = useStore((s) => s.dataset)
  const setCC = useStore((s) => s.setClassifyConfig)
  const setModelParams = useStore((s) => s.setModelParams)
  const setStep = useStore((s) => s.setStep)
  const fail = useStore((s) => s.fail)
  const toast = useStore((s) => s.toast)
  const [busy, setBusy] = useState(false)
  const [elapsed, setElapsed] = useState(0)
  const [tab, setTab] = useState('confusion')

  const model = meta.models.find((m) => m.key === cc.model)
  const params = cc.params[cc.model]
  const active = (dataset.summary.classes || []).filter((c) => c.count > 0)
  const fsMethod = meta.feature_methods.find((m) => m.key === fsConfig.method)
  const tuneFor = (name) => cc.tune.find((t) => t.name === name)
  const setTune = (name, t) => {
    const rest = cc.tune.filter((x) => x.name !== name)
    if (t && rest.length >= 2) { toast('You can tune at most two hyper-parameters at once', 'error'); return }
    setCC({ tune: t ? [...rest, t] : rest })
  }

  useEffect(() => {
    if (!busy) return
    const t0 = Date.now()
    const i = setInterval(() => setElapsed((Date.now() - t0) / 1000), 100)
    return () => clearInterval(i)
  }, [busy])

  const pickModel = (key) => {
    const m = meta.models.find((x) => x.key === key)
    setCC({ model: key, scaling: m.default_scaling, tune: [] })
  }

  const train = async () => {
    setBusy(true)
    setElapsed(0)
    try {
      const tune = cc.tune.filter((t) => t.name.startsWith('fs.') || model.params.some((p) => p.name === t.name && visible(p, params)))
      const r = await api.send('/classify', {
        model: cc.model, params, scaling: cc.scaling, feature_selection: fsConfig, validation: cc.validation, tune, tune_metric: cc.tune_metric,
      })
      useStore.setState((s) => ({ currentRun: r, runs: [...s.runs, { ...r, points: undefined }] }))
      setTab(r.tuning ? 'tuning' : 'confusion')
    } catch (e) { fail(e) } finally { setBusy(false) }
  }

  const applyBest = (best) => {
    const mp = {}
    const fsPatch = {}
    Object.entries(best).forEach(([k, v]) => (k.startsWith('fs.') ? (fsPatch[k.slice(3)] = v) : (mp[k] = v)))
    if (Object.keys(mp).length) setModelParams(cc.model, mp)
    if (Object.keys(fsPatch).length) useStore.setState((s) => ({ fsConfig: { ...s.fsConfig, ...fsPatch }, fs: null }))
    setCC({ tune: [] })
    toast('Best values applied — tuning switched off. Press Train to evaluate them.', 'success')
  }

  if (active.length < 2) {
    return <Empty icon={Brain} title="Two or more classes needed" action={<Button variant="primary" onClick={() => setStep('data')}>Assign classes</Button>}>
      Classification learns from labelled examples: assign spectra to at least two classes first.</Empty>
  }

  const v = cc.validation
  const fsParam = fsMethod?.param
  const fsSpec = fsParam === 'k' ? { name: 'fs.k', label: 'Wavenumbers kept (k)', type: 'int', min: 5, max: Math.max(10, dataset.summary.n_points || 500), tunable: true }
    : fsParam === 'n_components' ? { name: 'fs.n_components', label: 'Components', type: 'int', min: 1, max: 40, tunable: true } : null
  const needsReduction = model.needs_reduction && fsConfig.method === 'none'
  const tuning = cc.tune.length > 0
  const m = run?.metrics
  const overfit = m && m.train_accuracy - m.accuracy > 0.15

  const nWrong = run ? run.points.filter((p) => p.true !== p.pred).length : 0
  const tabs = run ? [
    { key: 'confusion', label: 'Confusion matrix' },
    run.tuning && { key: 'tuning', label: 'Tuning' },
    { key: 'predictions', label: 'Predictions', badge: nWrong ? `${nWrong} wrong` : null },
    { key: 'perclass', label: 'Per class' },
    run.roc && { key: 'roc', label: 'ROC' },
    run.fold_scores && { key: 'folds', label: 'Folds' },
    { key: 'map', label: 'Decision map' },
    run.unknown_predictions?.length && { key: 'unknown', label: 'Unlabelled', badge: run.unknown_predictions.length },
  ].filter(Boolean) : []
  const curTab = tabs.find((t) => t.key === tab) ? tab : 'confusion'

  const shown = model.params.filter((p) => visible(p, params))
  const basicParams = shown.filter((p) => !p.advanced)
  const advParams = shown.filter((p) => p.advanced)
  const paramControl = (p) => (
    <ParamControl key={p.name} p={p} value={params[p.name]} canTune
      onChange={(val) => setModelParams(cc.model, { [p.name]: val })}
      tune={tuneFor(p.name)} onTune={(t) => setTune(p.name, t)} />
  )
  const advTuning = advParams.some((p) => tuneFor(p.name)) || (fsSpec && tuneFor(fsSpec.name))
  return (
    <div className="split split-wide">
      <aside className="panel">
        <Card title="Model">
          <div className="model-grid" role="radiogroup">
            {meta.models.map((mm) => (
              <button key={mm.key} role="radio" aria-checked={cc.model === mm.key} className={`model-card ${cc.model === mm.key ? 'on' : ''}`}
                onClick={() => pickModel(mm.key)} title={mm.name}>
                <span className="model-short">{mm.short}</span>
              </button>
            ))}
          </div>
          <div>
            <h4 className="model-title">{model.name}</h4>
            <p className="method-desc">{model.description}</p>
          </div>
          {needsReduction && <Callout kind="warning" title="Reduce features first">QDA needs fewer features than spectra per class. Choose “Compress” or “Keep the most informative wavenumbers” in <a onClick={() => setStep('features')}>Feature selection</a>.</Callout>}
        </Card>
        <Card title={<>Settings<InfoTip text="Defaults are sensible. Hover a setting and press “Tune” to let cross-validation try a range of values (up to two settings at once)." /></>}>
          {basicParams.length ? basicParams.map(paramControl) : <p className="muted small">This model has no settings to adjust.</p>}
          <div className="fs-summary">
            <span className="muted">Features:</span> <b>{fsMethod?.name}</b>{fsConfig.regions?.length ? ` · ${fsConfig.regions.length} region(s)` : ''}
            <a onClick={() => setStep('features')}>change</a>
          </div>
          <More label="More settings" defaultOpen={!!advTuning} count={advParams.length + (fsSpec ? 1 : 0) + 1}>
            {advParams.map(paramControl)}
            {fsSpec && (
              <ParamControl p={fsSpec} value={fsConfig[fsParam]} canTune
                onChange={(val) => useStore.setState((s) => ({ fsConfig: { ...s.fsConfig, [fsParam]: val }, fs: null }))}
                tune={tuneFor(fsSpec.name)} onTune={(t) => setTune(fsSpec.name, t)} />
            )}
            <Field label="Column scaling" help="Applied inside each training fold. SVM, kNN and neural networks need comparable feature scales.">
              <Select value={cc.scaling} onChange={(val) => setCC({ scaling: val })} options={SCALINGS.map((s) => ({ ...s, label: s.value === model.default_scaling ? `${s.label} — recommended` : s.label }))} />
            </Field>
          </More>
          <More label={<>Validation: <b>{validationText(v)}</b></>}>
            <Segmented full size="sm" value={v.kind} onChange={(kind) => setCC({ validation: { ...v, kind } })} options={[
              { value: 'kfold', label: 'k-fold CV' }, { value: 'holdout', label: 'Hold-out' }, { value: 'group', label: 'Group CV' }, { value: 'loo', label: 'LOO' }]} />
            <p className="method-desc">{{
              kfold: 'Split into k parts keeping class proportions; train on k−1, test on the remaining part, repeat k times.',
              holdout: 'Train once on part of the data and test on a held-out set. Tuning (if any) only uses the training part.',
              group: 'Like k-fold, but all spectra from the same source file (e.g. one sample or map) stay in the same fold. Avoids optimistic results from near-duplicate spectra.',
              loo: 'Every spectrum is tested by a model trained on all the others. Thorough but slow for large datasets.',
            }[v.kind]}</p>
            {(v.kind === 'kfold' || v.kind === 'group') && <Slider label="Folds (k)" value={v.k} min={2} max={20} onChange={(k) => setCC({ validation: { ...v, k } })} />}
            {v.kind === 'holdout' && <Slider label="Test set size" value={Math.round(v.test_size * 100)} min={10} max={50} step={5} suffix="%" onChange={(t) => setCC({ validation: { ...v, test_size: t / 100 } })} />}
            <div className="row gap">
              <Field label="Random seed" help="Same seed = same splits, so runs are directly comparable."><NumberInput value={v.seed} width={70} step={1} onChange={(seed) => setCC({ validation: { ...v, seed: seed ?? 0 } })} /></Field>
              {tuning && <Field label="Tuning metric"><Select value={cc.tune_metric} onChange={(t) => setCC({ tune_metric: t })} options={[{ value: 'balanced_accuracy', label: 'Balanced accuracy' }, { value: 'accuracy', label: 'Accuracy' }]} /></Field>}
            </div>
          </More>
        </Card>
        <div className="sticky-run">
          <Button variant="primary" size="lg" icon={tuning ? Target : Play} loading={busy} onClick={train} className="w-full">
            {busy ? `Training… ${elapsed.toFixed(1)}s` : tuning ? `Tune & evaluate ${model.short}` : `Train & evaluate ${model.short}`}
          </Button>
        </div>
      </aside>

      <div className="stack">
        {!run ? (
          <Card><Empty icon={Play} title="No model trained yet">
            The defaults are a good start: press <b>Train & evaluate</b>. Results appear here, and every run is saved so you can compare models.
          </Empty></Card>
        ) : (
          <>
            <Card title={`Run #${run.id} — ${run.model_name}`}
              subtitle={`${run.n_train} labelled spectra · ${validationText(run.validation)} · ${run.duration_s}s`}>
              <div className="result-hero">
                <div className="result-main">
                  <span className="result-value">{fmtPct(m.accuracy)}</span>
                  <span className="result-text">
                    of spectra classified correctly{m.cv_std != null ? <span className="muted"> (± {fmtPct(m.cv_std)} between folds)</span> : null}
                    <small>{run.validation.kind === 'holdout' ? 'Measured on the held-out test spectra.' : 'Each spectrum was predicted by a model that never saw it.'}</small>
                  </span>
                </div>
                <dl className="metric-list">
                  <div><dt>Balanced accuracy<InfoTip text="Mean recall over classes: robust when classes have different sizes." /></dt><dd>{fmtPct(m.balanced_accuracy)}</dd></div>
                  <div><dt>Macro F1<InfoTip text="Harmonic mean of precision and recall, averaged over classes." /></dt><dd>{fmtNum(m.f1_macro)}</dd></div>
                  <div><dt>Cohen's κ<InfoTip text="Agreement beyond chance: 0 = chance level, 1 = perfect." /></dt><dd>{fmtNum(m.kappa)}</dd></div>
                  {m.auc_macro != null && <div><dt>ROC AUC<InfoTip text="Area under the ROC curve (one-vs-rest, macro average)." /></dt><dd>{fmtNum(m.auc_macro)}</dd></div>}
                  <div className={overfit ? 'metric-warn' : ''}><dt>Training accuracy<InfoTip text="Accuracy on the spectra the model was trained on. Much higher than the validation accuracy = over-fitting." /></dt>
                    <dd>{fmtPct(m.train_accuracy)}{overfit && <span className="warn-text"><AlertTriangle size={12} /> over-fitting</span>}</dd></div>
                </dl>
              </div>
              {run.notes.map((n, i) => <Callout key={i} kind="warning">{n}</Callout>)}
            </Card>
            <Card pad={false}>
              <div className="card-tabs"><Tabs tabs={tabs} value={curTab} onChange={setTab} /></div>
              <div className="card-body">
                {curTab === 'confusion' && <ConfusionMatrix run={run} />}
                {curTab === 'perclass' && <PerClassTable run={run} />}
                {curTab === 'roc' && <RocPlot run={run} />}
                {curTab === 'folds' && <FoldPlot run={run} />}
                {curTab === 'tuning' && <TuningPlot run={run} onApply={applyBest} />}
                {curTab === 'predictions' && <Predictions run={run} />}
                {curTab === 'map' && <DecisionMap run={run} />}
                {curTab === 'unknown' && <UnknownPredictions run={run} />}
              </div>
            </Card>
          </>
        )}
        <RunHistory />
      </div>
    </div>
  )
}
