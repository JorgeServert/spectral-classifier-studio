import React, { useEffect, useMemo, useState } from 'react'
import { Download, FileSpreadsheet, FileText, Star } from 'lucide-react'
import { classMap, useStore } from '../store'
import * as api from '../api'
import { Button, Card, Field, InfoTip, More, Spinner } from '../components/ui'
import Plot from '../components/Plot'
import { baseLayout, classColor, fmtNum, fmtPct } from '../theme'
import { useClassTraces } from './ExploreStep'

const SECTIONS = [
  { key: 'dataset', label: 'Dataset summary', desc: 'Classes, counts, files' },
  { key: 'preprocessing', label: 'Preprocessing', desc: 'Pipeline + class mean spectra' },
  { key: 'exploration', label: 'Exploratory analysis', desc: 'Score plot, explained variance, loadings' },
  { key: 'features', label: 'Feature selection', desc: 'Method and selected wavenumbers' },
  { key: 'classification', label: 'Classification results', desc: 'Metrics, confusion matrices, ROC, tuning' },
  { key: 'points', label: 'Data-point table', desc: 'Per-spectrum class, prediction, scores' },
  { key: 'spectra', label: 'Processed spectra (Excel)', desc: 'Full intensity matrix + class means' },
]

function MiniScores({ cmap }) {
  const ex = useStore((s) => s.explore)
  const selection = useStore((s) => s.selection)
  const setSelection = useStore((s) => s.setSelection)
  const clearSelection = useStore((s) => s.clearSelection)
  const exploreConfig = useStore((s) => s.exploreConfig)
  const fail = useStore((s) => s.fail)
  const [loading, setLoading] = useState(false)
  useEffect(() => {
    if (ex) return
    setLoading(true)
    api.send('/explore', { method: 'pca', n_components: 5, scaling: exploreConfig.scaling })
      .then((r) => useStore.setState({ explore: r })).catch(fail).finally(() => setLoading(false))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ex])
  const one = ex?.scores?.[0]?.length === 1
  const xs = useMemo(() => (ex ? ex.scores.map((s) => s[0]) : []), [ex])
  const ys = useMemo(() => (ex ? ex.scores.map((s, i) => (one ? (Math.sin(i * 12.9898) * 43758.5453) % 1 : s[1])) : []), [ex, one])
  const traces = useClassTraces(ex?.ids || [], ex?.class_ids || [], cmap, xs, ys, { selection, gl: (ex?.ids.length || 0) > 1500, names: ex?.names })
  if (!ex) return loading ? <Spinner label="Computing PCA…" /> : null
  const lab = ex.axis_label?.trim() || 'PC'
  return (
    <Plot height={330} data={traces} onSelected={(e) => e?.points?.length && setSelection(e.points.map((p) => p.customdata))} onDeselect={clearSelection}
      layout={baseLayout({ dragmode: 'lasso', hovermode: 'closest', margin: { l: 50, r: 10, t: 10, b: 44 },
        xaxis: { title: { text: `${lab}1${ex.explained ? ` (${(100 * ex.explained[0]).toFixed(1)}%)` : ''}` } },
        yaxis: { title: { text: one ? '' : `${lab}2${ex.explained ? ` (${(100 * ex.explained[1]).toFixed(1)}%)` : ''}` }, showticklabels: !one } })} />
  )
}

export default function ReportStep() {
  const dataset = useStore((s) => s.dataset)
  const runs = useStore((s) => s.runs)
  const selection = useStore((s) => s.selection)
  const currentRun = useStore((s) => s.currentRun)
  const toast = useStore((s) => s.toast)
  const fail = useStore((s) => s.fail)
  const classes = dataset.summary.classes || []
  const cmap = useMemo(() => classMap(classes), [classes])
  const [scope, setScope] = useState(selection.size ? 'selected' : 'all')
  const [sections, setSections] = useState(Object.fromEntries(SECTIONS.map((s) => [s.key, true])))
  const [runIds, setRunIds] = useState(() => new Set(runs.map((r) => r.id)))
  const [title, setTitle] = useState('Raman spectral classification report')
  const [author, setAuthor] = useState('')
  const [notes, setNotes] = useState('')
  const [busy, setBusy] = useState(null)

  useEffect(() => setRunIds((prev) => new Set([...prev].filter((id) => runs.some((r) => r.id === id)))), [runs])
  const prevSel = React.useRef(selection.size)
  useEffect(() => {
    if (!selection.size && scope === 'selected') setScope('all')
    if (selection.size && !prevSel.current) setScope('selected') // a fresh lasso selection means "report these"
    prevSel.current = selection.size
  }, [selection.size, scope])

  const best = runs.length ? runs.reduce((a, b) => (b.metrics.balanced_accuracy > a.metrics.balanced_accuracy ? b : a)) : null
  const body = () => ({
    scope, selected_ids: [...selection], sections, run_ids: runs.filter((r) => runIds.has(r.id)).map((r) => r.id), title, author, notes,
  })
  const go = async (fmt) => {
    setBusy(fmt)
    try {
      await api.download(`/report/${fmt}`, body(), `spectral_report.${fmt}`)
      toast(`${fmt === 'docx' ? 'Word report' : 'Excel workbook'} downloaded`, 'success')
    } catch (e) { fail(e) } finally { setBusy(null) }
  }
  const csv = async () => {
    setBusy('csv')
    try { await api.download('/export/csv', { ids: scope === 'selected' ? [...selection] : null }, 'processed_spectra.csv') } catch (e) { fail(e) } finally { setBusy(null) }
  }

  const selRows = useMemo(() => {
    const byId = Object.fromEntries(dataset.spectra.map((s) => [s.id, s]))
    const pred = currentRun ? Object.fromEntries(currentRun.points.map((p) => [p.id, p])) : {}
    return [...selection].slice(0, 200).map((id) => ({ s: byId[id], p: pred[id] })).filter((r) => r.s)
  }, [selection, dataset.spectra, currentRun])

  const nSections = Object.values(sections).filter(Boolean).length
  const nRuns = runs.filter((r) => runIds.has(r.id)).length
  return (
    <div className="split">
      <aside className="panel">
        <Card title="What to include">
          <label className={`scope-opt ${scope === 'all' ? 'on' : ''}`}>
            <input type="radio" checked={scope === 'all'} onChange={() => setScope('all')} />
            <div><b>All spectra</b><span>{dataset.summary.n_spectra} spectra</span></div>
          </label>
          <label className={`scope-opt ${scope === 'selected' ? 'on' : ''} ${!selection.size ? 'disabled' : ''}`}>
            <input type="radio" disabled={!selection.size} checked={scope === 'selected'} onChange={() => setScope('selected')} />
            <div><b>Only selected spectra<InfoTip text="Data tables then contain only these spectra, figures ring them, and metrics are also reported for this subset. Models stay trained on all labelled data." /></b>
              <span>{selection.size ? `${selection.size} selected` : 'Lasso points on the plot to select some'}</span></div>
          </label>
          <More label="Sections" count={`${nSections}/${SECTIONS.length}`}>
            {SECTIONS.map((s) => (
              <label key={s.key} className="check-row">
                <input type="checkbox" checked={sections[s.key]} onChange={(e) => setSections({ ...sections, [s.key]: e.target.checked })} />
                <div><b>{s.label}</b><span>{s.desc}</span></div>
              </label>
            ))}
          </More>
          {sections.classification && runs.length > 0 && (
            <More label="Model runs" count={`${nRuns}/${runs.length}`}>
              {runs.map((r) => (
                <label key={r.id} className="check-row compact">
                  <input type="checkbox" checked={runIds.has(r.id)} onChange={(e) => {
                    const n = new Set(runIds); e.target.checked ? n.add(r.id) : n.delete(r.id); setRunIds(n)
                  }} />
                  <div><b>#{r.id} {r.model_name} {best?.id === r.id && <Star size={12} className="star" aria-label="best run" />}</b>
                    <span>accuracy {fmtPct(r.metrics.accuracy)} · balanced {fmtPct(r.metrics.balanced_accuracy)}</span></div>
                </label>
              ))}
            </More>
          )}
          <More label="Title, author and notes">
            <Field label="Title"><input className="input" value={title} onChange={(e) => setTitle(e.target.value)} /></Field>
            <Field label="Author"><input className="input" value={author} onChange={(e) => setAuthor(e.target.value)} placeholder="optional" /></Field>
            <Field label="Notes"><textarea className="input" rows={3} value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="Experiment description, sample origin… (optional)" /></Field>
          </More>
        </Card>
      </aside>
      <div className="stack">
        <Card title="Download" subtitle={`${scope === 'selected' ? `${selection.size} selected spectra` : `All ${dataset.summary.n_spectra} spectra`} · ${nSections} section${nSections === 1 ? '' : 's'}${sections.classification ? ` · ${nRuns} model run${nRuns === 1 ? '' : 's'}` : ''}`}>
          <div className="downloads">
            <button className="dl-card" onClick={() => go('docx')} disabled={!!busy}>
              <FileText size={28} className="dl-word" />
              <div><b>Word report</b><span>Figures, tables and text (.docx)</span></div>
              {busy === 'docx' && <Spinner />}
            </button>
            <button className="dl-card" onClick={() => go('xlsx')} disabled={!!busy}>
              <FileSpreadsheet size={28} className="dl-excel" />
              <div><b>Excel workbook</b><span>All the numbers, one sheet each (.xlsx)</span></div>
              {busy === 'xlsx' && <Spinner />}
            </button>
            <button className="dl-card" onClick={csv} disabled={!!busy}>
              <Download size={28} className="dl-csv" />
              <div><b>Processed spectra</b><span>Plain table for other software (.csv)</span></div>
              {busy === 'csv' && <Spinner />}
            </button>
          </div>
          {!runs.length && <p className="muted small">No models trained yet, so the report covers the data, preprocessing, exploration and features.</p>}
        </Card>
        <Card title="Select spectra (optional)" subtitle="Drag around points to report on just those spectra">
          <MiniScores cmap={cmap} />
        </Card>
        {selection.size > 0 && (
          <Card title={`Selected spectra (${selection.size})`}>
            <div className="table-wrap">
              <table className="table">
                <thead><tr><th>Spectrum</th><th>Class</th><th>Source</th>{currentRun && <th>Predicted (run #{currentRun.id})</th>}</tr></thead>
                <tbody>{selRows.map(({ s, p }) => (
                  <tr key={s.id}><td className="mono">{s.name}</td>
                    <td><span className="swatch" style={{ background: classColor(cmap[s.class_id]?.color ?? -1) }} />{cmap[s.class_id]?.name || 'Unassigned'}</td>
                    <td className="small muted">{s.source}</td>
                    {currentRun && <td>{p ? <><span className="swatch" style={{ background: classColor(currentRun.class_colors[p.pred]) }} />{currentRun.classes[p.pred]} {p.pred !== p.true && <b className="bad"> ✗</b>}</> : '—'}</td>}
                  </tr>
                ))}</tbody>
              </table>
              {selection.size > 200 && <p className="muted small">Showing 200 of {selection.size}.</p>}
            </div>
          </Card>
        )}
      </div>
    </div>
  )
}
