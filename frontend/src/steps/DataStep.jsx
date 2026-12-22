import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  CheckSquare, FolderOpen, FolderUp, Minus, Pencil, Plus, Search, Sparkles, Tag, Trash2, Upload, Wand2, X,
} from 'lucide-react'
import { classMap, useStore } from '../store'
import * as api from '../api'
import { Button, Callout, Card, InfoTip, Menu, Modal, More, Sparkline } from '../components/ui'
import Plot from '../components/Plot'
import { baseLayout, classColor, RAMAN_X } from '../theme'

const DRAG_TYPE = 'application/x-spectra-ids'
// used until the backend has sent its own list
const DEFAULT_EXTS = ['.asc', '.csv', '.dat', '.prn', '.spe', '.text', '.tsv', '.txt', '.xls', '.xlsm', '.xlsx', '.xy']
const PAGE = 80

// ---------------------------------------------------------------------------- file collection
async function filesFromDataTransfer(dt) {
  const items = [...(dt.items || [])]
  const entries = items.map((i) => (i.webkitGetAsEntry ? i.webkitGetAsEntry() : null)).filter(Boolean)
  if (!entries.length) return [...dt.files].map((f) => ({ file: f, path: f.name }))
  const out = []
  const walk = async (entry, prefix) => {
    if (entry.isFile) {
      const file = await new Promise((res, rej) => entry.file(res, rej))
      out.push({ file, path: prefix + file.name })
    } else if (entry.isDirectory) {
      const reader = entry.createReader()
      let batch
      do {
        batch = await new Promise((res, rej) => reader.readEntries(res, rej))
        for (const e of batch) await walk(e, `${prefix}${entry.name}/`)
      } while (batch.length)
    }
  }
  for (const e of entries) await walk(e, '')
  return out
}

function useUploader() {
  const meta = useStore((s) => s.meta)
  const setDataset = useStore((s) => s.setDataset)
  const toast = useStore((s) => s.toast)
  const setBusy = useStore((s) => s.setBusy)
  const [progress, setProgress] = useState(null)
  const [result, setResult] = useState(null)
  const run = useCallback(async (list, classId = null, className = null) => {
    const exts = new Set(meta?.extensions || DEFAULT_EXTS)
    const files = list.filter(({ file }) => {
      if (file.name.startsWith('.')) return false
      const m = file.name.toLowerCase().match(/\.[^.]+$/)
      return !m || exts.has(m[0])
    })
    const skipped = list.length - files.length
    if (!files.length) {
      toast(`No supported spectra files found (${(meta?.extensions || DEFAULT_EXTS).join(' ')})`, 'error')
      return
    }
    setBusy('upload', true)
    setProgress([0, files.length])
    try {
      const r = await api.upload(files, (a, b) => setProgress([a, b]), classId)
      setDataset(r)
      setResult({ ...r, skipped, suggest: classId ? { folders: [], labels: [] } : r.suggest })
      toast(`Imported ${r.added} spectra from ${files.length} file${files.length > 1 ? 's' : ''}${className ? ` into “${className}”` : ''}`, r.added ? 'success' : 'error')
    } catch (e) {
      useStore.getState().fail(e)
    } finally {
      setBusy('upload', false)
      setProgress(null)
    }
  }, [meta, setDataset, toast, setBusy])
  return { run, progress, result, setResult }
}

/** Hidden file inputs; returns them plus functions that open the file / folder dialogs. */
function useFilePickers(onFiles) {
  const fileRef = useRef()
  const dirRef = useRef()
  const pick = (e) => {
    const list = [...e.target.files].map((f) => ({ file: f, path: f.webkitRelativePath || f.name }))
    e.target.value = ''
    onFiles(list)
  }
  const inputs = (
    <>
      <input ref={fileRef} type="file" multiple hidden onChange={pick} />
      <input ref={dirRef} type="file" webkitdirectory="" directory="" multiple hidden onChange={pick} />
    </>
  )
  return { inputs, pickFiles: () => fileRef.current.click(), pickFolder: () => dirRef.current.click() }
}

// ---------------------------------------------------------------------------- hero (empty state)
function Hero({ uploader }) {
  const loadDemo = useStore((s) => s.loadDemo)
  const busy = useStore((s) => s.busy.upload)
  const meta = useStore((s) => s.meta)
  const pickers = useFilePickers(uploader.run)
  return (
    <div className="hero">
      {pickers.inputs}
      <div className="hero-drop">
        <div className="hero-icon"><FolderOpen size={32} /></div>
        <h2>Add your spectra</h2>
        <p>Drop files or a whole folder anywhere on this page, or choose them below.</p>
        <div className="hero-actions">
          <Button variant="primary" icon={Upload} onClick={pickers.pickFiles}>Choose files</Button>
          <Button icon={FolderUp} onClick={pickers.pickFolder}>Choose folder</Button>
        </div>
        {uploader.progress && <UploadProgress p={uploader.progress} />}
        <div className="hero-demo">
          <span>No data at hand?</span>
          <Button variant="ghost" icon={Sparkles} onClick={loadDemo} loading={busy}>{busy ? 'Loading demo…' : 'Load demo dataset'}</Button>
        </div>
      </div>
      <More label="Which files work, and how should I organise them?" className="hero-help">
        <ul className="help-list">
          <li><b>One sub-folder per class</b> (e.g. <code>Healthy/</code>, <code>Tumour/</code>): choose the parent folder and the classes are set up for you.</li>
          <li><b>A table with a <code>class</code> or <code>label</code> column</b> (one spectrum per row) is labelled in one click.</li>
          <li><b>Anything else</b> lands in “Unassigned”: drag the cards onto class columns, or drop files straight onto a column.</li>
          <li>Formats: {(meta?.extensions || DEFAULT_EXTS).join(' ')} — one spectrum per file, many per file (columns or rows), and Raman map exports.</li>
        </ul>
      </More>
    </div>
  )
}

function UploadProgress({ p }) {
  return (
    <div className="upload-progress">
      <div className="bar"><span style={{ width: `${(100 * p[0]) / p[1]}%` }} /></div>
      <span>Uploading {p[0]} / {p[1]} files…</span>
    </div>
  )
}

// ---------------------------------------------------------------------------- board pieces
function SpectrumCard({ sp, color, selected, onClick, onDragStart }) {
  return (
    <div className={`spec-card ${selected ? 'selected' : ''}`} draggable onDragStart={onDragStart} onClick={onClick}
      title={`${sp.name}\n${sp.source}\n${sp.n_points} points, ${sp.x_min.toFixed(0)}–${sp.x_max.toFixed(0)}`}>
      <span className="spec-stripe" style={{ background: color }} />
      <Sparkline values={sp.thumb} color={color} width={92} height={28} />
      <div className="spec-text">
        <span className="spec-name">{sp.name}</span>
        <span className="spec-src">{sp.label ? `label: ${sp.label}` : sp.folder || sp.source}</span>
      </div>
    </div>
  )
}

function Column({ cls, items, selection, onCardClick, onDragStartCard, onDropIds, onDropFiles, onRename, onDelete, onSelectAll, wide, fileDrag }) {
  const [over, setOver] = useState(false)
  const [editing, setEditing] = useState(false)
  const [name, setName] = useState(cls?.name || '')
  const [limit, setLimit] = useState(PAGE)
  useEffect(() => setName(cls?.name || ''), [cls?.name])
  const color = cls ? classColor(cls.color) : '#9c9c9c'
  const nSel = items.filter((s) => selection.has(s.id)).length
  return (
    <div className={`column ${over ? 'over' : ''} ${wide ? 'column-wide' : ''} ${fileDrag ? 'file-target' : ''}`}
      onDragOver={(e) => {
        const t = e.dataTransfer.types
        if (t.includes(DRAG_TYPE) || t.includes('Files')) { e.preventDefault(); e.dataTransfer.dropEffect = t.includes('Files') ? 'copy' : 'move'; setOver(true) }
      }}
      onDragLeave={(e) => { if (!e.currentTarget.contains(e.relatedTarget)) setOver(false) }}
      onDrop={async (e) => {
        setOver(false)
        if (e.dataTransfer.types.includes('Files')) {
          e.preventDefault(); e.stopPropagation()
          onDropFiles(await filesFromDataTransfer(e.dataTransfer))
          return
        }
        const raw = e.dataTransfer.getData(DRAG_TYPE)
        if (raw) { e.preventDefault(); e.stopPropagation(); onDropIds(JSON.parse(raw)) }
      }}>
      {over && fileDrag && <div className="col-drop-hint"><Upload size={16} />{cls ? `Import into “${cls.name}”` : 'Import as unassigned'}</div>}
      <header className="column-head" style={{ '--c': color }}>
        <span className="swatch" style={{ background: color }} />
        {cls && editing ? (
          <input className="input col-name-input" autoFocus value={name} onChange={(e) => setName(e.target.value)}
            onBlur={() => { setEditing(false); if (name.trim() && name !== cls.name) onRename(name.trim()) }}
            onKeyDown={(e) => { if (e.key === 'Enter') e.currentTarget.blur(); if (e.key === 'Escape') { setName(cls.name); setEditing(false) } }} />
        ) : (
          <button className="col-name" onClick={() => cls && setEditing(true)} title={cls ? 'Click to rename' : ''}>
            {cls ? cls.name : 'Unassigned'}{cls && <Pencil size={12} className="pencil" />}
          </button>
        )}
        <span className="col-count">{items.length}</span>
        <div className="col-actions">
          {items.length > 0 && <button className="icon-btn" title="Select all in this column" onClick={onSelectAll}><CheckSquare size={14} /></button>}
          {cls && <button className="icon-btn" title="Delete class" onClick={onDelete}><Trash2 size={14} /></button>}
        </div>
      </header>
      {nSel > 0 && <div className="col-selinfo">{nSel} selected</div>}
      <div className="column-body">
        {items.length === 0 && (
          <div className="col-empty">{cls ? 'Drag spectra here' : 'All spectra are assigned 🎉'}</div>
        )}
        {items.slice(0, limit).map((sp, i) => (
          <SpectrumCard key={sp.id} sp={sp} color={color} selected={selection.has(sp.id)}
            onClick={(e) => onCardClick(e, sp.id, items, i)} onDragStart={(e) => onDragStartCard(e, sp.id)} />
        ))}
        {items.length > limit && (
          <button className="show-more" onClick={() => setLimit(limit + PAGE * 4)}>Show {Math.min(PAGE * 4, items.length - limit)} more of {items.length - limit}</button>
        )}
      </div>
    </div>
  )
}

function PatternModal({ classes, onClose, onApply }) {
  const [rules, setRules] = useState(() => Object.fromEntries(classes.map((c) => [c.id, ''])))
  const [onlyUn, setOnlyUn] = useState(true)
  return (
    <Modal title="Assign by name pattern" onClose={onClose}
      footer={<><Button onClick={onClose}>Cancel</Button><Button variant="primary" icon={Wand2} onClick={() => onApply(rules, onlyUn)}>Assign</Button></>}>
      <p className="muted">A spectrum goes to the first class whose text appears in its name or file path (case-insensitive).</p>
      <div className="pattern-list">
        {classes.map((c) => (
          <label key={c.id} className="pattern-row">
            <span className="swatch" style={{ background: classColor(c.color) }} />
            <span className="pattern-name">{c.name}</span>
            <input className="input" placeholder={`e.g. ${c.name.toLowerCase().slice(0, 6)}`} value={rules[c.id]}
              onChange={(e) => setRules({ ...rules, [c.id]: e.target.value })} />
          </label>
        ))}
      </div>
      <label className="check"><input type="checkbox" checked={onlyUn} onChange={(e) => setOnlyUn(e.target.checked)} /> Only unassigned spectra</label>
    </Modal>
  )
}

function ClassCounter({ classes, maxClasses }) {
  const setClassCount = useStore((s) => s.setClassCount)
  const ask = useStore((s) => s.ask)
  const n = classes.length
  const change = async (m) => {
    if (m < 1 || m > maxClasses) return
    if (m < n) {
      const gone = classes.slice(m)
      const lost = gone.reduce((a, c) => a + c.count, 0)
      if (lost && !(await ask(`Removing ${gone.map((c) => `“${c.name}”`).join(', ')} will unassign ${lost} spectra.`, { okLabel: 'Remove class' }))) return
    }
    setClassCount(m)
  }
  return (
    <div className="class-counter">
      <span className="field-label">Classes<InfoTip text="How many groups you want to classify. Each class becomes a column you can drag spectra into. Click a column name to rename it." /></span>
      <div className="counter">
        <button onClick={() => change(n - 1)} disabled={n <= 1} aria-label="Fewer classes"><Minus size={16} /></button>
        <span className="counter-val">{n}</span>
        <button onClick={() => change(n + 1)} disabled={n >= maxClasses} aria-label="More classes"><Plus size={16} /></button>
      </div>
    </div>
  )
}

function PreviewPlot({ ids, cmap }) {
  const [series, setSeries] = useState([])
  const fail = useStore((s) => s.fail)
  const key = ids.join(',')
  useEffect(() => {
    if (!ids.length) { setSeries([]); return }
    let live = true
    const t = setTimeout(() => {
      api.send('/spectra/plot', { ids, processed: false, max_points: 700 }).then((r) => live && setSeries(r.series)).catch(fail)
    }, 200)
    return () => { live = false; clearTimeout(t) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])
  const seen = new Set()
  const data = series.map((s) => {
    const c = cmap[s.class_id]
    const legendKey = s.class_id || 'none'
    const showlegend = !seen.has(legendKey)
    seen.add(legendKey)
    return {
      type: 'scattergl', mode: 'lines', x: s.x, y: s.y, name: c ? c.name : 'Unassigned', legendgroup: legendKey, showlegend,
      line: { color: classColor(c?.color ?? -1), width: 1.2 }, opacity: 0.85,
      hovertemplate: `<b>${s.name}</b><br>%{x:.1f} cm⁻¹: %{y:.4g}<extra></extra>`,
    }
  })
  return (
    <Plot data={data} height={300}
      layout={baseLayout({ xaxis: { title: { text: RAMAN_X } }, yaxis: { title: { text: 'Raw intensity' } }, hovermode: 'closest' })} />
  )
}

// ---------------------------------------------------------------------------- main
export default function DataStep() {
  const dataset = useStore((s) => s.dataset)
  const meta = useStore((s) => s.meta)
  const selection = useStore((s) => s.selection)
  const setSelection = useStore((s) => s.setSelection)
  const clearSelection = useStore((s) => s.clearSelection)
  const assign = useStore((s) => s.assign)
  const renameClass = useStore((s) => s.renameClass)
  const deleteClass = useStore((s) => s.deleteClass)
  const addClass = useStore((s) => s.addClass)
  const autoAssign = useStore((s) => s.autoAssign)
  const deleteSpectra = useStore((s) => s.deleteSpectra)
  const busy = useStore((s) => s.busy.upload)
  const ask = useStore((s) => s.ask)
  const loadDemo = useStore((s) => s.loadDemo)
  const uploader = useUploader()
  const pickers = useFilePickers(uploader.run)
  const [query, setQuery] = useState('')
  const [showPattern, setShowPattern] = useState(false)
  const [fileOver, setFileOver] = useState(false)
  const anchor = useRef(null)

  const classes = dataset.summary.classes || []
  const cmap = useMemo(() => classMap(classes), [classes])
  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return q ? dataset.spectra.filter((s) => `${s.name} ${s.source} ${s.label || ''}`.toLowerCase().includes(q)) : dataset.spectra
  }, [dataset.spectra, query])
  const byClass = useMemo(() => {
    const m = { __none: [] }
    classes.forEach((c) => (m[c.id] = []))
    filtered.forEach((s) => (m[s.class_id && m[s.class_id] ? s.class_id : '__none'].push(s)))
    return m
  }, [filtered, classes])

  const folders = useMemo(() => [...new Set(dataset.spectra.map((s) => s.folder).filter(Boolean))], [dataset.spectra])
  const labels = useMemo(() => [...new Set(dataset.spectra.map((s) => s.label).filter(Boolean))], [dataset.spectra])

  const onCardClick = (e, id, list, idx) => {
    if (e.shiftKey && anchor.current && anchor.current.list === list) {
      const a = Math.min(anchor.current.idx, idx), b = Math.max(anchor.current.idx, idx)
      setSelection([...selection, ...list.slice(a, b + 1).map((s) => s.id)])
    } else if (e.metaKey || e.ctrlKey) {
      const n = new Set(selection)
      n.has(id) ? n.delete(id) : n.add(id)
      setSelection([...n])
      anchor.current = { list, idx }
    } else {
      setSelection(selection.size === 1 && selection.has(id) ? [] : [id])
      anchor.current = { list, idx }
    }
  }
  const onDragStartCard = (e, id) => {
    let ids = [...selection]
    if (!selection.has(id)) { ids = [id]; setSelection(ids) }
    e.dataTransfer.setData(DRAG_TYPE, JSON.stringify(ids))
    e.dataTransfer.effectAllowed = 'move'
    const ghost = document.createElement('div')
    ghost.className = 'drag-ghost'
    ghost.textContent = ids.length === 1 ? '1 spectrum' : `${ids.length} spectra`
    document.body.appendChild(ghost)
    e.dataTransfer.setDragImage(ghost, 10, 10)
    setTimeout(() => ghost.remove(), 0)
  }

  // keyboard shortcuts: 1–9 assign, 0 unassign, Delete removes, Esc clears
  useEffect(() => {
    const h = (e) => {
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) return
      if (!selection.size || document.querySelector('.modal-backdrop')) return
      if (/^[1-9]$/.test(e.key) && classes[Number(e.key) - 1]) {
        assign([...selection], classes[Number(e.key) - 1].id)
      } else if (e.key === '0') {
        assign([...selection], null)
      } else if (e.key === 'Escape') {
        clearSelection()
      } else if (e.key === 'Delete' || e.key === 'Backspace') {
        const ids = [...selection]
        ask(`Remove ${ids.length} spectra from the dataset?`, { okLabel: 'Remove', danger: true }).then((ok) => ok && deleteSpectra(ids))
      }
    }
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [selection, classes, assign, clearSelection, deleteSpectra, ask])

  // file drops anywhere on the page
  const onFileDragOver = (e) => {
    if (e.dataTransfer.types.includes('Files')) { e.preventDefault(); setFileOver(true) }
  }
  const onFileDrop = async (e) => {
    if (!e.dataTransfer.types.includes('Files')) return
    e.preventDefault()
    setFileOver(false)
    const files = await filesFromDataTransfer(e.dataTransfer)
    uploader.run(files)
  }

  const empty = dataset.spectra.length === 0
  const previewIds = useMemo(() => {
    if (selection.size) return [...selection].slice(0, 60)
    const out = []
    Object.values(byClass).forEach((list) => out.push(...list.slice(0, 6).map((s) => s.id)))
    return out.slice(0, 60)
  }, [selection, byClass])

  return (
    <div className={`data-step ${fileOver ? 'file-over' : ''}`} onDragOver={onFileDragOver}
      onDragLeave={(e) => { if (!e.currentTarget.contains(e.relatedTarget)) setFileOver(false) }} onDrop={onFileDrop}>
      {fileOver && empty && <div className="drop-overlay"><Upload size={36} /><span>Drop to import spectra</span></div>}
      {fileOver && !empty && (
        <div className="drop-banner"><Upload size={16} /> Drop on a <b>class column</b> to import already labelled — or on <b>Unassigned</b> / anywhere else to sort them later.</div>
      )}
      {empty ? (
        <Hero uploader={uploader} />
      ) : (
        <>
          {uploader.result && (uploader.result.suggest.folders.length >= 2 || uploader.result.suggest.labels.length >= 2) && (
            <Callout kind="success" title="Classes detected"
              action={
                <div className="row gap">
                  {uploader.result.suggest.folders.length >= 2 && (
                    <Button variant="primary" size="sm" icon={FolderOpen} onClick={() => { autoAssign({ mode: 'folder' }); uploader.setResult(null) }}>Use folder names</Button>
                  )}
                  {uploader.result.suggest.labels.length >= 2 && (
                    <Button variant="primary" size="sm" icon={Tag} onClick={() => { autoAssign({ mode: 'label' }); uploader.setResult(null) }}>Use file labels</Button>
                  )}
                  <button className="icon-btn" onClick={() => uploader.setResult(null)} aria-label="Dismiss"><X size={16} /></button>
                </div>
              }>
              {uploader.result.suggest.folders.length >= 2 && <>Found {uploader.result.suggest.folders.length} sub-folders: <b>{uploader.result.suggest.folders.slice(0, 6).join(', ')}</b>{uploader.result.suggest.folders.length > 6 ? '…' : ''}. </>}
              {uploader.result.suggest.labels.length >= 2 && <>Found class labels inside the files: <b>{uploader.result.suggest.labels.slice(0, 6).join(', ')}</b>.</>}
            </Callout>
          )}
          {uploader.result?.errors?.length > 0 && (
            <Callout kind="warning" title={`${uploader.result.errors.length} file(s) could not be read`}
              action={<button className="icon-btn" onClick={() => uploader.setResult({ ...uploader.result, errors: [] })}><X size={16} /></button>}>
              <ul className="err-list">{uploader.result.errors.slice(0, 5).map((e, i) => <li key={i}><code>{e.file}</code>: {e.error}</li>)}</ul>
            </Callout>
          )}
          {uploader.result?.warning && <Callout kind="error">{uploader.result.warning}</Callout>}

          <div className="toolbar">
            {pickers.inputs}
            <ClassCounter classes={classes} maxClasses={meta?.max_classes || 16} />
            <div className="toolbar-sep" />
            <Menu label="Sort automatically" icon={Wand2} items={[
              { icon: FolderOpen, label: 'By folder name', disabled: folders.length < 1, onClick: () => autoAssign({ mode: 'folder' }),
                desc: folders.length ? `${folders.length} folder${folders.length > 1 ? 's' : ''}: ${folders.slice(0, 3).join(', ')}${folders.length > 3 ? '…' : ''}` : 'Upload a folder with one sub-folder per class' },
              { icon: Tag, label: 'By label in the files', disabled: labels.length < 1, onClick: () => autoAssign({ mode: 'label' }),
                desc: labels.length ? `${labels.length} label${labels.length > 1 ? 's' : ''}: ${labels.slice(0, 3).join(', ')}${labels.length > 3 ? '…' : ''}` : 'No class/label column found' },
              { icon: Search, label: 'By text in the name…', onClick: () => setShowPattern(true), desc: 'e.g. names containing “tumour”' },
            ]} />
            <Menu label="Add spectra" icon={Plus} items={[
              { icon: Upload, label: 'Files…', onClick: pickers.pickFiles },
              { icon: FolderUp, label: 'Folder…', onClick: pickers.pickFolder },
              { divider: true },
              { icon: Sparkles, label: 'Replace with demo dataset', onClick: loadDemo, disabled: busy },
            ]} />
            <div className="toolbar-grow" />
            <div className="search">
              <Search size={14} />
              <input className="input" placeholder="Filter by name…" value={query} onChange={(e) => setQuery(e.target.value)} />
              {query && <button className="icon-btn" onClick={() => setQuery('')} aria-label="Clear filter"><X size={13} /></button>}
            </div>
          </div>
          {uploader.progress && <UploadProgress p={uploader.progress} />}

          {selection.size > 0 && (
            <div className="selbar">
              <strong>{selection.size} selected</strong>
              <span className="muted">Move to:</span>
              {classes.slice(0, 9).map((c, i) => (
                <button key={c.id} className="selbar-class" onClick={() => assign([...selection], c.id)}>
                  <kbd>{i + 1}</kbd><span className="swatch" style={{ background: classColor(c.color) }} />{c.name}
                </button>
              ))}
              <button className="selbar-class" onClick={() => assign([...selection], null)}><kbd>0</kbd>Unassign</button>
              <div className="toolbar-grow" />
              <Button size="sm" variant="danger-ghost" icon={Trash2} onClick={async () => { const ids = [...selection]; if (await ask(`Remove ${ids.length} spectra from the dataset?`, { okLabel: 'Remove', danger: true })) deleteSpectra(ids) }}>Remove</Button>
              <Button size="sm" onClick={clearSelection}>Clear</Button>
            </div>
          )}

          <div className="board">
            <Column cls={null} wide items={byClass.__none} selection={selection} onCardClick={onCardClick} fileDrag={fileOver}
              onDragStartCard={onDragStartCard} onDropIds={(ids) => assign(ids, null)}
              onDropFiles={(files) => { setFileOver(false); uploader.run(files) }}
              onSelectAll={() => setSelection(byClass.__none.map((s) => s.id))} />
            <div className="class-columns">
              {classes.map((c) => (
                <Column key={c.id} cls={c} items={byClass[c.id] || []} selection={selection} onCardClick={onCardClick} fileDrag={fileOver}
                  onDragStartCard={onDragStartCard} onDropIds={(ids) => assign(ids, c.id)}
                  onDropFiles={(files) => { setFileOver(false); uploader.run(files, c.id, c.name) }}
                  onRename={(name) => renameClass(c.id, name)}
                  onDelete={async () => { if (c.count === 0 || (await ask(`Delete “${c.name}” and unassign its ${c.count} spectra?`, { okLabel: 'Delete class', danger: true }))) deleteClass(c.id) }}
                  onSelectAll={() => setSelection((byClass[c.id] || []).map((s) => s.id))} />
              ))}
              {classes.length < (meta?.max_classes || 16) && (
                <button className="add-column" onClick={addClass}><Plus size={18} /> Add class</button>
              )}
            </div>
          </div>

          <Card title={selection.size ? `Selected spectra${selection.size > 60 ? ' (first 60)' : ''}` : 'Preview'}
            subtitle={selection.size ? 'Raw spectra of the cards you selected' : 'A few raw spectra from each column. Click cards to see specific ones.'}>
            <PreviewPlot ids={previewIds} cmap={cmap} />
          </Card>
          {busy && <div className="busy-veil" />}
        </>
      )}
      {showPattern && (
        <PatternModal classes={classes} onClose={() => setShowPattern(false)}
          onApply={(rules, onlyUn) => {
            autoAssign({ mode: 'pattern', only_unassigned: onlyUn, patterns: Object.entries(rules).map(([class_id, text]) => ({ class_id, text })) })
            setShowPattern(false)
          }} />
      )}
    </div>
  )
}
